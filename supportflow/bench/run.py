"""Run the scale benchmark against one database and write CSVs and plans to docs/scale/<label>/.

Sections (each can be run alone with --only):
- sizes:    rows and on-disk size per table and per index
- cases:    every page query: client-side timing (median, p95) and EXPLAIN (ANALYZE, BUFFERS)
- variants: each index in db/indexes.sql dropped (in a rolled-back transaction), all indexes
            dropped, and candidate indexes that were considered
- vector:   similar-ticket search: exact scan against HNSW, recall and time
- pages:    full page loads through the web app (FastAPI TestClient)
- writes:   decision latency, the duplicate-refund race, and concurrent throughput (commits)

`writes` and the candidate indexes change the database, so the harness refuses to run them
on the app's own DATABASE_URL.
"""

from __future__ import annotations

import base64
import csv
import json
import re
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from supportflow import config, db

from .cases import CASES, Case, pick

INDEXES_SQL = config.REPO_ROOT / "db" / "indexes.sql"
INDEX_NAMES = re.findall(r"^CREATE INDEX (\w+)", INDEXES_SQL.read_text(encoding="utf-8"), re.M)

# Indexes we considered and measured; see docs/scale-report.md for why each was rejected.
# (name, statement, indexes it replaces, what it was for)
CANDIDATES = [
    ("plain_status", "CREATE INDEX bench_tickets_status ON support_tickets (status)",
     ["support_tickets_escalated_queue"], "plain index on status instead of the partial queue index"),
    ("audit_action", "CREATE INDEX bench_audit_action ON audit_events (action, created_at DESC)",
     [], "audit log: filter on decision actions"),
    ("audit_recent_tiebreak", "CREATE INDEX bench_audit_recent ON audit_events (created_at DESC, event_id DESC)",
     ["audit_events_recent"], "audit log keyset with the event_id tiebreaker in the index"),
    ("audit_version_ids", "CREATE INDEX bench_audit_versions ON audit_events USING gin (policy_version_ids)",
     [], "policy history: decisions per version"),
    ("orders_customer_only", "CREATE INDEX bench_orders_customer ON orders (customer_id)",
     ["orders_customer_recent"], "customer's orders without the purchased_at sort column"),
    ("notes_ticket_kind", "CREATE INDEX bench_notes_kind ON ticket_notes (ticket_id, kind)",
     ["ticket_notes_ticket"], "notes by ticket and kind (queue subqueries)"),
]


@dataclass
class Bench:
    url: str
    label: str
    out: Path
    runs: int = 15
    log: callable = print
    ctx: dict = field(default_factory=dict)

    def __post_init__(self):
        self.dir = self.out / self.label
        (self.dir / "plans").mkdir(parents=True, exist_ok=True)

    def connect(self) -> psycopg.Connection:
        return db.connect(self.url)

    # ------------------------------------------------------------------ helpers
    def write_csv(self, name: str, rows: list[dict]) -> None:
        if not rows:
            return
        with open(self.dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        self.log(f"  wrote {self.dir / name}")

    def context(self, conn) -> dict:
        if not self.ctx:
            self.ctx = pick(conn)
        return self.ctx

    # ------------------------------------------------------------------ sizes
    def sizes(self) -> None:
        rows = []
        with self.connect() as conn:
            tables = conn.execute("""
                SELECT c.relname, pg_table_size(c.oid), pg_indexes_size(c.oid), pg_total_relation_size(c.oid)
                FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
                WHERE n.nspname = 'public' AND c.relkind = 'r' ORDER BY pg_total_relation_size(c.oid) DESC""").fetchall()
            for name, table, indexes, total in tables:
                count = conn.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
                rows.append(dict(kind="table", name=name, rows=count, table_mb=mb(table), index_mb=mb(indexes),
                                 total_mb=mb(total)))
            for name in INDEX_NAMES:
                size = conn.execute("SELECT pg_relation_size(to_regclass(%s))", (name,)).fetchone()[0]
                rows.append(dict(kind="index", name=name, rows="", table_mb="", index_mb=mb(size or 0), total_mb=""))
            total = conn.execute("SELECT pg_database_size(current_database())").fetchone()[0]
            rows.append(dict(kind="database", name="total", rows="", table_mb="", index_mb="", total_mb=mb(total)))
        self.write_csv("sizes.csv", rows)

    # ------------------------------------------------------------------ cases
    def measure(self, conn, case: Case, reps: int = 3) -> dict:
        """Median EXPLAIN ANALYZE execution time over `reps`, with the last plan's summary."""
        params = case.params(self.ctx)
        times, plan = [], None
        for _ in range(reps):
            with conn.transaction(force_rollback=True):
                plan = conn.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + case.sql, params).fetchone()[0][0]
            times.append(plan["Execution Time"])
        return dict(exec_ms=round(statistics.median(times), 3), plan_ms=round(plan["Planning Time"], 3),
                    **summarize(plan["Plan"]))

    def plan_text(self, conn, case: Case) -> str:
        with conn.transaction(force_rollback=True):
            lines = conn.execute("EXPLAIN (ANALYZE, BUFFERS) " + case.sql, case.params(self.ctx)).fetchall()
        return "\n".join(r[0] for r in lines)

    def timing(self, conn, case: Case) -> tuple[float, float]:
        """Client-side round trip like the app makes it (same connection, statement reused)."""
        params, samples = case.params(self.ctx), []
        for i in range(self.runs + 3):
            start = time.perf_counter()
            if case.lock:
                with conn.transaction(force_rollback=True):
                    conn.execute(case.sql, params).fetchall()
            else:
                conn.execute(case.sql, params).fetchall()
            if i >= 3:                                         # 3 warm-up runs
                samples.append((time.perf_counter() - start) * 1000)
        return round(statistics.median(samples), 3), round(percentile(samples, 95), 3)

    def cases(self) -> None:
        rows = []
        with self.connect() as conn:
            ctx = self.context(conn)
            self.log(f"  parameters: { {k: v for k, v in ctx.items() if k != 'deep_cursor'} }")
            for case in CASES:
                if case.name == "similar_tickets" and not ctx["embedded_ticket"]:
                    continue
                median, p95 = self.timing(conn, case)
                m = self.measure(conn, case)
                rows.append(dict(case=case.name, page=case.page, note=case.note, client_median_ms=median,
                                 client_p95_ms=p95, **m))
                (self.dir / "plans" / f"{case.name}.txt").write_text(
                    f"-- {case.name} ({case.page}){': ' + case.note if case.note else ''}\n"
                    f"-- scale {self.label}, parameters {case.params(ctx)}\n\n{case.sql.strip()}\n\n"
                    + self.plan_text(conn, case) + "\n", encoding="utf-8")
                self.log(f"  {case.name:26} {median:9.2f} ms  {m['scans']}")
        self.write_csv("cases.csv", rows)

    # ------------------------------------------------------------------ variants
    def variants(self, candidates: bool = True) -> None:
        rows = []
        with self.connect() as conn:
            self.context(conn)
            cases = [c for c in CASES if c.name != "similar_tickets" or self.ctx["embedded_ticket"]]
            baseline = {c.name: self.measure(conn, c) for c in cases}
            for c in cases:
                rows.append(dict(variant="baseline", index="", index_mb="", build_s="", case=c.name, **baseline[c.name]))
            plans = {}
            for name in INDEX_NAMES + ["ALL"]:
                drops = INDEX_NAMES if name == "ALL" else [name]
                with conn.transaction(force_rollback=True):
                    for d in drops:
                        conn.execute(f"DROP INDEX IF EXISTS {d}")
                    for c in cases:
                        m = self.measure_in_txn(conn, c)
                        rows.append(dict(variant="without", index=name, index_mb="", build_s="", case=c.name, **m))
                        if name == "ALL":
                            plans[c.name] = self.plan_in_txn(conn, c)
                self.log(f"  without {name}")
            for case_name, text in plans.items():
                (self.dir / "plans" / f"{case_name}.no_indexes.txt").write_text(text + "\n", encoding="utf-8")
            if candidates:
                rows += self.candidates(conn, cases)
        self.write_csv("variants.csv", rows)

    def measure_in_txn(self, conn, case: Case, reps: int = 3) -> dict:
        """Like measure(), inside an already-open transaction (row locks are released at rollback)."""
        params, times, plan = case.params(self.ctx), [], None
        for _ in range(reps):
            plan = conn.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + case.sql, params).fetchone()[0][0]
            times.append(plan["Execution Time"])
        return dict(exec_ms=round(statistics.median(times), 3), plan_ms=round(plan["Planning Time"], 3),
                    **summarize(plan["Plan"]))

    def plan_in_txn(self, conn, case: Case) -> str:
        lines = conn.execute("EXPLAIN (ANALYZE, BUFFERS) " + case.sql, case.params(self.ctx)).fetchall()
        return f"-- {case.name}, scale {self.label}, WITHOUT the indexes in db/indexes.sql\n\n" + \
            "\n".join(r[0] for r in lines)

    def candidates(self, conn, cases: list[Case]) -> list[dict]:
        """Create each candidate for real (an index built in the same transaction can be invisible
        to it), measure, then drop it and restore whatever it replaced."""
        self.guard_writes()
        rows = []
        for name, stmt, replaces, _purpose in CANDIDATES:
            index = stmt.split()[2]
            saved = {r: conn.execute("SELECT pg_get_indexdef(to_regclass(%s))", (r,)).fetchone()[0] for r in replaces}
            try:
                start = time.perf_counter()
                conn.execute(stmt)
                build_s = time.perf_counter() - start
                for r in replaces:
                    conn.execute(f"DROP INDEX {r}")
                conn.execute("ANALYZE")
                size = conn.execute("SELECT pg_relation_size(to_regclass(%s))", (index,)).fetchone()[0]
                for c in cases:
                    rows.append(dict(variant="candidate", index=name, index_mb=mb(size), build_s=round(build_s, 2),
                                     case=c.name, **self.measure(conn, c)))
                self.log(f"  candidate {name}: {mb(size)} MB, built in {build_s:.2f} s")
            finally:
                conn.execute(f"DROP INDEX IF EXISTS {index}")
                for r, definition in saved.items():
                    if definition and not conn.execute("SELECT to_regclass(%s)", (r,)).fetchone()[0]:
                        conn.execute(definition)
        conn.execute("ANALYZE")
        return rows

    # ------------------------------------------------------------------ guards
    def guard_writes(self) -> None:
        if self.url == config.database_url():
            raise SystemExit("refusing to change the app's own database (DATABASE_URL); "
                             "point --url at a benchmark copy")
        if not config.is_local_database(self.url):
            raise SystemExit("writes and candidate indexes only run on a local database")


def summarize(plan: dict) -> dict:
    """Rows, buffers and the scans a plan uses, e.g. 'Index Scan orders (orders_customer_recent)'."""
    scans: list[str] = []

    def walk(node):
        if "Relation Name" in node:
            s = f"{node['Node Type']} {node['Relation Name']}"
            if node.get("Index Name"):
                s += f" ({node['Index Name']})"
            if s not in scans:
                scans.append(s)
        for child in node.get("Plans", []):
            walk(child)
    walk(plan)
    return dict(rows=plan.get("Actual Rows"), shared_hit=plan.get("Shared Hit Blocks"),
                shared_read=plan.get("Shared Read Blocks"), scans="; ".join(scans))


def percentile(values: list[float], p: float) -> float:
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def mb(n: int) -> float:
    return round(n / 1024 / 1024, 2)


def session_cookie(secret: str, session: dict) -> str:
    """The signed cookie Starlette's SessionMiddleware would set for this session."""
    from itsdangerous import TimestampSigner
    data = base64.b64encode(json.dumps(session).encode("utf-8"))
    return TimestampSigner(secret).sign(data).decode("utf-8")

