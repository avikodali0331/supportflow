"""Similar-ticket search: exact scan against the HNSW index, with recall.

The question each method answers: the 5 nearest *wordings* to this ticket's request (tickets
with the same text share one vector, so they count once). The exact scan is the ground truth.

- exact:        scan every ticket vector, group by distance (what the app runs, minus the
                resolved-only filter so all methods see the same rows)
- hnsw_40:      HNSW on ticket_embeddings, pgvector's default ef_search = 40
- hnsw_400:     the same with ef_search = 400 (the most candidates we'd accept per query)
- hnsw_wording: HNSW on a table with one vector per distinct wording

Vectors come from the app's database (embedded once with Gemini) and are copied by text, so
the benchmark makes no API calls.
"""

from __future__ import annotations

import statistics
import time

import psycopg

from supportflow import config, db
from supportflow.ai.embeddings import copy_embeddings

from .run import mb, require_scratch_copy

SAMPLES = 30
K = 5

EXACT = """
SELECT e.embedding <=> q.embedding AS distance
FROM ticket_embeddings e, (SELECT embedding FROM ticket_embeddings WHERE ticket_id = %(id)s) q
WHERE e.ticket_id <> %(id)s
GROUP BY 1 ORDER BY 1 LIMIT %(k)s"""

HNSW = """
SELECT distance FROM (
    SELECT e.embedding <=> %(q)s::halfvec AS distance
    FROM ticket_embeddings e WHERE e.ticket_id <> %(id)s
    ORDER BY e.embedding <=> %(q)s::halfvec LIMIT %(n)s) near
GROUP BY 1 ORDER BY 1 LIMIT %(k)s"""

WORDING = """
SELECT distance FROM (
    SELECT w.embedding <=> %(q)s::halfvec AS distance, w.tickets
    FROM bench_wordings w ORDER BY w.embedding <=> %(q)s::halfvec LIMIT %(n)s) near
WHERE NOT (distance < 1e-6 AND tickets = 1)           -- the query ticket's own wording, if only it uses it
ORDER BY 1 LIMIT %(k)s"""

def load_vectors(source_url: str, conn: psycopg.Connection, log=print) -> dict:
    """Replace this database's ticket vectors with the source's (by text), then time an HNSW build."""
    conn.execute("DROP INDEX IF EXISTS ticket_embeddings_hnsw")
    conn.execute("TRUNCATE ticket_embeddings")
    with db.connect(source_url) as src:
        done = copy_embeddings(src, conn)
    start = time.perf_counter()
    conn.execute("CREATE INDEX ticket_embeddings_hnsw ON ticket_embeddings USING hnsw (embedding halfvec_cosine_ops)")
    build = time.perf_counter() - start
    conn.execute("ANALYZE ticket_embeddings")
    log(f"  copied {done['tickets']:,} of {done['tickets_with_text']:,} ticket vectors; HNSW built in {build:.1f} s")
    return dict(tickets=done["tickets_with_text"], with_vector=done["tickets"], hnsw_build_s=round(build, 2))


def build_wordings(conn: psycopg.Connection) -> dict:
    conn.execute("DROP TABLE IF EXISTS bench_wordings")
    # One row per distinct vector (= per distinct wording), with how many tickets use it.
    conn.execute("""CREATE TABLE bench_wordings AS
                    SELECT embedding, count(*) AS tickets FROM ticket_embeddings GROUP BY embedding""")
    start = time.perf_counter()
    conn.execute("CREATE INDEX bench_wordings_hnsw ON bench_wordings USING hnsw (embedding halfvec_cosine_ops)")
    build = time.perf_counter() - start
    conn.execute("ANALYZE bench_wordings")
    rows, size = conn.execute("""SELECT (SELECT count(*) FROM bench_wordings),
                                        pg_relation_size('bench_wordings_hnsw')""").fetchone()
    return dict(wordings=rows, wording_hnsw_build_s=round(build, 2), wording_hnsw_mb=mb(size))


def run(url: str, label: str, log=print) -> tuple[list[dict], dict]:
    """Returns one row per method, and facts about the data (copied vectors, index builds)."""
    require_scratch_copy(url)             # it replaces ticket_embeddings
    facts: dict = {}
    with db.connect(url) as conn:
        facts |= load_vectors(config.database_url(), conn, log)
        facts |= build_wordings(conn)
        facts["hnsw_mb"] = mb(conn.execute("SELECT pg_relation_size('ticket_embeddings_hnsw')").fetchone()[0])
        sample = conn.execute("""SELECT ticket_id, embedding::text FROM ticket_embeddings
                                 ORDER BY md5(ticket_id::text) LIMIT %s""", (SAMPLES,)).fetchall()
        methods = {
            "exact": (EXACT, None, None),
            "hnsw_40": (HNSW, 40, 40),
            "hnsw_400": (HNSW, 400, 400),
            "hnsw_wording": (WORDING, 40, K + 1),
        }
        truth: dict[int, set] = {}
        rows = []
        for name, (sql, ef, n) in methods.items():
            times, recalls, short = [], [], 0
            for tid, vec in sample:
                params = dict(id=tid, q=vec, k=K, n=n)
                with conn.transaction():
                    if ef:
                        conn.execute(f"SET LOCAL hnsw.ef_search = {ef}")
                    else:
                        conn.execute("SET LOCAL enable_indexscan = off")   # force the exact scan
                    conn.execute(sql, params).fetchall()                    # warm
                    start = time.perf_counter()
                    found = [round(r[0], 5) for r in conn.execute(sql, params).fetchall()]
                    times.append((time.perf_counter() - start) * 1000)
                if name == "exact":
                    truth[tid] = set(found)
                expected = truth[tid]
                recalls.append(len(set(found) & expected) / len(expected) if expected else 1.0)
                short += len(found) < len(expected)
            rows.append(dict(scale=label, method=name, samples=len(sample),
                             median_ms=round(statistics.median(times), 2), max_ms=round(max(times), 2),
                             recall_at_5=round(statistics.mean(recalls), 3),
                             queries_with_full_recall=sum(r == 1.0 for r in recalls),
                             queries_with_too_few_rows=short))
            log(f"  {name:14} {rows[-1]['median_ms']:8.2f} ms  recall@5 {rows[-1]['recall_at_5']:.3f}")
        # Leave the copy as the app ships it (exact scan, no HNSW), so the sizes measured next are the app's.
        conn.execute("DROP TABLE bench_wordings")
        conn.execute("DROP INDEX ticket_embeddings_hnsw")
    return rows, facts
