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

TEXTS = """
SELECT t.ticket_id, n.body FROM support_tickets t
JOIN LATERAL (SELECT body FROM ticket_notes WHERE ticket_id = t.ticket_id AND kind = 'customer_request'
              ORDER BY note_id LIMIT 1) n ON true"""


def copy_embeddings(source_url: str, conn: psycopg.Connection, log=print) -> dict:
    """Give every ticket here the vector its text has in the source database."""
    with db.connect(source_url) as src:
        by_text = dict(src.execute("""
            SELECT DISTINCT ON (n.body) n.body, e.embedding::text
            FROM ticket_embeddings e JOIN ticket_notes n ON n.ticket_id = e.ticket_id AND n.kind = 'customer_request'
            ORDER BY n.body, e.ticket_id""").fetchall())
        model = src.execute("SELECT model FROM ticket_embeddings LIMIT 1").fetchone()[0]
    tickets = conn.execute(TEXTS).fetchall()
    found = [(tid, model, by_text[body]) for tid, body in tickets if body in by_text]
    conn.execute("DROP INDEX IF EXISTS ticket_embeddings_hnsw")
    conn.execute("TRUNCATE ticket_embeddings")
    with conn.cursor() as cur, cur.copy("COPY ticket_embeddings (ticket_id, model, embedding) FROM STDIN") as cp:
        for row in found:
            cp.write_row(row)
    start = time.perf_counter()
    conn.execute("CREATE INDEX ticket_embeddings_hnsw ON ticket_embeddings USING hnsw (embedding halfvec_cosine_ops)")
    build = time.perf_counter() - start
    conn.execute("ANALYZE ticket_embeddings")
    log(f"  copied {len(found):,} of {len(tickets):,} ticket vectors; HNSW built in {build:.1f} s")
    return dict(tickets=len(tickets), with_vector=len(found), hnsw_build_s=round(build, 2))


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
    return dict(wordings=rows, wording_hnsw_build_s=round(build, 2), wording_hnsw_mb=round(size / 1048576, 2))


def run(url: str, label: str, log=print) -> tuple[list[dict], dict]:
    """Returns one row per method, and facts about the data (copied vectors, index builds)."""
    if url == config.database_url():
        raise SystemExit("the vector benchmark replaces ticket_embeddings; point --url at a benchmark copy")
    facts: dict = {}
    with db.connect(url) as conn:
        facts |= copy_embeddings(config.database_url(), conn, log)
        facts |= build_wordings(conn)
        facts["hnsw_mb"] = round(conn.execute("SELECT pg_relation_size('ticket_embeddings_hnsw')").fetchone()[0]
                                 / 1048576, 2)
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
        conn.execute("DROP TABLE bench_wordings")
    return rows, facts
