"""The write path: decision latency, the duplicate-refund race, and concurrent throughput.

Each decision is a real `submit` (lock the order, load facts, run the rules, write the ticket,
items, refund approval, notes and audit events in one transaction), so this commits rows.
Only run it on a benchmark copy.

The requests are returns of standard-class items delivered 3 to 25 days ago with no earlier
ticket, so the rules approve them automatically: the longest path through the service.
"""

from __future__ import annotations

import statistics
import threading
import time

from supportflow import clock, config, db
from supportflow.decisions import NewRequest, submit

from .run import percentile

ELIGIBLE = """
SELECT o.order_id, o.customer_id FROM orders o
WHERE o.status = 'delivered'
  AND o.delivered_at BETWEEN %(now)s - interval '25 days' AND %(now)s - interval '3 days'
  AND NOT EXISTS (SELECT 1 FROM support_tickets t WHERE t.order_id = o.order_id)
  AND NOT EXISTS (SELECT 1 FROM order_items oi JOIN products p USING (product_id)
                  LEFT JOIN categories c USING (category_id)
                  WHERE oi.order_id = o.order_id AND c.policy_class IS DISTINCT FROM 'standard')
  AND (SELECT sum(price) FROM order_items oi WHERE oi.order_id = o.order_id) < 300
ORDER BY md5(o.order_id::text)
LIMIT %(n)s"""

SEQUENTIAL = 30
RACES = 20
THREADS = (1, 4, 8)
PER_LEVEL = 48                     # decisions per concurrency level


def ask(conn, order_id: int, customer_id: int, key: str):
    req = NewRequest(requester_customer_id=customer_id, order_id=order_id, intent="return",
                     idempotency_key=key, attested_unused=True, attested_packaging=True)
    start = time.perf_counter()
    result = submit(conn, req, now=clock.now())
    return result, (time.perf_counter() - start) * 1000


def run(url: str, label: str, log=print) -> list[dict]:
    if url == config.database_url() or not config.is_local_database(url):
        raise SystemExit("the write benchmark commits tickets; point --url at a local benchmark copy")
    with db.connect(url) as conn:
        pool = conn.execute(ELIGIBLE, dict(now=clock.now(),
                                           n=SEQUENTIAL + RACES + PER_LEVEL * len(THREADS))).fetchall()
    log(f"  {len(pool)} eligible orders")
    rows = []

    # 1. one decision at a time
    take, pool = pool[:SEQUENTIAL], pool[SEQUENTIAL:]
    times, outcomes = [], {}
    with db.connect(url) as conn:
        for oid, cid in take:
            result, ms = ask(conn, oid, cid, f"bench-seq-{oid}")
            times.append(ms)
            outcomes[result.outcome] = outcomes.get(result.outcome, 0) + 1
    if times:
        rows.append(dict(scale=label, test="sequential decisions", threads=1, decisions=len(times),
                         median_ms=round(statistics.median(times), 1), p95_ms=round(percentile(times, 95), 1),
                         per_second=round(len(times) / (sum(times) / 1000), 1), result=fmt(outcomes)))
        log(f"  sequential: median {rows[-1]['median_ms']} ms, {fmt(outcomes)}")

    # 2. two full-refund requests on the same order at the same instant
    take, pool = pool[:RACES], pool[RACES:]
    tally = {"one approved": 0, "both approved": 0, "other": 0}
    for oid, cid in take:
        results, barrier = [], threading.Barrier(2)

        def worker(key, oid=oid, cid=cid, barrier=barrier, results=results):
            with db.connect(url) as c:
                barrier.wait()
                results.append(ask(c, oid, cid, key)[0])
        threads = [threading.Thread(target=worker, args=(f"bench-race-{oid}-{k}",)) for k in "ab"]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        approved = sum(r.outcome == "approved" for r in results)
        tally["one approved" if approved == 1 else "both approved" if approved == 2 else "other"] += 1
    if take:
        rows.append(dict(scale=label, test="duplicate-refund race", threads=2, decisions=2 * len(take),
                         median_ms="", p95_ms="", per_second="", result=fmt(tally)))
        log(f"  race: {fmt(tally)}")

    # 3. throughput with N threads, each on its own orders and connection
    for n in THREADS:
        take, pool = pool[:PER_LEVEL], pool[PER_LEVEL:]
        if not take:
            break
        chunks = [take[i::n] for i in range(n)]
        times, lock = [], threading.Lock()
        barrier = threading.Barrier(n)

        def worker(chunk, barrier=barrier):
            with db.connect(url) as c:
                barrier.wait()
                for oid, cid in chunk:
                    ms = ask(c, oid, cid, f"bench-tp{n}-{oid}")[1]
                    with lock:
                        times.append(ms)
        start = time.perf_counter()
        threads = [threading.Thread(target=worker, args=(c,)) for c in chunks]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        wall = time.perf_counter() - start
        rows.append(dict(scale=label, test="concurrent decisions", threads=n, decisions=len(times),
                         median_ms=round(statistics.median(times), 1), p95_ms=round(percentile(times, 95), 1),
                         per_second=round(len(times) / wall, 1), result=""))
        log(f"  {n} threads: {rows[-1]['per_second']} decisions/s, median {rows[-1]['median_ms']} ms")
    return rows


def fmt(counts: dict) -> str:
    return ", ".join(f"{k}: {v}" for k, v in counts.items())
