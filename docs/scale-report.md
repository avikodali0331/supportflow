# Scale report

How SupportFlow's database behaves at 10K, 100K and 1M orders: every query the pages run,
what each index is worth, the indexes we tried and rejected, vector search, full page loads,
and decisions under concurrency. Every number here comes from `python -m supportflow.bench`
and is saved in `docs/scale/`:

| File | Contents |
|---|---|
| `docs/scale/tables.md` | All result tables, generated from the CSVs |
| `docs/scale/<scale>/cases.csv` | Each page query: client timing, server time, rows, buffers, plan |
| `docs/scale/<scale>/variants.csv` | Each query without each index, without all of them, and with each candidate |
| `docs/scale/<scale>/plans/*.txt` | `EXPLAIN (ANALYZE, BUFFERS)` of every query, with and without the indexes |
| `docs/scale/<scale>/vector.csv`, `pages.csv`, `writes.csv`, `sizes.csv` | Vector search, page loads, decisions, table sizes |
| `docs/scale/<scale>/meta.json` | PostgreSQL version and settings, parameters used, run time |

## Summary

- **Every page query stays under 1 ms of server time at 1M orders**, except four that read a
  whole table or many rows by design (similar tickets, the audit summary counts, decision
  counts per policy version, and OFFSET paging, which the app doesn't use). Times barely move
  from 100K to 1M because each query reaches its rows through an index.
- **Without the indexes, the same queries are 10x to 500x slower at 1M** and grow with the
  data. The escalation queue goes from 0.4 ms to 181 ms; a customer's orders from 0.26 ms to 38 ms.
- **The benchmark found five problems, all fixed** (before and after below). The biggest:
  searching the audit log by order number went from a full scan (50 ms) to 0.1 ms, and the
  agent workspace from 154 ms to 44 ms.
- **pgvector's HNSW index gives wrong answers on our data**: identical vectors from repeated
  wordings break its graph (recall 0.91 at 1M). We search exactly instead, made fast by
  storing vectors as `halfvec` (no TOAST) and searching within the request type.
- **Every full page loads in under 45 ms at 1M** (in-process, no network).
- **On the hosted database (Neon, PostgreSQL 18) every query keeps its plan and its server
  time**; what grows is the network round trip, about 25 ms from our machine to AWS US East.
- **Decisions take about 30 ms each at every scale**, 140 per second with 8 concurrent
  workers, and the duplicate-refund race approved exactly one refund in all 60 trials.

## Setup

| | |
|---|---|
| Database | PostgreSQL 17.12 with pgvector 0.8.7, Docker on Windows 11 (16 CPUs and 8 GB given to Docker) |
| Settings | Docker image defaults: `shared_buffers` 128 MB, `work_mem` 4 MB, 2 parallel workers per query, JIT on |
| Data | `python -m supportflow.data build --scale 10k / 100k / full --seed 42`, each in its own database |
| Client | Python 3.12, psycopg 3, on the same machine (about 1.2 ms round trip to Docker) |

**Scales.** The smaller databases keep whole customers with all their orders (see
`docs/data-pipeline.md`), so the per-customer shape is the same at every scale and only the
volume changes. Support tickets are about 2% of orders: 243, 2,063 and 20,139.

| | 10K | 100K | 1M |
|---|---|---|---|
| orders | 10,000 | 100,000 | 1,000,000 |
| order lines | 11,341 | 114,060 | 1,141,164 |
| customers | 2,314 | 24,930 | 250,000 |
| support tickets | 243 | 2,063 | 20,139 |
| audit events | 712 | 6,187 | 60,928 |
| database size | 22 MB | 58 MB | 432 MB |

These are the databases the benchmark measured. The 1M size includes a 22 MB HNSW index the
vector section built and, until a fix, left behind; the app's own database has no HNSW index and
is about 410 MB (409 MB on Neon). Generator changes after the benchmark (the 30 class accounts,
then fixes to the ticket history) move a fresh build's support counts by about 1%: the
December 10 rebuild with `--seed 42` had 20,205 tickets and 61,232 audit events. Load times for each scale are in
`docs/data-pipeline.md`.

**Parameters.** Each query runs with the worst realistic values at its scale, chosen by
`supportflow/bench/cases.py`: the customer with the most orders, the ticket with the most
audit events, the order with the most tickets, and a page of the audit log 50 rows from
the oldest decision.

**Measurements.**
- *Server time*: the median `Execution Time` of 3 `EXPLAIN (ANALYZE, BUFFERS)` runs.
- *Client time*: the median and 95th percentile of 15 runs on one connection, after 3 warm-up
  runs, the way the app runs them (psycopg prepares a statement after 5 uses).
- *Index variants*: each index is dropped inside a transaction that is rolled back, so the
  database is never left without it. Candidate indexes are built for real, measured and dropped.
- The cache is warm: at 432 MB the whole 1M database fits in memory. The same read-only
  measurements were rerun on the hosted database (see *On the hosted database*).
- Queries that scan a whole table vary by up to 2x between runs. The tables count an index as
  mattering only when removing it changes the plan.

## Page queries

Server time in ms. The full table, with client times and plans, is in `docs/scale/tables.md`.

| Query | Page | 10K | 100K | 1M | How it runs at 1M |
|---|---|---|---|---|---|
| `customer_orders` | My orders | 1.47 | 0.26 | 0.24 | `orders_customer_recent`: the 11 newest orders, already sorted |
| `customer_tickets` | My tickets | 0.13 | 0.13 | 0.18 | `support_tickets_customer_recent` |
| `order_lines` | Request form | 0.17 | 0.06 | 0.07 | primary key, then `ticket_items_order_line` for refunded amounts |
| `ticket_events` | Ticket, workspace, trace | 0.07 | 0.07 | 0.07 | `audit_events_ticket` |
| `queue` | Agent queue | 0.07 | 0.06 | 0.29 | partial index `support_tickets_escalated_queue` |
| `customer_history` | Agent workspace | 0.14 | 0.10 | 0.11 | index-only scan of `orders_customer_recent` |
| `similar_tickets` | Agent workspace | 0.66 | 1.79 | 24.7 | exact scan of one request type's vectors |
| `audit_log` | Audit log | 0.24 | 0.15 | 0.21 | walks `audit_events_recent` newest first, stops after 26 |
| `audit_log_policy` | Audit log, POL-09 | 0.18 | 0.47 | 0.67 | same walk, filtered |
| `audit_log_number` | Audit log search | 0.17 | 0.11 | 0.11 | ticket and order indexes, then `audit_events_ticket` |
| `audit_log_deep` | Audit log, oldest page | 0.23 | 0.15 | 0.15 | keyset cursor on `audit_events_recent` |
| `audit_summary` | Audit log header | 0.32 | 1.90 | 15.8 | counts every audit event (see below) |
| `policy_history` | Policies | 0.17 | 0.60 | 5.85 | GIN `audit_events_policy_codes`, then rechecks the version |
| `lock_order` | Every decision | 0.04 | 0.05 | 0.05 | primary key, `FOR UPDATE` |
| `prior_tickets` | Every decision | 0.07 | 0.06 | 0.06 | `support_tickets_order` |

Two queries grow with the data, and we kept them:
- **`audit_summary`** counts decisions by type for the header of the audit log, so it reads
  every audit event: 0.3, 1.9 and 15.8 ms, linear in the 61K events at 1M. An index on
  `(action, created_at)` turned it into an index-only scan but saved only 1 ms (below). At
  ten times the volume we would keep the counts in a small table updated by each decision.
- **`policy_history`** counts the decisions that used each version of a policy (6,400 for
  POL-01). It goes through the GIN index on `policy_codes`; the cost is the matching rows.

## Keyset pagination against OFFSET

The audit log pages with a cursor (`WHERE (created_at, event_id) < (last row)`), never
`OFFSET`. Measured on a page 50 rows from the oldest decision:

| | 10K | 100K | 1M |
|---|---|---|---|
| keyset cursor (what the app runs) | 0.23 ms | 0.15 ms | 0.15 ms |
| the same page with OFFSET | 0.58 ms | 4.93 ms | 40.2 ms |

With the cursor PostgreSQL jumps into `audit_events_recent` at the right place and reads 27
rows. With OFFSET it must produce and throw away every newer row first; at 1M the planner
gives up on the index and scans and sorts all 61K events (`plans/audit_log_deep_offset.txt`:
`Parallel Seq Scan on audit_events`, 48 ms).

## What each index is worth

Each index in `db/indexes.sql`, dropped on its own at 1M. Selected rows (all of them in
`docs/scale/tables.md`):

| Index removed | Query | With | Without | Plan without |
|---|---|---|---|---|
| `orders_customer_recent` | `customer_orders` | 0.26 ms | 26.2 ms | parallel scan of all 1M orders |
| `orders_customer_recent` | `customer_history` | 0.11 ms | 28.6 ms | parallel scan of all 1M orders |
| `audit_events_ticket` | `latest_engine_decision` | 0.04 ms | 23.1 ms | scan of all audit events |
| `audit_events_ticket` | `queue` | 0.41 ms | 65.8 ms | a scan of audit events per waiting ticket |
| `ticket_notes_ticket` | `queue` | 0.41 ms | 148 ms | a scan of all notes per waiting ticket |
| `audit_events_recent` | `audit_log` | 0.21 ms | 48.6 ms | scan and sort of all audit events |
| `support_tickets_customer_recent` | `customer_history` | 0.11 ms | 9.13 ms | scan of all tickets |
| `support_tickets_order` | `customer_orders` | 0.26 ms | 5.80 ms | |
| `support_tickets_escalated_queue` | `queue_counts` | 0.05 ms | 2.27 ms | scan of all tickets |
| `ticket_items_order_line` | `order_lines` | 0.07 ms | 3.10 ms | scan of all ticket lines, per order line |
| `audit_events_policy_codes` | `policy_history` | 5.58 ms | 23.3 ms | scan of all audit events |
| all of them | `queue` | 0.41 ms | 181 ms | |
| all of them | `customer_orders` | 0.26 ms | 37.7 ms | |

The cost of not indexing grows with the data: without its index `customer_orders` takes
7 ms at 100K and 26 ms at 1M, while with it the time stays at a quarter of a millisecond. Plans for every query
without any index are in `docs/scale/1m/plans/*.no_indexes.txt`. For example, a customer's
orders:

```
with:     Index Scan using orders_customer_recent on orders o (actual rows=12)     0.24 ms
without:  Parallel Seq Scan on orders o (Rows Removed by Filter: 333285, x3)      37.8 ms
```

The indexes cost 30 MB for `orders_customer_recent` and 6.4 MB for the other ten together
(`docs/scale/1m/sizes.csv`), next to a 432 MB database. `messages_conversation` and `ticket_evidence_ticket`
show no effect here because the benchmark doesn't load chat history or evidence on a busy
ticket; the chat page and ticket page use them.

## Indexes we tried and rejected

Each was built on the 1M database and every query rerun:

| Candidate | Size | Result | Decision |
|---|---|---|---|
| `support_tickets (status)` instead of the partial queue index | 0.15 MB | queue 0.41 → 0.30 ms | Rejected: the partial index (0.02 MB) holds only the waiting tickets, while a full index is updated on every status change of every ticket |
| `audit_events (action, created_at)` | 2.4 MB | `audit_summary` 14.5 → 13.3 ms (index-only) | Rejected: 1 ms for an index on the busiest insert table |
| `audit_events (created_at, event_id)` instead of `(created_at)` | 1.8 MB | no change | Rejected: ties on `created_at` are rare, so the tiebreaker filter costs nothing |
| GIN on `audit_events (policy_version_ids)` | 0.2 MB | `policy_history` 17.7 → 4.4 ms | Rejected in favour of a query rewrite that uses the existing GIN index (5.9 ms, no new index) |
| `orders (customer_id)` instead of `(customer_id, purchased_at DESC)` | 11.5 MB | `customer_orders` 0.26 → 2.97 ms | Rejected: without the sort column PostgreSQL fetches all of the customer's orders and sorts them |
| `ticket_notes (ticket_id, kind)` | 2.0 MB | no change | Rejected: a ticket has a handful of notes, so filtering by kind after the lookup is free |

## Problems the benchmark found, and the fixes

The first 1M run (before the fixes) against the final one. Client time, ms:

| Query | Before | After | Fix |
|---|---|---|---|
| `audit_log_number` | 49.7 | 2.0 | `ticket_id = N OR order_id = N` spans two tables, so no index applied and PostgreSQL scanned every decision. Rewritten as `a.ticket_id = ANY (ARRAY(SELECT ticket_id FROM support_tickets WHERE ticket_id = N OR order_id = N))`: the subquery runs once through two indexes, then `audit_events_ticket` finds the events. |
| `order_lines` | 4.85 | 1.43 | The refunded amount per line looked up `ticket_items` by `(order_id, line_no)`, which had no index (it is also a foreign key). Added `ticket_items_order_line`, 0.3 MB. |
| `policy_history` | 20.5 | 7.6 | Counting decisions per version scanned all audit events. Every event that cites a version also cites its policy code (checked: 0 exceptions), so the count now filters on `policy_codes` first, through the existing GIN index. |
| `similar_tickets` | 141 | 23 | Two changes, below: `halfvec` storage and searching within the request type. |

Full pages at 1M, before and after: agent workspace 154 → 44 ms, audit log search by order
54 → 29 ms, policies 31 → 14 ms.

## Similar-ticket search (pgvector)

The agent workspace shows past tickets whose request reads like the current one. The
generated history repeats wordings: 20,139 tickets have only 10,241 distinct texts, and one
sentence appears 485 times. Tickets with the same text get the same vector.

We compared four ways to find the 5 nearest wordings, on 30 sample tickets per scale:

| Method at 1M | Median | Recall@5 | Queries with all 5 right | Queries with fewer than 5 results |
|---|---|---|---|---|
| exact scan (ground truth) | 18.2 ms | 1.00 | 30/30 | 0 |
| HNSW, `ef_search` 40 (pgvector default) | 2.2 ms | 0.91 | 26/30 | 4 |
| HNSW, `ef_search` 400 | 4.3 ms | 0.92 | 27/30 | 3 |
| HNSW over one vector per distinct wording | 2.2 ms | 0.99 | 28/30 | 0 |

- **HNSW breaks on duplicate vectors.** Hundreds of identical points crowd its graph. Searches
  return too few rows and miss the nearest wordings. At 10K, with few duplicates, it is
  perfect; at 100K recall drops to 0.86, and raising `ef_search` tenfold restores it (0.99);
  at 1M even that doesn't (0.92).
- **HNSW on distinct wordings works** (0.99), but needs a separate table of wordings kept in
  sync with the tickets.
- **We kept the exact scan** and dropped the HNSW index from `db/indexes.sql` (42 MB over
  `vector`, 22 MB over `halfvec`, and maintained on every insert). With 20K tickets an exact scan is affordable once it is made cheap:
  - **`halfvec(768)` instead of `vector(768)`**. A `vector(768)` is 3 KB, over PostgreSQL's
    2 KB limit for keeping a value in the row, so every vector was stored out of line (TOAST)
    and fetched separately during the scan. `halfvec` uses 2-byte floats: 1.5 KB, inside the
    row. The table went from 81 MB to 32 MB and the exact scan from 112 ms to 18 ms, returning
    the same nearest tickets on every sample we checked.
  - **Searching within the request type** (a return is compared with returns), which agents
    want anyway and which reads a third of the vectors or fewer.

At a much larger ticket volume the next step would be HNSW over a table of distinct wordings.

## Full page loads

The real app (`create_app`) in-process through FastAPI's TestClient: every query on the
page plus template rendering, no network. Median of 10, ms:

| Page | 10K | 100K | 1M |
|---|---|---|---|
| My orders | 16.0 | 13.4 | 12.2 |
| My tickets | 10.1 | 8.4 | 8.2 |
| Request form | 16.6 | 13.9 | 12.7 |
| Ticket | 36.6 | 19.6 | 20.7 |
| Agent queue | 15.7 | 9.5 | 10.4 |
| Agent workspace | 29.7 | 25.3 | 43.7 |
| Audit log | 19.1 | 17.2 | 31.2 |
| Audit log, search by order | 13.9 | 14.6 | 29.3 |
| Decision trace | 28.5 | 25.1 | 25.2 |
| Policies | 15.5 | 13.0 | 13.9 |

Most pages don't change with scale. Differences of a few milliseconds are run-to-run
variation: the ticket page took 21 ms at 10K in an earlier run and 37 ms in this one. At 1M
the audit log adds about 15 ms for its summary counts, and the workspace about 20 ms for the
similar-ticket search.

## Decisions under concurrency

Each decision is a real `submit`: lock the order, load its lines, earlier tickets and the
customer's verification, run the rules, and write the ticket, its lines, the refund approval,
notes and audit events in one transaction. The requests are returns that the rules approve
automatically, the longest path.

| | 10K | 100K | 1M |
|---|---|---|---|
| one at a time, median | 26.6 ms | 24.9 ms | 32.2 ms |
| 4 concurrent workers | 111 / s | 118 / s | 105 / s |
| 8 concurrent workers | 142 / s | 152 / s | 141 / s |
| duplicate-refund race (20 trials) | 20 × one approved | 20 × one approved | 20 × one approved |

- Decision time doesn't grow with the data: every read is an index lookup by order, ticket
  or customer.
- Throughput rises with workers because each decision locks only its own order row, so
  decisions on different orders don't wait for each other. With 8 workers each one takes
  longer (median 47-50 ms), as they share the database's CPU and commit log, so throughput
  grows less than the number of workers.
- **The race**: two threads submit a full refund for the same order at the same instant.
  The first locks the order (`SELECT ... FOR UPDATE`); the second waits, then sees the first
  refund and is denied under POL-04. No trial approved both, at any scale. The partial unique
  index on full refunds per order would reject a second one even if the lock were skipped.

## On the hosted database (Neon)

The live site's database is the same 1M build (seed 42) on Neon's free plan: PostgreSQL 18.7,
pgvector 0.8.7, AWS US East 1, 408 MB. The harness ran its read-only sections there (sizes,
page queries, page loads); it skips the vector, index and write sections on a hosted database
because they change it. Full tables: `docs/scale/tables.md`, *Hosted*; plans:
`docs/scale/neon/plans/`.

| Query | Server, local 1M | Server, Neon | Client, local | Client, Neon |
|---|---|---|---|---|
| a customer's orders | 0.24 | 0.28 | 2.2 | 28.6 |
| escalation queue | 0.29 | 0.29 | 2.3 | 24.4 |
| audit log, first page | 0.21 | 0.18 | 2.2 | 27.7 |
| similar tickets | 24.7 | 16.0 | 23.0 | 41.3 |
| audit summary counts | 15.8 | 30.2 | 18.5 | 64.4 |
| audit log, OFFSET 24,348 (not used) | 40.2 | 67.1 | 145 | 140 |

- **All 26 queries use the same plan on Neon as locally.** PostgreSQL 18 changed nothing for
  this schema, and server times for the indexed queries are within a few hundredths of a ms.
- **The two whole-table reads are about 2x slower** (audit summary 30 ms, OFFSET 67 ms): the
  free compute has less CPU than the local machine. Similar tickets was faster on Neon (16 ms).
- **The client time is the network.** `SELECT 1` takes about 33 ms from our machine to Neon,
  so a query that runs in 0.3 ms takes 25 to 30 ms to come back. `lock_order` is the slowest
  (94 ms) because it is three round trips: `BEGIN`, the `SELECT ... FOR UPDATE`, `ROLLBACK`.

Page loads with the app on our machine and the database on Neon, ms:

| Page | Local 1M | Neon (median) | Neon (p95) |
|---|---|---|---|
| My orders | 12.2 | 161 | 462 |
| My tickets | 8.2 | 51 | 133 |
| Ticket | 20.7 | 447 | 789 |
| Agent queue | 10.4 | 132 | 255 |
| Agent workspace | 43.7 | 625 | 988 |
| Audit log | 31.2 | 186 | 285 |
| Decision trace | 25.2 | 507 | 948 |

A page costs about one round trip per query, so the pages with the most queries (workspace,
decision trace, ticket) lose the most. This is the worst case: on the live site the app runs
on Render in the same AWS region as Neon, where a round trip is a small fraction of this.

### Under load (2026-12-04)

Signed out, against the live site (Render free plan, 0.1 CPU), from our machine, 20 s per
level, ms:

| Concurrent requests | `/login` req/s | median | p95 | `/healthz` (runs `SELECT 1` on Neon) req/s | median | p95 |
|---|---|---|---|---|---|---|
| 1 | 16 | 59 | 78 | 16 | 50 | 143 |
| 5 | 93 | 49 | 84 | 61 | 64 | 168 |
| 10 | 104 | 97 | 132 | 64 | 109 | 235 |
| 20 | 110 | 192 | 278 | 51 | 318 | 800 |
| 40 | 112 | 393 | 498 | 68 | 564 | 905 |

No request failed at any level. The app tops out at about 110 pages a second and `/healthz`
at about 65, so past 5 to 10 concurrent requests extra load only adds queueing time. A single
`/healthz` (two round trips to Neon) takes the same 50 ms as the static stylesheet, so the hop
from Render to Neon is too small to see from here. The first request after the app slept took
over 30 s (Render starting it).

Signed in, read-only page mix (orders, ticket, request form, queue, workspace, audit log,
trace, policies), with the app on our machine and the same 5-connection pool as Render:

| Users | Pages/s | Median | p95 | Errors |
|---|---|---|---|---|
| 1 | 2.1 | 356 | 1,114 | 0 |
| 5 | 14.2 | 183 | 897 | 0 |
| 10 | 14.8 | 458 | 985 | 0 |
| 20 | 10.9 | 917 | 4,290 | 0 |

This one is limited by the network, not by Neon: each page makes 10 to 20 queries, each a
~30 ms round trip from our machine, through 5 connections, which caps it near 15 pages a
second. The server time of every query stays under 1 ms except the four listed above.

A signed-in walk-through of every page and form also ran against Neon (minted session cookies,
real Gemini): returns approved and paid, an expired return denied, a damage claim over R$ 500
escalated, a claim without photos waiting and then decided by the upload, "Fill in the form from my message"
and the chat assistant answering from the database, an agent asking a question and then
refunding, the audit search and decision trace, and the role and ownership checks (another
customer's ticket is a 404, staff pages are a 403).

## Reproducing

```
# one database per scale, same seed (about 2 minutes in total)
docker exec supportflow-pg createdb -U postgres supportflow_10k   # likewise _100k, _1m
# put the copy's URL in an environment variable (bash: export; PowerShell: $env:BENCH_10K = "...")
export BENCH_10K=postgresql://postgres@127.0.0.1:5433/supportflow_10k
.venv/Scripts/python -m supportflow.data build --scale 10k --seed 42 --database-env BENCH_10K

# all sections, about 3 minutes at 1M
.venv/Scripts/python -m supportflow.bench run --url postgresql://postgres@127.0.0.1:5433/supportflow_10k --label 10k
.venv/Scripts/python -m supportflow.bench report        # rewrites docs/scale/tables.md
```

The vector section copies ticket vectors from the app's own database (`DATABASE_URL`, the full
build) by text, with no Gemini calls, so run `python -m supportflow.ai embed --tickets` on that
database first (about 10K distinct texts, a few minutes of free-tier calls). At 10K and 100K some generated
texts don't occur in the full database, so 166 of 243 and 1,282 of 2,063 tickets have a
vector; at 1M all of them do. The harness refuses to run its write tests or build candidate
indexes on the app's own `DATABASE_URL`.

## Limits of these numbers

- A local Docker database on a 16-core desktop with a warm cache. The hosted rerun covers
  the read paths only; decisions under concurrency were measured locally.
- The hosted page loads include the network from our machine to AWS US East, not the
  shorter hop from Render to Neon that the live site has.
- The data is generated. Real ticket texts would repeat far less, which would make HNSW
  usable and the exact scan relatively more expensive.
- Server times come from `EXPLAIN ANALYZE`, which adds timing overhead to every plan node;
  the client times don't, but include the 1.2 ms round trip.
