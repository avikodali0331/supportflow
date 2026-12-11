# SupportFlow architecture

SupportFlow answers e-commerce support requests (order status, returns, damage claims,
lost shipments, disputed deliveries) and shows the evidence behind every outcome.
Customers talk to an assistant; a deterministic rules engine decides; PostgreSQL records
everything in one transaction; agents handle what the rules cannot settle; managers own
the policies.

```
                ┌────────────── Browser (customer / agent / manager) ───────────────┐
                │  Jinja pages ported from the mockups · chat.js · shared app.css   │
                └───────────────────────────────┬───────────────────────────────────┘
                                                │ HTTPS
┌─────────────────────────── FastAPI app (Render) ──────────────────────────────────┐
│  Auth + roles │ Page routes │ Chat API │ Decision service │ Policy admin           │
│        ┌──────┴───────────────────┐          │         │                         │
│        │   AI layer (Gemini)      │◄─────────┘         ▼                         │
│        │  intent · agent · RAG ·  │──calls──►  Rules engine (pure Python)        │
│        │  summaries · embeddings  │                                              │
└────────┴───────────┬──────────────┴──────────────────────┬────────────────────────┘
                     │ google-genai                        │ psycopg 3 (plain SQL)
                Gemini API                        Neon Postgres + pgvector
                                                       ▲
           Data pipeline (local): Olist → clean → generate → COPY → index, then embed
           Benchmark harness: 10K / 100K / 1M · EXPLAIN ANALYZE · concurrency tests
```

## Hosting

| Piece | Where | Why |
|---|---|---|
| Database | Neon free plan (PostgreSQL + pgvector) | Room for the full 1M-row database, pgvector included, sub-second wake from idle. Render's free Postgres expires after 30 days; Supabase's free tier is 500 MB. |
| Web app | Render free web service | Free, named in the course handout. 512 MB RAM / 0.1 CPU, sleeps after 15 idle minutes, so nothing heavy runs in-process (embeddings come from the Gemini API). |
| LLM | Gemini API (`google-genai`) | Chat agent, intent extraction, summaries and `gemini-embedding-2` embeddings (768 dimensions). |

Benchmarks run on local PostgreSQL copies at each scale. The hosted Neon database is only
measured read-only, never changed (see `docs/scale-report.md`).

## 1. Database (PostgreSQL + pgvector)

| Group | Tables | Notes |
|---|---|---|
| Commerce | `customers`, `orders` (primary, 1M+), `order_items`, `products`, `categories` | Integer surrogate keys, narrow rows. Olist hex IDs kept only for the real rows. `categories.policy_class` drives POL-06 / POL-09. |
| Identity | `app_users`, `customer_verification` | Customers and staff (agent, manager) with roles; seeded demo logins. |
| Support | `conversations`, `messages`, `support_tickets`, `ticket_notes`, `ticket_evidence`, `ticket_evidence_files` | Long text lives in its own tables so large tables stay narrow; photos are kept as small JPEG copies in their own table (`ticket_evidence_files`). |
| Refunds | `ticket_items`, `refund_transactions` | Approved amount per line; approval is separate from payment, and a unique idempotency key per attempt stops duplicate payouts. |
| Policy | `policies`, `policy_versions`, `policy_precedence` | Windows and limits are data, so a manager's edit changes engine behavior. |
| Vectors | `policy_embeddings`, `ticket_embeddings` | `vector(768)` for policies, `halfvec(768)` for tickets; exact search (no HNSW, see `docs/scale-report.md`). |
| Audit | `audit_events` | Append-only: policy versions, reason codes, rule trace (JSONB), actor. |
| AI telemetry | `llm_calls` | Model, purpose, latency and tokens per call. |

Integrity is enforced in the database: one full refund per order (unique partial index),
amount CHECK constraints, row locks (`FOR UPDATE`) during decisions, append-only audit.

## 2. Data pipeline

`python -m supportflow.data build --scale 10k|100k|full --seed 42` rebuilds everything from an empty database:

1. **Ingest Olist**: clean, map hex IDs to integers, translate categories, shift dates so the data ends near the present.
2. **Category mapping**: hand-curated CSV assigning each Olist category a policy class (standard, electronics, perishable, custom, digital, gift_card, unknown).
3. **Synthetic commerce**: customers with power-law repeat ordering, Zipf product popularity, hour/weekday/holiday purchase timing, empirical delivery lags, late and lost shipments.
4. **Support history**: generated requests are decided by the real rules engine, so the audit log is consistent with policy.
5. **Demo seeder**: Mariana Souza with every scenario order (19) dated relative to the demo date, and 30 class accounts with the same scenarios on their own products and dates.
6. **Load**: `COPY`, build indexes after loading, `ANALYZE`; logs load time and per-table data/index size.
7. **Embeddings** (a separate step after the build): `python -m supportflow.ai embed` indexes the policies, and `--tickets` the ticket texts (resumable; see `docs/ai-layer.md`).

## 3. Rules engine

Pure Python, no database or LLM access. Input: a facts object (order, items, categories,
prior refunds, verification, evidence, request) plus the active policy versions. Output:
outcome (approve / deny / escalate / evidence_pending / verification_pending), reason codes,
governing and cited policies, a per-rule trace and the approved amount. Implements POL-01
to POL-10 and their precedence, with Thanksgiving computed for any year. "Today" is part of
the facts, taken from `supportflow/clock.py`: the app runs on a fixed demo date
(January 20, 2027) so day-counting rules give the same answers on presentation day as on
build day.

## 4. Decision service

Locks the order, loads the facts with a few indexed queries (the order and its lines are
shown on the trace page), runs the engine, then writes the ticket, its items, the pending
refund payout and the audit event in a single transaction. Re-evaluates waiting tickets when
verification completes, evidence arrives or a policy version or precedence rule changes.
Details in `docs/decision-service.md`.

## 5. AI layer (Gemini)

Details in `docs/ai-layer.md`.

- **Intent reading**: structured output validated by a Pydantic schema (intent, order, item, remedy, confidence); orders the customer doesn't own are dropped.
- **Chat assistant**: tools (`find_my_orders`, `get_order`, `search_policies`, `submit_request`, `my_tickets`, `talk_to_agent`) run by the server; requests and handoffs are only proposed until the customer presses the card's button; every reply the model writes is fact-checked against the tool results; conversation stored in Postgres, every call logged in `llm_calls`.
- **Identity** always comes from the server session; no tool takes a customer ID.
- **Explanations**: once a request is submitted, the reply is written by the server from the engine's explanations, never by the model.
- **Retrieval**: pgvector similarity for policies and similar past tickets.
- **Escalation summaries** for the agent workspace.
- **Fallback**: the structured request form works end to end without Gemini.

## 6. Web app (FastAPI + Jinja)

Details in `docs/web-app.md`.

Signed-cookie sessions, CSRF tokens, role-gated routes, a psycopg connection pool and raw SQL
(no ORM). All page SQL lives in `supportflow/web/queries.py`, so the benchmark EXPLAINs
exactly what the pages run.

- Customer: sign in, my orders, chat, request form ("Fill in the form from my message"), decision, ticket (photos, replies, verification).
- Agent: escalation queue, ticket workspace (rule checks, AI summary, similar tickets, ask the customer or decide).
- Manager: policies (new versions, POL-08 vs POL-01 precedence), audit log (filters, keyset pagination), decision trace.

## 7. Scale and benchmark harness

`supportflow/bench`, results in `docs/scale/`, write-up in `docs/scale-report.md`. Runs each
page query at 10K / 100K / 1M, saves `EXPLAIN (ANALYZE, BUFFERS)` output and timings to CSV,
removes each index to measure what it is worth, tries candidate indexes (including ones that
did not help), compares pgvector HNSW against exact search, times full page loads, and runs
the duplicate-refund race and concurrent decisions.

## 8. Testing

- Rules engine: table-driven pytest cases, including every scenario in the audit-log mockup.
- Decision service, web app, AI layer (with a fake model) and benchmark: pytest against a
  throwaway local `supportflow_test` database built from the real schema.
- Schema constraints: `db/tests/constraints.sql` tries each thing the database must refuse.
- Live Gemini checks: opt-in (`SUPPORTFLOW_LIVE_AI=1`), a few free-tier calls.

## 9. Deployment and operations

`render.yaml`, environment variables (`DATABASE_URL`, `GOOGLE_API_KEY`, `SUPPORTFLOW_SECRET_KEY`,
`SUPPORTFLOW_ENV=production`), a `/healthz` endpoint that runs `SELECT 1`, and a timed full load
into Neon (see `docs/deployment.md`).

## 10. Deliverables

Project page, final report, three user guides (customer, agent, manager) with screenshots,
README with setup instructions, presentation.
