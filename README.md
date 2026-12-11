# SupportFlow

AI-assisted e-commerce customer support where every answer shows its evidence.
Customers describe a problem in plain language; SupportFlow finds the order, checks the
refund policies, and approves, denies or escalates to a human agent, with a written trace.

Team: Avi Kodali, Rugved Walvekar, Vatsal Malkari (Rutgers MSDS, Data Management, Fall 2026).

**Live site:** https://supportflow-ddwj.onrender.com (Render free plan: the first visit after
15 idle minutes takes about a minute to wake). The demo accounts are listed on its sign-in page.

- `docs/architecture.md`: every component, end to end
- `docs/schema.md`: ER diagram, row estimates, design decisions, data quality findings
- `docs/data-pipeline.md`: how the 1M-order dataset is generated, with measured results
- `docs/rules-engine.md`: how POL-01 to POL-10 are decided, and the interpretations we chose
- `docs/decision-service.md`: transactions, locking, idempotency and payouts around the engine
- `docs/ai-layer.md`: Gemini chat assistant, intent reading, summaries and pgvector search
- `docs/web-app.md`: the pages for customers, agents and managers, security, deployment
- `docs/deployment.md`: Neon and Render, loading the hosted database, redeploying
- `docs/scale-report.md`: page queries, indexes, vector search and decisions at 10K / 100K / 1M orders, with EXPLAIN plans in `docs/scale/`
- `db/schema.sql`, `db/indexes.sql`: the database
- `db/tests/`: constraint tests and a size probe
- `supportflow/data/`: the data pipeline
- `supportflow/rules/`: the rules engine
- `supportflow/decisions/`: the decision service
- `supportflow/ai/`: the Gemini layer
- `supportflow/web/`: the FastAPI + Jinja web app
- `supportflow/bench/`: the scale benchmark
- `render.yaml`: Render deployment
- `docs/mockups/`: midterm HTML mockups (open `index.html`)

## Setup

Requires Python 3.12 and Docker.

1. Python environment:

   ```
   python -m venv .venv
   .venv/Scripts/python -m pip install -r requirements.txt     # Windows
   .venv/bin/python -m pip install -r requirements.txt         # macOS / Linux
   ```

2. Local database: PostgreSQL 17 with pgvector on port 5433, reachable only from this machine.

   ```
   docker run -d --name supportflow-pg -p 127.0.0.1:5433:5432 \
     -e POSTGRES_HOST_AUTH_METHOD=trust -e POSTGRES_DB=supportflow pgvector/pgvector:pg17
   ```

   (The `\` continues the line in bash; in PowerShell use a backtick, or put it on one line.)
   Use `127.0.0.1`, not `localhost`, in connection strings: on Windows `localhost` tries
   IPv6 first and every connection stalls.

3. Configuration: copy `.env.example` to `.env`, set `DATABASE_URL` to
   `postgresql://postgres@127.0.0.1:5433/supportflow`, and choose a `SUPPORTFLOW_DEMO_PASSWORD`
   (the password for every demo account). For the chat assistant, add a `GOOGLE_API_KEY`
   from Google AI Studio; everything else works without one (see `docs/ai-layer.md`).

4. Data: download the Olist Brazilian E-Commerce dataset from Kaggle
   (https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and unzip its CSV files
   into `data/raw/` (the build reads the customers, orders, order items and products files). Raw and generated data are never committed.

5. Build the database (drops and recreates everything; about a minute at full scale on a laptop):

   ```
   .venv/Scripts/python -m supportflow.data build --scale full
   ```

   The data is built as of the demo date, January 20, 2027, which is also the app's
   "today" (see `docs/data-pipeline.md`).

   See `docs/data-pipeline.md` for the options and what each stage does.

6. Optional, for similar-ticket search in the agent workspace (needs `GOOGLE_API_KEY`):

   ```
   .venv/Scripts/python -m supportflow.ai embed --policies --tickets
   ```

## Run the web app

```
.venv/Scripts/python -m supportflow.web
```

Open http://127.0.0.1:8000 and sign in with a demo account listed on the sign-in page.

## Tests

```
.venv/Scripts/python -m pytest -q

# database constraint tests, in a throwaway database (prints "ok 1" to "ok 18")
docker exec supportflow-pg createdb -U postgres constraints_check
cat db/schema.sql db/indexes.sql db/tests/constraints.sql | docker exec -i supportflow-pg psql -q -U postgres -d constraints_check -v ON_ERROR_STOP=1
docker exec supportflow-pg dropdb -U postgres constraints_check
```

(In PowerShell, use `Get-Content db/schema.sql, db/indexes.sql, db/tests/constraints.sql` in place of `cat ...`.)

Live Gemini tests run only with `SUPPORTFLOW_LIVE_AI=1` (a few free-tier calls).
The tests that need PostgreSQL (decision service, AI, web, benchmark) create and drop their own
`supportflow_test` database next to `DATABASE_URL` (or `TEST_DATABASE_URL`); they are skipped
when PostgreSQL isn't running. The constraint tests insert fixed IDs and roll back, so they need
an empty database with the schema applied, as above.
