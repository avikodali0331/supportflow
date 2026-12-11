# Deployment

The live site, https://supportflow-ddwj.onrender.com, runs on two free plans:

| Piece | Service | Free plan |
|---|---|---|
| Database | Neon (PostgreSQL 18 with pgvector 0.8), AWS US East 1 | 1 GB storage per project, 100 compute-hours a month, compute sleeps after 5 idle minutes |
| Web app | Render web service (`render.yaml`), Virginia | 512 MB RAM, 0.1 CPU, sleeps after 15 idle minutes and takes about a minute to wake |

The full 1M-order database is 408 MB on Neon (376 MB of data and indexes, plus 32 MB of
ticket embeddings), well inside the 1 GB limit. Both services are in the same AWS region, so
each query is a short hop. The local database is PostgreSQL 17; every page query was checked on
Neon's PostgreSQL 18 by the hosted benchmark below.

Connection strings and keys never go on a command line or into the repository: commands
that need the Neon URL take the *name* of an environment variable (`--database-env`,
`--to-env`, `--url-env`) and read it from `.env`.

## 1. Create the Neon project

1. At https://console.neon.tech create a project: PostgreSQL 18 (the default), region
   **AWS US East 1 (N. Virginia)**.
2. On the project dashboard, open **Connect**, turn **Connection pooling off** (the direct
   connection: the load uses `COPY` and DDL, and the app keeps its own small pool), and
   copy the connection string. It ends in `?sslmode=require...`.
3. Add it to `.env` as a new line:

   ```
   NEON_DATABASE_URL=postgresql://...
   ```

## 2. Load the data

```
.venv/Scripts/python -m supportflow.data build --scale full --seed 42 --database-env NEON_DATABASE_URL --yes
.venv/Scripts/python -m supportflow.ai copy --to-env NEON_DATABASE_URL
```

- The build drops and recreates everything in the target database, so it asks for `--yes`
  on anything that isn't local. The demo accounts get `SUPPORTFLOW_DEMO_PASSWORD` from `.env`.
- `copy` gives the hosted policies and tickets the vectors their texts already have in the
  local database (same seed, same texts), so no Gemini calls are needed. The local database must
  be a full build from the same code with its vectors made first (README step 6,
  `embed --policies --tickets`); otherwise `copy` finds nothing to copy and similar-ticket search
  on the live site stays empty.
- Measured: the build took 2 min 16 s (116 s of load, indexes and `VACUUM ANALYZE`) and the
  copy 1 min 32 s, for 10 of 10 policy versions and 20,139 of 20,139 tickets.

## 3. Create the Render service

1. At https://dashboard.render.com choose **New > Blueprint** and connect the GitHub
   repository. Render reads `render.yaml`.
2. When asked for the values marked `sync: false`, enter:
   - `DATABASE_URL`: the same Neon connection string as `NEON_DATABASE_URL`
   - `GOOGLE_API_KEY`: the Gemini key (without it the site still works, with the request
     form instead of the chat assistant)
3. Render generates `SUPPORTFLOW_SECRET_KEY`, installs `requirements.txt` and starts
   `uvicorn`. The service is live when `/healthz` answers `ok`.

## 4. Check it

- `https://<service>.onrender.com/healthz` returns `ok` (it runs `SELECT 1` on Neon).
- Sign in with a demo account from the sign-in page.
- The hosted database can be benchmarked without changing it (sizes, page queries and page
  loads only):

  ```
  .venv/Scripts/python -m supportflow.bench run --url-env NEON_DATABASE_URL --label neon
  ```

Checked on 2026-12-01: `/healthz` answers `ok` (GET and HEAD); signed-out pages redirect to
`/login` over https; the session cookie is `Secure`, `HttpOnly`, `SameSite=Lax`; static files
and the 404 page work; the security headers are present.

**If the assistant says it isn't available** ("Fill in the form from my message" can't fill the form, or the
chat gives its fallback reply), the site is working but Gemini refused the call. Every call
is logged with its error, so the hosted database says why:

```sql
SELECT call_id, purpose, ok, left(error, 120) FROM llm_calls ORDER BY call_id DESC LIMIT 5;
```

`API key not valid` means the `GOOGLE_API_KEY` set in Render's **Environment** tab isn't
the working key. Paste the same key as in the local `.env` (`python -m supportflow.ai check`
confirms that one works) and save; Render restarts the service with it. The app strips
quotes and stray whitespace from the key. A `429` means the free tier's rate limit; the
app retries, then falls back.

## Redeploying

- Code: push to `main`; Render rebuilds and restarts automatically.
- Schema or data: rerun step 2. It rebuilds the hosted database from scratch, so tickets
  created on the live site are lost.

## Cold starts

After 15 idle minutes Render stops the app, and after 5 Neon suspends the database. The
first visit after that waits about a minute while Render starts the app; the database
wakes in under a second. Before a demo, open the site a minute early.
