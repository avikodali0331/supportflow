# Web app (FastAPI + Jinja)

`supportflow/web/` serves the three roles from the midterm mockups (`docs/mockups/`). Pages
are rendered on the server with Jinja; the only JavaScript is the chat (`static/chat.js`)
and a few lines on the request form that show the fields for the chosen request type.

```
.venv/Scripts/python -m supportflow.web            # http://127.0.0.1:8000
.venv/Scripts/python -m supportflow.web --port 8001
```

The demo accounts are listed on the sign-in page. Their password is `SUPPORTFLOW_DEMO_PASSWORD`
from when the database was built.

## Files

| File | What it holds |
|---|---|
| `app.py` | `create_app()`: connection pool, sessions, routers, error pages, security headers, `/healthz` |
| `deps.py` | Signed-in user, role checks, CSRF, `db` connection per request, `render()` |
| `queries.py` | Every page's SQL, as named constants, so the benchmark can `EXPLAIN` exactly what the pages run |
| `photos.py` | `shrink()`: every uploaded photo is decoded and saved again as a JPEG of at most 1600 px, which keeps it small and drops camera metadata (GPS); a photo it can't read (HEIC) keeps only its record |
| `format.py` | Jinja filters: money (R$), dates relative to the demo date, labels for intents, reasons and statuses |
| `views/common.py` | Loading a ticket with its notes, evidence, events and payouts; the ticket timeline; paying an approved refund |
| `views/auth.py` | Sign in, sign out |
| `views/customer.py` | Orders, request form, ticket, evidence upload, reply, verification |
| `views/chat.py` | Chat page, its JSON endpoints (`/chat/messages`, and `/chat/confirm` for the proposal button) and the proposal cards |
| `views/agent.py` | Escalation queue, ticket workspace, decisions |
| `views/manager.py` | Policies, precedence, audit log, decision trace |
| `views/about.py` | The public How it works page |
| `templates/`, `static/` | One template per mockup screen; `app.css` uses the mockups' colours |

## Pages

| Role | Path | Mockup | Notes |
|---|---|---|---|
| all | `/` | none | Sends a signed-in user to their home page (orders, queue or policies), anyone else to `/login` |
| all | `/login` | Main | Throttled: 10 failed attempts per 15 minutes per IP |
| all (public) | `/policies` | Policies | The active policies in full; every policy code on a customer page links here, with the title on hover |
| all (public) | `/how-it-works` | none | When the language model is used and when it isn't (indexing ahead of time, the form and the chat, the rules engine, the agent's brief), with live counts of decisions, vectors and model calls from the database |
| customer | `/orders` | Orders | Keyset pagination, 10 per page, each order's latest ticket |
| customer | `/orders/{id}/help` | Request | Offers only the request types that fit the order's state (`rules.request_types`: damage, return and "delivered but not received" after delivery; "not delivered" before it). "Fill in the form from my message" (`POST /orders/{id}/help/read`) asks Gemini to fill in the form; a type the order isn't ready for, or an item that is on another of the customer's orders, is explained instead of filled in. The customer can change anything before sending |
| customer | `/chat` | Question | Chat assistant (`POST /chat/messages`, `/chat/confirm`; `/chat/new` starts a new conversation). Requests and handoffs appear as cards built from the database, sent only when the customer presses the button; the side panel shows each tool call with its arguments and result |
| customer | `/tickets`, `/tickets/{id}` | Result, Ticket | Decision with reasons, timeline, previews of the photos sent, photo upload while evidence is pending, reply to an agent |
| all signed in | `/evidence/{id}/photo` | none | A stored photo, served as the JPEG the app made. Only the ticket's customer, agents and managers; anyone else gets 404 |
| agent | `/agent/queue` | Queue | Escalated tickets, oldest escalation first, filter by reason; below them, customer replies on tickets that aren't escalated and haven't been answered |
| agent | `/agent/tickets/{id}` | Workspace | Order facts and the customer's photos, customer history, the chat that led to the ticket, rule checks, AI summary, similar past tickets (pgvector), decision form. `POST .../summary` writes the AI summary again |
| manager | `/manager/policies`, `/manager/policies/{code}` | Policies | The first opens POL-01. Save a new version; resolve the POL-08 vs POL-01 holiday conflict |
| agent, manager | `/audit` | Audit | Filters (ticket or order number, outcome, policy, rules or agent), keyset pagination, 25 per page |
| agent, manager | `/audit/tickets/{id}` | Trace | The five steps of a decision, with the SQL that ran and the policy versions it used |

Agents see the audit log read-only; only managers change policies.

## What each form does

All of them call the decision service (`docs/decision-service.md`), so each is one
transaction with its audit event.

| Form | Service call |
|---|---|
| Request form | `submit` with the order lines, attestations and photos. If the customer used "Fill in the form from my message", Gemini's reading is stored as the ticket's classification. The idempotency key is a hidden field, so a double click or a resubmitted form returns the same ticket. |
| Photo upload | `add_evidence`, then a re-check |
| Verification button | `record_verification`, then a re-check of tickets waiting for it |
| Customer reply | `customer_reply` (a note on the ticket) |
| Agent: ask the customer | `request_info`: an `agent_message` note, the internal note if written, and an `info_requested` event; the ticket stays escalated |
| Agent: reply to the customer (ticket not escalated) | `agent_reply`: an `agent_message` note; the decision doesn't change |
| Agent: refund, replacement, reshipment, answer, deny | `agent_decide` with the reason shown to the customer (required) and an internal note (optional); only the remedies the request type allows are offered, and the service refuses any other |
| Manager: save version | `save_policy_version`: deactivates the old version, inserts the new one, re-checks open tickets that cited the policy, then re-embeds the policy text |
| Manager: precedence | `set_precedence`: records which policy wins (or keeps sending to agents) and re-checks waiting tickets |

An approved refund is paid right after the decision commits, through the simulated payment
provider. A failed payout stays on the ticket for a retry; it never undoes the approval.

## Security

- **Sessions**: signed cookie (`itsdangerous`), 8 hours, `SameSite=Lax`, `HttpOnly`, and
  `Secure` when `SUPPORTFLOW_ENV=production`. The key is `SUPPORTFLOW_SECRET_KEY`; production
  refuses to start without it. In development a missing key gets a random one (sessions end on restart).
- **Identity**: the customer ID always comes from the session. Every customer query filters
  by it, so another customer's order or ticket is a 404, not a 403.
- **CSRF**: every POST needs the session's token, as a hidden `csrf` field or an
  `X-CSRF-Token` header (chat).
- **Roles**: `require("agent", "manager")` on each route; a wrong role gets a 403 page.
- **Uploads**: images only, 10 MB at most. Each photo is stored as a JPEG copy the app makes (at most
  1600 px, camera metadata removed), and served only to the ticket's customer and to staff.
- **Headers**: `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`,
  `Referrer-Policy: same-origin`, and a `Content-Security-Policy` that allows scripts only from
  the app itself (`script-src 'self'`; the page scripts are files in `static/`, none inline).
- **Errors**: an unknown URL gets the HTML 404 page and a missing or malformed form field an
  HTML 422 page; the chat's JSON endpoints get JSON errors.
- Jinja autoescapes everything. Chat activity JSON escapes `<` so it can't close its `<script>` tag.

## Database access

- A `psycopg_pool.ConnectionPool` (size `SUPPORTFLOW_POOL_SIZE`, default 5) opened at startup.
  Connections are autocommit; the decision service opens its own transactions.
- One connection per request, checked on checkout, so a Neon compute that went idle is reconnected.
- Route handlers are plain `def` functions, which FastAPI runs in a thread pool, because psycopg
  calls block.
- Lists use keyset pagination (`created_at, id` cursors), never `OFFSET`, so page 50 costs the
  same as page 1 at 1M orders.

## Deployment (Render)

Step by step in `docs/deployment.md`.

`render.yaml` describes the service:
- start command `uvicorn supportflow.web.app:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips '*'`
  (Render's proxy sets the client address the sign-in throttle counts)
- health check `/healthz`, which runs `SELECT 1`; it answers GET and HEAD
- `SUPPORTFLOW_ENV=production` and a generated `SUPPORTFLOW_SECRET_KEY`

`DATABASE_URL` (Neon, with `sslmode=require`) and `GOOGLE_API_KEY` are entered in the
Render dashboard. The app runs without `GOOGLE_API_KEY`: the chat page then points to the
request form, and policy search uses keywords.

## Tests

`tests/test_web.py` drives the app with FastAPI's `TestClient` against the test database:
- sign-in, role gates, security headers and HEAD on `/healthz`;
- CSRF on every POST;
- customers see only their own orders and tickets;
- a return is decided, paid and idempotent;
- a damage claim waits for photos, and the upload decides it;
- verification re-checks a waiting refund;
- "Fill in the form from my message" fills the form, and the reading is stored on the ticket;
- the chat endpoint returns a reply, ticket cards and tool activity;
- an agent asks the customer a question, then approves a reshipment;
- the audit log and trace pages;
- a manager resolves the holiday conflict and saves a policy version.

The language model is replaced by a scripted fake, so these tests make no Gemini calls.
