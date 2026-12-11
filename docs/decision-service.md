# Decision service

`supportflow/decisions/` sits between the web app and the database. It loads the facts for a
request, asks the rules engine (`docs/rules-engine.md`) for a decision, and writes the
outcome. Each action is **one transaction**: the ticket, its items, the evidence, the
approved refund, the customer-facing reasons and the audit events are committed together or
not at all, so there is never a refund without a decided ticket and an audit entry.

| Action | Who | What it writes |
|---|---|---|
| `submit` | customer (form or chat) | ticket (stored `open`, then decided), items, evidence, request text, `received` / `classified` / decision audit events, pending payout if approved |
| `add_evidence` | the ticket's customer | evidence, then a re-check (`recheck` + decision events) |
| `record_verification` | customer | email/phone verification, then a re-check of every ticket waiting for it |
| `recheck_overdue` | a periodic job (none is scheduled: the demo date never advances, so no deadline passes) | re-checks tickets whose 7-day verification deadline passed; POL-05 sends them to an agent |
| `agent_decide` | agent or manager | resolves an escalated ticket: approve with a remedy, deny, or (questions) answer; agent note, `agent_decision` event |
| `request_info` | agent or manager | asks the customer a question on an escalated ticket: `agent_message` note (and an `agent_note` if the agent wrote one), `info_requested` event; the ticket stays escalated |
| `agent_reply` | agent or manager | answers a customer's reply on a ticket that isn't escalated: `agent_message` note only; the decision doesn't change (an escalated ticket uses `request_info` or `agent_decide`) |
| `customer_reply` | the ticket's customer | the customer's answer, as a `customer_reply` note |
| `save_policy_version` (`policy_admin.py`) | manager | deactivates the active version, inserts the new one (settings validated against the old ones), re-checks open tickets that cited the policy |
| `set_precedence` (`policy_admin.py`) | manager | replaces the precedence rule for a scope the engine reads (POL-08 vs POL-01 for holiday returns, or POL-09's two electronics rules) and re-checks open tickets that cited either policy |
| `execute_refund` / `retry_refund` | the web app pays right after an approval (`execute_refund`); `retry_refund` is for a payout worker (none runs: the demo's simulated provider always succeeds) | payout result and `refund_executed` / `refund_failed` events; a new attempt after a failure |

Identity always comes from the server session (`requester_customer_id`, `agent_user_id`),
never from the language model or the request body.

## Concurrency: lock the order first

Every action that decides starts with `SELECT ... FROM orders WHERE order_id = $1 FOR UPDATE`
(then the ticket, always in that order, so two actions can't deadlock). Two requests on the
same order are therefore decided one after the other, and the second sees the first one's
refund. `test_simultaneous_full_refunds_only_one_succeeds` starts two threads at the same
instant on the same order: one is approved, the other denied under POL-04.

The partial unique index `support_tickets_one_full_refund` is the backstop: even a writer
that skipped the lock could not commit a second full refund. Agents can't override POL-04
either: `agent_decide` refuses a refund that would pay an order twice.

Requests on different orders never wait for each other: the lock is one row.

What an agent's approval amounts to is decided by `supportflow.rules.resolve_by_agent`, a
pure function shared with the history generator, so generated agent decisions follow
exactly the rules the live app enforces.

## Idempotency

The client sends an idempotency key with each submission (one per form submit or chat
confirmation). The service stores it as `<customer_id>:<key>` in the unique
`support_tickets.idempotency_key` column. A retry with the same key returns the existing
ticket (`created = False`) and writes nothing; two concurrent retries resolve through
`INSERT ... ON CONFLICT DO NOTHING`. Prefixing the customer means one customer can never
retrieve another customer's ticket by guessing a key.

## Approval and payout are separate

An approval writes a `pending` row in `refund_transactions`. Paying it is a second step
(`execute_refund`):

1. read the pending payout;
2. call the payment provider with the payout's idempotency key, **outside any database
   transaction**, so a slow provider never holds row locks;
3. in one transaction, mark it succeeded or failed and write the audit event. Only a row
   still `pending` is updated, so a second worker can't record the result twice.

The provider returns the same answer for the same key, so a crash between steps 2 and 3 is
safe to retry. A failed payout is retried as attempt N+1 with a new key; the unique index
`refund_transactions_one_success` allows at most one success per ticket. The project has no
real payment provider: `SimulatedProvider` succeeds unless told to fail a key.

## Connections must be autocommit

The service wraps each action in `conn.transaction()`. With psycopg that is a real
BEGIN/COMMIT only when no transaction is already open; on a default (non-autocommit)
connection, any earlier SELECT opens one implicitly and the block becomes a savepoint, so
the writes stay uncommitted and the order row stays locked. `supportflow.db.connect()`
returns autocommit connections, and every action refuses any other kind.

## Timestamps

All timestamps (`created_at`, `decided_at`, audit `created_at`, payout `completed_at`) are
written from the demo clock (`supportflow/clock.py`), not the database's `now()`, so a
ticket created during the demo is dated January 20, 2027, consistent with the orders.

## Query cost at 1M orders

Loading the facts for one request is a few primary-key or indexed lookups. Measured on the
full build (local Docker PostgreSQL 17):

| Query | Plan | Time |
|---|---|---|
| lock the order | Index Scan on `orders_pkey` + LockRows | ~3 ms (cold) |
| order lines with product and category | Index Scans on `order_items_pkey`, `products_pkey`, `categories_pkey` | ~2.6 ms |
| earlier tickets on the order | `support_tickets_order` (Seq Scan while the table is empty) | < 1 ms |

## Tests

`tests/test_decisions.py` creates a throwaway database (`supportflow_test`, or
`TEST_DATABASE_URL`) with the real schema, policies and categories, and inserts
demo-scenario orders per test. It is skipped when PostgreSQL isn't running. It covers:

- the Trace mockup end to end (ticket, item, evidence, payout, reasons, audit events with
  policy version IDs 9, 2, 4)
- idempotent retries; two simultaneous full refunds on one order
- a stranger's request (denied, no items or payout, no order details in the reasons)
- evidence upload and verification completion re-checking a waiting ticket; the 7-day
  verification deadline escalating
- agent decisions: replacement on an escalated claim, customers can't decide, resolved
  tickets can't be decided again, agents can't refund an order twice
- a failed payout, a retry, and exactly one success
- non-autocommit connections refused
