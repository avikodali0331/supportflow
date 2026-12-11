# Rules engine

`supportflow/rules/` decides every support request. It is plain Python with no database,
network, language model or clock access: `decide(facts, policies)` takes a frozen snapshot
of the order and request plus the active policy versions, and returns a decision. The same
inputs always give the same decision.

The language model only turns a customer's message into a structured request (intent,
order, items, remedy). It never approves, denies or computes an amount. The requester's
identity comes from the server session, never from the model.

## Inputs and outputs

| Input (`model.py`) | Contents |
|---|---|
| `Request` | intent, signed-in customer, order lines (empty = all), remedy, POL-01 attestations, evidence kinds uploaded, when verification was first requested |
| `Order` | status, purchase / ship / delivery / last-tracking times, estimated delivery date, lines with price, freight and category policy class |
| `PriorTicket` | earlier tickets on the same order: intent, outcome, refund kind and amount, refunded lines |
| `Verification` | email verified, phone confirmed |
| `now` | from `supportflow/clock.py` (the fixed demo date, January 20, 2027) |
| `PolicySet` | the active version of each policy (its `params`) and the active precedence rules |

| Output (`Decision`) | Stored as |
|---|---|
| `outcome`: approve, deny, answer, escalate, evidence_pending, verification_pending | `support_tickets.status` / `outcome`, `audit_events.action` |
| `governing_policy`, `policies`, `policy_version_ids` | `audit_events.governing_policy_code`, `policy_codes`, `policy_version_ids` |
| `reason_codes`, `escalation_code` | `audit_events.reason_codes`, `support_tickets.escalation_code` |
| `checks` (the trace) | `audit_events.rule_trace` via `decision.rule_trace()` |
| `remedy_granted`, `refund_kind`, `refund_amount`, `line_amounts` | `support_tickets`, `ticket_items.requested_amount` |
| `respond_by` | evidence or verification deadline |
| `file_from` | POL-03: the first day a lost-shipment claim can be filed |
| `explanations` | the "Why" list on the customer's result page |

## How a decision is made

Every check that applies runs and becomes one row of the trace (rule, policies, value found,
result), as in the Trace mockup. Then the results combine:

1. Any check **denies**: deny. When several deny, the reason nobody could fix governs:
   unauthorized requester, then an already-refunded order, then a non-returnable category,
   then an expired window.
2. Else any check is **missing evidence**: wait for evidence (no one can decide without the
   photos, not even an agent).
3. Else any check **escalates**: send to an agent.
4. Else **verification** is missing: wait for it, up to 7 days.
5. Else approve (or answer, for status questions).

Running every check, rather than stopping at the first failure, gives agents the whole
picture. The exception is ownership: a request on another customer's order stops after that
check, so the trace and explanation reveal nothing about the order.

Approvals cite and explain every check. Other outcomes cite and explain only the checks that
stopped them, deciding check first, so a denial does not list what passed. A denial explains
only its denials: it is final, so it doesn't also ask for photos or mention an agent review.

## Checks by request type

| Intent | Checks, in order |
|---|---|
| any | route; requester owns the order (POL-05) |
| `order_status` | answer from order and tracking records, saying what is unknown (POL-07) |
| `return` | delivered with a date (POL-01; not yet delivered gives a status answer, POL-07); category returnable (POL-06); return window (POL-01, POL-09 for electronics, POL-08 for holiday orders); attestation (POL-01); then refund checks |
| `damage` | delivered with a date; window (POL-02 7 days, POL-09 14 for electronics); both photos (POL-02); no earlier damage claim (POL-02); R$ 500 automatic limit (POL-02); then refund checks for a refund remedy |
| `lost_shipment` | tracking shows delivered? then it is a dispute (POL-10 over POL-03); otherwise 15 days past the estimate (POL-03); then refund checks for a refund remedy |
| `disputed_delivery` | not delivered per tracking? then it is a lost-shipment claim; otherwise details and a delivery-area photo, then always an agent (POL-10, never refunded automatically) |
| `other` | requester owns the order, if one is named (POL-05); then an agent (`OUT_OF_SCOPE`) |
| refund checks | no full refund before, no line refunded twice, total within item prices, freight excluded (POL-04); another refund request in the last 30 days goes to an agent (POL-04); over R$ 1,000 needs email and phone verified (POL-05) |

Every number (windows, limits, thresholds, required evidence, the holiday period) comes from
the policy version's `params`. A manager saving a new version changes decisions without a
code change; `test_new_policy_version_changes_the_decision` proves it. One setting is fixed:
POL-04's `max_full_refunds` stays 1, because a line can be refunded only once, so a second full
refund could never pass anyway (the policy form doesn't offer it).

Only the earlier tickets of the order's owner count (POL-02's one damage claim, POL-04's repeat
review). A stranger's refused request on the same order doesn't count against the owner.

## Precedence

| Rule | Effect |
|---|---|
| POL-09 over POL-02 (electronics damage) | 14-day window; POL-02's photos and R$ 500 limit still apply; both cited, POL-09 governs |
| POL-09 over POL-01 (electronics return) | 14-day window instead of 30 |
| POL-02 over POL-01 (damage) | a late damage claim is denied, not treated as a return |
| POL-06 over POL-01 (non-returnable) | perishable goods, personalized items, digital products and gift cards can't be returned; damage claims still allowed |
| POL-10 over POL-03 (delivered, disputed) | a "never arrived" claim on a delivered order goes to an agent |
| POL-08 vs POL-01 (holiday returns, days 31-45) | **escalate** until a manager decides. If the manager saves "POL-08 wins", days 31-45 are approved when the other checks pass; "POL-01 wins" denies them. No rule at all also escalates. |

The engine reads the holiday and the two electronics rules from `policy_precedence`, so a manager
can change those. The other three record what the engine does in code; `set_precedence` refuses
to change them, since the change would have no effect.

## Interpretations the policy text leaves open

These are our choices where the policies are silent. Each one is tested.

- **Multi-item requests are decided as a whole.** If any requested item is non-returnable or
  outside its window, the request is denied and the explanation names the item; the
  customer can request the other items separately. An electronics item in the request
  applies the 14-day window to the whole request.
- **Unknown category on a damage claim** uses POL-02's 7 days. POL-06's "go to an agent"
  is about whether an item is *returnable*, which a damage claim doesn't depend on.
- **One source for the standard window.** POL-08 stores only its own window (45 days) and its
  holiday period; the standard window it extends is read from the active POL-01, so a manager who
  changes POL-01 changes the start of the conflict too. POL-08's window can't be saved shorter
  than POL-01's, and POL-01's can't be saved longer than POL-08's.
- **Holiday extension and electronics.** POL-08 extends the 30-day standard window; it does
  not extend POL-09's 14-day electronics window (POL-09 is the more specific policy).
- **Return or damage request on an order not yet delivered** gets a status answer (POL-07)
  instead of a denial: nothing is wrong with the request, it is just early.
- **Evidence deadline.** POL-02 doesn't give one; the engine sets `respond_by` from POL-05's
  verification deadline (7 days), so both deadlines move together.
- **"A second refund request within 30 days"** (POL-04) counts any earlier return, damage,
  lost-shipment or disputed-delivery ticket on the order created in the last 30 days.
- **Lost-shipment approvals have no reason code**: none of the schema's codes describes
  "lost"; the trace row records "N days past the estimate, threshold 15".

## Agent decisions

`resolve_by_agent` turns an agent's approve or deny on an escalated ticket into an outcome,
remedy and refund. Questions (status, other) are answered. Refunds still obey POL-04: no
second full refund, no line refunded twice, never above the item total. The decision
service and the history generator both call it.

## Not the engine's job

- **Idempotency** (POL-04 "retrying returns the existing result") is enforced by the decision
  service and the unique `idempotency_key` on tickets.
- **Concurrency**: two simultaneous full refunds are stopped by the database's
  `support_tickets_one_full_refund` index, whatever the engine said.
- **Writing** the ticket, items, refund and audit event in one transaction is the decision
  service's job.

## Tests

`tests/test_rules.py` builds orders from the demo scenarios in `supportflow/data/demo.py`,
with the same dates, prices and categories the demo accounts get, and checks:

- every demo scenario's outcome, governing policy and reason, plus invariants every decision
  must satisfy before it can be stored (outcome iff resolved, refund only on approval, cited
  policies have version IDs, reason codes are ones the schema accepts)
- the Trace and Result mockups check by check (POL-09, POL-02, POL-04; R$ 389.90; day 14 of 14)
- window edges: day 30 / 31 standard, day 14 / 15 electronics, day 30 / 45 / 46 holiday
- the Audit mockup's "can file from Jan 25" lost-shipment denial
- partial refunds never paying a line twice, and repeat requests going to an agent
- all three manager resolutions of the POL-08 conflict
- a new policy version changing a decision without code changes
- the engine's reason codes matching the schema's CHECK constraint exactly
