"""Every SQL statement a page runs, by name.

Kept in one place so the scale benchmark can EXPLAIN exactly what the pages execute
(`supportflow/bench`). Parameters are named (%(name)s); each page passes a dict.
Customer pages first find the order or ticket with the signed-in customer's ID from the session
(ORDER_FOR_CUSTOMER, `common.find_ticket`); the queries for its lines, notes and photos then
filter by that order or ticket.
"""

# --------------------------------------------------------------------------- sign-in

SIGN_IN = """
SELECT user_id, role::text, display_name, customer_id, password_hash FROM app_users
WHERE lower(email) = lower(%(email)s) ORDER BY user_id LIMIT 1
"""

# The sign-in page's list of demo customer accounts, without the presenter's.
CLASS_ACCOUNTS = """
SELECT display_name, email FROM app_users
WHERE role = 'customer' AND lower(email) <> %(presenter)s ORDER BY display_name
"""

# --------------------------------------------------------------------------- customer

# The items on ticket t's order, in line order.
PRODUCTS = """(SELECT string_agg(p.name, ', ' ORDER BY oi.line_no)
        FROM order_items oi JOIN products p USING (product_id) WHERE oi.order_id = t.order_id)"""

# An agent asked something on ticket t that the customer hasn't answered yet.
AWAITING_REPLY = """(t.status <> 'resolved' AND coalesce((SELECT max(note_id) FROM ticket_notes n
           WHERE n.ticket_id = t.ticket_id AND n.kind = 'agent_message'), 0)
         > coalesce((SELECT max(note_id) FROM ticket_notes n
           WHERE n.ticket_id = t.ticket_id AND n.kind = 'customer_reply'), 0))"""

CUSTOMER_ORDERS = """
SELECT o.order_id, o.purchased_at, o.shipped_at, o.delivered_at, o.estimated_delivery_date,
       o.status::text AS status, i.names, i.lines, i.total, i.freight, i.category, i.policy_class,
       r.refunded, r.refunded_at, tk.ticket_id, tk.status AS ticket_status, tk.outcome AS ticket_outcome,
       tk.remedy_granted AS ticket_remedy, tk.awaiting_reply AS ticket_awaiting_reply, tk.intent AS ticket_intent
FROM orders o
CROSS JOIN LATERAL (
    SELECT array_agg(p.name ORDER BY oi.line_no) AS names, count(*) AS lines, sum(oi.price) AS total,
           sum(oi.freight) AS freight, (array_agg(c.name_en ORDER BY oi.line_no))[1] AS category,
           (array_agg(c.policy_class::text ORDER BY oi.line_no))[1] AS policy_class
    FROM order_items oi JOIN products p USING (product_id) LEFT JOIN categories c USING (category_id)
    WHERE oi.order_id = o.order_id) i
LEFT JOIN LATERAL (
    SELECT sum(t.refund_amount) AS refunded, max(t.decided_at) AS refunded_at
    FROM support_tickets t WHERE t.order_id = o.order_id AND t.refund_amount IS NOT NULL) r ON true
LEFT JOIN LATERAL (
    SELECT t.ticket_id, t.status::text AS status, t.outcome::text AS outcome, t.intent::text AS intent,
           t.remedy_granted::text AS remedy_granted, """ + AWAITING_REPLY + """ AS awaiting_reply
    FROM support_tickets t WHERE t.order_id = o.order_id AND t.customer_id = o.customer_id
    ORDER BY t.created_at DESC, t.ticket_id DESC LIMIT 1) tk ON true
WHERE o.customer_id = %(customer_id)s
  AND (%(before_ts)s::timestamptz IS NULL OR (o.purchased_at, o.order_id) < (%(before_ts)s, %(before_id)s))
ORDER BY o.purchased_at DESC, o.order_id DESC
LIMIT %(limit)s
"""

CUSTOMER_TICKETS = """
SELECT t.ticket_id, t.order_id, t.intent::text AS intent, t.status::text AS status, t.outcome::text AS outcome,
       t.remedy_granted::text AS remedy_granted, t.refund_amount, t.created_at, t.channel,
       """ + PRODUCTS + """ AS products,
       """ + AWAITING_REPLY + """ AS awaiting_reply
FROM support_tickets t
WHERE t.customer_id = %(customer_id)s
ORDER BY t.created_at DESC, t.ticket_id DESC
LIMIT %(limit)s
"""

CUSTOMER_VERIFICATION = """
SELECT email_verified_at, phone_confirmed_at FROM customer_verification WHERE customer_id = %(customer_id)s
"""

ORDER_FOR_CUSTOMER = """
SELECT o.order_id, o.customer_id, o.purchased_at, o.shipped_at, o.delivered_at, o.last_tracking_at,
       o.estimated_delivery_date, o.status::text AS status
FROM orders o WHERE o.order_id = %(order_id)s AND o.customer_id = %(customer_id)s
"""

ORDER_LINES = """
SELECT oi.line_no, p.name AS product, oi.price, oi.freight, coalesce(c.name_en, 'unknown') AS category,
       coalesce(c.policy_class::text, 'unknown') AS policy_class,
       (SELECT coalesce(sum(ti.requested_amount), 0) FROM ticket_items ti JOIN support_tickets t USING (ticket_id)
        WHERE ti.order_id = oi.order_id AND ti.line_no = oi.line_no AND t.refund_amount IS NOT NULL
          AND ti.approved_amount > 0) AS refunded
FROM order_items oi JOIN products p USING (product_id) LEFT JOIN categories c USING (category_id)
WHERE oi.order_id = %(order_id)s
ORDER BY oi.line_no
"""

OTHER_ORDER_PRODUCTS = """
SELECT o.order_id, p.name AS product
FROM orders o JOIN order_items oi USING (order_id) JOIN products p USING (product_id)
WHERE o.customer_id = %(customer_id)s AND o.order_id <> %(order_id)s
ORDER BY o.purchased_at DESC, o.order_id DESC, oi.line_no
LIMIT 200
"""

ORDER_TICKETS = """
SELECT t.ticket_id, t.intent::text AS intent, t.status::text AS status, t.outcome::text AS outcome,
       t.refund_amount, t.remedy_granted::text AS remedy_granted, t.created_at
FROM support_tickets t WHERE t.order_id = %(order_id)s ORDER BY t.created_at, t.ticket_id
"""

TICKET = """
SELECT t.ticket_id, t.customer_id, t.order_id, t.conversation_id, t.created_at, t.decided_at, t.respond_by,
       t.channel, t.intent::text AS intent, t.remedy_requested::text AS remedy_requested,
       t.status::text AS status, t.outcome::text AS outcome, t.remedy_granted::text AS remedy_granted,
       t.refund_kind::text AS refund_kind, t.refund_amount, t.attested_unused, t.attested_packaging,
       t.escalation_code, t.decided_by, d.display_name AS decided_by_name,
       c.full_name AS customer_name, c.city, c.state
FROM support_tickets t
JOIN customers c USING (customer_id)
LEFT JOIN app_users d ON d.user_id = t.decided_by
WHERE t.ticket_id = %(ticket_id)s
"""

TICKET_ITEMS = """
SELECT ti.line_no, p.name AS product, ti.requested_amount, ti.approved_amount
FROM ticket_items ti JOIN order_items oi USING (order_id, line_no) JOIN products p USING (product_id)
WHERE ti.ticket_id = %(ticket_id)s ORDER BY ti.line_no
"""

TICKET_NOTES = """
SELECT n.note_id, n.kind, n.body, n.created_at, u.display_name AS author, u.role::text AS author_role
FROM ticket_notes n LEFT JOIN app_users u ON u.user_id = n.author_user_id
WHERE n.ticket_id = %(ticket_id)s ORDER BY n.created_at, n.note_id
"""

TICKET_EVIDENCE = """
SELECT e.evidence_id, e.kind, e.file_name, e.content_type, e.size_bytes, e.uploaded_at,
       f.evidence_id IS NOT NULL AS has_image
FROM ticket_evidence e LEFT JOIN ticket_evidence_files f USING (evidence_id)
WHERE e.ticket_id = %(ticket_id)s ORDER BY e.uploaded_at, e.evidence_id
"""

# One stored photo, with the customer it belongs to (the page checks who may see it).
EVIDENCE_IMAGE = """
SELECT f.image, t.customer_id
FROM ticket_evidence_files f JOIN ticket_evidence e USING (evidence_id) JOIN support_tickets t USING (ticket_id)
WHERE f.evidence_id = %(evidence_id)s
"""

TICKET_EVENTS = """
SELECT a.event_id, a.created_at, a.action, a.actor_user_id, u.display_name AS actor, u.role::text AS actor_role,
       a.governing_policy_code, a.policy_codes, a.policy_version_ids, a.reason_codes, a.rule_trace
FROM audit_events a LEFT JOIN app_users u ON u.user_id = a.actor_user_id
WHERE a.ticket_id = %(ticket_id)s ORDER BY a.created_at, a.event_id
"""

TICKET_PAYOUTS = """
SELECT attempt, amount, status::text AS status, created_at, completed_at, failure_reason
FROM refund_transactions WHERE ticket_id = %(ticket_id)s ORDER BY attempt
"""

# --------------------------------------------------------------------------- agent

QUEUE = """
SELECT t.ticket_id, t.created_at, t.order_id, t.intent::text AS intent, t.escalation_code,
       c.full_name AS customer, esc.created_at AS escalated_at, esc.governing_policy_code, esc.policy_codes,
       """ + PRODUCTS + """ AS products,
       (SELECT sum(requested_amount) FROM ticket_items ti WHERE ti.ticket_id = t.ticket_id) AS amount,
       -- For staff: the rule checks that escalated it (worded by format.queue_reason),
       -- not the sentence the customer was shown.
       (SELECT jsonb_agg(ch) FROM jsonb_array_elements(esc.rule_trace->'checks') ch
        WHERE ch->>'result' = 'escalate') AS escalated_checks,
       EXISTS (SELECT 1 FROM ticket_notes n WHERE n.ticket_id = t.ticket_id AND n.kind = 'customer_reply'
               AND n.created_at > coalesce((SELECT max(created_at) FROM ticket_notes m
                   WHERE m.ticket_id = t.ticket_id AND m.kind = 'agent_message'), '-infinity')) AS customer_replied
FROM support_tickets t
JOIN customers c USING (customer_id)
LEFT JOIN LATERAL (
    SELECT created_at, governing_policy_code, policy_codes, rule_trace FROM audit_events a
    WHERE a.ticket_id = t.ticket_id AND a.action = 'escalate' ORDER BY a.event_id DESC LIMIT 1) esc ON true
WHERE t.status = 'escalated' AND (%(code)s::text IS NULL OR t.escalation_code = %(code)s)
ORDER BY coalesce(esc.created_at, t.created_at), t.ticket_id      -- longest waiting first
LIMIT 200
"""

REPLIES_WAITING = """
SELECT t.ticket_id, t.order_id, t.intent::text AS intent, t.status::text AS status, t.outcome::text AS outcome,
       c.full_name AS customer, r.body AS reply, r.created_at AS replied_at
FROM support_tickets t
JOIN customers c USING (customer_id)
JOIN LATERAL (SELECT body, created_at FROM ticket_notes n WHERE n.ticket_id = t.ticket_id AND n.kind = 'customer_reply'
              ORDER BY n.note_id DESC LIMIT 1) r ON true
WHERE t.status <> 'escalated'
  AND r.created_at > coalesce((SELECT max(created_at) FROM ticket_notes m
                               WHERE m.ticket_id = t.ticket_id AND m.kind = 'agent_message'), '-infinity')
ORDER BY r.created_at
LIMIT 50
"""

QUEUE_COUNTS = """
SELECT escalation_code, count(*) FROM support_tickets WHERE status = 'escalated' GROUP BY 1 ORDER BY 2 DESC
"""

SUMMARY_BY_MODEL = """
SELECT 1 FROM llm_calls WHERE ticket_id = %(ticket_id)s AND purpose = 'summary' AND ok LIMIT 1
"""

TICKET_HAS_EMBEDDING = """
SELECT 1 FROM ticket_embeddings WHERE ticket_id = %(ticket_id)s AND model = %(model)s
"""

INSERT_TICKET_EMBEDDING = """
INSERT INTO ticket_embeddings (ticket_id, model, embedding) VALUES (%(ticket_id)s, %(model)s, %(embedding)s::halfvec)
ON CONFLICT (ticket_id) DO NOTHING
"""

# How each similar past ticket (supportflow.ai.embeddings.SIMILAR_TICKETS_SQL) was decided.
SIMILAR_TICKET_DETAILS = """
SELECT t.ticket_id, t.decided_by IS NOT NULL AS by_agent, t.remedy_granted::text AS remedy,
       -- For staff: the rule checks that stopped an automatic approval, from the latest engine decision.
       (SELECT string_agg((ch->>'label') || ': ' || (ch->>'found'), '; ')
        FROM (SELECT rule_trace FROM audit_events a WHERE a.ticket_id = t.ticket_id AND a.rule_trace IS NOT NULL
              ORDER BY a.event_id DESC LIMIT 1) d,
             jsonb_array_elements(d.rule_trace->'checks') ch
        WHERE ch->>'result' NOT IN ('pass', 'info')) AS reason
FROM support_tickets t WHERE t.ticket_id = ANY(%(ids)s)
"""

CUSTOMER_HISTORY = """
SELECT (SELECT count(*) FROM orders WHERE customer_id = %(customer_id)s) AS orders,
       (SELECT count(*) FROM support_tickets WHERE customer_id = %(customer_id)s
          AND refund_amount IS NOT NULL AND ticket_id <> %(ticket_id)s) AS refunds,
       (SELECT coalesce(sum(refund_amount), 0) FROM support_tickets WHERE customer_id = %(customer_id)s
          AND ticket_id <> %(ticket_id)s) AS refunded_total,
       (SELECT count(*) FROM support_tickets WHERE customer_id = %(customer_id)s
          AND intent = 'disputed_delivery' AND ticket_id <> %(ticket_id)s) AS disputes,
       (SELECT count(*) FROM support_tickets WHERE customer_id = %(customer_id)s
          AND ticket_id <> %(ticket_id)s) AS tickets
"""

POLICY_VERSIONS_BY_ID = """
SELECT v.policy_version_id, p.code, p.title, v.version, v.body, v.is_active
FROM policy_versions v JOIN policies p USING (policy_id)
WHERE v.policy_version_id = ANY(%(ids)s) ORDER BY p.code
"""

# --------------------------------------------------------------------------- manager

ACTIVE_POLICIES = """
SELECT p.code, p.title, v.policy_version_id, v.version, v.body, v.params, v.created_at, u.display_name AS created_by,
       EXISTS (SELECT 1 FROM policy_embeddings e WHERE e.policy_version_id = v.policy_version_id) AS indexed
FROM policies p JOIN policy_versions v ON v.policy_id = p.policy_id AND v.is_active
LEFT JOIN app_users u ON u.user_id = v.created_by
ORDER BY p.code
"""

POLICY_HISTORY = """
SELECT v.version, v.is_active, v.created_at, v.params, u.display_name AS created_by,
       (SELECT count(*) FROM audit_events a
        WHERE a.policy_codes @> ARRAY[p.code]                  -- narrows through the GIN index
          AND a.policy_version_ids @> ARRAY[v.policy_version_id]) AS decisions
FROM policy_versions v JOIN policies p USING (policy_id) LEFT JOIN app_users u ON u.user_id = v.created_by
WHERE p.code = %(code)s ORDER BY v.version DESC
"""

ACTIVE_POLICY_PARAMS = """
SELECT v.params FROM policy_versions v JOIN policies p USING (policy_id) WHERE p.code = %(code)s AND v.is_active
"""

CONFLICT_WAITING = """
SELECT ticket_id FROM support_tickets
WHERE status = 'escalated' AND escalation_code = 'POLICY_CONFLICT' ORDER BY ticket_id
"""

PRECEDENCE = """
SELECT r.precedence_id, a.code AS policy, b.code AS over, r.scope, r.resolution, r.note, r.is_active,
       r.created_at, u.display_name AS created_by
FROM policy_precedence r JOIN policies a ON a.policy_id = r.policy_id JOIN policies b ON b.policy_id = r.over_policy_id
LEFT JOIN app_users u ON u.user_id = r.created_by
WHERE r.is_active OR %(all)s
ORDER BY r.is_active DESC, r.precedence_id
"""

# Decision events only (not 'received', 'recheck' or payouts). Keyset pagination on
# (created_at, event_id), which audit_events_recent serves; policy filter uses the GIN index.
# The number search finds the tickets first (ARRAY(...) runs once, through the ticket and
# order indexes), then their events through audit_events_ticket. Written as
# `ticket_id = N OR order_id = N` it spans two tables, so no index applies and the planner
# walks every decision (24 ms at 1M orders, against 0.12 ms; docs/scale-report.md).
AUDIT_LOG = """
SELECT a.event_id, a.created_at, a.ticket_id, t.order_id, t.intent::text AS intent, a.action,
       a.governing_policy_code, a.policy_codes, a.reason_codes, a.actor_user_id, u.display_name AS actor,
       a.rule_trace->>'decision' AS agent_outcome, a.rule_trace->>'refund_amount' AS refund_amount,
       a.rule_trace->>'remedy' AS agent_remedy, (a.rule_trace->>'file_from')::date AS file_from
FROM audit_events a
JOIN support_tickets t USING (ticket_id)
LEFT JOIN app_users u ON u.user_id = a.actor_user_id
WHERE a.action = ANY(%(actions)s)
  AND (%(policy)s::text IS NULL OR a.policy_codes @> ARRAY[%(policy)s::text])
  AND (%(by)s::text IS NULL OR (%(by)s = 'rules') = (a.actor_user_id IS NULL))
  AND (%(agent_outcome)s::text IS NULL OR a.action <> 'agent_decision' OR a.rule_trace->>'decision' = %(agent_outcome)s)
  AND (%(number)s::integer IS NULL OR a.ticket_id = ANY (ARRAY(
        SELECT ticket_id FROM support_tickets WHERE ticket_id = %(number)s OR order_id = %(number)s)))
  AND (%(before_ts)s::timestamptz IS NULL OR (a.created_at, a.event_id) < (%(before_ts)s, %(before_id)s))
ORDER BY a.created_at DESC, a.event_id DESC
LIMIT %(limit)s
"""

AUDIT_SUMMARY = """
SELECT count(*) FILTER (WHERE action IN ('auto_approve', 'auto_deny', 'auto_answer')) AS by_rules,
       count(*) FILTER (WHERE action = 'agent_decision') AS by_agents,
       count(*) FILTER (WHERE created_at >= %(since)s AND action IN ('auto_approve', 'auto_deny', 'auto_answer',
                                                                      'agent_decision')) AS last_7_days
FROM audit_events
"""

# --------------------------------------------------------------------------- chat

CHAT_MESSAGES = """
SELECT m.message_id, m.sender, m.body, m.tool_calls, m.created_at
FROM messages m JOIN conversations c USING (conversation_id)
WHERE m.conversation_id = %(conversation_id)s AND c.customer_id = %(customer_id)s
ORDER BY m.created_at, m.message_id
"""

# The chat behind a ticket, for the agent: the conversation up to the reply that confirmed this
# ticket (or, for tickets without one, up to when the ticket was made), newest last. Later chat
# about other things is left out. At most %(limit)s messages; the caller shows them oldest first.
TICKET_CHAT = """
WITH upto AS (
    SELECT min(m.message_id) AS last_id FROM messages m
    WHERE m.conversation_id = %(conversation_id)s
      AND m.tool_calls @> jsonb_build_array(jsonb_build_object(
              'name', %(confirmed)s::text, 'result', jsonb_build_object('ticket_id', %(ticket_id)s::int))))
SELECT m.message_id, m.sender, m.body, m.created_at, u.display_name AS author
FROM messages m CROSS JOIN upto LEFT JOIN app_users u ON u.user_id = m.sender_user_id
WHERE m.conversation_id = %(conversation_id)s AND m.sender <> 'system'
  AND CASE WHEN upto.last_id IS NOT NULL THEN m.message_id <= upto.last_id
           ELSE m.created_at <= %(created_at)s END
ORDER BY m.created_at DESC, m.message_id DESC
LIMIT %(limit)s
"""

HOW_DECISIONS = """
SELECT count(*) FILTER (WHERE status = 'resolved' AND decided_by IS NULL) AS by_rules,
       count(*) FILTER (WHERE status = 'resolved' AND decided_by IS NOT NULL) AS by_agents,
       count(*) FILTER (WHERE status = 'escalated') AS waiting,
       count(*) FILTER (WHERE status IN ('evidence_pending', 'verification_pending')) AS on_hold,
       (SELECT count(*) FROM policy_embeddings) AS policy_vectors,
       (SELECT count(*) FROM ticket_embeddings) AS ticket_vectors
FROM support_tickets
"""

# A chat proposal's ticket, for the card that replaces its Submit button.
TICKET_STATE = """
SELECT status::text, outcome::text, intent::text FROM support_tickets WHERE ticket_id = %(ticket_id)s
"""

HOW_MODEL_CALLS = """
SELECT purpose, count(*) AS calls, count(*) FILTER (WHERE ok) AS ok, round(avg(latency_ms) FILTER (WHERE ok)) AS ms
FROM llm_calls GROUP BY purpose
"""
