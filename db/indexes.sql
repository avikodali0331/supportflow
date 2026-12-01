-- SupportFlow performance indexes.
--
-- Applied after the bulk load (building an index once is much faster than maintaining it
-- row by row during COPY). Each index names the page query it serves; the benchmark
-- harness measures every one of them with and without the index.
--
-- Deliberately NOT indexed, because no page query needs them:
--   * order_items (product_id): nothing looks up orders by product. An index here would cost
--     ~25 MB and slow every insert for no reader.
--   * orders (status), orders (purchased_at) alone: no page filters all orders by these; the
--     customer's own orders are always reached through customer_id first.
--   * policy_embeddings: ~20 rows; an exact scan beats any vector index.

-- My orders (customer): WHERE customer_id = $1 ORDER BY purchased_at DESC.
-- Also serves the customer-history counts on the agent workspace.
CREATE INDEX orders_customer_recent ON orders (customer_id, purchased_at DESC);

-- Rules-engine evidence: prior refunds, damage claims and repeat requests on one order.
CREATE INDEX support_tickets_order ON support_tickets (order_id);

-- Support tickets list (customer): WHERE customer_id = $1 ORDER BY created_at DESC.
CREATE INDEX support_tickets_customer_recent ON support_tickets (customer_id, created_at DESC);

-- Escalation queue (agent): WHERE status = 'escalated' ORDER BY created_at.
-- Partial: escalated tickets are a small slice, so the index stays tiny.
CREATE INDEX support_tickets_escalated_queue ON support_tickets (created_at) WHERE status = 'escalated';

-- Decision trace and ticket history: WHERE ticket_id = $1 ORDER BY created_at.
CREATE INDEX audit_events_ticket ON audit_events (ticket_id, created_at);

-- Audit log (manager), newest first with keyset pagination: WHERE created_at < $cursor.
CREATE INDEX audit_events_recent ON audit_events (created_at DESC);

-- Audit log filter by policy: WHERE policy_codes @> ARRAY['POL-02'].
CREATE INDEX audit_events_policy_codes ON audit_events USING gin (policy_codes);

-- Chat history: WHERE conversation_id = $1 ORDER BY created_at.
CREATE INDEX messages_conversation ON messages (conversation_id, created_at);

-- Ticket notes and evidence on the workspace / ticket pages.
CREATE INDEX ticket_notes_ticket ON ticket_notes (ticket_id, created_at);
CREATE INDEX ticket_evidence_ticket ON ticket_evidence (ticket_id);

-- Similar past tickets (agent workspace): ORDER BY embedding <=> $1 LIMIT 5.
-- Cosine distance; Gemini embeddings are normalized before storage.
CREATE INDEX ticket_embeddings_hnsw ON ticket_embeddings USING hnsw (embedding vector_cosine_ops);
