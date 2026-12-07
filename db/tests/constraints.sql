-- Constraint tests: each block tries something the schema must refuse and fails loudly if
-- the database accepts it. Runs inside one transaction and rolls back. The fixtures use fixed
-- ids, so run it on an empty database with schema.sql (and indexes.sql) applied.
--
--   psql -v ON_ERROR_STOP=1 -f db/tests/constraints.sql

BEGIN;

-- Fixtures -------------------------------------------------------------------
INSERT INTO categories (category_id, name_source, name_en, policy_class)
VALUES (1, 'eletronicos', 'electronics', 'electronics');
INSERT INTO products (product_id, category_id, name) VALUES (1, 1, 'Wireless headphones');
INSERT INTO customers (customer_id, created_at, full_name, email)
VALUES (1, now(), 'Mariana Souza', 'mariana@example.test'),
       (2, now(), 'Lucas Pereira', 'lucas@example.test');
INSERT INTO orders (order_id, customer_id, purchased_at, shipped_at, delivered_at, estimated_delivery_date, status)
VALUES (10, 1, '2026-11-01', '2026-11-02', '2026-11-06', '2026-11-12', 'delivered'),
       (11, 1, '2026-11-03', NULL, NULL, '2026-11-15', 'processing');
INSERT INTO order_items (order_id, line_no, product_id, price, freight)
VALUES (10, 1, 1, 200.00, 10.00), (10, 2, 1, 189.90, 8.40), (11, 1, 1, 50.00, 5.00);
INSERT INTO app_users (user_id, email, password_hash, role, display_name, customer_id)
VALUES (1, 'mariana@example.test', 'x', 'customer', 'Mariana Souza', 1),
       (2, 'rafael@example.test', 'x', 'agent', 'Rafael Lima', NULL);
INSERT INTO policies (policy_id, code, title) VALUES (1, 'POL-01', 'Standard return window'),
                                                     (8, 'POL-08', 'Holiday extension');
INSERT INTO policy_versions (policy_id, version, body, is_active) VALUES (1, 1, 'v1', true);
INSERT INTO support_tickets (ticket_id, customer_id, order_id, channel, intent, status, outcome,
                             remedy_granted, refund_kind, refund_amount, idempotency_key)
VALUES (100, 1, 10, 'form', 'damage', 'resolved', 'approved', 'refund', 'full', 389.90, 'req-100');
INSERT INTO audit_events (event_id, ticket_id, action, policy_codes, reason_codes)
VALUES (1, 100, 'auto_approve', '{POL-09,POL-02}', '{WITHIN_RETURN_WINDOW}');

-- Tests ----------------------------------------------------------------------
DO $$
BEGIN
    -- 1. POL-04: a second full refund on the same order is impossible.
    BEGIN
        INSERT INTO support_tickets (customer_id, order_id, channel, intent, status, outcome,
                                     remedy_granted, refund_kind, refund_amount)
        VALUES (1, 10, 'chat', 'return', 'resolved', 'approved', 'refund', 'full', 389.90);
        RAISE EXCEPTION 'TEST FAILED: second full refund on order 10 accepted';
    EXCEPTION WHEN unique_violation THEN RAISE NOTICE 'ok 1: second full refund rejected';
    END;

    -- 2. Partial refunds on the same order are allowed (the cap is enforced by the engine).
    INSERT INTO support_tickets (customer_id, order_id, channel, intent, status, outcome,
                                 remedy_granted, refund_kind, refund_amount)
    VALUES (1, 11, 'form', 'return', 'resolved', 'approved', 'refund', 'partial', 20.00),
           (1, 11, 'form', 'return', 'resolved', 'approved', 'refund', 'partial', 10.00);
    RAISE NOTICE 'ok 2: two partial refunds accepted';

    -- 3. A refund amount on a ticket that was not approved.
    BEGIN
        INSERT INTO support_tickets (customer_id, order_id, channel, intent, status, outcome,
                                     refund_kind, refund_amount)
        VALUES (1, 11, 'form', 'return', 'resolved', 'denied', 'partial', 5.00);
        RAISE EXCEPTION 'TEST FAILED: refund on a denied ticket accepted';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'ok 3: refund on denied ticket rejected';
    END;

    -- 4. An outcome on an unresolved ticket.
    BEGIN
        INSERT INTO support_tickets (customer_id, order_id, channel, intent, status, outcome)
        VALUES (1, 11, 'form', 'return', 'escalated', 'denied');
        RAISE EXCEPTION 'TEST FAILED: outcome on escalated ticket accepted';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'ok 4: outcome requires resolved status';
    END;

    -- 5. A ticket line that belongs to a different order than the ticket.
    BEGIN
        INSERT INTO ticket_items (ticket_id, order_id, line_no, requested_amount)
        VALUES (100, 11, 1, 50.00);
        RAISE EXCEPTION 'TEST FAILED: ticket line from another order accepted';
    EXCEPTION WHEN foreign_key_violation THEN RAISE NOTICE 'ok 5: ticket line must match ticket order';
    END;

    -- 6. Approved amount above the requested amount.
    BEGIN
        INSERT INTO ticket_items (ticket_id, order_id, line_no, requested_amount, approved_amount)
        VALUES (100, 10, 1, 200.00, 250.00);
        RAISE EXCEPTION 'TEST FAILED: approved > requested accepted';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'ok 6: approved amount capped by request';
    END;

    -- 7. Audit events cannot be edited.
    BEGIN
        UPDATE audit_events SET action = 'auto_deny' WHERE event_id = 1;
        RAISE EXCEPTION 'TEST FAILED: audit update accepted';
    EXCEPTION WHEN insufficient_privilege THEN RAISE NOTICE 'ok 7: audit update blocked';
    END;

    -- 8. Audit events cannot be deleted without the explicit purge setting.
    BEGIN
        DELETE FROM audit_events WHERE event_id = 1;
        RAISE EXCEPTION 'TEST FAILED: audit delete accepted';
    EXCEPTION WHEN insufficient_privilege THEN RAISE NOTICE 'ok 8: audit delete blocked';
    END;

    -- 9. Unknown reason codes are refused.
    BEGIN
        INSERT INTO audit_events (ticket_id, action, reason_codes) VALUES (100, 'escalate', '{MADE_UP}');
        RAISE EXCEPTION 'TEST FAILED: unknown reason code accepted';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'ok 9: unknown reason code rejected';
    END;

    -- 10. Shipped before purchased (Olist has 166 of these; the pipeline must clean them).
    BEGIN
        INSERT INTO orders (customer_id, purchased_at, shipped_at, estimated_delivery_date, status)
        VALUES (1, '2026-11-05', '2026-11-01', '2026-11-20', 'shipped');
        RAISE EXCEPTION 'TEST FAILED: shipped before purchase accepted';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'ok 10: shipped-before-purchase rejected';
    END;

    -- 11. Staff accounts cannot be linked to a customer; customer accounts must be.
    BEGIN
        INSERT INTO app_users (email, password_hash, role, display_name, customer_id)
        VALUES ('ana@example.test', 'x', 'manager', 'Ana Costa', 2);
        RAISE EXCEPTION 'TEST FAILED: manager linked to customer accepted';
    EXCEPTION WHEN check_violation THEN RAISE NOTICE 'ok 11: role/customer link enforced';
    END;

    -- 12. Emails are unique regardless of case.
    BEGIN
        INSERT INTO customers (created_at, full_name, email) VALUES (now(), 'Dup', 'MARIANA@example.test');
        RAISE EXCEPTION 'TEST FAILED: duplicate email (case) accepted';
    EXCEPTION WHEN unique_violation THEN RAISE NOTICE 'ok 12: email unique ignoring case';
    END;

    -- 13. Only one active version per policy.
    BEGIN
        INSERT INTO policy_versions (policy_id, version, body, is_active) VALUES (1, 2, 'v2', true);
        RAISE EXCEPTION 'TEST FAILED: second active policy version accepted';
    EXCEPTION WHEN unique_violation THEN RAISE NOTICE 'ok 13: one active version per policy';
    END;

    -- 14. One active precedence rule per policy pair and scope, in either order.
    INSERT INTO policy_precedence (policy_id, over_policy_id, scope, resolution)
    VALUES (8, 1, 'holiday_return', 'escalate');
    BEGIN
        INSERT INTO policy_precedence (policy_id, over_policy_id, scope, resolution)
        VALUES (1, 8, 'holiday_return', 'prefer');
        RAISE EXCEPTION 'TEST FAILED: conflicting precedence rule accepted';
    EXCEPTION WHEN unique_violation THEN RAISE NOTICE 'ok 14: one active precedence rule per pair';
    END;

    -- 15. A retried request with the same idempotency key cannot create a second ticket.
    BEGIN
        INSERT INTO support_tickets (customer_id, order_id, channel, intent, idempotency_key)
        VALUES (1, 10, 'form', 'damage', 'req-100');
        RAISE EXCEPTION 'TEST FAILED: duplicate idempotency key accepted';
    EXCEPTION WHEN unique_violation THEN RAISE NOTICE 'ok 15: idempotency key unique';
    END;

    -- 16. At most one successful payout per ticket.
    INSERT INTO refund_transactions (ticket_id, attempt, amount, status, idempotency_key)
    VALUES (100, 1, 389.90, 'failed', 'pay-100-1'), (100, 2, 389.90, 'succeeded', 'pay-100-2');
    BEGIN
        INSERT INTO refund_transactions (ticket_id, attempt, amount, status, idempotency_key)
        VALUES (100, 3, 389.90, 'succeeded', 'pay-100-3');
        RAISE EXCEPTION 'TEST FAILED: second successful payout accepted';
    EXCEPTION WHEN unique_violation THEN RAISE NOTICE 'ok 16: one successful payout per ticket';
    END;

    -- 17. Embeddings must have exactly 768 dimensions.
    BEGIN
        INSERT INTO ticket_embeddings (ticket_id, model, embedding) VALUES (100, 'test', '[1,2,3]');
        RAISE EXCEPTION 'TEST FAILED: 3-dimension embedding accepted';
    EXCEPTION WHEN data_exception THEN RAISE NOTICE 'ok 17: embedding dimension enforced';
    END;
END $$;

-- 18. A session that opts in (manual maintenance) can purge audit rows.
SET LOCAL supportflow.allow_audit_purge = 'on';
DELETE FROM audit_events WHERE event_id = 1;
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM audit_events WHERE event_id = 1) THEN
        RAISE EXCEPTION 'TEST FAILED: opted-in purge did not delete';
    END IF;
    RAISE NOTICE 'ok 18: opted-in purge works';
END $$;

ROLLBACK;
