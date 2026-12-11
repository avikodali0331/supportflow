-- Size probe: fills the large tables with 1M orders / ~1.1M items of throwaway data shaped
-- like the real load, builds the indexes, and reports size per table. Written to check the
-- schema would fit the free tier before the real generator existed (kept as that record; the
-- build report now gives the real sizes). Destroys data: run only on a scratch database.
--
--   psql -v ON_ERROR_STOP=1 -f db/tests/size_probe.sql

\timing on

-- IDs are explicit (as in the real loader), so earlier sequence use cannot shift them.
INSERT INTO categories (category_id, name_source, name_en, policy_class)
SELECT g, 'cat_' || g, 'category ' || g, 'standard' FROM generate_series(1, 75) g;

INSERT INTO products (product_id, category_id, name, olist_product_id)
SELECT g, 1 + (g % 75), 'Product ' || g,
       CASE WHEN g <= 32951 THEN md5(g::text) END
FROM generate_series(1, 33000) g;

INSERT INTO customers (customer_id, created_at, full_name, email, phone, city, state, olist_customer_unique_id)
SELECT g, now() - (g % 900) * interval '1 day', 'Customer Name ' || g, 'customer' || g || '@example.test',
       '+55 11 9' || lpad(g::text, 8, '0'), 'sao paulo', 'SP',
       CASE WHEN g <= 96096 THEN md5('c' || g) END
FROM generate_series(1, 200000) g;

INSERT INTO orders (order_id, customer_id, purchased_at, shipped_at, delivered_at, last_tracking_at,
                    estimated_delivery_date, status, olist_order_id)
SELECT g, 1 + (g % 200000),
       t, t + interval '2 days', t + interval '9 days', NULL,
       (t + interval '14 days')::date, 'delivered',
       CASE WHEN g <= 99441 THEN md5('o' || g) END
FROM generate_series(1, 1000000) g,
     LATERAL (SELECT now() - (g % 800) * interval '1 day' AS t) x;

INSERT INTO order_items (order_id, line_no, product_id, price, freight)
SELECT o, 1, 1 + (o % 33000), 120.65, 19.99 FROM generate_series(1, 1000000) o;
INSERT INTO order_items (order_id, line_no, product_id, price, freight)
SELECT o, 2, 1 + (o % 33000), 74.99, 15.10 FROM generate_series(1, 1000000, 10) o;

\i db/indexes.sql
ANALYZE;

SELECT relname AS table,
       to_char(n_live_tup, 'FM9,999,999') AS rows,
       pg_size_pretty(pg_table_size(relid))   AS data,
       pg_size_pretty(pg_indexes_size(relid)) AS indexes,
       pg_size_pretty(pg_total_relation_size(relid)) AS total
FROM pg_stat_user_tables
WHERE n_live_tup > 0
ORDER BY pg_total_relation_size(relid) DESC;

SELECT pg_size_pretty(pg_database_size(current_database())) AS database_total;
