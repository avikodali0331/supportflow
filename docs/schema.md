# SupportFlow schema

The DDL is [`db/schema.sql`](../db/schema.sql) (tables, keys, constraints) and
[`db/indexes.sql`](../db/indexes.sql) (performance indexes, built after the bulk load).
[`db/tests/constraints.sql`](../db/tests/constraints.sql) proves each integrity rule by
trying to break it.

## ER diagram

```mermaid
erDiagram
    customers ||--o{ orders : places
    customers ||--o| customer_verification : "verifies"
    customers ||--o| app_users : "signs in as"
    orders ||--o{ order_items : contains
    products ||--o{ order_items : "sold as"
    categories ||--o{ products : classifies
    customers ||--o{ conversations : starts
    conversations ||--o{ messages : contains
    customers ||--o{ support_tickets : requests
    orders ||--o{ support_tickets : "is about"
    conversations ||--o{ support_tickets : raises
    support_tickets ||--o{ ticket_items : covers
    order_items ||--o{ ticket_items : "refunded via"
    support_tickets ||--o{ ticket_notes : has
    support_tickets ||--o{ ticket_evidence : has
    ticket_evidence ||--o| ticket_evidence_files : "stored as"
    support_tickets ||--o{ refund_transactions : "paid by"
    support_tickets ||--o| ticket_embeddings : "embedded as"
    support_tickets ||--o{ audit_events : "logged in"
    app_users ||--o{ audit_events : "acts in"
    policies ||--o{ policy_versions : "versioned as"
    policy_versions ||--o| policy_embeddings : "embedded as"
    policies ||--o{ policy_precedence : "ranked by"

    customers {
        integer customer_id PK
        timestamptz created_at
        text full_name
        text email UK
        text phone
        text city
        char state
        text olist_customer_unique_id UK
    }
    customer_verification {
        integer customer_id PK,FK
        timestamptz email_verified_at
        timestamptz phone_confirmed_at
    }
    orders {
        integer order_id PK
        integer customer_id FK
        timestamptz purchased_at
        timestamptz shipped_at
        timestamptz delivered_at
        timestamptz last_tracking_at
        date estimated_delivery_date
        order_status status
        text olist_order_id UK
    }
    order_items {
        integer order_id PK,FK
        smallint line_no PK
        integer product_id FK
        numeric price
        numeric freight
    }
    products {
        integer product_id PK
        smallint category_id FK
        text name
        text olist_product_id UK
    }
    categories {
        smallint category_id PK
        text name_source UK
        text name_en
        policy_class policy_class
        boolean is_synthetic
    }
    app_users {
        integer user_id PK
        text email UK
        text password_hash
        user_role role
        text display_name
        integer customer_id FK,UK
        boolean is_demo
    }
    conversations {
        integer conversation_id PK
        integer customer_id FK
        timestamptz started_at
        timestamptz last_message_at
    }
    messages {
        bigint message_id PK
        integer conversation_id FK
        text sender
        integer sender_user_id FK
        text body
        jsonb tool_calls
        timestamptz created_at
    }
    support_tickets {
        integer ticket_id PK
        integer customer_id FK
        integer order_id FK
        integer conversation_id FK
        ticket_intent intent
        remedy remedy_requested
        ticket_status status
        ticket_outcome outcome
        remedy remedy_granted
        refund_kind refund_kind
        numeric refund_amount
        boolean attested_unused
        boolean attested_packaging
        text escalation_code
        integer decided_by FK
        text idempotency_key UK
        timestamptz created_at
        timestamptz decided_at
        timestamptz respond_by
    }
    ticket_items {
        integer ticket_id PK,FK
        smallint line_no PK,FK
        integer order_id FK
        numeric requested_amount
        numeric approved_amount
    }
    ticket_notes {
        bigint note_id PK
        integer ticket_id FK
        text kind
        integer author_user_id FK
        text body
    }
    ticket_evidence {
        integer evidence_id PK
        integer ticket_id FK
        text kind
        text file_name
        integer size_bytes
    }
    ticket_evidence_files {
        integer evidence_id PK
        bytea image
        integer width
        integer height
    }
    refund_transactions {
        integer transaction_id PK
        integer ticket_id FK
        smallint attempt
        numeric amount
        txn_status status
        text idempotency_key UK
        text failure_reason
    }
    ticket_embeddings {
        integer ticket_id PK,FK
        text model
        vector embedding
    }
    audit_events {
        bigint event_id PK
        integer ticket_id FK
        integer actor_user_id FK
        text action
        text governing_policy_code
        text_array policy_codes
        int_array policy_version_ids
        text_array reason_codes
        jsonb rule_trace
        timestamptz created_at
    }
    policies {
        smallint policy_id PK
        text code UK
        text title
    }
    policy_versions {
        integer policy_version_id PK
        smallint policy_id FK
        smallint version
        text body
        jsonb params
        boolean is_active
    }
    policy_precedence {
        smallint precedence_id PK
        smallint policy_id FK
        smallint over_policy_id FK
        text scope
        text resolution
        boolean is_active
    }
    policy_embeddings {
        integer policy_version_id PK,FK
        text model
        vector embedding
    }
```

`llm_calls` (one row per Gemini call, with optional links to a conversation and ticket) is
left out of the diagram for readability.

## Tables, expected rows and sources

| Table | Expected rows | Source |
|---|---:|---|
| `orders` (primary) | ~1,000,000 | 99,441 Olist orders + ~900K generated with Olist's timing, delivery-lag and status distributions |
| `order_items` | ~1,100,000 | 112,650 Olist items + generated (items per order follows Olist: 89% have one) |
| `customers` | ~200,000 | 96,096 Olist unique customers + generated, with heavier repeat buying than Olist |
| `customer_verification` | ~40,000 | Generated for a subset of customers |
| `products` | ~33,000 | 32,951 Olist products (names generated per category) + a few synthetic gift-card, personalized and digital products |
| `categories` | ~76 | Olist's 73 categories (71 translated, 2 translated by us) + 3 synthetic; policy class hand-mapped |
| `app_users` | 36 | 31 demo customers, 3 agents, 2 managers |
| `policies` / `policy_versions` | 10 / ~12 | The policy corpus from the proposal |
| `policy_precedence` | ~4 | The precedence rules from the proposal |
| `policy_embeddings` | ~12 | Gemini embeddings of each policy version |
| `support_tickets` | 20,139 | Generated requests (~2% of orders), each decided by the real rules engine |
| `ticket_items` | 13,746 | Lines covered by each refund-type request |
| `ticket_notes` | 50,863 | Customer request text, customer-facing reasons, AI summaries, agent notes, agent questions (`agent_message`) and customer replies |
| `ticket_evidence` | 8,070 | Photo records on damage claims and disputes: kind, file name, type and size |
| `ticket_evidence_files` | grows with use | The photo itself for uploads on the live site: a JPEG the app made (at most 1600 px, a few hundred KB, camera metadata removed). Kept apart from `ticket_evidence` so listing evidence never reads image bytes; the generated history has none |
| `refund_transactions` | 7,247 | One per approved refund, plus failed attempts and retries |
| `ticket_embeddings` | ~20,000 | Gemini embeddings of request text (later stage) |
| `audit_events` | 60,839 | About three events per ticket |
| `conversations` / `messages` | 8,088 / 32,352 | Chat-channel tickets |
| `llm_calls` | grows with use | Live app only |

## Measured size (size probe, 2026-12-01)

`db/tests/size_probe.sql` filled the large tables with 1M orders and 1.1M items of
placeholder data, built the indexes and measured (PostgreSQL 17.12 + pgvector):

| Table | Rows | Data | Indexes | Total |
|---|---:|---:|---:|---:|
| orders | 1,000,000 | 77 MB | 47 MB | 124 MB |
| order_items | 1,100,000 | 63 MB | 21 MB | 85 MB |
| customers | 200,000 | 27 MB | 29 MB | 56 MB |
| products | 33,000 | 2.7 MB | 3.1 MB | 6 MB |
| **Database** | | | | **279 MB** |

`orders` comes to about 77 bytes per row, as designed. Support tables, audit events and
~20K 768-dimension embeddings (32 MB as `halfvec`, see `docs/scale-report.md`) should bring the full database
to roughly 450 MB, within Neon's 1 GB free plan.

The real full build (see `docs/data-pipeline.md`) measured 308.7 MB for the commerce data
(orders 136 MB, order_items 90 MB, customers 63 MB) and 376.9 MB with the support history
(audit_events 38 MB, ticket_notes 13 MB, messages 8 MB). Embeddings will add ~60 MB.

## Design decisions

### 1. Separate the request, its lines and the payout (alternative: one wide refund table)

The proposal kept refund requests, request items and refund transactions apart instead of one
table holding the request, its amounts and its payment outcome. We kept that split, and
extended it after the mockups:

- **`support_tickets` replaces `refund_requests`.** Status questions, denials and escalations
  need the same audit trail as refunds, so every request is a ticket. The approved refund is
  recorded on the ticket (`refund_kind`, `refund_amount`).
- **`ticket_items`** lets one request cover several order lines and supports partial refunds.
  Two composite foreign keys guarantee every line belongs to the ticket's own order.
- **`refund_transactions`** separates approval from money movement: a payout can fail and be
  retried without touching the decision.

One wide table would have repeated the request on every line and every retry, and could not
express "one full refund per order" as a constraint. With the split, the database enforces
POL-04 directly: a partial unique index on `support_tickets(order_id) WHERE refund_kind = 'full'`
means two simultaneous full-refund requests cannot both commit.

### 2. Policy class per category, not per product (alternative: `product_policy_categories`)

The proposal mapped each of ~33K products to a policy class. Olist only classifies at the
category level, so a per-product table would copy the same value thousands of times and could
drift from its category. We store `policy_class` on `categories` (~76 rows). Products with no
Olist category (610 of them) have a NULL category; the rules engine treats that as unknown and
escalates (POL-06: never guess whether an item is returnable).

### 3. Integer surrogate keys instead of Olist's hex IDs

The midterm ER diagram used Olist's `VARCHAR(32)` IDs as keys. On the two million-row tables
that would add ~30 bytes per key column per row and roughly triple the size of every key
index. We use integer keys and keep the Olist ID only on rows that came from Olist.

### 4. Long text kept out of the large tables

Chat messages, customer request text and AI summaries live in `messages` and `ticket_notes`.
`orders` and `order_items` hold only fixed-width columns.

### 5. Partial unique indexes for Olist IDs (alternative: UNIQUE constraints)

Only Olist's ~100K rows have an Olist ID; the other 900K are NULL. A UNIQUE constraint's
B-tree indexes every row, NULLs included: 13.6 MB on `orders`. A partial unique index
(`WHERE olist_order_id IS NOT NULL`) enforces the same rule in 7.7 MB.

### 6. Indexes built after loading, and only where a page needs one

`indexes.sql` names the page query each index serves and lists what is deliberately left
unindexed (for example `order_items(product_id)`: no page looks orders up by product).

## Data quality findings (Olist)

| Finding | Count | Handling |
|---|---:|---|
| Carrier handoff before purchase | 166 orders | Pipeline cleans; `orders_shipped_after_purchase` CHECK keeps them out |
| Delivered before handed to carrier | 23 orders | Pipeline cleans; `orders_delivered_after_shipped` CHECK |
| Status `delivered` but no delivery date | 8 orders | Kept: exercises POL-01's "missing delivery date → escalate" rule |
| Delivery date present but status not `delivered` | 6 orders (canceled) | Kept as-is |
| Orders with no items | 775 | Kept; refund cap is zero |
| Products with no category | 610 | NULL category → policy class unknown → escalate |
| Categories with no English translation | 2 (`pc_gamer`, `portateis_cozinha_e_preparadores_de_alimentos`) | Translated by hand in the category mapping |
| `customer_id` is per order, not per person | 99,441 IDs for 96,096 people | Customers keyed on `customer_unique_id` |
| Repeat buyers | 97% of customers ordered once | Generated customers use a heavier repeat-purchase tail |
| Misspelled columns (`product_name_lenght`) | | Not loaded |
