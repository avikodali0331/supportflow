# Data pipeline

One command rebuilds the database from an empty schema:

```
python -m supportflow.data build --scale full --seed 42 --as-of 2027-01-20
```

| Option | Meaning |
|---|---|
| `--scale` | `10k`, `100k`, `full` (1,000,000 orders) or any number of orders |
| `--seed` | Random seed. Same seed and as-of date give the same rows. |
| `--as-of` | The demo's "today" (default: the demo date, 2027-01-20). Nothing is purchased, shipped or delivered after 09:00 that day; demo orders are dated relative to it. |
| `--no-indexes` | Skip `db/indexes.sql`, for before/after benchmarks |
| `--yes` | Required to rebuild a database that is not on this machine (for example Neon), because the build drops the public schema |

### Why a fixed demo date

The app runs on a fixed date, January 20, 2027 (`SUPPORTFLOW_DEMO_DATE`, read by
`supportflow/clock.py`), instead of the real date. The demo scenarios are defined as "N days
since delivery", so on a real clock they would drift a day for every day that passes between
the build and the presentation. A fixed date also makes the POL-08 holiday conflict possible:
it needs an order bought between Thanksgiving and December 31 and delivered 31-45 days
earlier, which no date in early December can provide. The app header labels the date as a
demo date.

Each run writes `data/generated/build_report_<scale>.json` (timings, per-table and per-index
sizes, realism statistics, Olist fixes) and `data/generated/demo_manifest.csv` (which order
in each demo account exercises which scenario).

## Stages

| Stage | Module | What it does |
|---|---|---|
| olist | `supportflow/data/olist.py` | Reads the Olist CSVs, merges per-order customer IDs into people, shifts dates 2,926 days (418 weeks, so weekdays and Black Friday line up), cleans impossible carrier dates, and measures the distributions the generator copies |
| catalog | `catalog.py` | Categories from `data/seed/categories.csv` (policy class per category), product names generated from each category's noun list, three synthetic categories (gift cards, personalized, digital) |
| synthetic | `synthetic.py` | ~900K orders with realistic timing, customer and product skew, and shipping outcomes |
| demo | `demo.py` | 20 demo customers with 19 scenario orders each, 3 agents and 2 managers |
| assemble | `build.py` | Samples whole customers down to the target scale, assigns final IDs, names and verification |
| load | `load.py` | Drops and recreates the schema, then `COPY` for every table |
| index | `db/indexes.sql` | Performance indexes, built once after the load |
| analyze | `load.py` | `VACUUM (ANALYZE)` so the planner has statistics and index-only scans work |
| report | `stats.py`, `load.py` | Exact row counts, sizes, realism statistics |

Support-ticket history (decided by the rules engine) and Gemini embeddings are added as
later stages once those components exist.

## How the generated data stays realistic

**Timing.** Daily volume = growth (1x rising to 2.5x over the window) x weekday factor x
holiday season. The weekday factors and the hour-of-day curve are measured from Olist.
Black Friday is 5x a normal day, the rest of Cyber Week 2x, early December 1.35x, and
Christmas and New Year's Day about half.

Olist is busiest Monday to Wednesday and quietest at the weekend (Saturday 0.78x). We kept
the measured pattern rather than assuming weekends are busier.

**Customer skew.** Every new customer places at least one order. The remaining orders go
to customers in proportion to a lognormal activity weight (sigma 1.7, capped at 150), so a
few customers order constantly and most order once or twice.

**Product skew.** Products are drawn in proportion to (Olist sales)^1.5. Drawing in plain
proportion to Olist sales gave even Olist's one-time sellers about 9 sales each at 1M
orders, so no product was rare. With the exponent, the top 1% of products sell about half
of all items and a fifth of products sell at most twice.

**Shipping outcomes.** Handling time, transit time and estimated delivery are bootstrapped
together from real delivered Olist orders, which keeps their correlation (about 7% arrive
late). On top of that, 0.6% of orders are canceled, 0.6% unavailable and 0.8% lost
(shipped, never delivered). Orders too recent to have shipped or arrived are left
processing, invoiced or in transit as of the as-of moment.

**Smaller scales.** The 10K and 100K builds keep whole customers with all their orders
until the target is reached. Sampling individual orders instead was tried first: at 10K,
93% of customers looked like one-time buyers, because every customer's history was cut
short. Keeping whole customers preserves the per-customer distribution at every scale.

## Measured results (full scale, seed 42, as of 2027-01-20, local Docker PostgreSQL 17)

| Table | Rows | Data | Indexes | Total |
|---|---:|---:|---:|---:|
| orders | 1,000,000 | 76.9 MB | 59.2 MB | 136.1 MB |
| order_items | 1,141,164 | 65.5 MB | 24.5 MB | 90.0 MB |
| customers | 250,000 | 33.7 MB | 29.2 MB | 62.9 MB |
| products | 33,103 | 2.9 MB | 3.2 MB | 6.1 MB |
| customer_verification | 40,017 | 2.3 MB | 1.2 MB | 3.4 MB |
| **Database** | | | | **308.7 MB** |

Load time (schema, COPY, indexes and VACUUM ANALYZE): **about 40 seconds**. COPY of
`orders` takes 15.5 s and `order_items` 17.3 s; generating all the data in Python takes
about 6 s.

| Realism check | Result |
|---|---|
| Customers who ordered once / once or twice | 46% / 65% |
| Orders per customer: median, 99th percentile, max | 2, 40, 144 |
| Share of orders placed by the top 1% of customers | 17% |
| Share of items sold by the top 1% of products | 52% |
| Products sold at most twice / best seller | 22% / 25,976 units |
| Orders with one item | 90% (Olist: 90%) |
| Busiest vs quietest hour | 16:00 vs 05:00, 34x |
| Black Friday 2025 vs median day | 6,205 vs 1,134 orders |
| Deliveries later than the estimate | 6.8% (Olist: 7.9%) |
| Median days from purchase to delivery | 10.2 (Olist: 10) |

At 10K orders (2,314 customers) and 100K orders (24,930 customers), the per-customer
distribution matches the full build: 43-45% ordered once, median 2.

## Problems found along the way

- **Slow connections on Windows.** The first build spent 130 s in VACUUM ANALYZE, but the
  database ran the VACUUM in 0.4 s. On Windows, `localhost` resolves to IPv6 `::1` first;
  Docker only listens on IPv4, so every new connection stalled until that attempt timed
  out. All local URLs use `127.0.0.1`, and the load dropped from 132 s to under 2 s at 10K.
- **Indexes that stored mostly NULLs.** The unique index on `orders.olist_order_id` was
  13.6 MB, although only 99K of 1M orders have an Olist ID, because a B-tree also indexes
  NULLs. Replacing the UNIQUE constraints with partial unique indexes
  (`WHERE olist_order_id IS NOT NULL`) shrank it to 7.7 MB and enforces the same rule.
- **Sampling orders for smaller scales** destroyed the repeat-customer pattern (see above).
- **No rare products** with proportional popularity (see above).
