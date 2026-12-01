# SupportFlow

AI-assisted e-commerce customer support where every answer shows its evidence.
Customers describe a problem in plain language; SupportFlow finds the order, checks the
refund policies, and approves, denies or escalates to a human agent, with a written trace.

Team: Avi Kodali, Rugved Walvekar, Vatsal Malkari (Rutgers MSDS, Data Management, Fall 2026).

- `docs/architecture.md`: every component, end to end
- `docs/schema.md`: ER diagram, row estimates, design decisions, data quality findings
- `db/schema.sql`, `db/indexes.sql`: the database
- `db/tests/`: constraint tests and a size probe
- `docs/mockups/`: midterm HTML mockups (open `index.html`)

## Local database

Requires Docker. Starts PostgreSQL 17 with pgvector on port 5433, reachable only from this machine:

```
docker run -d --name supportflow-pg -p 127.0.0.1:5433:5432 \
  -e POSTGRES_HOST_AUTH_METHOD=trust -e POSTGRES_DB=supportflow pgvector/pgvector:pg17
psql -h localhost -p 5433 -U postgres -d supportflow -v ON_ERROR_STOP=1 -f db/schema.sql
psql -h localhost -p 5433 -U postgres -d supportflow -v ON_ERROR_STOP=1 -f db/indexes.sql
psql -h localhost -p 5433 -U postgres -d supportflow -v ON_ERROR_STOP=1 -f db/tests/constraints.sql
```

## Data

Download the Olist Brazilian E-Commerce dataset from Kaggle
(https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and unzip its nine CSV files into
`data/raw/`. Raw and generated data are not committed; the pipeline rebuilds everything.
