"""Rebuild the SupportFlow database from an empty schema.

    python -m supportflow.data build --scale full --seed 42 --as-of 2027-01-20

Stages (each one is timed; the timings go into the build report):
  1. olist      load and clean the Olist CSVs, measure their distributions
  2. catalog    categories and named products
  3. synthetic  generate orders, customers and items up to the target scale
  4. demo       demo accounts and scenario orders
  5. assemble   pick the rows for this scale, assign final IDs, names and verification
  6. history    ~2% of orders get support requests, decided by the rules engine
  7. load       reset the schema and COPY every table
  8. index      build performance indexes (skip with --no-indexes)
  9. analyze    VACUUM ANALYZE, so the planner has statistics
 10. report     row counts, sizes per table and index, realism statistics

The same seed and as-of date always produce the same data. Gemini embeddings are added by a
later stage.
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import time
from contextlib import contextmanager
from datetime import date

import numpy as np
import pandas as pd

from supportflow import config
from supportflow.rules import PolicySet

from . import catalog as catalog_mod
from . import demo as demo_mod
from . import history as history_mod
from . import load as db
from . import olist as olist_mod
from . import policies as policies_mod
from . import stats as stats_mod
from . import synthetic
from .names import make_people

FULL_ORDERS = 1_000_000          # primary table target at --scale full
FULL_CUSTOMERS = 250_000
SYNTHETIC_START = date(2024, 10, 1)
ORDER_ID_START = 100_000         # order numbers look like the mockups' (#104287)
VERIFIED_SHARE = 0.16            # share of customers with a customer_verification row

SCALES = {"10k": 10_000, "100k": 100_000, "full": FULL_ORDERS}


class Timer:
    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        print(f"[{name}] ...", flush=True)
        start = time.perf_counter()
        yield
        self.seconds[name] = round(time.perf_counter() - start, 2)
        print(f"[{name}] done in {self.seconds[name]:.1f}s", flush=True)


def parse_scale(text: str) -> int:
    return SCALES.get(text.lower()) or int(text.replace("_", ""))


def sample_customers(rng: np.random.Generator, orders: pd.DataFrame, demo_customer_keys: pd.Series,
                     target_orders: int) -> pd.DataFrame:
    """Smaller scales keep whole customers (with all their orders) until the target is reached.

    Sampling orders instead would cut every customer's history short, so at 10K nearly every
    customer would look like a one-time buyer. Keeping whole customers preserves the
    orders-per-customer distribution at every scale; only the number of customers shrinks.
    Demo customers are always kept. The last customer may be cut to hit the target exactly.
    """
    is_demo = orders["customer_key"].isin(demo_customer_keys)
    needed = target_orders - int(is_demo.sum())
    counts = orders.loc[~is_demo, "customer_key"].value_counts()
    shuffled = counts.index.to_numpy()[rng.permutation(len(counts))]
    cumulative = counts.reindex(shuffled).cumsum().to_numpy()
    full = shuffled[cumulative <= needed]
    kept = orders[is_demo | orders["customer_key"].isin(full)]
    remaining = target_orders - len(kept)
    if remaining > 0:
        next_customer = shuffled[len(full)]
        partial = orders[orders["customer_key"] == next_customer].sort_values("purchased_at").head(remaining)
        kept = pd.concat([kept, partial])
    return kept


def assemble(rng: np.random.Generator, olist: olist_mod.OlistData, cat: catalog_mod.Catalog,
             syn: tuple, demo: demo_mod.DemoData, target_orders: int,
             as_of: pd.Timestamp) -> dict[str, pd.DataFrame]:
    syn_customers, syn_orders, syn_items = syn
    orders = pd.concat([olist.orders, syn_orders, demo.orders], ignore_index=True)
    items = pd.concat([olist.items, syn_items, demo.items], ignore_index=True)

    if target_orders < len(orders):
        orders = sample_customers(rng, orders, demo.customers["key"], target_orders)
        items = items[items["order_key"].isin(orders["key"])]

    # Order IDs increase with purchase time, like an auto-increment column would.
    orders = orders.sort_values(["purchased_at", "key"]).reset_index(drop=True)
    orders["order_id"] = ORDER_ID_START + np.arange(len(orders))
    order_id = pd.Series(orders["order_id"].to_numpy(), index=orders["key"])

    # Customers: only those with at least one kept order (plus the demo customers).
    base = pd.concat([olist.customers, syn_customers], ignore_index=True)
    used = orders["customer_key"].unique()
    base = base[base["key"].isin(used)].reset_index(drop=True)
    people = make_people(rng, base["key"].to_numpy(), base["state"])
    base = base.merge(people, on="key")
    first_order = orders.groupby("customer_key")["purchased_at"].min()
    signup_gap = pd.to_timedelta(rng.uniform(0, 120, len(base)), unit="D")
    base["created_at"] = first_order.reindex(base["key"]).to_numpy() - signup_gap
    customers = pd.concat([base, demo.customers], ignore_index=True)
    customers = customers.sort_values(["created_at", "key"]).reset_index(drop=True)
    customers["customer_id"] = np.arange(1, len(customers) + 1)
    customer_id = pd.Series(customers["customer_id"].to_numpy(), index=customers["key"])

    # Verification: a minority of ordinary customers, plus every demo customer.
    ordinary = customers[~customers["key"].isin(demo.customers["key"])]
    chosen = ordinary.sample(frac=VERIFIED_SHARE, random_state=int(rng.integers(2**31)))
    email_at = chosen["created_at"] + pd.to_timedelta(rng.uniform(0, 3, len(chosen)), unit="D")
    phone_at = chosen["created_at"] + pd.to_timedelta(rng.uniform(0.05, 30, len(chosen)), unit="D")
    phone_at = phone_at.where(chosen["phone"].notna() & (rng.random(len(chosen)) < 0.6))
    verification = pd.DataFrame({"customer_key": chosen["key"].to_numpy(),
                                 "email_verified_at": email_at.clip(upper=as_of).to_numpy(),
                                 "phone_confirmed_at": phone_at.clip(upper=as_of).to_numpy()})
    verification = pd.concat([verification, demo.verification], ignore_index=True)
    verification["updated_at"] = verification[["email_verified_at", "phone_confirmed_at"]].max(axis=1)

    categories = cat.categories
    products = cat.products
    users = demo.users.copy()

    out = {
        "categories": pd.DataFrame({
            "category_id": categories["key"] + 1, "name_source": categories["name_source"],
            "name_en": categories["name_en"], "policy_class": categories["policy_class"],
            "is_synthetic": categories["is_synthetic"]}),
        "products": pd.DataFrame({
            "product_id": products["key"] + 1,
            "category_id": (products["category_key"] + 1).astype("Int64"),
            "name": products["name"], "olist_product_id": products["olist_product_id"]}),
        "customers": customers[["customer_id", "created_at", "full_name", "email", "phone", "city",
                                "state", "olist_customer_unique_id"]],
        "customer_verification": pd.DataFrame({
            "customer_id": customer_id.reindex(verification["customer_key"]).to_numpy(),
            "email_verified_at": verification["email_verified_at"],
            "phone_confirmed_at": verification["phone_confirmed_at"],
            "updated_at": verification["updated_at"]}),
        "orders": pd.DataFrame({
            "order_id": orders["order_id"],
            "customer_id": customer_id.reindex(orders["customer_key"]).to_numpy(),
            "purchased_at": orders["purchased_at"], "shipped_at": orders["shipped_at"],
            "delivered_at": orders["delivered_at"], "last_tracking_at": orders["last_tracking_at"],
            "estimated_delivery_date": pd.to_datetime(orders["estimated_delivery_date"]).dt.date,
            "status": orders["status"], "olist_order_id": orders["olist_order_id"]}),
        "order_items": pd.DataFrame({
            "order_id": order_id.reindex(items["order_key"]).to_numpy(),
            "line_no": items["line_no"].astype(np.int16).to_numpy(),
            "product_id": (items["product_key"] + 1).to_numpy(),
            "price": items["price"].to_numpy(), "freight": items["freight"].to_numpy()}),
        "app_users": pd.DataFrame({
            "user_id": np.arange(1, len(users) + 1), "email": users["email"],
            "password_hash": users["password_hash"], "role": users["role"],
            "display_name": users["display_name"],
            "customer_id": pd.array(customer_id.reindex(users["customer_key"].fillna(-1)).to_numpy(),
                                    dtype="Int64"),
            "is_demo": users["is_demo"]}),
    }
    out["order_items"] = out["order_items"].sort_values(["order_id", "line_no"]).reset_index(drop=True)
    out["_demo_manifest"] = demo.manifest.assign(order_id=order_id.reindex(demo.manifest["order_key"]).to_numpy())
    return out


def build(args: argparse.Namespace) -> dict:
    url = config.database_url()
    if not config.is_local_database(url) and not args.yes:
        sys.exit("DATABASE_URL is not a local database. Re-run with --yes to rebuild it "
                 "(this DROPS every table in its public schema).")

    target = parse_scale(args.scale)
    as_of = pd.Timestamp(args.as_of) + pd.Timedelta(hours=config.AS_OF_HOUR)
    seeds = np.random.SeedSequence(args.seed).spawn(6)
    rng_olist, rng_catalog, rng_syn, rng_demo, rng_assemble, rng_history = (np.random.default_rng(s) for s in seeds)
    timer = Timer()

    with timer.stage("olist"):
        olist = olist_mod.load(config.RAW_DIR, rng_olist)
        if olist.orders["purchased_at"].max() >= as_of:
            sys.exit(f"--as-of must be after the shifted Olist history (ends {olist.orders['purchased_at'].max()}).")

    with timer.stage("catalog"):
        cat = catalog_mod.build(rng_catalog, config.SEED_DIR / "categories.csv", olist.products)
        sellable = cat.products.copy()
        demo_products = demo_mod.demo_products()
        key_by_source = dict(zip(cat.categories["name_source"], cat.categories["key"]))
        demo_products = catalog_mod.add_products(cat, pd.DataFrame({
            "category_key": pd.array(demo_products["category"].map(key_by_source), dtype="Int64"),
            "name": demo_products["name"], "olist_product_id": None,
            "base_price": demo_products["base_price"], "base_freight": demo_products["base_freight"],
            "sales_weight": 0.0}))

    with timer.stage("synthetic"):
        n_demo_orders = len(demo_mod.DEMO_CUSTOMERS) * len(demo_mod.SCENARIOS)
        n_synthetic = max(FULL_ORDERS - len(olist.orders) - n_demo_orders, 0)
        n_new_customers = FULL_CUSTOMERS - len(olist.customers) - len(demo_mod.DEMO_CUSTOMERS)
        syn = synthetic.generate(
            rng_syn, olist.profile, sellable, n_synthetic,
            existing_customer_keys=olist.customers["key"].to_numpy(), n_new_customers=n_new_customers,
            first_customer_key=len(olist.customers), first_order_key=len(olist.orders),
            start=SYNTHETIC_START, as_of=as_of)

    with timer.stage("demo"):
        demo = demo_mod.build(
            rng_demo, as_of,
            first_customer_key=len(olist.customers) + n_new_customers,
            first_order_key=len(olist.orders) + n_synthetic,
            product_key_by_name=dict(zip(demo_products["name"], demo_products["key"])))
        for message in demo.skipped:
            print(f"  note: {message}")

    with timer.stage("assemble"):
        frames = assemble(rng_assemble, olist, cat, syn, demo, target, as_of)
        frames.update(policies_mod.build(config.SEED_DIR / "policies.json"))
        manifest = frames.pop("_demo_manifest")

    history_summary = None
    with timer.stage("history"):
        if not args.no_history:
            policies = PolicySet.from_seed(config.SEED_DIR / "policies.json")
            frames.update(history_mod.generate(rng_history, frames, as_of, policies, manifest))
            history_summary = history_mod.summarize(frames)

    load_order = ["categories", "products", "customers", "customer_verification", "orders",
                  "order_items", "app_users", "policies", "policy_versions", "policy_precedence",
                  "conversations", "messages", "support_tickets", "ticket_items", "ticket_notes",
                  "ticket_evidence", "refund_transactions", "audit_events"]
    conn = db.connect(url)
    try:
        with timer.stage("load"):
            db.reset_schema(conn, config.DB_DIR / "schema.sql")
            for table in [t for t in load_order if t in frames]:
                start = time.perf_counter()
                db.copy_frame(conn, table, frames[table])
                timer.seconds[f"copy_{table}"] = round(time.perf_counter() - start, 2)
            db.reset_sequences(conn)
            conn.commit()

        with timer.stage("index"):
            if not args.no_indexes:
                db.run_sql_file(conn, config.DB_DIR / "indexes.sql")
            conn.commit()
        with timer.stage("analyze"):
            db.vacuum_analyze(url)

        with timer.stage("report"):
            sizes = db.size_report(conn)
            realism = stats_mod.summarize(frames["orders"], frames["order_items"])
    finally:
        conn.close()

    report = {
        "scale": args.scale, "target_orders": target, "seed": args.seed, "as_of": str(as_of),
        "indexes_built": not args.no_indexes, "database": url.split("@")[-1],
        "seconds": timer.seconds,
        "load_seconds": round(sum(timer.seconds[k] for k in ("load", "index", "analyze")), 2),
        "olist_fixes": olist.fixes, "skipped": demo.skipped,
        "sizes": sizes, "realism": realism, "history": history_summary,
        "demo_scenarios": manifest[manifest["email"] == manifest["email"].iloc[0]][
            ["scenario", "order_id", "demonstrates"]].to_dict("records"),
    }
    config.GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    report_path = config.GENERATED_DIR / f"build_report_{args.scale}.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    manifest.to_csv(config.GENERATED_DIR / "demo_manifest.csv", index=False)

    print("\nRows and sizes:")
    for row in sizes["tables"]:
        if row["rows"]:
            print(f"  {row['table']:<22} {row['rows']:>10,}  data {db.mb(row['data_bytes']):>10}  "
                  f"indexes {db.mb(row['index_bytes']):>10}  total {db.mb(row['total_bytes']):>10}")
    print(f"  database total: {db.mb(sizes['database_bytes'])}")
    print(f"\nLoad time (schema + COPY + indexes + VACUUM ANALYZE): {report['load_seconds']}s")
    print("Realism:\n" + stats_mod.describe(realism))
    if history_summary:
        h = history_summary
        print(f"\nSupport history: {h['tickets']:,} tickets, {h['audit_events_per_ticket']} audit events each")
        print(f"  status:   {h['by_status']}")
        print(f"  outcomes: {h['by_outcome']} (decided by the engine: {h['decided_by_engine_share']:.0%})")
        print(f"  escalations: {h['escalation_codes']}")
        print(f"  agent queue now: {h['agent_queue']}; refunds approved: {h['refunds_approved']:,} "
              f"(R$ {h['refund_total']}); payouts: {h['payouts']}")
    print(f"\nReport written to {report_path}")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m supportflow.data")
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="rebuild the database from an empty schema")
    b.add_argument("--scale", default="full", help="10k, 100k, full, or a number of orders")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--as-of", default=config.demo_date().isoformat(),
                   help="the demo's 'today' (YYYY-MM-DD; default: the configured demo date, "
                        f"{config.DEFAULT_DEMO_DATE}); nothing happens after it")
    b.add_argument("--no-indexes", action="store_true", help="skip db/indexes.sql (for benchmarks)")
    b.add_argument("--no-history", action="store_true", help="skip the support-ticket history")
    b.add_argument("--yes", action="store_true", help="allow rebuilding a non-local database")
    b.add_argument("--database-env", metavar="NAME",
                   help="build the database whose URL is in this environment variable (for example "
                        "NEON_DATABASE_URL in .env) instead of DATABASE_URL")
    args = parser.parse_args(argv)
    if args.command == "build" and args.database_env:
        os.environ["DATABASE_URL"] = config.url_from_env(args.database_env)
        print(f"Building {config.describe(config.database_url())} (from {args.database_env})")
    if args.command == "build":
        build(args)
