"""Load, clean and profile the Olist Brazilian e-commerce dataset.

Three jobs:
  1. Turn Olist's CSVs into SupportFlow rows keyed by integer "keys" (final IDs are assigned
     later, after the synthetic data is merged in).
  2. Fix the data problems found while profiling (see docs/schema.md) and count each fix.
  3. Measure the distributions the synthetic generator copies: purchase hour and weekday,
     items per order, product popularity and prices, and handling/transit/estimate times.

All timestamps stay naive Brazilian local time (Olist's convention); the loader tells
PostgreSQL to read them as America/Sao_Paulo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# Olist covers Sep 2016 - Oct 2018. Every date moves forward 2,926 days: exactly 418 weeks,
# so weekdays are preserved, and Black Friday 2017 (Nov 24) lands on Black Friday 2025 (Nov 28).
SHIFT = pd.Timedelta(days=2926)

REQUIRED_FILES = [
    "olist_customers_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_products_dataset.csv",
]


@dataclass
class OlistProfile:
    """Empirical distributions measured from Olist and reused by the generator."""
    hour_weights: np.ndarray            # P(purchase hour = h), h = 0..23
    weekday_factors: np.ndarray         # relative volume by weekday (Mon=0), mean 1.0
    items_per_order: np.ndarray         # values 1..k
    items_per_order_p: np.ndarray       # their probabilities
    handling_s: np.ndarray              # purchase -> carrier handoff (seconds), per delivered order
    transit_s: np.ndarray               # carrier handoff -> delivery (seconds), same orders
    estimate_days: np.ndarray           # purchase date -> estimated delivery date (days), same orders
    status_shares: dict[str, float]     # Olist's order status mix
    locations: pd.DataFrame             # (city, state) of every Olist customer, to sample from


@dataclass
class OlistData:
    customers: pd.DataFrame   # key, olist_customer_unique_id, city, state
    orders: pd.DataFrame      # key, customer_key, purchased_at, shipped_at, delivered_at,
                              # last_tracking_at, estimated_delivery_date, status, olist_order_id
    items: pd.DataFrame       # order_key, line_no, product_key, price, freight
    products: pd.DataFrame    # key, olist_product_id, category_source, sales, mean_price, mean_freight
    profile: OlistProfile
    fixes: dict[str, int] = field(default_factory=dict)


def check_raw_files(raw_dir: Path) -> None:
    missing = [name for name in REQUIRED_FILES if not (raw_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing Olist files in {raw_dir}: {', '.join(missing)}. Download the dataset from "
            "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce and unzip it there.")


def load(raw_dir: Path, rng: np.random.Generator) -> OlistData:
    check_raw_files(raw_dir)
    read = lambda name, **kw: pd.read_csv(raw_dir / name, **kw)  # noqa: E731
    raw_customers = read("olist_customers_dataset.csv", dtype={"customer_zip_code_prefix": str})
    raw_orders = read("olist_orders_dataset.csv")
    raw_items = read("olist_order_items_dataset.csv")
    raw_products = read("olist_products_dataset.csv")
    fixes: dict[str, int] = {}

    # Customers ---------------------------------------------------------------
    # Olist's customer_id is new for every order; customer_unique_id is the person.
    people = raw_customers.drop_duplicates("customer_unique_id").reset_index(drop=True)
    people_key = pd.Series(np.arange(len(people)), index=people["customer_unique_id"])
    customer_key_by_order_customer = raw_customers["customer_unique_id"].map(people_key)
    customer_key_by_order_customer.index = raw_customers["customer_id"]
    customers = pd.DataFrame({
        "key": np.arange(len(people)),
        "olist_customer_unique_id": people["customer_unique_id"],
        "city": people["customer_city"].str.title(),
        "state": people["customer_state"],
    })
    fixes["olist_customer_ids_merged_into_people"] = len(raw_customers) - len(people)

    # Orders ------------------------------------------------------------------
    o = raw_orders
    when = lambda col: pd.to_datetime(o[col]) + SHIFT  # noqa: E731
    purchased, shipped, delivered = (when("order_purchase_timestamp"),
                                     when("order_delivered_carrier_date"),
                                     when("order_delivered_customer_date"))
    estimated = when("order_estimated_delivery_date").dt.normalize()

    # Carrier dates that contradict the purchase or delivery are unknowable, not fixable:
    # treat them as missing instead of inventing a value.
    ship_before_purchase = shipped.notna() & (shipped < purchased)
    deliver_before_ship = shipped.notna() & delivered.notna() & (delivered < shipped)
    fixes["carrier_date_before_purchase_set_null"] = int(ship_before_purchase.sum())
    fixes["carrier_date_after_delivery_set_null"] = int(deliver_before_ship.sum())
    shipped = shipped.mask(ship_before_purchase | deliver_before_ship)

    # Shipped but never delivered: the carrier's last scan is 1-6 days after handoff.
    in_transit = (o["order_status"] == "shipped") & delivered.isna() & shipped.notna()
    last_tracking = pd.Series(pd.NaT, index=o.index, dtype="datetime64[ns]")
    last_tracking[in_transit] = shipped[in_transit] + pd.to_timedelta(
        rng.uniform(1, 6, int(in_transit.sum())), unit="D")
    fixes["delivered_status_without_delivery_date_kept"] = int(
        ((o["order_status"] == "delivered") & delivered.isna()).sum())

    orders = pd.DataFrame({
        "key": np.arange(len(o)),
        "customer_key": customer_key_by_order_customer.reindex(o["customer_id"]).to_numpy(),
        "purchased_at": purchased,
        "shipped_at": shipped,
        "delivered_at": delivered,
        "last_tracking_at": last_tracking,
        "estimated_delivery_date": estimated,
        "status": o["order_status"],
        "olist_order_id": o["order_id"],
    })
    order_key = pd.Series(orders["key"].to_numpy(), index=o["order_id"])

    # Products ----------------------------------------------------------------
    product_key = pd.Series(np.arange(len(raw_products)), index=raw_products["product_id"])
    stats = raw_items.groupby("product_id").agg(
        sales=("price", "size"), mean_price=("price", "mean"), mean_freight=("freight_value", "mean"))
    stats = stats.reindex(raw_products["product_id"])
    products = pd.DataFrame({
        "key": np.arange(len(raw_products)),
        "olist_product_id": raw_products["product_id"],
        "category_source": raw_products["product_category_name"],
        "sales": stats["sales"].fillna(0).to_numpy(),
        "mean_price": stats["mean_price"].fillna(raw_items["price"].median()).round(2).to_numpy(),
        "mean_freight": stats["mean_freight"].fillna(raw_items["freight_value"].median()).round(2).to_numpy(),
    })
    fixes["products_without_category"] = int(products["category_source"].isna().sum())

    # Items -------------------------------------------------------------------
    items = pd.DataFrame({
        "order_key": raw_items["order_id"].map(order_key).to_numpy(),
        "line_no": raw_items["order_item_id"].to_numpy(),
        "product_key": raw_items["product_id"].map(product_key).to_numpy(),
        "price": raw_items["price"].round(2).to_numpy(),
        "freight": raw_items["freight_value"].round(2).to_numpy(),
    })
    fixes["orders_without_items_kept"] = int(len(o) - raw_items["order_id"].nunique())

    profile = _profile(raw_orders, raw_items, customers)
    return OlistData(customers, orders, items, products, profile, fixes)


def _profile(raw_orders: pd.DataFrame, raw_items: pd.DataFrame,
             customers: pd.DataFrame) -> OlistProfile:
    purchased = pd.to_datetime(raw_orders["order_purchase_timestamp"])

    hours = np.bincount(purchased.dt.hour, minlength=24).astype(float)
    # Weekday mix: average orders per calendar day, for each weekday.
    daily = purchased.dt.normalize().value_counts()
    weekday = daily.groupby(daily.index.day_of_week).mean().reindex(range(7)).to_numpy()

    per_order = raw_items.groupby("order_id").size().value_counts().sort_index()

    shipped = pd.to_datetime(raw_orders["order_delivered_carrier_date"])
    delivered = pd.to_datetime(raw_orders["order_delivered_customer_date"])
    estimated = pd.to_datetime(raw_orders["order_estimated_delivery_date"])
    ok = (raw_orders["order_status"] == "delivered") & shipped.notna() & delivered.notna() \
        & (shipped >= purchased) & (delivered >= shipped)

    return OlistProfile(
        hour_weights=hours / hours.sum(),
        weekday_factors=weekday / weekday.mean(),
        items_per_order=per_order.index.to_numpy(),
        items_per_order_p=(per_order / per_order.sum()).to_numpy(),
        handling_s=((shipped - purchased)[ok].dt.total_seconds()).to_numpy(dtype=np.int64),
        transit_s=((delivered - shipped)[ok].dt.total_seconds()).to_numpy(dtype=np.int64),
        estimate_days=((estimated.dt.normalize() - purchased.dt.normalize())[ok].dt.days).to_numpy(),
        status_shares=raw_orders["order_status"].value_counts(normalize=True).to_dict(),
        locations=customers[["city", "state"]].reset_index(drop=True),
    )
