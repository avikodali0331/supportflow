"""Demo accounts and scenario orders for the class demo.

Every demo customer gets the same set of orders, each set up to exercise one policy path
(the scenarios the professor asked to see: expired windows, damage claims, lost shipments,
repeat refunds, policy conflicts and so on). Dates are relative to the build's "as of"
moment, so "delivered 14 days ago" is true whenever the database is rebuilt. Twenty
identical accounts let classmates try the scenarios without using each other's up.

Staff accounts (agents and managers) are created here too. Their password comes from the
SUPPORTFLOW_DEMO_PASSWORD environment variable; it is never stored in the repository.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from supportflow.holidays import holiday_period
from supportflow.security import hash_password

from .names import slug

DEMO_DOMAIN = "supportflow.test"

DEMO_CUSTOMERS = [
    "Mariana Souza", "Lucas Pereira", "Juliana Alves", "Bruno Carvalho", "Fernanda Rocha",
    "Thiago Martins", "Camila Ribeiro", "Gabriel Santos", "Larissa Oliveira", "Pedro Almeida",
    "Beatriz Fernandes", "Rodrigo Costa", "Amanda Lopes", "Felipe Barbosa", "Isabela Nunes",
    "Gustavo Moreira", "Leticia Freitas", "Vinicius Duarte", "Helena Castro", "Caio Azevedo",
]
STAFF = [
    ("Rafael Lima", "agent"), ("Natalia Campos", "agent"), ("Diego Ferreira", "agent"),
    ("Ana Costa", "manager"), ("Paulo Ribeiro", "manager"),
]


@dataclass(frozen=True)
class Line:
    product: str
    category: str      # categories.name_source
    price: float
    freight: float


@dataclass(frozen=True)
class Scenario:
    code: str
    lines: tuple[Line, ...]
    purchased: int                 # days before "as of"
    shipped: int | None
    delivered: int | None
    estimated: int                 # days before "as of"; negative = in the future
    status: str = "delivered"
    last_tracking: int | None = None
    demonstrates: str = ""


SCENARIOS = [
    Scenario("damage_electronics_day14", (Line("Wireless headphones", "eletronicos", 389.90, 18.40),),
             18, 16, 14, 10, demonstrates="POL-09 overrides POL-02's 7 days: approve with photos"),
    Scenario("lost_shipment", (Line("Desk lamp", "utilidades_domesticas", 129.00, 12.90),),
             31, 28, None, 16, status="shipped", last_tracking=24,
             demonstrates="POL-03: 16 days past the estimate, refund or reship"),
    Scenario("return_in_window", (Line("Bath towel set", "cama_mesa_banho", 94.50, 11.20),),
             9, 7, 3, -2, demonstrates="POL-01: unused return on day 3"),
    Scenario("already_refunded", (Line("Running shoes", "esporte_lazer", 279.00, 15.90),),
             70, 68, 60, 55, demonstrates="POL-04: a second refund on a refunded order"),
    Scenario("return_expired", (Line("Ceramic plant pot set", "utilidades_domesticas", 64.90, 9.90),),
             63, 60, 53, 50, demonstrates="POL-01: day 53 of 30, deny"),
    Scenario("disputed_delivery", (Line("Coffee grinder", "eletroportateis", 214.50, 16.70),),
             12, 10, 5, 3, demonstrates="POL-10: tracking says delivered, customer disagrees"),
    Scenario("high_value", (Line("Espresso machine", "eletroportateis", 1240.00, 39.90),),
             13, 11, 6, 4, demonstrates="POL-05: over R$ 1,000 needs email and phone verified"),
    Scenario("holiday_conflict", (Line("Toy kitchen set", "brinquedos", 236.80, 22.40),),
             0, 0, 0, 0, demonstrates="POL-08 vs POL-01: holiday order returned on day 38"),
    Scenario("non_returnable_perishable", (Line("Chocolate gift box", "alimentos_bebidas", 119.90, 14.50),),
             8, 6, 3, 1, demonstrates="POL-06: perishable, no non-damage return"),
    Scenario("damage_no_photos", (Line("Ceramic vase", "utilidades_domesticas", 148.00, 15.00),),
             6, 4, 2, 0, demonstrates="POL-02: evidence missing, wait for photos"),
    Scenario("damage_over_limit", (Line("Office chair", "moveis_escritorio", 612.40, 45.00),),
             10, 8, 4, 2, demonstrates="POL-02: above R$ 500 automatic limit, escalate"),
    Scenario("partial_refund", (Line("Notebook set", "papelaria", 39.90, 7.50),
                                Line("Fountain pen", "papelaria", 55.00, 7.50)),
             15, 13, 10, 9, demonstrates="POL-04: refund one line of a two-line order"),
    Scenario("damage_late_standard", (Line("Wall mirror", "moveis_decoracao", 180.00, 25.00),),
             13, 11, 8, 7, demonstrates="POL-02: damage claim on day 8 of 7, deny"),
    Scenario("unknown_category", (Line("Mystery gift box", "cool_stuff", 89.90, 12.00),),
             11, 9, 6, 5, demonstrates="POL-06: ambiguous category, escalate"),
    Scenario("in_transit", (Line("Yoga mat", "esporte_lazer", 119.90, 13.50),),
             4, 2, None, -5, status="shipped", last_tracking=1,
             demonstrates="POL-07 status answer; POL-03 claim too early"),
    Scenario("missing_delivery_date", (Line("Bluetooth speaker", "audio", 259.00, 17.80),),
             20, 18, None, 14, status="delivered",
             demonstrates="POL-01: delivered with no date, cannot compute window"),
    Scenario("gift_card", (Line("Gift card R$ 100", "vale_presente", 100.00, 0.00),),
             15, 15, 15, 15, demonstrates="POL-06: gift cards are not refundable"),
    Scenario("history_planner", (Line("Planner", "papelaria", 49.90, 8.90),),
             130, 128, 121, 118, demonstrates="ordinary past order"),
    Scenario("history_pan", (Line("Cast iron pan", "la_cuisine", 189.00, 21.40),),
             210, 207, 199, 195, demonstrates="ordinary past order"),
]

# Times of day for scenario events, so same-day events stay in order.
PURCHASE_HOUR, SHIP_HOUR, DELIVER_HOUR, TRACK_HOUR = 10, 15, 17, 12


@dataclass
class DemoData:
    customers: pd.DataFrame
    verification: pd.DataFrame
    orders: pd.DataFrame
    items: pd.DataFrame
    products: pd.DataFrame        # new demo products (keys assigned by the caller)
    users: pd.DataFrame           # app_users rows; customer_key for customer accounts
    manifest: pd.DataFrame        # email, scenario, order_key: for tests and docs
    skipped: list[str] = field(default_factory=list)


def holiday_purchase_date(as_of: date, days_since_delivery: int = 38) -> tuple[date, date] | None:
    """(purchase, delivery) for a holiday-period order delivered `days_since_delivery` ago,
    or None when no holiday period fits (e.g. as of early December)."""
    delivered = as_of - timedelta(days=days_since_delivery)
    for year in (delivered.year, delivered.year - 1):
        start, end = holiday_period({}, year)          # POL-08 as seeded
        purchased = min(max(delivered - timedelta(days=6), start), end)
        if start <= purchased <= end and timedelta(days=1) <= delivered - purchased <= timedelta(days=30):
            return purchased, delivered
    return None


def demo_products() -> pd.DataFrame:
    """One catalog product per distinct scenario line (shared by all demo customers)."""
    seen: dict[str, Line] = {}
    for s in SCENARIOS:
        for line in s.lines:
            seen.setdefault(line.product, line)
    return pd.DataFrame([{"name": l.product, "category": l.category, "base_price": l.price,
                          "base_freight": l.freight} for l in seen.values()])


def build(rng: np.random.Generator, as_of: pd.Timestamp, first_customer_key: int,
          first_order_key: int, product_key_by_name: dict[str, int],
          password: str | None = None) -> DemoData:
    password = password or os.environ.get("SUPPORTFLOW_DEMO_PASSWORD")
    if not password:
        raise RuntimeError("Set SUPPORTFLOW_DEMO_PASSWORD (in .env) to create the demo accounts.")

    today = as_of.normalize()
    at = lambda days, hour: today - pd.Timedelta(days=days) + pd.Timedelta(  # noqa: E731
        hours=hour, minutes=int(rng.integers(0, 50)))

    scenarios, skipped = list(SCENARIOS), []
    holiday = holiday_purchase_date(as_of.date())

    customers, verification, orders, items, manifest = [], [], [], [], []
    order_key = first_order_key
    for i, name in enumerate(DEMO_CUSTOMERS):
        ckey = first_customer_key + i
        first, last = name.split(" ", 1)
        email = f"{slug(first)}.{slug(last)}@{DEMO_DOMAIN}"
        created = today - pd.Timedelta(days=400 + i)
        customers.append({"key": ckey, "olist_customer_unique_id": None, "city": "Sao Paulo",
                          "state": "SP", "full_name": name, "email": email,
                          "phone": f"+55 11 98{i:03d}-{1000 + i:04d}", "created_at": created})
        # Even-numbered accounts have a confirmed phone; odd ones do not, so the POL-05
        # verification path can be shown live. Mariana (index 0) matches the mockup.
        verification.append({"customer_key": ckey, "email_verified_at": created + pd.Timedelta(hours=2),
                             "phone_confirmed_at": created + pd.Timedelta(days=1) if i % 2 == 0 else pd.NaT})

        for s in scenarios:
            if s.code == "holiday_conflict":
                if holiday is None:
                    if i == 0:
                        skipped.append("holiday_conflict: no holiday period fits this as-of date")
                    continue
                p_day, d_day = holiday
                purchased = pd.Timestamp(p_day) + pd.Timedelta(hours=PURCHASE_HOUR)
                shipped = purchased + pd.Timedelta(days=2, hours=SHIP_HOUR - PURCHASE_HOUR)
                delivered = pd.Timestamp(d_day) + pd.Timedelta(hours=DELIVER_HOUR)
                estimated = pd.Timestamp(d_day) + pd.Timedelta(days=3)
                last_tracking = pd.NaT
            else:
                purchased = at(s.purchased, PURCHASE_HOUR)
                shipped = at(s.shipped, SHIP_HOUR) if s.shipped is not None else pd.NaT
                delivered = at(s.delivered, DELIVER_HOUR) if s.delivered is not None else pd.NaT
                estimated = today - pd.Timedelta(days=s.estimated)
                last_tracking = at(s.last_tracking, TRACK_HOUR) if s.last_tracking is not None else pd.NaT
            orders.append({"key": order_key, "customer_key": ckey, "purchased_at": purchased,
                           "shipped_at": shipped, "delivered_at": delivered,
                           "last_tracking_at": last_tracking, "estimated_delivery_date": estimated,
                           "status": s.status, "olist_order_id": None})
            for line_no, line in enumerate(s.lines, start=1):
                items.append({"order_key": order_key, "line_no": line_no,
                              "product_key": product_key_by_name[line.product],
                              "price": line.price, "freight": line.freight})
            manifest.append({"email": email, "scenario": s.code, "order_key": order_key,
                             "demonstrates": s.demonstrates})
            order_key += 1

    users = [{"email": f"{slug(n.split()[0])}.{slug(n.split()[1])}@{DEMO_DOMAIN}", "role": role,
              "display_name": n, "customer_key": None} for n, role in STAFF]
    users += [{"email": c["email"], "role": "customer", "display_name": c["full_name"],
               "customer_key": c["key"]} for c in customers]
    users_df = pd.DataFrame(users)
    users_df["password_hash"] = [hash_password(password) for _ in range(len(users_df))]
    users_df["is_demo"] = True
    users_df["customer_key"] = users_df["customer_key"].astype("Int64")

    return DemoData(
        customers=pd.DataFrame(customers),
        verification=pd.DataFrame(verification),
        orders=pd.DataFrame(orders),
        items=pd.DataFrame(items),
        products=demo_products(),
        users=users_df,
        manifest=pd.DataFrame(manifest),
        skipped=skipped,
    )
