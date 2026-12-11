"""Support-ticket history tests on small hand-built tables (no Olist files, no database)."""

from __future__ import annotations

import csv
import json
from datetime import timedelta
from decimal import Decimal
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from supportflow import config
from supportflow.data import history
from supportflow.rules import REASON_CODES, PolicySet

AS_OF = pd.Timestamp("2027-01-20 09:00")
POLICIES = PolicySet.from_seed(config.SEED_DIR / "policies.json")


def small_frames(n_orders: int = 4000, seed: int = 0) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    with open(config.SEED_DIR / "categories.csv", encoding="utf-8") as fh:
        cats = list(csv.DictReader(fh))
    categories = pd.DataFrame({"category_id": np.arange(1, len(cats) + 1),
                               "name_en": [c["name_en"] for c in cats],
                               "policy_class": [c["policy_class"] for c in cats]})
    products = pd.DataFrame({"product_id": np.arange(1, 301), "name": [f"Product {i}" for i in range(1, 301)],
                             "category_id": pd.array(rng.integers(1, len(cats) + 1, 300), dtype="Int64")})
    products.loc[::50, "category_id"] = pd.NA            # some products with no category
    n_customers = 600
    customers = pd.DataFrame({"customer_id": np.arange(1, n_customers + 1)})

    purchased = AS_OF - pd.to_timedelta(rng.uniform(0.05, 400, n_orders), unit="D")
    shipped = purchased + pd.to_timedelta(rng.uniform(0.3, 3, n_orders), unit="D")
    delivered = shipped + pd.to_timedelta(rng.uniform(1.5, 18, n_orders), unit="D")
    estimated = (purchased + pd.to_timedelta(rng.uniform(7, 22, n_orders), unit="D")).normalize()
    lost = rng.random(n_orders) < 0.02
    canceled = rng.random(n_orders) < 0.01
    orders = pd.DataFrame({
        "order_id": 100_000 + np.arange(n_orders), "customer_id": rng.integers(1, n_customers + 1, n_orders),
        "purchased_at": purchased, "shipped_at": shipped.where(~canceled),
        "delivered_at": delivered.where(~lost & ~canceled & (delivered <= AS_OF)),
        "last_tracking_at": pd.NaT, "estimated_delivery_date": estimated.date})
    orders.loc[orders["shipped_at"] > AS_OF, "shipped_at"] = pd.NaT
    orders["status"] = np.select(
        [canceled, orders["delivered_at"].notna(), orders["shipped_at"].notna()],
        ["canceled", "delivered", "shipped"], "invoiced")
    n_lines = rng.choice([1, 2, 3], n_orders, p=[0.85, 0.12, 0.03])
    items = pd.DataFrame({"order_id": np.repeat(orders["order_id"], n_lines),
                          "line_no": np.concatenate([np.arange(1, k + 1) for k in n_lines]),
                          "product_id": rng.integers(1, 301, n_lines.sum()),
                          "price": np.round(rng.lognormal(4.5, 1.0, n_lines.sum()), 2) + 1,
                          "freight": np.round(rng.uniform(0, 40, n_lines.sum()), 2)})
    users = pd.DataFrame({"user_id": [1, 2, 3, 4], "role": ["agent", "agent", "manager", "customer"],
                          "customer_id": pd.array([None, None, None, 1], dtype="Int64"),
                          "is_demo": [True, True, True, True]})
    verified = customers.sample(frac=0.2, random_state=seed)
    verification = pd.DataFrame({"customer_id": verified["customer_id"],
                                 "email_verified_at": AS_OF - pd.Timedelta(days=500),
                                 "phone_confirmed_at": AS_OF - pd.Timedelta(days=500)})
    return {"categories": categories, "products": products, "customers": customers, "orders": orders,
            "order_items": items, "app_users": users, "customer_verification": verification}


@pytest.fixture(scope="module")
def generated():
    frames = small_frames()
    return frames, history.generate(np.random.default_rng(7), frames, AS_OF, POLICIES)


def test_nothing_happens_after_as_of_or_before_the_order(generated):
    frames, out = generated
    for table, column in [("support_tickets", "created_at"), ("audit_events", "created_at"),
                          ("ticket_notes", "created_at"), ("refund_transactions", "created_at"),
                          ("refund_transactions", "completed_at")]:
        assert not (pd.to_datetime(out[table][column]) > AS_OF).any(), table
    t = out["support_tickets"].merge(frames["orders"][["order_id", "purchased_at"]], on="order_id")
    assert (pd.to_datetime(t["created_at"]) >= t["purchased_at"]).all()


def test_ticket_rows_satisfy_the_schema_rules(generated):
    _, out = generated
    t = out["support_tickets"]
    assert len(t) == pytest.approx(0.02 * 4000, rel=0.25)
    assert ((t["outcome"].isna()) == (t["status"] != "resolved")).all()
    refunds = t[t["refund_kind"].notna()]
    assert (refunds["outcome"] == "approved").all() and (refunds["remedy_granted"] == "refund").all()
    assert (refunds["refund_amount"] > 0).all()
    assert not refunds[refunds["refund_kind"] == "full"]["order_id"].duplicated().any()
    assert t["idempotency_key"].is_unique
    codes = {c for row in out["audit_events"]["reason_codes"] for c in row.strip("{}").split(",") if c}
    assert codes <= REASON_CODES


def test_refunds_never_exceed_item_totals(generated):
    frames, out = generated
    paid = out["support_tickets"].dropna(subset=["refund_amount"]).groupby("order_id")["refund_amount"].sum()
    totals = frames["order_items"].groupby("order_id")["price"].sum()
    assert all(Decimal(str(totals[o])) >= amount for o, amount in paid.items())


def test_every_ticket_has_a_decision_event(generated):
    _, out = generated
    a = out["audit_events"]
    decided = set(a.loc[a["action"].isin(["auto_approve", "auto_deny", "auto_answer", "escalate",
                                          "evidence_requested", "verification_requested"]), "ticket_id"])
    assert decided == set(out["support_tickets"]["ticket_id"])
    received = a[a["action"] == "received"].groupby("ticket_id")["event_id"].min()
    first = a.groupby("ticket_id")["event_id"].min()
    assert (received == first).all()     # 'received' is always the first event


def test_payouts_succeed_at_most_once(generated):
    _, out = generated
    p = out["refund_transactions"]
    assert not p[p["status"] == "succeeded"]["ticket_id"].duplicated().any()
    assert p["idempotency_key"].is_unique


def test_rule_traces_are_valid_json(generated):
    _, out = generated
    for trace in out["audit_events"]["rule_trace"].dropna().head(500):
        json.loads(trace)


def test_same_seed_same_history():
    frames = small_frames(1500, seed=3)
    a = history.generate(np.random.default_rng(1), frames, AS_OF, POLICIES)
    b = history.generate(np.random.default_rng(1), frames, AS_OF, POLICIES)
    for table in a:
        pd.testing.assert_frame_equal(a[table], b[table])


def test_order_is_seen_as_it_was_at_the_moment():
    frames = small_frames(200)
    sim = history.History(np.random.default_rng(0), frames, AS_OF, POLICIES)
    order_id = int(frames["orders"].loc[frames["orders"]["status"] == "delivered", "order_id"].iloc[0])
    sim.load_orders(pd.Series([order_id]))
    real = sim.orders[order_id]
    before = sim.order_at(order_id, real.delivered_at - timedelta(minutes=1))
    assert before.status == "shipped" and before.delivered_at is None
    assert sim.order_at(order_id, real.delivered_at).status == "delivered"
    early = sim.order_at(order_id, real.purchased_at + timedelta(minutes=1))
    assert early.shipped_at is None and early.status == "invoiced"


def test_a_request_without_an_order_has_no_earlier_tickets():
    """About 30% of "other" requests name no order; the owner-only prior tickets must allow that
    (the full build found it: a small history has too few such requests to hit it)."""
    sim = history.History(np.random.default_rng(0), small_frames(), AS_OF, POLICIES)
    assert sim.priors(SimpleNamespace(order_id=None, ticket_id=1), AS_OF.to_pydatetime()) == ()
