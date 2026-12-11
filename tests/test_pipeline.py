"""Fast pipeline tests (no database, no Olist files): calendar, passwords, generator invariants."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from supportflow.data import build, demo, synthetic
from supportflow.data.olist import OlistProfile
from supportflow.holidays import black_friday, in_holiday_period, thanksgiving
from supportflow.security import hash_password, verify_password

AS_OF = pd.Timestamp("2027-01-20 09:00")


@pytest.fixture
def profile() -> OlistProfile:
    rng = np.random.default_rng(0)
    n = 1000
    return OlistProfile(
        hour_weights=np.full(24, 1 / 24),
        weekday_factors=np.ones(7),
        items_per_order=np.array([1, 2, 3]),
        items_per_order_p=np.array([0.9, 0.08, 0.02]),
        handling_s=rng.integers(3600, 5 * 86400, n),
        transit_s=rng.integers(86400, 20 * 86400, n),
        estimate_days=rng.integers(10, 30, n),
        locations=pd.DataFrame({"city": ["Sao Paulo"], "state": ["SP"]}),
    )


@pytest.mark.parametrize("year, expected", [(2024, date(2024, 11, 28)), (2025, date(2025, 11, 27)),
                                            (2026, date(2026, 11, 26)), (2027, date(2027, 11, 25))])
def test_thanksgiving(year, expected):
    assert thanksgiving(year) == expected
    assert black_friday(year) == date(year, expected.month, expected.day + 1)


def test_holiday_period_bounds():
    assert in_holiday_period(date(2026, 11, 26))
    assert in_holiday_period(date(2026, 12, 31))
    assert not in_holiday_period(date(2026, 11, 25))
    assert not in_holiday_period(date(2027, 1, 1))


def test_password_round_trip():
    stored = hash_password("correct horse")
    assert verify_password("correct horse", stored)
    assert not verify_password("wrong", stored)
    assert not verify_password("anything", "not-a-hash")
    assert hash_password("same") != hash_password("same")  # salted


def test_fulfilment_never_happens_after_as_of(profile):
    rng = np.random.default_rng(1)
    purchased = synthetic.order_timestamps(rng, profile, 20_000, date(2026, 6, 1), AS_OF.date())
    out = synthetic.fulfil(rng, profile, purchased, np.datetime64(AS_OF.to_datetime64(), "ns"))
    as_of = AS_OF.to_datetime64()
    assert (out["purchased_at"] < as_of).all()
    assert not (out["shipped_at"] > as_of).any()
    assert not (out["delivered_at"] > as_of).any()
    assert not (out["last_tracking_at"] > as_of).any()
    # Same ordering rules the database enforces.
    assert not (out["shipped_at"] < out["purchased_at"]).any()
    assert not (out["delivered_at"] < out["shipped_at"]).any()
    # Delivered orders have a date; undelivered ones do not.
    assert out.loc[out["status"] == "delivered", "delivered_at"].notna().all()
    assert out.loc[out["status"] != "delivered", "delivered_at"].isna().all()


def test_same_seed_same_data(profile):
    products = pd.DataFrame({"key": [0, 1], "sales_weight": [3.0, 1.0], "fixed_price": False,
                             "base_price": [50.0, 9.9], "base_freight": [5.0, 2.0]})
    run = lambda: synthetic.generate(  # noqa: E731
        np.random.default_rng(42), profile, products, 3_000, np.arange(50), 200,
        first_customer_key=50, first_order_key=0, start=date(2026, 1, 1), as_of=AS_OF)
    for first, second in zip(run(), run()):
        pd.testing.assert_frame_equal(first, second)


def test_every_new_customer_gets_an_order():
    rng = np.random.default_rng(2)
    existing, new = np.arange(0, 100), np.arange(100, 400)
    picks = synthetic.assign_customers(rng, 2_000, existing, new)
    assert set(new) <= set(picks)
    assert set(picks) <= set(existing) | set(new)


def test_items_have_contiguous_line_numbers(profile):
    rng = np.random.default_rng(3)
    products = pd.DataFrame({"key": [0, 1, 2], "sales_weight": [10.0, 1.0, 1.0], "fixed_price": [False, False, True],
                             "base_price": [100.0, 20.0, 5.0], "base_freight": [10.0, 5.0, 1.0]})
    items = synthetic.generate_items(rng, profile, np.arange(500), products)
    for _, lines in items.groupby("order_key"):
        assert list(lines["line_no"]) == list(range(1, len(lines) + 1))
    assert (items["price"] > 0).all() and (items["freight"] >= 0).all()
    # Prices vary by order, except a gift card's: it always sells at its face value.
    assert items.loc[items["product_key"] == 0, "price"].nunique() > 1
    assert set(items.loc[items["product_key"] == 2, "price"]) == {5.0}


def test_sampling_keeps_whole_customers_and_demo_orders():
    rng = np.random.default_rng(4)
    orders = pd.DataFrame({"key": np.arange(1000), "customer_key": np.repeat(np.arange(100), 10),
                           "purchased_at": pd.date_range("2026-01-01", periods=1000, freq="h")})
    demo_keys = pd.Series([0, 1])
    kept = build.sample_customers(rng, orders, demo_keys, 205)
    assert len(kept) == 205
    assert set(orders.loc[orders["customer_key"].isin(demo_keys), "key"]) <= set(kept["key"])
    counts = kept["customer_key"].value_counts()
    assert (counts == 10).sum() >= len(counts) - 1  # at most one customer is partial


def test_holiday_scenario_dates():
    purchased, delivered = demo.holiday_purchase_date(date(2027, 1, 20))
    assert in_holiday_period(purchased)
    assert (date(2027, 1, 20) - delivered).days == 38
    # Early December: no holiday-period order can be 38 days past delivery yet.
    assert demo.holiday_purchase_date(date(2026, 12, 9)) is None


def test_demo_clock_is_pinned_to_the_demo_date(monkeypatch):
    from datetime import datetime

    from supportflow import clock, config
    monkeypatch.delenv("SUPPORTFLOW_DEMO_DATE", raising=False)
    assert clock.today() == date(2027, 1, 20)
    afternoon = datetime(2026, 12, 9, 15, 30, tzinfo=clock.BUSINESS_ZONE)
    assert clock.now(afternoon) == datetime(2027, 1, 20, 15, 30, tzinfo=clock.BUSINESS_ZONE)
    # Before the build's as-of hour the clock waits there: the data already reaches 09:00.
    early = datetime(2026, 12, 9, 6, 0, tzinfo=clock.BUSINESS_ZONE)
    assert clock.now(early).hour == config.AS_OF_HOUR
    monkeypatch.setenv("SUPPORTFLOW_DEMO_DATE", "2027-02-01")
    assert clock.today() == date(2027, 2, 1)
