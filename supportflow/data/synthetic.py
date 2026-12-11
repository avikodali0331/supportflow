"""Synthetic orders, customers and order items with realistic timing, skew and outcomes.

Everything is vectorized with numpy and driven by an explicit Generator, so the same seed
always produces the same data. Realism comes from three places:

* Timing: daily volume = business growth x weekday factor (measured from Olist) x holiday
  season (Black Friday, Cyber Week, December, quiet holidays); hour of day is sampled from
  Olist's purchase-hour distribution.
* Skew: customers get an activity weight from a capped lognormal, so a few customers order
  constantly and most order once or twice. Products are drawn in proportion to their Olist
  sales, so a few products sell thousands of times and most rarely sell.
* Outcomes: handling, transit and estimated-delivery times are bootstrapped together from
  real Olist orders (keeping their correlation, so ~8% arrive late), plus small shares of
  canceled, unavailable and lost orders. Nothing is delivered after the "as of" moment.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from supportflow.holidays import black_friday, thanksgiving

from .olist import OlistProfile

NAT = np.datetime64("NaT", "ns")

# Order outcome shares for orders old enough to have finished (Olist: canceled 0.63%,
# unavailable 0.61%, shipped-never-delivered 1.1%, part of which is Olist's data cut-off).
P_CANCELED = 0.006
P_UNAVAILABLE = 0.006
P_LOST = 0.008

# Business growth across the synthetic window: volume rises from 1x to 2.5x.
GROWTH_END = 2.5

# Customer activity: lognormal weights, capped so the busiest customer orders a few hundred
# times over two years rather than thousands.
ACTIVITY_SIGMA = 1.7
ACTIVITY_CAP = 150.0

# Second and later lines of an order repeat the first product (Olist's way of recording
# quantity) half of the time.
P_REPEAT_LINE = 0.5

# Product popularity = (Olist sales) ** 1.5. Plain proportional sampling gives even Olist's
# one-time sellers ~9 sales at 1M orders, so no product would be rare. With 1.5 the top 1%
# of products sell about half of all items and the median product sells ~5 units.
POPULARITY_EXPONENT = 1.5


def season_factors(days: pd.DatetimeIndex) -> np.ndarray:
    """Holiday-season multipliers for each day."""
    f = np.ones(len(days))
    d = days.date
    for year in sorted({x.year for x in d}):
        tg, bf = thanksgiving(year), black_friday(year)
        cyber_week = {tg + timedelta(days=i) for i in range(0, 5)}  # Thu..Mon
        for i, day in enumerate(d):
            if day.year != year:
                continue
            if day == bf:
                f[i] = 5.0
            elif day in cyber_week:
                f[i] = 2.0
            elif day.month == 12 and day.day <= 22:
                f[i] = 1.35
            elif (day.month, day.day) in {(12, 24), (12, 25), (12, 31), (1, 1)}:
                f[i] = 0.55
    return f


def order_timestamps(rng: np.random.Generator, profile: OlistProfile, n: int,
                     start: date, end: date) -> np.ndarray:
    """n purchase timestamps between start (inclusive) and end (exclusive), sorted."""
    days = pd.date_range(start, end - timedelta(days=1), freq="D")
    growth = np.linspace(1.0, GROWTH_END, len(days))
    weights = growth * profile.weekday_factors[days.day_of_week] * season_factors(days)
    per_day = rng.multinomial(n, weights / weights.sum())
    day_values = np.repeat(days.values.astype("datetime64[ns]"), per_day)
    hours = rng.choice(24, size=n, p=profile.hour_weights)
    seconds = hours * 3600 + rng.integers(0, 3600, n)
    return np.sort(day_values + seconds.astype("timedelta64[s]"))


def assign_customers(rng: np.random.Generator, n_orders: int, existing_keys: np.ndarray,
                     new_keys: np.ndarray) -> np.ndarray:
    """Customer key for each order. Every new customer gets at least one order; the rest
    go to customers in proportion to a skewed activity weight."""
    if len(new_keys) > n_orders:
        raise ValueError("more new customers than orders")
    picks = np.empty(n_orders, dtype=np.int64)
    positions = rng.permutation(n_orders)
    guaranteed, rest = positions[: len(new_keys)], positions[len(new_keys):]
    picks[guaranteed] = rng.permutation(new_keys)

    all_keys = np.concatenate([existing_keys, new_keys])
    weights = np.minimum(rng.lognormal(0.0, ACTIVITY_SIGMA, len(all_keys)), ACTIVITY_CAP)
    picks[rest] = rng.choice(all_keys, size=len(rest), p=weights / weights.sum())
    return picks


def fulfil(rng: np.random.Generator, profile: OlistProfile, purchased: np.ndarray,
           as_of: np.datetime64) -> pd.DataFrame:
    """Shipping outcome for each purchase, consistent with the 'as of' moment."""
    n = len(purchased)
    lag = rng.integers(0, len(profile.handling_s), n)
    shipped = purchased + profile.handling_s[lag].astype("timedelta64[s]")
    delivered = shipped + profile.transit_s[lag].astype("timedelta64[s]")
    estimated = (purchased.astype("datetime64[D]")
                 + profile.estimate_days[lag].astype("timedelta64[D]")).astype("datetime64[ns]")
    last_tracking = np.full(n, NAT)
    status = np.full(n, "delivered", dtype=object)

    r = rng.random(n)
    canceled = r < P_CANCELED
    unavailable = (r >= P_CANCELED) & (r < P_CANCELED + P_UNAVAILABLE)
    lost = (r >= P_CANCELED + P_UNAVAILABLE) & (r < P_CANCELED + P_UNAVAILABLE + P_LOST)
    never_shipped = canceled | unavailable
    status[canceled], status[unavailable] = "canceled", "unavailable"
    shipped[never_shipped] = NAT
    delivered[never_shipped] = NAT

    # Lost: handed to the carrier, scanned for 1-6 more days, never delivered.
    delivered[lost] = NAT
    status[lost] = "shipped"
    last_tracking[lost] = shipped[lost] + (rng.uniform(1, 6, int(lost.sum())) * 86400).astype("timedelta64[s]")

    # Nothing happens after "as of": recent orders are still being prepared or in transit.
    not_yet_shipped = ~never_shipped & (shipped > as_of)
    shipped[not_yet_shipped] = NAT
    delivered[not_yet_shipped] = NAT
    last_tracking[not_yet_shipped] = NAT
    one_day = np.timedelta64(1, "D")
    status[not_yet_shipped] = np.where(purchased[not_yet_shipped] > as_of - one_day, "processing", "invoiced")

    in_transit = ~never_shipped & ~not_yet_shipped & ~lost & (delivered > as_of)
    delivered[in_transit] = NAT
    status[in_transit] = "shipped"
    elapsed = (as_of - shipped[in_transit]).astype("timedelta64[s]").astype(np.int64)
    last_tracking[in_transit] = shipped[in_transit] + (rng.random(int(in_transit.sum())) * elapsed).astype("timedelta64[s]")
    last_tracking = np.where(last_tracking > as_of, as_of, last_tracking)

    return pd.DataFrame({
        "purchased_at": purchased,
        "shipped_at": shipped,
        "delivered_at": delivered,
        "last_tracking_at": last_tracking,
        "estimated_delivery_date": estimated,
        "status": status,
    })


def generate_items(rng: np.random.Generator, profile: OlistProfile, order_keys: np.ndarray,
                   products: pd.DataFrame) -> pd.DataFrame:
    """Order lines: count per order from Olist, products by popularity, stable prices."""
    n_orders = len(order_keys)
    per_order = rng.choice(profile.items_per_order, size=n_orders, p=profile.items_per_order_p)
    total = int(per_order.sum())
    order_rep = np.repeat(order_keys, per_order)
    line_no = np.arange(total) - np.repeat(np.cumsum(per_order) - per_order, per_order) + 1

    keys = products["key"].to_numpy()
    p = products["sales_weight"].to_numpy(dtype=float) ** POPULARITY_EXPONENT
    p = p / p.sum()
    first = np.repeat(rng.choice(keys, size=n_orders, p=p), per_order)
    other = rng.choice(keys, size=total, p=p)
    product = np.where((line_no == 1) | (rng.random(total) < P_REPEAT_LINE), first, other)

    # Prices vary +-5% per order (promotions), identical for the same product within an order.
    # Gift cards always sell at their face value.
    by_key = products.set_index("key")
    price_noise = np.repeat(rng.uniform(0.95, 1.05, n_orders), per_order)
    price_noise = np.where(by_key["fixed_price"].reindex(product).to_numpy(dtype=bool), 1.0, price_noise)
    freight_noise = np.repeat(rng.uniform(0.9, 1.1, n_orders), per_order)
    price = np.maximum(np.round(by_key["base_price"].reindex(product).to_numpy() * price_noise, 2), 0.85)
    freight = np.round(by_key["base_freight"].reindex(product).to_numpy() * freight_noise, 2)

    return pd.DataFrame({"order_key": order_rep, "line_no": line_no.astype(np.int16),
                         "product_key": product, "price": price, "freight": freight})


def generate(rng: np.random.Generator, profile: OlistProfile, products: pd.DataFrame,
             n_orders: int, existing_customer_keys: np.ndarray, n_new_customers: int,
             first_customer_key: int, first_order_key: int, start: date,
             as_of: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (new customers, orders, items). Customers carry key, city and state only;
    names and creation dates are added once all orders are known."""
    end = as_of.date()  # orders up to the end of yesterday
    purchased = order_timestamps(rng, profile, n_orders, start, end)

    new_keys = np.arange(first_customer_key, first_customer_key + n_new_customers)
    customer_keys = assign_customers(rng, n_orders, existing_customer_keys, new_keys)

    orders = fulfil(rng, profile, purchased, np.datetime64(as_of.to_datetime64(), "ns"))
    orders.insert(0, "key", np.arange(first_order_key, first_order_key + n_orders))
    orders.insert(1, "customer_key", customer_keys)
    orders["olist_order_id"] = None

    location = profile.locations.sample(n=n_new_customers, replace=True,
                                        random_state=rng.integers(2**31)).reset_index(drop=True)
    customers = pd.DataFrame({"key": new_keys, "olist_customer_unique_id": None,
                              "city": location["city"], "state": location["state"]})

    items = generate_items(rng, profile, orders["key"].to_numpy(), products)
    return customers, orders, items
