"""Realism checks on the generated data: cardinality, skew and timing.

These numbers go into the build report and the final report's "working with the data"
section, so the claim "the data is realistic" is backed by measurements.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from supportflow.holidays import black_friday

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def summarize(orders: pd.DataFrame, items: pd.DataFrame) -> dict:
    per_customer = orders.groupby("customer_id").size()
    ranked = per_customer.sort_values(ascending=False)
    top1 = max(1, len(ranked) // 100)

    product_sales = items["product_id"].value_counts()
    top1_products = max(1, len(product_sales) // 100)

    hours = orders["purchased_at"].dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0)
    weekday = orders["purchased_at"].dt.day_of_week.value_counts(normalize=True).reindex(range(7), fill_value=0)
    daily = orders["purchased_at"].dt.date.value_counts()

    delivered = orders[orders["delivered_at"].notna()]
    late = delivered["delivered_at"].dt.normalize() > delivered["estimated_delivery_date"]
    delivery_days = (delivered["delivered_at"] - delivered["purchased_at"]).dt.total_seconds() / 86400

    years = sorted(set(orders["purchased_at"].dt.year))
    return {
        "orders_per_customer": {
            "customers": int(len(per_customer)),
            "share_with_1": round(float((per_customer == 1).mean()), 3),
            "share_with_1_or_2": round(float((per_customer <= 2).mean()), 3),
            "median": float(per_customer.median()),
            "p90": float(per_customer.quantile(0.9)),
            "p99": float(per_customer.quantile(0.99)),
            "max": int(per_customer.max()),
            "top_1pct_customers_share_of_orders": round(float(ranked.head(top1).sum() / ranked.sum()), 3),
        },
        "product_popularity": {
            "products_sold": int(len(product_sales)),
            "top_1pct_products_share_of_items": round(float(product_sales.head(top1_products).sum()
                                                            / product_sales.sum()), 3),
            "share_of_products_sold_at_most_twice": round(float((product_sales <= 2).mean()), 3),
            "best_seller_units": int(product_sales.max()),
        },
        "items_per_order": items.groupby("order_id").size().value_counts(normalize=True)
                                 .sort_index().head(5).round(3).to_dict(),
        "timing": {
            "hour_share_pct": [round(float(x) * 100, 1) for x in hours],
            "busiest_hour": int(hours.idxmax()),
            "quietest_hour": int(hours.idxmin()),
            "busiest_to_quietest_hour_ratio": round(float(hours.max() / max(hours.min(), 1e-9)), 1),
            "weekday_share_pct": {WEEKDAYS[i]: round(float(weekday[i]) * 100, 1) for i in range(7)},
            "median_orders_per_day": float(daily.median()),
            "black_friday_orders": {str(y): int(daily.get(black_friday(y), 0)) for y in years},
        },
        "fulfilment": {
            "status_share": orders["status"].value_counts(normalize=True).round(4).to_dict(),
            "late_share_of_delivered": round(float(late.mean()), 3),
            "median_days_to_deliver": round(float(np.median(delivery_days)), 1),
        },
        "date_range": [str(orders["purchased_at"].min()), str(orders["purchased_at"].max())],
    }


def describe(summary: dict) -> str:
    c, p, t, f = (summary["orders_per_customer"], summary["product_popularity"],
                  summary["timing"], summary["fulfilment"])
    return "\n".join([
        f"  customers: {c['customers']:,}; {c['share_with_1']:.0%} ordered once, "
        f"{c['share_with_1_or_2']:.0%} once or twice; median {c['median']:.0f}, p99 {c['p99']:.0f}, "
        f"max {c['max']}; top 1% place {c['top_1pct_customers_share_of_orders']:.0%} of orders",
        f"  products: top 1% sell {p['top_1pct_products_share_of_items']:.0%} of items; "
        f"{p['share_of_products_sold_at_most_twice']:.0%} sold at most twice; best seller {p['best_seller_units']:,} units",
        f"  timing: busiest hour {t['busiest_hour']}:00, quietest {t['quietest_hour']}:00 "
        f"({t['busiest_to_quietest_hour_ratio']}x); weekday % {t['weekday_share_pct']}; "
        f"Black Friday orders {t['black_friday_orders']} vs median day {t['median_orders_per_day']:.0f}",
        f"  fulfilment: {f['late_share_of_delivered']:.1%} of deliveries late; median "
        f"{f['median_days_to_deliver']} days to deliver; statuses {f['status_share']}",
        f"  purchases from {summary['date_range'][0]} to {summary['date_range'][1]}",
    ])
