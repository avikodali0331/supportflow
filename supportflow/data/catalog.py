"""Categories and products: Olist's catalog plus synthetic categories and names.

Olist has no product names, so each product gets a plausible name from its category's noun
list in data/seed/categories.csv (e.g. 'Desk lamp, black'). Three synthetic categories (gift
cards, personalized gifts, digital products) exist so every POL-06 policy class has items.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

COLORS = ["black", "white", "gray", "blue", "red", "green", "beige", "navy", "pink", "silver"]
UNCATEGORIZED_NOUNS = ["Assorted item", "Household item", "Accessory", "Gift item"]

# Synthetic catalog products: count per category, price range (R$), freight range (R$).
SYNTHETIC_PRODUCTS = {
    "vale_presente": (12, None, (0.0, 0.0)),            # gift cards: face value from the name
    "presentes_personalizados": (60, (39.0, 189.0), (8.0, 25.0)),
    "produtos_digitais": (60, (19.0, 149.0), (0.0, 0.0)),
}
# Each synthetic product sells about as often as an average Olist product.
SYNTHETIC_SALES_WEIGHT = 8.0


@dataclass
class Catalog:
    categories: pd.DataFrame  # key, name_source, name_en, policy_class, is_synthetic, nouns
    products: pd.DataFrame    # key, category_key, name, olist_product_id, base_price,
                              # base_freight, sales_weight, fixed_price (gift cards sell at face value)


def load_categories(seed_path: Path, olist_category_names: set[str]) -> pd.DataFrame:
    cats = pd.read_csv(seed_path)
    missing = olist_category_names - set(cats["name_source"])
    if missing:
        raise ValueError(f"categories.csv has no mapping for Olist categories: {sorted(missing)}")
    cats["key"] = np.arange(len(cats))
    cats["is_synthetic"] = ~cats["name_source"].isin(olist_category_names)
    cats["nouns"] = cats["product_nouns"].str.split(";")
    return cats.drop(columns="product_nouns")


def _names(rng: np.random.Generator, nouns_per_row: list[list[str]]) -> list[str]:
    names = []
    for nouns in nouns_per_row:
        noun = nouns[rng.integers(len(nouns))]
        names.append(noun if rng.random() < 0.4 else f"{noun}, {COLORS[rng.integers(len(COLORS))]}")
    return names


def build(rng: np.random.Generator, seed_path: Path, olist_products: pd.DataFrame) -> Catalog:
    olist_names = set(olist_products["category_source"].dropna())
    cats = load_categories(seed_path, olist_names)
    key_by_source = pd.Series(cats["key"].to_numpy(), index=cats["name_source"])
    nouns_by_source = dict(zip(cats["name_source"], cats["nouns"]))

    # Olist products keep their keys (0..n-1); category NULL stays NULL.
    category_key = olist_products["category_source"].map(key_by_source)
    nouns = [nouns_by_source.get(src, UNCATEGORIZED_NOUNS) if isinstance(src, str) else UNCATEGORIZED_NOUNS
             for src in olist_products["category_source"]]
    olist_part = pd.DataFrame({
        "key": olist_products["key"].to_numpy(),
        "category_key": pd.array(category_key, dtype="Int64"),
        "name": _names(rng, nouns),
        "olist_product_id": olist_products["olist_product_id"].to_numpy(),
        "base_price": olist_products["mean_price"].to_numpy(),
        "base_freight": olist_products["mean_freight"].to_numpy(),
        "sales_weight": olist_products["sales"].to_numpy(dtype=float),
        "fixed_price": False,
    })

    # Synthetic products for the three synthetic categories.
    rows = []
    next_key = len(olist_part)
    for source, (count, price_range, freight_range) in SYNTHETIC_PRODUCTS.items():
        cat_nouns = nouns_by_source[source]
        for i in range(count):
            noun = cat_nouns[i % len(cat_nouns)]
            if price_range is None:  # gift card: price is the face value in its name
                price = float(noun.rsplit(" ", 1)[-1])
                name = noun
            else:
                price = round(float(rng.uniform(*price_range)), 2)
                name = _names(rng, [[noun]])[0]
            rows.append({
                "key": next_key, "category_key": int(key_by_source[source]), "name": name,
                "olist_product_id": None, "base_price": price,
                "base_freight": round(float(rng.uniform(*freight_range)), 2),
                "sales_weight": SYNTHETIC_SALES_WEIGHT,
                "fixed_price": price_range is None,
            })
            next_key += 1
    synthetic_part = pd.DataFrame(rows).astype({"category_key": "Int64"})

    products = pd.concat([olist_part, synthetic_part], ignore_index=True)
    return Catalog(categories=cats, products=products)


def add_products(catalog: Catalog, new: pd.DataFrame) -> pd.DataFrame:
    """Append products (e.g. demo scenario products) and return them with assigned keys."""
    start = int(catalog.products["key"].max()) + 1
    new = new.copy()
    new["key"] = np.arange(start, start + len(new))
    catalog.products = pd.concat([catalog.products, new], ignore_index=True)
    return new
