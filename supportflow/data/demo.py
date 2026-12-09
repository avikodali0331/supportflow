"""Demo accounts and scenario orders for the class demo.

Every demo customer gets one order per scenario, each set up to exercise one policy path
(the scenarios the professor asked to see: expired windows, damage claims, lost shipments,
repeat refunds, policy conflicts and so on). Dates are relative to the build's "as of"
moment, so "delivered 14 days ago" is true whenever the database is rebuilt.

Mariana Souza, the presenters' account, gets SCENARIOS exactly as written (the demo script
and the mockups follow them). The thirty class accounts get the same scenarios with their
own products and day counts (VARIANTS), so no two accounts look alike, yet every account can
try every policy path without using up anyone else's.

Staff accounts (agents and managers) are created here too. Their password comes from the
SUPPORTFLOW_DEMO_PASSWORD environment variable; it is never stored in the repository.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from datetime import date, timedelta

import numpy as np
import pandas as pd

from supportflow.holidays import holiday_period
from supportflow.security import hash_password

from .names import slug

DEMO_DOMAIN = "supportflow.test"

PRESENTER = "Mariana Souza"
CLASS_CUSTOMERS = [
    "Lucas Pereira", "Juliana Alves", "Bruno Carvalho", "Fernanda Rocha", "Thiago Martins",
    "Camila Ribeiro", "Gabriel Santos", "Larissa Oliveira", "Pedro Almeida", "Beatriz Fernandes",
    "Rodrigo Costa", "Amanda Lopes", "Felipe Barbosa", "Isabela Nunes", "Gustavo Moreira",
    "Leticia Freitas", "Vinicius Duarte", "Helena Castro", "Caio Azevedo", "Rafaela Gomes",
    "Matheus Teixeira", "Carolina Mendes", "Eduardo Pinto", "Bianca Correia", "Leonardo Cardoso",
    "Sofia Araujo", "Henrique Monteiro", "Valentina Rezende", "Daniel Viana", "Livia Barros",
]
DEMO_CUSTOMERS = [PRESENTER, *CLASS_CUSTOMERS]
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

HOLIDAY_DAYS = 38   # Mariana's holiday order is returned on day 38 of POL-08's 45


# The class accounts' versions of each scenario: products that keep the scenario's policy
# path (category class, price band) and a range of days that keeps its outcome. The pools
# don't share products, so no account has the same product twice.
#   damage_electronics_day14  electronics, R$ 500 or less, delivered day 8-14: past POL-02's 7, within POL-09's 14
#   lost_shipment             no delivery, estimate 16-30 days ago: past POL-03's 15
#   return_in_window          delivered day 2-20 of POL-01's 30
#   already_refunded          refunded on day 24 after delivery, more than 30 days ago
#   return_expired            delivered day 56-80: past POL-01's 30 and POL-08's 45, bought before the holidays
#   disputed_delivery         delivered day 2-10, the customer says it never came (POL-10)
#   high_value                over R$ 1,000 and returnable: POL-05 verification
#   holiday_conflict          holiday order delivered day 32-44: POL-01's 30 against POL-08's 45
#   non_returnable_perishable perishable (POL-06), delivered day 1-6, so a damage claim is still in time
#   damage_no_photos          R$ 500 or less, delivered day 1-6 of POL-02's 7
#   damage_over_limit         R$ 500-1,000, delivered day 1-6: above POL-02's automatic limit
#   partial_refund            two lines, delivered day 3-20
#   damage_late_standard      not electronics, delivered day 8-20: past POL-02's 7
#   unknown_category          a category with no policy class, delivered day 2-20
#   in_transit                shipped, estimate 3-8 days ahead
#   missing_delivery_date     marked delivered with no date, estimate 8-20 days ago
#   gift_card                 a gift card (POL-06), delivered day 5-40
#   history_*                 ordinary past orders
VARIANTS: dict[str, list[tuple[Line, ...]]] = {code: [tuple(Line(*ln) for ln in lines) for lines in pool] for code, pool in {
    "damage_electronics_day14": [
        [("Bluetooth earbuds", "telefonia", 249.90, 14.90)], [("Webcam", "informatica_acessorios", 319.00, 15.50)],
        [("Gaming headset", "consoles_games", 459.90, 18.90)], [("Smart speaker", "eletronicos", 349.00, 16.40)],
        [("Game controller", "consoles_games", 389.00, 15.90)], [("Power bank", "telefonia", 189.90, 12.90)],
        [("Mechanical keyboard", "informatica_acessorios", 429.00, 17.50)]],
    "lost_shipment": [
        [("Floor lamp", "moveis_decoracao", 219.00, 24.90)], [("Kitchen scale", "utilidades_domesticas", 89.90, 11.40)],
        [("Board game", "brinquedos", 159.90, 14.20)], [("Travel backpack", "malas_acessorios", 249.00, 19.90)],
        [("Throw blanket", "casa_conforto", 139.90, 15.60)], [("Tower fan", "climatizacao", 279.00, 29.90)]],
    "return_in_window": [
        [("Queen sheet set", "cama_mesa_banho", 179.90, 14.90)], [("Sneakers", "fashion_calcados", 299.90, 16.90)],
        [("Men's jacket", "fashion_roupa_masculina", 349.00, 15.90)],
        [("Summer dress", "fashion_roupa_feminina", 189.90, 12.90)],
        [("Decorative cushion", "moveis_decoracao", 79.90, 10.90)],
        [("Sunglasses", "fashion_bolsas_e_acessorios", 229.00, 11.90)]],
    "already_refunded": [
        [("Leather boots", "fashion_calcados", 399.00, 19.90)], [("Track jacket", "fashion_esporte", 219.90, 13.90)],
        [("Cardigan", "fashion_roupa_feminina", 159.90, 12.40)], [("Wallet", "fashion_bolsas_e_acessorios", 129.00, 9.90)],
        [("Sandals", "fashion_calcados", 189.00, 13.50)]],
    "return_expired": [
        [("Picture frame set", "moveis_decoracao", 99.90, 12.90)],
        [("Storage box set", "utilidades_domesticas", 74.90, 10.90)], [("Jigsaw puzzle", "brinquedos", 69.90, 9.90)],
        [("Scented candle set", "casa_conforto_2", 84.90, 10.50)], [("Cookbook", "livros_interesse_geral", 89.00, 8.90)],
        [("Laundry basket", "utilidades_domesticas", 59.90, 9.90)]],
    "disputed_delivery": [
        [("Air fryer", "eletroportateis", 399.90, 22.90)], [("Electric kettle", "eletroportateis", 149.90, 14.90)],
        [("Hair dryer", "beleza_saude", 189.00, 13.90)], [("Dog bed", "pet_shop", 159.00, 17.90)],
        [("Cordless drill", "construcao_ferramentas_construcao", 329.00, 21.90)],
        [("Blender", "eletroportateis", 219.90, 18.90)]],
    "high_value": [
        [("Refrigerator", "eletrodomesticos", 3299.00, 149.00)], [("Standing desk", "moveis_escritorio", 1890.00, 89.90)],
        [("Acoustic guitar", "instrumentos_musicais", 1149.00, 49.90)],
        [("Stand mixer", "eletrodomesticos_2", 1499.00, 59.90)],
        [("Armchair", "moveis_colchao_e_estofado", 1690.00, 99.00)]],
    "holiday_conflict": [
        [("Building blocks", "brinquedos", 289.90, 19.90)], [("Remote control car", "brinquedos", 249.00, 17.90)],
        [("Plush bear", "brinquedos", 119.90, 11.90)], [("String lights", "artigos_de_natal", 89.90, 10.90)],
        [("Ornament set", "artigos_de_natal", 129.90, 12.90)],
        [("Party decorations set", "artigos_de_festas", 99.90, 11.90)]],
    "non_returnable_perishable": [
        [("Gourmet coffee beans", "alimentos_bebidas", 89.90, 12.90)], [("Olive oil set", "alimentos_bebidas", 149.90, 14.90)],
        [("Tea sampler", "alimentos_bebidas", 69.90, 10.90)], [("Wine bottle set", "bebidas", 259.00, 24.90)],
        [("Honey jar set", "alimentos", 79.90, 11.90)], [("Rose bouquet", "flores", 129.90, 15.90)]],
    "damage_no_photos": [
        [("Wall clock", "moveis_decoracao", 149.00, 14.90)], [("Dutch oven", "la_cuisine", 329.00, 22.90)],
        [("Drip coffee maker", "portateis_casa_forno_e_cafe", 199.90, 18.90)],
        [("Pendant lamp", "construcao_ferramentas_iluminacao", 249.00, 19.90)],
        [("Knife set", "la_cuisine", 279.00, 16.90)], [("Electric toothbrush", "beleza_saude", 229.90, 12.90)]],
    "damage_over_limit": [
        [("Bookcase", "moveis_sala", 689.00, 59.90)], [("Microwave oven", "eletrodomesticos", 749.00, 49.90)],
        [("Dresser", "moveis_quarto", 899.00, 79.90)], [("Coffee table", "moveis_sala", 579.00, 54.90)],
        [("Baby stroller", "bebes", 849.00, 39.90)], [("Adjustable dumbbells", "esporte_lazer", 629.00, 44.90)]],
    "partial_refund": [
        [("Marker set", "papelaria", 34.90, 6.90), ("Sketchbook", "artes", 42.00, 6.90)],
        [("Running shorts", "fashion_esporte", 79.90, 9.90), ("Sports bra", "fashion_esporte", 89.90, 9.90)],
        [("Novel", "livros_interesse_geral", 49.90, 8.50), ("Travel guide", "livros_interesse_geral", 64.90, 8.50)],
        [("Body lotion", "beleza_saude", 59.90, 8.90), ("Sunscreen SPF 50", "beleza_saude", 69.90, 8.90)],
        [("Dog leash", "pet_shop", 49.90, 7.90), ("Cat scratching post", "pet_shop", 129.90, 14.90)],
        [("Kids' T-shirt", "fashion_roupa_infanto_juvenil", 39.90, 7.50),
         ("Kids' pajamas", "fashion_roupa_infanto_juvenil", 69.90, 7.50)]],
    "damage_late_standard": [
        [("Desk organizer", "papelaria", 89.90, 10.90)], [("Watering can", "ferramentas_jardim", 59.90, 12.90)],
        [("Toaster", "eletroportateis", 159.90, 14.90)],
        [("Ceiling light", "construcao_ferramentas_iluminacao", 199.00, 17.90)],
        [("Pet carrier", "pet_shop", 219.00, 19.90)], [("Garden tool set", "ferramentas_jardim", 179.00, 18.90)]],
    "unknown_category": [
        [("Novelty lamp", "cool_stuff", 119.90, 12.90)], [("Gadget kit", "cool_stuff", 149.90, 13.90)],
        [("Collectible figure", "cool_stuff", 199.90, 14.90)], [("Variety pack", "market_place", 79.90, 11.90)],
        [("Marketplace bundle", "market_place", 129.90, 13.90)]],
    "in_transit": [
        [("Camping tent", "esporte_lazer", 459.00, 29.90)], [("Luggage set", "malas_acessorios", 599.00, 39.90)],
        [("Cookware set", "la_cuisine", 389.00, 27.90)], [("Weighted blanket", "casa_conforto", 279.00, 22.90)],
        [("Ladder", "construcao_ferramentas_construcao", 329.00, 34.90)],
        [("Air humidifier", "climatizacao", 199.90, 16.90)]],
    "missing_delivery_date": [
        [("Soundbar", "audio", 899.00, 34.90)], [("Microphone", "audio", 359.00, 15.90)],
        [("Digital camera", "eletronicos", 949.00, 24.90)], [("Action camera", "cine_foto", 799.00, 19.90)],
        [("Tripod", "cine_foto", 189.00, 15.90)]],
    "gift_card": [
        [("Gift card R$ 50", "vale_presente", 50.00, 0.00)], [("Gift card R$ 200", "vale_presente", 200.00, 0.00)]],
    "history_planner": [
        [("Wristwatch", "relogios_presentes", 329.00, 14.90)],
        [("Hammer", "construcao_ferramentas_ferramentas", 49.90, 9.90)], [("Cologne", "perfumaria", 199.00, 11.90)],
        [("Vinyl record", "musica", 149.90, 10.90)], [("Acrylic paint set", "artes", 89.90, 10.90)],
        [("Biography", "livros_interesse_geral", 69.90, 8.90)]],
    "history_pan": [
        [("Toaster oven", "portateis_casa_forno_e_cafe", 349.00, 22.90)],
        [("Food processor", "portateis_cozinha_e_preparadores_de_alimentos", 429.00, 24.90)],
        [("Garden hose", "ferramentas_jardim", 119.90, 16.90)], [("Ceiling fan", "casa_construcao", 389.00, 29.90)],
        [("Backpack", "fashion_bolsas_e_acessorios", 199.00, 14.90)],
        [("Swimsuit", "fashion_underwear_e_moda_praia", 129.90, 9.90)]],
}.items()}

# Days before "as of" each scenario's class versions are delivered (or, without a delivery,
# when the estimate falls), drawn uniformly from these inclusive ranges.
VARIANT_DAYS = {
    "damage_electronics_day14": (8, 14), "lost_shipment": (16, 30), "return_in_window": (2, 20),
    "already_refunded": (45, 90), "return_expired": (56, 80), "disputed_delivery": (2, 10),
    "high_value": (3, 12), "holiday_conflict": (32, 44), "non_returnable_perishable": (1, 6),
    "damage_no_photos": (1, 6), "damage_over_limit": (1, 6), "partial_refund": (3, 20),
    "damage_late_standard": (8, 20), "unknown_category": (2, 20), "in_transit": (-8, -3),
    "missing_delivery_date": (8, 20), "gift_card": (5, 40), "history_planner": (90, 180),
    "history_pan": (150, 260),
}


def variant(s: Scenario, lines: tuple[Line, ...], rng: np.random.Generator) -> Scenario:
    """A class account's version of scenario `s`: other products, other days, same outcome."""
    lo, hi = VARIANT_DAYS[s.code]
    day = int(rng.integers(lo, hi + 1))
    pick = lambda a, b: int(rng.integers(a, b + 1))  # noqa: E731
    if s.code == "lost_shipment":           # never delivered; the estimate passed `day` days ago
        shipped = day + pick(3, 6)
        return replace(s, lines=lines, purchased=shipped + pick(1, 3), shipped=shipped, estimated=day,
                       last_tracking=shipped - pick(1, 3))
    if s.code == "in_transit":              # shipped recently, estimate `-day` days ahead
        shipped = pick(1, 4)
        return replace(s, lines=lines, purchased=shipped + pick(1, 2), shipped=shipped, estimated=day,
                       last_tracking=pick(0, 1))
    if s.code == "missing_delivery_date":   # marked delivered, no date; the estimate passed `day` days ago
        shipped = day + pick(3, 5)
        return replace(s, lines=lines, purchased=shipped + pick(1, 2), shipped=shipped, estimated=day)
    if s.code == "gift_card":               # delivered by email on the day it was bought
        return replace(s, lines=lines, purchased=day, shipped=day, delivered=day, estimated=day)
    if s.code == "holiday_conflict":        # dates come from holiday_purchase_date at build time
        return replace(s, lines=lines, delivered=day)
    shipped = day + pick(1, 3)
    return replace(s, lines=lines, purchased=shipped + pick(1, 2), shipped=shipped, delivered=day,
                   estimated=day - pick(0, 5))


def class_scenarios(rng: np.random.Generator, accounts: int) -> list[list[Scenario]]:
    """Each class account's scenarios. Products go round each pool in a shuffled order, so
    every product is used about equally and neighbouring accounts differ."""
    orders = [list(range(len(VARIANTS[s.code]))) for s in SCENARIOS]
    for o in orders:
        rng.shuffle(o)
    return [[variant(s, VARIANTS[s.code][order[(i + offset) % len(order)]], rng)
             for offset, (s, order) in enumerate(zip(SCENARIOS, orders))]
            for i in range(accounts)]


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
    """One catalog product per distinct scenario line, Mariana's and the class accounts'."""
    seen: dict[str, Line] = {}
    for lines in [s.lines for s in SCENARIOS] + [v for pool in VARIANTS.values() for v in pool]:
        for line in lines:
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

    skipped = []
    # Drawn from a spawned generator, so Mariana's orders are the same as without the class accounts.
    per_account = [list(SCENARIOS), *class_scenarios(rng.spawn(1)[0], len(CLASS_CUSTOMERS))]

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
        # Email verified, phone not confirmed: every account, Mariana's included, can show the
        # POL-05 verification path on its high-value order.
        verification.append({"customer_key": ckey, "email_verified_at": created + pd.Timedelta(hours=2),
                             "phone_confirmed_at": pd.NaT})

        for s in per_account[i]:
            if s.code == "holiday_conflict":
                holiday = (holiday_purchase_date(as_of.date(), s.delivered or HOLIDAY_DAYS)
                           or holiday_purchase_date(as_of.date(), HOLIDAY_DAYS))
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
                             "product": s.lines[0].product, "demonstrates": s.demonstrates})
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
