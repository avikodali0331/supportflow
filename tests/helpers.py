"""Helpers that insert fresh test customers and demo-scenario orders (see conftest.py)."""

from __future__ import annotations

from datetime import timedelta
from itertools import count

from supportflow.data import demo
from supportflow.decisions import NewRequest

from .test_rules import NOW, scenario_order

_ids = count(1)


def staff(conn, role: str) -> int:
    return conn.execute("SELECT user_id FROM app_users WHERE role = %s", (role,)).fetchone()[0]


def customer(conn, verified=(True, True)) -> int:
    n = next(_ids)
    cid = conn.execute("""INSERT INTO customers (created_at, full_name, email) VALUES (%s, %s, %s)
                          RETURNING customer_id""",
                       (NOW - timedelta(days=500), f"Customer {n}", f"c{n}@supportflow.test")).fetchone()[0]
    conn.execute("INSERT INTO app_users (email, password_hash, role, display_name, customer_id) "
                 "VALUES (%s, 'x', 'customer', %s, %s)", (f"c{n}@supportflow.test", f"Customer {n}", cid))
    email, phone = verified
    long_ago = NOW - timedelta(days=400)
    conn.execute("INSERT INTO customer_verification VALUES (%s, %s, %s)",
                 (cid, long_ago if email else None, long_ago if phone else None))
    return cid


def order(conn, code: str, customer_id: int) -> int:
    """Insert one demo-scenario order (same dates and prices as the demo accounts)."""
    o = scenario_order(code)
    oid = conn.execute("""
        INSERT INTO orders (customer_id, purchased_at, shipped_at, delivered_at, last_tracking_at,
                            estimated_delivery_date, status)
        VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING order_id""",
        (customer_id, o.purchased_at, o.shipped_at, o.delivered_at, o.last_tracking_at,
         o.estimated_delivery_date, o.status)).fetchone()[0]
    scenario = next(s for s in demo.SCENARIOS if s.code == code)
    for line, spec in zip(o.lines, scenario.lines):
        pid = conn.execute("""INSERT INTO products (category_id, name)
                              SELECT category_id, %s FROM categories WHERE name_source = %s
                              RETURNING product_id""", (spec.product, spec.category)).fetchone()[0]
        conn.execute("INSERT INTO order_items VALUES (%s, %s, %s, %s, %s)",
                     (oid, line.line_no, pid, line.price, line.freight))
    return oid


def request(cid: int, oid: int | None, intent: str, **kw) -> NewRequest:
    return NewRequest(requester_customer_id=cid, order_id=oid, intent=intent,
                      idempotency_key=kw.pop("key", f"k{next(_ids)}"), **kw)


def events(conn, ticket_id: int) -> list[tuple]:
    return conn.execute("""SELECT action, actor_user_id, governing_policy_code, policy_codes, reason_codes
                           FROM audit_events WHERE ticket_id = %s ORDER BY event_id""", (ticket_id,)).fetchall()
