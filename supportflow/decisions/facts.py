"""Read what the rules engine needs from PostgreSQL.

Every query here is keyed by primary key or by an indexed foreign key
(support_tickets_order, ticket_items' primary key), so loading the facts for one request
touches a handful of rows whatever the size of the orders table.
"""

from __future__ import annotations

from datetime import datetime

import psycopg
from psycopg.rows import dict_row

from supportflow.rules import Line, Order, PolicySet, PolicyVersion, Precedence, PriorTicket, Verification


def load_policies(conn: psycopg.Connection) -> PolicySet:
    """The active version of every policy and the active precedence rules."""
    with conn.cursor(row_factory=dict_row) as cur:
        versions = cur.execute("""
            SELECT p.code, v.policy_version_id, p.title, v.params
            FROM policy_versions v JOIN policies p USING (policy_id)
            WHERE v.is_active""").fetchall()
        rules = cur.execute("""
            SELECT a.code AS policy, b.code AS over, r.scope, r.resolution
            FROM policy_precedence r
            JOIN policies a ON a.policy_id = r.policy_id
            JOIN policies b ON b.policy_id = r.over_policy_id
            WHERE r.is_active
            ORDER BY r.precedence_id""").fetchall()
    return PolicySet(
        {v["code"]: PolicyVersion(v["code"], v["policy_version_id"], v["title"], v["params"])
         for v in versions},
        tuple(Precedence(r["policy"], r["over"], r["scope"], r["resolution"]) for r in rules))


# The order facts every decision starts from (shown on the manager's decision trace page).
LOCK_ORDER_SQL = """SELECT order_id, customer_id, status::text AS status, purchased_at, shipped_at,
       delivered_at, last_tracking_at, estimated_delivery_date
FROM orders WHERE order_id = %(order_id)s FOR UPDATE"""

ORDER_LINES_SQL = """SELECT oi.line_no, p.name, oi.price, oi.freight, c.name_en,
       coalesce(c.policy_class::text, 'unknown') AS policy_class
FROM order_items oi
JOIN products p USING (product_id)
LEFT JOIN categories c USING (category_id)
WHERE oi.order_id = %(order_id)s
ORDER BY oi.line_no"""


# The owner's other tickets on the order, with the lines each covered (POL-02's one damage claim, POL-04).
PRIOR_TICKETS_SQL = """SELECT t.ticket_id, t.intent::text AS intent, t.status::text AS status,
       t.outcome::text AS outcome, t.created_at, t.refund_kind::text AS refund_kind,
       t.refund_amount, t.decided_at,
       array(SELECT ti.line_no FROM ticket_items ti WHERE ti.ticket_id = t.ticket_id) AS lines
FROM support_tickets t
WHERE t.order_id = %(order_id)s AND t.ticket_id IS DISTINCT FROM %(exclude)s::integer
  -- the order owner's own tickets: a stranger's refused request doesn't count against them
  AND t.customer_id = (SELECT customer_id FROM orders WHERE order_id = %(order_id)s)
ORDER BY t.created_at, t.ticket_id"""

# The rules engine's latest decision on a ticket (agent decisions cite its policies).
LATEST_ENGINE_DECISION_SQL = """SELECT governing_policy_code, policy_codes, policy_version_ids
FROM audit_events
WHERE ticket_id = %(ticket_id)s AND actor_user_id IS NULL AND rule_trace ? 'checks'
ORDER BY event_id DESC LIMIT 1"""


def lock_order(conn: psycopg.Connection, order_id: int) -> Order | None:
    """Load an order and its lines, locking the order row until the transaction ends.

    Every decision on an order takes this lock first, so two requests on the same order are
    decided one after the other: the second one sees the first one's refund (POL-04). The
    unique index on full refunds is the backstop if a writer ever skips the lock.
    """
    with conn.cursor(row_factory=dict_row) as cur:
        row = cur.execute(LOCK_ORDER_SQL, {"order_id": order_id}).fetchone()
        if row is None:
            return None
        lines = cur.execute(ORDER_LINES_SQL, {"order_id": order_id}).fetchall()
    return Order(**row, lines=tuple(
        Line(r["line_no"], r["name"], r["price"], r["freight"], r["name_en"], r["policy_class"])
        for r in lines))


def prior_tickets(conn: psycopg.Connection, order_id: int, exclude_ticket: int | None = None
                  ) -> tuple[PriorTicket, ...]:
    """Earlier tickets on the order, with the lines each approved refund covered."""
    with conn.cursor(row_factory=dict_row) as cur:
        rows = cur.execute(PRIOR_TICKETS_SQL, {"order_id": order_id, "exclude": exclude_ticket}).fetchall()
    return tuple(PriorTicket(
        r["ticket_id"], r["intent"], r["status"], r["outcome"], r["created_at"], r["refund_kind"],
        r["refund_amount"], frozenset(r["lines"]) if r["refund_kind"] else frozenset(),
        r["decided_at"]) for r in rows)


def verification(conn: psycopg.Connection, customer_id: int, now: datetime) -> Verification:
    """POL-05 status at `now` (a verification dated after the demo clock doesn't count yet)."""
    row = conn.execute("""
        SELECT email_verified_at, phone_confirmed_at
        FROM customer_verification WHERE customer_id = %s""", (customer_id,)).fetchone()
    if row is None:
        return Verification(False, False)
    email, phone = row
    return Verification(email is not None and email <= now, phone is not None and phone <= now)


def user_for_customer(conn: psycopg.Connection, customer_id: int) -> int | None:
    """The customer's login, if they have one (only demo customers do)."""
    row = conn.execute("SELECT user_id FROM app_users WHERE customer_id = %s", (customer_id,)).fetchone()
    return row[0] if row else None
