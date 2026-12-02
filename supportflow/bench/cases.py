"""What the benchmark measures: every page query, with parameters picked from the database.

Parameters are chosen for the worst realistic case at each scale (the customer with the most
orders, the ticket with the most audit events, a deep page of the audit log), so a query
that grows with the data shows it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Callable

import psycopg

from supportflow import clock
from supportflow.ai.embeddings import SIMILAR_TICKETS_SQL
from supportflow.decisions.facts import LOCK_ORDER_SQL, ORDER_LINES_SQL
from supportflow.web import queries as q
from supportflow.web.views.manager import DECISIONS

PRIOR_TICKETS_SQL = """
SELECT t.ticket_id, t.intent::text AS intent, t.status::text AS status, t.outcome::text AS outcome,
       t.created_at, t.refund_kind::text AS refund_kind, t.refund_amount, t.decided_at,
       array(SELECT ti.line_no FROM ticket_items ti WHERE ti.ticket_id = t.ticket_id) AS lines
FROM support_tickets t
WHERE t.order_id = %(order_id)s AND t.ticket_id IS DISTINCT FROM %(exclude)s::integer
ORDER BY t.created_at, t.ticket_id"""

# The audit log with OFFSET instead of a keyset cursor: not used by the app, measured to
# show why the app pages by cursor.
AUDIT_LOG_OFFSET = q.AUDIT_LOG.replace(
    "LIMIT %(limit)s", "LIMIT %(limit)s OFFSET %(offset)s")


@dataclass(frozen=True)
class Case:
    name: str
    page: str                      # where the app runs it
    sql: str
    params: Callable[[dict], dict]
    note: str = ""
    lock: bool = False             # takes a row lock: run inside a rolled-back transaction


def audit(ctx: dict, **kw) -> dict:
    base = dict(actions=DECISIONS, agent_outcome=None, policy=None, by=None, number=None,
                before_ts=None, before_id=None, limit=26)
    return base | kw


CASES: list[Case] = [
    # customer
    Case("customer_orders", "My orders", q.CUSTOMER_ORDERS,
         lambda c: dict(customer_id=c["heavy_customer"], before_ts=None, before_id=None, limit=11),
         "first page for the customer with the most orders"),
    Case("customer_orders_page2", "My orders", q.CUSTOMER_ORDERS,
         lambda c: dict(customer_id=c["heavy_customer"], before_ts=c["orders_cursor"][0],
                        before_id=c["orders_cursor"][1], limit=11), "second page (keyset cursor)"),
    Case("customer_tickets", "My tickets", q.CUSTOMER_TICKETS,
         lambda c: dict(customer_id=c["ticket_customer"], limit=50)),
    Case("order_for_customer", "Request form", q.ORDER_FOR_CUSTOMER,
         lambda c: dict(order_id=c["busy_order"], customer_id=c["busy_order_customer"])),
    Case("order_lines", "Request form", q.ORDER_LINES, lambda c: dict(order_id=c["busy_order"])),
    Case("order_tickets", "Request form", q.ORDER_TICKETS, lambda c: dict(order_id=c["busy_order"])),
    Case("ticket", "Ticket, workspace, trace", q.TICKET, lambda c: dict(ticket_id=c["busy_ticket"])),
    Case("ticket_notes", "Ticket, workspace, trace", q.TICKET_NOTES, lambda c: dict(ticket_id=c["busy_ticket"])),
    Case("ticket_events", "Ticket, workspace, trace", q.TICKET_EVENTS, lambda c: dict(ticket_id=c["busy_ticket"])),
    # agent
    Case("queue", "Agent queue", q.QUEUE, lambda c: dict(code=None)),
    Case("queue_counts", "Agent queue", q.QUEUE_COUNTS, lambda c: {}),
    Case("customer_history", "Agent workspace", q.CUSTOMER_HISTORY,
         lambda c: dict(customer_id=c["heavy_customer"], ticket_id=c["busy_ticket"])),
    Case("latest_engine_decision", "Agent workspace", q.LATEST_ENGINE_DECISION,
         lambda c: dict(ticket_id=c["busy_ticket"])),
    Case("similar_tickets", "Agent workspace", SIMILAR_TICKETS_SQL,
         lambda c: dict(ticket_id=c["embedded_ticket"], k=4), "exact pgvector scan, grouped by wording"),
    # manager
    Case("audit_log", "Audit log", q.AUDIT_LOG, lambda c: audit(c), "newest 25 decisions"),
    Case("audit_log_policy", "Audit log", q.AUDIT_LOG, lambda c: audit(c, policy="POL-09"),
         "filtered to POL-09"),
    Case("audit_log_agents", "Audit log", q.AUDIT_LOG, lambda c: audit(c, by="agent"),
         "filtered to agent decisions"),
    Case("audit_log_number", "Audit log", q.AUDIT_LOG, lambda c: audit(c, number=c["busy_order"]),
         "search by order number"),
    Case("audit_log_deep", "Audit log", q.AUDIT_LOG,
         lambda c: audit(c, before_ts=c["deep_cursor"][0], before_id=c["deep_cursor"][1]),
         "page near the oldest decisions, keyset cursor"),
    Case("audit_log_deep_offset", "(not used)", AUDIT_LOG_OFFSET,
         lambda c: audit(c, offset=c["deep_offset"]), "the same page with OFFSET, for comparison"),
    Case("audit_summary", "Audit log", q.AUDIT_SUMMARY,
         lambda c: dict(since=clock.now() - timedelta(days=7))),
    Case("active_policies", "Policies", q.ACTIVE_POLICIES, lambda c: {}),
    Case("policy_history", "Policies", q.POLICY_HISTORY, lambda c: dict(code="POL-01"),
         "decision count per version"),
    # decision service
    Case("lock_order", "Every decision", LOCK_ORDER_SQL.replace("%s", "%(order_id)s"),
         lambda c: dict(order_id=c["busy_order"]), "SELECT ... FOR UPDATE", lock=True),
    Case("order_lines_facts", "Every decision", ORDER_LINES_SQL.replace("%s", "%(order_id)s"),
         lambda c: dict(order_id=c["busy_order"])),
    Case("prior_tickets", "Every decision", PRIOR_TICKETS_SQL,
         lambda c: dict(order_id=c["busy_order"], exclude=None)),
]


def pick(conn: psycopg.Connection) -> dict:
    """Representative parameter values for this database (worst realistic case)."""
    one = lambda sql, *a: conn.execute(sql, a).fetchone()          # noqa: E731
    ctx: dict = {}
    ctx["heavy_customer"] = one("""SELECT customer_id FROM orders GROUP BY customer_id
                                   ORDER BY count(*) DESC, customer_id LIMIT 1""")[0]
    ctx["orders_cursor"] = one("""SELECT purchased_at, order_id FROM orders WHERE customer_id = %s
                                  ORDER BY purchased_at DESC, order_id DESC OFFSET 9 LIMIT 1""",
                               ctx["heavy_customer"]) or (None, None)
    ctx["ticket_customer"] = one("""SELECT customer_id FROM support_tickets GROUP BY customer_id
                                    ORDER BY count(*) DESC, customer_id LIMIT 1""")[0]
    ctx["busy_order"], ctx["busy_order_customer"] = one(
        """SELECT order_id, customer_id FROM support_tickets GROUP BY order_id, customer_id
           ORDER BY count(*) DESC, order_id LIMIT 1""")
    ctx["busy_ticket"] = one("""SELECT ticket_id FROM audit_events GROUP BY ticket_id
                                ORDER BY count(*) DESC, ticket_id LIMIT 1""")[0]
    ctx["escalated_ticket"] = (one("SELECT min(ticket_id) FROM support_tickets WHERE status = 'escalated'")[0]
                               or ctx["busy_ticket"])
    row = one("SELECT min(ticket_id) FROM ticket_embeddings")
    ctx["embedded_ticket"] = row[0] if row else None
    decisions = one("SELECT count(*) FROM audit_events WHERE action = ANY(%s)", DECISIONS)[0]
    ctx["deep_offset"] = max(decisions - 50, 0)              # 50 rows from the oldest
    ctx["deep_cursor"] = one("""SELECT created_at, event_id FROM audit_events WHERE action = ANY(%s)
                                ORDER BY created_at DESC, event_id DESC OFFSET %s LIMIT 1""",
                             DECISIONS, max(ctx["deep_offset"] - 1, 0))
    ctx["decisions"] = decisions
    return ctx
