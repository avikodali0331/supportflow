"""Helpers shared by the customer, agent and manager pages."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime

import psycopg
from fastapi import Request
from psycopg.rows import dict_row

from supportflow.ai import summarize_ticket
from supportflow.decisions import InvalidState, NotFound, SimulatedProvider, TicketResult, execute_refund

from .. import format as fmt
from .. import queries as q

log = logging.getLogger("supportflow.web")
PROVIDER = SimulatedProvider()       # the demo's payment provider (always succeeds)


def page(found: list[dict], size: int, ts_key: str, id_key: str) -> tuple[list[dict], str | None]:
    """One page of a keyset query that fetched `size + 1` rows, and the cursor for the next page (or None)."""
    if len(found) <= size:
        return found, None
    found = found[:size]
    return found, cursor(found[-1][ts_key], found[-1][id_key])


def cursor(ts: datetime, row_id: int) -> str:
    """The keyset cursor for the page after the row (`ts`, `row_id`): 'timestamp|id'."""
    return f"{ts.isoformat()}|{row_id}"


def keyset(after: str | None) -> tuple[datetime | None, int | None]:
    """Parse a keyset cursor 'timestamp|id' from the URL; anything else means the first page."""
    try:
        ts, row_id = (after or "").split("|")
        return datetime.fromisoformat(ts), int(row_id)
    except ValueError:
        return None, None


def rows(conn: psycopg.Connection, sql: str, **params) -> list[dict]:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(sql, params).fetchall()


def one(conn: psycopg.Connection, sql: str, **params) -> dict | None:
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute(sql, params).fetchone()


def policy_params(conn: psycopg.Connection, code: str) -> dict:
    """The active version's settings of one policy (pages quote the current numbers)."""
    row = one(conn, q.ACTIVE_POLICY_PARAMS, code=code)
    return row["params"] if row else {}


# Audit actions that record a decision (by the rules or an agent).
DECIDED = ("auto_approve", "auto_deny", "auto_answer", "agent_decision")


@dataclass
class TicketView:
    ticket: dict
    items: list[dict]
    notes: list[dict]
    evidence: list[dict]
    events: list[dict]
    payouts: list[dict]
    order: dict | None = None
    lines: list[dict] = field(default_factory=list)

    def notes_of(self, kind: str) -> list[dict]:
        return [n for n in self.notes if n["kind"] == kind]

    @property
    def request_text(self) -> str | None:
        """The customer's own words: the request, then anything added with photos later."""
        found = self.notes_of("customer_request")
        return "\n\n".join(n["body"] for n in found) if found else None

    @property
    def decided_at(self):
        """When the latest decision (rules or agent) was recorded, or None."""
        done = [e["created_at"] for e in self.events if e["action"] in DECIDED]
        return done[-1] if done else None

    @property
    def file_from(self):
        """POL-03: the first day a too-early lost-shipment claim can be filed, from the latest decision."""
        for e in reversed(self.events):
            if (e["rule_trace"] or {}).get("file_from"):
                return date.fromisoformat(e["rule_trace"]["file_from"])
        return None

    @property
    def why(self) -> list[str]:
        found = self.notes_of("customer_facing_reason")
        lines = found[-1]["body"].split("\n") if found else []
        # An automatic approval reads with the rule that decided it first. Decisions saved before
        # the engine ordered them that way (and every approval, where each check is listed) get the
        # same order here: the deciding policy's reasons first, the rest as they were.
        decided = [e for e in self.events if e["action"] in DECIDED]
        code = decided[-1].get("governing_policy_code") if decided and decided[-1]["action"] == "auto_approve" else None
        return sorted(lines, key=lambda line: code not in line) if code else lines

    @property
    def decision_event(self) -> dict | None:
        """The latest engine decision (it has a rule trace with checks)."""
        found = [e for e in self.events if e["rule_trace"] and "checks" in e["rule_trace"]]
        return found[-1] if found else None

    @property
    def reasons(self) -> list[str]:
        """The decision's reasons, without the note that shipping isn't refunded (not a reason)."""
        return [w for w in self.why if not w.startswith("Shipping (")]

    @property
    def shipping_note(self) -> list[str]:
        return [w for w in self.why if w.startswith("Shipping (")]

    @property
    def open_question(self) -> dict | None:
        """The agent's latest message, while the ticket is open and the customer hasn't answered it."""
        if self.ticket["status"] == "resolved":
            return None
        last = {}
        for n in self.notes:
            if n["kind"] in ("agent_message", "customer_reply"):
                last[n["kind"]] = n
        q, r = last.get("agent_message"), last.get("customer_reply")
        return q if q and (r is None or r["note_id"] < q["note_id"]) else None

    @property
    def conversation(self) -> list[dict]:
        """Customer replies and agent messages, in order."""
        return [n for n in self.notes if n["kind"] in ("customer_reply", "agent_message")]


def find_ticket(conn: psycopg.Connection, ticket_id: int, *, customer_id: int | None = None) -> dict:
    """The ticket row. With customer_id, someone else's ticket is NotFound (not Forbidden)."""
    ticket = one(conn, q.TICKET, ticket_id=ticket_id)
    if ticket is None or (customer_id is not None and ticket["customer_id"] != customer_id):
        raise NotFound(f"ticket {ticket_id}")
    return ticket


def load_ticket(conn: psycopg.Connection, ticket_id: int, *, customer_id: int | None = None) -> TicketView:
    """A ticket with everything the pages show."""
    ticket = find_ticket(conn, ticket_id, customer_id=customer_id)
    view = TicketView(ticket, rows(conn, q.TICKET_ITEMS, ticket_id=ticket_id), rows(conn, q.TICKET_NOTES, ticket_id=ticket_id),
                      rows(conn, q.TICKET_EVIDENCE, ticket_id=ticket_id), rows(conn, q.TICKET_EVENTS, ticket_id=ticket_id),
                      rows(conn, q.TICKET_PAYOUTS, ticket_id=ticket_id))
    if ticket["order_id"]:
        view.order = one(conn, q.ORDER_FOR_CUSTOMER, order_id=ticket["order_id"], customer_id=ticket["customer_id"])
        view.lines = rows(conn, q.ORDER_LINES, order_id=ticket["order_id"])
    return view


def timeline(view: TicketView, *, staff: bool = False) -> list[tuple]:
    """(time, text) entries for the ticket history, in the mockups' words."""
    out = []
    intent = fmt.INTENT_PHRASE.get(view.ticket["intent"], view.ticket["intent"])
    for e in view.events:
        a, codes = e["action"], ", ".join(e["policy_codes"] or [])
        who = e["actor"] if staff and e["actor_role"] in ("agent", "manager") else "an agent"
        text = {
            "received": "Request received" + (" in the chat" if view.ticket["channel"] == "chat" else ""),
            "classified": "Read as " + fmt.INTENT_PHRASE.get((e["rule_trace"] or {}).get("intent"), intent),
            "evidence_requested": "Asked for photos" + (f" (checked against {codes})" if codes else ""),
            "verification_requested": "Asked to confirm email and phone (POL-05)",
            "auto_approve": f"Checked against {codes}. Approved automatically",
            "auto_deny": f"Checked against {codes}. Denied",
            "auto_answer": f"Answered from the order records ({codes})" if codes else "Answered",
            "escalate": f"Sent to a support agent ({codes})" if codes else "Sent to a support agent",
            "agent_decision": f"Decided by {who}",
            "info_requested": f"{who[0].upper() + who[1:]} asked a question",
            "recheck": "Checked again: " + _trigger(e["rule_trace"]),
            "refund_executed": None, "refund_failed": None,
        }.get(a, a)
        if text:
            out.append((e["created_at"], text))
    for p in view.payouts:
        if p["status"] == "succeeded":
            out.append((p["completed_at"] or p["created_at"], f"Refund of {fmt.money(p['amount'])} issued"))
        elif p["status"] == "failed":
            out.append((p["completed_at"] or p["created_at"], "Refund attempt failed; support will try again"))
        else:
            out.append((p["created_at"], f"Refund of {fmt.money(p['amount'])} recorded, payment pending"))
    if staff:
        for n in view.notes_of("agent_note"):
            out.append((n["created_at"], f"Internal note by {n['author']}"))
    return sorted(out, key=lambda x: x[0])


def _trigger(trace: dict | None) -> str:
    t = (trace or {}).get("trigger", "")
    if t == "evidence_added":
        return "photos received"
    if t == "verification_completed":
        return "verification completed"
    if t == "deadline_passed":
        return "verification deadline passed"
    if t.startswith("policy_version:"):
        _, code, version = t.split(":")
        return f"{code} was updated ({version})"
    if t.startswith("precedence:"):
        return "a manager set which policy applies"
    return t or "update"


def pay_refund(conn: psycopg.Connection, result: TicketResult) -> None:
    """Pay an approved refund now (simulated provider)."""
    if result.refund_amount is None:
        return
    try:
        execute_refund(conn, result.ticket_id, PROVIDER)
    except InvalidState:                       # already paid (an idempotent retry of the same request)
        pass
    except Exception:                          # the payout row stays pending; execute_refund can run again
        log.exception("payout for ticket %s failed", result.ticket_id)


def after_decision(request: Request, conn: psycopg.Connection, result: TicketResult) -> None:
    """Pay an approved refund, and brief agents on a new escalation."""
    pay_refund(conn, result)
    llm = request.app.state.llm
    if result.status == "escalated" and llm is not None:
        try:
            summarize_ticket(conn, llm, result.ticket_id)
        except Exception:
            log.exception("summary for ticket %s failed", result.ticket_id)


def policies_for(intent: str, policy_classes: set[str], holiday: bool = False) -> list[str]:
    """Policies that may apply to a request, shown beside the form (decided later by the engine)."""
    codes = {"order_status": ["POL-07"], "return": ["POL-01", "POL-06", "POL-04"],
             "damage": ["POL-02", "POL-04"], "lost_shipment": ["POL-03", "POL-04"],
             "disputed_delivery": ["POL-10", "POL-03"], "other": []}.get(intent, [])
    if "electronics" in policy_classes and intent in ("return", "damage"):
        codes.insert(0, "POL-09")
    if holiday and intent == "return":
        codes.insert(1, "POL-08")
    return codes
