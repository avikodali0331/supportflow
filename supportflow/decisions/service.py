"""The decision service: load facts, run the rules engine, write the outcome atomically.

Each public function is one database transaction. Within it, the ticket, its items, the
evidence, the approved refund, the customer-facing explanation and the audit events are
written together: if any statement fails, none of them exist (no refund without a decided
ticket and an audit entry).

Concurrency. Every function that decides locks the order row first (`lock_order`), then the
ticket. Requests on the same order are therefore decided one at a time, and a request that
arrives while another is being approved sees that approval. The partial unique index on
full refunds per order is the database's backstop.

Identity. `requester_customer_id` and `agent_user_id` must come from the server-side
session, never from the language model or the request body.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from supportflow import clock
from supportflow.db import require_autocommit
from supportflow.rules import REMEDIES, Decision, Facts, RefundNotAllowed, Request, decide, resolve_by_agent

from .facts import (LATEST_ENGINE_DECISION_SQL, load_policies, lock_order, prior_tickets, user_for_customer,
                    verification)


class ServiceError(Exception):
    """Base class; the web layer maps these to 4xx responses."""


class NotFound(ServiceError):
    pass


class NotAllowed(ServiceError):
    pass


class InvalidState(ServiceError):
    pass


@dataclass(frozen=True)
class EvidenceFile:
    kind: str                     # damage_photo, packaging_photo, delivery_description, other
    file_name: str
    content_type: str | None = None
    size_bytes: int | None = None
    image: bytes | None = field(default=None, repr=False)   # the stored copy (JPEG), when the photo could be read
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True)
class NewRequest:
    requester_customer_id: int
    intent: str
    idempotency_key: str          # one per form submission or chat confirmation
    order_id: int | None = None
    line_nos: tuple[int, ...] = ()
    remedy: str | None = None
    attested_unused: bool | None = None
    attested_packaging: bool | None = None
    evidence: tuple[EvidenceFile, ...] = ()
    customer_text: str | None = None
    channel: str = "form"
    conversation_id: int | None = None
    classification: dict | None = None   # the language model's structured reading, if any


@dataclass(frozen=True)
class TicketResult:
    ticket_id: int
    created: bool                 # False when an idempotent retry returned an existing ticket
    status: str
    outcome: str | None
    intent: str
    remedy_granted: str | None
    refund_kind: str | None
    refund_amount: Decimal | None
    escalation_code: str | None
    respond_by: datetime | None
    governing_policy: str | None
    policies: tuple[str, ...]
    explanations: tuple[str, ...]
    already_open: bool = False    # the same request was already open on the order, so that one came back


# --------------------------------------------------------------------------- customer actions


def submit(conn: psycopg.Connection, req: NewRequest, *, now: datetime | None = None) -> TicketResult:
    """Record a new request and decide it. Retrying with the same key returns the same ticket."""
    now = now or clock.now()
    require_autocommit(conn)
    check_remedy(req.intent, req.remedy)
    # Keys are scoped to the customer, so one customer can never fetch another's ticket by key.
    key = f"{req.requester_customer_id}:{req.idempotency_key}"
    with conn.transaction():
        order = None
        if req.order_id is not None:
            order = lock_order(conn, req.order_id)
            if order is None:
                raise NotFound(f"order {req.order_id} does not exist")
        existing = conn.execute("SELECT ticket_id FROM support_tickets WHERE idempotency_key = %s",
                                (key,)).fetchone()
        if existing:
            return replace(load_result(conn, existing[0]), created=False)
        if order is not None:
            # Sending the same request again while the first is still open would only queue a
            # second copy (and a "repeat refund" review of the customer's own request): return the
            # open one. The order row is locked, so two copies can't both get past this.
            same = conn.execute("""
                SELECT ticket_id FROM support_tickets
                WHERE order_id = %s AND customer_id = %s AND intent = %s AND status <> 'resolved'
                ORDER BY ticket_id LIMIT 1""", (req.order_id, req.requester_customer_id, req.intent)).fetchone()
            if same:
                return replace(load_result(conn, same[0]), created=False, already_open=True)

        facts = Facts(
            request=Request(intent=req.intent, requester_customer_id=req.requester_customer_id,
                            line_nos=req.line_nos, remedy=req.remedy,
                            attested_unused=req.attested_unused,
                            attested_packaging=req.attested_packaging,
                            evidence=frozenset(e.kind for e in req.evidence)),
            order=order,
            verification=verification(conn, req.requester_customer_id, now),
            now=now,
            prior_tickets=prior_tickets(conn, order.order_id) if order else ())
        decision = decide(facts, load_policies(conn))

        # The ticket is stored as 'open' first, then the decision is applied to it: the same
        # path a re-check takes, and the audit log shows 'received' before the outcome.
        ticket_id = conn.execute("""
            INSERT INTO support_tickets (customer_id, order_id, conversation_id, created_at,
                channel, intent, remedy_requested, status, attested_unused, attested_packaging,
                idempotency_key)
            VALUES (%s, %s, %s, %s, %s, %s, %s, 'open', %s, %s, %s)
            ON CONFLICT (idempotency_key) DO NOTHING
            RETURNING ticket_id""",
            (req.requester_customer_id, req.order_id, req.conversation_id, now, req.channel,
             req.intent, req.remedy, req.attested_unused, req.attested_packaging, key)).fetchone()
        if ticket_id is None:   # a concurrent retry with the same key committed first
            existing = conn.execute("SELECT ticket_id FROM support_tickets WHERE idempotency_key = %s",
                                    (key,)).fetchone()
            return replace(load_result(conn, existing[0]), created=False)
        ticket_id = ticket_id[0]

        requester_user = user_for_customer(conn, req.requester_customer_id)
        for line_no, amount in decision.line_amounts.items():
            conn.execute("""INSERT INTO ticket_items (ticket_id, order_id, line_no, requested_amount)
                            VALUES (%s, %s, %s, %s)""", (ticket_id, req.order_id, line_no, amount))
        _insert_evidence(conn, ticket_id, req.evidence, now)
        if req.customer_text:
            _note(conn, ticket_id, "customer_request", req.customer_text, requester_user, now)
        _audit(conn, ticket_id, "received", now, actor=requester_user,
               trace={"channel": req.channel, "intent": req.intent})
        if req.classification is not None:
            _audit(conn, ticket_id, "classified", now, trace=req.classification)
        _apply(conn, ticket_id, decision, now)
    return load_result(conn, ticket_id)


def add_evidence(conn: psycopg.Connection, ticket_id: int, requester_customer_id: int,
                 files: tuple[EvidenceFile, ...], *, details: str | None = None,
                 now: datetime | None = None) -> TicketResult:
    """Attach evidence to a ticket waiting for it (and the customer's description of it, such as
    where they looked for a missing package), then decide again."""
    now = now or clock.now()
    require_autocommit(conn)
    with conn.transaction():
        ticket = _lock_ticket(conn, ticket_id)
        if ticket["customer_id"] != requester_customer_id:
            raise NotAllowed("only the customer who opened the ticket can add evidence")
        if ticket["status"] != "evidence_pending":
            raise InvalidState(f"T-{ticket_id} is {STATE_WORDS[ticket['status']]}, so it doesn't take photos now")
        _insert_evidence(conn, ticket_id, files, now)
        if details and details.strip():
            _note(conn, ticket_id, "customer_request", details.strip()[:4000],
                  user_for_customer(conn, requester_customer_id), now)
        _recheck(conn, ticket, "evidence_added", user_for_customer(conn, requester_customer_id), now)
    return load_result(conn, ticket_id)


def record_verification(conn: psycopg.Connection, customer_id: int, *, email: bool = False,
                        phone: bool = False, now: datetime | None = None) -> list[TicketResult]:
    """Mark email and/or phone verified, then re-check the customer's tickets waiting on it."""
    now = now or clock.now()
    require_autocommit(conn)
    with conn.transaction():
        conn.execute("""
            INSERT INTO customer_verification (customer_id, email_verified_at, phone_confirmed_at, updated_at)
            VALUES (%(c)s, CASE WHEN %(e)s THEN %(now)s END, CASE WHEN %(p)s THEN %(now)s END, %(now)s)
            ON CONFLICT (customer_id) DO UPDATE SET
                email_verified_at = coalesce(customer_verification.email_verified_at, EXCLUDED.email_verified_at),
                phone_confirmed_at = coalesce(customer_verification.phone_confirmed_at, EXCLUDED.phone_confirmed_at),
                updated_at = EXCLUDED.updated_at""",
            {"c": customer_id, "e": email, "p": phone, "now": now})
        waiting = [r[0] for r in conn.execute("""
            SELECT ticket_id FROM support_tickets
            WHERE customer_id = %s AND status = 'verification_pending'
            ORDER BY ticket_id""", (customer_id,))]
        actor = user_for_customer(conn, customer_id)
        for ticket_id in waiting:
            ticket = _lock_ticket(conn, ticket_id)
            if ticket["status"] == "verification_pending":     # unless it moved on since the list was read
                _recheck(conn, ticket, "verification_completed", actor, now)
    return [load_result(conn, t) for t in waiting]


def recheck_overdue(conn: psycopg.Connection, *, now: datetime | None = None) -> list[TicketResult]:
    """Re-check tickets whose verification deadline has passed (POL-05: they go to an agent).

    Run periodically. Each ticket is its own transaction, so one failure doesn't block the rest.
    Tickets waiting for evidence stay open: the customer can still send photos.
    """
    now = now or clock.now()
    require_autocommit(conn)
    due = [r[0] for r in conn.execute("""
        SELECT ticket_id FROM support_tickets
        WHERE status = 'verification_pending' AND respond_by <= %s
        ORDER BY respond_by""", (now,))]
    return _recheck_each(conn, due, ("verification_pending",), "deadline_passed", None, now)


# --------------------------------------------------------------------------- agent actions


def agent_decide(conn: psycopg.Connection, ticket_id: int, agent_user_id: int, *, approve: bool,
                 remedy: str | None = None, customer_message: str | None = None,
                 internal_note: str | None = None, now: datetime | None = None) -> TicketResult:
    """An agent or manager resolves an escalated ticket.

    Agents decide what the rules engine could not, but they cannot break POL-04: a refund
    that would pay an order twice is refused here, and the database's unique index refuses a
    second full refund even if this check were bypassed.
    """
    now = now or clock.now()
    require_autocommit(conn)
    with conn.transaction():
        _require_role(conn, agent_user_id, ("agent", "manager"), "only agents and managers can decide tickets")
        ticket = _lock_escalated(conn, ticket_id)
        if approve:
            check_remedy(ticket["intent"], remedy)
        line_nos = tuple(r[0] for r in conn.execute(
            "SELECT line_no FROM ticket_items WHERE ticket_id = %s ORDER BY line_no", (ticket_id,)))
        order = lock_order(conn, ticket["order_id"]) if ticket["order_id"] else None
        try:
            res = resolve_by_agent(
                intent=ticket["intent"], approve=approve, requested_remedy=ticket["remedy_requested"],
                remedy=remedy, order=order, line_nos=line_nos,
                prior_tickets=prior_tickets(conn, order.order_id, exclude_ticket=ticket_id) if order else ())
        except RefundNotAllowed as exc:
            raise NotAllowed(str(exc)) from exc
        outcome, granted, kind, amount = res.outcome, res.remedy_granted, res.refund_kind, res.refund_amount
        conn.execute("""
            UPDATE support_tickets SET status = 'resolved', outcome = %s, remedy_granted = %s,
                refund_kind = %s, refund_amount = %s, decided_by = %s, decided_at = %s, respond_by = NULL
            WHERE ticket_id = %s""", (outcome, granted, kind, amount, agent_user_id, now, ticket_id))
        # As the engine records it: the refunded amount, 0 when denied, none for a replacement or reshipment.
        conn.execute("""UPDATE ticket_items SET approved_amount = CASE WHEN %s THEN requested_amount
                                                                       WHEN %s THEN 0 END
                        WHERE ticket_id = %s""", (granted == "refund", outcome == "denied", ticket_id))
        if amount is not None:
            _new_payout(conn, ticket_id, 1, amount, now)

        message = customer_message or {
            "approved": f"An agent reviewed your request and approved it ({granted}).",
            "denied": "An agent reviewed your request and could not approve it.",
            "answered": "An agent reviewed your question and replied."}[outcome]
        _note(conn, ticket_id, "customer_facing_reason", message, agent_user_id, now)
        if internal_note:
            _note(conn, ticket_id, "agent_note", internal_note, agent_user_id, now)
        # Cite the policies of the engine decision the agent resolved, for audit filtering.
        last = conn.execute(LATEST_ENGINE_DECISION_SQL, {"ticket_id": ticket_id}).fetchone()
        _audit(conn, ticket_id, "agent_decision", now, actor=agent_user_id,
               governing=last[0] if last else None, policies=last[1] if last else [],
               versions=last[2] if last else [],
               trace={"decision": outcome, "remedy": granted,
                      "refund_amount": str(amount) if amount is not None else None})
    return load_result(conn, ticket_id)


def request_info(conn: psycopg.Connection, ticket_id: int, agent_user_id: int, message: str, *,
                 internal_note: str | None = None, now: datetime | None = None) -> TicketResult:
    """An agent asks the customer a question. The ticket stays escalated (in the queue)."""
    now = now or clock.now()
    require_autocommit(conn)
    message = (message or "").strip()
    if not message:
        raise ValueError("write the question for the customer")
    with conn.transaction():
        _require_role(conn, agent_user_id, ("agent", "manager"),
                      "only agents and managers can ask customers for information")
        _lock_escalated(conn, ticket_id)
        _note(conn, ticket_id, "agent_message", message, agent_user_id, now)
        if internal_note:
            _note(conn, ticket_id, "agent_note", internal_note, agent_user_id, now)
        _audit(conn, ticket_id, "info_requested", now, actor=agent_user_id)
    return load_result(conn, ticket_id)


def agent_reply(conn: psycopg.Connection, ticket_id: int, agent_user_id: int, message: str, *,
                now: datetime | None = None) -> None:
    """An agent answers a customer's reply on a ticket that isn't in the queue (decided, or
    waiting for photos or verification). The decision doesn't change; escalated tickets use
    `request_info` or `agent_decide` instead."""
    now = now or clock.now()
    require_autocommit(conn)
    message = (message or "").strip()
    if not message:
        raise ValueError("write the message for the customer")
    _require_role(conn, agent_user_id, ("agent", "manager"), "only agents and managers can message customers")
    status = conn.execute("SELECT status::text FROM support_tickets WHERE ticket_id = %s", (ticket_id,)).fetchone()
    if status is None:
        raise NotFound(f"ticket {ticket_id} does not exist")
    if status[0] == "escalated":
        raise InvalidState(f"T-{ticket_id} is in the queue; ask or decide from the decision form")
    _note(conn, ticket_id, "agent_message", message[:2000], agent_user_id, now)


def customer_reply(conn: psycopg.Connection, ticket_id: int, requester_customer_id: int, text: str, *,
                   files: tuple[EvidenceFile, ...] = (), now: datetime | None = None) -> None:
    """The ticket's owner adds a message for the agents (an answer, or "this looks wrong"), with
    any photos an agent asked for. It doesn't decide the ticket again: the agent does."""
    now = now or clock.now()
    require_autocommit(conn)
    text = (text or "").strip()
    if not text and not files:
        raise ValueError("Write a message or attach a photo.")
    if not text:
        text = "Sent " + ", ".join(f.file_name for f in files) + "."
    owner = conn.execute("SELECT customer_id FROM support_tickets WHERE ticket_id = %s", (ticket_id,)).fetchone()
    if owner is None or owner[0] != requester_customer_id:
        raise NotFound(f"ticket {ticket_id} does not exist")
    with conn.transaction():
        _note(conn, ticket_id, "customer_reply", text[:4000], user_for_customer(conn, requester_customer_id), now)
        _insert_evidence(conn, ticket_id, files, now)


# --------------------------------------------------------------------------- reading


def load_result(conn: psycopg.Connection, ticket_id: int) -> TicketResult:
    with conn.cursor(row_factory=dict_row) as cur:
        t = cur.execute("""
            SELECT t.ticket_id, t.status::text AS status, t.outcome::text AS outcome,
                   t.intent::text AS intent, t.remedy_granted::text AS remedy_granted,
                   t.refund_kind::text AS refund_kind, t.refund_amount, t.escalation_code,
                   t.respond_by,
                   (SELECT body FROM ticket_notes n WHERE n.ticket_id = t.ticket_id
                      AND n.kind = 'customer_facing_reason' ORDER BY note_id DESC LIMIT 1) AS reasons,
                   a.governing_policy_code, coalesce(a.policy_codes, '{}') AS policy_codes
            FROM support_tickets t
            LEFT JOIN LATERAL (
                SELECT governing_policy_code, policy_codes FROM audit_events
                WHERE ticket_id = t.ticket_id AND policy_codes <> '{}'
                ORDER BY event_id DESC LIMIT 1) a ON true
            WHERE t.ticket_id = %s""", (ticket_id,)).fetchone()
    if t is None:
        raise NotFound(f"ticket {ticket_id} does not exist")
    return TicketResult(
        ticket_id=t["ticket_id"], created=True, status=t["status"], outcome=t["outcome"],
        intent=t["intent"], remedy_granted=t["remedy_granted"], refund_kind=t["refund_kind"],
        refund_amount=t["refund_amount"], escalation_code=t["escalation_code"],
        respond_by=t["respond_by"], governing_policy=t["governing_policy_code"],
        policies=tuple(t["policy_codes"]),
        explanations=tuple(t["reasons"].split("\n")) if t["reasons"] else ())


def check_remedy(intent: str, remedy: str | None) -> None:
    """Refuse a request type the engine doesn't know, or a remedy that type can't be granted."""
    if intent not in REMEDIES:
        raise ValueError(f"unknown request type {intent!r}")
    if remedy is not None and remedy not in REMEDIES[intent]:
        raise ValueError(f"A {remedy} isn't one of the outcomes for {intent.replace('_', ' ')} requests")


# --------------------------------------------------------------------------- internals


def _lock_ticket(conn: psycopg.Connection, ticket_id: int) -> dict:
    """Lock the ticket's order, then the ticket (always in that order, to avoid deadlocks)."""
    row = conn.execute("SELECT order_id FROM support_tickets WHERE ticket_id = %s", (ticket_id,)).fetchone()
    if row is None:
        raise NotFound(f"ticket {ticket_id} does not exist")
    if row[0] is not None:
        conn.execute("SELECT 1 FROM orders WHERE order_id = %s FOR UPDATE", (row[0],))
    with conn.cursor(row_factory=dict_row) as cur:
        return cur.execute("""
            SELECT ticket_id, customer_id, order_id, intent::text AS intent, status::text AS status,
                   remedy_requested::text AS remedy_requested, attested_unused, attested_packaging
            FROM support_tickets WHERE ticket_id = %s FOR UPDATE""", (ticket_id,)).fetchone()


# How a refusal names a ticket's state: the person may have had the page open while it changed.
STATE_WORDS = {"open": "still being checked", "evidence_pending": "waiting for the customer's photos",
               "verification_pending": "waiting for verification", "escalated": "in the agent queue",
               "resolved": "already decided"}


def _lock_escalated(conn: psycopg.Connection, ticket_id: int) -> dict:
    ticket = _lock_ticket(conn, ticket_id)
    if ticket["status"] != "escalated":
        raise InvalidState(f"T-{ticket_id} is {STATE_WORDS[ticket['status']]}, so nothing was changed")
    return ticket


def _require_role(conn: psycopg.Connection, user_id: int, roles: tuple[str, ...], refusal: str) -> None:
    role = conn.execute("SELECT role::text FROM app_users WHERE user_id = %s", (user_id,)).fetchone()
    if role is None or role[0] not in roles:
        raise NotAllowed(refusal)


def _recheck_each(conn: psycopg.Connection, ticket_ids: list[int], statuses: tuple[str, ...], trigger: str,
                 actor: int | None, now: datetime) -> list[TicketResult]:
    """Re-check each ticket in its own transaction, if it is still in one of `statuses` once locked."""
    results = []
    for ticket_id in ticket_ids:
        with conn.transaction():
            ticket = _lock_ticket(conn, ticket_id)
            if ticket["status"] in statuses:
                _recheck(conn, ticket, trigger, actor, now)
        results.append(load_result(conn, ticket_id))
    return results


def _recheck(conn: psycopg.Connection, ticket: dict, trigger: str, actor: int | None,
             now: datetime) -> Decision:
    """Decide a waiting ticket again from its stored request (POL-05: 're-checked against
    every policy'), and record why."""
    ticket_id = ticket["ticket_id"]
    lines = tuple(r[0] for r in conn.execute(
        "SELECT line_no FROM ticket_items WHERE ticket_id = %s ORDER BY line_no", (ticket_id,)))
    evidence = frozenset(r[0] for r in conn.execute(
        "SELECT DISTINCT kind FROM ticket_evidence WHERE ticket_id = %s", (ticket_id,)))
    asked = conn.execute("""SELECT min(created_at) FROM audit_events
                            WHERE ticket_id = %s AND action = 'verification_requested'""",
                         (ticket_id,)).fetchone()[0]
    order = lock_order(conn, ticket["order_id"]) if ticket["order_id"] else None
    facts = Facts(
        request=Request(intent=ticket["intent"], requester_customer_id=ticket["customer_id"],
                        line_nos=lines, remedy=ticket["remedy_requested"],
                        attested_unused=ticket["attested_unused"],
                        attested_packaging=ticket["attested_packaging"],
                        evidence=evidence, verification_requested_at=asked),
        order=order, verification=verification(conn, ticket["customer_id"], now), now=now,
        prior_tickets=prior_tickets(conn, order.order_id, exclude_ticket=ticket_id) if order else ())
    decision = decide(facts, load_policies(conn))
    _audit(conn, ticket_id, "recheck", now, actor=actor, trace={"trigger": trigger})
    _apply(conn, ticket_id, decision, now)
    return decision


def _apply(conn: psycopg.Connection, ticket_id: int, decision: Decision, now: datetime) -> None:
    """Write an engine decision onto an existing ticket, with its refund, reasons and audit."""
    resolved = decision.ticket_status == "resolved"
    conn.execute("""
        UPDATE support_tickets SET status = %s, outcome = %s, remedy_granted = %s, refund_kind = %s,
            refund_amount = %s, escalation_code = %s, respond_by = %s, decided_at = %s,
            decided_by = NULL
        WHERE ticket_id = %s""",
        (decision.ticket_status, decision.ticket_outcome, decision.remedy_granted,
         decision.refund_kind, decision.refund_amount, decision.escalation_code,
         decision.respond_by, now if resolved else None, ticket_id))
    approved = {"approve": "requested_amount", "deny": "0"}.get(decision.outcome, "NULL") \
        if decision.remedy_granted in (None, "refund") else "NULL"
    conn.execute(f"UPDATE ticket_items SET approved_amount = {approved} WHERE ticket_id = %s", (ticket_id,))
    if decision.refund_amount is not None:
        _new_payout(conn, ticket_id, 1, decision.refund_amount, now)
    if decision.explanations:
        _note(conn, ticket_id, "customer_facing_reason", "\n".join(decision.explanations), None, now)
    _audit(conn, ticket_id, decision.audit_action, now, governing=decision.governing_policy,
           policies=list(decision.policies), versions=list(decision.policy_version_ids),
           reasons=list(decision.reason_codes), trace=decision.rule_trace())


def _new_payout(conn, ticket_id: int, attempt: int, amount: Decimal, now: datetime) -> int:
    """Queue a pending payout. Its key is what the payment provider deduplicates on."""
    return conn.execute("""
        INSERT INTO refund_transactions (ticket_id, attempt, amount, status, idempotency_key, created_at)
        VALUES (%s, %s, %s, 'pending', %s, %s) RETURNING transaction_id""",
        (ticket_id, attempt, amount, f"refund:{ticket_id}:{attempt}", now)).fetchone()[0]


def _insert_evidence(conn, ticket_id: int, files: tuple[EvidenceFile, ...], now: datetime) -> None:
    for f in files:
        evidence_id = conn.execute("""
            INSERT INTO ticket_evidence (ticket_id, kind, file_name, content_type, size_bytes, uploaded_at)
            VALUES (%s, %s, %s, %s, %s, %s) RETURNING evidence_id""",
            (ticket_id, f.kind, f.file_name, f.content_type, f.size_bytes, now)).fetchone()[0]
        if f.image:
            conn.execute("""
                INSERT INTO ticket_evidence_files (evidence_id, image, width, height) VALUES (%s, %s, %s, %s)""",
                (evidence_id, f.image, f.width, f.height))


def _note(conn, ticket_id: int, kind: str, body: str, author: int | None, now: datetime) -> None:
    conn.execute("""INSERT INTO ticket_notes (ticket_id, kind, author_user_id, body, created_at)
                    VALUES (%s, %s, %s, %s, %s)""", (ticket_id, kind, author, body, now))


def _audit(conn, ticket_id: int, action: str, now: datetime, *, actor: int | None = None,
           governing: str | None = None, policies: list[str] | None = None,
           versions: list[int] | None = None, reasons: list[str] | None = None,
           trace: dict | None = None) -> None:
    conn.execute("""
        INSERT INTO audit_events (ticket_id, created_at, actor_user_id, action, governing_policy_code,
            policy_codes, policy_version_ids, reason_codes, rule_trace)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
        (ticket_id, now, actor, action, governing, policies or [], versions or [], reasons or [],
         Jsonb(trace) if trace is not None else None))
