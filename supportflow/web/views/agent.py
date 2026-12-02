"""Agent pages: the escalation queue and the ticket workspace (managers can use them too)."""

from __future__ import annotations

import logging

import psycopg
from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse

from supportflow.ai import CallContext, LLMError, similar_tickets, summarize_ticket
from supportflow.ai.embeddings import embed_model, vector_literal
from supportflow.decisions import InvalidState, NotAllowed, agent_decide, request_info

from .. import format as fmt
from .. import queries as q
from ..deps import User, check_csrf, db, flash, render, require
from .common import after_decision, load_ticket, one, rows, timeline

router = APIRouter()
STAFF = require("agent", "manager")
CSRF = [Depends(check_csrf)]
log = logging.getLogger("supportflow.web")


@router.get("/agent/queue")
def queue(request: Request, reason: str | None = None, user: User = STAFF, conn: psycopg.Connection = Depends(db)):
    counts = conn.execute(q.QUEUE_COUNTS).fetchall()
    code = reason if reason in {c for c, _ in counts} else None
    return render(request, "agent/queue.html", tickets=rows(conn, q.QUEUE, code=code), counts=counts, reason=code,
                  total=sum(n for _, n in counts))


def _similar(request: Request, conn, ticket_id: int, text: str | None) -> list[dict]:
    """Past tickets that read like this one. Embeds this ticket on first view if it has no vector."""
    llm = request.app.state.llm
    has = conn.execute("SELECT 1 FROM ticket_embeddings WHERE ticket_id = %s AND model = %s",
                       (ticket_id, embed_model())).fetchone()
    if not has and llm is not None and text:
        try:
            [v] = llm.embed(CallContext("embedding", conn, ticket_id=ticket_id), [text], task="RETRIEVAL_DOCUMENT")
            conn.execute("""INSERT INTO ticket_embeddings (ticket_id, model, embedding) VALUES (%s, %s, %s::halfvec)
                            ON CONFLICT (ticket_id) DO NOTHING""", (ticket_id, embed_model(), vector_literal(v)))
            has = True
        except LLMError:
            log.warning("could not embed ticket %s", ticket_id)
    if not has:
        return []
    found = similar_tickets(conn, ticket_id, k=4)
    if not found:
        return []
    detail = {r["ticket_id"]: r for r in rows(conn, """
        SELECT t.ticket_id, t.decided_by IS NOT NULL AS by_agent, t.remedy_granted::text AS remedy,
               (SELECT split_part(body, E'\\n', 1) FROM ticket_notes n WHERE n.ticket_id = t.ticket_id
                  AND n.kind = 'customer_facing_reason' ORDER BY note_id DESC LIMIT 1) AS reason
        FROM support_tickets t WHERE t.ticket_id = ANY(%(ids)s)""", ids=[s.ticket_id for s in found])}
    return [dict(s.__dict__, **detail.get(s.ticket_id, {})) for s in found]


@router.get("/agent/tickets/{ticket_id}")
def workspace(request: Request, ticket_id: int, user: User = STAFF, conn: psycopg.Connection = Depends(db)):
    view = load_ticket(conn, ticket_id)
    t = view.ticket
    decision = view.decision_event
    policy_ids = list(decision["policy_version_ids"]) if decision else []
    return render(
        request, "agent/workspace.html", v=view, t=t, decision=decision,
        history=timeline(view, staff=True),
        summary=(view.notes_of("ai_summary") or [None])[-1],
        customer=one(conn, q.CUSTOMER_HISTORY, customer_id=t["customer_id"], ticket_id=ticket_id),
        verification=one(conn, q.CUSTOMER_VERIFICATION, customer_id=t["customer_id"]),
        policies=rows(conn, q.POLICY_VERSIONS_BY_ID, ids=policy_ids),
        similar=_similar(request, conn, ticket_id, view.request_text),
        refundable=_refundable(view), can_summarize=request.app.state.llm is not None)


def _refundable(view) -> object:
    """What an approved refund would pay: requested lines, minus anything already refunded."""
    if view.items:
        return sum((i["requested_amount"] for i in view.items), start=0)
    return sum((max(l["price"] - l["refunded"], 0) for l in view.lines), start=0) or None


@router.post("/agent/tickets/{ticket_id}/decide", dependencies=CSRF)
def decide(request: Request, ticket_id: int, action: str = Form(...), message: str = Form(""),
           note: str = Form(""), user: User = STAFF, conn: psycopg.Connection = Depends(db)):
    message, note = message.strip(), note.strip()
    back = RedirectResponse(f"/agent/tickets/{ticket_id}", status_code=303)
    if not message:
        flash(request, "Write the reason shown to the customer.", "bad")
        return back
    try:
        if action == "ask":
            request_info(conn, ticket_id, user.user_id, message)
            flash(request, f"Question sent on T-{ticket_id}. The ticket stays in the queue.")
            return back
        approve = action in ("refund", "replacement", "reshipment", "answer")
        remedy = action if action in ("refund", "replacement", "reshipment") else None
        result = agent_decide(conn, ticket_id, user.user_id, approve=approve, remedy=remedy,
                              customer_message=message, internal_note=note or None)
    except (NotAllowed, InvalidState, ValueError) as exc:
        flash(request, str(exc), "bad")
        return back
    after_decision(request, conn, result)
    label = fmt.ticket_badge(result.status, result.outcome)[0]
    flash(request, f"T-{ticket_id} recorded: {label.lower()}"
          + (f", refund {fmt.money(result.refund_amount)}" if result.refund_amount else "") + ".")
    return RedirectResponse("/agent/queue", status_code=303)


@router.post("/agent/tickets/{ticket_id}/summary", dependencies=CSRF)
def summarize(request: Request, ticket_id: int, user: User = STAFF, conn: psycopg.Connection = Depends(db)):
    if request.app.state.llm is not None and summarize_ticket(conn, request.app.state.llm, ticket_id) is None:
        flash(request, "This ticket already has a summary or isn't escalated.", "warn")
    return RedirectResponse(f"/agent/tickets/{ticket_id}", status_code=303)
