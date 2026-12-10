"""Agent pages: the escalation queue and the ticket workspace (managers can use them too)."""

from __future__ import annotations

import logging

import psycopg
from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse

from supportflow.ai import CallContext, LLMError, embed_model, similar_tickets, summarize_ticket
from supportflow.ai.agent import CONFIRMED
from supportflow.ai.embeddings import vector_literal
from supportflow.decisions import InvalidState, NotAllowed, agent_decide, agent_reply, request_info
from supportflow.rules import REMEDIES

from .. import format as fmt
from .. import queries as q
from ..deps import User, check_csrf, db, flash, render, require
from .common import after_decision, load_ticket, one, rows, timeline

router = APIRouter()
STAFF = require("agent", "manager")
CSRF = [Depends(check_csrf)]
log = logging.getLogger("supportflow.web")
REMEDY_ACTIONS = ("refund", "replacement", "reshipment")
ACTIONS = {"ask", "answer", "deny", *REMEDY_ACTIONS}       # the workspace form's choices
CHAT_SHOWN = 20                                          # latest chat messages shown with a ticket


@router.get("/agent/queue")
def queue(request: Request, reason: str | None = None, user: User = STAFF, conn: psycopg.Connection = Depends(db)):
    counts = conn.execute(q.QUEUE_COUNTS).fetchall()
    code = reason if reason in {c for c, _ in counts} else None
    return render(request, "agent/queue.html", tickets=rows(conn, q.QUEUE, code=code), counts=counts, reason=code,
                  total=sum(n for _, n in counts), replies=rows(conn, q.REPLIES_WAITING))


def _similar(request: Request, conn, ticket_id: int, text: str | None) -> list[dict]:
    """Past tickets that read like this one. Embeds this ticket on first view if it has no vector."""
    llm, model = request.app.state.llm, embed_model()
    has = one(conn, q.TICKET_HAS_EMBEDDING, ticket_id=ticket_id, model=model)
    if not has and llm is not None and text:
        try:
            [v] = llm.embed(CallContext("embedding", conn, ticket_id=ticket_id), [text], task="RETRIEVAL_DOCUMENT")
            conn.execute(q.INSERT_TICKET_EMBEDDING, {"ticket_id": ticket_id, "model": model,
                                                     "embedding": vector_literal(v)})
            has = True
        except LLMError:
            log.warning("could not embed ticket %s", ticket_id)
    if not has:
        return []
    found = similar_tickets(conn, ticket_id, k=4)
    if not found:
        return []
    detail = {r["ticket_id"]: r for r in rows(conn, q.SIMILAR_TICKET_DETAILS, ids=[s.ticket_id for s in found])}
    return [dict(s.__dict__, **detail.get(s.ticket_id, {})) for s in found]


@router.get("/agent/tickets/{ticket_id}")
def workspace(request: Request, ticket_id: int, user: User = STAFF, conn: psycopg.Connection = Depends(db)):
    view = load_ticket(conn, ticket_id)
    t = view.ticket
    decision = view.decision_event
    draft = request.session.pop("draft", None)            # what the agent typed before a refused decision
    draft = draft if draft and draft.get("ticket_id") == ticket_id else {}
    policy_ids = list(decision["policy_version_ids"]) if decision else []
    return render(
        request, "agent/workspace.html", v=view, t=t, decision=decision,
        history=timeline(view, staff=True),
        summary=(view.notes_of("ai_summary") or [None])[-1],
        # Generated history tickets carry a template summary; only a logged call means the model wrote it.
        summary_by_model=bool(one(conn, q.SUMMARY_BY_MODEL, ticket_id=ticket_id)),
        customer=one(conn, q.CUSTOMER_HISTORY, customer_id=t["customer_id"], ticket_id=ticket_id),
        verification=one(conn, q.CUSTOMER_VERIFICATION, customer_id=t["customer_id"]),
        policies=rows(conn, q.POLICY_VERSIONS_BY_ID, ids=policy_ids), remedies=REMEDIES[t["intent"]],
        similar=_similar(request, conn, ticket_id, view.request_text), chat=_chat(conn, t),
        refundable=_refundable(view), can_summarize=request.app.state.llm is not None, draft=draft)


def _chat(conn: psycopg.Connection, t: dict) -> dict | None:
    """The chat that led to a ticket, so the agent sees what the assistant told the customer."""
    if not t["conversation_id"]:
        return None
    found = rows(conn, q.TICKET_CHAT, conversation_id=t["conversation_id"], ticket_id=t["ticket_id"],
                 confirmed=CONFIRMED, created_at=t["created_at"], limit=CHAT_SHOWN + 1)
    return {"messages": found[:CHAT_SHOWN][::-1], "more": len(found) > CHAT_SHOWN}


def _refundable(view) -> object:
    """What an approved refund would pay: requested lines, minus anything already refunded."""
    if view.items:
        return sum((i["requested_amount"] for i in view.items), start=0)
    return sum((max(l["price"] - l["refunded"], 0) for l in view.lines), start=0) or None


@router.post("/agent/tickets/{ticket_id}/decide", dependencies=CSRF)
def decide(request: Request, ticket_id: int, action: str = Form(""), message: str = Form(""),
           note: str = Form(""), user: User = STAFF, conn: psycopg.Connection = Depends(db)):
    message, note = message.strip(), note.strip()

    def back(problem: str) -> RedirectResponse:
        """Back to the workspace with the problem, keeping what the agent wrote."""
        flash(request, problem, "bad")
        request.session["draft"] = {"ticket_id": ticket_id, "action": action, "message": message[:2000],
                                    "note": note[:2000]}
        return RedirectResponse(f"/agent/tickets/{ticket_id}", status_code=303)

    if action not in ACTIONS:
        return back("Choose what to do with the ticket.")
    if not message:
        return back("Write the reason shown to the customer.")
    try:
        if action == "ask":
            request_info(conn, ticket_id, user.user_id, message, internal_note=note or None)
            flash(request, f"Question sent on T-{ticket_id}. The ticket stays in the queue.")
            return RedirectResponse(f"/agent/tickets/{ticket_id}", status_code=303)
        approve = action != "deny"
        remedy = action if action in REMEDY_ACTIONS else None
        result = agent_decide(conn, ticket_id, user.user_id, approve=approve, remedy=remedy,
                              customer_message=message, internal_note=note or None)
    except (NotAllowed, InvalidState, ValueError) as exc:
        return back(str(exc))
    after_decision(request, conn, result)
    label = fmt.ticket_badge(result.status, result.outcome)[0]
    flash(request, f"T-{ticket_id} recorded: {label.lower()}"
          + (f", refund {fmt.money(result.refund_amount)}" if result.refund_amount else "") + ".")
    return RedirectResponse("/agent/queue", status_code=303)


@router.post("/agent/tickets/{ticket_id}/reply", dependencies=CSRF)
def reply(request: Request, ticket_id: int, message: str = Form(""), user: User = STAFF,
          conn: psycopg.Connection = Depends(db)):
    """Answer a customer who wrote on a ticket outside the queue. The decision stays as it is."""
    try:
        agent_reply(conn, ticket_id, user.user_id, message)
    except (NotAllowed, InvalidState, ValueError) as exc:
        flash(request, str(exc), "bad")
        return RedirectResponse(f"/agent/tickets/{ticket_id}", status_code=303)
    flash(request, f"Reply sent on T-{ticket_id}.")
    return RedirectResponse("/agent/queue", status_code=303)


@router.post("/agent/tickets/{ticket_id}/summary", dependencies=CSRF)
def summarize(request: Request, ticket_id: int, user: User = STAFF, conn: psycopg.Connection = Depends(db)):
    if request.app.state.llm is not None and summarize_ticket(conn, request.app.state.llm, ticket_id) is None:
        flash(request, "This ticket already has a summary or isn't escalated.", "warn")
    return RedirectResponse(f"/agent/tickets/{ticket_id}", status_code=303)
