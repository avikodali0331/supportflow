"""The customer chat with the Gemini assistant (supportflow/ai/agent.py).

The assistant only proposes a request or a handoff; the card under its reply is built here
from the stored proposal, and the request is sent when the customer presses the card's button.
"""

from __future__ import annotations

import json
from datetime import date

import psycopg
from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse

from supportflow.ai import ChatAgent
from supportflow.ai.agent import CONFIRMED, find_proposal, proposal_ticket

from .. import format as fmt
from .. import queries as q
from ..deps import User, check_csrf, db, render, require
from .common import after_decision, rows

router = APIRouter()
CUSTOMER = require("customer")
MAX_MESSAGE = 2000
# Tool calls whose result is a ticket: confirmations, and the seeded history's chat tickets.
TICKET_TOOLS = (CONFIRMED, "submit_request", "talk_to_agent")


def ticket_cards(tool_calls) -> list[dict]:
    """Tickets a turn created, for the card under the assistant's reply."""
    cards = []
    for call in tool_calls or []:
        result = call.get("result") or {}
        if call.get("name") in TICKET_TOOLS and result.get("ticket_id"):
            label, css = fmt.ticket_badge(result.get("status", ""), result.get("outcome"), result.get("intent"))
            cards.append({"ticket_id": result["ticket_id"], "label": label, "css": css})
    return cards


def proposal_card(conn: psycopg.Connection, user: User, conversation_id: int, message_id: int,
                  proposal: dict) -> dict:
    """What the customer is asked to confirm, and the ticket it became if they already did."""
    if proposal["kind"] == "agent":
        title, button = "Send this conversation to a support agent", "Send to an agent"
        details = ["An agent reads the conversation and answers on a ticket."]
        if proposal["order_id"]:
            details.append(f"About order {proposal['order_id']}")
    else:
        title, button = f"Request: {fmt.INTENT_PHRASE[proposal['request_type']]}", "Submit request"
        details = [f"Order #{proposal['order_id']}, bought {fmt.day(date.fromisoformat(proposal['purchased']))}",
                   "Items: " + ", ".join(proposal["items"])]
        if proposal["remedy"]:
            details.append(f"You'd like: {fmt.REMEDIES[proposal['remedy']].lower()}")
    card = {"message_id": message_id, "title": title, "details": details, "button": button,
            "attest": proposal.get("request_type") == "return", "ticket": None}
    ticket_id = proposal_ticket(conn, user.customer_id, conversation_id, proposal)
    if ticket_id is not None:
        status, outcome, intent = conn.execute(
            "SELECT status::text, outcome::text, intent::text FROM support_tickets WHERE ticket_id = %s",
            (ticket_id,)).fetchone()
        label, css = fmt.ticket_badge(status, outcome, intent)
        card["ticket"] = {"ticket_id": ticket_id, "label": label, "css": css}
    return card


@router.get("/chat")
def chat_page(request: Request, user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    conversation_id = request.session.get("conversation_id")
    messages = (rows(conn, q.CHAT_MESSAGES, conversation_id=conversation_id, customer_id=user.customer_id)
                if conversation_id else [])
    for m in messages:
        m["cards"] = ticket_cards(m["tool_calls"])
        proposal = find_proposal(m["tool_calls"]) if m["sender"] == "assistant" else None
        m["proposal"] = proposal and proposal_card(conn, user, conversation_id, m["message_id"], proposal)
    activity = [c for m in messages for c in (m["tool_calls"] or [])]
    return render(request, "customer/chat.html", messages=messages, available=request.app.state.llm is not None,
                  # Embedded in a <script> tag: escape '<' so customer text can't close the tag.
                  activity=json.dumps(activity, default=str).replace("<", "\\u003c"))


@router.post("/chat/messages", dependencies=[Depends(check_csrf)])
def send(request: Request, payload: dict = Body(...), user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    text = str(payload.get("message", "")).strip()
    if not text:
        raise HTTPException(422, "Write a message first.")
    text = text[:MAX_MESSAGE]
    agent = ChatAgent(conn, request.app.state.llm, user.customer_id)
    try:
        reply = agent.respond(request.session.get("conversation_id"), text)
    except PermissionError:                     # a stale session pointing at another conversation
        request.session.pop("conversation_id", None)
        reply = agent.respond(None, text)
    request.session["conversation_id"] = reply.conversation_id
    proposal = reply.proposal and proposal_card(conn, user, reply.conversation_id, reply.message_id, reply.proposal)
    return {"text": reply.text, "fallback": reply.fallback, "proposal": proposal,
            "tool_calls": json.loads(json.dumps(reply.tool_calls, default=str))}


@router.post("/chat/confirm", dependencies=[Depends(check_csrf)])
def confirm(request: Request, payload: dict = Body(...), user: User = CUSTOMER,
            conn: psycopg.Connection = Depends(db)):
    """The customer pressed Submit (or Send to an agent) on a proposal card."""
    agent = ChatAgent(conn, request.app.state.llm, user.customer_id)
    try:
        reply = agent.confirm(int(payload.get("message_id")), item_unused=payload.get("item_unused") is True,
                              original_packaging=payload.get("original_packaging") is True)
    except (LookupError, TypeError, ValueError):
        raise HTTPException(404, "There's no request to confirm.")
    if reply.ticket.created:
        after_decision(request, conn, reply.ticket)
    return {"text": reply.text, "cards": ticket_cards(reply.tool_calls),
            "tool_calls": json.loads(json.dumps(reply.tool_calls, default=str))}


@router.post("/chat/new", dependencies=[Depends(check_csrf)])
def new_conversation(request: Request, user: User = CUSTOMER):
    request.session.pop("conversation_id", None)
    return RedirectResponse("/chat", status_code=303)
