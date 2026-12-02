"""The customer chat with the Gemini assistant (supportflow/ai/agent.py)."""

from __future__ import annotations

import json

import psycopg
from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import RedirectResponse

from supportflow.ai import ChatAgent

from .. import format as fmt
from ..deps import User, check_csrf, db, render, require
from .common import after_decision, rows

router = APIRouter()
CUSTOMER = require("customer")
MAX_MESSAGE = 2000

MESSAGES = """
SELECT m.message_id, m.sender, m.body, m.tool_calls, m.created_at
FROM messages m JOIN conversations c USING (conversation_id)
WHERE m.conversation_id = %(conversation_id)s AND c.customer_id = %(customer_id)s
ORDER BY m.created_at, m.message_id
"""


def ticket_cards(tool_calls) -> list[dict]:
    """Tickets a turn's tools created, for the card under the assistant's reply."""
    cards = []
    for call in tool_calls or []:
        result = call.get("result") or {}
        if call.get("name") in ("submit_request", "talk_to_agent") and result.get("ticket_id"):
            label, css = fmt.ticket_badge(result.get("status", ""), result.get("outcome"))
            cards.append({"ticket_id": result["ticket_id"], "label": label, "css": css})
    return cards


@router.get("/chat")
def chat_page(request: Request, user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    conversation_id = request.session.get("conversation_id")
    messages = rows(conn, MESSAGES, conversation_id=conversation_id, customer_id=user.customer_id) if conversation_id else []
    for m in messages:
        m["cards"] = ticket_cards(m["tool_calls"])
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
    if reply.ticket is not None and reply.ticket.created:
        after_decision(request, conn, reply.ticket)
    return {"text": reply.text, "fallback": reply.fallback, "cards": ticket_cards(reply.tool_calls),
            "tool_calls": json.loads(json.dumps(reply.tool_calls, default=str))}


@router.post("/chat/new", dependencies=[Depends(check_csrf)])
def new_conversation(request: Request, user: User = CUSTOMER):
    request.session.pop("conversation_id", None)
    return RedirectResponse("/chat", status_code=303)
