"""Customer pages: orders, the request form, tickets, evidence uploads, replies, verification."""

from __future__ import annotations

import uuid
from datetime import datetime

import psycopg
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import RedirectResponse

from supportflow import clock
from supportflow.ai import CallContext, fast_model, read_request
from supportflow.decisions import (EvidenceFile, InvalidState, NewRequest, NotAllowed, add_evidence, customer_reply,
                                   record_verification, submit)
from supportflow.holidays import in_holiday_period

from .. import format as fmt
from .. import queries as q
from ..deps import User, check_csrf, db, flash, render, require
from .common import after_decision, load_ticket, one, policies_for, rows, timeline

router = APIRouter()
CUSTOMER = require("customer")
CSRF = [Depends(check_csrf)]
PAGE = 10
MAX_PHOTO_BYTES = 10 * 1024 * 1024
PHOTO_TYPES = ("image/jpeg", "image/png", "image/webp", "image/heic", "image/gif")
REMEDIES = {"return": ["refund"], "damage": ["refund", "replacement"], "lost_shipment": ["refund", "reshipment"],
            "disputed_delivery": ["refund", "reshipment"], "order_status": [], "other": []}


def _cursor(after: str | None) -> tuple[datetime | None, int | None]:
    try:
        ts, oid = (after or "").split("|")
        return datetime.fromisoformat(ts), int(oid)
    except ValueError:
        return None, None


@router.get("/orders")
def orders(request: Request, after: str | None = None, user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    before_ts, before_id = _cursor(after)
    found = rows(conn, q.CUSTOMER_ORDERS, customer_id=user.customer_id, before_ts=before_ts, before_id=before_id,
                 limit=PAGE + 1)
    more = len(found) > PAGE
    found = found[:PAGE]
    nxt = f"{found[-1]['purchased_at'].isoformat()}|{found[-1]['order_id']}" if more else None
    return render(request, "customer/orders.html", orders=found, next_cursor=nxt, first_page=after is None,
                  tickets=rows(conn, q.CUSTOMER_TICKETS, customer_id=user.customer_id, limit=5),
                  verification=one(conn, q.CUSTOMER_VERIFICATION, customer_id=user.customer_id))


@router.get("/tickets")
def tickets(request: Request, user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    return render(request, "customer/tickets.html", tickets=rows(conn, q.CUSTOMER_TICKETS, customer_id=user.customer_id, limit=100))


# --------------------------------------------------------------------------- request form


def _order_or_404(conn, order_id: int, user: User) -> tuple[dict, list[dict]]:
    from supportflow.decisions import NotFound
    order = one(conn, q.ORDER_FOR_CUSTOMER, order_id=order_id, customer_id=user.customer_id)
    if order is None:
        raise NotFound(f"order {order_id}")
    return order, rows(conn, q.ORDER_LINES, order_id=order_id)


def _form_page(request, conn, order, lines, *, form: dict, reading=None, error=None, status_code=200):
    classes = {line["policy_class"] for line in lines}
    holiday = in_holiday_period(order["purchased_at"].astimezone(clock.BUSINESS_ZONE).date())
    codes = policies_for(form.get("intent") or "other", classes, holiday)
    policies = {r["code"]: r for r in rows(conn, q.ACTIVE_POLICIES)}
    return render(request, "customer/request.html", status_code, order=order, lines=lines, form=form, reading=reading,
                  error=error, remedies=REMEDIES, policies=[policies[c] for c in codes if c in policies],
                  earlier=rows(conn, q.ORDER_TICKETS, order_id=order["order_id"]))


@router.get("/orders/{order_id}/help")
def request_form(request: Request, order_id: int, type: str | None = None, user: User = CUSTOMER,
                 conn: psycopg.Connection = Depends(db)):
    order, lines = _order_or_404(conn, order_id, user)
    intent = type if type in fmt.INTENTS else None
    form = {"intent": intent, "message": "", "lines": [l["line_no"] for l in lines], "remedy": "refund",
            "key": uuid.uuid4().hex}
    return _form_page(request, conn, order, lines, form=form)


@router.post("/orders/{order_id}/help/read", dependencies=CSRF)
def read_message(request: Request, order_id: int, message: str = Form(""), key: str = Form(""),
                 user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    """The assistant reads the customer's words and pre-fills the form. The customer confirms it."""
    order, lines = _order_or_404(conn, order_id, user)
    form = {"intent": None, "message": message, "lines": [l["line_no"] for l in lines], "remedy": "refund",
            "key": key or uuid.uuid4().hex}
    llm = request.app.state.llm
    if not message.strip():
        return _form_page(request, conn, order, lines, form=form, error="Describe the problem first.")
    if llm is None:
        return _form_page(request, conn, order, lines, form=form,
                          error="The assistant isn't available right now. Choose the request type below.")
    listing = [{"order_id": order["order_id"], "purchased": f"{order['purchased_at']:%Y-%m-%d}",
                "items": [l["product"] for l in lines]}]
    reading = read_request(llm, CallContext("intent", conn), message, listing)
    if reading.source == "model":
        # Kept server-side (not in the form) so the audit log records what the model said,
        # not something the browser could edit. One reading per form; the last few forms only.
        saved = request.session.get("readings", {})
        saved[form["key"][:64]] = dict(reading.model_dump(exclude={"source"}), model=fast_model())
        request.session["readings"] = dict(list(saved.items())[-3:])
    if reading.source == "model" and reading.intent != "other":
        form["intent"] = reading.intent
        if reading.remedy_requested in REMEDIES.get(reading.intent, []):
            form["remedy"] = reading.remedy_requested
        if reading.item_mentioned and len(lines) > 1:
            words = reading.item_mentioned.lower().split()
            picked = [l["line_no"] for l in lines if any(w in l["product"].lower() for w in words)]
            form["lines"] = picked or form["lines"]
    return _form_page(request, conn, order, lines, form=form, reading=reading)


def _photo(upload: UploadFile | None, kind: str) -> EvidenceFile | None:
    if upload is None or not upload.filename:
        return None
    size = upload.size if upload.size is not None else len(upload.file.read())
    if upload.content_type not in PHOTO_TYPES:
        raise ValueError(f"{upload.filename} isn't a photo (JPEG, PNG, WebP, HEIC or GIF).")
    if size > MAX_PHOTO_BYTES:
        raise ValueError(f"{upload.filename} is larger than 10 MB.")
    # Only the metadata is kept: the database never stores image bytes (see docs/schema.md).
    return EvidenceFile(kind, upload.filename[:200], upload.content_type, size)


@router.post("/orders/{order_id}/help", dependencies=CSRF)
def send_request(request: Request, order_id: int, intent: str = Form(...), message: str = Form(""),
                 lines: list[int] = Form([]), remedy: str | None = Form(None), key: str = Form(...),
                 attested_unused: bool = Form(False), attested_packaging: bool = Form(False),
                 accurate: bool = Form(False),
                 damage_photo: UploadFile | None = File(None), packaging_photo: UploadFile | None = File(None),
                 delivery_photo: UploadFile | None = File(None),
                 user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    order, order_lines = _order_or_404(conn, order_id, user)
    form = {"intent": intent, "message": message, "lines": lines, "remedy": remedy, "key": key,
            "attested_unused": attested_unused, "attested_packaging": attested_packaging, "accurate": accurate}
    error = None
    if intent not in fmt.INTENTS:
        error = "Choose what the request is about."
    elif not accurate:
        error = "Please confirm the description is accurate."
    elif intent in ("return", "damage") and not lines:
        error = "Choose at least one item."
    try:
        evidence = tuple(e for e in (_photo(damage_photo, "damage_photo"), _photo(packaging_photo, "packaging_photo"),
                                     _photo(delivery_photo, "delivery_description")) if e)
    except ValueError as exc:
        error, evidence = str(exc), ()
    if error:
        return _form_page(request, conn, order, order_lines, form=form, error=error, status_code=422)

    allowed = REMEDIES.get(intent, [])
    reading = request.session.get("readings", {}).get(key[:64])
    result = submit(conn, NewRequest(
        requester_customer_id=user.customer_id, order_id=order_id, intent=intent,
        idempotency_key=f"form:{key[:64]}",
        line_nos=tuple(sorted(set(lines))) if intent in ("return", "damage") else (),
        remedy=remedy if remedy in allowed else (allowed[0] if allowed else None),
        attested_unused=attested_unused if intent == "return" else None,
        attested_packaging=attested_packaging if intent == "return" else None,
        evidence=evidence, customer_text=message.strip()[:4000] or None, channel="form",
        classification=dict(reading, source="request_form", chosen_intent=intent) if reading else None))
    request.session.get("readings", {}).pop(key[:64], None)
    if result.created:
        after_decision(request, conn, result)
    return RedirectResponse(f"/tickets/{result.ticket_id}", status_code=303)


# --------------------------------------------------------------------------- tickets


@router.get("/tickets/{ticket_id}")
def ticket_page(request: Request, ticket_id: int, user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    view = load_ticket(conn, ticket_id, customer_id=user.customer_id)
    return render(request, "customer/ticket.html", v=view, t=view.ticket, history=timeline(view),
                  verification=one(conn, q.CUSTOMER_VERIFICATION, customer_id=user.customer_id),
                  required=_missing_evidence(view))


def _missing_evidence(view) -> list[str]:
    if view.ticket["status"] != "evidence_pending":
        return []
    have = {e["kind"] for e in view.evidence}
    need = ["damage_photo", "packaging_photo"] if view.ticket["intent"] == "damage" else ["delivery_description"]
    return [k for k in need if k not in have]


@router.post("/tickets/{ticket_id}/evidence", dependencies=CSRF)
def upload_evidence(request: Request, ticket_id: int, damage_photo: UploadFile | None = File(None),
                    packaging_photo: UploadFile | None = File(None), delivery_photo: UploadFile | None = File(None),
                    user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    load_ticket(conn, ticket_id, customer_id=user.customer_id)
    try:
        files = tuple(e for e in (_photo(damage_photo, "damage_photo"), _photo(packaging_photo, "packaging_photo"),
                                  _photo(delivery_photo, "delivery_description")) if e)
        if not files:
            raise ValueError("Choose a photo to upload.")
        result = add_evidence(conn, ticket_id, user.customer_id, files)
    except (ValueError, InvalidState, NotAllowed) as exc:
        flash(request, str(exc), "bad")
        return RedirectResponse(f"/tickets/{ticket_id}", status_code=303)
    after_decision(request, conn, result)
    flash(request, "Photos received. Your request was checked again.")
    return RedirectResponse(f"/tickets/{ticket_id}", status_code=303)


@router.post("/tickets/{ticket_id}/reply", dependencies=CSRF)
def reply(request: Request, ticket_id: int, text: str = Form(""), user: User = CUSTOMER,
          conn: psycopg.Connection = Depends(db)):
    try:
        customer_reply(conn, ticket_id, user.customer_id, text)
        flash(request, "Sent. An agent will read it.")
    except ValueError as exc:
        flash(request, str(exc), "bad")
    return RedirectResponse(f"/tickets/{ticket_id}#conversation", status_code=303)


@router.post("/account/verify", dependencies=CSRF)
def verify(request: Request, what: str = Form(...), back: str = Form("/orders"), user: User = CUSTOMER,
           conn: psycopg.Connection = Depends(db)):
    """Demo stand-in for the email link / SMS code: marks email or phone as confirmed now."""
    results = record_verification(conn, user.customer_id, email=what == "email", phone=what == "phone")
    for result in results:
        after_decision(request, conn, result)
    flash(request, ("Phone" if what == "phone" else "Email") + " confirmed."
          + (f" {len(results)} waiting request{'s were' if len(results) != 1 else ' was'} checked again." if results else ""))
    return RedirectResponse(back if back.startswith("/") and not back.startswith("//") else "/orders", status_code=303)
