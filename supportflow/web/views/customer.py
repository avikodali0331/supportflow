"""Customer pages: orders, the request form, tickets, evidence uploads, replies, verification."""

from __future__ import annotations

import uuid
from datetime import date, timedelta

import psycopg
from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import RedirectResponse, Response

from supportflow import clock
from supportflow.ai import CallContext, fast_model, read_request
from supportflow.decisions import (EvidenceFile, InvalidState, NewRequest, NotAllowed, NotFound, add_evidence,
                                   customer_reply, record_verification, submit)
from supportflow.holidays import in_holiday_period
from supportflow.rules import REMEDIES, request_types

from .. import photos
from .. import queries as q
from ..deps import User, check_csrf, db, flash, render, require, safe_path
from .common import (after_decision, cursor, find_ticket, keyset, load_ticket, one, policies_for, policy_params, rows,
                     timeline)

router = APIRouter()
CUSTOMER = require("customer")
CSRF = [Depends(check_csrf)]
PAGE = 10
MAX_PHOTO_BYTES = 10 * 1024 * 1024
PHOTO_TYPES = ("image/jpeg", "image/png", "image/webp", "image/heic", "image/gif")
EVIDENCE_POLICY = {"damage": "POL-02", "disputed_delivery": "POL-10"}      # whose required_evidence applies
MISSING_PACKAGE = {"lost_shipment": "disputed_delivery", "disputed_delivery": "lost_shipment"}  # one claim, by tracking


@router.get("/orders")
def orders(request: Request, after: str | None = None, user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    before_ts, before_id = keyset(after)
    found = rows(conn, q.CUSTOMER_ORDERS, customer_id=user.customer_id, before_ts=before_ts, before_id=before_id,
                 limit=PAGE + 1)
    more = len(found) > PAGE
    found = found[:PAGE]
    nxt = cursor(found[-1]["purchased_at"], found[-1]["order_id"]) if more else None
    return render(request, "customer/orders.html", orders=found, next_cursor=nxt, first_page=after is None,
                  tickets=rows(conn, q.CUSTOMER_TICKETS, customer_id=user.customer_id, limit=5),
                  verification=one(conn, q.CUSTOMER_VERIFICATION, customer_id=user.customer_id),
                  pol05=policy_params(conn, "POL-05"))


@router.get("/tickets")
def tickets(request: Request, user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    return render(request, "customer/tickets.html", tickets=rows(conn, q.CUSTOMER_TICKETS, customer_id=user.customer_id, limit=100))


# --------------------------------------------------------------------------- request form


def _order_or_404(conn, order_id: int, user: User) -> tuple[dict, list[dict]]:
    order = one(conn, q.ORDER_FOR_CUSTOMER, order_id=order_id, customer_id=user.customer_id)
    if order is None:
        raise NotFound(f"order {order_id}")
    return order, rows(conn, q.ORDER_LINES, order_id=order_id)


def _form_page(request, conn, order, lines, *, form: dict, reading=None, error=None, read_error=None,
               status_code=200):
    classes = {line["policy_class"] for line in lines}
    policies = {r["code"]: r for r in rows(conn, q.ACTIVE_POLICIES)}
    bought = order["purchased_at"].astimezone(clock.BUSINESS_ZONE).date()
    holiday = in_holiday_period(bought, policies["POL-08"]["params"] if "POL-08" in policies else None)
    types = request_types(order["status"], order["delivered_at"])
    applies: dict[str, list[str]] = {}            # policy code -> the request types it may govern here
    for intent in types:
        for code in policies_for(intent, classes, holiday):
            applies.setdefault(code, []).append(intent)
    return render(request, "customer/request.html", status_code, order=order, lines=lines, form=form, reading=reading,
                  error=error, read_error=read_error, remedies=REMEDIES, types=types,
                  policies=[dict(policies[c], intents=" ".join(applies[c])) for c in sorted(applies) if c in policies],
                  earlier=rows(conn, q.ORDER_TICKETS, order_id=order["order_id"]),
                  deadlines=_deadlines(order, classes, types, policies, holiday), **_lost_from(order, types, policies),
                  no_return=_no_return(classes, types, policies))


def _no_return(classes: set[str], types, policies: dict) -> bool:
    """POL-06: every item on the order is in a non-returnable class, so a return can only be denied."""
    blocked = set((policies.get("POL-06") or {}).get("params", {}).get("non_returnable_classes") or ())
    return "return" in types and bool(classes) and classes <= blocked


def _lost_from(order, types, policies: dict) -> dict:
    """POL-03: before this day a missing package isn't lost yet, so the form doesn't offer the claim."""
    after = (policies.get("POL-03") or {}).get("params", {}).get("lost_after_days")
    est = order.get("estimated_delivery_date")
    if "lost_shipment" not in types or after is None or est is None or clock.today() >= est + timedelta(days=after):
        return {"lost_from": None, "lost_after": after}
    return {"lost_from": est + timedelta(days=after), "lost_after": after}


def _deadlines(order, classes: set[str], types, policies: dict, holiday: bool) -> list[tuple[str, date, str]]:
    """Last day for each claim this order still allows, from the active policy settings
    (day 0 is the delivery day, as in the rules engine)."""
    if not order["delivered_at"]:
        return []
    delivered = order["delivered_at"].astimezone(clock.BUSINESS_ZONE).date()
    param = lambda code, key: (policies.get(code) or {}).get("params", {}).get(key)
    electronics = "electronics" in classes
    out = []
    if "damage" in types:
        code, days = ("POL-09", param("POL-09", "damage_window_days")) if electronics else ("POL-02", param("POL-02", "window_days"))
        if days is not None:
            out.append(("Damage claims", delivered + timedelta(days=days), code))
    if "return" in types and not classes & set(param("POL-06", "non_returnable_classes") or ()):
        code, days = ("POL-09", param("POL-09", "return_window_days")) if electronics else ("POL-01", param("POL-01", "window_days"))
        if days is not None:
            out.append(("Returns", delivered + timedelta(days=days), code))
        if holiday and not electronics and param("POL-08", "window_days") is not None:
            out.append(("Holiday returns", delivered + timedelta(days=param("POL-08", "window_days")), "POL-08"))
    return out


@router.get("/orders/{order_id}/help")
def request_form(request: Request, order_id: int, type: str | None = None, user: User = CUSTOMER,
                 conn: psycopg.Connection = Depends(db)):
    order, lines = _order_or_404(conn, order_id, user)
    intent = type if type in request_types(order["status"], order["delivered_at"]) else None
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
        # Said next to the button the customer pressed, not by Send at the bottom of the form.
        return _form_page(request, conn, order, lines, form=form,
                          read_error="Write what happened in the box first, then press the button.")
    if llm is None:
        return _form_page(request, conn, order, lines, form=form, reading={"source": "fallback"})
    listing = [{"order_id": order["order_id"], "purchased": f"{order['purchased_at']:%Y-%m-%d}",
                "items": [l["product"] for l in lines]}]
    reading = read_request(llm, CallContext("intent", conn), message, listing)
    if reading.source == "model":
        # Kept server-side (not in the form) so the audit log records what the model said,
        # not something the browser could edit. One reading per form; the last few forms only.
        saved = request.session.get("readings", {})
        saved[form["key"][:64]] = dict(reading.model_dump(exclude={"source"}), model=fast_model())
        request.session["readings"] = dict(list(saved.items())[-3:])
    types = request_types(order["status"], order["delivered_at"])
    intent = reading.intent if reading.source == "model" else "other"
    if intent not in types and MISSING_PACKAGE.get(intent) in types:
        intent = MISSING_PACKAGE[intent]              # the order's tracking says which of the two it is
    named = [l["line_no"] for l in lines if _same_item(reading.item_mentioned, l["product"])]
    # An item the customer bought on another order: point there rather than file it on this one.
    elsewhere = None if named or not reading.item_mentioned else next(
        (r for r in rows(conn, q.OTHER_ORDER_PRODUCTS, customer_id=user.customer_id, order_id=order_id)
         if _same_item(reading.item_mentioned, r["product"])), None)
    if intent in types and elsewhere is None:
        form["intent"] = intent
        if reading.remedy_requested in REMEDIES.get(intent, ()):
            form["remedy"] = reading.remedy_requested
        if named and len(lines) > 1:
            form["lines"] = named
    return _form_page(request, conn, order, lines, form=form,
                      reading=dict(reading.model_dump(), intent=intent, on_order=bool(named), elsewhere=elsewhere))


def _same_item(mentioned: str | None, product: str) -> bool:
    """Whether the item the customer named is this product ("mats" and "Yoga mat" are)."""
    a, b = (mentioned or "").lower().split(), product.lower().split()
    return any(x in y or y in x for x in a for y in b if len(x) > 2 and len(y) > 2)


def _photo(upload: UploadFile | None, kind: str) -> EvidenceFile | None:
    if upload is None or not upload.filename:
        return None
    if upload.content_type not in PHOTO_TYPES:
        raise ValueError(f"{upload.filename} isn't a photo (JPEG, PNG, WebP, HEIC or GIF).")
    raw = upload.file.read(MAX_PHOTO_BYTES + 1)
    if (upload.size or 0) > MAX_PHOTO_BYTES or len(raw) > MAX_PHOTO_BYTES:
        raise ValueError(f"{upload.filename} is larger than 10 MB.")
    # The database keeps a shrunk JPEG copy (see photos.py); a photo it can't read (HEIC) keeps only its record.
    copy = photos.shrink(raw)
    return EvidenceFile(kind, upload.filename[:200], upload.content_type, len(raw),
                        copy.data if copy else None, copy.width if copy else None, copy.height if copy else None)


def _photos(damage: UploadFile | None, packaging: UploadFile | None,
            delivery: UploadFile | None) -> tuple[EvidenceFile, ...]:
    """The photos a form sent, by the evidence kind each upload field stands for."""
    found = (_photo(damage, "damage_photo"), _photo(packaging, "packaging_photo"),
             _photo(delivery, "delivery_description"))
    return tuple(e for e in found if e)


@router.post("/orders/{order_id}/help", dependencies=CSRF)
def send_request(request: Request, order_id: int, intent: str = Form(""), message: str = Form(""),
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
    if intent not in REMEDIES:
        error = "Choose what the request is about."
    elif not accurate:
        error = "Please confirm the description is accurate."
    elif intent in ("return", "damage") and not lines:
        error = "Choose at least one item."
    elif not set(lines) <= {line["line_no"] for line in order_lines}:
        error = "Choose items from this order."
    try:
        evidence = _photos(damage_photo, packaging_photo, delivery_photo)
    except ValueError as exc:
        error, evidence = str(exc), ()
    if error:
        return _form_page(request, conn, order, order_lines, form=form, error=error, status_code=422)

    allowed = REMEDIES[intent]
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
    elif result.already_open:
        flash(request, "You already have this request open, so nothing new was sent. "
                       "If something changed, reply below.", "warn")
    return RedirectResponse(f"/tickets/{result.ticket_id}", status_code=303)


# --------------------------------------------------------------------------- tickets


@router.get("/tickets/{ticket_id}")
def ticket_page(request: Request, ticket_id: int, user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    view = load_ticket(conn, ticket_id, customer_id=user.customer_id)
    return render(request, "customer/ticket.html", v=view, t=view.ticket, history=timeline(view),
                  verification=one(conn, q.CUSTOMER_VERIFICATION, customer_id=user.customer_id),
                  pol05=policy_params(conn, "POL-05"), required=_missing_evidence(conn, view))


def _missing_evidence(conn: psycopg.Connection, view) -> list[str]:
    """Evidence the ticket still needs, as the active POL-02 (damage) or POL-10 (disputed delivery) asks."""
    code = EVIDENCE_POLICY.get(view.ticket["intent"])
    if view.ticket["status"] != "evidence_pending" or code is None:
        return []
    have = {e["kind"] for e in view.evidence}
    return [k for k in policy_params(conn, code).get("required_evidence", []) if k not in have]


@router.post("/tickets/{ticket_id}/evidence", dependencies=CSRF)
def upload_evidence(request: Request, ticket_id: int, damage_photo: UploadFile | None = File(None),
                    packaging_photo: UploadFile | None = File(None), delivery_photo: UploadFile | None = File(None),
                    details: str = Form(""), user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    find_ticket(conn, ticket_id, customer_id=user.customer_id)
    try:
        files = _photos(damage_photo, packaging_photo, delivery_photo)
        if not files:
            raise ValueError("Choose a photo to upload.")
        result = add_evidence(conn, ticket_id, user.customer_id, files, details=details)
    except (ValueError, InvalidState, NotAllowed) as exc:
        flash(request, str(exc), "bad")
        return RedirectResponse(f"/tickets/{ticket_id}", status_code=303)
    after_decision(request, conn, result)
    flash(request, "Photos received. Your request was checked again.")
    return RedirectResponse(f"/tickets/{ticket_id}", status_code=303)


@router.get("/evidence/{evidence_id}/photo")
def evidence_photo(evidence_id: int, user: User = require(), conn: psycopg.Connection = Depends(db)):
    """A stored photo: the customer who sent it, and agents and managers, may see it; anyone else gets 404."""
    found = one(conn, q.EVIDENCE_IMAGE, evidence_id=evidence_id)
    if found is None or (user.role == "customer" and found["customer_id"] != user.customer_id):
        raise NotFound(f"photo {evidence_id}")
    return Response(bytes(found["image"]), media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=86400"})   # a stored photo never changes


@router.post("/tickets/{ticket_id}/reply", dependencies=CSRF)
def reply(request: Request, ticket_id: int, text: str = Form(""), photo: UploadFile | None = File(None),
          user: User = CUSTOMER, conn: psycopg.Connection = Depends(db)):
    try:
        found = _photo(photo, "other")
        customer_reply(conn, ticket_id, user.customer_id, text, files=(found,) if found else ())
        flash(request, "Sent. An agent will read it.")
    except ValueError as exc:
        flash(request, str(exc), "bad")
    return RedirectResponse(f"/tickets/{ticket_id}#conversation", status_code=303)


@router.post("/account/verify", dependencies=CSRF)
def verify(request: Request, what: str = Form(...), back: str = Form("/orders"), user: User = CUSTOMER,
           conn: psycopg.Connection = Depends(db)):
    """Demo stand-in for the email link / SMS code: marks email or phone as confirmed now."""
    back = safe_path(back, "/orders")
    if what not in ("email", "phone"):
        flash(request, "Choose email or phone to confirm.", "bad")
        return RedirectResponse(back, status_code=303)
    results = record_verification(conn, user.customer_id, email=what == "email", phone=what == "phone")
    for result in results:
        after_decision(request, conn, result)
    flash(request, ("Phone" if what == "phone" else "Email") + " confirmed."
          + (f" {len(results)} waiting request{'s were' if len(results) != 1 else ' was'} checked again." if results else ""))
    return RedirectResponse(back, status_code=303)
