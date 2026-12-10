"""Jinja filters: money, dates relative to the demo clock, labels for codes."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime
from decimal import Decimal
from functools import cache

from markupsafe import Markup, escape

from supportflow import clock, config

from .paths import STATIC

INTENTS = {"order_status": "Order status", "return": "Return", "damage": "Damaged item",
           "lost_shipment": "Lost package", "disputed_delivery": "Delivered but not received",
           "other": "Other question"}
INTENT_PHRASE = {"order_status": "a question about order status", "return": "a return of an unused item",
                 "damage": "a damaged-item claim", "lost_shipment": "a lost-package claim",
                 "disputed_delivery": "a delivered-but-not-received claim", "other": "a general question"}
REMEDIES = {"refund": "Refund", "replacement": "Replacement", "reshipment": "Reshipment"}
ESCALATIONS = {
    "DELIVERY_DISPUTE": "Disputed delivery", "AUTO_APPROVAL_LIMIT": "Above automatic limit",
    "EVIDENCE_MISSING": "Evidence missing", "POLICY_CONFLICT": "Policy conflict",
    "REPEAT_REQUEST_REVIEW": "Repeat refund", "VERIFICATION_REQUIRED": "Verification",
    "MISSING_REQUIRED_DATA": "Missing data", "OUT_OF_SCOPE": "Needs a person",
    "PRIOR_DAMAGE_CLAIM": "Earlier damage claim", "NON_RETURNABLE_CATEGORY": "Category unknown",
}
REASONS = {
    "WITHIN_RETURN_WINDOW": "within the time limit", "RETURN_WINDOW_EXPIRED": "past the time limit",
    "SHIPMENT_WITHIN_CARRIER_WINDOW": "too early to call it lost", "EVIDENCE_MISSING": "photos missing",
    "VERIFICATION_REQUIRED": "verification needed", "REFUND_LIMIT_EXCEEDED": "already refunded",
    "REPEAT_REQUEST_REVIEW": "repeat refund request", "POLICY_CONFLICT": "policies disagree",
    "DELIVERY_DISPUTE": "delivered but disputed", "MISSING_REQUIRED_DATA": "data missing",
    "NON_RETURNABLE_CATEGORY": "non-returnable item", "PRIOR_DAMAGE_CLAIM": "earlier damage claim",
    "UNAUTHORIZED_REQUESTER": "not the order's owner", "AUTO_APPROVAL_LIMIT": "above the automatic limit",
    "STATUS_ONLY": "status answer", "OUT_OF_SCOPE": "outside the rules",
}
STATUS = {"open": "Open", "evidence_pending": "Waiting for photos", "verification_pending": "Waiting for verification",
          "escalated": "With an agent", "resolved": "Resolved"}


def money(value) -> str:
    if value is None:
        return ""
    return f"R$ {Decimal(value):,.2f}"


def _local(ts: datetime) -> datetime:
    return ts.astimezone(clock.BUSINESS_ZONE) if ts.tzinfo else ts


def day(value) -> str:
    """'January 6' this year, 'December 15, 2026' otherwise (relative to the demo date)."""
    if value is None:
        return ""
    d = _local(value).date() if isinstance(value, datetime) else value
    return f"{d:%B} {d.day}" + ("" if d.year == clock.today().year else f", {d.year}")


def when(ts: datetime | None) -> str:
    """'Today, 14:11', 'Yesterday, 09:02' or 'December 14, 19:46'."""
    if ts is None:
        return ""
    local = _local(ts)
    delta = (clock.today() - local.date()).days
    label = {0: "Today", 1: "Yesterday"}.get(delta, day(local))
    return f"{label}, {local:%H:%M}"


def clock_time(ts: datetime | None) -> str:
    return f"{_local(ts):%H:%M}" if ts else ""


def days_ago(value) -> str:
    if value is None:
        return ""
    d = _local(value).date() if isinstance(value, datetime) else value
    n = (clock.today() - d).days
    return {0: "today", 1: "yesterday"}.get(n, f"{n} days ago" if n > 0 else f"in {-n} days")


def waited(ts: datetime | None) -> str:
    """How long something has waited, as in the queue mockup: '35 min', '1 h 10 min', '3 days'."""
    if ts is None:
        return ""
    minutes = max(0, int((clock.now() - ts).total_seconds() // 60))
    if minutes < 60:
        return f"{minutes} min"
    if minutes < 24 * 60:
        h, m = divmod(minutes, 60)
        return f"{h} h" + (f" {m} min" if m else "")
    d = minutes // (24 * 60)
    return f"{d} day" + ("s" if d != 1 else "")


def ticket_badge(status: str, outcome: str | None, intent: str | None = None) -> tuple[str, str]:
    """(label, css class) for a ticket's state. A delivery dispute waits for where the customer
    looked as well as a photo, so it needs details rather than photos."""
    if status == "evidence_pending" and intent == "disputed_delivery":
        return "Needs details", "warn"
    if status == "resolved":
        return {"approved": ("Approved", "ok"), "denied": ("Denied", "bad"),
                "answered": ("Answered", "info")}.get(outcome or "", ("Resolved", "neutral"))
    return {"escalated": ("With an agent", "warn"), "evidence_pending": ("Needs photos", "warn"),
            "verification_pending": ("Needs verification", "warn")}.get(status, (STATUS.get(status, status), "neutral"))


def order_request_badge(o: dict) -> tuple[str, str] | None:
    """(label, css class) for the order's latest request, when the order card doesn't already say it."""
    if not o.get("ticket_id"):
        return None
    if o.get("ticket_awaiting_reply"):
        return "Reply needed", "warn"
    if o.get("ticket_status") != "resolved":
        return "Request: " + ticket_badge(o["ticket_status"], None, o.get("ticket_intent"))[0].lower(), "warn"
    if o.get("ticket_outcome") == "denied":
        return "Request denied", "bad"
    return {"replacement": ("Replacement sent", "ok"), "reshipment": ("Sent again", "ok")}.get(o.get("ticket_remedy") or "")


def order_state(o: dict) -> tuple[str, str, str]:
    """(badge, css class, one-line description) for an order card."""
    today = clock.today()
    refunded, total = o.get("refunded") or 0, o.get("total") or 0
    if refunded and refunded >= total:
        return "Refunded", "neutral", f"Full refund of {money(refunded)} issued {day(o.get('refunded_at'))}"
    if o["status"] in ("canceled", "unavailable"):
        return "Canceled", "neutral", f"Ordered {day(o['purchased_at'])}, canceled"
    if o["delivered_at"]:
        line = f"Delivered {day(o['delivered_at'])}, {days_ago(o['delivered_at'])}"
        if refunded:
            return "Partly refunded", "neutral", f"{line}. {money(refunded)} refunded"
        return "Delivered", "ok", line
    if o["status"] == "delivered":       # marked delivered, but tracking never recorded the day
        return "Delivered", "ok", "Marked delivered, but no delivery date was recorded."
    est = o.get("estimated_delivery_date")
    if o["shipped_at"]:
        if est and est < today:
            late = (today - est).days
            return ("No tracking update", "warn",
                    f"Expected {day(est)}. No delivery recorded, {late} day{'s' if late != 1 else ''} past the estimate.")
        return "On the way", "info", f"Shipped {day(o['shipped_at'])}" + (f", expected {day(est)}" if est else "")
    return "Processing", "info", f"Ordered {day(o['purchased_at'])}" + (f", expected {day(est)}" if est else "")


@cache
def asset(name: str) -> str:
    """URL of a static file with a hash of its contents, so browsers fetch it again after a change
    (StaticFiles sends no Cache-Control, so an unversioned URL can stay cached for days)."""
    digest = hashlib.sha256((STATIC / name).read_bytes()).hexdigest()[:10]
    return f"/static/{name}?v={digest}"


@cache
def policy_titles() -> dict[str, str]:
    """Policy code -> title. Titles are fixed by the seed; managers edit only text and settings."""
    seed = json.loads((config.SEED_DIR / "policies.json").read_text(encoding="utf-8"))
    rows = seed["policies"] if isinstance(seed, dict) else seed
    return {p["code"]: p["title"] for p in rows}


POLICY_CODE = re.compile(r"\bPOL-\d{2}\b")


def policy_links(text) -> Markup:
    """Escape text and turn each policy code into a link to its full text, titled for hover."""
    titles = policy_titles()
    def link(m):
        code = m.group(0)
        if code not in titles:
            return code
        return f'<a class="pol-ref" href="/policies#{code}" title="{escape(titles[code])}">{code}</a>'
    return Markup(POLICY_CODE.sub(link, str(escape(text or ""))))


# Evidence kinds as the rule tables show them (the trace stores the kind names).
EVIDENCE_WORDS = {"damage_photo": "damage photo", "packaging_photo": "packaging photo",
                  "delivery_description": "where they checked and a delivery-area photo"}


# Audit events as the decision trace lists them.
AUDIT_EVENTS = {"received": "Request received", "classified": "Request type read from the message",
                "evidence_requested": "Asked for photos", "verification_requested": "Asked for verification",
                "auto_approve": "Approved by the rules", "auto_deny": "Denied by the rules",
                "auto_answer": "Answered by the rules", "escalate": "Sent to an agent",
                "agent_decision": "Decided by an agent", "info_requested": "Agent asked a question",
                "recheck": "Checked again", "refund_executed": "Refund paid", "refund_failed": "Refund payment failed"}


def found_words(text) -> str:
    """A rule check's 'value found', with evidence kind names in words."""
    text = str(text or "")
    for kind, words in EVIDENCE_WORDS.items():
        text = text.replace(kind, words)
    return text


def lower_first(value) -> str:
    """'Gift card R$ 100' -> 'gift card R$ 100': product names mid-sentence, without
    lowercasing the rest of each name. Takes a name, a list of names or 'A, B' text."""
    names = value if isinstance(value, (list, tuple)) else str(value or "").split(", ")
    return ", ".join(n[:1].lower() + n[1:] for n in names)


def queue_reason(checks: list[dict] | None) -> str:
    """Why a ticket is in the agent queue, from the rule checks that escalated it, in an agent's words."""
    out = []
    for c in checks or []:
        rule, found = c.get("rule"), c.get("found") or ""
        amounts = found.split(" of ")
        repeat = re.match(r"earlier request (T-\d+) within (\d+) days", found)
        text = {
            "scope": "Not a refund, return or delivery request",
            "order": "No order on the request",
            "items": "No items on record for this order",
            "delivery_date": "Marked delivered, but tracking has no delivery date",
            "category": "Product category unknown, so return rules can't be checked",
            "attestation": "Customer didn't confirm the item is unused and in its original packaging",
            "dispute": "Customer says it never arrived, but tracking says delivered",
            "prior_damage": "The order already has a damage claim",
            "auto_limit": (f"Claim of {amounts[0]} is over the {amounts[1]} automatic limit"
                           if len(amounts) == 2 else "Over the automatic approval limit"),
            "repeat": (f"Another refund request ({repeat[1]}) in the last {repeat[2]} days"
                       if repeat else "Repeat refund request"),
            "verification": f"Customer's {found}" if found else "Verification not finished",
            "window": found[:1].upper() + found[1:],
        }.get(rule) or f"{c.get('label', '')}: {found}".strip(": ")
        out.append(text)
    return "; ".join(out)


def install(env) -> None:
    env.filters.update(money=money, day=day, when=when, clock_time=clock_time,
                       days_ago=days_ago, waited=waited, intent=lambda c: INTENTS.get(c, c),
                       remedy=lambda c: REMEDIES.get(c, c or ""), escalation=lambda c: ESCALATIONS.get(c, c or ""),
                       status=lambda c: STATUS.get(c, c), reason=lambda c: REASONS.get(c, c),
                       pols=policy_links, lower_first=lower_first, found=found_words,
                       audit_event=lambda a: AUDIT_EVENTS.get(a, a))
    env.globals.update(queue_reason=queue_reason, ticket_badge=ticket_badge, order_state=order_state,
                       order_request_badge=order_request_badge, INTENT_PHRASE=INTENT_PHRASE, asset=asset)
