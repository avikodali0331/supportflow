"""Manager pages (policies, precedence) and the staff audit log and decision trace."""

from __future__ import annotations

import logging
import re
from datetime import timedelta

import psycopg
from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse

from supportflow import clock
from supportflow.ai import embed_model, embed_policies, search_policies
from supportflow.ai.embeddings import POLICY_SEARCH_SQL
from supportflow.decisions import InvalidState, NotAllowed, NotFound, save_policy_version, set_precedence
from supportflow.decisions.facts import LOCK_ORDER_SQL, ORDER_LINES_SQL
from supportflow.decisions.policy_admin import LIST_CHOICES

from .. import format as fmt
from .. import queries as q
from ..deps import User, check_csrf, db, flash, render, require
from .common import cursor, keyset, load_ticket, one, pay_refund, policy_params, rows, timeline

router = APIRouter()
MANAGER = require("manager")
STAFF = require("agent", "manager")
CSRF = [Depends(check_csrf)]
log = logging.getLogger("supportflow.web")

PARAM_LABELS = {
    "period_start": "Period starts (MM-DD, or thanksgiving)", "period_end": "Period ends (MM-DD)",
    "window_days": "Return window (days)",
    "auto_approve_limit": "Automatic approval limit (R$)", "required_evidence": "Required evidence",
    "lost_after_days": "Lost after this many days past the estimate", "max_full_refunds": "Full refunds per order",
    "repeat_review_days": "Repeat requests go to an agent within (days)",
    "high_value_threshold": "Verification needed above (R$)", "verification_deadline_days": "Verification deadline (days)",
    "non_returnable_classes": "Non-returnable categories", "return_window_days": "Return window (days)",
    "damage_window_days": "Damage claim window (days)", "requires_attestation": "Customer must confirm unused and packaged",
}

def param_labels(code: str) -> dict[str, str]:
    """Setting labels for one policy: POL-02's window is for damage claims, not returns."""
    return dict(PARAM_LABELS, window_days="Damage claim window (days)") if code == "POL-02" else PARAM_LABELS


# List settings in words, for the editor's checkboxes and the version history.
OPTION_LABELS = {"perishable": "Perishable goods", "custom": "Personalized or custom items",
                 "digital": "Digital products", "gift_card": "Gift cards", "electronics": "Electronics",
                 "standard": "Ordinary items", "unknown": "Items with no category",
                 "damage_photo": "Photo of the damage", "packaging_photo": "Photo of the packaging",
                 "delivery_description": "Where they checked, with a delivery-area photo"}


def option_label(value: str) -> str:
    return OPTION_LABELS.get(value, value.replace("_", " "))


def describe_settings(params: dict, code: str = "") -> list[str]:
    """A policy version's settings in words, for the version history ("Return window: 45 days")."""
    labels = param_labels(code)
    out = []
    order = list(PARAM_LABELS)
    for key, value in sorted(params.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99):
        if key in RETIRED_PARAMS:
            continue
        label = re.sub(r" \((days|R\$|MM-DD.*)\)$", "", labels.get(key, key.replace("_", " ").capitalize()))
        if isinstance(value, bool):
            text = "yes" if value else "no"
        elif isinstance(value, list):
            text = ", ".join(option_label(str(v)).lower() for v in value) or "none"
        elif key.endswith("_days") or key == "window_days":
            text = f"{value} day{'s' if value != 1 else ''}"
        elif "R$" in labels.get(key, ""):
            text = fmt.money(value)
        elif key.startswith("period_"):
            text = "Thanksgiving Day" if value == "thanksgiving" else _month_day(str(value))
        else:
            text = str(value)
        out.append(f"{label}: {text}")
    return out


def _month_day(value: str) -> str:
    try:
        month, day = (int(x) for x in value.split("-"))
        return f"{['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'][month - 1]} {day}"
    except (ValueError, IndexError):
        return value


# Settings a newer seed no longer has, kept as they are on databases built before: POL-08's
# copy of the standard window (the engine reads POL-01's own window instead).
RETIRED_PARAMS = {"base_window_days"}

# The one conflict the policies leave open: holiday-period returns after POL-01's window
# but within POL-08's (days 31 to 45 as seeded).
CONFLICT = {"scope": "holiday_return", "a": "POL-08", "b": "POL-01"}


def _windows(conn: psycopg.Connection) -> tuple[int, int]:
    """(POL-01's return window, POL-08's holiday window) in days, as currently set."""
    return (policy_params(conn, CONFLICT["b"])["window_days"],
            policy_params(conn, CONFLICT["a"])["window_days"])


async def form_data(request: Request):
    return await request.form()


# --------------------------------------------------------------------------- policies


@router.get("/manager/policies")
def policies_home(user: User = MANAGER):
    return RedirectResponse("/manager/policies/POL-01", status_code=303)      # the standard return window


@router.get("/manager/policies/{code}")
def policy_page(request: Request, code: str, error: str | None = None, user: User = MANAGER,
                conn: psycopg.Connection = Depends(db)):
    policies = rows(conn, q.ACTIVE_POLICIES)
    current = next((p for p in policies if p["code"] == code), None)
    if current is None:
        raise NotFound(code)
    # jsonb doesn't keep key order: show settings in a fixed, readable order.
    order = list(PARAM_LABELS)
    current["params"] = dict(sorted(current["params"].items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else 99))
    precedence = rows(conn, q.PRECEDENCE, all=False)
    rule = next((r for r in precedence if r["scope"] == CONFLICT["scope"]), None)
    waiting = [r["ticket_id"] for r in rows(conn, q.CONFLICT_WAITING)]
    return render(request, "manager/policies.html", policies=policies, p=current, precedence=precedence,
                  history=[dict(h, settings=describe_settings(h["params"], code)) for h in rows(conn, q.POLICY_HISTORY, code=code)], conflict_rule=rule, waiting=waiting,
                  show_conflict=code in (CONFLICT["a"], CONFLICT["b"]), windows=_windows(conn),
                  error=error, labels=param_labels(code), retired=RETIRED_PARAMS,
                  choices={k: sorted(v, key=option_label) for k, v in LIST_CHOICES.items()},
                  option_label=option_label,
                  conflicted={CONFLICT["a"], CONFLICT["b"]} if rule and rule["resolution"] == "escalate" else set())


def _params_from_form(current: dict, form) -> dict:
    out = {}
    for key, old in current.items():
        name = f"param_{key}"
        if key in RETIRED_PARAMS:
            out[key] = old
        elif isinstance(old, bool):
            out[key] = form.get(name) == "true"
        elif isinstance(old, list):
            out[key] = form.getlist(name)
        else:
            out[key] = form.get(name, "")
    return out


@router.post("/manager/policies/{code}", dependencies=CSRF)
def save_policy(request: Request, code: str, form=Depends(form_data), user: User = MANAGER,
                conn: psycopg.Connection = Depends(db)):
    current = one(conn, q.ACTIVE_POLICY_PARAMS, code=code)
    if current is None:
        raise NotFound(code)
    try:
        change = save_policy_version(conn, code, user.user_id, body=str(form.get("body", "")),
                                     params=_params_from_form(current["params"], form))
    except (ValueError, InvalidState, NotAllowed) as exc:
        flash(request, f"Not saved: {exc}", "bad")
        return RedirectResponse(f"/manager/policies/{code}", status_code=303)
    indexed = ""
    if request.app.state.llm is not None:
        try:
            embed_policies(conn, request.app.state.llm)
            indexed = " and indexed for search"
        except Exception:
            log.exception("embedding %s failed", change.description)
            indexed = " (search index will update later)"
    rechecked = _after_recheck(conn, change.rechecked)
    flash(request, f"Saved {change.description}{indexed}. {rechecked}")
    return RedirectResponse(f"/manager/policies/{code}", status_code=303)


@router.post("/manager/precedence", dependencies=CSRF)
def save_precedence(request: Request, choice: str = Form(...), back: str = Form("/manager/policies/POL-08"),
                    user: User = MANAGER, conn: psycopg.Connection = Depends(db)):
    a, b, scope = CONFLICT["a"], CONFLICT["b"], CONFLICT["scope"]
    base, holiday = _windows(conn)
    policy, over, resolution, note = {
        "a": (a, b, "prefer", f"Holiday-period orders use the {holiday}-day window (manager decision)."),
        "b": (b, a, "prefer", f"Holiday-period orders use the standard {base}-day window (manager decision)."),
        "escalate": (a, b, "escalate",
                     f"Unresolved: returns on days {base + 1} to {holiday} of holiday-period orders go to an agent."),
    }.get(choice, (None, None, None, None))
    if policy is None:
        flash(request, "Choose one of the options.", "bad")
    else:
        try:
            change = set_precedence(conn, policy, over, scope, resolution, user.user_id, note=note)
            rechecked = _after_recheck(conn, change.rechecked)
            said = {"a": f"{a} wins: holiday orders can be returned up to day {holiday}.",
                    "b": f"{b} wins: holiday orders use the standard {base}-day window.",
                    "escalate": f"Holiday returns on days {base + 1} to {holiday} go to an agent again."}[choice]
            flash(request, f"Saved. {said} {rechecked}")
        except (InvalidState, NotAllowed, NotFound, ValueError) as exc:
            flash(request, str(exc), "warn")
    return RedirectResponse(back if back.startswith("/manager/") else "/manager/policies", status_code=303)


def _after_recheck(conn: psycopg.Connection, results) -> str:
    """Pay any refunds the re-check approved, and say what it changed."""
    for r in results:
        pay_refund(conn, r)
    if not results:
        return "No open tickets were affected."
    resolved = sum(r.status == "resolved" for r in results)
    return (f"{len(results)} open ticket{'s' if len(results) != 1 else ''} re-checked"
            + (f", {resolved} now decided." if resolved else ", none changed outcome."))


# --------------------------------------------------------------------------- audit log

OUTCOMES = {
    "approved": (["auto_approve", "agent_decision"], "approved"),
    "denied": (["auto_deny", "agent_decision"], "denied"),
    "answered": (["auto_answer", "agent_decision"], "answered"),
    "escalated": (["escalate"], None),
    "waiting": (["evidence_requested", "verification_requested"], None),
}
DECISIONS = ["auto_approve", "auto_deny", "auto_answer", "escalate", "agent_decision",
             "evidence_requested", "verification_requested"]
PAGE = 25
# A ticket or order number as people type it: 57140, T-57140, #57140. At most nine digits, so it
# always fits PostgreSQL's integer; anything else is ignored rather than failing the query.
NUMBER = re.compile(r"^#?(?:T-?)?([0-9]{1,9})$", re.IGNORECASE)


@router.get("/audit")
def audit(request: Request, number: str = "", outcome: str = "", policy: str = "", by: str = "",
          after: str = "", user: User = STAFF, conn: psycopg.Connection = Depends(db)):
    actions, agent_outcome = OUTCOMES.get(outcome, (DECISIONS, None))
    before_ts, before_id = keyset(after)
    wanted = NUMBER.match(number.strip())
    params = dict(actions=actions, agent_outcome=agent_outcome,
                  policy=policy if policy.startswith("POL-") else None,
                  by=by if by in ("rules", "agent") else None,
                  number=int(wanted.group(1)) if wanted else None,
                  before_ts=before_ts, before_id=before_id, limit=PAGE + 1)
    found = rows(conn, q.AUDIT_LOG, **params)
    more = len(found) > PAGE
    found = found[:PAGE]
    nxt = cursor(found[-1]["created_at"], found[-1]["event_id"]) if more else None
    filters = dict(number=number, outcome=outcome, policy=policy, by=by)
    return render(request, "manager/audit.html", events=found, next_cursor=nxt, filters=filters,
                  first_page=not after, codes=[r["code"] for r in rows(conn, q.ACTIVE_POLICIES)],
                  summary=one(conn, q.AUDIT_SUMMARY, since=clock.now() - timedelta(days=7)),
                  number_error=bool(number.strip()) and wanted is None)


@router.get("/audit/tickets/{ticket_id}")
def trace(request: Request, ticket_id: int, user: User = STAFF, conn: psycopg.Connection = Depends(db)):
    view = load_ticket(conn, ticket_id)
    decision = view.decision_event
    classified = next((e for e in view.events if e["action"] == "classified"), None)
    matches, method = [], None
    if view.request_text:
        hits = search_policies(conn, request.app.state.llm, view.request_text, k=3)
        matches, method = hits, (hits[0].method if hits else None)
    cited = set(decision["policy_codes"]) if decision else set()
    precedence = [r for r in rows(conn, q.PRECEDENCE, all=False) if {r["policy"], r["over"]} <= cited]
    versions = rows(conn, q.POLICY_VERSIONS_BY_ID, ids=list(decision["policy_version_ids"]) if decision else [])
    return render(request, "manager/trace.html", v=view, t=view.ticket, decision=decision, classified=classified,
                  matches=matches, method=method, precedence=precedence, versions=versions,
                  history=timeline(view, staff=True), lock_sql=LOCK_ORDER_SQL, lines_sql=ORDER_LINES_SQL,
                  search_sql=POLICY_SEARCH_SQL, embed_model=embed_model())
