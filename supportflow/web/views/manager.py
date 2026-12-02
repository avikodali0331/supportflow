"""Manager pages (policies, precedence) and the staff audit log and decision trace."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import psycopg
from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import RedirectResponse

from supportflow import clock
from supportflow.ai import embed_policies, search_policies
from supportflow.ai.llm import embed_model
from supportflow.decisions import InvalidState, NotAllowed, NotFound, save_policy_version, set_precedence
from supportflow.decisions.facts import LOCK_ORDER_SQL, ORDER_LINES_SQL
from supportflow.decisions.policy_admin import LIST_CHOICES

from .. import queries as q
from ..deps import User, check_csrf, db, flash, render, require
from .common import load_ticket, one, rows, timeline

router = APIRouter()
MANAGER = require("manager")
STAFF = require("agent", "manager")
CSRF = [Depends(check_csrf)]
log = logging.getLogger("supportflow.web")

PARAM_LABELS = {
    "period_start": "Period starts", "period_end": "Period ends (MM-DD)",
    "window_days": "Return window (days)", "base_window_days": "Standard window it extends (days)",
    "auto_approve_limit": "Automatic approval limit (R$)", "required_evidence": "Required evidence",
    "lost_after_days": "Lost after this many days past the estimate", "max_full_refunds": "Full refunds per order",
    "repeat_review_days": "Repeat requests go to an agent within (days)",
    "high_value_threshold": "Verification needed above (R$)", "verification_deadline_days": "Verification deadline (days)",
    "non_returnable_classes": "Non-returnable categories", "return_window_days": "Return window (days)",
    "damage_window_days": "Damage claim window (days)", "requires_attestation": "Customer must confirm unused and packaged",
}

# The one conflict the policies leave open (POL-08 vs POL-01, days 31-45 of holiday orders).
CONFLICT = {"scope": "holiday_return", "a": "POL-08", "b": "POL-01"}


async def form_data(request: Request):
    return await request.form()


# --------------------------------------------------------------------------- policies


@router.get("/manager/policies")
def policies_home(user: User = MANAGER):
    return RedirectResponse("/manager/policies/POL-08", status_code=303)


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
    waiting = conn.execute("""SELECT array_agg(ticket_id ORDER BY ticket_id) FROM support_tickets
                              WHERE status = 'escalated' AND escalation_code = 'POLICY_CONFLICT'""").fetchone()[0] or []
    return render(request, "manager/policies.html", policies=policies, p=current, precedence=precedence,
                  history=rows(conn, q.POLICY_HISTORY, code=code), conflict_rule=rule, waiting=waiting,
                  show_conflict=code in (CONFLICT["a"], CONFLICT["b"]), error=error, labels=PARAM_LABELS,
                  choices={k: sorted(v) for k, v in LIST_CHOICES.items()},
                  conflicted={CONFLICT["a"], CONFLICT["b"]} if rule and rule["resolution"] == "escalate" else set())


def _params_from_form(current: dict, form) -> dict:
    out = {}
    for key, old in current.items():
        name = f"param_{key}"
        if isinstance(old, bool):
            out[key] = form.get(name) == "true"
        elif isinstance(old, list):
            out[key] = form.getlist(name)
        else:
            out[key] = form.get(name, "")
    return out


@router.post("/manager/policies/{code}", dependencies=CSRF)
def save_policy(request: Request, code: str, form=Depends(form_data), user: User = MANAGER,
                conn: psycopg.Connection = Depends(db)):
    current = one(conn, "SELECT v.params FROM policy_versions v JOIN policies p USING (policy_id) "
                        "WHERE p.code = %(code)s AND v.is_active", code=code)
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
    flash(request, f"Saved {change.description}{indexed}. {_rechecked(change.rechecked)}")
    return RedirectResponse(f"/manager/policies/{code}", status_code=303)


@router.post("/manager/precedence", dependencies=CSRF)
def save_precedence(request: Request, choice: str = Form(...), back: str = Form("/manager/policies/POL-08"),
                    user: User = MANAGER, conn: psycopg.Connection = Depends(db)):
    a, b, scope = CONFLICT["a"], CONFLICT["b"], CONFLICT["scope"]
    policy, over, resolution, note = {
        "a": (a, b, "prefer", "Holiday-period orders use the 45-day window (manager decision)."),
        "b": (b, a, "prefer", "Holiday-period orders use the standard 30-day window (manager decision)."),
        "escalate": (a, b, "escalate", "Unresolved: returns on days 31 to 45 of holiday-period orders go to an agent."),
    }.get(choice, (None, None, None, None))
    if policy is None:
        flash(request, "Choose one of the options.", "bad")
    else:
        try:
            change = set_precedence(conn, policy, over, scope, resolution, user.user_id, note=note)
            flash(request, f"Saved: {change.description}. {_rechecked(change.rechecked)}")
        except (InvalidState, NotAllowed, NotFound, ValueError) as exc:
            flash(request, str(exc), "warn")
    return RedirectResponse(back if back.startswith("/manager/") else "/manager/policies", status_code=303)


def _rechecked(results) -> str:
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


@router.get("/audit")
def audit(request: Request, number: str = "", outcome: str = "", policy: str = "", by: str = "",
          after: str = "", user: User = STAFF, conn: psycopg.Connection = Depends(db)):
    actions, agent_outcome = OUTCOMES.get(outcome, (DECISIONS, None))
    before_ts, before_id = None, None
    if "|" in after:
        try:
            ts, eid = after.split("|")
            before_ts, before_id = datetime.fromisoformat(ts), int(eid)
        except ValueError:
            pass
    params = dict(actions=actions, agent_outcome=agent_outcome,
                  policy=policy if policy.startswith("POL-") else None,
                  by=by if by in ("rules", "agent") else None,
                  number=int(number.strip().lstrip("#T-")) if number.strip().lstrip("#T-").isdigit() else None,
                  before_ts=before_ts, before_id=before_id, limit=PAGE + 1)
    found = rows(conn, q.AUDIT_LOG, **params)
    more = len(found) > PAGE
    found = found[:PAGE]
    nxt = f"{found[-1]['created_at'].isoformat()}|{found[-1]['event_id']}" if more else None
    filters = dict(number=number, outcome=outcome, policy=policy, by=by)
    return render(request, "manager/audit.html", events=found, next_cursor=nxt, filters=filters,
                  first_page=not after, codes=[r["code"] for r in rows(conn, q.ACTIVE_POLICIES)],
                  summary=one(conn, q.AUDIT_SUMMARY, since=clock.now() - timedelta(days=7)))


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
                  search_sql=q.POLICY_SEARCH_SQL, embed_model=embed_model())
