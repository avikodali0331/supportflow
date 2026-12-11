"""Manager actions on policies: save a new version, set which policy wins a conflict.

Both are data changes the rules engine picks up on its next decision; no code changes.
Old versions and old precedence rules stay in the database (inactive), so every past
decision still points at the exact version it used.

After a change, open tickets the change could affect are decided again, each in its own
transaction, with a `recheck` audit event naming the change.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime

import psycopg
from psycopg.types.json import Jsonb

from supportflow import clock
from supportflow.db import require_autocommit

from .service import InvalidState, NotFound, TicketResult, _require_role, _recheck_each

OPEN = ("escalated", "evidence_pending", "verification_pending")
POLICY_CLASSES = {"standard", "electronics", "perishable", "custom", "digital", "gift_card", "unknown"}
EVIDENCE_KINDS = {"damage_photo", "packaging_photo", "delivery_description"}
# What a manager can mark non-returnable. "standard" is every ordinary item, and "unknown" (no
# category) already goes to an agent under POL-06, so neither is offered.
LIST_CHOICES = {"non_returnable_classes": POLICY_CLASSES - {"standard", "unknown"},
                "required_evidence": EVIDENCE_KINDS}
# Settings the engine doesn't read as a number: a line can only be refunded once (POL-04), so an
# order can never take a second full refund whatever this says. Kept, but not editable.
FIXED_PARAMS = {"max_full_refunds"}
# The precedence scopes the engine consults. The others in the seed (damage, non_returnable,
# delivered_disputed) record rules the engine applies in code, so changing them would change nothing.
ENGINE_SCOPES = {"holiday_return", "electronics_return", "electronics_damage"}
MONTH_DAY = re.compile(r"^(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$")


@dataclass
class PolicyChange:
    description: str
    rechecked: list[TicketResult] = field(default_factory=list)


def validate_params(current: dict, new: dict) -> dict:
    """The new params must have the same keys and types as the current version, with sane values.
    Returns the cleaned params; raises ValueError with a message for the form."""
    if set(new) != set(current):
        raise ValueError("a new version must keep the same settings")
    clean = {}
    for key, old in current.items():
        value = new[key]
        if key in FIXED_PARAMS:
            if str(value) != str(old):
                raise ValueError(f"{key} can't be changed")
            clean[key] = old
            continue
        if isinstance(old, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be yes or no")
        elif isinstance(old, int):
            try:
                value = int(value)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a whole number") from None
            most = 365 if key.endswith("_days") else 100_000    # day counts; money and counts
            if not 1 <= value <= most:
                raise ValueError(f"{key} must be between 1 and {most:,}")
        elif isinstance(old, list):
            if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                raise ValueError(f"{key} must be a list")
            allowed = LIST_CHOICES.get(key)
            if allowed is not None and not set(value) <= allowed:
                raise ValueError(f"{key}: unknown value {sorted(set(value) - allowed)[0]}")
            value = sorted(set(value))
        elif isinstance(old, str):
            value = str(value).strip()
            if key.startswith("period_"):
                if value != "thanksgiving" and not MONTH_DAY.match(value):
                    raise ValueError(f"{key} must be 'thanksgiving' or MM-DD")
                if value != "thanksgiving":
                    date(2028, int(value[:2]), int(value[3:]))     # 02-30 raises ValueError
        clean[key] = value
    return clean


def save_policy_version(conn: psycopg.Connection, code: str, manager_user_id: int, *, body: str,
                        params: dict, now: datetime | None = None) -> PolicyChange:
    """Create version N+1 of a policy and make it the active one."""
    now = now or clock.now()
    require_autocommit(conn)
    body = (body or "").strip()
    if len(body) < 20:
        raise ValueError("the policy text is too short")
    with conn.transaction():
        _require_role(conn, manager_user_id, ("manager",), "only managers can change policies")
        row = conn.execute("SELECT policy_id FROM policies WHERE code = %s FOR UPDATE", (code,)).fetchone()
        if row is None:
            raise NotFound(f"policy {code} does not exist")
        policy_id = row[0]
        current = conn.execute("""SELECT policy_version_id, version, body, params FROM policy_versions
                                  WHERE policy_id = %s AND is_active""", (policy_id,)).fetchone()
        clean = validate_params(current[3], params)
        # The holiday extension (POL-08) can't end before the standard window (POL-01) does.
        if code in ("POL-01", "POL-08"):
            other = "POL-08" if code == "POL-01" else "POL-01"
            theirs = conn.execute("""SELECT (v.params->>'window_days')::int FROM policy_versions v
                                     JOIN policies p USING (policy_id) WHERE p.code = %s AND v.is_active""",
                                  (other,)).fetchone()
            if theirs and theirs[0] is not None:
                standard, holiday = (clean["window_days"], theirs[0]) if code == "POL-01" else (theirs[0], clean["window_days"])
                if holiday < standard:
                    raise ValueError(f"the holiday window ({holiday} days, POL-08) can't be shorter than the "
                                     f"standard window ({standard} days, POL-01)")
        if body == current[2] and clean == current[3]:
            raise InvalidState("nothing changed")
        conn.execute("UPDATE policy_versions SET is_active = false WHERE policy_version_id = %s", (current[0],))
        version = conn.execute("""
            INSERT INTO policy_versions (policy_id, version, body, params, is_active, created_by, created_at)
            VALUES (%s, %s, %s, %s, true, %s, %s) RETURNING version""",
            (policy_id, current[1] + 1, body, Jsonb(clean), manager_user_id, now)).fetchone()[0]
    change = PolicyChange(f"{code} version {version}")
    change.rechecked = recheck_open(conn, [code], f"policy_version:{code}:v{version}", manager_user_id, now)
    return change


def set_precedence(conn: psycopg.Connection, policy: str, over: str, scope: str, resolution: str,
                   manager_user_id: int, *, note: str | None = None, now: datetime | None = None) -> PolicyChange:
    """Replace the active rule between two policies in an existing scope.

    resolution 'prefer': `policy` governs over `over`. 'escalate': no winner; such cases go
    to an agent. Only scopes the engine already knows can be changed.
    """
    now = now or clock.now()
    require_autocommit(conn)
    if resolution not in ("prefer", "escalate"):
        raise ValueError("resolution must be prefer or escalate")
    if scope not in ENGINE_SCOPES:
        raise ValueError(f"the {scope} rule is fixed")
    with conn.transaction():
        _require_role(conn, manager_user_id, ("manager",), "only managers can change policies")
        ids = dict(conn.execute("SELECT code, policy_id FROM policies WHERE code = ANY(%s)",
                                ([policy, over],)).fetchall())
        if len(ids) != 2 or policy == over:
            raise NotFound("unknown policies")
        existing = conn.execute("""
            SELECT precedence_id, policy_id, resolution FROM policy_precedence
            WHERE is_active AND scope = %s AND least(policy_id, over_policy_id) = least(%s, %s)
              AND greatest(policy_id, over_policy_id) = greatest(%s, %s)
            FOR UPDATE""", (scope, ids[policy], ids[over], ids[policy], ids[over])).fetchone()
        if existing is None:
            raise NotFound(f"no rule between {policy} and {over} for {scope}")
        if existing[1] == ids[policy] and existing[2] == resolution:
            raise InvalidState("that rule is already in effect")
        conn.execute("UPDATE policy_precedence SET is_active = false WHERE precedence_id = %s", (existing[0],))
        conn.execute("""
            INSERT INTO policy_precedence (policy_id, over_policy_id, scope, resolution, note, is_active,
                                           created_by, created_at)
            VALUES (%s, %s, %s, %s, %s, true, %s, %s)""",
            (ids[policy], ids[over], scope, resolution, note, manager_user_id, now))
    what = f"{policy} over {over} ({scope})" if resolution == "prefer" else f"{policy} / {over} to agents ({scope})"
    change = PolicyChange(what)
    change.rechecked = recheck_open(conn, [policy, over], f"precedence:{policy}:{over}:{scope}:{resolution}",
                                    manager_user_id, now)
    return change


def recheck_open(conn: psycopg.Connection, codes: list[str], trigger: str, actor: int | None,
                 now: datetime) -> list[TicketResult]:
    """Decide again every open ticket whose latest engine decision cited one of `codes`."""
    due = [r[0] for r in conn.execute("""
        SELECT t.ticket_id FROM support_tickets t
        CROSS JOIN LATERAL (
            SELECT policy_codes FROM audit_events a
            WHERE a.ticket_id = t.ticket_id AND a.actor_user_id IS NULL AND a.rule_trace ? 'checks'
            ORDER BY a.event_id DESC LIMIT 1) last
        WHERE t.status = ANY(%s::ticket_status[]) AND last.policy_codes && %s
        ORDER BY t.ticket_id""", (list(OPEN), codes))]
    return _recheck_each(conn, due, OPEN, trigger, actor, now)
