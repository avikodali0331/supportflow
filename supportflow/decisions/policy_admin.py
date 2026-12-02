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

from .service import InvalidState, NotAllowed, NotFound, TicketResult, _lock_ticket, _recheck, load_result

OPEN = ("escalated", "evidence_pending", "verification_pending")
POLICY_CLASSES = {"standard", "electronics", "perishable", "custom", "digital", "gift_card", "unknown"}
EVIDENCE_KINDS = {"damage_photo", "packaging_photo", "delivery_description"}
LIST_CHOICES = {"non_returnable_classes": POLICY_CLASSES, "required_evidence": EVIDENCE_KINDS}
MONTH_DAY = re.compile(r"^(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$")


@dataclass
class PolicyChange:
    code: str
    description: str
    policy_version_id: int | None = None
    version: int | None = None
    rechecked: list[TicketResult] = field(default_factory=list)


def _require_manager(conn, user_id: int) -> None:
    role = conn.execute("SELECT role::text FROM app_users WHERE user_id = %s", (user_id,)).fetchone()
    if role is None or role[0] != "manager":
        raise NotAllowed("only managers can change policies")


def validate_params(current: dict, new: dict) -> dict:
    """The new params must have the same keys and types as the current version, with sane values.
    Returns the cleaned params; raises ValueError with a message for the form."""
    if set(new) != set(current):
        raise ValueError("a new version must keep the same settings")
    clean = {}
    for key, old in current.items():
        value = new[key]
        if isinstance(old, bool):
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be yes or no")
        elif isinstance(old, int):
            try:
                value = int(value)
            except (TypeError, ValueError):
                raise ValueError(f"{key} must be a whole number") from None
            if value <= 0 or value > 100_000:
                raise ValueError(f"{key} must be between 1 and 100,000")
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
    if "window_days" in clean and "base_window_days" in clean and clean["window_days"] < clean["base_window_days"]:
        raise ValueError("the holiday window can't be shorter than the standard window")
    return clean


def save_policy_version(conn: psycopg.Connection, code: str, manager_user_id: int, *, body: str,
                        params: dict, now: datetime | None = None, recheck: bool = True) -> PolicyChange:
    """Create version N+1 of a policy and make it the active one."""
    now = now or clock.now()
    require_autocommit(conn)
    body = (body or "").strip()
    if len(body) < 20:
        raise ValueError("the policy text is too short")
    with conn.transaction():
        _require_manager(conn, manager_user_id)
        row = conn.execute("SELECT policy_id FROM policies WHERE code = %s FOR UPDATE", (code,)).fetchone()
        if row is None:
            raise NotFound(f"policy {code} does not exist")
        policy_id = row[0]
        current = conn.execute("""SELECT policy_version_id, version, body, params FROM policy_versions
                                  WHERE policy_id = %s AND is_active""", (policy_id,)).fetchone()
        clean = validate_params(current[3], params)
        if body == current[2] and clean == current[3]:
            raise InvalidState("nothing changed")
        conn.execute("UPDATE policy_versions SET is_active = false WHERE policy_version_id = %s", (current[0],))
        new_id, version = conn.execute("""
            INSERT INTO policy_versions (policy_id, version, body, params, is_active, created_by, created_at)
            VALUES (%s, %s, %s, %s, true, %s, %s) RETURNING policy_version_id, version""",
            (policy_id, current[1] + 1, body, Jsonb(clean), manager_user_id, now)).fetchone()
    change = PolicyChange(code, f"{code} version {version}", new_id, version)
    if recheck:
        change.rechecked = recheck_open(conn, [code], f"policy_version:{code}:v{version}", manager_user_id, now)
    return change


def set_precedence(conn: psycopg.Connection, policy: str, over: str, scope: str, resolution: str,
                   manager_user_id: int, *, note: str | None = None, now: datetime | None = None,
                   recheck: bool = True) -> PolicyChange:
    """Replace the active rule between two policies in an existing scope.

    resolution 'prefer': `policy` governs over `over`. 'escalate': no winner; such cases go
    to an agent. Only scopes the engine already knows can be changed.
    """
    now = now or clock.now()
    require_autocommit(conn)
    if resolution not in ("prefer", "escalate"):
        raise ValueError("resolution must be prefer or escalate")
    with conn.transaction():
        _require_manager(conn, manager_user_id)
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
    change = PolicyChange(policy, what)
    if recheck:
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
    results = []
    for ticket_id in due:
        with conn.transaction():
            ticket = _lock_ticket(conn, ticket_id)
            if ticket["status"] in OPEN:
                _recheck(conn, ticket, trigger, actor, now)
        results.append(load_result(conn, ticket_id))
    return results


def conflicts(conn: psycopg.Connection) -> list[dict]:
    """Active 'escalate' rules (unresolved conflicts) with the number of tickets waiting on each."""
    return [dict(policy=r[0], over=r[1], scope=r[2], note=r[3], waiting=r[4]) for r in conn.execute("""
        SELECT a.code, b.code, r.scope, r.note,
               (SELECT count(*) FROM support_tickets t
                WHERE t.status = 'escalated' AND t.escalation_code = 'POLICY_CONFLICT')
        FROM policy_precedence r JOIN policies a ON a.policy_id = r.policy_id
        JOIN policies b ON b.policy_id = r.over_policy_id
        WHERE r.is_active AND r.resolution = 'escalate' ORDER BY r.precedence_id""")]
