"""Inputs and outputs of the rules engine.

Everything here is a frozen value: the engine reads facts and policies and returns a
decision, with no database, network or clock access. The decision service
(`supportflow/decisions`) loads the facts from PostgreSQL, calls `decide`, and writes the
ticket, ticket items, refund and audit event in one transaction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

Intent = Literal["order_status", "return", "damage", "lost_shipment", "disputed_delivery", "other"]
Remedy = Literal["refund", "replacement", "reshipment"]

# What each kind of request can be granted, the customer's default first. Questions get an answer.
REMEDIES: dict[str, tuple[str, ...]] = {
    "return": ("refund",), "damage": ("refund", "replacement"),
    "lost_shipment": ("refund", "reshipment"), "disputed_delivery": ("refund", "reshipment"),
    "order_status": (), "other": (),
}

# Reason codes the engine can emit. db/schema.sql's audit_known_reason_codes CHECK lists the
# same set; tests/test_rules.py fails if the two drift apart.
REASON_CODES = frozenset({
    "WITHIN_RETURN_WINDOW", "RETURN_WINDOW_EXPIRED", "SHIPMENT_WITHIN_CARRIER_WINDOW",
    "EVIDENCE_MISSING", "VERIFICATION_REQUIRED", "REFUND_LIMIT_EXCEEDED",
    "REPEAT_REQUEST_REVIEW", "POLICY_CONFLICT", "DELIVERY_DISPUTE", "MISSING_REQUIRED_DATA",
    "NON_RETURNABLE_CATEGORY", "PRIOR_DAMAGE_CLAIM", "UNAUTHORIZED_REQUESTER",
    "AUTO_APPROVAL_LIMIT", "STATUS_ONLY", "OUT_OF_SCOPE",
})


# --------------------------------------------------------------------------- facts


@dataclass(frozen=True)
class Line:
    line_no: int
    product_name: str
    price: Decimal            # item price; refunds never include freight (POL-04)
    freight: Decimal
    category: str | None      # English category name, None when Olist has none
    policy_class: str         # categories.policy_class; 'unknown' when the category is missing


@dataclass(frozen=True)
class Order:
    order_id: int
    customer_id: int
    status: str               # order_status enum
    purchased_at: datetime
    shipped_at: datetime | None
    delivered_at: datetime | None
    last_tracking_at: datetime | None
    estimated_delivery_date: date | None
    lines: tuple[Line, ...]

    def line(self, line_no: int) -> Line | None:
        return next((ln for ln in self.lines if ln.line_no == line_no), None)

    @property
    def items_total(self) -> Decimal:
        return sum((ln.price for ln in self.lines), Decimal("0"))


@dataclass(frozen=True)
class PriorTicket:
    """An earlier ticket on the same order (any status)."""
    ticket_id: int
    intent: str
    status: str
    outcome: str | None
    created_at: datetime
    refund_kind: str | None = None          # 'full' / 'partial' when a refund was approved
    refund_amount: Decimal | None = None
    refunded_lines: frozenset[int] = frozenset()
    decided_at: datetime | None = None


@dataclass(frozen=True)
class Verification:
    email_verified: bool
    phone_confirmed: bool


@dataclass(frozen=True)
class Request:
    intent: Intent
    requester_customer_id: int              # from the server session, never from the model
    line_nos: tuple[int, ...] = ()          # empty = every line of the order
    remedy: Remedy | None = None
    attested_unused: bool | None = None     # POL-01
    attested_packaging: bool | None = None
    evidence: frozenset[str] = frozenset()  # ticket_evidence kinds already uploaded
    # Set on a re-check of a ticket that was waiting for verification (POL-05).
    verification_requested_at: datetime | None = None


@dataclass(frozen=True)
class Facts:
    request: Request
    order: Order | None
    verification: Verification
    now: datetime                           # timezone-aware; from supportflow.clock
    prior_tickets: tuple[PriorTicket, ...] = ()


# --------------------------------------------------------------------------- policies


@dataclass(frozen=True)
class PolicyVersion:
    code: str
    version_id: int
    title: str
    params: dict[str, Any]


@dataclass(frozen=True)
class Precedence:
    policy: str
    over: str
    scope: str
    resolution: Literal["prefer", "escalate"]


@dataclass(frozen=True)
class PolicySet:
    """The active version of every policy plus the active precedence rules."""
    versions: dict[str, PolicyVersion]
    precedence: tuple[Precedence, ...]

    def params(self, code: str) -> dict[str, Any]:
        return self.versions[code].params

    def rule_for(self, a: str, b: str, scope: str) -> Precedence | None:
        """The active precedence rule between two policies in a scope, either direction."""
        return next((p for p in self.precedence
                     if p.scope == scope and {p.policy, p.over} == {a, b}), None)

    @classmethod
    def from_seed(cls, path: Path) -> PolicySet:
        """Version 1 of every policy, with the IDs supportflow/data/policies.py assigns."""
        seed = json.loads(path.read_text(encoding="utf-8"))
        versions = {p["code"]: PolicyVersion(p["code"], i, p["title"], p["params"])
                    for i, p in enumerate(seed["policies"], start=1)}
        precedence = tuple(Precedence(r["policy"], r["over"], r["scope"], r["resolution"])
                           for r in seed["precedence"])
        return cls(versions, precedence)


# --------------------------------------------------------------------------- decision

# What a check concluded. The engine combines them: any deny wins, then evidence_pending,
# then escalate, then verification_pending; a decision with none of those approves (or
# answers, for status questions).
Result = Literal["pass", "info", "deny", "evidence_pending", "escalate", "verification_pending",
                 "answer"]


@dataclass(frozen=True)
class Check:
    """One row of the decision trace."""
    rule: str                     # stable id, e.g. 'window'
    label: str                    # 'Damage claim window'
    policies: tuple[str, ...]     # policies this check applied, most specific first
    found: str                    # the value the check looked at, e.g. 'day 14 of 14'
    result: Result
    reason: str | None = None     # reason code, when the check produced one
    explanation: str | None = None  # one sentence for the customer, or None
    cited: bool = True            # list its policies on the decision

    def as_json(self) -> dict[str, Any]:
        return {"rule": self.rule, "label": self.label, "policies": list(self.policies),
                "found": self.found, "result": self.result, "reason": self.reason}


Outcome = Literal["approve", "deny", "answer", "escalate", "evidence_pending",
                  "verification_pending"]

# Outcome -> (support_tickets.status, support_tickets.outcome, audit_events.action)
STORAGE = {
    "approve": ("resolved", "approved", "auto_approve"),
    "deny": ("resolved", "denied", "auto_deny"),
    "answer": ("resolved", "answered", "auto_answer"),
    "escalate": ("escalated", None, "escalate"),
    "evidence_pending": ("evidence_pending", None, "evidence_requested"),
    "verification_pending": ("verification_pending", None, "verification_requested"),
}


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    governing_policy: str | None
    policies: tuple[str, ...]              # cited, governing first
    policy_version_ids: tuple[int, ...]    # same order as `policies`
    reason_codes: tuple[str, ...]
    checks: tuple[Check, ...]
    # Customer-facing reasons built only from the checks (never by the language model).
    # Approvals list every reason; other outcomes only what stopped them, deciding one first.
    explanations: tuple[str, ...] = ()
    remedy_granted: Remedy | None = None
    refund_kind: Literal["full", "partial"] | None = None
    refund_amount: Decimal | None = None
    line_amounts: dict[int, Decimal] = field(default_factory=dict)  # requested amount per line
    escalation_code: str | None = None
    respond_by: datetime | None = None     # evidence / verification deadline
    file_from: date | None = None          # POL-03: first day a lost-shipment claim can be filed

    @property
    def ticket_status(self) -> str:
        return STORAGE[self.outcome][0]

    @property
    def ticket_outcome(self) -> str | None:
        return STORAGE[self.outcome][1]

    @property
    def audit_action(self) -> str:
        return STORAGE[self.outcome][2]

    def rule_trace(self) -> dict[str, Any]:
        """The jsonb stored in audit_events.rule_trace."""
        return {"outcome": self.outcome, "governing_policy": self.governing_policy,
                "checks": [c.as_json() for c in self.checks],
                "refund_amount": str(self.refund_amount) if self.refund_amount is not None else None,
                "file_from": self.file_from.isoformat() if self.file_from else None}
