"""Rules engine tests.

Orders are built from the demo scenarios in supportflow/data/demo.py, with the same day
offsets, prices and categories the demo accounts get, so these tests check exactly what a
classmate will see on presentation day.
"""

from __future__ import annotations

import csv
import re
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from decimal import Decimal

import numpy as np
import pytest

from supportflow import config
from supportflow.clock import BUSINESS_ZONE
from supportflow.data import demo
from supportflow.rules import (REASON_CODES, Facts, Line, Order, PolicySet, PolicyVersion,
                               Precedence, PriorTicket, Request, Verification, decide)

NOW = datetime(2027, 1, 20, 14, 0, tzinfo=BUSINESS_ZONE)
TODAY = NOW.date()
OWNER, STRANGER = 1, 2
POLICIES = PolicySet.from_seed(config.SEED_DIR / "policies.json")
PHOTOS = frozenset({"damage_photo", "packaging_photo"})

with open(config.SEED_DIR / "categories.csv", encoding="utf-8") as fh:
    CATEGORIES = {row["name_source"]: (row["name_en"], row["policy_class"]) for row in csv.DictReader(fh)}
SCENARIOS = {s.code: s for s in demo.SCENARIOS}


def at(days_ago: int | None, hour: int) -> datetime | None:
    if days_ago is None:
        return None
    return datetime.combine(TODAY - timedelta(days=days_ago), time(hour), tzinfo=BUSINESS_ZONE)


def scenario_order(code: str, customer_id: int = OWNER, scenario: demo.Scenario | None = None) -> Order:
    """The order a demo account gets for `code`: Mariana's, or a class account's `scenario`."""
    s = scenario or SCENARIOS[code]
    purchased, shipped, delivered = s.purchased, s.shipped, s.delivered
    estimated = TODAY - timedelta(days=s.estimated)
    if code == "holiday_conflict":
        bought, arrived = demo.holiday_purchase_date(TODAY, s.delivered or demo.HOLIDAY_DAYS)
        purchased, shipped, delivered = (TODAY - bought).days, (TODAY - bought).days - 1, (TODAY - arrived).days
        estimated = arrived + timedelta(days=3)
    lines = []
    for no, ln in enumerate(s.lines, start=1):
        name_en, policy_class = CATEGORIES[ln.category]
        lines.append(Line(no, ln.product, Decimal(str(ln.price)), Decimal(str(ln.freight)),
                          name_en.replace("_", " "), policy_class))
    return Order(order_id=100_000 + list(SCENARIOS).index(code), customer_id=customer_id,
                 status=s.status, purchased_at=at(purchased, demo.PURCHASE_HOUR),
                 shipped_at=at(shipped, demo.SHIP_HOUR), delivered_at=at(delivered, demo.DELIVER_HOUR),
                 last_tracking_at=at(s.last_tracking, demo.TRACK_HOUR),
                 estimated_delivery_date=estimated, lines=tuple(lines))


def facts(code: str, intent: str, *, verified=(True, True), prior=(), now=NOW, order=None,
          requester=OWNER, scenario=None, **request) -> Facts:
    return Facts(request=Request(intent=intent, requester_customer_id=requester, **request),
                 order=order or scenario_order(code, scenario=scenario), verification=Verification(*verified),
                 now=now, prior_tickets=tuple(prior))


def returning(**kw) -> dict:
    return {"attested_unused": True, "attested_packaging": True, **kw}


def refunded(ticket_id: int, days_ago: int, kind: str, amount: str, lines: set[int]) -> PriorTicket:
    when = NOW - timedelta(days=days_ago)
    return PriorTicket(ticket_id, "return", "resolved", "approved", when, kind, Decimal(amount),
                       frozenset(lines), when)


# --------------------------------------------------------------------------- scenarios
# (scenario, facts kwargs, outcome, governing policy, first reason code)

CASES = [
    ("damage_electronics_day14", dict(intent="damage", evidence=PHOTOS, remedy="refund"),
     "approve", "POL-09", "WITHIN_RETURN_WINDOW"),
    ("damage_electronics_day14", dict(intent="damage", evidence=PHOTOS, remedy="replacement"),
     "approve", "POL-09", "WITHIN_RETURN_WINDOW"),
    ("lost_shipment", dict(intent="lost_shipment"), "approve", "POL-03", None),
    ("lost_shipment", dict(intent="lost_shipment", remedy="reshipment"), "approve", "POL-03", None),
    ("return_in_window", dict(intent="return", **returning()), "approve", "POL-01", "WITHIN_RETURN_WINDOW"),
    ("return_in_window", dict(intent="return"), "escalate", "POL-01", "MISSING_REQUIRED_DATA"),
    ("already_refunded", dict(intent="return", prior=[refunded(57140, 36, "full", "279.00", {1})],
                              **returning()), "deny", "POL-04", "REFUND_LIMIT_EXCEEDED"),
    ("return_expired", dict(intent="return", **returning()), "deny", "POL-01", "RETURN_WINDOW_EXPIRED"),
    ("disputed_delivery", dict(intent="disputed_delivery"), "evidence_pending", "POL-10", "EVIDENCE_MISSING"),
    ("disputed_delivery", dict(intent="disputed_delivery", evidence=frozenset({"delivery_description"})),
     "escalate", "POL-10", "DELIVERY_DISPUTE"),
    ("disputed_delivery", dict(intent="lost_shipment", evidence=frozenset({"delivery_description"})),
     "escalate", "POL-10", "DELIVERY_DISPUTE"),
    ("high_value", dict(intent="return", verified=(True, False), **returning()),
     "verification_pending", "POL-05", "VERIFICATION_REQUIRED"),
    ("high_value", dict(intent="return", verified=(True, True), **returning()),
     "approve", "POL-01", "WITHIN_RETURN_WINDOW"),
    ("high_value", dict(intent="return", verified=(True, False), **returning(
        verification_requested_at=NOW - timedelta(days=8))), "escalate", "POL-05", "VERIFICATION_REQUIRED"),
    ("holiday_conflict", dict(intent="return", **returning()), "escalate", "POL-08", "POLICY_CONFLICT"),
    ("non_returnable_perishable", dict(intent="return", **returning()), "deny", "POL-06",
     "NON_RETURNABLE_CATEGORY"),
    ("non_returnable_perishable", dict(intent="damage", evidence=PHOTOS), "approve", "POL-02",
     "WITHIN_RETURN_WINDOW"),
    ("damage_no_photos", dict(intent="damage", evidence=frozenset({"damage_photo"})),
     "evidence_pending", "POL-02", "EVIDENCE_MISSING"),
    ("damage_over_limit", dict(intent="damage", evidence=PHOTOS), "escalate", "POL-02", "AUTO_APPROVAL_LIMIT"),
    ("damage_over_limit", dict(intent="damage"), "evidence_pending", "POL-02", "EVIDENCE_MISSING"),
    ("partial_refund", dict(intent="return", line_nos=(2,), **returning()), "approve", "POL-01",
     "WITHIN_RETURN_WINDOW"),
    ("damage_late_standard", dict(intent="damage", evidence=PHOTOS), "deny", "POL-02", "RETURN_WINDOW_EXPIRED"),
    ("unknown_category", dict(intent="return", **returning()), "escalate", "POL-06", "MISSING_REQUIRED_DATA"),
    ("in_transit", dict(intent="order_status"), "answer", "POL-07", "STATUS_ONLY"),
    ("in_transit", dict(intent="lost_shipment"), "deny", "POL-03", "SHIPMENT_WITHIN_CARRIER_WINDOW"),
    ("in_transit", dict(intent="return", **returning()), "answer", "POL-07", "STATUS_ONLY"),
    ("missing_delivery_date", dict(intent="return", **returning()), "escalate", "POL-01", "MISSING_REQUIRED_DATA"),
    ("missing_delivery_date", dict(intent="order_status"), "answer", "POL-07", "STATUS_ONLY"),
    ("gift_card", dict(intent="return", **returning()), "deny", "POL-06", "NON_RETURNABLE_CATEGORY"),
    ("history_planner", dict(intent="return", requester=STRANGER, **returning()), "deny", "POL-05",
     "UNAUTHORIZED_REQUESTER"),
    ("history_planner", dict(intent="other"), "escalate", None, "OUT_OF_SCOPE"),
    ("history_planner", dict(intent="other", requester=STRANGER), "deny", "POL-05", "UNAUTHORIZED_REQUESTER"),
]


@pytest.mark.parametrize("code, kw, outcome, governing, reason", CASES,
                         ids=[f"{c[0]}-{c[1]['intent']}-{c[2]}" for c in CASES])
def test_scenario(code, kw, outcome, governing, reason):
    decision = decide(facts(code, **kw), POLICIES)
    assert decision.outcome == outcome, [c.as_json() for c in decision.checks]
    assert decision.governing_policy == governing
    assert (decision.reason_codes[0] if decision.reason_codes else None) == reason
    # Invariants every decision must satisfy before it can be stored.
    assert set(decision.reason_codes) <= REASON_CODES
    assert decision.policies[:1] == ((governing,) if governing else ())
    assert len(decision.policies) == len(set(decision.policies)) == len(decision.policy_version_ids)
    assert (decision.ticket_outcome is None) == (decision.ticket_status != "resolved")
    if decision.refund_amount is not None:
        assert decision.outcome == "approve" and decision.remedy_granted == "refund"
    if decision.outcome == "escalate":
        assert decision.escalation_code == decision.reason_codes[0]
    if decision.outcome != "approve":
        assert decision.remedy_granted is None and decision.refund_amount is None
    assert decision.explanations, "every outcome explains itself to the customer"


# --------------------------------------------------------------------------- class accounts
# The thirty class accounts get each scenario with other products and days (demo.VARIANTS).
# Every version must decide like Mariana's. Five seeds of thirty accounts cover every product
# in every pool and nearly every day in every range.

CLASS_VERSIONS = {s.code: [] for s in demo.SCENARIOS}
for seed in range(5):
    for account in demo.class_scenarios(np.random.default_rng(seed), len(demo.CLASS_CUSTOMERS)):
        for version in account:
            CLASS_VERSIONS[version.code].append(version)


@pytest.mark.parametrize("code, kw, outcome, governing, reason", CASES,
                         ids=[f"{c[0]}-{c[1]['intent']}-{c[2]}" for c in CASES])
def test_every_class_version_decides_like_marianas(code, kw, outcome, governing, reason):
    for version in CLASS_VERSIONS[code]:
        decision = decide(facts(code, scenario=version, **kw), POLICIES)
        got = (decision.outcome, decision.governing_policy,
               decision.reason_codes[0] if decision.reason_codes else None)
        assert got == (outcome, governing, reason), (version, [c.as_json() for c in decision.checks])


def test_class_accounts_cover_every_product_and_differ():
    used = {code: {v.lines for v in versions} for code, versions in CLASS_VERSIONS.items()}
    assert all(used[code] == set(pool) for code, pool in demo.VARIANTS.items())
    accounts = demo.class_scenarios(np.random.default_rng(0), len(demo.CLASS_CUSTOMERS))
    looks = {tuple((v.lines, v.delivered, v.estimated) for v in a) for a in accounts}
    assert len(looks) == len(accounts)                                   # no two accounts alike
    assert all(len({ln.product for v in a for ln in v.lines}) == sum(len(v.lines) for v in a)
               for a in accounts)                                        # no product twice in one account


def test_every_demo_product_has_one_category():
    lines = [ln for s in demo.SCENARIOS for ln in s.lines]
    lines += [ln for pool in demo.VARIANTS.values() for v in pool for ln in v]
    category = {}
    for ln in lines:
        assert category.setdefault(ln.product, ln.category) == ln.category, ln.product
        assert ln.category in CATEGORIES, ln.category


# --------------------------------------------------------------------------- mockup details


def test_mockup_trace_for_damaged_headphones():
    """The decision in Trace.html / Result.html, check for check."""
    d = decide(facts("damage_electronics_day14", "damage", evidence=PHOTOS, remedy="refund"), POLICIES)
    assert d.policies == ("POL-09", "POL-02", "POL-04")
    assert d.policy_version_ids == (9, 2, 4)
    assert (d.refund_kind, d.refund_amount, d.audit_action) == ("full", Decimal("389.90"), "auto_approve")
    found = {c.rule: (c.found, c.result) for c in d.checks}
    assert found["window"] == ("day 14 of 14", "pass")
    assert found["auto_limit"] == ("R$ 389.90 of R$ 500", "pass")
    assert found["prior_damage"] == ("0 on this order", "pass")
    assert found["verification"][1] == "info"
    assert d.explanations[0].startswith("The claim was made on day 14 after delivery.")
    assert any("Shipping (R$ 18.40) isn't included" in e for e in d.explanations)
    assert d.rule_trace()["checks"][0]["rule"] == "route"


def test_a_denial_doesnt_ask_for_photos_that_cant_change_it():
    # Late damage claim sent without photos: denied for the window; asking for photos would
    # suggest they could still help.
    d = decide(facts("damage_late_standard", "damage"), POLICIES)
    assert d.outcome == "deny" and d.reason_codes == ("RETURN_WINDOW_EXPIRED",)
    assert not any("photo" in e for e in d.explanations), d.explanations
    assert d.respond_by is None


def test_return_cites_window_category_and_refund_policies():
    d = decide(facts("return_in_window", "return", **returning()), POLICIES)
    assert d.policies == ("POL-01", "POL-06", "POL-04")
    assert d.refund_kind == "full" and d.refund_amount == Decimal("94.50")


@pytest.mark.parametrize("day, outcome", [(30, "approve"), (31, "deny")])
def test_standard_window_boundary(day, outcome):
    bought = datetime(2026, 11, 2, 10, tzinfo=BUSINESS_ZONE)    # before Thanksgiving: no POL-08
    order = replace(scenario_order("return_expired"), purchased_at=bought,
                    shipped_at=bought + timedelta(days=2), delivered_at=at(day, 17))
    assert decide(facts("return_expired", "return", order=order, **returning()), POLICIES).outcome == outcome


def test_electronics_return_uses_14_days():
    order = scenario_order("damage_electronics_day14")
    assert decide(facts("x", "return", order=order, **returning()), POLICIES).outcome == "approve"
    late = replace(order, delivered_at=at(15, 17))
    d = decide(facts("x", "return", order=late, **returning()), POLICIES)
    assert (d.outcome, d.governing_policy, d.policies[:2]) == ("deny", "POL-09", ("POL-09", "POL-01"))


def test_lost_shipment_too_early_gives_filing_date():
    """Audit.html: 10 days past the estimate on Jan 20 -> can file from Jan 25."""
    order = replace(scenario_order("lost_shipment"), estimated_delivery_date=TODAY - timedelta(days=10))
    d = decide(facts("x", "lost_shipment", order=order), POLICIES)
    assert d.outcome == "deny" and d.file_from == date(2027, 1, 25)
    assert "you can file from January 25" in d.explanations[0]


def test_in_transit_status_answer_and_early_claim():
    d = decide(facts("in_transit", "order_status"), POLICIES)
    assert "shipped on January 18" in d.explanations[0] and "January 25" in d.explanations[0]
    claim = decide(facts("in_transit", "lost_shipment"), POLICIES)
    assert claim.file_from == TODAY + timedelta(days=5 + 15)


def test_unauthorized_requester_learns_nothing_about_the_order():
    d = decide(facts("damage_electronics_day14", "damage", evidence=PHOTOS, requester=STRANGER), POLICIES)
    assert [c.rule for c in d.checks] == ["route", "owner"]
    assert "headphones" not in " ".join(d.explanations).lower()


def test_second_damage_claim_goes_to_an_agent():
    earlier = PriorTicket(58001, "damage", "evidence_pending", None, NOW - timedelta(days=1))
    d = decide(facts("damage_electronics_day14", "damage", evidence=PHOTOS, prior=[earlier]), POLICIES)
    assert d.outcome == "escalate" and "PRIOR_DAMAGE_CLAIM" in d.reason_codes


def test_partial_refunds_never_pay_a_line_twice():
    first = refunded(58300, 3, "partial", "55.00", {2})
    again = decide(facts("partial_refund", "return", line_nos=(2,), prior=[first], **returning()), POLICIES)
    assert (again.outcome, again.reason_codes[0]) == ("deny", "REFUND_LIMIT_EXCEEDED")
    other = decide(facts("partial_refund", "return", line_nos=(1,), prior=[first], **returning()), POLICIES)
    assert (other.outcome, other.reason_codes[0]) == ("escalate", "REPEAT_REQUEST_REVIEW")
    later = replace(first, created_at=NOW - timedelta(days=31), decided_at=NOW - timedelta(days=31))
    order = replace(scenario_order("partial_refund"), delivered_at=at(20, 17))
    ok = decide(facts("x", "return", order=order, line_nos=(1,), prior=[later], **returning()), POLICIES)
    assert (ok.outcome, ok.refund_kind, ok.refund_amount) == ("approve", "partial", Decimal("39.90"))


def test_verification_wait_sets_deadline():
    d = decide(facts("high_value", "return", verified=(False, True), **returning()), POLICIES)
    assert d.respond_by == NOW + timedelta(days=7)
    assert "verify your email" in d.explanations[0]


# --------------------------------------------------------------------------- holiday precedence


def with_holiday_rule(policy: str | None) -> PolicySet:
    rules = tuple(p for p in POLICIES.precedence if p.scope != "holiday_return")
    if policy:
        other = "POL-01" if policy == "POL-08" else "POL-08"
        rules += (Precedence(policy, other, "holiday_return", "prefer"),)
    return replace(POLICIES, precedence=rules)


@pytest.mark.parametrize("winner, outcome, governing", [
    (None, "escalate", "POL-08"),          # no rule at all is still a conflict
    ("POL-08", "approve", "POL-08"),
    ("POL-01", "deny", "POL-01"),
])
def test_manager_resolves_holiday_conflict(winner, outcome, governing):
    d = decide(facts("holiday_conflict", "return", **returning()), with_holiday_rule(winner))
    assert (d.outcome, d.governing_policy) == (outcome, governing)


@pytest.mark.parametrize("delivered, outcome", [(date(2026, 12, 21), "approve"),   # day 30
                                                (date(2026, 12, 6), "escalate"),   # day 45
                                                (date(2026, 12, 5), "deny")])      # day 46
def test_holiday_window_edges(delivered, outcome):
    bought = datetime(2026, 12, 1, 10, tzinfo=BUSINESS_ZONE)     # inside Thanksgiving-Dec 31
    order = replace(scenario_order("holiday_conflict"), purchased_at=bought,
                    shipped_at=bought + timedelta(days=1),
                    delivered_at=datetime.combine(delivered, time(17), tzinfo=BUSINESS_ZONE))
    assert decide(facts("x", "return", order=order, **returning()), POLICIES).outcome == outcome


def test_holiday_orders_follow_pol01s_window_when_a_manager_changes_it():
    """POL-08 extends POL-01: shortening POL-01 to 20 days moves day 25 of a holiday order
    from POL-01's window into the POL-01/POL-08 conflict."""
    v2 = PolicyVersion("POL-01", 11, "Standard return window", {"window_days": 20, "requires_attestation": True})
    policies = replace(POLICIES, versions={**POLICIES.versions, "POL-01": v2})
    bought = datetime(2026, 12, 1, 10, tzinfo=BUSINESS_ZONE)
    order = replace(scenario_order("holiday_conflict"), purchased_at=bought, shipped_at=bought + timedelta(days=1),
                    delivered_at=datetime.combine(date(2026, 12, 26), time(17), tzinfo=BUSINESS_ZONE))   # day 25
    d = decide(facts("x", "return", order=order, **returning()), policies)
    assert (d.outcome, d.escalation_code) == ("escalate", "POLICY_CONFLICT")
    assert decide(facts("x", "return", order=order, **returning()), POLICIES).outcome == "approve"


# --------------------------------------------------------------------------- policy versions


def test_new_policy_version_changes_the_decision():
    """A manager doubling the return window: day 53 becomes returnable, no code change."""
    v2 = PolicyVersion("POL-01", 11, "Standard return window", {"window_days": 60, "requires_attestation": True})
    policies = replace(POLICIES, versions={**POLICIES.versions, "POL-01": v2})
    d = decide(facts("return_expired", "return", **returning()), policies)
    assert d.outcome == "approve" and d.policy_version_ids[0] == 11


def test_engine_is_deterministic():
    f = facts("damage_over_limit", "damage", evidence=PHOTOS)
    assert decide(f, POLICIES) == decide(f, POLICIES)


def test_reason_codes_match_the_schema():
    sql = (config.DB_DIR / "schema.sql").read_text(encoding="utf-8")
    block = re.search(r"audit_known_reason_codes CHECK \(reason_codes <@ ARRAY\[(.*?)\]", sql, re.S)
    assert set(re.findall(r"'([A-Z_]+)'", block.group(1))) == REASON_CODES


def test_lost_shipment_on_order_without_items_goes_to_an_agent():
    """Found by the database during the full history build: Olist has 775 orders with no
    items, and a lost-shipment approval on one meant a R$ 0.00 refund."""
    order = replace(scenario_order("lost_shipment"), lines=())
    d = decide(facts("x", "lost_shipment", order=order), POLICIES)
    assert (d.outcome, d.escalation_code, d.refund_amount) == ("escalate", "MISSING_REQUIRED_DATA", None)


def with_params(code: str, **changes) -> PolicySet:
    """The seed policies with a manager's new version of `code`."""
    old = POLICIES.versions[code]
    return replace(POLICIES, versions={**POLICIES.versions, code: replace(old, version_id=old.version_id + 100,
                                                                            params={**old.params, **changes})})


def test_a_manager_can_mark_electronics_non_returnable():
    """The policy form offers electronics as a non-returnable class; the engine must name it, not crash."""
    blocked = [*POLICIES.params("POL-06")["non_returnable_classes"], "electronics"]
    d = decide(facts("damage_electronics_day14", "return", **returning()), with_params("POL-06", non_returnable_classes=blocked))
    assert (d.outcome, d.reason_codes[0]) == ("deny", "NON_RETURNABLE_CATEGORY")
    assert any("electronics" in e for e in d.explanations)


def test_the_photo_deadline_follows_pol05s_setting():
    d = decide(facts("damage_no_photos", "damage", evidence=frozenset({"damage_photo"})),
               with_params("POL-05", verification_deadline_days=3))
    assert d.outcome == "evidence_pending" and d.respond_by == NOW + timedelta(days=3)
