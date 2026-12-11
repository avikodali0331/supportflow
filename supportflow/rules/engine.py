"""The rules engine: POL-01 to POL-10 and their precedence, as plain Python.

`decide(facts, policies)` runs every check that applies to the request, records each one as
a row of the trace, and then combines them:

    any check that denies          -> deny          (the request breaks a policy)
    else any check missing evidence -> evidence_pending (nobody can decide without it)
    else any check that escalates   -> escalate      (a person must decide)
    else any check needing verification -> verification_pending
    else                            -> approve (or answer, for status questions)

Running every check, instead of stopping at the first failure, gives agents and managers
the full picture in the trace. The one exception is ownership (POL-05): a request on
someone else's order stops immediately, so the trace reveals nothing about that order.

All numbers come from the policy versions' params, so a manager editing a policy changes
behaviour without a code change. All dates are counted in the business time zone with the
delivery day as day 0.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal

from supportflow.clock import BUSINESS_ZONE
from supportflow.holidays import holiday_period

from .model import Check, Decision, Facts, Line, Order, PolicySet, PriorTicket

# Combination order: the first of these that any check produced decides the outcome.
PRIORITY = ("deny", "evidence_pending", "escalate", "verification_pending")
# When several checks deny, the reason that no change of circumstances could fix governs:
# an order already refunded in full stays refunded; a gift card stays non-returnable; a
# window could have been met by asking sooner.
DENY_RANK = {code: rank for rank, code in enumerate((
    "UNAUTHORIZED_REQUESTER", "REFUND_LIMIT_EXCEEDED", "NON_RETURNABLE_CATEGORY",
    "RETURN_WINDOW_EXPIRED", "SHIPMENT_WITHIN_CARRIER_WINDOW"))}
REFUND_INTENTS = {"return", "damage", "lost_shipment", "disputed_delivery"}
EVIDENCE_NAMES = {"damage_photo": "a photo of the damage",
                  "packaging_photo": "a photo of the outer packaging",
                  "delivery_description": "details of where you checked and a photo of the delivery area"}
CLASS_NAMES = {"perishable": "perishable goods", "custom": "personalized items",
               "digital": "digital products", "gift_card": "gift cards", "electronics": "electronics"}


# --------------------------------------------------------------------------- helpers


def money(value: Decimal) -> str:
    return f"R$ {value:,.2f}"


def limit(value: int | float) -> str:
    """Policy thresholds read as whole amounts: R$ 500, R$ 1,000."""
    return f"R$ {Decimal(str(value)):,.0f}"


def local_date(ts: datetime) -> date:
    return ts.astimezone(BUSINESS_ZONE).date() if ts.tzinfo else ts.date()


def long_date(day: date, today: date) -> str:
    return f"{day:%B} {day.day}" if day.year == today.year else f"{day:%B} {day.day}, {day.year}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def tracking_says_delivered(status: str, delivered_at: datetime | None) -> bool:
    return status == "delivered" or delivered_at is not None


def request_types(status: str, delivered_at: datetime | None) -> tuple[str, ...]:
    """The request types that can apply to an order in this state, for the request form.

    `decide` still accepts any type for any order and answers truthfully (a damage claim
    before delivery gets the POL-07 status answer); this only keeps the form from offering
    what can't apply. A missing package is one claim routed by tracking (see `decide`), so
    it is offered as "not delivered" before delivery and "delivered but not received" after."""
    if status in ("canceled", "unavailable"):
        return ("order_status",)
    if tracking_says_delivered(status, delivered_at):
        return ("damage", "return", "disputed_delivery", "order_status")
    return ("lost_shipment", "order_status")


# --------------------------------------------------------------------------- decide


def decide(facts: Facts, policies: PolicySet) -> Decision:
    return _Evaluation(facts, policies).run()


class _Evaluation:
    def __init__(self, facts: Facts, policies: PolicySet):
        self.facts = facts
        self.req = facts.request
        self.order: Order | None = facts.order
        self.pol = policies
        self.now = facts.now
        self.today = local_date(facts.now)
        self.checks: list[Check] = []
        self.primary: Check | None = None      # governs an approval
        self.respond_by: datetime | None = None
        self.file_from: date | None = None
        self.remedy = self.req.remedy
        self.lines: tuple[Line, ...] = ()

    def add(self, check: Check, primary: bool = False) -> Check:
        self.checks.append(check)
        if primary:
            self.primary = check
        return check

    # ------------------------------------------------------------------ flow

    def run(self) -> Decision:
        intent = self.req.intent
        self.add(Check("route", "Route by request type", (), f"intent = {intent}", "info",
                       cited=False))
        if intent == "other":
            if self.order is not None and not self.check_owner():    # never link someone else's order
                return self.finish()
            self.add(Check("scope", "Request type", (), "not a status, return, damage or delivery "
                           "request", "escalate", "OUT_OF_SCOPE",
                           "This request isn't one the assistant can decide, so an agent will "
                           "handle it.", cited=False))
            return self.finish()
        if self.order is None:
            self.add(Check("order", "Order identified", (), "no order on the request", "escalate",
                           "MISSING_REQUIRED_DATA",
                           "We couldn't tell which order this is about, so an agent will follow up.",
                           cited=False))
            return self.finish()
        if not self.check_owner():
            return self.finish()
        self.lines = self.requested_lines()

        if intent == "order_status":
            self.status_answer()
        elif intent in ("lost_shipment", "disputed_delivery"):
            if self.tracking_says_delivered():
                self.disputed_delivery(rerouted=intent == "lost_shipment")
            else:
                self.lost_shipment(rerouted=intent == "disputed_delivery")
        elif self.delivery_date_known():
            if not self.lines:
                self.add(Check("items", "Order has items", (), "0 items on the order", "escalate",
                               "MISSING_REQUIRED_DATA",
                               "This order has no items on record, so an agent will check it.",
                               cited=False))
            elif intent == "return":
                self.remedy = "refund"
                self.return_checks()
            else:
                self.remedy = self.remedy or "refund"
                self.damage_checks()
        answered = any(c.result == "answer" for c in self.checks)
        if self.remedy == "refund" and self.lines and intent in REFUND_INTENTS and not answered:
            self.refund_checks()
        return self.finish()

    # ------------------------------------------------------------------ shared steps

    def check_owner(self) -> bool:
        owner = self.order.customer_id == self.req.requester_customer_id
        self.add(Check("owner", "Requester owns the order", ("POL-05",),
                       "same customer" if owner else "different customer",
                       "pass" if owner else "deny", None if owner else "UNAUTHORIZED_REQUESTER",
                       None if owner else "This order belongs to a different account, so we "
                       "can't share its details or act on it (POL-05).", cited=not owner))
        return owner

    def requested_lines(self) -> tuple[Line, ...]:
        if not self.req.line_nos:
            return self.order.lines
        lines = []
        for no in self.req.line_nos:
            line = self.order.line(no)
            if line is None:
                raise ValueError(f"order {self.order.order_id} has no line {no}")
            lines.append(line)
        return tuple(lines)

    def tracking_says_delivered(self) -> bool:
        return tracking_says_delivered(self.order.status, self.order.delivered_at)

    def delivery_date_known(self) -> bool:
        """Returns and damage claims count days from delivery. Without a date, stop here."""
        order, policy = self.order, "POL-01" if self.req.intent == "return" else "POL-02"
        if order.delivered_at is not None:
            return True
        if order.status == "delivered":
            self.add(Check("delivery_date", "Delivery date recorded", (policy,),
                           "status delivered, no delivery date", "escalate", "MISSING_REQUIRED_DATA",
                           "The order shows as delivered but has no delivery date, so we can't "
                           f"count the days since delivery. An agent will check it ({policy})."))
        else:
            self.add(Check("delivery_date", "Order delivered", ("POL-07",),
                           f"status {order.status}", "answer", "STATUS_ONLY",
                           f"{self.status_sentence()} A {'return' if self.req.intent == 'return' else 'damage claim'} "
                           "can be requested once the order is delivered (POL-07)."))
        return False

    def day(self) -> int:
        return (self.today - local_date(self.order.delivered_at)).days

    def classes(self) -> set[str]:
        return {ln.policy_class for ln in self.lines}

    def names(self, lines) -> str:
        names = [ln.product_name for ln in lines]
        return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]

    # ------------------------------------------------------------------ POL-07

    def status_sentence(self) -> str:
        o, today = self.order, self.today
        if o.status in ("canceled", "unavailable"):
            return f"This order was {'canceled' if o.status == 'canceled' else 'marked unavailable'}."
        if o.delivered_at:
            return f"This order was delivered on {long_date(local_date(o.delivered_at), today)}."
        parts = []
        if o.status == "delivered":   # delivered with no recorded date (POL-07: say what's unknown)
            parts.append("This order is marked delivered, but the delivery date isn't recorded")
        elif o.shipped_at:
            parts.append(f"This order was shipped on {long_date(local_date(o.shipped_at), today)}")
            if o.last_tracking_at:
                parts.append(f"the last tracking update was on "
                             f"{long_date(local_date(o.last_tracking_at), today)}")
            else:
                parts.append("there are no tracking updates since then")
        else:
            stage = {"created": "the order is received", "approved": "payment is approved",
                     "invoiced": "it's invoiced and waiting to ship",
                     "processing": "it's being packed"}.get(o.status, f"status {o.status}")
            parts.append(f"This order hasn't shipped yet: {stage}")
        if o.estimated_delivery_date and o.status != "delivered":
            est = o.estimated_delivery_date
            verb = "is" if est >= today else "was"
            parts.append(f"the estimated delivery date {verb} {long_date(est, today)}")
        return "; ".join(parts) + "."

    def status_answer(self) -> None:
        o = self.order
        known = [f"status {o.status}"]
        if o.status == "delivered" and o.delivered_at is None:
            known.append("delivery date missing")
        elif o.shipped_at and not o.delivered_at and not o.last_tracking_at:
            known.append("no tracking since shipment")
        self.add(Check("status", "Answer from order and tracking records", ("POL-07",),
                       ", ".join(known), "answer", "STATUS_ONLY",
                       f"{self.status_sentence()} Answering a status question doesn't change "
                       "the order or issue a refund (POL-07)."), primary=True)

    # ------------------------------------------------------------------ POL-01/06/08/09

    def category_for_return(self) -> bool:
        """POL-06: returns need a known, returnable category. Returns False when it fails."""
        non_returnable = set(self.pol.params("POL-06")["non_returnable_classes"])
        unknown = [ln for ln in self.lines if ln.policy_class == "unknown"]
        blocked = [ln for ln in self.lines if ln.policy_class in non_returnable]
        if unknown:
            self.add(Check("category", "Category rules", ("POL-06",),
                           f"{self.names(unknown)}: category missing or ambiguous", "escalate",
                           "MISSING_REQUIRED_DATA",
                           f"We can't confirm whether {self.names(unknown)} can be returned, so an "
                           "agent will check rather than guess (POL-06)."))
            return False
        if blocked:
            kinds = sorted({CLASS_NAMES.get(ln.policy_class, ln.policy_class) for ln in blocked})
            one = len(blocked) == 1
            self.add(Check("category", "Category rules", ("POL-06", "POL-01"),
                           f"{self.names(blocked)}: {', '.join(kinds)}", "deny",
                           "NON_RETURNABLE_CATEGORY",
                           f"{self.names(blocked)} {'is' if one else 'are'} in a non-returnable "
                           f"category ({' and '.join(kinds)}). These items can only be refunded "
                           "if they arrive damaged (POL-06)."))
            return False
        categories = sorted({ln.category or "uncategorized" for ln in self.lines})
        self.add(Check("category", "Category rules", ("POL-06",),
                       f"{', '.join(categories)}: returnable", "pass",
                       explanation=f"The {' and '.join(categories)} "
                       f"categor{'y is' if len(categories) == 1 else 'ies are'} not on the "
                       "non-returnable list (POL-06)."))
        return True

    def return_checks(self) -> None:
        self.category_for_return()
        day = self.day()
        if "electronics" in self.classes() and self.prefers("POL-09", "POL-01", "electronics_return"):
            window = self.pol.params("POL-09")["return_window_days"]
            self.window_check(day, window, ("POL-09", "POL-01"), "Return window",
                              f"Electronics can be returned up to day {window} after delivery "
                              "(POL-09, which replaces the 30-day window in POL-01 for electronics).")
        elif self.holiday_order():
            self.holiday_window(day)
        else:
            window = self.pol.params("POL-01")["window_days"]
            self.window_check(day, window, ("POL-01",), "Return window",
                              f"Unused items can be returned up to day {window} after delivery (POL-01).")

        if self.pol.params("POL-01").get("requires_attestation", True):
            ok = self.req.attested_unused is True and self.req.attested_packaging is True
            self.add(Check("attestation", "Customer confirmed unused, original packaging",
                           ("POL-01",), "confirmed" if ok else "not confirmed",
                           "pass" if ok else "escalate", None if ok else "MISSING_REQUIRED_DATA",
                           "You confirmed the item is unused and in its original packaging (POL-01)."
                           if ok else "You didn't confirm the item is unused and in its original "
                           "packaging, so an agent will review the return (POL-01)."))

    def window_check(self, day: int, window: int, policies: tuple[str, ...], label: str,
                     rule_text: str) -> None:
        inside = day <= window
        delivered = long_date(local_date(self.order.delivered_at), self.today)
        self.add(Check("window", label, policies, f"day {day} of {window}",
                       "pass" if inside else "deny",
                       "WITHIN_RETURN_WINDOW" if inside else "RETURN_WINDOW_EXPIRED",
                       f"You asked on day {day} after delivery ({delivered}). {rule_text}"),
                 primary=True)

    def holiday_order(self) -> bool:
        if "POL-08" not in self.pol.versions:
            return False
        bought = local_date(self.order.purchased_at)
        start, end = holiday_period(self.pol.params("POL-08"), bought.year)
        return start <= bought <= end

    def holiday_window(self, day: int) -> None:
        # POL-08 extends POL-01's window, so the standard window is POL-01's own setting.
        base, extended = self.pol.params("POL-01")["window_days"], self.pol.params("POL-08")["window_days"]
        bought = long_date(local_date(self.order.purchased_at), self.today)
        found = f"holiday order (bought {bought}), day {day}"
        if day <= base:
            self.window_check(day, base, ("POL-01",), "Return window (holiday order)",
                              f"Unused items can be returned up to day {base} after delivery (POL-01).")
            return
        if day > extended:
            self.add(Check("window", "Holiday return window", ("POL-08", "POL-01"),
                           f"{found} of {extended}", "deny", "RETURN_WINDOW_EXPIRED",
                           f"You asked on day {day} after delivery. Even with the holiday "
                           f"extension, returns close on day {extended} (POL-08)."), primary=True)
            return
        rule = self.pol.rule_for("POL-08", "POL-01", "holiday_return")
        if rule is None or rule.resolution == "escalate":
            self.add(Check("window", "Holiday return window", ("POL-08", "POL-01"),
                           f"{found}: POL-01 allows {base}, POL-08 allows {extended}", "escalate",
                           "POLICY_CONFLICT",
                           f"You asked on day {day} after delivery of a holiday-season order. "
                           f"The standard window ends on day {base} (POL-01) and the holiday "
                           f"extension on day {extended} (POL-08); until the store decides which "
                           "applies, an agent reviews these returns."), primary=True)
        elif rule.policy == "POL-08":
            self.add(Check("window", "Holiday return window", ("POL-08", "POL-01"),
                           f"{found} of {extended}", "pass", "WITHIN_RETURN_WINDOW",
                           f"You asked on day {day} after delivery. Orders placed from Thanksgiving "
                           f"through December 31 can be returned up to day {extended} (POL-08)."),
                     primary=True)
        else:
            self.add(Check("window", "Holiday return window", ("POL-01", "POL-08"),
                           f"{found} of {base}", "deny", "RETURN_WINDOW_EXPIRED",
                           f"You asked on day {day} after delivery. The standard {base}-day "
                           "window applies to holiday orders too (POL-01 takes priority over "
                           "POL-08)."), primary=True)

    def prefers(self, policy: str, over: str, scope: str) -> bool:
        rule = self.pol.rule_for(policy, over, scope)
        return rule is not None and rule.resolution == "prefer" and rule.policy == policy

    # ------------------------------------------------------------------ POL-02/09

    def damage_checks(self) -> None:
        p2 = self.pol.params("POL-02")
        electronics = "electronics" in self.classes() and \
            self.prefers("POL-09", "POL-02", "electronics_damage")
        non_returnable = set(self.pol.params("POL-06")["non_returnable_classes"]) & self.classes()
        if electronics:
            self.add(Check("category", "Category rules", ("POL-09",), "electronics: POL-09 applies",
                           "info", cited=False))
        elif non_returnable:
            self.add(Check("category", "Category rules", ("POL-06",),
                           f"{', '.join(sorted(non_returnable))}: damage claims still allowed", "info",
                           explanation="Items that can't be returned can still be claimed when they "
                           "arrive damaged (POL-06)."))

        day = self.day()
        if electronics:
            window = self.pol.params("POL-09")["damage_window_days"]
            policies, text = ("POL-09", "POL-02"), (
                f"Damage claims on electronics are accepted up to day {window} (POL-09, which "
                f"takes priority over the general {p2['window_days']}-day limit in POL-02).")
        else:
            window = p2["window_days"]
            policies, text = ("POL-02",), f"Damage claims are accepted up to day {window} after delivery (POL-02)."
        inside = day <= window
        if not inside and not electronics:
            # POL-02 over POL-01: the 30-day return window doesn't rescue a late damage claim.
            policies = ("POL-02", "POL-01")
            text += " A late damage claim isn't treated as an ordinary return."
        self.add(Check("window", "Damage claim window", policies, f"day {day} of {window}",
                       "pass" if inside else "deny",
                       "WITHIN_RETURN_WINDOW" if inside else "RETURN_WINDOW_EXPIRED",
                       f"The claim was made on day {day} after delivery. {text}"), primary=True)

        self.evidence_check("POL-02", p2["required_evidence"], "Photo evidence",
                            "You sent photos of the damaged item and the outer packaging (POL-02).")

        earlier = [t for t in self.facts.prior_tickets if t.intent == "damage"]
        self.add(Check("prior_damage", "No earlier damage claim", ("POL-02",),
                       f"{len(earlier)} on this order", "escalate" if earlier else "pass",
                       "PRIOR_DAMAGE_CLAIM" if earlier else None,
                       "This order already has a damage claim, so an agent will review this one "
                       "(POL-02)." if earlier else None))

        value = sum((ln.price for ln in self.lines), Decimal("0"))
        cap = p2["auto_approve_limit"]
        within = value <= Decimal(str(cap))
        self.add(Check("auto_limit", "Automatic approval limit", ("POL-02",),
                       f"{money(value)} of {limit(cap)}", "pass" if within else "escalate",
                       None if within else "AUTO_APPROVAL_LIMIT",
                       f"{money(value)} is within the {limit(cap)} limit for automatic approval "
                       "(POL-02)." if within else f"Damage claims over {limit(cap)} are reviewed by "
                       f"an agent; this one is {money(value)} (POL-02)."))

    def evidence_check(self, policy: str, required: list[str], label: str, ok_text: str) -> None:
        missing = [kind for kind in required if kind not in self.req.evidence]
        if missing:
            # POL-02 gives no deadline for photos; the engine uses POL-05's verification deadline.
            days = self.pol.params("POL-05")["verification_deadline_days"]
            self.respond_by = self.respond_by or self.now + timedelta(days=days)
            need = " and ".join(EVIDENCE_NAMES.get(k, k) for k in missing)
            self.add(Check("evidence", label, (policy,), f"missing: {', '.join(missing)}",
                           "evidence_pending", "EVIDENCE_MISSING",
                           f"We need {need} before the request can be decided ({policy})."))
        else:
            self.add(Check("evidence", label, (policy,), f"{len(required)} of {len(required)} provided",
                           "pass", explanation=ok_text))

    # ------------------------------------------------------------------ POL-03/10

    def lost_shipment(self, rerouted: bool) -> None:
        o = self.order
        if rerouted:
            self.add(Check("dispute_route", "Tracking shows delivered?", ("POL-03",),
                           "not delivered: treated as a lost-shipment claim", "info", cited=False))
        if o.status in ("canceled", "unavailable"):
            self.add(Check("status", "Order shipped", ("POL-07",), f"status {o.status}", "answer",
                           "STATUS_ONLY", f"{self.status_sentence()} There is no shipment to "
                           "report lost (POL-07)."), primary=True)
            return
        if o.estimated_delivery_date is None:
            self.add(Check("lost_threshold", "Lost-shipment threshold", ("POL-03",),
                           "no estimated delivery date", "escalate", "MISSING_REQUIRED_DATA",
                           "This order has no estimated delivery date, so an agent will check "
                           "the shipment (POL-03)."), primary=True)
            return
        if not self.lines:   # Olist has orders with no items: nothing to refund or reship
            self.add(Check("items", "Order has items", (), "0 items on the order", "escalate",
                           "MISSING_REQUIRED_DATA",
                           "This order has no items on record, so an agent will check it.",
                           cited=False))
        self.remedy = self.remedy if self.remedy in ("refund", "reshipment") else "refund"
        after = self.pol.params("POL-03")["lost_after_days"]
        est = o.estimated_delivery_date
        late = (self.today - est).days
        lost_from = est + timedelta(days=after)
        est_text = long_date(est, self.today)
        if self.today >= lost_from:
            self.add(Check("lost_threshold", "Lost-shipment threshold", ("POL-03",),
                           f"{late} days past the estimate, threshold {after}", "pass",
                           explanation=f"There's no delivery {plural(late, 'day')} after the estimated date of "
                           f"{est_text}, so the shipment counts as lost (POL-03)."), primary=True)
        else:
            self.file_from = lost_from
            found = f"{late} days past the estimate, threshold {after}" if late >= 0 else \
                f"{-late} days before the estimate"
            where = f"Your order is {plural(late, 'day')} past its estimated delivery date of " \
                f"{est_text}" if late > 0 else f"Your order's estimated delivery date is {est_text}"
            self.add(Check("lost_threshold", "Lost-shipment threshold", ("POL-03",), found, "deny",
                           "SHIPMENT_WITHIN_CARRIER_WINDOW",
                           f"{where}. A shipment counts as lost {after} days after "
                           f"the estimate, so you can file from {long_date(lost_from, self.today)} "
                           "(POL-03)."), primary=True)

    def disputed_delivery(self, rerouted: bool) -> None:
        self.remedy = None   # POL-10: never refunded automatically
        o = self.order
        when = long_date(local_date(o.delivered_at), self.today) if o.delivered_at else "an unrecorded date"
        self.add(Check("dispute_route", "Tracking shows delivered", ("POL-10", "POL-03") if rerouted
                       else ("POL-10",), f"delivered on {when}", "info",
                       explanation=(f"Tracking shows this order delivered on {when}, so a missing "
                                    "package is handled as a disputed delivery, not a lost "
                                    "shipment (POL-10).") if rerouted else None), primary=True)
        required = self.pol.params("POL-10").get("required_evidence", [])
        missing = [k for k in required if k not in self.req.evidence]
        if missing:
            self.evidence_check("POL-10", required, "Supporting details", "")
        else:
            self.add(Check("dispute", "Send disputed delivery to an agent", ("POL-10",),
                           "details provided", "escalate", "DELIVERY_DISPUTE",
                           "An agent will review the delivery with the carrier. No refund is "
                           "issued automatically and the delivery status isn't changed unless "
                           "the agent decides to (POL-10)."))

    # ------------------------------------------------------------------ POL-04/05

    def refund_checks(self) -> None:
        p4 = self.pol.params("POL-04")
        amount = sum((ln.price for ln in self.lines), Decimal("0"))
        refunds = [t for t in self.facts.prior_tickets if t.refund_kind]
        refunded_lines = set().union(*(t.refunded_lines for t in refunds)) if refunds else set()
        refunded_total = sum((t.refund_amount or Decimal("0") for t in refunds), Decimal("0"))
        full_before = next((t for t in refunds if t.refund_kind == "full"), None)
        again = [ln for ln in self.lines if ln.line_no in refunded_lines]
        is_full = {ln.line_no for ln in self.lines} == {ln.line_no for ln in self.order.lines}
        items_total = self.order.items_total

        if full_before:
            when = long_date(local_date(full_before.decided_at or full_before.created_at), self.today)
            self.add(Check("refund_cap", "One full refund per order", ("POL-04",),
                           f"full refund already issued (T-{full_before.ticket_id})", "deny",
                           "REFUND_LIMIT_EXCEEDED",
                           f"This order was already refunded in full on {when}. An order can "
                           "receive at most one full refund (POL-04)."))
        elif again:
            self.add(Check("refund_cap", "Refund cap", ("POL-04",),
                           f"already refunded: {self.names(again)}", "deny", "REFUND_LIMIT_EXCEEDED",
                           f"{self.names(again)} {'was' if len(again) == 1 else 'were'} already "
                           "refunded on this order (POL-04)."))
        elif refunded_total + amount > items_total:
            self.add(Check("refund_cap", "Refund cap", ("POL-04",),
                           f"{money(refunded_total + amount)} of {money(items_total)}", "deny",
                           "REFUND_LIMIT_EXCEEDED",
                           "This refund would take the order's total refunds above the price of "
                           "its items (POL-04)."))
        else:
            if is_full:
                text = (f"This is the first refund on the order, for the full item price of "
                        f"{money(amount)} (POL-04).")
            else:
                text = (f"This refund covers {self.names(self.lines)} ({money(amount)}), "
                        f"{len(self.lines)} of {len(self.order.lines)} items on the order; total "
                        f"refunds stay within the item prices (POL-04).")
            self.add(Check("refund_cap", "Refund cap, one full refund", ("POL-04",),
                           f"{money(refunded_total + amount)} of {money(items_total)}, "
                           f"{plural(len(refunds), 'refund')} before", "pass", explanation=text))

        freight = sum((ln.freight for ln in self.lines), Decimal("0"))
        if freight > 0:
            self.add(Check("freight", "Shipping excluded", ("POL-04",), f"freight {money(freight)}",
                           "info", explanation=f"Shipping ({money(freight)}) isn't included. "
                           "Refunds cover the item price only (POL-04).", cited=False))

        window = timedelta(days=p4["repeat_review_days"])
        recent = [t for t in self.facts.prior_tickets
                  if t.intent in REFUND_INTENTS and self.now - t.created_at <= window]
        if recent and not full_before:
            self.add(Check("repeat", "Repeat request review", ("POL-04",),
                           f"earlier request T-{recent[-1].ticket_id} within "
                           f"{p4['repeat_review_days']} days", "escalate", "REPEAT_REQUEST_REVIEW",
                           f"This order had another refund request in the last "
                           f"{p4['repeat_review_days']} days, so an agent will review this one "
                           "(POL-04)."))

        self.verification_check(amount)

    def verification_check(self, amount: Decimal) -> None:
        p5 = self.pol.params("POL-05")
        threshold = Decimal(str(p5["high_value_threshold"]))
        if amount <= threshold:
            self.add(Check("verification", "Extra verification", ("POL-05",),
                           f"{money(amount)}, under {limit(p5['high_value_threshold'])}", "info",
                           cited=False))
            return
        v = self.facts.verification
        missing = [name for name, ok in (("email", v.email_verified), ("phone", v.phone_confirmed))
                   if not ok]
        above = f"refunds over {limit(p5['high_value_threshold'])}"
        if not missing:
            self.add(Check("verification", "Extra verification", ("POL-05",),
                           "email and phone verified", "pass",
                           explanation=f"Your email and phone are verified, as required for {above} "
                           "(POL-05)."))
            return
        days = p5["verification_deadline_days"]
        asked = self.req.verification_requested_at
        need = " and ".join({"email": "verify your email", "phone": "confirm your phone number"}[m]
                            for m in missing)
        if asked is not None and self.now >= asked + timedelta(days=days):
            self.add(Check("verification", "Extra verification", ("POL-05",),
                           f"{' and '.join(missing)} not verified after {days} days", "escalate",
                           "VERIFICATION_REQUIRED",
                           f"Verification wasn't completed within {days} days, so an agent will "
                           "review the refund (POL-05)."))
        else:
            self.respond_by = (asked or self.now) + timedelta(days=days)
            self.add(Check("verification", "Extra verification", ("POL-05",),
                           f"{' and '.join(missing)} not verified", "verification_pending",
                           "VERIFICATION_REQUIRED",
                           f"For {above}, please {need} within {days} days. We'll re-check the "
                           "request as soon as you do (POL-05)."))

    # ------------------------------------------------------------------ combine

    def finish(self) -> Decision:
        outcome, decider = "approve", None
        for level in PRIORITY:
            matches = [c for c in self.checks if c.result == level]
            if matches:
                outcome = level
                # Several denials: the most definitive reason governs (see DENY_RANK).
                decider = min(matches, key=lambda c: DENY_RANK.get(c.reason, len(DENY_RANK))) \
                    if level == "deny" else matches[0]
                break
        if decider is None and any(c.result == "answer" for c in self.checks):
            outcome = "answer"
            decider = next(c for c in self.checks if c.result == "answer")
        governing_check = decider or self.primary
        governing = governing_check.policies[0] if governing_check and governing_check.policies else None

        # An approval or answer rests on every check, so it cites and explains all of them. Any
        # other outcome cites and explains only the checks that stopped it, governing one first
        # (a denial for a refunded order shouldn't also say the photos were fine). A denial is
        # final, so it leaves out what would only matter if it weren't: missing photos, a review.
        if outcome in ("approve", "answer"):
            relevant = [c for c in self.checks if c.cited or c is governing_check]
            # The rule that decided it reads first; the shipping note isn't a reason, so it goes last.
            explained = sorted((c for c in self.checks if c.explanation),
                               key=lambda c: (c is not governing_check, c.rule == "freight"))
        else:
            blocking = [c for c in self.checks if c.result == "deny" or (c.result in PRIORITY and outcome != "deny")]
            relevant = explained = [decider] + [c for c in blocking if c is not decider]
        cited: list[str] = list(governing_check.policies) if governing_check else []
        for c in relevant:
            cited.extend(p for p in c.policies if p not in cited)
        reasons: list[str] = []
        for c in ([decider] if decider else []) + relevant:
            if c.reason and c.reason not in reasons:
                reasons.append(c.reason)

        amount = sum((ln.price for ln in self.lines), Decimal("0"))
        if outcome == "approve" and self.remedy == "refund" and amount <= 0:
            raise AssertionError("the engine must never approve a refund of R$ 0")  # caught by tests
        approved = outcome == "approve"
        refund = approved and self.remedy == "refund"
        is_full = {ln.line_no for ln in self.lines} == {ln.line_no for ln in self.order.lines} \
            if self.order else False
        return Decision(
            outcome=outcome,
            governing_policy=governing,
            policies=tuple(cited),
            policy_version_ids=tuple(self.pol.versions[p].version_id for p in cited),
            reason_codes=tuple(reasons),
            checks=tuple(self.checks),
            remedy_granted=self.remedy if approved else None,
            refund_kind=("full" if is_full else "partial") if refund else None,
            refund_amount=amount if refund else None,
            line_amounts={ln.line_no: ln.price for ln in self.lines if ln.price > 0}
            if self.req.intent in REFUND_INTENTS else {},
            explanations=tuple(c.explanation for c in explained if c.explanation),
            escalation_code=decider.reason if outcome == "escalate" else None,
            respond_by=self.respond_by if outcome in ("evidence_pending", "verification_pending") else None,
            file_from=self.file_from if outcome == "deny" else None,
        )


# --------------------------------------------------------------------------- agent decisions


class RefundNotAllowed(ValueError):
    """An agent tried to approve a refund that POL-04 forbids."""


@dataclass(frozen=True)
class AgentResolution:
    outcome: str                      # approved, denied or answered
    remedy_granted: str | None
    refund_kind: str | None
    refund_amount: Decimal | None


def resolve_by_agent(*, intent: str, approve: bool, requested_remedy: str | None,
                     remedy: str | None, order: Order | None,
                     prior_tickets: tuple[PriorTicket, ...], line_nos: tuple[int, ...]) -> AgentResolution:
    """What an agent's approve/deny on an escalated ticket amounts to.

    Agents decide what the engine could not (amounts over the automatic limit, disputes,
    policy conflicts), but POL-04 still binds them: no second full refund, no line refunded
    twice, never more than the order's item total. Questions are answered, not approved.
    """
    if intent in ("order_status", "other"):
        return AgentResolution("answered", None, None, None)
    if not approve:
        return AgentResolution("denied", None, None, None)
    granted = remedy or requested_remedy or "refund"
    if granted != "refund":
        return AgentResolution("approved", granted, None, None)
    if order is None or not line_nos:
        raise RefundNotAllowed("this ticket has no order items to refund")
    lines = [order.line(n) for n in line_nos]
    amount = sum((ln.price for ln in lines), Decimal("0"))
    refunds = [t for t in prior_tickets if t.refund_kind]
    if any(t.refund_kind == "full" for t in refunds):
        raise RefundNotAllowed("this order already has a full refund (POL-04)")
    if set(line_nos) & set().union(*(t.refunded_lines for t in refunds)):
        raise RefundNotAllowed("an item on this ticket was already refunded (POL-04)")
    if sum((t.refund_amount or Decimal("0") for t in refunds), Decimal("0")) + amount > order.items_total:
        raise RefundNotAllowed("this refund would exceed the order's item total (POL-04)")
    kind = "full" if set(line_nos) == {ln.line_no for ln in order.lines} else "partial"
    return AgentResolution("approved", "refund", kind, amount)
