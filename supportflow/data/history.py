"""Support-ticket history: about 2% of orders get a request, decided by the real rules engine.

The history is an event-driven simulation run before the bulk load:

1. Plan requests. Each picks an intent, then an order it makes sense for (returns and
   damage claims need a delivered order, lost-shipment claims a late one) and a moment
   relative to that order's events (damage claims cluster in the first days after
   delivery; some returns come after the window, so some are denied).
2. Replay every event in time order: submissions, photo uploads, completed verifications,
   verification deadlines, agent decisions and payouts. Each decision calls
   `supportflow.rules.decide` with the facts *as they were at that moment*: an order that
   was delivered later is still in transit when the customer asks where it is, earlier
   tickets on the order count, verification counts only once it happened.
3. Return frames for COPY: tickets, items, notes, evidence, payouts, audit events,
   conversations and messages, plus customer_verification with verifications that
   happened during the history.

Events after the as-of moment never happen, so the database ends with a realistic present:
an agent queue, tickets waiting for photos or verification, and payouts still pending.

Loading the history through the decision service instead would take ~100K database round
trips (minutes locally, hours against a hosted database); the engine is the same either
way, and tests/test_history.py checks the generated rows against the service's rules.
"""

from __future__ import annotations

import heapq
import json
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from decimal import Decimal

import numpy as np
import pandas as pd

from supportflow.rules import (Decision, Facts, Line, Order, PolicySet, PriorTicket, RefundNotAllowed,
                               Request, Verification, decide, resolve_by_agent)

TICKET_RATE = 0.02            # requests per order
TICKET_ID_START = 40_000      # ticket numbers look like the mockups' (T-58219)
INTENT_MIX = {"order_status": 0.30, "return": 0.27, "damage": 0.18, "lost_shipment": 0.12,
              "disputed_delivery": 0.07, "other": 0.06}
CHAT_SHARE = 0.40             # the rest arrive through the request form
REPEAT_SHARE = 0.06           # returns / damage claims followed by another request on the order
STRANGER_SHARE = 0.01         # returns / damage claims sent about someone else's order (POL-05)
P_ATTESTED = 0.92             # POL-01 confirmation given
P_ALL_PHOTOS, P_ONE_PHOTO = 0.75, 0.15
P_EVIDENCE_LATER = 0.85       # customers asked for photos who send them
P_VERIFIES = 0.55             # customers asked to verify who do it within the deadline
P_PAYOUT_FAILS = 0.03
# Share of escalations an agent approves, by the reason they were escalated.
AGENT_APPROVES = {"AUTO_APPROVAL_LIMIT": 0.75, "POLICY_CONFLICT": 0.70, "DELIVERY_DISPUTE": 0.40,
                  "MISSING_REQUIRED_DATA": 0.55, "PRIOR_DAMAGE_CLAIM": 0.30,
                  "REPEAT_REQUEST_REVIEW": 0.50, "VERIFICATION_REQUIRED": 0.45, "OUT_OF_SCOPE": 1.0}
# Agent response time for escalations: lognormal, median about 20 hours, a few take days.
# This leaves a queue of a handful of tickets at the as-of moment, like the Queue mockup.
AGENT_MEDIAN_HOURS, AGENT_SIGMA = 20.0, 0.8


def agent_delay_hours(rng: np.random.Generator) -> float:
    return float(np.clip(rng.lognormal(np.log(AGENT_MEDIAN_HOURS), AGENT_SIGMA), 0.3, 120))


CUSTOMER_HOURS = np.array([1, 1, 1, 1, 1, 1, 2, 4, 6, 8, 9, 9, 8, 8, 9, 9, 9, 9, 8, 9, 10, 9, 6, 3], float)

TEXT = {
    "order_status": ["Where is my order? I bought the {p} on {d}.", "Has my {p} shipped yet?",
                     "Any update on order #{o}?", "When will the {p} arrive?"],
    "return": ["I'd like to return the {p}. It isn't what I needed.",
               "The {p} isn't what I expected, can I send it back?",
               "Changed my mind about the {p}. I haven't used it.", "The {p} doesn't fit, I want a refund."],
    "damage": ["The {p} arrived broken.", "My {p} came damaged and the box was crushed.",
               "The {p} doesn't work, it arrived defective.", "The {p} has a crack, it came like that."],
    "lost_shipment": ["My order #{o} never arrived.", "Still waiting for the {p}, tracking hasn't moved.",
                      "Where is my package? It's way past the delivery date."],
    "disputed_delivery": ["Tracking says the {p} was delivered but I never got it.",
                          "It says delivered but there was nothing at my door.",
                          "The {p} shows as delivered. I checked with the neighbors, nothing."],
    "other": ["Can I change the delivery address on order #{o}?", "Do you have the {p} in another color?",
              "How do I update the email on my account?", "Can I get an invoice for order #{o}?"],
}
LABEL = {"order_status": "an order status question", "return": "a return", "damage": "a damaged-item claim",
         "lost_shipment": "a lost-package claim", "disputed_delivery": "a delivered-but-not-received claim",
         "other": "a general question"}
# The customer's words on each demo account's refunded return (scenario already_refunded).
RETURN_TEXT = {
    "Running shoes": "They run a size small. I'd like to return them, I only tried them on indoors.",
    None: "I'd like to return the {item}: not what I expected, and never used.",
}


# --------------------------------------------------------------------------- state


@dataclass
class Ticket:
    ticket_id: int
    customer_id: int
    order_id: int | None
    intent: str
    created_at: datetime
    channel: str
    remedy: str | None
    line_nos: tuple[int, ...]
    attested: bool | None
    evidence: set[str]
    text: str
    conversation_id: int | None = None
    status: str = "open"
    outcome: str | None = None
    remedy_granted: str | None = None
    refund_kind: str | None = None
    refund_amount: Decimal | None = None
    escalation_code: str | None = None
    respond_by: datetime | None = None
    decided_at: datetime | None = None
    decided_by: int | None = None
    verification_asked: datetime | None = None
    line_amounts: dict[int, Decimal] = field(default_factory=dict)
    approved: str | None = None      # 'all', 'none' or None for ticket_items.approved_amount
    payout_attempt: int = 0

    def prior(self) -> PriorTicket:
        return PriorTicket(self.ticket_id, self.intent, self.status, self.outcome, self.created_at,
                           self.refund_kind, self.refund_amount,
                           frozenset(self.line_amounts) if self.refund_kind else frozenset(),
                           self.decided_at)


@dataclass
class Rows:
    tickets: list = field(default_factory=list)
    items: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    payouts: list = field(default_factory=list)
    audit: list = field(default_factory=list)
    conversations: list = field(default_factory=list)
    messages: list = field(default_factory=list)


def pg_array(values) -> str:
    return "{" + ",".join(str(v) for v in values) + "}"


def py(ts) -> datetime | None:
    return None if ts is None or pd.isna(ts) else pd.Timestamp(ts).floor("us").to_pydatetime()


# --------------------------------------------------------------------------- the simulation


class History:
    def __init__(self, rng: np.random.Generator, frames: dict[str, pd.DataFrame], as_of: pd.Timestamp,
                 policies: PolicySet):
        self.rng, self.frames, self.policies = rng, frames, policies
        self.as_of = as_of.to_pydatetime()
        users = frames["app_users"]
        self.user_of_customer = dict(zip(users["customer_id"].dropna().astype(int),
                                         users.loc[users["customer_id"].notna(), "user_id"]))
        self.agents = users.loc[users["role"] == "agent", "user_id"].tolist()
        self.managers = users.loc[users["role"] == "manager", "user_id"].tolist()
        self.demo_customers = set(users.loc[users["is_demo"] & users["customer_id"].notna(), "customer_id"]
                                  .astype(int))
        v = frames["customer_verification"]
        self.verified = {int(c): [py(e), py(p)] for c, e, p in
                         zip(v["customer_id"], v["email_verified_at"], v["phone_confirmed_at"])}
        self.orders: dict[int, Order] = {}
        self.tickets: dict[int, Ticket] = {}
        self.by_order: dict[int, list[int]] = {}
        self.events: list = []
        self.seq = 0
        self.rows = Rows()
        self.ids = {k: 1 for k in ("note", "evidence", "payout", "event", "conversation", "message")}
        self.open_payout: dict[int, dict] = {}        # ticket -> its latest payout row
        self.last_decision: dict[int, dict] = {}      # ticket -> its latest engine audit row

    def next_id(self, kind: str) -> int:
        value = self.ids[kind]
        self.ids[kind] += 1
        return value

    def at_customer_hour(self, anchor: pd.Series, offset_days: np.ndarray) -> pd.Series:
        """anchor + offset, moved to a plausible hour of that day, never before the anchor."""
        day = (anchor + pd.to_timedelta(offset_days, unit="D")).dt.normalize()
        hours = self.rng.choice(24, len(day), p=CUSTOMER_HOURS / CUSTOMER_HOURS.sum())
        minutes = self.rng.integers(0, 60, len(day))
        t = day + pd.to_timedelta(hours, unit="h") + pd.to_timedelta(minutes, unit="m")
        return t.where(t > anchor, t + pd.Timedelta(days=1))

    # ------------------------------------------------------------------ planning

    def plan(self, demo_manifest: pd.DataFrame | None) -> pd.DataFrame:
        o = self.frames["orders"]
        o = o[~o["customer_id"].isin(self.demo_customers)]
        est = pd.to_datetime(o["estimated_delivery_date"])
        delivered = o["delivered_at"].notna()
        n_total = round(TICKET_RATE * len(self.frames["orders"]))
        counts = self.rng.multinomial(n_total, list(INTENT_MIX.values()))
        plans = []

        def take(pool: pd.DataFrame, n: int) -> pd.DataFrame:
            n = min(n, len(pool))
            return pool.iloc[self.rng.choice(len(pool), n, replace=False)] if n else pool.iloc[:0]

        for intent, n in zip(INTENT_MIX, counts):
            r = self.rng
            if intent == "order_status":
                p = take(o, n)
                end = p["delivered_at"].fillna(pd.Timestamp(self.as_of)).clip(upper=p["purchased_at"] + pd.Timedelta(days=30))
                span = (end - p["purchased_at"]).dt.total_seconds() / 86400
                t = self.at_customer_hour(p["purchased_at"], r.uniform(0.05, 0.95, len(p)) * span.clip(lower=0.2))
            elif intent == "return":
                p = take(o[delivered], n)
                late = r.random(len(p)) < 0.15
                day = np.where(late, r.uniform(30.2, 55, len(p)), np.clip(r.gamma(2.0, 5.0, len(p)), 0, 30))
                t = self.at_customer_hour(p["delivered_at"], day)
            elif intent == "damage":
                p = take(o[delivered], n)
                late = r.random(len(p)) < 0.2
                day = np.where(late, r.uniform(7.2, 18, len(p)), np.clip(r.exponential(2.0, len(p)), 0, 6.9))
                t = self.at_customer_hour(p["delivered_at"], day)
            elif intent == "lost_shipment":
                undelivered = o[~delivered & (est < pd.Timestamp(self.as_of)) & o["status"].isin(
                    ["shipped", "invoiced", "processing", "approved", "created"])]
                late_delivered = o[delivered & (o["delivered_at"].dt.normalize() > est + pd.Timedelta(days=2))]
                k = int(round(n * 0.6))
                p = pd.concat([take(undelivered, k), take(late_delivered, n - k)])
                p_est = pd.to_datetime(p["estimated_delivery_date"])
                waited = (p["delivered_at"] - p_est).dt.total_seconds() / 86400
                offset = np.where(p["delivered_at"].isna(), r.uniform(3, 35, len(p)),
                                  r.uniform(0.5, 1.0, len(p)) * waited.fillna(1).clip(lower=1))
                t = self.at_customer_hour(p_est + pd.Timedelta(hours=9), offset)
                t = t.where(p["delivered_at"].isna() | (t < p["delivered_at"]), p["delivered_at"] - pd.Timedelta(hours=1))
            elif intent == "disputed_delivery":
                p = take(o[delivered], n)
                t = self.at_customer_hour(p["delivered_at"], r.uniform(0, 4, len(p)))
            else:
                p = take(o, n)
                t = self.at_customer_hour(p["purchased_at"], r.uniform(0.5, 60, len(p)))
            plans.append(pd.DataFrame({"order_id": p["order_id"].to_numpy(), "customer_id": p["customer_id"].to_numpy(),
                                       "intent": intent, "created_at": t.to_numpy()}))
        plan = pd.concat(plans, ignore_index=True)
        no_order = (plan["intent"] == "other") & (self.rng.random(len(plan)) < 0.3)
        plan["order_id"] = plan["order_id"].astype("Int64").mask(no_order)

        # Follow-up requests on the same order (second damage claim, return after a refund).
        refundable = plan[plan["intent"].isin(["return", "damage"])]
        first = refundable.sample(frac=REPEAT_SHARE, random_state=int(self.rng.integers(2**31)))
        again = first.copy()
        again["intent"] = np.where((first["intent"] == "damage") & (self.rng.random(len(first)) < 0.6),
                                   "damage", "return")
        again["created_at"] = first["created_at"] + pd.to_timedelta(self.rng.uniform(1, 25, len(first)), unit="D")
        plan = pd.concat([plan, again], ignore_index=True)

        # A few requests about someone else's order.
        strangers = plan.index[plan["intent"].isin(["return", "damage"]) &
                               (self.rng.random(len(plan)) < STRANGER_SHARE)]
        all_customers = self.frames["customers"]["customer_id"]
        all_customers = all_customers[~all_customers.isin(self.demo_customers)].to_numpy()
        plan.loc[strangers, "customer_id"] = self.rng.choice(all_customers, len(strangers))

        plan = pd.concat([plan, self.demo_plan(demo_manifest)], ignore_index=True)
        plan = plan[(plan["created_at"] <= pd.Timestamp(self.as_of) - pd.Timedelta(minutes=5))]
        return plan.sort_values(["created_at", "order_id"]).reset_index(drop=True)

    def demo_plan(self, manifest: pd.DataFrame | None) -> pd.DataFrame:
        """Every demo account's past: a refunded return (Mariana's running shoes are the
        Ticket57140 mockup) and a status question on an old order."""
        if manifest is None or manifest.empty:
            return pd.DataFrame(columns=["order_id", "customer_id", "intent", "created_at", "fixed_text"])
        o = self.frames["orders"].set_index("order_id")
        rows = []
        for _, m in manifest.iterrows():
            order = o.loc[m["order_id"]]
            if m["scenario"] == "already_refunded":
                rows.append({"order_id": m["order_id"], "customer_id": order["customer_id"], "intent": "return",
                             "created_at": order["delivered_at"].normalize() + pd.Timedelta(days=24, hours=19, minutes=46),
                             "fixed_text": RETURN_TEXT.get(m.get("product"), RETURN_TEXT[None]).format(
                                 item=str(m.get("product", "item")).lower())})
            elif m["scenario"] == "history_pan":
                rows.append({"order_id": m["order_id"], "customer_id": order["customer_id"], "intent": "order_status",
                             "created_at": order["purchased_at"] + pd.Timedelta(days=3, hours=2),
                             "fixed_text": f"Has my {str(m.get('product', 'Cast iron pan')).lower()} shipped yet?"})
        return pd.DataFrame(rows)

    def load_orders(self, order_ids) -> None:
        f = self.frames
        ids = pd.Index(pd.unique(order_ids.dropna().astype(int)))
        o = f["orders"].set_index("order_id").loc[ids]
        items = f["order_items"][f["order_items"]["order_id"].isin(ids)]
        items = items.merge(f["products"][["product_id", "name", "category_id"]], on="product_id", how="left")
        items = items.merge(f["categories"][["category_id", "name_en", "policy_class"]], on="category_id", how="left")
        lines: dict[int, list[Line]] = {}
        for r in items.itertuples(index=False):
            lines.setdefault(int(r.order_id), []).append(Line(
                int(r.line_no), r.name, Decimal(str(r.price)), Decimal(str(r.freight)),
                None if pd.isna(r.name_en) else r.name_en,
                "unknown" if pd.isna(r.policy_class) else r.policy_class))
        for oid, r in o.iterrows():
            self.orders[int(oid)] = Order(
                int(oid), int(r["customer_id"]), r["status"], py(r["purchased_at"]), py(r["shipped_at"]),
                py(r["delivered_at"]), py(r["last_tracking_at"]), r["estimated_delivery_date"],
                tuple(sorted(lines.get(int(oid), []), key=lambda ln: ln.line_no)))

    # ------------------------------------------------------------------ facts at a moment

    def order_at(self, order_id: int | None, now: datetime) -> Order | None:
        """The order as the customer and the engine would have seen it at `now`."""
        if order_id is None:
            return None
        o = self.orders[order_id]
        shipped = o.shipped_at if o.shipped_at and o.shipped_at <= now else None
        delivered = o.delivered_at if o.delivered_at and o.delivered_at <= now else None
        tracking = o.last_tracking_at if o.last_tracking_at and o.last_tracking_at <= now else None
        status = o.status
        if status == "delivered" and o.delivered_at is not None and delivered is None:
            status = "shipped" if shipped else "invoiced"
        if status == "shipped" and shipped is None:
            status = "invoiced"
        return replace(o, status=status, shipped_at=shipped, delivered_at=delivered, last_tracking_at=tracking)

    def verification_at(self, customer_id: int, now: datetime) -> Verification:
        email, phone = self.verified.get(customer_id, [None, None])
        return Verification(email is not None and email <= now, phone is not None and phone <= now)

    def priors(self, t: Ticket, now: datetime) -> tuple[PriorTicket, ...]:
        """The order owner's other tickets on the order that exist at `now` (events run in time
        order, so their state is their state at `now`), as `facts.prior_tickets` loads them."""
        if t.order_id is None:
            return ()
        owner = self.orders[t.order_id].customer_id
        return tuple(self.tickets[i].prior() for i in self.by_order.get(t.order_id, ())
                     if i != t.ticket_id and self.tickets[i].created_at <= now
                     and self.tickets[i].customer_id == owner)

    # ------------------------------------------------------------------ events

    def schedule(self, when: datetime, kind: str, ticket_id: int) -> None:
        if when <= self.as_of:
            self.seq += 1
            heapq.heappush(self.events, (when, self.seq, kind, ticket_id))

    def run(self, plan: pd.DataFrame) -> Rows:
        self.load_orders(plan["order_id"])
        for i, p in enumerate(plan.itertuples(index=False)):
            tid = TICKET_ID_START + i
            t = self.new_ticket(tid, p)
            self.tickets[tid] = t
            if t.order_id is not None:
                self.by_order.setdefault(t.order_id, []).append(tid)
            self.schedule(t.created_at, "submit", tid)
        while self.events:
            when, _, kind, tid = heapq.heappop(self.events)
            getattr(self, f"on_{kind}")(self.tickets[tid], when)
        self.flush()
        return self.rows

    def new_ticket(self, tid: int, p) -> Ticket:
        r = self.rng
        intent = p.intent
        order = self.orders.get(int(p.order_id)) if not pd.isna(p.order_id) else None
        line_nos: tuple[int, ...] = ()
        if order and intent in ("return", "damage") and len(order.lines) > 1 and r.random() < 0.7:
            line_nos = (order.lines[int(r.integers(len(order.lines)))].line_no,)
        remedy = {"damage": "refund" if r.random() < 0.7 else "replacement",
                  "lost_shipment": "refund" if r.random() < 0.8 else "reshipment",
                  "return": "refund"}.get(intent)
        evidence: set[str] = set()
        if intent == "damage":
            x = r.random()
            evidence = {"damage_photo", "packaging_photo"} if x < P_ALL_PHOTOS else \
                {"damage_photo"} if x < P_ALL_PHOTOS + P_ONE_PHOTO else set()
        elif intent == "disputed_delivery" and r.random() < 0.6:
            evidence = {"delivery_description"}
        fixed = getattr(p, "fixed_text", None)
        product = (order.line(line_nos[0]) if line_nos else order.lines[0]).product_name.lower() \
            if order and order.lines else "item"
        templates = [x for x in TEXT[intent] if order is not None or "{o}" not in x]
        text = fixed if isinstance(fixed, str) else r.choice(templates).format(
            p=product, o=p.order_id, d=f"{py(p.created_at):%B} {py(p.created_at).day}"
            if order is None else f"{order.purchased_at:%B} {order.purchased_at.day}")
        demo = isinstance(fixed, str)
        return Ticket(tid, int(p.customer_id), None if order is None else order.order_id, intent,
                      py(p.created_at), "form" if demo or r.random() >= CHAT_SHARE else "chat", remedy,
                      line_nos, (True if demo else bool(r.random() < P_ATTESTED)) if intent == "return" else None,
                      evidence, text)

    def facts(self, t: Ticket, now: datetime) -> Facts:
        return Facts(
            request=Request(intent=t.intent, requester_customer_id=t.customer_id, line_nos=t.line_nos,
                            remedy=t.remedy, attested_unused=t.attested, attested_packaging=t.attested,
                            evidence=frozenset(t.evidence), verification_requested_at=t.verification_asked),
            order=self.order_at(t.order_id, now), verification=self.verification_at(t.customer_id, now),
            now=now, prior_tickets=self.priors(t, now))

    def on_submit(self, t: Ticket, now: datetime) -> None:
        actor = self.user_of_customer.get(t.customer_id)
        if t.channel == "chat":
            self.conversation(t, now)
        self.note(t, "customer_request", t.text, actor, now)
        self.audit(t, "received", now, actor=actor, trace={"channel": t.channel, "intent": t.intent})
        if t.channel == "chat":
            self.audit(t, "classified", now, trace={"intent": t.intent,
                                                    "confidence": round(float(self.rng.uniform(0.72, 0.99)), 2)})
        for kind in sorted(t.evidence):
            self.evidence_row(t, kind, now)
        decision = decide(self.facts(t, now), self.policies)
        t.line_amounts = dict(decision.line_amounts)
        self.apply(t, decision, now)
        if t.channel == "chat":
            self.assistant_reply(t, decision, now)

    def on_evidence(self, t: Ticket, now: datetime) -> None:
        if t.status != "evidence_pending":
            return
        missing = {"damage_photo", "packaging_photo"} if t.intent == "damage" else {"delivery_description"}
        for kind in sorted(missing - t.evidence):
            t.evidence.add(kind)
            self.evidence_row(t, kind, now)
        self.recheck(t, now, "evidence_added", self.user_of_customer.get(t.customer_id))

    def on_verify(self, t: Ticket, now: datetime) -> None:
        current = self.verified.setdefault(t.customer_id, [None, None])
        current[0] = current[0] or now
        current[1] = current[1] or now
        if t.status == "verification_pending":
            self.recheck(t, now, "verification_completed", self.user_of_customer.get(t.customer_id))

    def on_deadline(self, t: Ticket, now: datetime) -> None:
        if t.status == "verification_pending":
            self.recheck(t, now, "deadline_passed", None)

    def on_agent(self, t: Ticket, now: datetime) -> None:
        if t.status != "escalated":
            return
        r = self.rng
        agent = int(r.choice(self.managers if t.escalation_code == "POLICY_CONFLICT" and r.random() < 0.5
                             else self.agents))
        approve = bool(r.random() < AGENT_APPROVES.get(t.escalation_code, 0.5))
        remedy = None
        if approve and t.intent == "disputed_delivery":
            remedy = "refund" if r.random() < 0.7 else "reshipment"
        try:
            res = resolve_by_agent(intent=t.intent, approve=approve, requested_remedy=t.remedy, remedy=remedy,
                                   order=self.order_at(t.order_id, now), prior_tickets=self.priors(t, now),
                                   line_nos=tuple(t.line_amounts))
        except RefundNotAllowed:
            res = resolve_by_agent(intent=t.intent, approve=False, requested_remedy=t.remedy, remedy=None,
                                   order=None, prior_tickets=(), line_nos=())
        t.status, t.outcome, t.remedy_granted = "resolved", res.outcome, res.remedy_granted
        t.refund_kind, t.refund_amount = res.refund_kind, res.refund_amount
        t.decided_at, t.decided_by, t.respond_by = now, agent, None
        t.approved = "all" if res.refund_kind else ("none" if res.outcome == "denied" else None)
        message = {"approved": f"An agent reviewed your request and approved it ({res.remedy_granted}).",
                   "denied": "An agent reviewed your request and could not approve it.",
                   "answered": "An agent reviewed your question and replied."}[res.outcome]
        self.note(t, "customer_facing_reason", message, agent, now)
        self.note(t, "agent_note", f"Reviewed {t.escalation_code}: {res.outcome}.", agent, now)
        last = self.last_decision.get(t.ticket_id)
        self.audit(t, "agent_decision", now, actor=agent,
                   governing=last["governing_policy_code"] if last else None,
                   policies=last["policy_codes"] if last else "{}",
                   versions=last["policy_version_ids"] if last else "{}",
                   trace={"decision": res.outcome, "remedy": res.remedy_granted,
                          "refund_amount": str(res.refund_amount) if res.refund_amount is not None else None})
        if res.refund_amount is not None:
            self.queue_payout(t, now)

    def on_payout(self, t: Ticket, now: datetime) -> None:
        row = self.open_payout[t.ticket_id]
        fails = self.rng.random() < P_PAYOUT_FAILS and t.payout_attempt == 1
        row.update(status="failed" if fails else "succeeded", completed_at=now,
                   failure_reason="card issuer declined the refund" if fails else None)
        self.audit(t, "refund_failed" if fails else "refund_executed", now,
                   trace={"attempt": t.payout_attempt, "amount": str(t.refund_amount),
                          "failure_reason": row["failure_reason"]})
        if fails:
            retry = now + timedelta(hours=float(self.rng.uniform(12, 36)))
            if retry <= self.as_of:            # a retry after the as-of moment hasn't happened yet
                self.queue_payout(t, retry)

    # ------------------------------------------------------------------ applying decisions

    def recheck(self, t: Ticket, now: datetime, trigger: str, actor: int | None) -> None:
        self.audit(t, "recheck", now, actor=actor, trace={"trigger": trigger})
        self.apply(t, decide(self.facts(t, now), self.policies), now)

    def apply(self, t: Ticket, d: Decision, now: datetime) -> None:
        r = self.rng
        t.status, t.outcome, t.remedy_granted = d.ticket_status, d.ticket_outcome, d.remedy_granted
        t.refund_kind, t.refund_amount, t.escalation_code = d.refund_kind, d.refund_amount, d.escalation_code
        t.respond_by = d.respond_by
        t.decided_at = now if d.ticket_status == "resolved" else None
        t.approved = {"approve": "all", "deny": "none"}.get(d.outcome) \
            if d.remedy_granted in (None, "refund") else None
        if d.explanations:
            self.note(t, "customer_facing_reason", "\n".join(d.explanations), None, now)
        self.audit(t, d.audit_action, now, governing=d.governing_policy, policies=pg_array(d.policies),
                   versions=pg_array(d.policy_version_ids), reasons=pg_array(d.reason_codes), trace=d.rule_trace())
        self.last_decision[t.ticket_id] = self.rows.audit[-1]

        if d.outcome == "evidence_pending" and r.random() < P_EVIDENCE_LATER:
            self.schedule(now + timedelta(hours=float(r.exponential(20)) + 0.2), "evidence", t.ticket_id)
        elif d.outcome == "verification_pending":
            t.verification_asked = t.verification_asked or now
            if r.random() < P_VERIFIES:
                self.schedule(now + timedelta(days=float(r.uniform(0.1, 6.5))), "verify", t.ticket_id)
            # The overdue sweep runs a few times a day.
            self.schedule(d.respond_by + timedelta(hours=float(r.uniform(0, 8))), "deadline", t.ticket_id)
        elif d.outcome == "escalate":
            # Written for the agent, from the checks that escalated it (a stand-in for the model's brief,
            # which the workspace labels plainly as "Summary").
            stopped = "; ".join(f"“{c.label}”: {c.found}" for c in d.checks if c.result == "escalate")
            summary = (f"The customer sent {LABEL[t.intent]}" + (f" on order #{t.order_id}" if t.order_id else "")
                       + "." + (f" The rules escalated it at {stopped}." if stopped else ""))
            self.note(t, "ai_summary", summary, None, now)
            self.schedule(now + timedelta(hours=agent_delay_hours(r)), "agent", t.ticket_id)
        elif d.refund_amount is not None:
            self.queue_payout(t, now)

    def queue_payout(self, t: Ticket, now: datetime) -> None:
        t.payout_attempt += 1
        self.open_payout[t.ticket_id] = row = {
            "transaction_id": self.next_id("payout"), "ticket_id": t.ticket_id, "attempt": t.payout_attempt,
            "amount": t.refund_amount, "status": "pending",
            "idempotency_key": f"refund:{t.ticket_id}:{t.payout_attempt}", "failure_reason": None,
            "created_at": now, "completed_at": None}
        self.rows.payouts.append(row)
        self.schedule(now + timedelta(hours=float(self.rng.uniform(2, 30))), "payout", t.ticket_id)

    # ------------------------------------------------------------------ rows

    def note(self, t: Ticket, kind: str, body: str, author: int | None, now: datetime) -> None:
        self.rows.notes.append({"note_id": self.next_id("note"), "ticket_id": t.ticket_id, "kind": kind,
                                "author_user_id": author, "body": body, "created_at": now})

    def evidence_row(self, t: Ticket, kind: str, now: datetime) -> None:
        name = f"delivery_area_{int(self.rng.integers(1000, 9999))}.jpg" if kind == "delivery_description" \
            else f"IMG_{int(self.rng.integers(1000, 9999))}.jpg"
        self.rows.evidence.append({"evidence_id": self.next_id("evidence"), "ticket_id": t.ticket_id, "kind": kind,
                                   "file_name": name, "content_type": "image/jpeg",
                                   "size_bytes": int(self.rng.integers(80_000, 3_000_000)), "uploaded_at": now})

    def audit(self, t: Ticket, action: str, now: datetime, *, actor: int | None = None, governing=None,
              policies: str = "{}", versions: str = "{}", reasons: str = "{}", trace: dict | None = None) -> None:
        self.rows.audit.append({
            "event_id": self.next_id("event"), "ticket_id": t.ticket_id, "created_at": now,
            "actor_user_id": actor, "action": action, "governing_policy_code": governing,
            "policy_codes": policies, "policy_version_ids": versions, "reason_codes": reasons,
            "rule_trace": json.dumps(trace) if trace is not None else None})

    def conversation(self, t: Ticket, now: datetime) -> None:
        cid = self.next_id("conversation")
        t.conversation_id = cid
        start = now - timedelta(minutes=float(self.rng.uniform(1, 4)))
        self.rows.conversations.append({"conversation_id": cid, "customer_id": t.customer_id,
                                        "started_at": start, "last_message_at": now + timedelta(seconds=6)})
        self.message(cid, "customer", t.text, start)
        found = f"I found order #{t.order_id}. " if t.order_id else ""
        self.message(cid, "assistant", f"{found}This reads as {LABEL[t.intent]}. Shall I send it for a decision?",
                     start + timedelta(seconds=8),
                     [{"name": "find_my_orders", "args": {}, "result": {"found": t.order_id is not None}}])
        self.message(cid, "customer", "Yes, please.", now - timedelta(seconds=20))

    def assistant_reply(self, t: Ticket, d: Decision, now: datetime) -> None:
        body = d.explanations[0] if d.explanations else "Your request was recorded."
        self.message(t.conversation_id, "assistant", body, now + timedelta(seconds=6),
                     [{"name": "submit_request", "args": {"intent": t.intent, "order_id": t.order_id},
                       "result": {"ticket_id": t.ticket_id, "status": d.ticket_status}}])

    def message(self, conversation_id: int, sender: str, body: str, when: datetime, tool_calls=None) -> None:
        self.rows.messages.append({"message_id": self.next_id("message"), "conversation_id": conversation_id,
                                   "sender": sender, "sender_user_id": None, "body": body,
                                   "tool_calls": json.dumps(tool_calls) if tool_calls else None,
                                   "created_at": when})

    def flush(self) -> None:
        """Final ticket state into rows (tickets and items are written once, at the end)."""
        for t in self.tickets.values():
            self.rows.tickets.append({
                "ticket_id": t.ticket_id, "customer_id": t.customer_id, "order_id": t.order_id,
                "conversation_id": t.conversation_id, "created_at": t.created_at, "decided_at": t.decided_at,
                "respond_by": t.respond_by, "channel": t.channel, "intent": t.intent,
                "remedy_requested": t.remedy, "status": t.status, "outcome": t.outcome,
                "remedy_granted": t.remedy_granted, "refund_kind": t.refund_kind, "refund_amount": t.refund_amount,
                "attested_unused": t.attested, "attested_packaging": t.attested,
                "escalation_code": t.escalation_code, "decided_by": t.decided_by,
                "idempotency_key": f"{t.customer_id}:history-{t.ticket_id}"})
            for line_no, amount in t.line_amounts.items():
                approved = amount if t.approved == "all" else (Decimal("0") if t.approved == "none" else None)
                self.rows.items.append({"ticket_id": t.ticket_id, "order_id": t.order_id, "line_no": line_no,
                                        "requested_amount": amount, "approved_amount": approved})


# --------------------------------------------------------------------------- entry point

INT_COLUMNS = {"support_tickets": ["order_id", "conversation_id", "decided_by"],
               "ticket_notes": ["author_user_id"], "audit_events": ["actor_user_id"],
               "messages": ["sender_user_id"]}


def generate(rng: np.random.Generator, frames: dict[str, pd.DataFrame], as_of: pd.Timestamp,
             policies: PolicySet, demo_manifest: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    """Frames for every support table, plus customer_verification updated with the
    verifications customers completed during the history."""
    sim = History(rng, frames, as_of, policies)
    rows = sim.run(sim.plan(demo_manifest))
    out = {
        "conversations": pd.DataFrame(rows.conversations,
                                      columns=["conversation_id", "customer_id", "started_at", "last_message_at"]),
        "messages": pd.DataFrame(rows.messages, columns=["message_id", "conversation_id", "sender",
                                                         "sender_user_id", "body", "tool_calls", "created_at"]),
        "support_tickets": pd.DataFrame(rows.tickets),
        "ticket_items": pd.DataFrame(rows.items, columns=["ticket_id", "order_id", "line_no",
                                                          "requested_amount", "approved_amount"]),
        "ticket_notes": pd.DataFrame(rows.notes),
        "ticket_evidence": pd.DataFrame(rows.evidence, columns=["evidence_id", "ticket_id", "kind", "file_name",
                                                                "content_type", "size_bytes", "uploaded_at"]),
        "refund_transactions": pd.DataFrame(rows.payouts, columns=[
            "transaction_id", "ticket_id", "attempt", "amount", "status", "idempotency_key",
            "failure_reason", "created_at", "completed_at"]),
        "audit_events": pd.DataFrame(rows.audit),
    }
    for table, cols in INT_COLUMNS.items():
        for c in cols:
            out[table][c] = pd.array(out[table][c], dtype="Int64")
    out["support_tickets"] = out["support_tickets"].sort_values("ticket_id").reset_index(drop=True)

    v = pd.DataFrame([(c, e, p) for c, (e, p) in sim.verified.items()],
                     columns=["customer_id", "email_verified_at", "phone_confirmed_at"])
    v["updated_at"] = v[["email_verified_at", "phone_confirmed_at"]].max(axis=1)
    out["customer_verification"] = v.sort_values("customer_id").reset_index(drop=True)
    return out


def summarize(out: dict[str, pd.DataFrame]) -> dict:
    t = out["support_tickets"]
    resolved = t[t["status"] == "resolved"]
    by_engine = resolved["decided_by"].isna()
    return {
        "tickets": len(t),
        "by_intent": t["intent"].value_counts().to_dict(),
        "by_status": t["status"].value_counts().to_dict(),
        "by_outcome": resolved["outcome"].value_counts().to_dict(),
        "decided_by_engine_share": round(float(by_engine.mean()), 3) if len(resolved) else None,
        "escalation_codes": t["escalation_code"].value_counts().to_dict(),
        "agent_queue": int((t["status"] == "escalated").sum()),
        "refunds_approved": int(t["refund_kind"].notna().sum()),
        "refund_total": str(t["refund_amount"].dropna().sum()),
        "payouts": out["refund_transactions"]["status"].value_counts().to_dict(),
        "audit_events_per_ticket": round(len(out["audit_events"]) / max(len(t), 1), 2),
        "chat_share": round(float((t["channel"] == "chat").mean()), 3) if len(t) else None,
    }
