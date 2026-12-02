"""Decision service tests against a real PostgreSQL database.

A throwaway database (`supportflow_test` next to DATABASE_URL's, or TEST_DATABASE_URL) gets
the real schema, policies and categories. Each test inserts the demo-scenario orders it
needs for fresh customers, so tests don't share state. Skipped when PostgreSQL isn't running.
"""

from __future__ import annotations

import csv
import os
import threading
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from itertools import count
from urllib.parse import urlparse, urlunparse

import psycopg
import pytest

from supportflow import config, db
from supportflow.data import demo
from supportflow.data import policies as policy_seed
from supportflow.decisions import (EvidenceFile, InvalidState, NewRequest, NotAllowed, SimulatedProvider,
                                   add_evidence, agent_decide, execute_refund, recheck_overdue,
                                   record_verification, retry_refund, submit)

from .test_rules import NOW, scenario_order

PHOTOS = (EvidenceFile("damage_photo", "cracked_ear_cup.jpg", "image/jpeg", 120_000),
          EvidenceFile("packaging_photo", "crushed_box.jpg", "image/jpeg", 98_000))
_ids = count(1)


def _test_url() -> str:
    if os.environ.get("TEST_DATABASE_URL"):
        return os.environ["TEST_DATABASE_URL"]
    parts = urlparse(config.database_url())
    # On Windows "localhost" tries IPv6 first and stalls (see README); use IPv4 directly.
    netloc = parts.netloc.replace("@localhost", "@127.0.0.1")
    return urlunparse(parts._replace(netloc=netloc, path="/supportflow_test"))


@pytest.fixture(scope="module")
def url():
    test_url = _test_url()
    admin_url = urlunparse(urlparse(test_url)._replace(path="/postgres"))
    try:
        admin = psycopg.connect(admin_url, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError as exc:
        pytest.skip(f"PostgreSQL not reachable: {exc}")
    name = urlparse(test_url).path.lstrip("/")
    admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
    admin.execute(f'CREATE DATABASE "{name}"')
    with db.connect(test_url) as conn:
        conn.execute((config.DB_DIR / "schema.sql").read_text(encoding="utf-8"))
        conn.execute((config.DB_DIR / "indexes.sql").read_text(encoding="utf-8"))
        with open(config.SEED_DIR / "categories.csv", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                conn.execute("INSERT INTO categories (name_source, name_en, policy_class) VALUES (%s, %s, %s)",
                             (row["name_source"], row["name_en"], row["policy_class"]))
        for table, frame in policy_seed.build(config.SEED_DIR / "policies.json").items():
            for rec in frame.to_dict("records"):
                cols = ", ".join(rec)
                conn.execute(f"INSERT INTO {table} ({cols}) OVERRIDING SYSTEM VALUE VALUES "
                             f"({', '.join(['%s'] * len(rec))})", list(rec.values()))
        for name_, role in (("Rafael Lima", "agent"), ("Ana Costa", "manager")):
            conn.execute("INSERT INTO app_users (email, password_hash, role, display_name) VALUES (%s, 'x', %s, %s)",
                         (f"{role}@supportflow.test", role, name_))
    yield test_url
    admin.execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
    admin.close()


@pytest.fixture
def conn(url):
    with db.connect(url) as c:
        yield c


def staff(conn, role: str) -> int:
    return conn.execute("SELECT user_id FROM app_users WHERE role = %s", (role,)).fetchone()[0]


def customer(conn, verified=(True, True)) -> int:
    n = next(_ids)
    cid = conn.execute("""INSERT INTO customers (created_at, full_name, email) VALUES (%s, %s, %s)
                          RETURNING customer_id""",
                       (NOW - timedelta(days=500), f"Customer {n}", f"c{n}@supportflow.test")).fetchone()[0]
    conn.execute("INSERT INTO app_users (email, password_hash, role, display_name, customer_id) "
                 "VALUES (%s, 'x', 'customer', %s, %s)", (f"c{n}@supportflow.test", f"Customer {n}", cid))
    email, phone = verified
    long_ago = NOW - timedelta(days=400)
    conn.execute("INSERT INTO customer_verification VALUES (%s, %s, %s)",
                 (cid, long_ago if email else None, long_ago if phone else None))
    return cid


def order(conn, code: str, customer_id: int) -> int:
    """Insert one demo-scenario order (same dates and prices as the demo accounts)."""
    o = scenario_order(code)
    oid = conn.execute("""
        INSERT INTO orders (customer_id, purchased_at, shipped_at, delivered_at, last_tracking_at,
                            estimated_delivery_date, status)
        VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING order_id""",
        (customer_id, o.purchased_at, o.shipped_at, o.delivered_at, o.last_tracking_at,
         o.estimated_delivery_date, o.status)).fetchone()[0]
    scenario = next(s for s in demo.SCENARIOS if s.code == code)
    for line, spec in zip(o.lines, scenario.lines):
        pid = conn.execute("""INSERT INTO products (category_id, name)
                              SELECT category_id, %s FROM categories WHERE name_source = %s
                              RETURNING product_id""", (spec.product, spec.category)).fetchone()[0]
        conn.execute("INSERT INTO order_items VALUES (%s, %s, %s, %s, %s)",
                     (oid, line.line_no, pid, line.price, line.freight))
    return oid


def request(cid: int, oid: int | None, intent: str, **kw) -> NewRequest:
    return NewRequest(requester_customer_id=cid, order_id=oid, intent=intent,
                      idempotency_key=kw.pop("key", f"k{next(_ids)}"), **kw)


def events(conn, ticket_id: int) -> list[tuple]:
    return conn.execute("""SELECT action, actor_user_id, governing_policy_code, policy_codes, reason_codes
                           FROM audit_events WHERE ticket_id = %s ORDER BY event_id""", (ticket_id,)).fetchall()


RETURN = dict(attested_unused=True, attested_packaging=True)


# --------------------------------------------------------------------------- submit


def test_damaged_headphones_approved_in_one_transaction(conn):
    """The Trace mockup end to end: ticket, item, evidence, refund, reasons and audit."""
    cid = customer(conn)
    oid = order(conn, "damage_electronics_day14", cid)
    r = submit(conn, request(cid, oid, "damage", remedy="refund", evidence=PHOTOS,
                             customer_text="My headphones arrived damaged.",
                             classification={"intent": "damage", "confidence": 0.94}), now=NOW)
    assert (r.status, r.outcome, r.refund_kind, r.refund_amount) == ("resolved", "approved", "full", Decimal("389.90"))
    assert (r.governing_policy, r.policies) == ("POL-09", ("POL-09", "POL-02", "POL-04"))
    assert r.explanations[0].startswith("The claim was made on day 14")
    assert [e[0] for e in events(conn, r.ticket_id)] == ["received", "classified", "auto_approve"]
    decision = events(conn, r.ticket_id)[-1]
    assert decision[1] is None and decision[4] == ["WITHIN_RETURN_WINDOW"]
    assert conn.execute("SELECT approved_amount FROM ticket_items WHERE ticket_id = %s",
                        (r.ticket_id,)).fetchone()[0] == Decimal("389.90")
    assert conn.execute("SELECT count(*) FROM ticket_evidence WHERE ticket_id = %s", (r.ticket_id,)).fetchone()[0] == 2
    payout = conn.execute("SELECT attempt, amount, status::text FROM refund_transactions WHERE ticket_id = %s",
                          (r.ticket_id,)).fetchall()
    assert payout == [(1, Decimal("389.90"), "pending")]
    versions = conn.execute("""SELECT policy_version_ids FROM audit_events
                               WHERE ticket_id = %s AND action = 'auto_approve'""", (r.ticket_id,)).fetchone()[0]
    assert versions == [9, 2, 4]


def test_retry_with_same_key_returns_the_same_ticket(conn):
    cid = customer(conn)
    oid = order(conn, "return_in_window", cid)
    first = submit(conn, request(cid, oid, "return", key="form-123", **RETURN), now=NOW)
    again = submit(conn, request(cid, oid, "return", key="form-123", **RETURN), now=NOW)
    assert first.created and not again.created and again.ticket_id == first.ticket_id
    assert conn.execute("SELECT count(*) FROM support_tickets WHERE order_id = %s", (oid,)).fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM refund_transactions WHERE ticket_id = %s",
                        (first.ticket_id,)).fetchone()[0] == 1


def test_simultaneous_full_refunds_only_one_succeeds(url, conn):
    """POL-04 under concurrency: two requests on one order at the same moment."""
    cid = customer(conn)
    oid = order(conn, "return_in_window", cid)
    results, barrier = [], threading.Barrier(2)

    def worker(key):
        with db.connect(url) as c:
            barrier.wait()
            results.append(submit(c, request(cid, oid, "return", key=key, **RETURN), now=NOW))

    threads = [threading.Thread(target=worker, args=(k,)) for k in ("a", "b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(r.outcome for r in results) == ["approved", "denied"]
    denied = next(r for r in results if r.outcome == "denied")
    assert denied.governing_policy == "POL-04"
    assert conn.execute("SELECT count(*) FROM support_tickets WHERE order_id = %s AND refund_kind = 'full'",
                        (oid,)).fetchone()[0] == 1


def test_other_customers_order_is_denied_without_details(conn):
    owner, stranger = customer(conn), customer(conn)
    oid = order(conn, "damage_electronics_day14", owner)
    r = submit(conn, request(stranger, oid, "damage", evidence=PHOTOS), now=NOW)
    assert (r.outcome, r.governing_policy) == ("denied", "POL-05")
    assert "headphones" not in " ".join(r.explanations).lower()
    assert conn.execute("SELECT count(*) FROM ticket_items WHERE ticket_id = %s", (r.ticket_id,)).fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM refund_transactions WHERE ticket_id = %s",
                        (r.ticket_id,)).fetchone()[0] == 0


def test_status_question_changes_nothing(conn):
    cid = customer(conn)
    oid = order(conn, "in_transit", cid)
    r = submit(conn, request(cid, oid, "order_status"), now=NOW)
    assert (r.status, r.outcome, r.policies) == ("resolved", "answered", ("POL-07",))
    assert conn.execute("SELECT status::text FROM orders WHERE order_id = %s", (oid,)).fetchone()[0] == "shipped"


# --------------------------------------------------------------------------- re-checks


def test_missing_photo_then_upload_approves(conn):
    cid = customer(conn)
    oid = order(conn, "damage_no_photos", cid)
    r = submit(conn, request(cid, oid, "damage", evidence=PHOTOS[:1]), now=NOW)
    assert r.status == "evidence_pending" and r.respond_by == NOW + timedelta(days=7)
    later = NOW + timedelta(hours=2)
    r2 = add_evidence(conn, r.ticket_id, cid, PHOTOS[1:], now=later)
    assert (r2.status, r2.outcome, r2.refund_amount) == ("resolved", "approved", Decimal("148.00"))
    assert [e[0] for e in events(conn, r.ticket_id)] == ["received", "evidence_requested", "recheck", "auto_approve"]
    with pytest.raises(InvalidState):
        add_evidence(conn, r.ticket_id, cid, PHOTOS[1:], now=later)


def test_only_the_ticket_owner_can_add_evidence(conn):
    cid, other = customer(conn), customer(conn)
    oid = order(conn, "damage_no_photos", cid)
    r = submit(conn, request(cid, oid, "damage"), now=NOW)
    with pytest.raises(NotAllowed):
        add_evidence(conn, r.ticket_id, other, PHOTOS, now=NOW)


def test_verification_completed_approves_high_value_refund(conn):
    cid = customer(conn, verified=(True, False))
    oid = order(conn, "high_value", cid)
    r = submit(conn, request(cid, oid, "return", **RETURN), now=NOW)
    assert (r.status, r.governing_policy) == ("verification_pending", "POL-05")
    [r2] = record_verification(conn, cid, phone=True, now=NOW + timedelta(days=2))
    assert (r2.status, r2.outcome, r2.refund_amount) == ("resolved", "approved", Decimal("1240.00"))


def test_verification_not_completed_in_7_days_goes_to_an_agent(conn):
    cid = customer(conn, verified=(True, False))
    oid = order(conn, "high_value", cid)
    r = submit(conn, request(cid, oid, "return", **RETURN), now=NOW)
    assert recheck_overdue(conn, now=NOW + timedelta(days=6)) == []
    [r2] = [x for x in recheck_overdue(conn, now=NOW + timedelta(days=7, hours=1)) if x.ticket_id == r.ticket_id]
    assert (r2.status, r2.escalation_code) == ("escalated", "VERIFICATION_REQUIRED")


# --------------------------------------------------------------------------- agents


def test_agent_approves_escalated_claim_as_replacement(conn):
    """Audit mockup: 'Damage claim of R$ 540 with photos, escalated -> Approved, Replacement'."""
    cid = customer(conn)
    oid = order(conn, "damage_over_limit", cid)
    r = submit(conn, request(cid, oid, "damage", remedy="refund", evidence=PHOTOS), now=NOW)
    assert (r.status, r.escalation_code) == ("escalated", "AUTO_APPROVAL_LIMIT")
    agent = staff(conn, "agent")
    done = agent_decide(conn, r.ticket_id, agent, approve=True, remedy="replacement",
                        internal_note="Photos show a broken base.", now=NOW + timedelta(hours=1))
    assert (done.status, done.outcome, done.remedy_granted, done.refund_amount) == \
        ("resolved", "approved", "replacement", None)
    assert done.governing_policy == "POL-02"     # cites the engine decision it resolved
    last = events(conn, r.ticket_id)[-1]
    assert last[:2] == ("agent_decision", agent)
    assert conn.execute("SELECT decided_by FROM support_tickets WHERE ticket_id = %s",
                        (r.ticket_id,)).fetchone()[0] == agent


def test_customers_cannot_decide_and_resolved_tickets_stay_resolved(conn):
    cid = customer(conn)
    oid = order(conn, "damage_over_limit", cid)
    r = submit(conn, request(cid, oid, "damage", evidence=PHOTOS), now=NOW)
    customer_user = conn.execute("SELECT user_id FROM app_users WHERE customer_id = %s", (cid,)).fetchone()[0]
    with pytest.raises(NotAllowed):
        agent_decide(conn, r.ticket_id, customer_user, approve=True, now=NOW)
    agent_decide(conn, r.ticket_id, staff(conn, "agent"), approve=False, now=NOW)
    with pytest.raises(InvalidState):
        agent_decide(conn, r.ticket_id, staff(conn, "manager"), approve=True, now=NOW)


def test_agent_cannot_refund_an_order_twice(conn):
    cid = customer(conn)
    oid = order(conn, "return_in_window", cid)
    paid = submit(conn, request(cid, oid, "return", **RETURN), now=NOW)
    assert paid.refund_kind == "full"
    # A dispute on the same order reaches an agent, who tries to refund it again.
    dispute = submit(conn, request(cid, oid, "disputed_delivery",
                                   evidence=(EvidenceFile("delivery_description", "porch.jpg"),)), now=NOW)
    assert dispute.status == "escalated"
    with pytest.raises(NotAllowed, match="POL-04"):
        agent_decide(conn, dispute.ticket_id, staff(conn, "agent"), approve=True, remedy="refund", now=NOW)


# --------------------------------------------------------------------------- payouts


def test_payout_failure_then_retry_pays_once(conn):
    cid = customer(conn)
    oid = order(conn, "lost_shipment", cid)
    r = submit(conn, request(cid, oid, "lost_shipment", remedy="refund"), now=NOW)
    assert r.refund_amount == Decimal("129.00")
    provider = SimulatedProvider(fail_keys={f"refund:{r.ticket_id}:1"})
    failed = execute_refund(conn, r.ticket_id, provider, now=NOW)
    assert (failed.status, failed.attempt) == ("failed", 1)
    queued = retry_refund(conn, r.ticket_id, now=NOW)
    paid = execute_refund(conn, r.ticket_id, provider, now=NOW + timedelta(minutes=5))
    assert (queued.attempt, paid.status) == (2, "succeeded")
    with pytest.raises(InvalidState):
        retry_refund(conn, r.ticket_id, now=NOW)
    with pytest.raises(InvalidState):
        execute_refund(conn, r.ticket_id, provider, now=NOW)
    actions = [e[0] for e in events(conn, r.ticket_id)]
    assert actions[-2:] == ["refund_failed", "refund_executed"]


def test_service_refuses_non_autocommit_connections(url):
    with psycopg.connect(url) as c:
        with pytest.raises(ValueError, match="autocommit"):
            submit(c, request(1, None, "other"), now=NOW)


def test_request_without_order_goes_to_an_agent(conn):
    cid = customer(conn)
    r = submit(conn, replace(request(cid, None, "other"), customer_text="Can I change my address?"), now=NOW)
    assert (r.status, r.escalation_code) == ("escalated", "OUT_OF_SCOPE")
