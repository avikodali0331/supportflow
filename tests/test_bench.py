"""The scale benchmark runs the app's real SQL: keep its cases and helpers working."""

from __future__ import annotations

from fastapi.testclient import TestClient

from supportflow.bench.cases import CASES, pick
from supportflow.bench.run import INDEX_NAMES, percentile, session_cookie, summarize
from supportflow.decisions import submit
from supportflow.web.app import create_app

from .helpers import customer, order, request

NOW_ORDER = "return_in_window"


def test_every_case_runs_and_explains(conn):
    cid = customer(conn)
    submit(conn, request(cid, order(conn, NOW_ORDER, cid), "return", attested_unused=True,
                         attested_packaging=True, customer_text="I want to return this"))
    ctx = pick(conn)
    for case in CASES:
        if case.name == "similar_tickets" and not ctx["embedded_ticket"]:
            continue
        with conn.transaction(force_rollback=True):
            plan = conn.execute("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + case.sql,
                                case.params(ctx)).fetchone()[0][0]
        assert "Execution Time" in plan, case.name
        assert summarize(plan["Plan"])["scans"], case.name


def test_index_names_come_from_indexes_sql():
    assert "orders_customer_recent" in INDEX_NAMES and "ticket_items_order_line" in INDEX_NAMES
    assert len(INDEX_NAMES) == len(set(INDEX_NAMES))


def test_minted_session_cookie_signs_in(url, conn):
    cid = customer(conn)
    app = create_app(database_url=url, llm=None, secret_key="bench-test-key")
    with TestClient(app) as client:
        client.cookies.set("supportflow", session_cookie(
            "bench-test-key", dict(user_id=0, role="customer", name="B", customer_id=cid, csrf="x")))
        assert client.get("/orders", follow_redirects=False).status_code == 200


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([10, 20], 95) == 19.5
