"""Full page loads through the web app: every query a page runs plus template rendering.

Runs the real FastAPI app in-process (TestClient) against the benchmark database, signed in
with a session cookie minted for a throwaway key, and without a language model (no API
calls; the trace page's policy search uses keywords).
"""

from __future__ import annotations

import secrets
import statistics
import time
from urllib.parse import quote

from fastapi.testclient import TestClient

from supportflow import db
from supportflow.web.app import create_app
from supportflow.web.views.common import cursor

from .cases import pick
from .run import percentile, session_cookie

RUNS = 10


def run(url: str, label: str, ctx: dict | None = None, log=print) -> list[dict]:
    key = secrets.token_urlsafe(32)
    with db.connect(url) as conn:
        ctx = ctx or pick(conn)
        staff = dict(conn.execute("""SELECT role::text, min(user_id) FROM app_users
                                     WHERE role IN ('agent', 'manager') GROUP BY role""").fetchall())
        owner = lambda tid: conn.execute("SELECT customer_id FROM support_tickets WHERE ticket_id = %s",  # noqa: E731
                                         (tid,)).fetchone()[0]
        ticket_owner = owner(ctx["busy_ticket"])

    def customer(cid):
        return dict(user_id=0, role="customer", name="Benchmark", customer_id=cid, csrf="x")

    agent = dict(user_id=staff["agent"], role="agent", name="Benchmark agent", customer_id=None, csrf="x")
    manager = dict(user_id=staff["manager"], role="manager", name="Benchmark manager", customer_id=None, csrf="x")
    after = quote(cursor(*ctx["deep_cursor"]))
    pages = [
        ("My orders", "/orders", customer(ctx["heavy_customer"])),
        ("My tickets", "/tickets", customer(ctx["ticket_customer"])),
        ("Request form", f"/orders/{ctx['busy_order']}/help", customer(ctx["busy_order_customer"])),
        ("Ticket", f"/tickets/{ctx['busy_ticket']}", customer(ticket_owner)),
        ("Agent queue", "/agent/queue", agent),
        ("Agent workspace", f"/agent/tickets/{ctx['busy_ticket']}", agent),
        ("Audit log", "/audit", manager),
        ("Audit log, POL-09", "/audit?policy=POL-09", manager),
        ("Audit log, oldest page", f"/audit?after={after}", manager),
        ("Audit log, order search", f"/audit?number={ctx['busy_order']}", manager),
        ("Decision trace", f"/audit/tickets/{ctx['busy_ticket']}", manager),
        ("Policies", "/manager/policies/POL-08", manager),
    ]
    rows = []
    app = create_app(database_url=url, llm=None, secret_key=key)
    with TestClient(app) as client:
        for name, path, session in pages:
            client.cookies.set("supportflow", session_cookie(key, session))
            samples, status = [], None
            for i in range(RUNS + 2):
                start = time.perf_counter()
                r = client.get(path, follow_redirects=False)
                if i >= 2:
                    samples.append((time.perf_counter() - start) * 1000)
                status = r.status_code
            rows.append(dict(scale=label, page=name, path=path.split("?")[0] + ("?" + path.split("?")[1][:30]
                                                                                if "?" in path else ""),
                             status=status, median_ms=round(statistics.median(samples), 1),
                             p95_ms=round(percentile(samples, 95), 1), bytes=len(r.content)))
            log(f"  {name:26} {rows[-1]['median_ms']:8.1f} ms  ({status})")
    return rows
