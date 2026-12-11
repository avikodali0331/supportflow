"""Web app tests: real routes, real templates, the test database, a fake model.

Users get a password generated per test run (never the demo password). The policy tests
at the end change shared policy rows and put them back.
"""

from __future__ import annotations

import io
import re
import secrets

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from psycopg.types.json import Jsonb

from supportflow.ai import FakeLLM, Reply, ToolCall
from supportflow.decisions import NewRequest, submit
from supportflow.security import hash_password
from supportflow.web import photos
from supportflow.web.app import create_app

from .helpers import customer, order, staff

PASSWORD = secrets.token_urlsafe(12)
CSRF = re.compile(r'name="csrf-token" content="([^"]+)"')


@pytest.fixture(scope="module")
def app(url):
    return create_app(database_url=url, llm=None, secret_key="test-secret")


@pytest.fixture
def client(app):
    with TestClient(app, follow_redirects=False) as c:
        c.app.state.llm = None
        yield c


def csrf(client, path="/login") -> str:
    return CSRF.search(client.get(path).text).group(1)


def login(client, conn, user_id: int):
    email = conn.execute("UPDATE app_users SET password_hash = %s WHERE user_id = %s RETURNING email",
                         (hash_password(PASSWORD), user_id)).fetchone()[0]
    client.cookies.clear()                    # sign in from a fresh session
    r = client.post("/login", data={"email": email, "password": PASSWORD, "csrf": csrf(client)})
    assert r.status_code == 303, r.text
    return r


def customer_user(conn, **kw) -> tuple[int, int]:
    cid = customer(conn, **kw)
    return cid, conn.execute("SELECT user_id FROM app_users WHERE customer_id = %s", (cid,)).fetchone()[0]


def post(client, path, data=None, files=None, page=None):
    data = dict(data or {}, csrf=csrf(client, page or path))
    return client.post(path, data=data, files=files)


def ticket_from(r) -> int:
    assert r.status_code == 303, r.text[:500]
    return int(r.headers["location"].rsplit("/", 1)[1])


# --------------------------------------------------------------------------- sign in and access


def test_sign_in_offers_class_accounts_but_never_the_presenters(client, conn):
    cid, _ = customer_user(conn)
    email = conn.execute("SELECT email FROM customers WHERE customer_id = %s", (cid,)).fetchone()[0]
    mariana = customer(conn)
    conn.execute("UPDATE app_users SET email = 'mariana.souza@supportflow.test' WHERE customer_id = %s", (mariana,))
    page = client.get("/login").text
    assert f'<option value="{email}"' in page and 'data-email-from="class-account"' in page
    assert "mariana.souza@" not in page and 'data-email="rafael.lima@supportflow.test"' in page


def test_sign_in_and_role_gates(client, conn):
    assert client.head("/healthz").status_code == 200 and client.head("/").status_code == 303
    assert client.get("/orders").headers["location"] == "/login?next=/orders"
    cid, uid = customer_user(conn)
    bad = client.post("/login", data={"email": f"c{cid}@nowhere", "password": "nope", "csrf": csrf(client)})
    assert bad.status_code == 401 and "match an account" in bad.text
    assert login(client, conn, uid).headers["location"] == "/orders"
    assert client.get("/agent/queue").status_code == 403
    assert client.get("/manager/policies/POL-01").status_code == 403
    assert client.get("/audit").status_code == 403
    r = client.get("/orders")
    assert r.headers["x-frame-options"] == "DENY" and r.headers["x-content-type-options"] == "nosniff"
    assert "script-src 'self';" in r.headers["content-security-policy"] and "<script>" not in r.text


def test_errors_are_pages_not_json(client, conn):
    r = client.get("/no/such/page")
    assert r.status_code == 404 and r.headers["content-type"].startswith("text/html") and "find that page" in r.text
    cid, uid = customer_user(conn)
    login(client, conn, uid)
    oid = order(conn, "return_in_window", cid)
    r = post(client, f"/orders/{oid}/help", {}, page=f"/orders/{oid}/help")              # a broken form
    assert r.status_code == 422 and r.headers["content-type"].startswith("text/html") and "missing something" in r.text
    # No request type chosen: the form comes back with the customer's words kept and says what to fix.
    r = post(client, f"/orders/{oid}/help", {"key": "k", "message": "They don't fit"}, page=f"/orders/{oid}/help")
    assert r.status_code == 422 and "Choose what the request is about." in r.text and "They don&#39;t fit" in r.text


@pytest.mark.parametrize("target, lands_on", [
    ("/tickets/5", "/tickets/5"), ("//evil.example", "/orders"), ("/\\evil.example", "/orders"),
    ("https://evil.example/", "/orders"), ("orders", "/orders")])
def test_sign_in_only_returns_to_pages_on_this_site(client, conn, target, lands_on):
    _, uid = customer_user(conn)
    email = conn.execute("UPDATE app_users SET password_hash = %s WHERE user_id = %s RETURNING email",
                         (hash_password(PASSWORD), uid)).fetchone()[0]
    client.cookies.clear()
    r = client.post("/login", data={"email": email, "password": PASSWORD, "next": target, "csrf": csrf(client)})
    assert r.headers["location"] == lands_on


def test_posts_need_the_session_csrf_token(client, conn):
    cid, uid = customer_user(conn)
    login(client, conn, uid)
    oid = order(conn, "return_in_window", cid)
    r = client.post(f"/orders/{oid}/help", data={"intent": "return", "key": "k", "accurate": "true"})
    assert r.status_code == 403


def test_orders_show_only_the_customers_own(client, conn):
    cid, uid = customer_user(conn)
    other, _ = customer_user(conn)
    mine = order(conn, "damage_electronics_day14", cid)
    theirs = order(conn, "return_in_window", other)
    login(client, conn, uid)
    page = client.get("/orders").text
    assert f"Order #{mine}" in page and "Wireless headphones" in page and f"#{theirs}" not in page
    assert client.get(f"/orders/{theirs}/help").status_code == 404


# --------------------------------------------------------------------------- customer requests


def test_return_form_is_decided_paid_and_idempotent(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "return_in_window", cid)
    login(client, conn, uid)
    form = {"intent": "return", "message": "Wrong colour, never used", "lines": "1", "remedy": "refund",
            "key": "abc123", "attested_unused": "true", "attested_packaging": "true", "accurate": "true"}
    tid = ticket_from(post(client, f"/orders/{oid}/help", form, page=f"/orders/{oid}/help"))
    page = client.get(f"/tickets/{tid}").text
    assert "Your refund of R$ 94.50 was issued" in page and "Why this was approved" in page and "POL-01" in page
    assert ticket_from(post(client, f"/orders/{oid}/help", form, page=f"/orders/{oid}/help")) == tid   # same key
    assert conn.execute("SELECT status FROM refund_transactions WHERE ticket_id = %s", (tid,)).fetchone()[0] == "succeeded"

    other_cid, other_uid = customer_user(conn)
    login(client, conn, other_uid)
    assert client.get(f"/tickets/{tid}").status_code == 404


def test_damage_without_photos_waits_then_uploads_decide(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "damage_electronics_day14", cid)
    login(client, conn, uid)
    form = {"intent": "damage", "message": "Cracked ear cup", "lines": "1", "remedy": "refund", "key": "dmg1",
            "accurate": "true"}
    tid = ticket_from(post(client, f"/orders/{oid}/help", form, page=f"/orders/{oid}/help"))
    assert "We need photos to decide" in client.get(f"/tickets/{tid}").text

    not_photo = post(client, f"/tickets/{tid}/evidence", files={"damage_photo": ("x.exe", b"MZ", "application/octet-stream")},
                     page=f"/tickets/{tid}")
    assert not_photo.status_code == 303 and "We need photos" in client.get(f"/tickets/{tid}").text
    photos = {"damage_photo": ("cracked.jpg", b"\xff\xd8" + b"0" * 2000, "image/jpeg"),
              "packaging_photo": ("box.jpg", b"\xff\xd8" + b"0" * 1000, "image/jpeg")}
    post(client, f"/tickets/{tid}/evidence", files=photos, page=f"/tickets/{tid}")
    page = client.get(f"/tickets/{tid}").text
    assert "Your refund of R$ 389.90 was issued" in page and "cracked.jpg" in page
    sizes = conn.execute("SELECT kind, size_bytes FROM ticket_evidence WHERE ticket_id = %s ORDER BY kind", (tid,)).fetchall()
    assert sizes == [("damage_photo", 2002), ("packaging_photo", 1002)]


def _jpeg(width: int, height: int, **save) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (width, height), (200, 40, 40)).save(out, "JPEG", **save)
    return out.getvalue()


def test_uploaded_photos_are_stored_shrunk_and_shown_only_to_the_right_people(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "damage_electronics_day14", cid)
    login(client, conn, uid)
    tid = ticket_from(post(client, f"/orders/{oid}/help", {
        "intent": "damage", "message": "Cracked ear cup", "lines": "1", "remedy": "refund", "key": "dmg2",
        "accurate": "true"}, page=f"/orders/{oid}/help"))
    camera = Image.Exif()
    camera[0x0110] = "Test camera"                                    # EXIF "Model"
    big = _jpeg(3000, 2000, exif=camera.tobytes())
    post(client, f"/tickets/{tid}/evidence", page=f"/tickets/{tid}", files={
        "damage_photo": ("cracked.jpg", big, "image/jpeg"),
        "packaging_photo": ("box.heic", b"not decodable here", "image/heic")})

    stored = conn.execute("""SELECT e.evidence_id, e.size_bytes, f.width, f.height, octet_length(f.image)
                             FROM ticket_evidence e JOIN ticket_evidence_files f USING (evidence_id)
                             WHERE e.ticket_id = %s""", (tid,)).fetchall()
    assert len(stored) == 1                                           # the HEIC keeps only its record
    eid, size, width, height, kept = stored[0]
    assert (size, width, height) == (len(big), 1600, 1067) and kept < len(big)

    page = client.get(f"/tickets/{tid}").text
    assert f'src="/evidence/{eid}/photo"' in page and "Also sent, name only: box.heic" in page
    photo = client.get(f"/evidence/{eid}/photo")
    assert photo.status_code == 200 and photo.headers["content-type"] == "image/jpeg"
    with Image.open(io.BytesIO(photo.content)) as img:
        assert img.size == (1600, 1067) and not img.getexif()        # no camera metadata kept

    _, other_uid = customer_user(conn)
    login(client, conn, other_uid)
    assert client.get(f"/evidence/{eid}/photo").status_code == 404
    login(client, conn, staff(conn, "agent"))
    assert client.get(f"/evidence/{eid}/photo").status_code == 200
    assert f'src="/evidence/{eid}/photo"' in client.get(f"/agent/tickets/{tid}").text
    assert client.get("/evidence/999999999/photo").status_code == 404


def test_shrink_flattens_transparency_and_refuses_what_it_cannot_read():
    out = io.BytesIO()
    Image.new("RGBA", (40, 30), (0, 0, 0, 0)).save(out, "PNG")
    copy = photos.shrink(out.getvalue())
    assert (copy.width, copy.height) == (40, 30)
    with Image.open(io.BytesIO(copy.data)) as img:
        assert img.format == "JPEG" and img.getpixel((5, 5))[0] > 240   # white, not black
    assert photos.shrink(b"\xff\xd8 not really a jpeg") is None


def test_verification_button_rechecks_a_waiting_refund(client, conn):
    cid, uid = customer_user(conn, verified=(True, False))
    oid = order(conn, "high_value", cid)
    login(client, conn, uid)
    form = {"intent": "lost_shipment", "remedy": "refund", "key": "hv1", "accurate": "true"}
    tid = ticket_from(post(client, f"/orders/{oid}/help", dict(form, intent="return", attested_unused="true",
                                                                attested_packaging="true", lines="1"),
                           page=f"/orders/{oid}/help"))
    page = client.get(f"/tickets/{tid}").text
    assert "Confirm your phone to continue" in page and "Confirm your email" not in page
    r = post(client, "/account/verify", {"what": "phone", "back": f"/tickets/{tid}"}, page=f"/tickets/{tid}")
    assert r.headers["location"] == f"/tickets/{tid}"
    assert "Your refund of R$ 1,240.00 was issued" in client.get(f"/tickets/{tid}").text


def test_read_my_message_prefills_the_form(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "damage_electronics_day14", cid)
    login(client, conn, uid)
    client.app.state.llm = FakeLLM([Reply('{"intent": "damage", "order_id": %d, "item_mentioned": "headphones", '
                                          '"remedy_requested": "replacement", "confidence": 0.9}' % oid)])
    page = post(client, f"/orders/{oid}/help/read", {"message": "headphones cracked", "key": "r1"},
                page=f"/orders/{oid}/help").text
    assert "This reads as a damaged-item claim" in page
    assert re.search(r'value="damage"\s+checked', page) and re.search(r'value="replacement"\s+checked', page)


@pytest.mark.parametrize("reply, says", [
    (None, "The assistant isn't available right now"),                   # the model call failed
    ('{"intent": "other", "order_id": null, "confidence": 0.4}', "I couldn't tell what kind of request"),
])
def test_read_my_message_says_why_it_could_not_fill_the_form(client, conn, reply, says):
    cid, uid = customer_user(conn)
    oid = order(conn, "damage_electronics_day14", cid)
    login(client, conn, uid)
    client.app.state.llm = FakeLLM([Reply(reply)] if reply else [], fail=reply is None)
    page = post(client, f"/orders/{oid}/help/read", {"message": "my headphones arrived damaged", "key": "r2"},
                page=f"/orders/{oid}/help").text
    assert says in page


@pytest.mark.parametrize("scenario, offered, example", [
    ("in_transit", {"lost_shipment", "order_status"}, "When will my yoga mat arrive?"),
    ("damage_electronics_day14", {"damage", "return", "disputed_delivery", "order_status"},
     "The wireless headphones arrived damaged"),
])
def test_the_help_form_offers_only_what_fits_the_order(client, conn, scenario, offered, example):
    cid, uid = customer_user(conn)
    oid = order(conn, scenario, cid)
    login(client, conn, uid)
    page = client.get(f"/orders/{oid}/help").text
    assert set(re.findall(r'name="intent" value="(\w+)"', page)) == offered
    assert example in page


def test_read_my_message_explains_a_claim_the_order_is_not_ready_for(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "in_transit", cid)
    login(client, conn, uid)
    client.app.state.llm = FakeLLM([Reply('{"intent": "damage", "order_id": null, "item_mentioned": "yoga mat", '
                                          '"confidence": 0.9}')])
    page = post(client, f"/orders/{oid}/help/read", {"message": "my yoga mat arrived torn", "key": "r3"},
                page=f"/orders/{oid}/help").text
    assert "this order hasn't been delivered yet (expected" in page
    assert not re.search(r'value="\w+"\s+checked', page.split("What is the request about?")[1].split("</fieldset>")[0])


def test_read_my_message_files_a_missing_package_by_what_tracking_says(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "disputed_delivery", cid)
    login(client, conn, uid)
    client.app.state.llm = FakeLLM([Reply('{"intent": "lost_shipment", "order_id": null, "confidence": 0.9}')])
    page = post(client, f"/orders/{oid}/help/read", {"message": "my grinder never came", "key": "r4"},
                page=f"/orders/{oid}/help").text
    assert re.search(r'value="disputed_delivery"\s+checked', page)


def test_read_my_message_points_to_the_order_that_has_the_item(client, conn):
    cid, uid = customer_user(conn)
    headphones = order(conn, "damage_electronics_day14", cid)
    mat = order(conn, "in_transit", cid)
    login(client, conn, uid)
    client.app.state.llm = FakeLLM([Reply('{"intent": "damage", "order_id": null, "item_mentioned": "headphones", '
                                          '"confidence": 0.9}')])
    page = post(client, f"/orders/{mat}/help/read", {"message": "My headphones arrived damaged.", "key": "r5"},
                page=f"/orders/{mat}/help").text
    assert f"this order is for the yoga mat. Order #{headphones} has the wireless headphones" in page
    assert f'href="/orders/{headphones}/help"' in page


def test_a_reply_on_a_decided_ticket_reaches_an_agent_and_gets_an_answer(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "return_expired", cid)
    login(client, conn, uid)
    tid = ticket_from(post(client, f"/orders/{oid}/help", {"intent": "return", "lines": "1", "key": "rd", "accurate": "true",
                                                           "attested_unused": "true", "attested_packaging": "true"},
                           page=f"/orders/{oid}/help"))
    assert conn.execute("SELECT status, outcome FROM support_tickets WHERE ticket_id = %s", (tid,)).fetchone() == (
        "resolved", "denied")
    post(client, f"/tickets/{tid}/reply", {"text": "I asked within the window by phone."}, page=f"/tickets/{tid}")

    login(client, conn, staff(conn, "agent"))
    queue = client.get("/agent/queue").text
    assert "Customer replies on other tickets" in queue and f"T-{tid}" in queue and "within the window by phone" in queue
    assert 'action="/agent/tickets/%d/reply"' % tid in client.get(f"/agent/tickets/{tid}").text
    r = post(client, f"/agent/tickets/{tid}/reply", {"message": "We checked: the call log shows no request."},
             page=f"/agent/tickets/{tid}")
    assert r.headers["location"] == "/agent/queue" and f'href="/agent/tickets/{tid}"' not in client.get("/agent/queue").text
    assert conn.execute("SELECT status, outcome FROM support_tickets WHERE ticket_id = %s", (tid,)).fetchone() == (
        "resolved", "denied")                                             # the decision doesn't change

    login(client, conn, uid)
    page = client.get(f"/tickets/{tid}").text
    assert "Support agent" in page and "call log shows no request" in page


def test_chat_proposes_and_the_customer_presses_submit(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "return_in_window", cid)
    login(client, conn, uid)
    client.app.state.llm = FakeLLM([Reply("", (ToolCall("submit_request", {
        "order_id": oid, "request_type": "return", "remedy": "refund"}),))])
    token = csrf(client, "/chat")
    r = client.post("/chat/messages", json={"message": "return my towels"}, headers={"X-CSRF-Token": token})
    body = r.json()
    card = body["proposal"]
    assert r.status_code == 200 and body["tool_calls"][0]["name"] == "submit_request"
    assert card["attest"] and card["ticket"] is None and "Bath towel set" in card["details"][1]
    assert conn.execute("SELECT count(*) FROM support_tickets WHERE customer_id = %s", (cid,)).fetchone()[0] == 0
    assert 'data-confirm' in client.get("/chat").text                  # the card survives a reload

    confirm = {"message_id": card["message_id"], "item_unused": True, "original_packaging": True}
    assert client.post("/chat/confirm", json=confirm).status_code == 403                    # no token
    done = client.post("/chat/confirm", json=confirm, headers={"X-CSRF-Token": token}).json()
    assert done["cards"][0]["label"] == "Approved" and done["text"].startswith("Good news: your refund of R$ ")
    tid = done["cards"][0]["ticket_id"]
    assert conn.execute("SELECT status::text FROM refund_transactions WHERE ticket_id = %s", (tid,)).fetchone() == (
        "succeeded",)
    page = client.get("/chat").text
    assert "return my towels" in page and f"T-{tid}" in page and "data-confirm" not in page

    # The agent sees both sides of the chat that led to the ticket, and nothing said after it.
    conversation = conn.execute("SELECT conversation_id FROM support_tickets WHERE ticket_id = %s", (tid,)).fetchone()[0]
    conn.execute("INSERT INTO messages (conversation_id, sender, body) VALUES (%s, 'customer', 'a later question')",
                 (conversation,))
    login(client, conn, staff(conn, "agent"))
    page = client.get(f"/agent/tickets/{tid}").text
    assert "Chat that led to this ticket" in page and "Assistant (AI)" in page
    assert "return my towels" in page and "Good news: your refund of R$ " in page and "a later question" not in page

    other, other_uid = customer_user(conn)
    login(client, conn, other_uid)
    r = client.post("/chat/confirm", json=confirm, headers={"X-CSRF-Token": csrf(client, "/chat")})
    assert r.status_code == 404                                          # someone else's proposal


# --------------------------------------------------------------------------- agents


def test_agent_queue_workspace_and_decision(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "disputed_delivery", cid)
    login(client, conn, uid)
    tid = ticket_from(post(client, f"/orders/{oid}/help", {
        "intent": "disputed_delivery", "message": "Front desk has nothing", "remedy": "reshipment", "key": "dd1",
        "accurate": "true"}, files={"delivery_photo": ("lobby.jpg", b"\xff\xd8" + b"1" * 500, "image/jpeg")},
        page=f"/orders/{oid}/help"))
    assert "A support agent is reviewing this" in client.get(f"/tickets/{tid}").text

    login(client, conn, staff(conn, "agent"))
    queue = client.get("/agent/queue").text
    # Staff see why the rules escalated it, in an agent's words, not the sentence written to the customer.
    assert f"T-{tid}" in queue and "Customer says it never arrived, but tracking says delivered" in queue
    assert f"T-{tid}" in client.get("/agent/queue?reason=DELIVERY_DISPUTE").text
    page = client.get(f"/agent/tickets/{tid}").text
    assert "Front desk has nothing" in page and "Your decision" in page and "POL-10" in page
    assert "What the customer was told" in page

    post(client, f"/agent/tickets/{tid}/decide", {"action": "approve", "message": "Sure"}, page=f"/agent/tickets/{tid}")
    assert conn.execute("SELECT status FROM support_tickets WHERE ticket_id = %s", (tid,)).fetchone()[0] == "escalated"
    post(client, f"/agent/tickets/{tid}/decide", {"action": "ask", "message": "Which entrance?",
                                                   "note": "Lobby cameras may help"}, page=f"/agent/tickets/{tid}")
    page = client.get(f"/agent/tickets/{tid}").text
    assert "Which entrance?" in page and "Lobby cameras may help" in page
    post(client, f"/agent/tickets/{tid}/decide", {"action": "replacement", "message": "x"}, page=f"/agent/tickets/{tid}")
    assert "A replacement isn&#39;t one of the outcomes for disputed delivery requests" in client.get(
        f"/agent/tickets/{tid}").text
    r = post(client, f"/agent/tickets/{tid}/decide", {"action": "reshipment", "message": "We'll send it again.",
                                                       "note": "Carrier trace opened"}, page=f"/agent/tickets/{tid}")
    assert r.headers["location"] == "/agent/queue"
    assert conn.execute("SELECT status, outcome, remedy_granted FROM support_tickets WHERE ticket_id = %s",
                        (tid,)).fetchone() == ("resolved", "approved", "reshipment")
    post(client, f"/agent/tickets/{tid}/decide", {"action": "deny", "message": "No"}, page=f"/agent/tickets/{tid}")
    assert f"T-{tid} is already decided, so nothing was changed" in client.get(f"/agent/tickets/{tid}").text

    login(client, conn, uid)
    page = client.get(f"/tickets/{tid}").text
    assert "We'll send your order again" in page and "Which entrance?" in page
    assert "Carrier trace opened" not in page and "Lobby cameras" not in page


def test_audit_log_and_trace(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "return_expired", cid)
    login(client, conn, uid)
    tid = ticket_from(post(client, f"/orders/{oid}/help", {
        "intent": "return", "lines": "1", "key": "exp1", "accurate": "true", "attested_unused": "true",
        "attested_packaging": "true"}, page=f"/orders/{oid}/help"))
    login(client, conn, staff(conn, "manager"))
    log = client.get(f"/audit?number={tid}").text
    assert f"T-{tid}" in log and "Denied" in log and "POL-01" in log
    assert f"T-{tid}" in client.get("/audit?outcome=denied&policy=POL-01&by=rules").text
    assert f"T-{tid}" not in client.get("/audit?outcome=approved&number=%d" % tid).text
    for odd in ("99999999999", "٣٤", "T-", "#"):     # too big for integer, Arabic digits, no digits
        assert client.get("/audit", params={"number": odd}).status_code == 200
    trace = client.get(f"/audit/tickets/{tid}").text
    assert "How this decision was made" in trace and "FOR UPDATE" in trace and "Return window" in trace


# --------------------------------------------------------------------------- managers (run last)


def test_manager_saves_a_policy_version_and_resolves_the_holiday_conflict(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "holiday_conflict", cid)
    login(client, conn, uid)
    tid = ticket_from(post(client, f"/orders/{oid}/help", {
        "intent": "return", "lines": "1", "key": "hol1", "accurate": "true", "attested_unused": "true",
        "attested_packaging": "true"}, page=f"/orders/{oid}/help"))
    assert conn.execute("SELECT escalation_code FROM support_tickets WHERE ticket_id = %s", (tid,)).fetchone()[0] == "POLICY_CONFLICT"

    login(client, conn, staff(conn, "manager"))
    # Policies opens on the standard return window, and the conflict shows there too.
    home = client.get("/manager/policies", follow_redirects=False)
    assert home.headers["location"] == "/manager/policies/POL-01"
    assert f"T-{tid}" in client.get("/manager/policies/POL-01").text
    page = client.get("/manager/policies/POL-08").text
    assert "Unresolved conflict with POL-01" in page and f"T-{tid}" in page
    assert page.index("Period starts") < page.index("Period ends") < page.index("Return window")

    r = post(client, "/manager/precedence", {"choice": "a"}, page="/manager/policies/POL-08")
    assert r.status_code == 303
    assert conn.execute("SELECT status, outcome FROM support_tickets WHERE ticket_id = %s", (tid,)).fetchone() == (
        "resolved", "approved")
    assert conn.execute("SELECT status::text FROM refund_transactions WHERE ticket_id = %s",
                        (tid,)).fetchall() == [("succeeded",)]          # the re-check's refund is paid
    try:
        body = conn.execute("""SELECT v.body FROM policy_versions v JOIN policies p USING (policy_id)
                               WHERE p.code = 'POL-02' AND v.is_active""").fetchone()[0]
        bad = post(client, "/manager/policies/POL-02", {"body": body, "param_window_days": "0",
                                                         "param_auto_approve_limit": "500",
                                                         "param_required_evidence": ["damage_photo", "packaging_photo"]},
                   page="/manager/policies/POL-02")
        assert bad.status_code == 303
        assert "Not saved" in client.get("/manager/policies/POL-02").text
        post(client, "/manager/policies/POL-02", {"body": body, "param_window_days": "400", "param_auto_approve_limit": "500",
                                                  "param_required_evidence": ["damage_photo", "packaging_photo"]},
             page="/manager/policies/POL-02")
        assert "window_days must be between 1 and 365" in client.get("/manager/policies/POL-02").text
        post(client, "/manager/policies/POL-02", {"body": body, "param_window_days": "10", "param_auto_approve_limit": "600",
                                                  "param_required_evidence": ["damage_photo", "packaging_photo"]},
             page="/manager/policies/POL-02")
        page = client.get("/manager/policies/POL-02").text
        assert "Version 2" in page and "Save as version 3" in page and "Damage claim window: 10 days" in page
    finally:
        post(client, "/manager/precedence", {"choice": "escalate"}, page="/manager/policies/POL-08")
        post(client, "/manager/policies/POL-02", {"body": body, "param_window_days": "7", "param_auto_approve_limit": "500",
                                                  "param_required_evidence": ["damage_photo", "packaging_photo"]},
             page="/manager/policies/POL-02")
    params = conn.execute("""SELECT v.params FROM policy_versions v JOIN policies p USING (policy_id)
                             WHERE p.code = 'POL-02' AND v.is_active""").fetchone()[0]
    assert params["window_days"] == 7 and params["auto_approve_limit"] == 500


def test_the_models_reading_is_recorded_from_the_session(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "damage_electronics_day14", cid)
    login(client, conn, uid)
    client.app.state.llm = FakeLLM([Reply('{"intent": "damage", "order_id": %d, "remedy_requested": "refund", '
                                          '"confidence": 0.93}' % oid)])
    post(client, f"/orders/{oid}/help/read", {"message": "cracked ear cup", "key": "rd1"}, page=f"/orders/{oid}/help")
    tid = ticket_from(post(client, f"/orders/{oid}/help", {"intent": "damage", "lines": "1", "remedy": "refund",
                                                            "key": "rd1", "accurate": "true", "message": "cracked ear cup"},
                           page=f"/orders/{oid}/help"))
    trace = conn.execute("SELECT rule_trace FROM audit_events WHERE ticket_id = %s AND action = 'classified'",
                         (tid,)).fetchone()[0]
    assert trace["intent"] == "damage" and trace["confidence"] == 0.93 and trace["source"] == "request_form"
    assert "Read as a damaged-item claim" in client.get(f"/tickets/{tid}").text


def test_a_database_built_before_a_setting_was_retired_still_saves(client, conn):
    """Neon's POL-08 still carries base_window_days; the form hides it and keeps it."""
    active = """SELECT v.policy_version_id, v.body, v.params FROM policy_versions v JOIN policies p USING (policy_id)
                WHERE p.code = 'POL-08' AND v.is_active"""
    original, body, params = conn.execute(active).fetchone()
    conn.execute("""UPDATE policy_versions SET params = params || '{"base_window_days": 30}'
                    WHERE policy_version_id = %s""", (original,))
    try:
        login(client, conn, staff(conn, "manager"))
        assert "param_base_window_days" not in client.get("/manager/policies/POL-08").text
        form = {"body": body, "param_window_days": "20", "param_period_start": "thanksgiving", "param_period_end": "12-31"}
        post(client, "/manager/policies/POL-08", form, page="/manager/policies/POL-08")
        assert "can&#39;t be shorter than the standard window (30 days, POL-01)" in client.get("/manager/policies/POL-08").text
        post(client, "/manager/policies/POL-08", dict(form, param_window_days="50"), page="/manager/policies/POL-08")
        saved = conn.execute(active).fetchone()[2]
        assert saved["window_days"] == 50 and saved["base_window_days"] == 30
    finally:
        conn.execute("""UPDATE policy_versions SET is_active = false
                        WHERE policy_id = (SELECT policy_id FROM policies WHERE code = 'POL-08')""")
        conn.execute("UPDATE policy_versions SET is_active = true WHERE policy_version_id = %s", (original,))
        conn.execute("UPDATE policy_versions SET params = %s WHERE policy_version_id = %s", (Jsonb(params), original))


def test_how_it_works_is_public_and_counts_from_the_database(client, conn):
    client.cookies.clear()
    page = client.get("/how-it-works")
    assert page.status_code == 200 and "The rules engine decides, in real time" in page.text
    assert re.search(r"[\d,]+ decided by the rules", page.text) and "policy vectors" in page.text
    assert 'href="/how-it-works"' in client.get("/login").text


def test_a_package_that_is_not_late_enough_is_not_offered_as_lost(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "in_transit", cid)
    login(client, conn, uid)
    page = client.get(f"/orders/{oid}/help").text
    assert re.search(r'value="lost_shipment"\s+disabled', page) and "You can report it lost from" in page
    # The chat can still send one; the ticket then says when to try again instead of "can't approve".
    tid = ticket_from(post(client, f"/orders/{oid}/help", {"intent": "lost_shipment", "remedy": "refund",
                                                            "key": "early1", "accurate": "true"},
                           page=f"/orders/{oid}/help"))
    ticket = client.get(f"/tickets/{tid}").text
    assert "It's too early to report this package lost" in ticket and "can't approve" not in ticket


def test_queue_reasons_are_written_for_agents():
    from supportflow.web.format import queue_reason
    assert queue_reason([{"rule": "auto_limit", "found": "R$ 612.40 of R$ 500.00"}]) == \
        "Claim of R$ 612.40 is over the R$ 500.00 automatic limit"
    assert queue_reason([{"rule": "window", "found": "holiday order (bought December 7, 2026), day 38: "
                                                     "POL-01 allows 30, POL-08 allows 45"}]).startswith("Holiday order")
    assert queue_reason([{"rule": "repeat", "found": "earlier request T-12 within 30 days"}]) == \
        "Another refund request (T-12) in the last 30 days"
    assert queue_reason([{"rule": "new_rule", "label": "Something new", "found": "x"}]) == "Something new: x"
    assert queue_reason(None) == ""


def test_policy_codes_link_to_the_published_policies(client):
    page = client.get("/policies").text
    assert 'id="POL-03"' in page and "Lost shipments" in page
    from supportflow.web.format import policy_links
    html = str(policy_links("Returns end on day 30 (POL-01). <b>"))
    assert '<a class="pol-ref" href="/policies#POL-01" title="Standard return window">POL-01</a>' in html
    assert "&lt;b&gt;" in html and str(policy_links("POL-99")) == "POL-99"


def test_policy_versions_list_their_settings_in_words():
    from supportflow.web.views.manager import describe_settings
    assert describe_settings({"window_days": 45, "period_end": "12-31", "period_start": "thanksgiving"}) == \
        ["Period starts: Thanksgiving Day", "Period ends: December 31", "Return window: 45 days"]
    assert describe_settings({"auto_approve_limit": 500, "required_evidence": ["damage_photo", "packaging_photo"]}) == \
        ["Automatic approval limit: R$ 500.00", "Required evidence: photo of the damage, photo of the packaging"]


def test_an_agents_question_is_put_in_front_of_the_customer(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "damage_over_limit", cid)
    login(client, conn, uid)
    photos = {"damage_photo": ("d.jpg", b"\xff\xd8" + b"1" * 500, "image/jpeg"),
              "packaging_photo": ("p.jpg", b"\xff\xd8" + b"2" * 500, "image/jpeg")}
    tid = ticket_from(post(client, f"/orders/{oid}/help", {"intent": "damage", "remedy": "refund", "lines": "1",
                                                            "key": "q1", "accurate": "true"}, files=photos,
                           page=f"/orders/{oid}/help"))
    login(client, conn, staff(conn, "agent"))
    post(client, f"/agent/tickets/{tid}/decide", {"action": "ask", "message": "Can you send a closer photo?"},
         page=f"/agent/tickets/{tid}")
    login(client, conn, uid)
    page = client.get(f"/tickets/{tid}").text
    assert "The support agent has a question for you" in page and "Can you send a closer photo?" in page
    assert "Reply needed" in client.get("/tickets").text and "Reply needed" in client.get("/orders").text
    # A photo alone answers it; the agent sees the file, and the question is no longer open.
    r = post(client, f"/tickets/{tid}/reply", {"text": ""}, files={"photo": ("close.jpg", b"\xff\xd8" + b"3" * 500,
                                                                             "image/jpeg")}, page=f"/tickets/{tid}")
    assert r.status_code == 303
    page = client.get(f"/tickets/{tid}").text
    assert "has a question for you" not in page and "close.jpg" in page and "Reply needed" not in client.get("/tickets").text


def test_items_that_cant_be_returned_are_not_offered_as_returns(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "non_returnable_perishable", cid)
    login(client, conn, uid)
    page = client.get(f"/orders/{oid}/help").text
    assert re.search(r'value="return"\s+disabled', page) and "This item can't be returned" in page
    assert not re.search(r'value="damage"\s+disabled', page)


def test_product_names_keep_their_capitals_mid_sentence():
    from supportflow.web.format import lower_first
    assert lower_first("Gift card R$ 100") == "gift card R$ 100"
    assert lower_first(["Pillow pair", "Watch gift set"]) == lower_first("Pillow pair, Watch gift set") == \
        "pillow pair, watch gift set"


def test_sending_the_same_request_again_returns_the_open_one(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "return_in_window", cid)
    login(client, conn, uid)
    form = {"intent": "return", "remedy": "refund", "lines": "1", "accurate": "true"}     # not confirmed: to an agent
    first = ticket_from(post(client, f"/orders/{oid}/help", dict(form, key="s1"), page=f"/orders/{oid}/help"))
    page = client.get(f"/orders/{oid}/help").text
    assert "You already have an open request on this order" in page and f"T-{first}" in page
    again = post(client, f"/orders/{oid}/help", dict(form, key="s2"), page=f"/orders/{oid}/help")
    assert ticket_from(again) == first
    assert "nothing new was sent" in client.get(f"/tickets/{first}").text
    assert conn.execute("SELECT count(*) FROM support_tickets WHERE order_id = %s", (oid,)).fetchone()[0] == 1
    assert "Request: with an agent" in client.get("/orders").text


def test_a_delivery_dispute_takes_where_the_customer_looked(client, conn):
    cid, uid = customer_user(conn)
    oid = order(conn, "disputed_delivery", cid)
    login(client, conn, uid)
    tid = ticket_from(post(client, f"/orders/{oid}/help", {"intent": "disputed_delivery", "remedy": "reshipment",
                                                            "key": "dd", "accurate": "true"}, page=f"/orders/{oid}/help"))
    page = client.get(f"/tickets/{tid}").text
    assert "Tell us where you looked" in page and 'name="details"' in page
    post(client, f"/tickets/{tid}/evidence", {"details": "Asked the front desk and two neighbors"},
         files={"delivery_photo": ("door.jpg", b"\xff\xd8" + b"1" * 500, "image/jpeg")}, page=f"/tickets/{tid}")
    login(client, conn, staff(conn, "agent"))
    page = client.get(f"/agent/tickets/{tid}").text
    assert "Asked the front desk and two neighbors" in page and "delivery_description</td>" not in page


def test_a_refused_agent_decision_keeps_what_the_agent_wrote(client, conn):
    cid, _ = customer_user(conn)
    oid = order(conn, "unknown_category", cid)
    tid = submit(conn, NewRequest(cid, "return", "w1", oid, line_nos=(1,), remedy="refund", attested_unused=True,
                                  attested_packaging=True)).ticket_id
    login(client, conn, staff(conn, "agent"))
    r = post(client, f"/agent/tickets/{tid}/decide", {"message": "It's a toy set, returnable."}, page=f"/agent/tickets/{tid}")
    assert r.status_code == 303
    page = client.get(f"/agent/tickets/{tid}").text
    assert "Choose what to do with the ticket." in page and "It&#39;s a toy set, returnable." in page
    assert "isn't a ticket or order number" in client.get("/audit?number=abc").text
    assert "isn't a ticket or order number" not in client.get(f"/audit?number=T-{tid}").text


def test_saved_approval_reasons_show_the_deciding_rule_first(client, conn):
    """Approvals saved before the engine listed the deciding rule first read the same as new ones."""
    cid, uid = customer_user(conn)
    oid = order(conn, "return_in_window", cid)
    tid = submit(conn, NewRequest(cid, "return", "old1", oid, line_nos=(1,), remedy="refund", attested_unused=True,
                                  attested_packaging=True)).ticket_id
    body = conn.execute("SELECT body FROM ticket_notes WHERE ticket_id = %s AND kind = 'customer_facing_reason'",
                        (tid,)).fetchone()[0].split("\n")
    category = next(line for line in body if "non-returnable list" in line)
    conn.execute("UPDATE ticket_notes SET body = %s WHERE ticket_id = %s AND kind = 'customer_facing_reason'",
                 ("\n".join([category] + [line for line in body if line != category]), tid))     # the old order
    login(client, conn, uid)
    page = client.get(f"/tickets/{tid}").text
    why = re.findall(r"<li>(.*?)</li>", page.split("Why this was approved")[1])
    assert why[0].startswith("You asked on day") and "POL-06" in why[-2] and "Shipping (" not in " ".join(why)


def test_a_waiting_dispute_needs_details_not_photos(client, conn):
    from supportflow.web.format import ticket_badge
    assert ticket_badge("evidence_pending", None, "disputed_delivery") == ("Needs details", "warn")
    assert ticket_badge("evidence_pending", None, "damage") == ("Needs photos", "warn")
    cid, uid = customer_user(conn)
    oid = order(conn, "disputed_delivery", cid)
    login(client, conn, uid)
    tid = ticket_from(post(client, f"/orders/{oid}/help", {"intent": "disputed_delivery", "remedy": "reshipment",
                                                            "key": "nd", "accurate": "true"}, page=f"/orders/{oid}/help"))
    for page in (f"/tickets/{tid}", "/tickets", "/orders"):
        text = client.get(page).text
        assert "Needs details" in text or "Request: needs details" in text, page
        assert "Needs photos" not in text and "needs photos" not in text, page
    assert 'class="wide-only">Order</th>' in client.get("/tickets").text
