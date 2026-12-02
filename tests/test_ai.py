"""Gemini layer tests with a scripted fake model: no key or network needed.

What they pin down is what the server enforces, whatever the model says: tools only see the
signed-in customer's data, the rules engine decides and the server words the result,
submissions are idempotent, and every failure falls back to something that works.
"""

from __future__ import annotations

import json

import pytest

from supportflow.ai import (EMBED_DIM, CallContext, ChatAgent, FakeLLM, Reply, ToolCall, embed_policies,
                            embed_tickets, escalation_summary, fake_json, read_request, search_policies,
                            similar_tickets, summarize_ticket, copy_embeddings)
from supportflow.ai.agent import FALLBACK_TEXT, UNAVAILABLE, decision_message
from supportflow.decisions import submit

from .helpers import customer, order, request
from .test_rules import NOW

RETURN = dict(attested_unused=True, attested_packaging=True)
ORDERS = [{"order_id": 101, "purchased": "2026-12-20", "items": ["Wireless headphones"]},
          {"order_id": 102, "purchased": "2026-11-02", "items": ["Bath towel set"]}]


def calls(*pairs) -> Reply:
    return Reply("", tuple(ToolCall(name, args) for name, args in pairs))


def agent(conn, llm, cid) -> ChatAgent:
    return ChatAgent(conn, llm, cid, now=lambda: NOW)


# --------------------------------------------------------------------------- reading (no database)


def test_reading_returns_a_validated_request():
    llm = FakeLLM([fake_json({"intent": "damage", "order_id": 101, "item_mentioned": "headphones",
                              "remedy_requested": "refund", "confidence": 0.93})])
    r = read_request(llm, CallContext("intent"), "my headphones arrived cracked", ORDERS)
    assert (r.intent, r.order_id, r.remedy_requested, r.source) == ("damage", 101, "refund", "model")
    assert "101" in llm.seen[0]["system"] and llm.seen[0]["json_schema"]["required"][0] == "intent"


def test_reading_drops_an_order_the_customer_does_not_own():
    llm = FakeLLM([fake_json({"intent": "return", "order_id": 999, "confidence": 0.9})])
    assert read_request(llm, CallContext("intent"), "return order 999", ORDERS).order_id is None


@pytest.mark.parametrize("llm", [FakeLLM(fail=True), FakeLLM([Reply("not json")]),
                                 FakeLLM([fake_json({"intent": "refund_everything", "order_id": 101,
                                                     "confidence": 1})])])
def test_reading_falls_back_to_the_form(llm):
    r = read_request(llm, CallContext("intent"), "anything", ORDERS)
    assert (r.intent, r.order_id, r.source) == ("other", None, "fallback")


def test_summary_falls_back_to_a_template():
    text = escalation_summary(FakeLLM(fail=True), CallContext("summary"), customer_text="Box was empty",
                              intent="disputed_delivery", order_line="order 7 (Coffee grinder)",
                              escalation_code="DISPUTED_DELIVERY", reasons=["Tracking shows delivered."])
    assert text.startswith("Customer sent a disputed delivery request about order 7 (Coffee grinder).")
    assert "DISPUTED_DELIVERY" in text


def test_fake_embeddings_are_unit_vectors_and_share_words():
    a, b, c = FakeLLM().embed(CallContext("embedding"), ["damaged headphones", "headphones damaged in box",
                                                          "gift card balance"], task="RETRIEVAL_DOCUMENT")
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))  # noqa: E731
    assert len(a) == EMBED_DIM and abs(dot(a, a) - 1) < 1e-9
    assert dot(a, b) > dot(a, c)


def test_decision_message_uses_only_the_engine_output():
    from supportflow.decisions import TicketResult
    t = TicketResult(ticket_id=5, created=True, status="resolved", outcome="denied", intent="return",
                     remedy_granted=None, refund_kind=None, refund_amount=None, escalation_code=None,
                     respond_by=None, governing_policy="POL-01", policies=("POL-01",),
                     explanations=("Your return window ended on December 1.",))
    assert decision_message(t) == ("I'm sorry, this request can't be approved (ticket T-5).\n"
                                   "- Your return window ended on December 1.")


# --------------------------------------------------------------------------- chat agent (database)


def test_chat_return_is_decided_by_the_rules_and_worded_by_the_server(conn):
    cid = customer(conn)
    oid = order(conn, "return_in_window", cid)
    llm = FakeLLM([
        calls(("find_my_orders", {"product_words": "towel"})),
        calls(("get_order", {"order_id": oid})),
        calls(("submit_request", {"order_id": oid, "request_type": "return", "remedy": "refund",
                                  "item_unused": True, "original_packaging": True})),
        Reply("Great news, you get double your money back!"),     # never reached
    ])
    reply = agent(conn, llm, cid).respond(None, "I want to return the towels, unused and in the box")

    assert reply.ticket.outcome == "approved" and reply.ticket.refund_amount > 0
    assert reply.text == decision_message(reply.ticket) and "double" not in reply.text
    assert [c["name"] for c in reply.tool_calls] == ["find_my_orders", "get_order", "submit_request"]
    assert reply.tool_calls[0]["result"]["orders"][0]["order_id"] == oid
    assert reply.tool_calls[1]["result"]["items"][0]["product"] == "Bath towel set"

    channel, conv, text = conn.execute("""
        SELECT t.channel, t.conversation_id, n.body FROM support_tickets t
        JOIN ticket_notes n ON n.ticket_id = t.ticket_id AND n.kind = 'customer_request'
        WHERE t.ticket_id = %s""", (reply.ticket.ticket_id,)).fetchone()
    assert (channel, conv) == ("chat", reply.conversation_id) and "towels" in text

    msgs = conn.execute("SELECT sender, tool_calls FROM messages WHERE conversation_id = %s ORDER BY message_id",
                        (reply.conversation_id,)).fetchall()
    assert [m[0] for m in msgs] == ["customer", "assistant"]
    assert [c["name"] for c in msgs[1][1]] == ["find_my_orders", "get_order", "submit_request"]
    logged = conn.execute("""SELECT purpose, ok FROM llm_calls WHERE conversation_id = %s""",
                          (reply.conversation_id,)).fetchall()
    assert logged == [("agent_turn", True)] * 3


def test_tools_only_see_the_signed_in_customer(conn):
    me, other = customer(conn), customer(conn)
    theirs = order(conn, "return_in_window", other)
    bot = agent(conn, FakeLLM(), me)
    bot.conversation_id = bot._conversation(None, NOW)

    assert bot.run_tool(ToolCall("get_order", {"order_id": theirs})) == {
        "error": "No order with that number on this account."}
    assert bot.run_tool(ToolCall("get_order", {"order_id": 10**8})) == {
        "error": "No order with that number on this account."}
    assert bot.run_tool(ToolCall("find_my_orders", {}))["orders"] == []
    injected = bot.run_tool(ToolCall("get_order", {"order_id": theirs, "customer_id": other}))
    assert "bad arguments" in injected["error"]
    assert bot.run_tool(ToolCall("delete_order", {}))["error"] == "unknown tool delete_order"

    denied = bot.run_tool(ToolCall("submit_request", {"order_id": theirs, "request_type": "return"}))
    assert denied["outcome"] == "denied"
    assert not any("Bath towel" in e for e in denied["explanations"])
    with pytest.raises(PermissionError):
        agent(conn, FakeLLM(), other).respond(bot.conversation_id, "show me this chat")


def test_repeated_submit_makes_one_ticket(conn):
    cid = customer(conn)
    oid = order(conn, "return_in_window", cid)
    args = {"order_id": oid, "request_type": "return", "item_unused": True, "original_packaging": True}
    llm = FakeLLM([calls(("submit_request", args), ("submit_request", args))])
    reply = agent(conn, llm, cid).respond(None, "return it please")
    first, second = (c["result"]["ticket_id"] for c in reply.tool_calls)
    assert first == second
    assert conn.execute("SELECT count(*) FROM support_tickets WHERE customer_id = %s", (cid,)).fetchone()[0] == 1


def test_second_turn_sends_the_stored_history(conn):
    cid = customer(conn)
    llm = FakeLLM([Reply("Which order is it about?"), Reply("Thanks, let me look.")])
    bot = agent(conn, llm, cid)
    first = bot.respond(None, "My package is late")
    bot.respond(first.conversation_id, "The yoga mat")
    sent = llm.seen[1]["turns"]
    assert [(t.role, t.text) for t in sent] == [("user", "My package is late"),
                                                ("model", "Which order is it about?"),
                                                ("user", "The yoga mat")]


def test_model_failure_and_runaway_loops_fall_back(conn):
    cid = customer(conn)
    down = agent(conn, FakeLLM(fail=True), cid).respond(None, "hello")
    assert down.fallback and down.text == UNAVAILABLE
    assert conn.execute("SELECT ok FROM llm_calls WHERE conversation_id = %s",
                        (down.conversation_id,)).fetchall() == [(False,)]
    assert agent(conn, None, cid).respond(None, "hello").text == UNAVAILABLE

    loop = agent(conn, FakeLLM([calls(("my_tickets", {}))] * 6), cid).respond(None, "tickets?")
    assert loop.text == FALLBACK_TEXT and len(loop.tool_calls) == 6


def test_escalation_from_chat_gets_an_agent_summary(conn):
    cid = customer(conn)
    oid = order(conn, "holiday_conflict", cid)
    llm = FakeLLM([calls(("submit_request", {"order_id": oid, "request_type": "return", **{
                       "item_unused": True, "original_packaging": True}})),
                   Reply("Customer wants to return a toy kitchen bought for the holidays; POL-08 and "
                         "POL-01 disagree on day 38.")])
    reply = agent(conn, llm, cid).respond(None, "return the toy kitchen")
    assert reply.ticket.status == "escalated"
    assert "with a support agent" in reply.text
    note = conn.execute("SELECT body FROM ticket_notes WHERE ticket_id = %s AND kind = 'ai_summary'",
                        (reply.ticket.ticket_id,)).fetchall()
    assert len(note) == 1 and "POL-08" in note[0][0]
    assert llm.seen[-1]["purpose"] == "summary"
    assert summarize_ticket(conn, llm, reply.ticket.ticket_id) is None      # only once


def test_talk_to_agent_opens_an_escalated_ticket(conn):
    cid = customer(conn)
    llm = FakeLLM([calls(("talk_to_agent", {"summary": "wants to change the delivery address"}))])
    reply = agent(conn, llm, cid).respond(None, "Can I change my address?")
    assert (reply.ticket.intent, reply.ticket.status) == ("other", "escalated")
    summary = conn.execute("SELECT body FROM ticket_notes WHERE ticket_id = %s AND kind = 'ai_summary'",
                           (reply.ticket.ticket_id,)).fetchone()[0]
    assert summary.startswith("Customer sent a other request")   # fake had no reply left: template


# --------------------------------------------------------------------------- pgvector


def test_policy_search_by_vector_and_by_keyword(conn):
    llm = FakeLLM()
    embed_policies(conn, llm)
    assert embed_policies(conn, llm) == 0                        # already embedded
    assert conn.execute("SELECT count(*), min(vector_dims(embedding)) FROM policy_embeddings").fetchone() == (
        10, EMBED_DIM)

    hits = search_policies(conn, llm, "my electronics item arrived damaged")
    assert len(hits) == 3 and all(h.method == "vector" for h in hits)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)

    keyword = search_policies(conn, None, "Can I return electronics after 20 days?")
    assert keyword[0].method == "keyword" and keyword[0].code == "POL-09"


def test_similar_tickets_use_ticket_embeddings(conn):
    cid = customer(conn)
    texts = ["My headphones arrived with a cracked ear cup", "The headphones ear cup is cracked",
             "Where is my yoga mat order"]
    ids = []
    for text in texts:
        oid = order(conn, "in_transit", cid)
        ids.append(submit(conn, request(cid, oid, "order_status", customer_text=text), now=NOW).ticket_id)
    embed_tickets(conn, FakeLLM(), progress=lambda _: None)
    assert embed_tickets(conn, FakeLLM(), progress=lambda _: None) == 0
    near = similar_tickets(conn, ids[0], k=2)
    assert ids[0] not in [s.ticket_id for s in near]
    assert near[0].ticket_id == ids[1] and near[0].text == texts[1]


def test_similar_tickets_group_the_same_wording(conn):
    cid = customer(conn)
    ids = [submit(conn, request(cid, order(conn, "in_transit", cid), "order_status",
                                customer_text=text), now=NOW).ticket_id
           for text in ["Where is my blender", "Is my blender coming?", "Is my blender coming?",
                        "Is my blender coming?"]]
    embed_tickets(conn, FakeLLM(), progress=lambda _: None)
    near = similar_tickets(conn, ids[0], k=3)
    same = [s for s in near if s.text == "Is my blender coming?"]
    assert len(same) == 1 and same[0].tickets == 3 and same[0].ticket_id == ids[3]


def test_tool_results_are_json_serializable(conn):
    cid = customer(conn)
    oid = order(conn, "partial_refund", cid)
    bot = agent(conn, FakeLLM(), cid)
    bot.conversation_id = bot._conversation(None, NOW)
    for call in (ToolCall("find_my_orders", {}), ToolCall("get_order", {"order_id": oid}),
                 ToolCall("my_tickets", {}), ToolCall("search_policies", {"question": "refund freight"})):
        json.dumps(bot.run_tool(call))


@pytest.mark.parametrize("question, expected", [
    ("my headphones arrived broken", "POL-02"),
    ("package never arrived", "POL-03"),
    ("it says delivered but I did not get it", "POL-10"),
    ("can I return chocolate", "POL-06"),
    ("how many refunds can I get", "POL-04"),
    ("I bought it for christmas, can I still return it", "POL-08"),
    ("where is my order", "POL-07"),
    ("Can I return electronics after 20 days?", "POL-09"),
])
def test_keyword_fallback_finds_the_right_policy(conn, question, expected):
    assert expected in [h.code for h in search_policies(conn, None, question)]


def test_copy_embeddings_restores_vectors_by_text(conn):
    cid = customer(conn)
    first, second = (submit(conn, request(cid, order(conn, "in_transit", cid), "order_status",
                                          customer_text="Has my kettle shipped yet?"), now=NOW).ticket_id
                     for _ in range(2))
    embed_policies(conn, FakeLLM())
    embed_tickets(conn, FakeLLM(), progress=lambda _: None)
    vector = "SELECT embedding::text FROM ticket_embeddings WHERE ticket_id = %s"
    conn.execute("DELETE FROM ticket_embeddings WHERE ticket_id = %s", (second,))
    done = copy_embeddings(conn, conn)      # the first ticket's identical text still has a vector
    assert conn.execute(vector, (second,)).fetchone()[0] == conn.execute(vector, (first,)).fetchone()[0]
    assert done["policies"] == done["policy_versions"] and done["tickets"] >= 2
