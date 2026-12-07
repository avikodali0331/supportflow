"""Check that the model's words only state facts the database gave it.

The chat model writes its own replies except after a submission (those come from the rules
engine). Before a reply reaches the customer, `unsupported_claims` compares it with the
evidence: what the tools returned in this conversation, the customer's own messages and
today's date. A claim the evidence doesn't contain is reported, and the agent has the model
rewrite the reply once, then answers from the records itself (supportflow/ai/agent.py).

What is checked, in English and Portuguese:
- numbers, in digits or words: order and ticket numbers, prices, day counts, years
  (R$ 1,234.50 and R$ 1.234,50; "thirty days", "trinta dias");
- calendar dates: "January 16", "16 de janeiro", 2027-01-16;
- policy codes: POL-01 must have come back from search_policies;
- statuses: "order 109806 was delivered", "has not shipped yet", "ticket 40213 was approved"
  must match that order's or ticket's record;
- product names (catalog names of two or more words): only products in the evidence;
- decision language: whether a request qualifies or will be approved or refunded, which only
  the rules engine decides.
Not checked: a status said without an order or ticket number before it, single-word or
translated product names, and the meaning of a policy paraphrase. The activity panel shows the
tool results each reply was based on.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Iterable

MONTHS = {
    **{m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                   "september", "october", "november", "december"], start=1)},
    **{m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov",
                                   "dec"], start=1)},
    **{m: i for i, m in enumerate(["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto",
                                   "setembro", "outubro", "novembro", "dezembro"], start=1)},
    "sept": 9, "marco": 3,
}
# "one"/"um"/"uma" are left out: they are mostly articles ("one of your orders").
NUMBER_WORDS = {
    **dict(zip(["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
                "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"],
               range(2, 21))),
    "thirty": 30, "forty": 40, "forty-five": 45, "fifty": 50, "sixty": 60, "ninety": 90, "hundred": 100,
    "dois": 2, "duas": 2, "três": 3, "tres": 3, "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8,
    "nove": 9, "onze": 11, "doze": 12, "treze": 13, "catorze": 14, "quatorze": 14, "quinze": 15, "vinte": 20,
    "trinta": 30, "quarenta": 40, "cinquenta": 50, "sessenta": 60, "noventa": 90, "cem": 100,
}
ORDER_STATUS_WORDS = {"shipped": "shipped", "dispatched": "shipped", "enviado": "shipped", "enviada": "shipped",
                      "delivered": "delivered", "entregue": "delivered",
                      "canceled": "canceled", "cancelled": "canceled", "cancelado": "canceled", "cancelada": "canceled"}
TICKET_STATUS_WORDS = {"approved": "approved", "aprovado": "approved", "aprovada": "approved",
                       "denied": "denied", "declined": "denied", "rejected": "denied", "negado": "denied",
                       "negada": "denied", "recusado": "denied", "escalated": "escalated", "resolved": "resolved",
                       "resolvido": "resolved", "answered": "answered", "respondido": "answered"}

_MONTH = "|".join(sorted(MONTHS, key=len, reverse=True))
_MONTH_AFTER_DAY = "|".join(sorted(set(MONTHS) - {"may"}, key=len, reverse=True))   # not "item 1 may be..."
MONTH_DAY = re.compile(rf"\b({_MONTH})\.?\s+(\d{{1,2}})(?!\d)", re.IGNORECASE)
DAY_MONTH = re.compile(rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:de\s+|of\s+)?({_MONTH_AFTER_DAY})\b",
                       re.IGNORECASE)
ISO_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
# No tool returns a weekday, so one in a reply is the model's own calculation.
WEEKDAY = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
                     r"(?:segunda|terça|terca|quarta|quinta|sexta)-feira|sábado|sabado|domingo)\b", re.IGNORECASE)
NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)*")
NUMBER_WORD = re.compile(r"\b(" + "|".join(sorted(NUMBER_WORDS, key=len, reverse=True)) + r")\b", re.IGNORECASE)
POLICY = re.compile(r"\bPOL-\d+\b", re.IGNORECASE)
LIST_MARKER = re.compile(r"^[ \t]*\d+[.)](?=\s)", re.MULTILINE)     # "1. Find the order" is not a fact
ENTITY = re.compile(r"(?<![\w.,])\d{3,}(?![\d.,]\d)")
STATUS = re.compile(r"\b(" + "|".join([*ORDER_STATUS_WORDS, *TICKET_STATUS_WORDS]) + r")\b", re.IGNORECASE)
NEGATION = re.compile(r"\b(?:not|never|no|yet|não|nao|nunca|ainda)\b|n't\b", re.IGNORECASE)
CONDITION = re.compile(r"\b(?:once|when|after|if|until|unless|quando|depois|assim que|se|até)\b", re.IGNORECASE)
DECISION = re.compile(
    r"\b(eligible|ineligible|qualif(?:y|ies|ied)|guarantee[ds]?|will (?:be|get|receive) (?:approved|denied|"
    r"refunded|a refund|a replacement|reimbursed)|(?:is|are|be) (?:entitled|covered)|"
    r"eleg[ií]ve(?:l|is)|ser[aá] (?:aprovad|negad|reembolsad)|tem direito|garantid)", re.IGNORECASE)
# "whether it is eligible", "can't confirm if it qualifies": a decision word inside an open question
# asks, it doesn't promise. "if" counts only right after a verb of finding out (a bare "if" is a
# condition: "if it's sealed, you qualify"), and only a few words of the same clause may follow.
OPEN_QUESTION = re.compile(r"\b(?:whether|(?:ask|check|confirm|determin|know|see|tell|verif|(?:un)?clear|sure)\w*\s+if)"
                           r"\s+(?:[^\s.,;:!?–—]+\s+){0,6}$", re.IGNORECASE)


@dataclass
class Evidence:
    numbers: set[Decimal] = field(default_factory=set)
    dates: set[tuple[int, int]] = field(default_factory=set)     # (month, day)
    policies: set[str] = field(default_factory=set)
    orders: dict[int, dict] = field(default_factory=dict)        # order_id -> status, shipped, delivered
    tickets: dict[int, set[str]] = field(default_factory=dict)   # ticket_id -> its status and outcome
    text: str = ""                                               # everything, lower case, for names

    def add(self, text: str) -> None:
        self.text += "\n" + text.lower()
        for _, m, d in ISO_DATE.findall(text):
            self.dates.add((int(m), int(d)))
        for m, d in MONTH_DAY.findall(text):
            self.dates.add((MONTHS[m.lower()], int(d)))
        for d, m in DAY_MONTH.findall(text):
            self.dates.add((MONTHS[m.lower()], int(d)))
        self.policies.update(p.upper() for p in POLICY.findall(text))
        for token in NUMBER.findall(text):
            self.numbers.update(readings(token))
        self.numbers.update(Decimal(NUMBER_WORDS[w.lower()]) for w in NUMBER_WORD.findall(text))

    def add_record(self, obj) -> None:
        """Walk a tool result for the orders and tickets it describes."""
        if isinstance(obj, list):
            for item in obj:
                self.add_record(item)
        elif isinstance(obj, dict):
            if obj.get("ticket_id") is not None and (obj.get("status") or obj.get("outcome")):
                self.tickets.setdefault(int(obj["ticket_id"]), set()).update(
                    v for v in (obj.get("status"), obj.get("outcome")) if v)
            elif obj.get("order_id") is not None and obj.get("status"):
                facts = self.orders.setdefault(int(obj["order_id"]), {})
                facts["status"] = obj["status"]
                for key in ("shipped", "delivered"):
                    if obj.get(key):
                        facts[key] = obj[key]
            for value in obj.values():
                self.add_record(value)


def readings(token: str) -> set[Decimal]:
    """Every value a written number can mean: '1,234.50' (English) and '1.234,50' (Portuguese)
    are both 1234.5. Dates never arrive whole: the pattern stops at '-'."""
    out = set()
    for thousands, point in ((",", "."), (".", ",")):
        try:
            out.add(Decimal(token.replace(thousands, "").replace(point, ".")))
        except InvalidOperation:
            pass
    return out


def build_evidence(tool_results: list, customer_texts: list[str], today: date) -> Evidence:
    """`tool_results`: every tool result of the conversation (dicts, serialized here)."""
    ev = Evidence()
    for result in tool_results:
        ev.add(json.dumps(result, default=str, ensure_ascii=False))
        ev.add_record(result)
    for text in customer_texts:
        ev.add(text)
    ev.add(today.isoformat())
    ev.add(f"{today:%A}")
    return ev


def _order_has(facts: dict, status: str) -> bool:
    if status == "shipped":
        return facts.get("status") in ("shipped", "delivered") or bool(facts.get("shipped") or facts.get("delivered"))
    if status == "delivered":
        return facts.get("status") == "delivered" or bool(facts.get("delivered"))
    return facts.get("status") == status


def unsupported_claims(text: str, ev: Evidence, products: Iterable[str] = ()) -> list[str]:
    """The claims in `text` that the evidence doesn't back, in the order they appear.
    `products`: catalog product names that occur in `text` (the caller looks them up)."""
    found: list[str] = []
    checked: list[tuple[int, int]] = [m.span() for m in LIST_MARKER.finditer(text)]   # spans already handled

    def flag(claim: str) -> None:
        if claim not in found:
            found.append(claim)

    for m in ISO_DATE.finditer(text):
        checked.append(m.span())
        if (int(m[2]), int(m[3])) not in ev.dates or Decimal(m[1]) not in ev.numbers:
            flag(m[0])
    for pattern, month_group, day_group in ((MONTH_DAY, 1, 2), (DAY_MONTH, 2, 1)):
        for m in pattern.finditer(text):
            checked.append(m.span())
            if (MONTHS[m[month_group].lower()], int(m[day_group])) not in ev.dates:
                flag(m[0])
    for m in POLICY.finditer(text):
        checked.append(m.span())          # the digits of a code are checked as the code
        if m[0].upper() not in ev.policies:
            flag(m[0])
    for m in NUMBER.finditer(text):
        if any(start <= m.start() < end for start, end in checked):
            continue
        if not readings(m[0]) & ev.numbers:
            flag(m[0])
    for m in NUMBER_WORD.finditer(text):
        if Decimal(NUMBER_WORDS[m[0].lower()]) not in ev.numbers:
            flag(m[0])
    for claim in _status_claims(text, ev):
        flag(claim)
    for name in products:
        if name.lower() not in ev.text:
            flag(name)
    for m in WEEKDAY.finditer(text):
        if m[0].lower() not in ev.text:
            flag(m[0])
    for m in DECISION.finditer(text):
        if not OPEN_QUESTION.search(text, 0, m.start()):
            flag(m[0])
    return found


def _status_claims(text: str, ev: Evidence) -> list[str]:
    """An order status word is about the nearest order number before it in the same
    paragraph, a ticket status word about the nearest ticket number; it must match that
    record ("not delivered yet" must not be delivered)."""
    numbers = [(m.start(), int(m[0])) for m in ENTITY.finditer(text)]
    wrong = []
    for m in STATUS.finditer(text):
        word = m[0].lower()
        records = ev.orders if word in ORDER_STATUS_WORDS else ev.tickets
        before = [(pos, n) for pos, n in numbers
                  if n in records and pos < m.start() and "\n\n" not in text[pos:m.start()]]
        if not before:
            continue
        pos, n = before[-1]
        lead = text[max(pos, m.start() - 30):m.start()]
        sentence = max(text.rfind(c, 0, m.start()) for c in ".!?\n;") + 1
        if CONDITION.search(text[max(sentence, m.start() - 40):m.start()]):   # "once it is delivered"
            continue
        negated = bool(NEGATION.search(lead))
        holds = (_order_has(records[n], ORDER_STATUS_WORDS[word]) if word in ORDER_STATUS_WORDS
                 else TICKET_STATUS_WORDS[word] in records[n])
        if holds == negated:
            wrong.append(f"{n} {'not ' if negated else ''}{word}")
    return wrong
