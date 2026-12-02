"""Paying approved refunds: approval and money movement are separate steps.

An approval writes a `pending` refund_transactions row in the same transaction as the
decision. Paying it is a second step, so a payment failure never undoes a decision:

1. Read the pending payout (no lock held).
2. Call the payment provider with the payout's idempotency key, outside any database
   transaction (a slow provider must not hold row locks). Providers return the same result
   for the same key, so calling twice, after a crash or from two workers, refunds once.
3. In one transaction, mark the payout succeeded or failed and write the audit event. Only
   the first worker to update a still-pending row records the result.

A failed payout can be retried: `retry_refund` adds attempt N+1 with a new key. The unique
index `refund_transactions_one_success` guarantees at most one success per ticket.

There is no real payment provider in this project; `SimulatedProvider` stands in for one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Protocol

import psycopg
from psycopg.types.json import Jsonb

from supportflow import clock
from supportflow.db import require_autocommit

from .service import InvalidState, NotFound


@dataclass(frozen=True)
class PayoutResult:
    ok: bool
    failure_reason: str | None = None


class PaymentProvider(Protocol):
    def refund(self, idempotency_key: str, amount: Decimal) -> PayoutResult: ...


@dataclass
class SimulatedProvider:
    """Succeeds unless told to fail a key; repeats the first answer for a repeated key."""
    fail_keys: set[str] = field(default_factory=set)
    calls: dict[str, PayoutResult] = field(default_factory=dict)

    def refund(self, idempotency_key: str, amount: Decimal) -> PayoutResult:
        if idempotency_key not in self.calls:
            self.calls[idempotency_key] = (
                PayoutResult(False, "card issuer declined the refund")
                if idempotency_key in self.fail_keys else PayoutResult(True))
        return self.calls[idempotency_key]


@dataclass(frozen=True)
class Payout:
    transaction_id: int
    ticket_id: int
    attempt: int
    amount: Decimal
    status: str
    failure_reason: str | None


def execute_refund(conn: psycopg.Connection, ticket_id: int, provider: PaymentProvider, *,
                   now: datetime | None = None) -> Payout:
    """Pay the ticket's pending refund. Returns the payout as recorded."""
    require_autocommit(conn)   # so no transaction is open during the provider call
    now = now or clock.now()
    pending = conn.execute("""
        SELECT transaction_id, attempt, amount, idempotency_key FROM refund_transactions
        WHERE ticket_id = %s AND status = 'pending'
        ORDER BY attempt DESC LIMIT 1""", (ticket_id,)).fetchone()
    if pending is None:
        raise InvalidState(f"ticket {ticket_id} has no pending refund")
    transaction_id, attempt, amount, key = pending

    result = provider.refund(key, amount)

    with conn.transaction():
        updated = conn.execute("""
            UPDATE refund_transactions SET status = %s, failure_reason = %s, completed_at = %s
            WHERE transaction_id = %s AND status = 'pending'""",
            ("succeeded" if result.ok else "failed", result.failure_reason, now, transaction_id)).rowcount
        if updated:
            conn.execute("""
                INSERT INTO audit_events (ticket_id, created_at, action, rule_trace)
                VALUES (%s, %s, %s, %s)""",
                (ticket_id, now, "refund_executed" if result.ok else "refund_failed",
                 Jsonb({"attempt": attempt, "amount": str(amount),
                        "failure_reason": result.failure_reason})))
    return get_payout(conn, transaction_id)


def retry_refund(conn: psycopg.Connection, ticket_id: int, *, now: datetime | None = None) -> Payout:
    """Queue another attempt after a failed payout."""
    require_autocommit(conn)
    now = now or clock.now()
    with conn.transaction():
        ticket = conn.execute("SELECT refund_amount FROM support_tickets WHERE ticket_id = %s FOR UPDATE",
                              (ticket_id,)).fetchone()
        if ticket is None:
            raise NotFound(f"ticket {ticket_id} does not exist")
        last = conn.execute("""
            SELECT attempt, status::text FROM refund_transactions WHERE ticket_id = %s
            ORDER BY attempt DESC LIMIT 1""", (ticket_id,)).fetchone()
        if last is None or last[1] != "failed":
            raise InvalidState("only a failed payout can be retried")
        attempt = last[0] + 1
        transaction_id = conn.execute("""
            INSERT INTO refund_transactions (ticket_id, attempt, amount, status, idempotency_key, created_at)
            VALUES (%s, %s, %s, 'pending', %s, %s) RETURNING transaction_id""",
            (ticket_id, attempt, ticket[0], f"refund:{ticket_id}:{attempt}", now)).fetchone()[0]
    return get_payout(conn, transaction_id)


def pending_refunds(conn: psycopg.Connection, limit: int = 100) -> list[int]:
    """Tickets with a payout waiting, oldest first (for a worker loop)."""
    return [r[0] for r in conn.execute("""
        SELECT ticket_id FROM refund_transactions WHERE status = 'pending'
        ORDER BY created_at LIMIT %s""", (limit,))]


def get_payout(conn: psycopg.Connection, transaction_id: int) -> Payout:
    row = conn.execute("""
        SELECT transaction_id, ticket_id, attempt, amount, status::text, failure_reason
        FROM refund_transactions WHERE transaction_id = %s""", (transaction_id,)).fetchone()
    return Payout(*row)
