"""Database connections for the app and the decision service."""

from __future__ import annotations

import psycopg

from supportflow import config


def connect(url: str | None = None) -> psycopg.Connection:
    """An autocommit connection in the business time zone.

    Autocommit matters: the decision service wraps each action in `conn.transaction()`, which
    is a real BEGIN/COMMIT only when no implicit transaction is already open. On a
    non-autocommit connection any earlier SELECT would turn it into a savepoint, leaving the
    writes uncommitted and the order row locked.
    """
    conn = psycopg.connect(url or config.database_url(), autocommit=True)
    set_time_zone(conn)
    return conn


def set_time_zone(conn: psycopg.Connection) -> None:
    """Dates and timestamps in the business time zone (São Paulo), as every rule counts days there."""
    conn.execute(f"SET TIME ZONE '{config.BUSINESS_TZ}'")


def require_autocommit(conn: psycopg.Connection) -> None:
    if not conn.autocommit:
        raise ValueError("the decision service needs an autocommit connection (supportflow.db.connect)")
