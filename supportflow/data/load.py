"""Database side of the build: reset the schema, COPY frames in, index, analyze, measure."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import psycopg

from supportflow.config import BUSINESS_TZ

COPY_CHUNK_ROWS = 200_000

# Tables whose identity sequence must continue after the highest loaded ID.
IDENTITY_COLUMNS = {
    "categories": "category_id", "products": "product_id", "customers": "customer_id",
    "orders": "order_id", "app_users": "user_id", "policies": "policy_id",
    "policy_versions": "policy_version_id", "policy_precedence": "precedence_id",
    "conversations": "conversation_id", "messages": "message_id", "support_tickets": "ticket_id",
    "ticket_notes": "note_id", "ticket_evidence": "evidence_id",
    "refund_transactions": "transaction_id", "audit_events": "event_id", "llm_calls": "call_id",
}


def connect(url: str) -> psycopg.Connection:
    conn = psycopg.connect(url)
    # Loaded timestamps are Brazilian local time; let PostgreSQL convert them to UTC.
    conn.execute(f"SET TIME ZONE '{BUSINESS_TZ}'")
    return conn


def reset_schema(conn: psycopg.Connection, schema_sql: Path) -> None:
    """Drop everything in the public schema and recreate it from schema.sql."""
    conn.execute("DROP SCHEMA IF EXISTS public CASCADE")
    conn.execute("CREATE SCHEMA public")
    conn.execute(schema_sql.read_text(encoding="utf-8"))
    conn.commit()


def copy_frame(conn: psycopg.Connection, table: str, frame: pd.DataFrame) -> None:
    """Bulk-load a frame with COPY ... FROM STDIN (CSV; empty unquoted fields are NULL)."""
    columns = ", ".join(frame.columns)
    with conn.cursor() as cur, cur.copy(f"COPY {table} ({columns}) FROM STDIN (FORMAT csv)") as copy:
        for start in range(0, len(frame), COPY_CHUNK_ROWS):
            chunk = frame.iloc[start:start + COPY_CHUNK_ROWS]
            copy.write(chunk.to_csv(index=False, header=False))


def reset_sequences(conn: psycopg.Connection) -> None:
    for table, column in IDENTITY_COLUMNS.items():
        conn.execute(
            f"SELECT setval(pg_get_serial_sequence('{table}', '{column}'), "
            f"coalesce(max({column}), 0) + 1, false) FROM {table}")


def run_sql_file(conn: psycopg.Connection, path: Path) -> None:
    conn.execute(path.read_text(encoding="utf-8"))
    conn.commit()


def vacuum_analyze(url: str) -> None:
    """VACUUM sets the visibility map (needed for index-only scans); ANALYZE the statistics."""
    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("VACUUM (ANALYZE)")


def size_report(conn: psycopg.Connection) -> dict:
    tables = conn.execute("""
        SELECT c.relname, pg_table_size(c.oid), pg_indexes_size(c.oid), pg_total_relation_size(c.oid)
        FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = 'public' AND c.relkind = 'r'
        ORDER BY 4 DESC, 1""").fetchall()
    rows = []
    for name, data_bytes, index_bytes, total_bytes in tables:
        count = conn.execute(f"SELECT count(*) FROM {name}").fetchone()[0]
        rows.append({"table": name, "rows": count, "data_bytes": data_bytes,
                     "index_bytes": index_bytes, "total_bytes": total_bytes})
    indexes = conn.execute("""
        SELECT t.relname, i.relname, pg_relation_size(i.oid)
        FROM pg_index x
        JOIN pg_class i ON i.oid = x.indexrelid
        JOIN pg_class t ON t.oid = x.indrelid
        JOIN pg_namespace n ON n.oid = t.relnamespace
        WHERE n.nspname = 'public'
        ORDER BY 3 DESC, 1, 2""").fetchall()
    database = conn.execute("SELECT pg_database_size(current_database())").fetchone()[0]
    return {
        "tables": rows,
        "indexes": [{"table": t, "index": i, "bytes": b} for t, i, b in indexes],
        "database_bytes": database,
    }


def mb(n: int) -> str:
    return f"{n / 1024 / 1024:,.1f} MB"
