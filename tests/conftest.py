"""Shared PostgreSQL fixtures: one throwaway database for the whole test session.

`supportflow_test` next to DATABASE_URL's database (or TEST_DATABASE_URL) gets the real
schema, policies and categories. Tests that need it are skipped when PostgreSQL isn't running.
"""

from __future__ import annotations

import csv
import os
from urllib.parse import urlparse, urlunparse

import psycopg
import pytest

from supportflow import config, db
from supportflow.data import policies as policy_seed


def _test_url() -> str:
    if os.environ.get("TEST_DATABASE_URL"):
        return os.environ["TEST_DATABASE_URL"]
    parts = urlparse(config.database_url())
    # On Windows "localhost" tries IPv6 first and stalls (see README); use IPv4 directly.
    netloc = parts.netloc.replace("@localhost", "@127.0.0.1")
    return urlunparse(parts._replace(netloc=netloc, path="/supportflow_test"))


@pytest.fixture(scope="session")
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
        for table, column in (("policies", "policy_id"), ("policy_versions", "policy_version_id"),
                              ("policy_precedence", "precedence_id")):   # as supportflow/data/load.py does
            conn.execute(f"SELECT setval(pg_get_serial_sequence('{table}', '{column}'), max({column})) FROM {table}")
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
