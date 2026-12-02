"""Settings read from the environment (and from a local, git-ignored .env file)."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

# The local Docker database from the README. Production points DATABASE_URL at Neon.
# 127.0.0.1, not "localhost": on Windows, localhost tries IPv6 (::1) first, which Docker does
# not listen on, and every connection stalls until that attempt times out.
DEFAULT_DATABASE_URL = "postgresql://postgres@127.0.0.1:5433/supportflow"

# All business timestamps are Brazilian local time (Olist's convention). Brazil has had no
# daylight saving time since 2019, so this is a fixed UTC-3 offset for every date we use.
BUSINESS_TZ = "America/Sao_Paulo"

# The demo runs on a fixed calendar date, so the scenario orders ("headphones delivered 14
# days ago", "holiday order 38 days past delivery") stay true on presentation day. The data
# build stops at AS_OF_HOUR on this date; the app's clock (supportflow/clock.py) reads it too.
DEFAULT_DEMO_DATE = "2027-01-20"
AS_OF_HOUR = 9

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SEED_DIR = DATA_DIR / "seed"
GENERATED_DIR = DATA_DIR / "generated"
DB_DIR = REPO_ROOT / "db"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def url_from_env(name: str) -> str:
    """A connection string kept in an environment variable (or .env), for example
    NEON_DATABASE_URL, so it never appears on a command line, in shell history or in output."""
    url = os.environ.get(name)
    if not url:
        raise SystemExit(f"{name} is not set (add it to .env)")
    return url


def describe(url: str) -> str:
    """Where a connection string points, without the user name or password."""
    parsed = urlparse(url)
    return f"{parsed.hostname}/{parsed.path.lstrip('/')}"


def is_local_database(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return host in {"localhost", "127.0.0.1", "::1"}


def demo_date() -> date:
    """The demo's "today". Override with SUPPORTFLOW_DEMO_DATE=YYYY-MM-DD (rebuild the data too)."""
    return date.fromisoformat(os.environ.get("SUPPORTFLOW_DEMO_DATE", DEFAULT_DEMO_DATE))
