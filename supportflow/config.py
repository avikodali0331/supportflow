"""Settings read from the environment (and from a local, git-ignored .env file)."""

from __future__ import annotations

import os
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

DATA_DIR = REPO_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SEED_DIR = DATA_DIR / "seed"
GENERATED_DIR = DATA_DIR / "generated"
DB_DIR = REPO_ROOT / "db"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def is_local_database(url: str) -> bool:
    host = urlparse(url).hostname or ""
    return host in {"localhost", "127.0.0.1", "::1"}
