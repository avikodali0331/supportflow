"""The app's clock: a fixed demo date with the real time of day.

The database is built "as of" the demo date at AS_OF_HOUR (see `config`). Every rule that
counts days (return windows, lost-shipment thresholds) must use this clock, never
`datetime.now()`, or the demo scenarios drift by a day for every real day that passes.

The date never advances. The time of day follows the real São Paulo clock so new tickets get
plausible, increasing timestamps during a session, but it never reads earlier than
AS_OF_HOUR, because the data already contains events up to that moment.
"""

from __future__ import annotations

from datetime import date, datetime, time
from zoneinfo import ZoneInfo

from supportflow import config

BUSINESS_ZONE = ZoneInfo(config.BUSINESS_TZ)


def today() -> date:
    """The demo's calendar date."""
    return config.demo_date()


def now(real: datetime | None = None) -> datetime:
    """Current moment on the demo date, time zone aware (America/Sao_Paulo).

    `real` is the real current time, for tests; it defaults to the system clock.
    """
    real = (real or datetime.now(BUSINESS_ZONE)).astimezone(BUSINESS_ZONE)
    floor = time(config.AS_OF_HOUR)
    clock_time = max(real.timetz().replace(tzinfo=None), floor)
    return datetime.combine(today(), clock_time, tzinfo=BUSINESS_ZONE)


def is_demo_clock() -> bool:
    """True when the demo date differs from the real date (the UI then labels it)."""
    return today() != datetime.now(BUSINESS_ZONE).date()
