"""Holiday dates used by the data generator and by POL-08 (computed, never hard-coded)."""

from __future__ import annotations

from datetime import date, timedelta


def thanksgiving(year: int) -> date:
    """US Thanksgiving: the fourth Thursday of November."""
    first = date(year, 11, 1)
    first_thursday = first + timedelta(days=(3 - first.weekday()) % 7)
    return first_thursday + timedelta(weeks=3)


def black_friday(year: int) -> date:
    return thanksgiving(year) + timedelta(days=1)


def in_holiday_period(day: date) -> bool:
    """POL-08 period: Thanksgiving Day through December 31, inclusive."""
    return thanksgiving(day.year) <= day <= date(day.year, 12, 31)
