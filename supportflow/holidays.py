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


def holiday_period(params: dict, year: int) -> tuple[date, date]:
    """POL-08's period from its params, 'thanksgiving' or 'MM-DD' to 'MM-DD' (by default
    Thanksgiving Day through December 31)."""
    def parse(value: str) -> date:
        if value == "thanksgiving":
            return thanksgiving(year)
        month, day = value.split("-")
        return date(year, int(month), int(day))
    return parse(params.get("period_start", "thanksgiving")), parse(params.get("period_end", "12-31"))


def in_holiday_period(day: date, params: dict | None = None) -> bool:
    """Whether `day` falls in POL-08's period, inclusive (`params`: POL-08's active params)."""
    start, end = holiday_period(params or {}, day.year)
    return start <= day <= end
