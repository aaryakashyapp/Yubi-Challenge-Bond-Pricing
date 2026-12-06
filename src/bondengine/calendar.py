"""Holiday calendars, end-of-month helpers, and business-day adjustment rules."""

from __future__ import annotations

import calendar as std_calendar
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum
from typing import Iterable


class BusinessDayConvention(str, Enum):
    """Supported business-day adjustment conventions."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


_BDC_ALIASES: dict[str, BusinessDayConvention] = {
    "UNADJUSTED": BusinessDayConvention.UNADJUSTED,
    "FOLLOWING": BusinessDayConvention.FOLLOWING,
    "MODIFIED_FOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "MODIFIED FOLLOWING": BusinessDayConvention.MODIFIED_FOLLOWING,
    "PRECEDING": BusinessDayConvention.PRECEDING,
    "MODIFIED_PRECEDING": BusinessDayConvention.MODIFIED_PRECEDING,
    "MODIFIED PRECEDING": BusinessDayConvention.MODIFIED_PRECEDING,
}


def parse_business_day_convention(
    value: BusinessDayConvention | str,
) -> BusinessDayConvention:
    """Normalize a business-day convention enum or string."""
    if isinstance(value, BusinessDayConvention):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Invalid business-day convention type: {type(value).__name__}")
    key = value.strip().upper()
    if key not in _BDC_ALIASES:
        raise ValueError(f"Unsupported business-day convention: {value!r}")
    return _BDC_ALIASES[key]


def _validate_date(d: date) -> None:
    if isinstance(d, datetime) or not isinstance(d, date):
        raise TypeError(f"Expected datetime.date, got {type(d).__name__}")


def last_day_of_month(year: int, month: int) -> int:
    """Return the calendar last day for the given (year, month)."""
    return std_calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if d is the last calendar day of its month."""
    _validate_date(d)
    return d.day == last_day_of_month(d.year, d.month)


def add_months(d: date, months: int, *, preserve_eom: bool = False) -> date:
    """Shift a date by an integer number of months, clamping or preserving EOM."""
    _validate_date(d)
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, zero_based_month = divmod(total_months, 12)
    target_month = zero_based_month + 1
    if target_year < 1 or target_year > 9999:
        raise ValueError(f"Resulting year out of range: {target_year}")
    max_day = last_day_of_month(target_year, target_month)
    target_day = max_day if (preserve_eom and is_end_of_month(d)) else min(d.day, max_day)
    return date(target_year, target_month, target_day)


@dataclass(frozen=True)
class HolidayCalendar:
    """Deterministic business-day calendar with configurable weekends and holidays."""

    name: str = "WEEKEND_ONLY"
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend_days: frozenset[int] = field(default_factory=lambda: frozenset({5, 6}))

    @classmethod
    def from_dates(
        cls,
        holidays: Iterable[date] = (),
        *,
        name: str = "CUSTOM",
        weekend_days: Iterable[int] = (5, 6),
    ) -> HolidayCalendar:
        """Construct a HolidayCalendar from an iterable of holiday dates."""
        hol_set = frozenset(holidays)
        for d in hol_set:
            _validate_date(d)
        wk_set = frozenset(weekend_days)
        for wd in wk_set:
            if wd < 0 or wd > 6:
                raise ValueError(f"Weekday index must be in 0..6, got {wd}")
        if len(wk_set) >= 7:
            raise ValueError("Calendar cannot mark all 7 weekdays as weekends")
        return cls(name=name, holidays=hol_set, weekend_days=wk_set)

    def is_business_day(self, d: date) -> bool:
        """Return True when d is neither a weekend nor a holiday."""
        _validate_date(d)
        return d.weekday() not in self.weekend_days and d not in self.holidays

    def _step_until_business_day(self, d: date, delta_days: int) -> date:
        cur = d
        step = timedelta(days=delta_days)
        while not self.is_business_day(cur):
            cur += step
        return cur

    def adjust(self, d: date, convention: BusinessDayConvention | str) -> date:
        """Adjust d to a business day under the given business-day convention."""
        _validate_date(d)
        conv = parse_business_day_convention(convention)
        if conv == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if conv == BusinessDayConvention.FOLLOWING:
            return self._step_until_business_day(d, 1)
        if conv == BusinessDayConvention.PRECEDING:
            return self._step_until_business_day(d, -1)
        if conv == BusinessDayConvention.MODIFIED_FOLLOWING:
            adj = self._step_until_business_day(d, 1)
            return adj if adj.month == d.month else self._step_until_business_day(d, -1)
        # MODIFIED_PRECEDING
        adj = self._step_until_business_day(d, -1)
        return adj if adj.month == d.month else self._step_until_business_day(d, 1)
