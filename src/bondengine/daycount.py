"""Day-count convention calculations."""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Sequence


class DayCountConvention(str, Enum):
    """Supported day-count conventions."""

    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"


_ALIASES: dict[str, DayCountConvention] = {
    "30/360": DayCountConvention.THIRTY_360,
    "30/360 US": DayCountConvention.THIRTY_360,
    "30/360 BOND BASIS": DayCountConvention.THIRTY_360,
    "30E/360": DayCountConvention.THIRTY_E_360,
    "ACT/360": DayCountConvention.ACT_360,
    "ACT/365F": DayCountConvention.ACT_365F,
    "ACT/ACT ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT_ICMA": DayCountConvention.ACT_ACT_ICMA,
    "ACT/ACT.ICMA": DayCountConvention.ACT_ACT_ICMA,
}


def parse_day_count(value: DayCountConvention | str) -> DayCountConvention:
    """Normalize a day-count convention enum or string."""
    if isinstance(value, DayCountConvention):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Invalid day-count convention type: {type(value).__name__}")
    key = value.strip().upper()
    if key not in _ALIASES:
        raise ValueError(f"Unsupported day-count convention: {value!r}")
    return _ALIASES[key]


def _validate_date_pair(start: date, end: date) -> None:
    if isinstance(start, datetime) or not isinstance(start, date):
        raise TypeError(f"start must be datetime.date, got {type(start).__name__}")
    if isinstance(end, datetime) or not isinstance(end, date):
        raise TypeError(f"end must be datetime.date, got {type(end).__name__}")
    if start > end:
        raise ValueError(f"start date {start} must be <= end date {end}")


def _thirty_360_us(start: date, end: date) -> float:
    """30/360 US Bond Basis: D1=31->30; D2=31 and D1==30 -> D2=30; no Feb EOM rule."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if (end.day == 31 and d1 == 30) else end.day
    days = (end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)
    return days / 360.0


def _thirty_e_360(start: date, end: date) -> float:
    """30E/360 Eurobond Basis: any day 31 becomes 30."""
    d1 = 30 if start.day == 31 else start.day
    d2 = 30 if end.day == 31 else end.day
    days = (end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1)
    return days / 360.0


def _act_act_icma(
    start: date,
    end: date,
    freq: int,
    ref_periods: Sequence[tuple[date, date]],
) -> float:
    """Act/Act ICMA Rule 251 across one or more quasi-coupon reference periods."""
    if freq <= 0:
        raise ValueError(f"ICMA frequency must be positive, got {freq}")
    if not ref_periods:
        raise ValueError("Act/Act ICMA requires at least one reference period")

    total = 0.0
    covered_days = 0
    for idx, (ref_start, ref_end) in enumerate(ref_periods):
        _validate_date_pair(ref_start, ref_end)
        ref_days = (ref_end - ref_start).days
        if ref_days <= 0:
            raise ValueError(f"Reference period must have positive length: {(ref_start, ref_end)}")
        if idx > 0 and ref_periods[idx - 1][1] != ref_start:
            raise ValueError(
                f"Reference periods must be contiguous with no gaps or overlaps: "
                f"{ref_periods[idx - 1]} followed by {(ref_start, ref_end)}"
            )
        overlap_start = max(start, ref_start)
        overlap_end = min(end, ref_end)
        if overlap_end > overlap_start:
            overlap_days = (overlap_end - overlap_start).days
            total += overlap_days / (freq * ref_days)
            covered_days += overlap_days

    expected_days = (end - start).days
    if covered_days != expected_days:
        raise ValueError(
            f"Reference periods {list(ref_periods)} do not cover [{start}, {end}] "
            f"(covered {covered_days} of {expected_days} days)"
        )
    return total


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention | str,
    *,
    freq: int | None = None,
    ref_start: date | None = None,
    ref_end: date | None = None,
    ref_periods: Sequence[tuple[date, date]] | None = None,
) -> float:
    """Compute the year fraction between two dates under the requested convention."""
    _validate_date_pair(start, end)
    conv = parse_day_count(convention)
    if start == end:
        return 0.0

    if conv == DayCountConvention.THIRTY_360:
        return _thirty_360_us(start, end)
    if conv == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360(start, end)
    if conv == DayCountConvention.ACT_360:
        return (end - start).days / 360.0
    if conv == DayCountConvention.ACT_365F:
        return (end - start).days / 365.0

    if freq is None:
        raise ValueError("Act/Act ICMA requires freq")
    if ref_periods is not None:
        periods = tuple(ref_periods)
    elif ref_start is not None and ref_end is not None:
        periods = ((ref_start, ref_end),)
    else:
        raise ValueError("Act/Act ICMA requires ref_periods or (ref_start, ref_end)")
    return _act_act_icma(start, end, freq, periods)
