"""Hand-worked unit and edge-case tests for bondengine.calendar."""

from datetime import date
import pytest

from bondengine.calendar import (
    BusinessDayConvention,
    HolidayCalendar,
    add_months,
    is_end_of_month,
)


def test_holiday_rolls_across_month_boundaries() -> None:
    # 2026-01-31 is Saturday, 2026-02-01 is Sunday, 2026-02-02 is Monday.
    # Add Monday 2026-02-02 as a holiday to also test multi-day holiday skips.
    # Also test 2026-05-01 (Friday) as a holiday at the start of May, and 2026-05-31 (Sunday) at end of May.
    cal = HolidayCalendar.from_dates(
        holidays=[date(2026, 2, 2), date(2026, 5, 1)],
        name="TEST_CAL",
    )

    # 2026-01-31 (Sat):
    # - UNADJUSTED -> 2026-01-31
    # - FOLLOWING -> skips Sat 01-31, Sun 02-01, holiday Mon 02-02 => Tue 2026-02-03
    # - MODIFIED_FOLLOWING -> Following lands in Feb (!= Jan), so rolls back to Fri 2026-01-30
    # - PRECEDING -> Fri 2026-01-30
    # - MODIFIED_PRECEDING -> Fri 2026-01-30 (still in Jan)
    assert cal.adjust(date(2026, 1, 31), BusinessDayConvention.UNADJUSTED) == date(2026, 1, 31)
    assert cal.adjust(date(2026, 1, 31), BusinessDayConvention.FOLLOWING) == date(2026, 2, 3)
    assert cal.adjust(date(2026, 1, 31), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 1, 30)
    assert cal.adjust(date(2026, 1, 31), BusinessDayConvention.PRECEDING) == date(2026, 1, 30)
    assert cal.adjust(date(2026, 1, 31), BusinessDayConvention.MODIFIED_PRECEDING) == date(2026, 1, 30)

    # 2026-05-01 (Fri, holiday):
    # - PRECEDING -> Thu 2026-04-30 (crosses month boundary backward into April)
    # - MODIFIED_PRECEDING -> Preceding lands in April (!= May), so rolls forward skipping Sat 05-02 & Sun 05-03 => Mon 2026-05-04
    assert cal.adjust(date(2026, 5, 1), BusinessDayConvention.PRECEDING) == date(2026, 4, 30)
    assert cal.adjust(date(2026, 5, 1), BusinessDayConvention.MODIFIED_PRECEDING) == date(2026, 5, 4)

    # 2026-05-31 (Sun):
    # - FOLLOWING -> Mon 2026-06-01 (crosses month boundary forward into June)
    # - MODIFIED_FOLLOWING -> Fri 2026-05-29
    assert cal.adjust(date(2026, 5, 31), BusinessDayConvention.FOLLOWING) == date(2026, 6, 1)
    assert cal.adjust(date(2026, 5, 31), BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 5, 29)


def test_add_months_and_eom_leap_behavior() -> None:
    # 2024 is leap year; 2025 is non-leap year.
    assert is_end_of_month(date(2024, 2, 29)) is True
    assert is_end_of_month(date(2024, 2, 28)) is False
    assert is_end_of_month(date(2025, 2, 28)) is True

    # Without preserve_eom: 2024-02-29 + 6m => 2024-08-29; + 12m => 2025-02-28 (clamped)
    assert add_months(date(2024, 2, 29), 6, preserve_eom=False) == date(2024, 8, 29)
    assert add_months(date(2024, 2, 29), 12, preserve_eom=False) == date(2025, 2, 28)

    # With preserve_eom: 2024-02-29 + 6m => 2024-08-31; 2025-02-28 + 6m => 2025-08-31
    assert add_months(date(2024, 2, 29), 6, preserve_eom=True) == date(2024, 8, 31)
    assert add_months(date(2025, 2, 28), 6, preserve_eom=True) == date(2025, 8, 31)
    # Stepping backward from 2024-08-31 by 6m => 2024-02-29
    assert add_months(date(2024, 8, 31), -6, preserve_eom=True) == date(2024, 2, 29)


def test_calendar_validation() -> None:
    with pytest.raises(ValueError, match="Weekday index"):
        HolidayCalendar.from_dates(weekend_days=(7,))
    with pytest.raises(ValueError, match="all 7 weekdays"):
        HolidayCalendar.from_dates(weekend_days=(0, 1, 2, 3, 4, 5, 6))
    with pytest.raises(ValueError, match="Unsupported business-day"):
        HolidayCalendar().adjust(date(2026, 1, 5), "NEXT_DAY")
