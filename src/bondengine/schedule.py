"""Coupon and cash-flow schedule generation with stubs and EOM support."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum

from bondengine.calendar import (
    BusinessDayConvention,
    HolidayCalendar,
    add_months,
    is_end_of_month,
    parse_business_day_convention,
)


class StubType(str, Enum):
    """Supported coupon stub placement conventions."""

    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class GenerationRule(str, Enum):
    """Schedule date-stepping direction."""

    BACKWARD = "BACKWARD"
    FORWARD = "FORWARD"


_STUB_ALIASES: dict[str, StubType] = {s.value: s for s in StubType}
_RULE_ALIASES: dict[str, GenerationRule] = {r.value: r for r in GenerationRule}
_VALID_FREQUENCIES = frozenset({1, 2, 4, 12})


def parse_stub_type(value: StubType | str) -> StubType:
    """Normalize a stub type enum or string."""
    if isinstance(value, StubType):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Invalid stub type: {type(value).__name__}")
    key = value.strip().upper()
    if key not in _STUB_ALIASES:
        raise ValueError(f"Unsupported stub type: {value!r}")
    return _STUB_ALIASES[key]


def parse_generation_rule(value: GenerationRule | str) -> GenerationRule:
    """Normalize a schedule generation rule enum or string."""
    if isinstance(value, GenerationRule):
        return value
    if not isinstance(value, str):
        raise ValueError(f"Invalid generation rule type: {type(value).__name__}")
    key = value.strip().upper()
    if key not in _RULE_ALIASES:
        raise ValueError(f"Unsupported generation rule: {value!r}")
    return _RULE_ALIASES[key]


@dataclass(frozen=True)
class SchedulePeriod:
    """One coupon/accrual period with adjusted dates and unadjusted ICMA reference periods."""

    accrual_start: date
    accrual_end: date
    payment_date: date
    unadjusted_start: date
    unadjusted_end: date
    reference_periods: tuple[tuple[date, date], ...]
    is_stub: bool


def _validate_schedule_inputs(
    effective_date: date,
    termination_date: date,
    frequency: int,
    stub_type: StubType,
    rule: GenerationRule | None,
) -> GenerationRule:
    if isinstance(effective_date, datetime) or not isinstance(effective_date, date):
        raise TypeError(f"effective_date must be date, got {type(effective_date).__name__}")
    if isinstance(termination_date, datetime) or not isinstance(termination_date, date):
        raise TypeError(f"termination_date must be date, got {type(termination_date).__name__}")
    if effective_date >= termination_date:
        raise ValueError(
            f"effective_date ({effective_date}) must be < termination_date ({termination_date})"
        )
    if frequency not in _VALID_FREQUENCIES:
        raise ValueError(f"frequency must be one of {sorted(_VALID_FREQUENCIES)}, got {frequency}")

    implied_rule = (
        GenerationRule.BACKWARD
        if stub_type in (StubType.SHORT_FIRST, StubType.LONG_FIRST)
        else GenerationRule.FORWARD
    )
    if rule is not None and rule != implied_rule:
        raise ValueError(
            f"Generation rule {rule.value} conflicts with stub_type {stub_type.value}"
        )
    return implied_rule


def _build_backward_unadjusted(
    effective_date: date,
    termination_date: date,
    step_months: int,
    stub_type: StubType,
    end_of_month: bool,
) -> list[tuple[date, date, tuple[tuple[date, date], ...], bool]]:
    preserve_eom = end_of_month and is_end_of_month(termination_date)
    grid: list[date] = [termination_date]
    k = 1
    while True:
        prev_d = add_months(termination_date, -k * step_months, preserve_eom=preserve_eom)
        if prev_d <= effective_date:
            break
        grid.append(prev_d)
        k += 1
    grid.reverse()  # strictly increasing dates > effective_date, ending at termination_date

    # Exact multiple of coupon periods
    if prev_d == effective_date:
        full_grid = [effective_date] + grid
        return [
            (full_grid[i], full_grid[i + 1], ((full_grid[i], full_grid[i + 1]),), False)
            for i in range(len(full_grid) - 1)
        ]

    # Irregular first period: prev_d < effective_date < grid[0]
    periods: list[tuple[date, date, tuple[tuple[date, date], ...], bool]] = []
    if stub_type == StubType.LONG_FIRST and len(grid) >= 2:
        # Merge [effective_date, grid[0]] and [grid[0], grid[1]] into [effective_date, grid[1]]
        refs = ((prev_d, grid[0]), (grid[0], grid[1]))
        periods.append((effective_date, grid[1], refs, True))
        start_idx = 1
    else:
        refs = ((prev_d, grid[0]),)
        periods.append((effective_date, grid[0], refs, True))
        start_idx = 0

    for i in range(start_idx, len(grid) - 1):
        periods.append((grid[i], grid[i + 1], ((grid[i], grid[i + 1]),), False))
    return periods


def _build_forward_unadjusted(
    effective_date: date,
    termination_date: date,
    step_months: int,
    stub_type: StubType,
    end_of_month: bool,
) -> list[tuple[date, date, tuple[tuple[date, date], ...], bool]]:
    preserve_eom = end_of_month and is_end_of_month(effective_date)
    grid: list[date] = [effective_date]
    k = 1
    while True:
        next_d = add_months(effective_date, k * step_months, preserve_eom=preserve_eom)
        if next_d >= termination_date:
            break
        grid.append(next_d)
        k += 1

    # Exact multiple of coupon periods
    if next_d == termination_date:
        full_grid = grid + [termination_date]
        return [
            (full_grid[i], full_grid[i + 1], ((full_grid[i], full_grid[i + 1]),), False)
            for i in range(len(full_grid) - 1)
        ]

    # Irregular last period: grid[-1] < termination_date < next_d
    periods: list[tuple[date, date, tuple[tuple[date, date], ...], bool]] = []
    if stub_type == StubType.LONG_LAST and len(grid) >= 2:
        for i in range(len(grid) - 2):
            periods.append((grid[i], grid[i + 1], ((grid[i], grid[i + 1]),), False))
        # Merge [grid[-2], grid[-1]] and [grid[-1], termination_date]
        refs = ((grid[-2], grid[-1]), (grid[-1], next_d))
        periods.append((grid[-2], termination_date, refs, True))
    else:
        for i in range(len(grid) - 1):
            periods.append((grid[i], grid[i + 1], ((grid[i], grid[i + 1]),), False))
        refs = ((grid[-1], next_d),)
        periods.append((grid[-1], termination_date, refs, True))
    return periods


def generate_schedule(
    effective_date: date,
    termination_date: date,
    frequency: int,
    calendar: HolidayCalendar | None = None,
    business_day_conv: BusinessDayConvention | str = BusinessDayConvention.UNADJUSTED,
    *,
    termination_day_conv: BusinessDayConvention | str | None = None,
    stub_type: StubType | str = StubType.SHORT_FIRST,
    rule: GenerationRule | str | None = None,
    end_of_month: bool = False,
    adjust_accrual: bool = False,
) -> tuple[SchedulePeriod, ...]:
    """Generate an ordered tuple of coupon SchedulePeriod objects.

    By default (``adjust_accrual=False``), accrual and ICMA reference dates remain
    unadjusted while only ``payment_date`` is business-day adjusted. When
    ``adjust_accrual=True``, accrual boundaries and quasi-coupon reference periods
    are adjusted consistently from the same calendar and business-day conventions.
    """
    stub = parse_stub_type(stub_type)
    parsed_rule = parse_generation_rule(rule) if rule is not None else None
    active_rule = _validate_schedule_inputs(
        effective_date, termination_date, frequency, stub, parsed_rule
    )
    cal = calendar if calendar is not None else HolidayCalendar()
    bdc = parse_business_day_convention(business_day_conv)
    term_bdc = (
        parse_business_day_convention(termination_day_conv)
        if termination_day_conv is not None
        else bdc
    )
    step_months = 12 // frequency

    if active_rule == GenerationRule.BACKWARD:
        raw_periods = _build_backward_unadjusted(
            effective_date, termination_date, step_months, stub, end_of_month
        )
    else:
        raw_periods = _build_forward_unadjusted(
            effective_date, termination_date, step_months, stub, end_of_month
        )

    def _adjust_ref_date(d: date, is_termination: bool) -> date:
        return cal.adjust(d, term_bdc if is_termination else bdc)

    result: list[SchedulePeriod] = []
    n = len(raw_periods)
    for idx, (u_start, u_end, refs, is_stub) in enumerate(raw_periods):
        is_last = idx == n - 1
        pay_date = _adjust_ref_date(u_end, is_last)
        if adjust_accrual:
            acc_start = cal.adjust(u_start, bdc)
            acc_end = pay_date
            adj_refs = tuple(
                (
                    _adjust_ref_date(r_start, r_start == termination_date),
                    _adjust_ref_date(r_end, r_end == termination_date),
                )
                for r_start, r_end in refs
            )
        else:
            acc_start = u_start
            acc_end = u_end
            adj_refs = refs

        if acc_start >= acc_end:
            raise ValueError(
                f"Accrual period collapsed or inverted: {acc_start} >= {acc_end} "
                f"(unadjusted {u_start}..{u_end})"
            )
        if pay_date <= acc_start:
            raise ValueError(
                f"Payment date ({pay_date}) must be > accrual_start ({acc_start})"
            )
        result.append(
            SchedulePeriod(
                accrual_start=acc_start,
                accrual_end=acc_end,
                payment_date=pay_date,
                unadjusted_start=u_start,
                unadjusted_end=u_end,
                reference_periods=adj_refs,
                is_stub=is_stub,
            )
        )
    return tuple(result)
