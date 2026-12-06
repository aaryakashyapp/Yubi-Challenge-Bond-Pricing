"""Hand-worked unit and edge-case tests for bondengine.schedule."""

from datetime import date
import pytest

from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.daycount import year_fraction
from bondengine.schedule import GenerationRule, StubType, generate_schedule


def test_regular_semi_annual_schedule_with_eom_and_leap() -> None:
    # 2024-02-29 (leap EOM) to 2025-08-31 (EOM), semi-annual, backward, end_of_month=True
    # Unadjusted backward from 2025-08-31: 2025-02-28, 2024-08-31, 2024-02-29
    sched = generate_schedule(
        effective_date=date(2024, 2, 29),
        termination_date=date(2025, 8, 31),
        frequency=2,
        stub_type=StubType.SHORT_FIRST,
        end_of_month=True,
    )
    assert len(sched) == 3
    assert [(p.unadjusted_start, p.unadjusted_end) for p in sched] == [
        (date(2024, 2, 29), date(2024, 8, 31)),
        (date(2024, 8, 31), date(2025, 2, 28)),
        (date(2025, 2, 28), date(2025, 8, 31)),
    ]
    assert all(not p.is_stub for p in sched)


def test_short_first_and_long_first_stubs_and_icma() -> None:
    # Effective 2026-01-15, Termination 2027-03-15, semi-annual:
    # Backward grid from 2027-03-15: 2026-09-15, 2026-03-15 (prev quasi = 2025-09-15)
    short_sched = generate_schedule(
        effective_date=date(2026, 1, 15),
        termination_date=date(2027, 3, 15),
        frequency=2,
        stub_type=StubType.SHORT_FIRST,
    )
    assert [(p.accrual_start, p.accrual_end, p.is_stub) for p in short_sched] == [
        (date(2026, 1, 15), date(2026, 3, 15), True),
        (date(2026, 3, 15), date(2026, 9, 15), False),
        (date(2026, 9, 15), date(2027, 3, 15), False),
    ]
    assert short_sched[0].reference_periods == ((date(2025, 9, 15), date(2026, 3, 15)),)

    long_sched = generate_schedule(
        effective_date=date(2026, 1, 15),
        termination_date=date(2027, 3, 15),
        frequency=2,
        stub_type=StubType.LONG_FIRST,
    )
    assert [(p.accrual_start, p.accrual_end, p.is_stub) for p in long_sched] == [
        (date(2026, 1, 15), date(2026, 9, 15), True),
        (date(2026, 9, 15), date(2027, 3, 15), False),
    ]
    assert long_sched[0].reference_periods == (
        (date(2025, 9, 15), date(2026, 3, 15)),
        (date(2026, 3, 15), date(2026, 9, 15)),
    )
    # Hand-worked ICMA for long stub: 59 / (2 * 181) + 184 / (2 * 184) = 59/362 + 0.5
    yf = year_fraction(
        long_sched[0].accrual_start,
        long_sched[0].accrual_end,
        "Act/Act ICMA",
        freq=2,
        ref_periods=long_sched[0].reference_periods,
    )
    assert yf == pytest.approx(59 / 362.0 + 0.5)


def test_short_last_and_long_last_stubs() -> None:
    # Effective 2026-01-15, Termination 2027-03-15, semi-annual, forward:
    # Forward grid from 2026-01-15: 2026-07-15, 2027-01-15 (next quasi = 2027-07-15)
    short_last = generate_schedule(
        effective_date=date(2026, 1, 15),
        termination_date=date(2027, 3, 15),
        frequency=2,
        stub_type=StubType.SHORT_LAST,
    )
    assert [(p.accrual_start, p.accrual_end, p.is_stub) for p in short_last] == [
        (date(2026, 1, 15), date(2026, 7, 15), False),
        (date(2026, 7, 15), date(2027, 1, 15), False),
        (date(2027, 1, 15), date(2027, 3, 15), True),
    ]
    assert short_last[-1].reference_periods == ((date(2027, 1, 15), date(2027, 7, 15)),)

    long_last = generate_schedule(
        effective_date=date(2026, 1, 15),
        termination_date=date(2027, 3, 15),
        frequency=2,
        stub_type=StubType.LONG_LAST,
    )
    assert [(p.accrual_start, p.accrual_end, p.is_stub) for p in long_last] == [
        (date(2026, 1, 15), date(2026, 7, 15), False),
        (date(2026, 7, 15), date(2027, 3, 15), True),
    ]
    assert long_last[-1].reference_periods == (
        (date(2026, 7, 15), date(2027, 1, 15)),
        (date(2027, 1, 15), date(2027, 7, 15)),
    )


def test_schedule_holiday_adjustment_default_and_adjust_accrual_modes() -> None:
    # 2026-01-31 (Sat) to 2026-07-31 (Fri) quarterly (freq=4), EOM=True, holiday 2026-04-30 (Thu).
    # Unadjusted dates: 2026-01-31, 2026-04-30, 2026-07-31.
    cal = HolidayCalendar.from_dates(holidays=[date(2026, 4, 30)])

    # Mode 1 (default): adjust_accrual=False
    # Accrual & ICMA reference periods stay unadjusted; only payment_date is adjusted.
    # ModFollowing on 2026-04-30 (holiday, Following=May 1) -> 2026-04-29.
    sched_default = generate_schedule(
        effective_date=date(2026, 1, 31),
        termination_date=date(2026, 7, 31),
        frequency=4,
        calendar=cal,
        business_day_conv=BusinessDayConvention.MODIFIED_FOLLOWING,
        stub_type=StubType.SHORT_FIRST,
        end_of_month=True,
    )
    assert [(p.accrual_start, p.accrual_end, p.payment_date) for p in sched_default] == [
        (date(2026, 1, 31), date(2026, 4, 30), date(2026, 4, 29)),
        (date(2026, 4, 30), date(2026, 7, 31), date(2026, 7, 31)),
    ]
    for p in sched_default:
        assert year_fraction(
            p.accrual_start, p.accrual_end, "Act/Act ICMA", freq=4, ref_periods=p.reference_periods
        ) == pytest.approx(0.25)

    # Mode 2a: adjust_accrual=True with MODIFIED_FOLLOWING
    # 2026-01-31 (Sat) -> 2026-01-30; 2026-04-30 (hol) -> 2026-04-29; 2026-07-31 -> 2026-07-31.
    # Period 0: 89/(4*89)=0.25; Period 1: 93/(4*93)=0.25.
    sched_adj_mf = generate_schedule(
        effective_date=date(2026, 1, 31),
        termination_date=date(2026, 7, 31),
        frequency=4,
        calendar=cal,
        business_day_conv=BusinessDayConvention.MODIFIED_FOLLOWING,
        stub_type=StubType.SHORT_FIRST,
        end_of_month=True,
        adjust_accrual=True,
    )
    assert [(p.accrual_start, p.accrual_end, p.payment_date) for p in sched_adj_mf] == [
        (date(2026, 1, 30), date(2026, 4, 29), date(2026, 4, 29)),
        (date(2026, 4, 29), date(2026, 7, 31), date(2026, 7, 31)),
    ]
    assert sched_adj_mf[0].reference_periods == ((date(2026, 1, 30), date(2026, 4, 29)),)
    assert sched_adj_mf[1].reference_periods == ((date(2026, 4, 29), date(2026, 7, 31)),)
    for p in sched_adj_mf:
        assert year_fraction(
            p.accrual_start, p.accrual_end, "Act/Act ICMA", freq=4, ref_periods=p.reference_periods
        ) == pytest.approx(0.25)

    # Mode 2b: adjust_accrual=True with FOLLOWING
    # 2026-01-31 (Sat) -> 2026-02-02; 2026-04-30 (hol) -> 2026-05-01; 2026-07-31 -> 2026-07-31.
    # Period 0: 88/(4*88)=0.25; Period 1: 91/(4*91)=0.25.
    sched_adj_f = generate_schedule(
        effective_date=date(2026, 1, 31),
        termination_date=date(2026, 7, 31),
        frequency=4,
        calendar=cal,
        business_day_conv=BusinessDayConvention.FOLLOWING,
        stub_type=StubType.SHORT_FIRST,
        end_of_month=True,
        adjust_accrual=True,
    )
    assert [(p.accrual_start, p.accrual_end, p.payment_date) for p in sched_adj_f] == [
        (date(2026, 2, 2), date(2026, 5, 1), date(2026, 5, 1)),
        (date(2026, 5, 1), date(2026, 7, 31), date(2026, 7, 31)),
    ]
    for p in sched_adj_f:
        assert year_fraction(
            p.accrual_start, p.accrual_end, "Act/Act ICMA", freq=4, ref_periods=p.reference_periods
        ) == pytest.approx(0.25)


def test_long_stubs_with_adjust_accrual_contiguous_refs() -> None:
    # LONG_FIRST: effective 2026-01-17 (Sat -> Mon 2026-01-19), termination 2027-03-15 (Mon), freq=2, FOLLOWING.
    # Unadjusted backward grid: 2026-09-15 (Tue), 2026-03-15 (Sun -> Mon 2026-03-16), prev quasi 2025-09-15 (Mon).
    # Contiguous adjusted refs: (2025-09-15..2026-03-16 [182d]), (2026-03-16..2026-09-15 [183d]).
    # Overlap [2026-01-19..2026-03-16] = 12(Jan)+28(Feb)+16(Mar) = 56d => 56/(2*182) + 183/(2*183) = 56/364 + 0.5.
    cal = HolidayCalendar()
    lf = generate_schedule(
        effective_date=date(2026, 1, 17),
        termination_date=date(2027, 3, 15),
        frequency=2,
        calendar=cal,
        business_day_conv=BusinessDayConvention.FOLLOWING,
        stub_type=StubType.LONG_FIRST,
        adjust_accrual=True,
    )
    assert lf[0].accrual_start == date(2026, 1, 19)
    assert lf[0].accrual_end == date(2026, 9, 15)
    assert lf[0].reference_periods == (
        (date(2025, 9, 15), date(2026, 3, 16)),
        (date(2026, 3, 16), date(2026, 9, 15)),
    )
    assert year_fraction(
        lf[0].accrual_start, lf[0].accrual_end, "Act/Act ICMA", freq=2, ref_periods=lf[0].reference_periods
    ) == pytest.approx(56 / 364.0 + 0.5)

    # LONG_LAST: effective 2026-01-15 (Thu), termination 2027-03-14 (Sun -> Mon 2027-03-15), freq=2, FOLLOWING.
    # Forward grid: 2026-07-15 (Wed), 2027-01-15 (Fri), next quasi 2027-07-15 (Thu).
    # Contiguous adjusted refs: (2026-07-15..2027-01-15 [184d]), (2027-01-15..2027-07-15 [181d]).
    # Overlap [2027-01-15..2027-03-15] = 16(Jan)+28(Feb)+15(Mar) = 59d => 0.5 + 59/362.
    ll = generate_schedule(
        effective_date=date(2026, 1, 15),
        termination_date=date(2027, 3, 14),
        frequency=2,
        calendar=cal,
        business_day_conv=BusinessDayConvention.FOLLOWING,
        stub_type=StubType.LONG_LAST,
        adjust_accrual=True,
    )
    assert ll[-1].accrual_start == date(2026, 7, 15)
    assert ll[-1].accrual_end == date(2027, 3, 15)
    assert ll[-1].reference_periods == (
        (date(2026, 7, 15), date(2027, 1, 15)),
        (date(2027, 1, 15), date(2027, 7, 15)),
    )
    assert year_fraction(
        ll[-1].accrual_start, ll[-1].accrual_end, "Act/Act ICMA", freq=2, ref_periods=ll[-1].reference_periods
    ) == pytest.approx(0.5 + 59 / 362.0)


def test_schedule_validation() -> None:
    with pytest.raises(ValueError, match="must be < termination_date"):
        generate_schedule(date(2026, 5, 1), date(2026, 5, 1), frequency=2)

    with pytest.raises(ValueError, match="frequency must be one of"):
        generate_schedule(date(2026, 1, 1), date(2027, 1, 1), frequency=3)

    with pytest.raises(ValueError, match="conflicts with stub_type"):
        generate_schedule(
            date(2026, 1, 1),
            date(2027, 1, 1),
            frequency=2,
            stub_type=StubType.SHORT_FIRST,
            rule=GenerationRule.FORWARD,
        )
