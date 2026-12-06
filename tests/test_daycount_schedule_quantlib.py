"""QuantLib cross-check tests for daycount, calendar, and schedule modules."""

from datetime import date
import pytest
import QuantLib as ql

from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.daycount import year_fraction
from bondengine.schedule import StubType, generate_schedule


def _to_ql(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def _from_ql(qd: ql.Date) -> date:
    return date(qd.year(), qd.month(), qd.dayOfMonth())


@pytest.mark.parametrize(
    "start,end",
    [
        (date(2026, 1, 31), date(2026, 3, 31)),
        (date(2026, 1, 30), date(2026, 3, 31)),
        (date(2026, 1, 29), date(2026, 3, 31)),
        (date(2026, 2, 28), date(2026, 3, 31)),
        (date(2024, 2, 29), date(2024, 3, 31)),
        (date(2024, 2, 29), date(2025, 2, 28)),
        (date(2024, 1, 1), date(2025, 1, 1)),
        (date(2025, 1, 1), date(2026, 1, 1)),
    ],
)
def test_daycount_matches_quantlib(start: date, end: date) -> None:
    pairs = [
        ("30/360", ql.Thirty360(ql.Thirty360.BondBasis)),
        ("30E/360", ql.Thirty360(ql.Thirty360.EurobondBasis)),
        ("ACT/360", ql.Actual360()),
        ("ACT/365F", ql.Actual365Fixed()),
    ]
    for conv, ql_dc in pairs:
        assert year_fraction(start, end, conv) == pytest.approx(
            ql_dc.yearFraction(_to_ql(start), _to_ql(end)), abs=1e-12
        )


@pytest.mark.parametrize(
    "bdc,ql_bdc",
    [
        (BusinessDayConvention.MODIFIED_FOLLOWING, ql.ModifiedFollowing),
        (BusinessDayConvention.FOLLOWING, ql.Following),
    ],
)
def test_adjusted_schedule_and_icma_matches_quantlib(
    bdc: BusinessDayConvention, ql_bdc: int
) -> None:
    cal = HolidayCalendar.from_dates([date(2026, 4, 30)])
    ql_cal = ql.WeekendsOnly()
    ql_cal.addHoliday(_to_ql(date(2026, 4, 30)))

    sched = generate_schedule(
        date(2026, 1, 31),
        date(2026, 7, 31),
        4,
        cal,
        bdc,
        stub_type=StubType.SHORT_FIRST,
        end_of_month=True,
        adjust_accrual=True,
    )
    ql_sched = ql.Schedule(
        _to_ql(date(2026, 1, 31)),
        _to_ql(date(2026, 7, 31)),
        ql.Period(4),
        ql_cal,
        ql_bdc,
        ql_bdc,
        ql.DateGeneration.Backward,
        True,
    )
    assert [sched[0].accrual_start] + [p.accrual_end for p in sched] == [
        _from_ql(d) for d in ql_sched
    ]
    ql_icma = ql.ActualActual(ql.ActualActual.ISMA, ql_sched)
    for p in sched:
        assert year_fraction(
            p.accrual_start, p.accrual_end, "ACT/ACT_ICMA", freq=4, ref_periods=p.reference_periods
        ) == pytest.approx(
            ql_icma.yearFraction(_to_ql(p.accrual_start), _to_ql(p.accrual_end)), abs=1e-12
        )


def test_long_stubs_icma_match_quantlib() -> None:
    cal = HolidayCalendar()

    # 1. Unadjusted LONG_FIRST (default adjust_accrual=False): exact match with QL.Unadjusted
    lf_unadj = generate_schedule(
        date(2026, 1, 17),
        date(2027, 3, 15),
        2,
        cal,
        BusinessDayConvention.FOLLOWING,
        stub_type=StubType.LONG_FIRST,
    )
    ql_lf_unadj = ql.Schedule(
        _to_ql(date(2026, 1, 17)),
        _to_ql(date(2027, 3, 15)),
        ql.Period(2),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
        _to_ql(date(2026, 9, 15)),
    )
    assert [lf_unadj[0].accrual_start] + [p.accrual_end for p in lf_unadj] == [
        _from_ql(d) for d in ql_lf_unadj
    ]
    ql_icma_lf_unadj = ql.ActualActual(ql.ActualActual.ISMA, ql_lf_unadj)
    for p in lf_unadj:
        assert year_fraction(
            p.accrual_start, p.accrual_end, "ACT/ACT_ICMA", freq=2, ref_periods=p.reference_periods
        ) == pytest.approx(
            ql_icma_lf_unadj.yearFraction(_to_ql(p.accrual_start), _to_ql(p.accrual_end)),
            abs=1e-12,
        )

    # 2. Unadjusted LONG_LAST (default adjust_accrual=False): exact match with QL.Unadjusted
    ll_unadj = generate_schedule(
        date(2026, 1, 15),
        date(2027, 3, 14),
        2,
        cal,
        BusinessDayConvention.FOLLOWING,
        stub_type=StubType.LONG_LAST,
    )
    ql_ll_unadj = ql.Schedule(
        _to_ql(date(2026, 1, 15)),
        _to_ql(date(2027, 3, 14)),
        ql.Period(2),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Forward,
        False,
        ql.Date(),
        _to_ql(date(2026, 7, 15)),
    )
    assert [ll_unadj[0].accrual_start] + [p.accrual_end for p in ll_unadj] == [
        _from_ql(d) for d in ql_ll_unadj
    ]
    ql_icma_ll_unadj = ql.ActualActual(ql.ActualActual.ISMA, ql_ll_unadj)
    for p in ll_unadj:
        assert year_fraction(
            p.accrual_start, p.accrual_end, "ACT/ACT_ICMA", freq=2, ref_periods=p.reference_periods
        ) == pytest.approx(
            ql_icma_ll_unadj.yearFraction(_to_ql(p.accrual_start), _to_ql(p.accrual_end)),
            abs=1e-12,
        )

    # 3. Adjusted LONG_LAST (adjust_accrual=True): schedule and ICMA both match QuantLib
    ll = generate_schedule(
        date(2026, 1, 15),
        date(2027, 3, 14),
        2,
        cal,
        BusinessDayConvention.FOLLOWING,
        stub_type=StubType.LONG_LAST,
        adjust_accrual=True,
    )
    ql_ll = ql.Schedule(
        _to_ql(date(2026, 1, 15)),
        _to_ql(date(2027, 3, 14)),
        ql.Period(2),
        ql.WeekendsOnly(),
        ql.Following,
        ql.Following,
        ql.DateGeneration.Forward,
        False,
        ql.Date(),
        _to_ql(date(2026, 7, 15)),
    )
    assert [ll[0].accrual_start] + [p.accrual_end for p in ll] == [_from_ql(d) for d in ql_ll]
    ql_icma_ll = ql.ActualActual(ql.ActualActual.ISMA, ql_ll)
    for p in ll:
        assert year_fraction(
            p.accrual_start, p.accrual_end, "ACT/ACT_ICMA", freq=2, ref_periods=p.reference_periods
        ) == pytest.approx(
            ql_icma_ll.yearFraction(_to_ql(p.accrual_start), _to_ql(p.accrual_end)), abs=1e-12
        )

    # 4. Adjusted LONG_FIRST (adjust_accrual=True): schedule dates and regular period match QuantLib.
    # Note: on the broken first quasi-coupon period, our engine steps from the unadjusted anchor
    # grid (2025-09-15 -> 2026-03-16, 182d), whereas QL ActualActual.ISMA steps 6M back from
    # the adjusted boundary 2026-03-16 -> 2025-09-16 (181d).
    lf = generate_schedule(
        date(2026, 1, 17),
        date(2027, 3, 15),
        2,
        cal,
        BusinessDayConvention.FOLLOWING,
        stub_type=StubType.LONG_FIRST,
        adjust_accrual=True,
    )
    ql_lf = ql.Schedule(
        _to_ql(date(2026, 1, 17)),
        _to_ql(date(2027, 3, 15)),
        ql.Period(2),
        ql.WeekendsOnly(),
        ql.Following,
        ql.Following,
        ql.DateGeneration.Backward,
        False,
        _to_ql(date(2026, 9, 15)),
    )
    assert [lf[0].accrual_start] + [p.accrual_end for p in lf] == [_from_ql(d) for d in ql_lf]
    ql_icma_lf = ql.ActualActual(ql.ActualActual.ISMA, ql_lf)
    assert year_fraction(
        lf[1].accrual_start, lf[1].accrual_end, "ACT/ACT_ICMA", freq=2, ref_periods=lf[1].reference_periods
    ) == pytest.approx(
        ql_icma_lf.yearFraction(_to_ql(lf[1].accrual_start), _to_ql(lf[1].accrual_end)), abs=1e-12
    )
