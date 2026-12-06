"""Hand-worked tests for bondengine.cashflows."""

from datetime import date
import pytest

from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.cashflows import (
    BondSpec,
    BondType,
    build_cashflows,
    generate_quasi_coupon_periods,
)
from bondengine.daycount import DayCountConvention


def test_fixed_bond_cashflows_3y_semiannual() -> None:
    # 3-year 8% semi-annual fixed bond, notional=100, 30/360 => 6 periods, each 4.0 coupon, 100.0 principal at end
    bond = BondSpec(
        bond_id="FIXED_3Y_8",
        bond_type=BondType.FIXED,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2029, 1, 15),
        notional=100.0,
        coupon_rate=0.08,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
    )
    cfs = build_cashflows(bond)
    assert len(cfs) == 6
    assert all(cf.coupon_amount == pytest.approx(4.0) for cf in cfs)
    assert [cf.principal_amount for cf in cfs] == [0.0, 0.0, 0.0, 0.0, 0.0, 100.0]
    assert [cf.total_amount for cf in cfs] == [4.0, 4.0, 4.0, 4.0, 4.0, 104.0]


def test_zero_coupon_cashflow_and_icma_quasi_periods() -> None:
    bond = BondSpec(
        bond_id="ZERO_ICMA",
        bond_type=BondType.ZERO,
        issue_date=date(2026, 3, 15),
        maturity_date=date(2027, 7, 15),
        notional=1000.0,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    cfs = build_cashflows(bond)
    assert len(cfs) == 1
    cf = cfs[0]
    assert cf.coupon_amount == 0.0
    assert cf.principal_amount == 1000.0
    assert cf.total_amount == 1000.0
    # Quasi-coupon periods backward from 2027-07-15 (semi-annual):
    # (2026-01-15..2026-07-15), (2026-07-15..2027-01-15), (2027-01-15..2027-07-15)
    assert cf.reference_periods == (
        (date(2026, 1, 15), date(2026, 7, 15)),
        (date(2026, 7, 15), date(2027, 1, 15)),
        (date(2027, 1, 15), date(2027, 7, 15)),
    )
    # Also verify generate_quasi_coupon_periods directly with EOM
    eom_refs = generate_quasi_coupon_periods(
        date(2024, 3, 15), date(2025, 2, 28), frequency=2, end_of_month=True
    )
    assert eom_refs == (
        (date(2024, 2, 29), date(2024, 8, 31)),
        (date(2024, 8, 31), date(2025, 2, 28)),
    )


def test_amortizing_bond_cashflows_equal_principal() -> None:
    # 2-year semi-annual, notional=1000, coupon=6%, 30/360, 25% principal each period:
    # Period 0: out=1000, cpn=30.0, prin=250, total=280.0
    # Period 1: out=750,  cpn=22.5, prin=250, total=272.5
    # Period 2: out=500,  cpn=15.0, prin=250, total=265.0
    # Period 3: out=250,  cpn=7.5,  prin=250, total=257.5
    bond = BondSpec(
        bond_id="AMORT_2Y",
        bond_type=BondType.AMORTIZING,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2028, 1, 15),
        notional=1000.0,
        coupon_rate=0.06,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
        amortization_schedule=(0.25, 0.25, 0.25, 0.25),
    )
    cfs = build_cashflows(bond)
    assert [cf.outstanding_notional for cf in cfs] == pytest.approx([1000.0, 750.0, 500.0, 250.0])
    assert [cf.coupon_amount for cf in cfs] == pytest.approx([30.0, 22.5, 15.0, 7.5])
    assert [cf.principal_amount for cf in cfs] == pytest.approx([250.0, 250.0, 250.0, 250.0])
    assert [cf.total_amount for cf in cfs] == pytest.approx([280.0, 272.5, 265.0, 257.5])


def test_bond_and_cashflow_validation() -> None:
    with pytest.raises(ValueError, match="notional must be > 0"):
        BondSpec("B1", BondType.FIXED, date(2026, 1, 1), date(2027, 1, 1), notional=0.0)

    with pytest.raises(ValueError, match="ZERO bond must have coupon_rate=0.0"):
        BondSpec("B2", BondType.ZERO, date(2026, 1, 1), date(2027, 1, 1), coupon_rate=0.05)

    with pytest.raises(ValueError, match="requires a non-empty amortization_schedule"):
        BondSpec("B3", BondType.AMORTIZING, date(2026, 1, 1), date(2027, 1, 1), coupon_rate=0.05)

    with pytest.raises(ValueError, match="must sum to 1.0"):
        BondSpec(
            "B4",
            BondType.AMORTIZING,
            date(2026, 1, 1),
            date(2027, 1, 1),
            coupon_rate=0.05,
            amortization_schedule=(0.4, 0.4),
        )

    bad_len = BondSpec(
        "B5",
        BondType.AMORTIZING,
        date(2026, 1, 1),
        date(2028, 1, 1),
        coupon_rate=0.05,
        frequency=2,
        amortization_schedule=(0.5, 0.5),
    )
    with pytest.raises(ValueError, match="must match schedule periods"):
        build_cashflows(bad_len)

    # Adjusted payment date preserved cleanly alongside unadjusted accrual
    cal = HolidayCalendar.from_dates([date(2026, 7, 15)])
    adj_bond = BondSpec(
        "B6",
        BondType.FIXED,
        date(2026, 1, 15),
        date(2027, 1, 15),
        coupon_rate=0.06,
        business_day_conv=BusinessDayConvention.FOLLOWING,
    )
    adj_cfs = build_cashflows(adj_bond, calendar=cal)
    assert adj_cfs[0].accrual_end == date(2026, 7, 15)
    assert adj_cfs[0].payment_date == date(2026, 7, 16)
