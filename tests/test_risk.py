"""Hand-worked and central-finite-difference verification tests for bondengine.risk."""

from datetime import date
import pytest

from bondengine.cashflows import BondSpec, BondType
from bondengine.daycount import DayCountConvention
from bondengine.pricing import price_from_yield
from bondengine.risk import bond_risk


def _assert_matches_finite_difference(bond: BondSpec, sett: date, ytm: float) -> None:
    r = bond_risk(bond, sett, ytm)
    p0 = price_from_yield(bond, sett, ytm)

    h = 1e-6
    p_up = price_from_yield(bond, sett, ytm + h)
    p_dn = price_from_yield(bond, sett, ytm - h)
    fd_mod_dur = -(p_up.dirty_price - p_dn.dirty_price) / (2.0 * h * p0.dirty_price)

    h_conv = 1e-4
    pc_up = price_from_yield(bond, sett, ytm + h_conv)
    pc_dn = price_from_yield(bond, sett, ytm - h_conv)
    fd_convexity = (pc_up.dirty_price - 2.0 * p0.dirty_price + pc_dn.dirty_price) / (
        (h_conv**2) * p0.dirty_price
    )

    bp = 1e-4
    fd_dv01 = -(pc_up.dirty_price - pc_dn.dirty_price) / 2.0
    fd_dv01_pv = -(pc_up.dirty_pv - pc_dn.dirty_pv) / 2.0

    assert r.modified_duration == pytest.approx(fd_mod_dur, rel=1e-7, abs=1e-8)
    assert r.convexity == pytest.approx(fd_convexity, rel=1e-6, abs=1e-6)
    assert r.dv01 == pytest.approx(fd_dv01, rel=1e-6, abs=1e-7)
    assert r.dv01_pv == pytest.approx(fd_dv01_pv, rel=1e-6, abs=1e-7)
    assert r.dv01 > 0.0


def test_risk_zero_coupon_hand_worked_and_fd() -> None:
    # 2y zero-coupon, freq=2, ACT/365F, sett on issue: u = 4, t = u/f = 2.0 years.
    # Macaulay duration == 2.0 exactly!
    # Modified duration == 2.0 / (1 + y/2).
    # Convexity == 2.0 * (2.0 + 0.5) / (1 + y/2)^2 = 5.0 / 1.025^2.
    z = BondSpec(
        "Z_2Y",
        BondType.ZERO,
        date(2026, 1, 15),
        date(2028, 1, 15),
        notional=100.0,
        frequency=2,
        day_count=DayCountConvention.ACT_365F,
    )
    r = bond_risk(z, date(2026, 1, 15), 0.05)
    assert r.macaulay_duration == pytest.approx(2.0, abs=1e-12)
    assert r.modified_duration == pytest.approx(2.0 / 1.025, abs=1e-12)
    assert r.convexity == pytest.approx(5.0 / (1.025**2), abs=1e-12)
    _assert_matches_finite_difference(z, date(2026, 1, 15), 0.05)


def test_risk_between_coupon_fixed_and_icma_fd() -> None:
    # Between-coupon settlement under 30/360 and ACT/ACT_ICMA
    b1 = BondSpec(
        "FIXED_3Y",
        BondType.FIXED,
        date(2026, 1, 15),
        date(2029, 1, 15),
        notional=100.0,
        coupon_rate=0.08,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
    )
    _assert_matches_finite_difference(b1, date(2026, 4, 10), 0.07)

    b2 = BondSpec(
        "FIXED_ICMA",
        BondType.FIXED,
        date(2026, 1, 15),
        date(2031, 1, 15),
        notional=1000.0,
        coupon_rate=0.055,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    _assert_matches_finite_difference(b2, date(2026, 9, 20), 0.062)


def test_risk_amortizing_coupon_date_and_between_coupon_fd() -> None:
    amort = BondSpec(
        "AMORT_2Y",
        BondType.AMORTIZING,
        date(2026, 1, 15),
        date(2028, 1, 15),
        notional=1000.0,
        coupon_rate=0.06,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
        amortization_schedule=(0.25, 0.25, 0.25, 0.25),
    )
    # On coupon date (2026-07-15, current_outstanding = 750)
    _assert_matches_finite_difference(amort, date(2026, 7, 15), 0.06)
    # Between coupon dates (2026-10-15, current_outstanding = 750)
    _assert_matches_finite_difference(amort, date(2026, 10, 15), 0.08)
    # Negative yield check
    _assert_matches_finite_difference(amort, date(2026, 10, 15), -0.015)
