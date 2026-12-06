"""Hand-worked tests for bondengine.pricing."""

from datetime import date
import pytest

from bondengine.cashflows import BondSpec, BondType
from bondengine.daycount import DayCountConvention, year_fraction
from bondengine.pricing import accrued_interest, price_from_yield, yield_from_price
from bondengine.schedule import StubType


def test_hand_worked_3y_8pct_semiannual_at_10pct_yield() -> None:
    # 3-year, 8% semi-annual, 10% yield, settlement on issue date, 30/360:
    # Coupon = 4.0 per period for k=1..6, r = 0.10 / 2 = 0.05.
    # P = 4 * (1 - 1.05^-6)/0.05 + 100 * 1.05^-6 = 20.3027682690 + 74.6215396637 = 94.9243079327
    bond = BondSpec(
        bond_id="HAND_3Y_8PCT",
        bond_type=BondType.FIXED,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2029, 1, 15),
        notional=100.0,
        coupon_rate=0.08,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
    )
    res = price_from_yield(bond, date(2026, 1, 15), 0.10)
    expected = sum(4.0 / (1.05**k) for k in range(1, 7)) + 100.0 / (1.05**6)
    assert expected == pytest.approx(94.9243079327, abs=1e-9)
    assert res.accrued_interest == 0.0
    assert res.dirty_price == pytest.approx(expected, abs=1e-12)
    assert res.clean_price == pytest.approx(expected, abs=1e-12)
    assert res.clean_price == pytest.approx(94.924, abs=1e-3)
    assert yield_from_price(bond, date(2026, 1, 15), res.clean_price) == pytest.approx(0.10, abs=1e-11)


def test_par_bond_on_coupon_date_30_360_and_icma() -> None:
    for dc in (DayCountConvention.THIRTY_360, DayCountConvention.THIRTY_E_360, DayCountConvention.ACT_ACT_ICMA):
        bond = BondSpec(
            bond_id=f"PAR_{dc.name}",
            bond_type=BondType.FIXED,
            issue_date=date(2026, 1, 15),
            maturity_date=date(2030, 1, 15),
            coupon_rate=0.06,
            frequency=2,
            day_count=dc,
        )
        for sett in (date(2026, 1, 15), date(2027, 7, 15)):
            res = price_from_yield(bond, sett, 0.06)
            assert res.accrued_interest == 0.0
            assert res.clean_price == pytest.approx(100.0, abs=1e-12)
            assert res.dirty_price == pytest.approx(100.0, abs=1e-12)


def test_par_bond_feb_month_end_eom_behavior() -> None:
    # Feb month-end EOM schedule: 2024-02-29..2026-08-31 (semi-annual, end_of_month=True)
    # Periods: (2024-02-29..08-31), (08-31..2025-02-28), (02-28..08-31), (08-31..2026-02-28), (02-28..08-31)
    # Under Act/Act ICMA, each regular period has alpha_i = 0.5 => par bond prices at exactly 100.0.
    # Under 30/360 (no Feb adjustment) and 30E/360, Feb 28/29 <-> Aug 31 produces non-0.5 year fractions
    # (30/360: [182,178,183,178,183]/360; 30E/360: [181,178,182,178,182]/360), so coupon == yield != 100.0.
    common = dict(
        bond_type=BondType.FIXED,
        issue_date=date(2024, 2, 29),
        maturity_date=date(2026, 8, 31),
        coupon_rate=0.06,
        frequency=2,
        end_of_month=True,
    )
    sett = date(2024, 2, 29)

    icma_bond = BondSpec("FEB_EOM_ICMA", day_count=DayCountConvention.ACT_ACT_ICMA, **common)
    assert price_from_yield(icma_bond, sett, 0.06).clean_price == pytest.approx(100.0, abs=1e-12)

    us_bond = BondSpec("FEB_EOM_30_360", day_count=DayCountConvention.THIRTY_360, **common)
    us_alphas = [182 / 360, 178 / 360, 183 / 360, 178 / 360, 183 / 360]
    u = 0.0
    expected_us = 0.0
    for idx, a in enumerate(us_alphas):
        u += 2.0 * a
        cf = 6.0 * a + (100.0 if idx == 4 else 0.0)
        expected_us += cf * (1.03 ** (-u))
    res_us = price_from_yield(us_bond, sett, 0.06)
    assert res_us.clean_price == pytest.approx(expected_us, abs=1e-12)
    assert abs(res_us.clean_price - 100.0) > 1e-4

    eu_bond = BondSpec("FEB_EOM_30E_360", day_count=DayCountConvention.THIRTY_E_360, **common)
    eu_alphas = [181 / 360, 178 / 360, 182 / 360, 178 / 360, 182 / 360]
    u = 0.0
    expected_eu = 0.0
    for idx, a in enumerate(eu_alphas):
        u += 2.0 * a
        cf = 6.0 * a + (100.0 if idx == 4 else 0.0)
        expected_eu += cf * (1.03 ** (-u))
    res_eu = price_from_yield(eu_bond, sett, 0.06)
    assert res_eu.clean_price == pytest.approx(expected_eu, abs=1e-12)
    assert abs(res_eu.clean_price - 100.0) > 1e-4


def test_remaining_fraction_30_360_31st_and_month_end_never_negative() -> None:
    # Short first stub period 2026-01-29..2026-04-25 (freq=4, maturity 2026-07-25),
    # settlement=2026-01-31 under 30/360:
    # alpha_0 = yf(01-29, 04-25) = (90 + (25-29))/360 = 86/360
    # elapsed = yf(01-29, 01-31) = (31-29)/360 = 2/360 (since D1=29 != 30, D2 stays 31!)
    # Correct tau_rem = alpha_0 - elapsed = 84/360 (NOT yf(01-31, 04-25) = 85/360!)
    # With yield=8% (r = 0.02 per quarter), u_0 = 4 * (84/360) = 84/90.
    bond = BondSpec(
        bond_id="STUB_31ST",
        bond_type=BondType.FIXED,
        issue_date=date(2026, 1, 29),
        maturity_date=date(2026, 7, 25),
        notional=100.0,
        coupon_rate=0.08,
        frequency=4,
        day_count=DayCountConvention.THIRTY_360,
        stub_type=StubType.SHORT_FIRST,
    )
    sett = date(2026, 1, 31)
    alpha_0 = 86.0 / 360.0
    elapsed = 2.0 / 360.0
    tau_rem = alpha_0 - elapsed  # 84/360
    u_0 = 4.0 * tau_rem  # 84/90
    u_1 = u_0 + 4.0 * (90.0 / 360.0)  # 84/90 + 1.0
    cf_0 = 100.0 * 0.08 * alpha_0
    cf_1 = 100.0 * 0.08 * (90.0 / 360.0) + 100.0
    expected_dirty = cf_0 * (1.02 ** (-u_0)) + cf_1 * (1.02 ** (-u_1))
    expected_ai = 100.0 * 0.08 * elapsed

    res = price_from_yield(bond, sett, 0.08)
    assert res.accrued_interest == pytest.approx(expected_ai, abs=1e-12)
    assert res.dirty_price == pytest.approx(expected_dirty, abs=1e-12)
    assert res.clean_price == pytest.approx(expected_dirty - expected_ai, abs=1e-12)

    # Also check tau_rem >= 0 across every day in a month-end / 31st-date period
    p_start = date(2026, 1, 30)
    p_end = date(2026, 4, 30)
    alpha = year_fraction(p_start, p_end, "30/360")
    for day in range(1, 32):
        if day <= 31:
            d = date(2026, 1, day) if day >= 30 else date(2026, 3, day)
            rem = alpha - year_fraction(p_start, d, "30/360")
            assert rem >= 0.0


def test_between_coupon_icma_and_stubs_pricing() -> None:
    # 1y 6% semi-annual ICMA: 2026-01-15..2027-01-15, settlement 2026-04-15, yield=6%
    # Period 0: 181d (alpha=0.5, cf=3.0); elapsed=90d => ai = 100*0.06*(90/362)
    # tau_rem = 0.5 - 90/362 = 91/362 => u_0 = 91/181, u_1 = 91/181 + 1
    bond = BondSpec(
        bond_id="ICMA_MID",
        bond_type=BondType.FIXED,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2027, 1, 15),
        coupon_rate=0.06,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    sett = date(2026, 4, 15)
    expected_ai = 6.0 * (90.0 / 362.0)
    u0 = 91.0 / 181.0
    expected_dirty = 3.0 * (1.03 ** (-u0)) + 103.0 * (1.03 ** (-(u0 + 1.0)))
    res = price_from_yield(bond, sett, 0.06)
    assert res.accrued_interest == pytest.approx(expected_ai, abs=1e-12)
    assert res.dirty_price == pytest.approx(expected_dirty, abs=1e-12)
    assert res.clean_price == pytest.approx(expected_dirty - expected_ai, abs=1e-12)
    assert yield_from_price(bond, sett, res.clean_price) == pytest.approx(0.06, abs=1e-11)

    # Long first stub ICMA pricing and round-trip: 2026-01-15..2027-03-15
    # alpha_0 = 59/362 + 0.5; coupon_0 = 100 * 0.06 * alpha_0; u_0 = 2 * alpha_0 = 59/181 + 1.0
    long_bond = BondSpec(
        bond_id="ICMA_LONG",
        bond_type=BondType.FIXED,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2027, 3, 15),
        coupon_rate=0.06,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        stub_type=StubType.LONG_FIRST,
    )
    alpha_long = 59.0 / 362.0 + 0.5
    u_long = 2.0 * alpha_long
    expected_long_dirty = (6.0 * alpha_long) * (1.03 ** (-u_long)) + 103.0 * (1.03 ** (-(u_long + 1.0)))
    res_long = price_from_yield(long_bond, date(2026, 1, 15), 0.06)
    assert res_long.dirty_price == pytest.approx(expected_long_dirty, abs=1e-12)
    assert yield_from_price(long_bond, date(2026, 1, 15), res_long.clean_price) == pytest.approx(
        0.06, abs=1e-11
    )


def test_amortizing_bond_per_100_current_outstanding_and_par() -> None:
    bond = BondSpec(
        bond_id="AMORT_PAR",
        bond_type=BondType.AMORTIZING,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2028, 1, 15),
        notional=1000.0,
        coupon_rate=0.06,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
        amortization_schedule=(0.25, 0.25, 0.25, 0.25),
    )
    # Settle on 2026-07-15 (second coupon period starts; current outstanding = 750.0)
    res_par = price_from_yield(bond, date(2026, 7, 15), 0.06)
    assert res_par.current_outstanding == pytest.approx(750.0)
    assert res_par.dirty_pv == pytest.approx(750.0, abs=1e-11)
    assert res_par.clean_pv == pytest.approx(750.0, abs=1e-11)
    assert res_par.accrued_amount == 0.0
    assert res_par.clean_price == pytest.approx(100.0, abs=1e-11)
    assert res_par.dirty_price == pytest.approx(100.0, abs=1e-11)

    # Mid-period settlement 2026-10-15: 90/360 = 0.25 year elapsed on 750 outstanding
    # accrued_amount = 750 * 0.06 * 0.25 = 11.25; per 100 of 750 = 1.5
    res_mid = price_from_yield(bond, date(2026, 10, 15), 0.08)
    assert res_mid.current_outstanding == pytest.approx(750.0)
    assert res_mid.accrued_amount == pytest.approx(11.25, abs=1e-12)
    assert res_mid.accrued_interest == pytest.approx(1.5, abs=1e-12)
    assert accrued_interest(bond, date(2026, 10, 15)) == pytest.approx(1.5, abs=1e-12)
    assert res_mid.dirty_price == pytest.approx(res_mid.clean_price + res_mid.accrued_interest, abs=1e-12)
    assert yield_from_price(bond, date(2026, 10, 15), res_mid.clean_price) == pytest.approx(0.08, abs=1e-10)


def test_zero_coupon_pricing_including_icma() -> None:
    # 2y zero-coupon, default semi-annual, ACT/ACT_ICMA: 2026-01-15..2028-01-15 -> 4 regular half-years
    # At yield = 5%: 100 / 1.025^4 = 90.5950642322
    z_bond = BondSpec(
        bond_id="ZERO_2Y_ICMA",
        bond_type=BondType.ZERO,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2028, 1, 15),
        notional=100.0,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    res = price_from_yield(z_bond, date(2026, 1, 15), 0.05)
    expected = 100.0 / (1.025**4)
    assert res.accrued_interest == 0.0
    assert res.clean_price == pytest.approx(expected, abs=1e-11)
    assert yield_from_price(z_bond, date(2026, 1, 15), res.clean_price) == pytest.approx(0.05, abs=1e-11)


def test_solver_long_bond_overflow_safety_and_error_cases() -> None:
    # 50-year bond (u_max = 100): negative yield round-trip and huge unreachable price rejection
    long_50y = BondSpec(
        bond_id="LONG_50Y",
        bond_type=BondType.FIXED,
        issue_date=date(2026, 1, 15),
        maturity_date=date(2076, 1, 15),
        coupon_rate=0.04,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
    )
    res_neg = price_from_yield(long_50y, date(2026, 1, 15), -0.02)
    assert yield_from_price(long_50y, date(2026, 1, 15), res_neg.clean_price) == pytest.approx(
        -0.02, abs=1e-10
    )

    with pytest.raises(ValueError, match="Cannot bracket target price"):
        yield_from_price(long_50y, date(2026, 1, 15), 1e300)

    with pytest.raises(ValueError, match="Price must be finite and > 0"):
        yield_from_price(long_50y, date(2026, 1, 15), 0.0)

    with pytest.raises(ValueError, match="must be < final accrual_end"):
        price_from_yield(long_50y, date(2076, 1, 15), 0.04)

    with pytest.raises(ValueError, match="must be >= issue_date"):
        price_from_yield(long_50y, date(2026, 1, 14), 0.04)
