"""Hand-worked and property tests for bondengine.curve."""

from datetime import date
import math
import pytest

from bondengine.cashflows import BondSpec, BondType
from bondengine.curve import (
    BondQuote,
    DepositQuote,
    ExtrapolationMethod,
    InterpolationMethod,
    bootstrap_curve,
    price_bond_on_curve,
)
from bondengine.daycount import DayCountConvention


@pytest.mark.parametrize(
    "interp",
    [InterpolationMethod.LOG_LINEAR_DF, InterpolationMethod.LINEAR_ZERO],
)
def test_bootstrap_reprices_all_inputs_under_both_interpolations(
    interp: InterpolationMethod,
) -> None:
    anchor = date(2026, 1, 15)
    quotes = [
        DepositQuote("DEP_6M", anchor, date(2026, 7, 15), rate=0.045, day_count=DayCountConvention.ACT_360),
        DepositQuote("DEP_1Y", anchor, date(2027, 1, 15), rate=0.0475, day_count=DayCountConvention.ACT_360),
        BondQuote("BOND_18M", anchor, date(2027, 7, 15), coupon_rate=0.049, clean_price=99.85, frequency=2),
        BondQuote("BOND_2Y", anchor, date(2028, 1, 15), coupon_rate=0.050, clean_price=100.0, frequency=2),
        BondQuote("BOND_3Y", anchor, date(2029, 1, 15), coupon_rate=0.0525, clean_price=100.25, frequency=2),
    ]
    curve = bootstrap_curve(quotes, interpolation=interp)

    # Verify deposit repricing: 1/DF(T) - 1 == r * tau
    for q in quotes[:2]:
        assert isinstance(q, DepositQuote)
        tau = (q.maturity_date - q.settlement_date).days / 360.0
        implied_r = (1.0 / curve.discount_factor(q.maturity_date) - 1.0) / tau
        assert implied_r == pytest.approx(q.rate, abs=1e-12)

    # Verify bond repricing against clean_price (and dirty_price = clean + accrued)
    for q in quotes[2:]:
        assert isinstance(q, BondQuote)
        priced = price_bond_on_curve(q.to_bond_spec(), anchor, curve)
        assert priced["clean_price"] == pytest.approx(q.clean_price, abs=1e-10)
        assert priced["dirty_price"] == pytest.approx(
            priced["clean_price"] + priced["accrued_interest"], abs=1e-12
        )


def test_bootstrap_seasoned_bond_against_dirty_price_and_intermediate_cf() -> None:
    # Seasoned 1.5Y quarterly bond settled mid-period (2026-03-15 inside 2026-01-15..2026-04-15),
    # so accrued = 100 * 0.06 * (60/360) = 1.00, dirty = 101.20 + 1.00 = 102.20,
    # and coupons on 2026-10-15, 2027-01-15, 2027-04-15 fall inside (2026-09-15, 2027-07-15).
    anchor = date(2026, 3, 15)
    quotes = [
        DepositQuote("DEP_6M", anchor, date(2026, 9, 15), rate=0.04, day_count=DayCountConvention.ACT_360),
        BondQuote(
            "SEASONED_QTR",
            settlement_date=anchor,
            issue_date=date(2026, 1, 15),
            maturity_date=date(2027, 7, 15),
            coupon_rate=0.06,
            clean_price=101.20,
            frequency=4,
            day_count=DayCountConvention.THIRTY_360,
        ),
    ]
    for interp in (InterpolationMethod.LOG_LINEAR_DF, InterpolationMethod.LINEAR_ZERO):
        curve = bootstrap_curve(quotes, interpolation=interp)
        priced = price_bond_on_curve(quotes[1].to_bond_spec(), anchor, curve)
        assert priced["accrued_interest"] == pytest.approx(1.00, abs=1e-12)
        assert priced["clean_price"] == pytest.approx(101.20, abs=1e-10)
        assert priced["dirty_price"] == pytest.approx(102.20, abs=1e-10)


def test_negative_rates_allowed_and_positive_dfs_enforced() -> None:
    anchor = date(2026, 1, 15)
    quotes = [
        DepositQuote("NEG_6M", anchor, date(2026, 7, 15), rate=-0.01, day_count=DayCountConvention.ACT_360),
        BondQuote("NEG_1Y", anchor, date(2027, 1, 15), coupon_rate=0.0, clean_price=101.5, frequency=2),
    ]
    curve = bootstrap_curve(quotes)
    assert curve.discount_factor(date(2026, 7, 15)) > 1.0
    assert curve.discount_factor(date(2027, 1, 15)) == pytest.approx(1.015, abs=1e-10)
    assert curve.zero_rate(date(2027, 1, 15)) < 0.0

    # Rate so negative that 1 + r*tau <= 0 must be rejected
    bad_dep = [DepositQuote("BAD_NEG", anchor, date(2027, 1, 15), rate=-1.5, day_count=DayCountConvention.ACT_360)]
    with pytest.raises(ValueError, match="non-positive"):
        bootstrap_curve(bad_dep)


def test_boundary_extrapolation_and_short_end_policies() -> None:
    anchor = date(2026, 1, 15)
    quotes = [
        DepositQuote("DEP_6M", anchor, date(2026, 7, 15), rate=0.04),
        DepositQuote("DEP_1Y", anchor, date(2027, 1, 15), rate=0.05),
    ]
    # Default extrapolation=RAISE forbids querying after last node
    curve_strict = bootstrap_curve(quotes)
    with pytest.raises(ValueError, match="extrapolation=RAISE"):
        curve_strict.discount_factor(date(2027, 6, 1))

    # Explicit short_end=RAISE forbids querying strictly before first node
    curve_no_short = bootstrap_curve(quotes, short_end=ExtrapolationMethod.RAISE)
    with pytest.raises(ValueError, match="short_end=RAISE"):
        curve_no_short.discount_factor(date(2026, 3, 1))

    # Explicit FLAT_ZERO and FLAT_FORWARD work cleanly beyond last node
    curve_fz = bootstrap_curve(quotes, extrapolation=ExtrapolationMethod.FLAT_ZERO)
    z_1y = curve_fz.zero_rate(date(2027, 1, 15))
    assert curve_fz.zero_rate(date(2028, 1, 15)) == pytest.approx(z_1y, abs=1e-12)

    curve_ff = bootstrap_curve(quotes, extrapolation=ExtrapolationMethod.FLAT_FORWARD)
    df_1y = curve_ff.discount_factor(date(2027, 1, 15))
    df_6m = curve_ff.discount_factor(date(2026, 7, 15))
    t_6m = curve_ff.time_from_date(date(2026, 7, 15))
    t_1y = curve_ff.time_from_date(date(2027, 1, 15))
    t_2y = curve_ff.time_from_date(date(2028, 1, 15))
    fwd = -(math.log(df_1y) - math.log(df_6m)) / (t_1y - t_6m)
    assert curve_ff.discount_factor(date(2028, 1, 15)) == pytest.approx(
        df_1y * math.exp(-fwd * (t_2y - t_1y)), abs=1e-12
    )


def test_curve_forward_settling_bond_pricing() -> None:
    anchor = date(2026, 1, 15)
    quotes = [
        DepositQuote("DEP_6M", anchor, date(2026, 7, 15), rate=0.04, day_count=DayCountConvention.ACT_365F),
        DepositQuote("DEP_2Y", anchor, date(2028, 1, 15), rate=0.05, day_count=DayCountConvention.ACT_365F),
    ]
    curve = bootstrap_curve(quotes)
    z_bond = BondSpec("Z", BondType.ZERO, date(2026, 7, 15), date(2028, 1, 15), notional=100.0)
    priced = price_bond_on_curve(z_bond, date(2026, 7, 15), curve)
    expected = 100.0 * (curve.discount_factor(date(2028, 1, 15)) / curve.discount_factor(date(2026, 7, 15)))
    assert priced["clean_price"] == pytest.approx(expected, abs=1e-12)
