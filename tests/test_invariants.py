"""Hypothesis property-based invariant tests for bondengine."""

from datetime import date, timedelta
from hypothesis import given, settings, strategies as st
import pytest

from bondengine.cashflows import BondSpec, BondType, build_cashflows
from bondengine.curve import (
    BondQuote,
    DepositQuote,
    InterpolationMethod,
    bootstrap_curve,
    price_bond_on_curve,
)
from bondengine.daycount import DayCountConvention
from bondengine.pricing import price_batch_from_yield, price_from_yield, yield_from_price
from bondengine.schedule import StubType


_PAR_DCS = st.sampled_from([
    DayCountConvention.THIRTY_360,
    DayCountConvention.THIRTY_E_360,
    DayCountConvention.ACT_ACT_ICMA,
])
_ALL_DCS = st.sampled_from(list(DayCountConvention))
_FREQS = st.sampled_from([1, 2, 4])


@settings(max_examples=40, deadline=None)
@given(
    dc=_PAR_DCS,
    freq=_FREQS,
    years=st.integers(min_value=1, max_value=10),
    cpn=st.floats(min_value=0.005, max_value=0.15, allow_nan=False, allow_infinity=False),
    coupon_step=st.integers(min_value=0, max_value=9),
    day_of_month=st.integers(min_value=1, max_value=28),
)
def test_invariant_par_bond_on_coupon_date_prices_at_100(
    dc: DayCountConvention, freq: int, years: int, cpn: float, coupon_step: int, day_of_month: int
) -> None:
    """Par=100 holds when frequency * alpha_i == 1.0 (regular non-Feb-EOM 30/360, 30E/360, Act/Act ICMA)."""
    issue = date(2026, 1, day_of_month)
    maturity = date(2026 + years, 1, day_of_month)
    bond = BondSpec(
        "PAR_INV",
        BondType.FIXED,
        issue,
        maturity,
        notional=100.0,
        coupon_rate=cpn,
        frequency=freq,
        day_count=dc,
    )
    cfs = build_cashflows(bond)
    idx = coupon_step % len(cfs)
    sett = cfs[idx].accrual_start
    res = price_from_yield(bond, sett, cpn)
    assert res.accrued_interest == pytest.approx(0.0, abs=1e-12)
    assert res.clean_price == pytest.approx(100.0, abs=1e-9)
    assert res.dirty_price == pytest.approx(100.0, abs=1e-9)


@settings(max_examples=50, deadline=None)
@given(
    btype=st.sampled_from([BondType.FIXED, BondType.ZERO, BondType.AMORTIZING]),
    dc=_ALL_DCS,
    freq=_FREQS,
    years=st.integers(min_value=1, max_value=6),
    cpn=st.floats(min_value=0.01, max_value=0.12, allow_nan=False, allow_infinity=False),
    offset_frac=st.floats(min_value=0.0, max_value=0.85, allow_nan=False, allow_infinity=False),
    y1=st.floats(min_value=-0.03, max_value=0.10, allow_nan=False, allow_infinity=False),
    dy=st.floats(min_value=1e-4, max_value=0.08, allow_nan=False, allow_infinity=False),
)
def test_invariants_monotonic_dirty_clean_roundtrip_determinism(
    btype: BondType,
    dc: DayCountConvention,
    freq: int,
    years: int,
    cpn: float,
    offset_frac: float,
    y1: float,
    dy: float,
) -> None:
    issue = date(2026, 1, 15)
    maturity = date(2026 + years, 1, 15)
    eff_cpn = 0.0 if btype == BondType.ZERO else cpn
    amort = tuple([1.0 / (years * freq)] * (years * freq)) if btype == BondType.AMORTIZING else None
    bond = BondSpec(
        "HYP_BOND",
        btype,
        issue,
        maturity,
        notional=1000.0,
        coupon_rate=eff_cpn,
        frequency=freq,
        day_count=dc,
        stub_type=StubType.SHORT_FIRST,
        amortization_schedule=amort,
    )
    span = (maturity - issue).days
    sett = issue + timedelta(days=int(offset_frac * max(1, span - 10)))
    y2 = y1 + dy

    p1 = price_from_yield(bond, sett, y1)
    p2 = price_from_yield(bond, sett, y2)

    # 1. Price falls strictly as yield rises
    assert p1.dirty_price > p2.dirty_price
    assert p1.clean_price > p2.clean_price

    # 2. dirty = clean + accrued
    assert p1.dirty_price == pytest.approx(p1.clean_price + p1.accrued_interest, abs=1e-11)
    assert p1.dirty_pv == pytest.approx(p1.clean_pv + p1.accrued_amount, abs=1e-10)

    # 3. Price -> yield -> price round-trip within 1e-9
    solved_y = yield_from_price(bond, sett, p1.clean_price, is_clean=True)
    p_round = price_from_yield(bond, sett, solved_y)
    assert p_round.clean_price == pytest.approx(p1.clean_price, abs=1e-9)

    # 4. Identical input gives identical output (bit-exact determinism)
    p1_repeat = price_from_yield(bond, sett, y1)
    assert p1 == p1_repeat

    # 5. Batch matches single pricing
    b_res = price_batch_from_yield([bond], [sett], [y1])
    assert float(b_res.clean_price[0]) == pytest.approx(p1.clean_price, abs=1e-10)
    assert float(b_res.dirty_price[0]) == pytest.approx(p1.dirty_price, abs=1e-10)


@settings(max_examples=25, deadline=None)
@given(
    r_short=st.floats(min_value=-0.01, max_value=0.08, allow_nan=False, allow_infinity=False),
    c2=st.floats(min_value=0.01, max_value=0.09, allow_nan=False, allow_infinity=False),
    px2=st.floats(min_value=95.0, max_value=105.0, allow_nan=False, allow_infinity=False),
    interp=st.sampled_from(list(InterpolationMethod)),
)
def test_invariant_curve_reprices_inputs(
    r_short: float, c2: float, px2: float, interp: InterpolationMethod
) -> None:
    anchor = date(2026, 1, 15)
    quotes = [
        DepositQuote("D6M", anchor, date(2026, 7, 15), rate=r_short),
        BondQuote("B2Y", anchor, date(2028, 1, 15), coupon_rate=c2, clean_price=px2),
    ]
    curve = bootstrap_curve(quotes, interpolation=interp)
    tau = (quotes[0].maturity_date - anchor).days / 360.0
    implied_r = (1.0 / curve.discount_factor(quotes[0].maturity_date) - 1.0) / tau
    assert implied_r == pytest.approx(r_short, abs=1e-11)
    repriced = price_bond_on_curve(quotes[1].to_bond_spec(), anchor, curve)
    assert repriced["clean_price"] == pytest.approx(px2, abs=1e-9)
