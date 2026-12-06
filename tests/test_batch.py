"""Vectorized batch pricing, curve pricing, and risk parity tests vs scalar."""

from datetime import date, timedelta
import random
import numpy as np
import pytest

from bondengine.cashflows import BondSpec, BondType, build_cashflows
from bondengine.curve import (
    BondQuote,
    DepositQuote,
    ExtrapolationMethod,
    InterpolationMethod,
    bootstrap_curve,
    price_batch_on_curve,
    price_bond_on_curve,
)
from bondengine.daycount import DayCountConvention
from bondengine.pricing import (
    price_batch_from_yield,
    price_from_yield,
    yield_batch_from_price,
)
from bondengine.risk import bond_risk, risk_batch


def _random_bonds(seed: int, count: int) -> tuple[list[BondSpec], list[date], list[float]]:
    rng = random.Random(seed)
    bonds: list[BondSpec] = []
    setts: list[date] = []
    yields: list[float] = []
    dcs = [
        DayCountConvention.THIRTY_360,
        DayCountConvention.THIRTY_E_360,
        DayCountConvention.ACT_360,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_ACT_ICMA,
    ]
    freqs = [1, 2, 4, 12]
    btypes = [BondType.FIXED, BondType.ZERO, BondType.AMORTIZING]

    for idx in range(count):
        btype = rng.choice(btypes)
        dc = rng.choice(dcs)
        freq = rng.choice(freqs)
        issue = date(2026, 1, 15) + timedelta(days=rng.randint(0, 60))
        years = rng.randint(1, 5)
        maturity = date(issue.year + years, issue.month, min(issue.day, 28))
        notional = rng.choice([100.0, 1000.0, 250000.0])
        cpn = 0.0 if btype == BondType.ZERO else rng.uniform(0.01, 0.12)

        amort = None
        if btype == BondType.AMORTIZING:
            dummy = BondSpec(
                f"D_{idx}",
                BondType.FIXED,
                issue,
                maturity,
                notional=notional,
                coupon_rate=cpn,
                frequency=freq,
                day_count=dc,
            )
            n_per = len(build_cashflows(dummy))
            weights = [rng.uniform(0.5, 2.0) for _ in range(n_per)]
            w_sum = sum(weights)
            amort = tuple(w / w_sum for w in weights)

        bond = BondSpec(
            bond_id=f"RAND_{idx}",
            bond_type=btype,
            issue_date=issue,
            maturity_date=maturity,
            notional=notional,
            coupon_rate=cpn,
            frequency=freq,
            day_count=dc,
            amortization_schedule=amort,
        )
        span_days = (maturity - issue).days
        sett = issue + timedelta(days=rng.randint(0, max(0, span_days - 40)))
        ytm = rng.uniform(-0.02, 0.15)
        bonds.append(bond)
        setts.append(sett)
        yields.append(ytm)

    return bonds, setts, yields


def test_batch_pricing_and_risk_match_scalar_on_120_random_bonds() -> None:
    bonds, setts, yields = _random_bonds(seed=42, count=120)

    batch_p = price_batch_from_yield(bonds, setts, yields)
    batch_r = risk_batch(bonds, setts, yields)

    for i, (b, s, y) in enumerate(zip(bonds, setts, yields)):
        sp = price_from_yield(b, s, y)
        sr = bond_risk(b, s, y)
        assert batch_p.clean_price[i] == pytest.approx(sp.clean_price, abs=1e-10)
        assert batch_p.dirty_price[i] == pytest.approx(sp.dirty_price, abs=1e-10)
        assert batch_p.accrued_interest[i] == pytest.approx(sp.accrued_interest, abs=1e-10)
        assert batch_p.clean_pv[i] == pytest.approx(sp.clean_pv, rel=1e-12, abs=1e-10)
        assert batch_p.dirty_pv[i] == pytest.approx(sp.dirty_pv, rel=1e-12, abs=1e-10)
        assert batch_p.current_outstanding[i] == pytest.approx(sp.current_outstanding, abs=1e-10)

        assert batch_r.macaulay_duration[i] == pytest.approx(sr.macaulay_duration, abs=1e-10)
        assert batch_r.modified_duration[i] == pytest.approx(sr.modified_duration, abs=1e-10)
        assert batch_r.convexity[i] == pytest.approx(sr.convexity, abs=1e-10)
        assert batch_r.dv01[i] == pytest.approx(sr.dv01, abs=1e-10)
        assert batch_r.dv01_pv[i] == pytest.approx(sr.dv01_pv, rel=1e-12, abs=1e-10)

    # Scalar-loop yield_batch_from_price round-trip check on first 20 random bonds
    solved = yield_batch_from_price(bonds[:20], setts[:20], batch_p.clean_price[:20])
    np.testing.assert_allclose(solved, yields[:20], atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize(
    "interp",
    [InterpolationMethod.LOG_LINEAR_DF, InterpolationMethod.LINEAR_ZERO],
)
def test_batch_curve_pricing_matches_scalar_on_random_bonds(
    interp: InterpolationMethod,
) -> None:
    anchor = date(2026, 1, 15)
    quotes = [
        DepositQuote("D6M", anchor, date(2026, 7, 15), rate=0.042),
        DepositQuote("D1Y", anchor, date(2027, 1, 15), rate=0.045),
        BondQuote("B3Y", anchor, date(2029, 1, 15), coupon_rate=0.048, clean_price=100.0),
        BondQuote("B7Y", anchor, date(2033, 1, 15), coupon_rate=0.052, clean_price=100.0),
    ]
    curve = bootstrap_curve(quotes, interpolation=interp, extrapolation=ExtrapolationMethod.FLAT_ZERO)
    bonds, setts, _ = _random_bonds(seed=99, count=60)

    batch_res = price_batch_on_curve(bonds, setts, curve)
    for i, (b, s) in enumerate(zip(bonds, setts)):
        sc = price_bond_on_curve(b, s, curve)
        assert batch_res.clean_price[i] == pytest.approx(sc["clean_price"], abs=1e-10)
        assert batch_res.dirty_price[i] == pytest.approx(sc["dirty_price"], abs=1e-10)
        assert batch_res.accrued_interest[i] == pytest.approx(sc["accrued_interest"], abs=1e-10)
        assert batch_res.dirty_pv[i] == pytest.approx(sc["dirty_pv"], rel=1e-12, abs=1e-10)
