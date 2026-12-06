"""QuantLib cross-check tests for prices, accrued interest, and yields."""

from datetime import date
import pytest
import QuantLib as ql

from bondengine.cashflows import BondSpec, BondType
from bondengine.daycount import DayCountConvention
from bondengine.pricing import price_from_yield, yield_from_price


def _to_ql(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def test_fixed_bond_matches_quantlib_issue_and_midperiod() -> None:
    # 3-year 8% semi-annual, 30/360 (BondBasis), Unadjusted
    issue = date(2026, 1, 15)
    maturity = date(2029, 1, 15)
    bond = BondSpec(
        bond_id="QL_FIXED_30_360",
        bond_type=BondType.FIXED,
        issue_date=issue,
        maturity_date=maturity,
        notional=100.0,
        coupon_rate=0.08,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
    )

    ql_sched = ql.Schedule(
        _to_ql(issue),
        _to_ql(maturity),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_dc = ql.Thirty360(ql.Thirty360.BondBasis)
    ql_bond = ql.FixedRateBond(0, 100.0, ql_sched, [0.08], ql_dc)

    for sett, y in [(issue, 0.10), (date(2026, 4, 10), 0.075), (date(2027, 7, 15), 0.08)]:
        ql.Settings.instance().evaluationDate = _to_ql(sett)
        ql_clean = ql_bond.cleanPrice(y, ql_dc, ql.Compounded, ql.Semiannual, _to_ql(sett))
        ql_dirty = ql_bond.dirtyPrice(y, ql_dc, ql.Compounded, ql.Semiannual, _to_ql(sett))
        ql_ai = ql_bond.accruedAmount(_to_ql(sett))
        ql_ytm = ql_bond.bondYield(
            ql.BondPrice(ql_clean, ql.BondPrice.Clean),
            ql_dc,
            ql.Compounded,
            ql.Semiannual,
            _to_ql(sett),
            1e-12,
        )

        ours = price_from_yield(bond, sett, y)
        ours_ytm = yield_from_price(bond, sett, ours.clean_price)

        assert ours.accrued_interest == pytest.approx(ql_ai, abs=1e-10)
        assert ours.clean_price == pytest.approx(ql_clean, abs=1e-10)
        assert ours.dirty_price == pytest.approx(ql_dirty, abs=1e-10)
        assert ours_ytm == pytest.approx(ql_ytm, abs=1e-10)


def test_fixed_bond_icma_matches_quantlib() -> None:
    issue = date(2026, 1, 15)
    maturity = date(2029, 1, 15)
    bond = BondSpec(
        bond_id="QL_FIXED_ICMA",
        bond_type=BondType.FIXED,
        issue_date=issue,
        maturity_date=maturity,
        notional=100.0,
        coupon_rate=0.06,
        frequency=2,
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )

    ql_sched = ql.Schedule(
        _to_ql(issue),
        _to_ql(maturity),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_dc = ql.ActualActual(ql.ActualActual.ISMA, ql_sched)
    ql_bond = ql.FixedRateBond(0, 100.0, ql_sched, [0.06], ql_dc)

    for sett, y in [(issue, 0.05), (date(2026, 4, 15), 0.065)]:
        ql.Settings.instance().evaluationDate = _to_ql(sett)
        ql_clean = ql_bond.cleanPrice(y, ql_dc, ql.Compounded, ql.Semiannual, _to_ql(sett))
        ql_dirty = ql_bond.dirtyPrice(y, ql_dc, ql.Compounded, ql.Semiannual, _to_ql(sett))
        ql_ai = ql_bond.accruedAmount(_to_ql(sett))
        ql_ytm = ql_bond.bondYield(
            ql.BondPrice(ql_clean, ql.BondPrice.Clean),
            ql_dc,
            ql.Compounded,
            ql.Semiannual,
            _to_ql(sett),
            1e-12,
        )

        ours = price_from_yield(bond, sett, y)
        ours_ytm = yield_from_price(bond, sett, ours.clean_price)

        assert ours.accrued_interest == pytest.approx(ql_ai, abs=1e-10)
        assert ours.clean_price == pytest.approx(ql_clean, abs=1e-10)
        assert ours.dirty_price == pytest.approx(ql_dirty, abs=1e-10)
        assert ours_ytm == pytest.approx(ql_ytm, abs=1e-10)


def test_zero_coupon_bond_matches_quantlib() -> None:
    issue = date(2026, 1, 15)
    maturity = date(2028, 1, 15)
    bond = BondSpec(
        bond_id="QL_ZERO",
        bond_type=BondType.ZERO,
        issue_date=issue,
        maturity_date=maturity,
        notional=100.0,
        frequency=2,
        day_count=DayCountConvention.ACT_365F,
    )
    ql_dc = ql.Actual365Fixed()
    ql_bond = ql.ZeroCouponBond(0, ql.NullCalendar(), 100.0, _to_ql(maturity), ql.Unadjusted)

    for sett, y in [(issue, 0.05), (date(2026, 8, 10), 0.0425)]:
        ql.Settings.instance().evaluationDate = _to_ql(sett)
        ql_clean = ql_bond.cleanPrice(y, ql_dc, ql.Compounded, ql.Semiannual, _to_ql(sett))
        ql_ytm = ql_bond.bondYield(
            ql.BondPrice(ql_clean, ql.BondPrice.Clean),
            ql_dc,
            ql.Compounded,
            ql.Semiannual,
            _to_ql(sett),
            1e-12,
        )

        ours = price_from_yield(bond, sett, y)
        ours_ytm = yield_from_price(bond, sett, ours.clean_price)

        assert ours.accrued_interest == 0.0
        assert ours.clean_price == pytest.approx(ql_clean, abs=1e-10)
        assert ours_ytm == pytest.approx(ql_ytm, abs=1e-10)
