"""Yield curve bootstrapping and interpolation with explicit boundary policies.

Conventions:
1. Anchor date: ``anchor_date`` (t = 0.0, DF(0) = 1.0). All bootstrap quotes must
   share ``settlement_date == anchor_date``.
2. Time day count: configurable ``curve_day_count`` (default ``ACT/365F``) used to
   map calendar dates to strictly increasing curve times ``t >= 0``.
3. Deposit quotes: simple money-market compounding
   ``DF = 1 / (1 + rate * year_fraction(settlement, maturity, quote.day_count))``.
   Negative rates are permitted whenever ``1 + rate * tau > 0`` (positive DF).
4. Bond quotes: bootstrapped sequentially against **dirty price**
   (``clean_price + accrued_interest``) using numerical root-finding (safeguarded
   Newton/bisection) whenever intermediate cash flows depend on the unknown DF node.
5. Boundary policies:
   - Before the first market node (``0 < t < t_1``): ``LOG_LINEAR_DF`` interpolates
     from the anchor ``(0, DF=1)``; ``LINEAR_ZERO`` uses flat zero rate ``z(t_1)``
     (or raises if ``short_end=ExtrapolationMethod.RAISE``).
   - After the last market node (``t > t_N``): defaults to ``ExtrapolationMethod.RAISE``
     (no silent extrapolation). Explicit ``FLAT_FORWARD`` or ``FLAT_ZERO`` may be chosen.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime
from enum import Enum
import math
from typing import Sequence

import numpy as np

from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.cashflows import BondSpec, BondType, CashFlow, build_cashflows
from bondengine.daycount import DayCountConvention, parse_day_count, year_fraction
from bondengine.pricing import BatchPricingResult, accrued_interest


class InterpolationMethod(str, Enum):
    """Supported curve interpolation schemes."""

    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    LINEAR_ZERO = "LINEAR_ZERO"


class ExtrapolationMethod(str, Enum):
    """Explicit boundary extrapolation policies beyond curve nodes."""

    RAISE = "RAISE"
    FLAT_FORWARD = "FLAT_FORWARD"
    FLAT_ZERO = "FLAT_ZERO"


@dataclass(frozen=True)
class DepositQuote:
    """Short-end money-market deposit quote."""

    instrument_id: str
    settlement_date: date
    maturity_date: date
    rate: float
    day_count: DayCountConvention = DayCountConvention.ACT_360

    def __post_init__(self) -> None:
        if not self.instrument_id:
            raise ValueError("instrument_id must be non-empty")
        if self.settlement_date >= self.maturity_date:
            raise ValueError(
                f"{self.instrument_id}: settlement_date ({self.settlement_date}) "
                f"must be < maturity_date ({self.maturity_date})"
            )
        if not math.isfinite(self.rate):
            raise ValueError(f"{self.instrument_id}: rate must be finite, got {self.rate}")
        object.__setattr__(self, "rate", float(self.rate))
        object.__setattr__(self, "day_count", parse_day_count(self.day_count))


@dataclass(frozen=True)
class BondQuote:
    """Coupon-bearing bond quote (clean price per 100 face value) for bootstrapping."""

    instrument_id: str
    settlement_date: date
    maturity_date: date
    coupon_rate: float
    clean_price: float = 100.0
    frequency: int = 2
    day_count: DayCountConvention = DayCountConvention.THIRTY_360
    business_day_conv: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    issue_date: date | None = None
    end_of_month: bool = False
    adjust_accrual: bool = False

    def __post_init__(self) -> None:
        if not self.instrument_id:
            raise ValueError("instrument_id must be non-empty")
        eff_issue = self.issue_date if self.issue_date is not None else self.settlement_date
        if eff_issue > self.settlement_date:
            raise ValueError(
                f"{self.instrument_id}: issue_date ({eff_issue}) > settlement_date ({self.settlement_date})"
            )
        if self.settlement_date >= self.maturity_date:
            raise ValueError(
                f"{self.instrument_id}: settlement_date ({self.settlement_date}) "
                f"must be < maturity_date ({self.maturity_date})"
            )
        if not math.isfinite(self.coupon_rate) or self.coupon_rate < 0.0:
            raise ValueError(
                f"{self.instrument_id}: coupon_rate must be finite and >= 0, got {self.coupon_rate}"
            )
        if not math.isfinite(self.clean_price) or self.clean_price <= 0.0:
            raise ValueError(
                f"{self.instrument_id}: clean_price must be finite and > 0, got {self.clean_price}"
            )
        object.__setattr__(self, "coupon_rate", float(self.coupon_rate))
        object.__setattr__(self, "clean_price", float(self.clean_price))
        object.__setattr__(self, "day_count", parse_day_count(self.day_count))

    def to_bond_spec(self) -> BondSpec:
        """Convert this market quote to a BondSpec for cash-flow and accrued calculation."""
        eff_issue = self.issue_date if self.issue_date is not None else self.settlement_date
        return BondSpec(
            bond_id=self.instrument_id,
            bond_type=BondType.FIXED,
            issue_date=eff_issue,
            maturity_date=self.maturity_date,
            notional=100.0,
            coupon_rate=self.coupon_rate,
            frequency=self.frequency,
            day_count=self.day_count,
            business_day_conv=self.business_day_conv,
            end_of_month=self.end_of_month,
            adjust_accrual=self.adjust_accrual,
        )


def _interpolate_df(
    t: float,
    times: tuple[float, ...],
    dfs: tuple[float, ...],
    method: InterpolationMethod,
    short_end: ExtrapolationMethod,
    extrapolation: ExtrapolationMethod,
) -> float:
    """Evaluate discount factor at time t >= 0 given strictly increasing node times."""
    if not math.isfinite(t) or t < 0.0:
        raise ValueError(f"Curve query time must be finite and >= 0, got {t}")
    if t == 0.0:
        return 1.0
    if not times:
        raise ValueError("Curve has no tenor nodes")

    t1 = times[0]
    df1 = dfs[0]
    if t < t1:
        if short_end == ExtrapolationMethod.RAISE:
            raise ValueError(
                f"Time {t:.6f} is before first node {t1:.6f} and short_end=RAISE"
            )
        if method == InterpolationMethod.LOG_LINEAR_DF or short_end == ExtrapolationMethod.FLAT_FORWARD:
            return math.exp((t / t1) * math.log(df1))
        # FLAT_ZERO: z(t) = -ln(df1)/t1 => DF(t) = exp(-t * z1) = exp((t/t1)*ln(df1))
        return math.exp((t / t1) * math.log(df1))

    tn = times[-1]
    dfn = dfs[-1]
    if t > tn:
        if extrapolation == ExtrapolationMethod.RAISE:
            raise ValueError(
                f"Time {t:.6f} exceeds last curve node {tn:.6f} and extrapolation=RAISE"
            )
        z_last = -math.log(dfn) / tn
        if extrapolation == ExtrapolationMethod.FLAT_ZERO or len(times) == 1:
            return math.exp(-z_last * t)
        # FLAT_FORWARD: extend using instantaneous/segment forward over [t_{n-1}, t_n]
        t_prev = times[-2]
        df_prev = dfs[-2]
        fwd = -(math.log(dfn) - math.log(df_prev)) / (tn - t_prev)
        return dfn * math.exp(-fwd * (t - tn))

    idx = bisect_right(times, t) - 1
    if times[idx] == t:
        return dfs[idx]
    t_lo, t_hi = times[idx], times[idx + 1]
    df_lo, df_hi = dfs[idx], dfs[idx + 1]
    w = (t - t_lo) / (t_hi - t_lo)

    if method == InterpolationMethod.LOG_LINEAR_DF:
        log_df = (1.0 - w) * math.log(df_lo) + w * math.log(df_hi)
        return math.exp(log_df)

    # LINEAR_ZERO: z(t) = -ln(DF)/t linearly interpolated between nodes
    z_lo = -math.log(df_lo) / t_lo
    z_hi = -math.log(df_hi) / t_hi
    z_t = (1.0 - w) * z_lo + w * z_hi
    return math.exp(-z_t * t)


@dataclass(frozen=True)
class ZeroCurve:
    """Bootstrapped deterministic discount and zero-rate curve."""

    anchor_date: date
    node_dates: tuple[date, ...]
    node_times: tuple[float, ...]
    discount_factors: tuple[float, ...]
    interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF
    day_count: DayCountConvention = DayCountConvention.ACT_365F
    short_end: ExtrapolationMethod = ExtrapolationMethod.FLAT_ZERO
    extrapolation: ExtrapolationMethod = ExtrapolationMethod.RAISE

    def __post_init__(self) -> None:
        if not (len(self.node_dates) == len(self.node_times) == len(self.discount_factors)):
            raise ValueError("node_dates, node_times, and discount_factors must have equal length")
        if len(self.node_dates) == 0:
            raise ValueError("ZeroCurve requires at least one node")
        prev_t = 0.0
        for d, t, df in zip(self.node_dates, self.node_times, self.discount_factors):
            if d <= self.anchor_date:
                raise ValueError(f"Node date {d} must be > anchor_date {self.anchor_date}")
            if not math.isfinite(t) or t <= prev_t:
                raise ValueError(f"node_times must be strictly increasing > 0, got {t} after {prev_t}")
            if not math.isfinite(df) or df <= 0.0:
                raise ValueError(f"discount_factors must be finite and > 0, got {df}")
            prev_t = t

    def time_from_date(self, target_date: date) -> float:
        """Convert a date >= anchor_date to curve year fraction."""
        if isinstance(target_date, datetime) or not isinstance(target_date, date):
            raise TypeError(f"Expected datetime.date, got {type(target_date).__name__}")
        if target_date < self.anchor_date:
            raise ValueError(
                f"target_date ({target_date}) must be >= anchor_date ({self.anchor_date})"
            )
        if target_date == self.anchor_date:
            return 0.0
        return year_fraction(self.anchor_date, target_date, self.day_count)

    def discount_factor_at_time(self, t: float) -> float:
        """Return discount factor DF(t) for curve time t >= 0."""
        return _interpolate_df(
            t,
            self.node_times,
            self.discount_factors,
            self.interpolation,
            self.short_end,
            self.extrapolation,
        )

    def discount_factor(self, target_date: date) -> float:
        """Return discount factor DF(target_date) relative to anchor_date."""
        return self.discount_factor_at_time(self.time_from_date(target_date))

    def zero_rate(self, target_date: date) -> float:
        """Return continuously compounded zero rate -ln(DF)/t for target_date > anchor_date."""
        t = self.time_from_date(target_date)
        if t <= 0.0:
            raise ValueError("zero_rate is only defined for target_date > anchor_date")
        df = self.discount_factor_at_time(t)
        return -math.log(df) / t

    def discount_factors_at_times(self, t_arr: np.ndarray) -> np.ndarray:
        """Vectorized discount factor evaluation for a NumPy array of curve times >= 0."""
        t = np.asarray(t_arr, dtype=np.float64)
        if not np.all(np.isfinite(t)) or np.any(t < 0.0):
            raise ValueError("All curve query times must be finite and >= 0")

        out = np.ones_like(t, dtype=np.float64)
        nz_mask = t > 0.0
        if not np.any(nz_mask):
            return out

        times_np = np.asarray(self.node_times, dtype=np.float64)
        dfs_np = np.asarray(self.discount_factors, dtype=np.float64)
        log_dfs_np = np.log(dfs_np)

        t1 = times_np[0]
        tn = times_np[-1]

        short_mask = (t > 0.0) & (t < t1)
        if np.any(short_mask):
            if self.short_end == ExtrapolationMethod.RAISE:
                raise ValueError(
                    f"Time {float(np.min(t[short_mask])):.6f} is before first node {t1:.6f} and short_end=RAISE"
                )
            out[short_mask] = np.exp((t[short_mask] / t1) * log_dfs_np[0])

        long_mask = t > tn
        if np.any(long_mask):
            if self.extrapolation == ExtrapolationMethod.RAISE:
                raise ValueError(
                    f"Time {float(np.max(t[long_mask])):.6f} exceeds last curve node {tn:.6f} and extrapolation=RAISE"
                )
            if self.extrapolation == ExtrapolationMethod.FLAT_ZERO or len(times_np) == 1:
                z_last = -log_dfs_np[-1] / tn
                out[long_mask] = np.exp(-z_last * t[long_mask])
            else:
                fwd = -(log_dfs_np[-1] - log_dfs_np[-2]) / (tn - times_np[-2])
                out[long_mask] = dfs_np[-1] * np.exp(-fwd * (t[long_mask] - tn))

        mid_mask = (t >= t1) & (t <= tn)
        if np.any(mid_mask):
            t_mid = t[mid_mask]
            if len(times_np) == 1:
                out[mid_mask] = dfs_np[0]
            else:
                idx = np.searchsorted(times_np, t_mid, side="right") - 1
                idx = np.clip(idx, 0, len(times_np) - 2)
                t_lo = times_np[idx]
                t_hi = times_np[idx + 1]
                w = (t_mid - t_lo) / (t_hi - t_lo)
                if self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
                    log_df = (1.0 - w) * log_dfs_np[idx] + w * log_dfs_np[idx + 1]
                    out[mid_mask] = np.exp(log_df)
                else:
                    z_lo = -log_dfs_np[idx] / t_lo
                    z_hi = -log_dfs_np[idx + 1] / t_hi
                    z_t = (1.0 - w) * z_lo + w * z_hi
                    out[mid_mask] = np.exp(-z_t * t_mid)
        return out


def bootstrap_curve(
    quotes: Sequence[DepositQuote | BondQuote],
    *,
    interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
    curve_day_count: DayCountConvention | str = DayCountConvention.ACT_365F,
    calendar: HolidayCalendar | None = None,
    short_end: ExtrapolationMethod = ExtrapolationMethod.FLAT_ZERO,
    extrapolation: ExtrapolationMethod = ExtrapolationMethod.RAISE,
) -> ZeroCurve:
    """Sequentially bootstrap a ZeroCurve from deposit and coupon bond quotes."""
    if not quotes:
        raise ValueError("bootstrap_curve requires at least one market quote")

    dc = parse_day_count(curve_day_count)
    anchor_date = quotes[0].settlement_date
    for q in quotes:
        if q.settlement_date != anchor_date:
            raise ValueError(
                f"All curve quotes must share anchor settlement_date {anchor_date}; "
                f"{q.instrument_id} has {q.settlement_date}"
            )

    sorted_quotes = sorted(quotes, key=lambda q: q.maturity_date)
    node_dates: list[date] = []
    node_times: list[float] = []
    dfs: list[float] = []

    for q in sorted_quotes:
        t_mat = year_fraction(anchor_date, q.maturity_date, dc)
        if node_times and t_mat <= node_times[-1]:
            raise ValueError(
                f"Duplicate or non-increasing maturity date at {q.instrument_id}: {q.maturity_date}"
            )

        if isinstance(q, DepositQuote):
            tau = year_fraction(q.settlement_date, q.maturity_date, q.day_count)
            denom = 1.0 + q.rate * tau
            if denom <= 0.0:
                raise ValueError(
                    f"{q.instrument_id}: deposit rate {q.rate} yields non-positive 1 + r*tau = {denom}"
                )
            df_node = 1.0 / denom
        else:
            bond = q.to_bond_spec()
            cfs = build_cashflows(bond, calendar=calendar)
            active_cfs: list[CashFlow] = [cf for cf in cfs if cf.accrual_end > anchor_date]
            if not active_cfs:
                raise ValueError(f"{q.instrument_id}: no future cash flows after {anchor_date}")
            if active_cfs[-1].accrual_end != q.maturity_date:
                raise ValueError(
                    f"{q.instrument_id}: final accrual_end ({active_cfs[-1].accrual_end}) "
                    f"!= quote maturity_date ({q.maturity_date})"
                )

            ai = accrued_interest(bond, anchor_date, calendar=calendar)
            target_dirty = q.clean_price + ai

            cf_times = [year_fraction(anchor_date, cf.accrual_end, dc) for cf in active_cfs]
            cf_amts = [cf.total_amount for cf in active_cfs]

            def pv_given_df(df_cand: float) -> float:
                cand_times = tuple(node_times + [t_mat])
                cand_dfs = tuple(dfs + [df_cand])
                total = 0.0
                for t_cf, amt in zip(cf_times, cf_amts):
                    df_cf = _interpolate_df(
                        t_cf, cand_times, cand_dfs, interpolation, short_end, extrapolation
                    )
                    total += amt * df_cf
                return total

            # PV is strictly increasing in df_cand (> 0)
            low = 1e-12
            high = 1.5
            while pv_given_df(high) < target_dirty:
                if high >= 1e6:
                    raise ValueError(
                        f"{q.instrument_id}: cannot bracket DF node (target dirty={target_dirty})"
                    )
                high *= 2.0

            pv_low = pv_given_df(low)
            if pv_low > target_dirty:
                raise ValueError(
                    f"{q.instrument_id}: target dirty price {target_dirty} below minimum DF={low} PV {pv_low}"
                )

            tol = 1e-12 * max(1.0, abs(target_dirty))
            df_node = 0.5 * (low + high)
            for _ in range(120):
                val = pv_given_df(df_node)
                err = val - target_dirty
                if abs(err) <= tol or (high - low) <= 1e-13 * max(1.0, df_node):
                    break
                if err < 0.0:
                    low = df_node
                else:
                    high = df_node
                # Safeguarded secant/bisection step
                df_node = 0.5 * (low + high)

        if not math.isfinite(df_node) or df_node <= 0.0:
            raise ValueError(f"{q.instrument_id}: bootstrapped invalid DF {df_node}")
        node_dates.append(q.maturity_date)
        node_times.append(t_mat)
        dfs.append(df_node)

    return ZeroCurve(
        anchor_date=anchor_date,
        node_dates=tuple(node_dates),
        node_times=tuple(node_times),
        discount_factors=tuple(dfs),
        interpolation=interpolation,
        day_count=dc,
        short_end=short_end,
        extrapolation=extrapolation,
    )


def price_bond_on_curve(
    bond: BondSpec,
    settlement_date: date,
    curve: ZeroCurve,
    calendar: HolidayCalendar | None = None,
) -> dict[str, float]:
    """Price a bond off a ZeroCurve using accrual-date discount factors.

    Returns per-100-of-current-outstanding ``clean_price``, ``dirty_price``,
    ``accrued_interest`` plus currency amounts ``clean_pv``, ``dirty_pv``,
    ``accrued_amount``, and ``current_outstanding``.
    """
    if settlement_date < bond.issue_date:
        raise ValueError(
            f"settlement_date ({settlement_date}) must be >= issue_date ({bond.issue_date})"
        )
    if settlement_date < curve.anchor_date:
        raise ValueError(
            f"settlement_date ({settlement_date}) must be >= curve.anchor_date ({curve.anchor_date})"
        )
    cfs = build_cashflows(bond, calendar=calendar)
    if settlement_date >= cfs[-1].accrual_end:
        raise ValueError(
            f"settlement_date ({settlement_date}) must be < final accrual_end ({cfs[-1].accrual_end})"
        )

    active_cfs = [cf for cf in cfs if cf.accrual_end > settlement_date]
    current_outstanding = active_cfs[0].outstanding_notional
    ai_per_100 = accrued_interest(bond, settlement_date, calendar=calendar)
    accrued_amount = ai_per_100 * (current_outstanding / 100.0)

    df_settle = curve.discount_factor(settlement_date)
    dirty_pv = 0.0
    for cf in active_cfs:
        df_cf = curve.discount_factor(cf.accrual_end) / df_settle
        dirty_pv += cf.total_amount * df_cf

    clean_pv = dirty_pv - accrued_amount
    scale = 100.0 / current_outstanding
    return {
        "clean_price": clean_pv * scale,
        "dirty_price": dirty_pv * scale,
        "accrued_interest": ai_per_100,
        "clean_pv": clean_pv,
        "dirty_pv": dirty_pv,
        "accrued_amount": accrued_amount,
        "current_outstanding": current_outstanding,
    }


def price_batch_on_curve(
    bonds: Sequence[BondSpec],
    settlement_dates: Sequence[date],
    curve: ZeroCurve,
    calendar: HolidayCalendar | None = None,
) -> BatchPricingResult:
    """Vectorized batch valuation of N bonds against a ZeroCurve."""
    if len(bonds) != len(settlement_dates):
        raise ValueError(
            f"bonds length ({len(bonds)}) != settlement_dates length ({len(settlement_dates)})"
        )
    if not bonds:
        raise ValueError("Batch input must contain at least one bond")

    active_lists: list[list[CashFlow]] = []
    accrued_amts = np.empty(len(bonds), dtype=np.float64)
    outstandings = np.empty(len(bonds), dtype=np.float64)
    settle_times = np.empty(len(bonds), dtype=np.float64)

    for i, (bond, sett) in enumerate(zip(bonds, settlement_dates)):
        if sett < bond.issue_date:
            raise ValueError(f"{bond.bond_id}: settlement_date ({sett}) < issue_date ({bond.issue_date})")
        if sett < curve.anchor_date:
            raise ValueError(f"{bond.bond_id}: settlement_date ({sett}) < curve.anchor_date ({curve.anchor_date})")
        cfs = build_cashflows(bond, calendar=calendar)
        if sett >= cfs[-1].accrual_end:
            raise ValueError(f"{bond.bond_id}: settlement_date ({sett}) >= final accrual_end")
        active = [cf for cf in cfs if cf.accrual_end > sett]
        active_lists.append(active)
        cur_out = active[0].outstanding_notional
        outstandings[i] = cur_out
        ai_100 = accrued_interest(bond, sett, calendar=calendar)
        accrued_amts[i] = ai_100 * (cur_out / 100.0)
        settle_times[i] = curve.time_from_date(sett)

    n = len(bonds)
    max_m = max(len(a) for a in active_lists)
    cf_times = np.zeros((n, max_m), dtype=np.float64)
    cf_amts = np.zeros((n, max_m), dtype=np.float64)
    mask = np.zeros((n, max_m), dtype=np.float64)

    for i, active in enumerate(active_lists):
        for j, cf in enumerate(active):
            cf_times[i, j] = curve.time_from_date(cf.accrual_end)
            cf_amts[i, j] = cf.total_amount
            mask[i, j] = 1.0

    df_settles = curve.discount_factors_at_times(settle_times)
    df_cfs = curve.discount_factors_at_times(cf_times) * mask
    dirty_pv = np.sum(cf_amts * (df_cfs / df_settles[:, None]), axis=1)
    clean_pv = dirty_pv - accrued_amts
    scale = 100.0 / outstandings

    return BatchPricingResult(
        bond_ids=tuple(b.bond_id for b in bonds),
        clean_price=clean_pv * scale,
        dirty_price=dirty_pv * scale,
        accrued_interest=accrued_amts * scale,
        clean_pv=clean_pv,
        dirty_pv=dirty_pv,
        accrued_amount=accrued_amts,
        current_outstanding=outstandings,
    )
