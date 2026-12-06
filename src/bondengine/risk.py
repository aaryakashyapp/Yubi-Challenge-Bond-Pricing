"""Analytical duration, convexity, and DV01 risk metrics.

Conventions:
1. Macaulay time of each cash flow j is ``t_j = u_j / frequency`` (in years), where
   ``u_j`` is the accrual-date compounding exponent from ``pricing.py``.
2. Macaulay duration: ``D_Mac = sum(t_j * PV_j) / P_dirty`` (years).
3. Modified duration: ``D_Mod = D_Mac / (1 + y / frequency) = -(1 / P_dirty) * dP/dy`` (years).
4. Convexity: ``C = (1 / (P_dirty * (1 + y/f)^2)) * sum(t_j * (t_j + 1/f) * PV_j)`` (years^2).
5. DV01 sign & units:
   - **Sign**: positive for standard long bonds when yield rises by +1 bp (i.e. ``-dP/dy * 1e-4``).
   - **Units**: ``dv01`` is price drop per 1 bp (``0.0001``) yield increase quoted per 100 of
     current outstanding principal; ``dv01_pv`` is the corresponding currency PV drop.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Sequence

import numpy as np

from bondengine.calendar import HolidayCalendar
from bondengine.cashflows import BondSpec
from bondengine.pricing import (
    BatchScheduleMatrix,
    _prepare_discount_schedule,
    prepare_batch,
)


@dataclass(frozen=True)
class RiskResult:
    """Duration, convexity, and DV01 metrics for a single bond."""

    bond_id: str
    settlement_date: date
    yield_to_maturity: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    dv01_pv: float


def bond_risk(
    bond: BondSpec,
    settlement_date: date,
    ytm: float,
    calendar: HolidayCalendar | None = None,
) -> RiskResult:
    """Compute Macaulay duration, modified duration, convexity, and DV01."""
    if not math.isfinite(ytm):
        raise ValueError(f"Yield must be finite, got {ytm}")

    sched = _prepare_discount_schedule(bond, settlement_date, calendar=calendar)
    freq = sched.frequency
    if ytm <= -freq:
        raise ValueError(f"Yield {ytm} must be > -frequency ({-freq})")

    log_base = math.log1p(ytm / freq)
    u_max = sched.exponents[-1]
    if -u_max * log_base > 650.0:
        raise OverflowError(
            f"Discount factor overflows float64 at yield {ytm} for exponent {u_max}"
        )

    base = 1.0 + ytm / freq
    dirty_pv = 0.0
    weighted_t = 0.0
    weighted_t2 = 0.0
    inv_freq = 1.0 / freq

    for amt, u in zip(sched.amounts, sched.exponents):
        pv_j = amt * math.exp(-u * log_base)
        t_j = u * inv_freq
        dirty_pv += pv_j
        weighted_t += t_j * pv_j
        weighted_t2 += t_j * (t_j + inv_freq) * pv_j

    if dirty_pv <= 0.0:
        raise ValueError(f"Dirty PV must be > 0 to compute duration, got {dirty_pv}")

    mac_dur = weighted_t / dirty_pv
    mod_dur = mac_dur / base
    convexity = weighted_t2 / (dirty_pv * base * base)

    scale = 100.0 / sched.current_outstanding
    dirty_price = dirty_pv * scale
    dv01_pv = mod_dur * dirty_pv * 1e-4
    dv01 = mod_dur * dirty_price * 1e-4

    return RiskResult(
        bond_id=bond.bond_id,
        settlement_date=settlement_date,
        yield_to_maturity=ytm,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
        dv01_pv=dv01_pv,
    )


@dataclass(frozen=True)
class BatchRiskResult:
    """Vectorized duration, convexity, and DV01 metrics for N bonds."""

    bond_ids: tuple[str, ...]
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray
    dv01_pv: np.ndarray


def risk_batch_from_matrix(
    batch: BatchScheduleMatrix,
    yields: Sequence[float] | np.ndarray,
) -> BatchRiskResult:
    """Vectorized NumPy risk metrics from a pre-packed BatchScheduleMatrix."""
    y_arr = np.asarray(yields, dtype=np.float64)
    if y_arr.shape != (len(batch.bond_ids),):
        raise ValueError(
            f"yields shape {y_arr.shape} does not match bond count ({len(batch.bond_ids)},)"
        )
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("All yields must be finite")
    if np.any(y_arr <= -batch.frequencies):
        raise ValueError("All yields must satisfy y > -frequency")

    log_bases = np.log1p(y_arr / batch.frequencies)[:, None]
    neg_log_dfs = -batch.exponents * log_bases * batch.mask
    if np.any(neg_log_dfs > 650.0):
        raise OverflowError("Discount factor overflows float64 in batch risk")

    dfs = np.exp(neg_log_dfs) * batch.mask
    pvs = batch.amounts * dfs
    dirty_pv = np.sum(pvs, axis=1)
    if np.any(dirty_pv <= 0.0):
        raise ValueError("Dirty PV must be > 0 for all bonds in batch risk")

    inv_freqs = (1.0 / batch.frequencies)[:, None]
    t_mat = batch.exponents * inv_freqs
    weighted_t = np.sum(t_mat * pvs, axis=1)
    weighted_t2 = np.sum(t_mat * (t_mat + inv_freqs) * pvs, axis=1)

    bases = 1.0 + y_arr / batch.frequencies
    mac_dur = weighted_t / dirty_pv
    mod_dur = mac_dur / bases
    convexity = weighted_t2 / (dirty_pv * bases * bases)

    dirty_price = dirty_pv * (100.0 / batch.current_outstandings)
    dv01_pv = mod_dur * dirty_pv * 1e-4
    dv01 = mod_dur * dirty_price * 1e-4

    return BatchRiskResult(
        bond_ids=batch.bond_ids,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
        dv01_pv=dv01_pv,
    )


def risk_batch(
    bonds: Sequence[BondSpec],
    settlement_dates: Sequence[date],
    yields: Sequence[float] | np.ndarray,
    calendar: HolidayCalendar | None = None,
) -> BatchRiskResult:
    """Vectorized batch duration, convexity, and DV01 for N bonds."""
    batch = prepare_batch(bonds, settlement_dates, calendar=calendar)
    return risk_batch_from_matrix(batch, yields)
