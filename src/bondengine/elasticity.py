"""Price elasticity of demand estimation with fit quality and anomaly reporting."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np


DEFAULT_ELASTICITY_ASSUMPTIONS: tuple[str, ...] = (
    "Ceteris paribus: all non-price demand drivers (yield curve level, liquidity, credit risk) are held fixed across observations.",
    "Log-log OLS assumes constant price elasticity: ln(Q) = alpha + epsilon * ln(P) + u.",
    "Arc (midpoint) elasticity averages repeated observations at identical prices and computes symmetric midpoint percentage changes across adjacent distinct price levels.",
)


@dataclass(frozen=True)
class DemandObservation:
    """Single observed (price, quantity) data point."""

    observation_id: str
    price: float
    quantity: float

    def __post_init__(self) -> None:
        if not self.observation_id:
            raise ValueError("observation_id must be non-empty")
        if not math.isfinite(self.price) or self.price <= 0.0:
            raise ValueError(f"{self.observation_id}: price must be finite and > 0, got {self.price}")
        if not math.isfinite(self.quantity) or self.quantity <= 0.0:
            raise ValueError(
                f"{self.observation_id}: quantity must be finite and > 0, got {self.quantity}"
            )
        object.__setattr__(self, "price", float(self.price))
        object.__setattr__(self, "quantity", float(self.quantity))


@dataclass(frozen=True)
class ElasticityResult:
    """Estimated demand elasticity with observation counts, fit quality, and warnings."""

    n_observations: int
    n_distinct_prices: int
    elasticity_ols: float
    intercept_log: float
    r_squared: float
    rmse_log_q: float
    arc_elasticities: tuple[float, ...]
    mean_arc_elasticity: float
    sign_classification: str
    is_upward_sloping: bool
    has_upward_segments: bool
    warnings: tuple[str, ...]
    assumptions: tuple[str, ...]


def estimate_demand_elasticity(
    observations: Sequence[DemandObservation],
) -> ElasticityResult:
    """Estimate log-log OLS and midpoint arc price elasticities of demand."""
    if len(observations) < 2:
        raise ValueError(
            f"At least 2 demand observations are required, got {len(observations)}"
        )

    prices = np.array([obs.price for obs in observations], dtype=np.float64)
    quantities = np.array([obs.quantity for obs in observations], dtype=np.float64)

    ln_p = np.log(prices)
    ln_q = np.log(quantities)

    if float(np.ptp(ln_p)) <= 1e-15:
        raise ValueError("Cannot estimate elasticity: all observations have identical price")

    mean_x = float(np.mean(ln_p))
    mean_y = float(np.mean(ln_q))
    dx = ln_p - mean_x
    dy = ln_q - mean_y

    ss_xx = float(np.dot(dx, dx))
    ss_xy = float(np.dot(dx, dy))
    ss_tot = float(np.dot(dy, dy))

    slope = ss_xy / ss_xx
    intercept = mean_y - slope * mean_x
    residuals = ln_q - (intercept + slope * ln_p)
    ss_res = float(np.dot(residuals, residuals))
    rmse = math.sqrt(ss_res / len(observations))

    if ss_tot <= 1e-15:
        r_squared = 1.0 if ss_res <= 1e-15 else 0.0
    else:
        r_squared = max(0.0, 1.0 - ss_res / ss_tot)

    grouped: dict[float, list[float]] = defaultdict(list)
    for obs in observations:
        grouped[obs.price].append(obs.quantity)
    sorted_levels = sorted((p, float(np.mean(qs))) for p, qs in grouped.items())
    if len(sorted_levels) < 2:
        raise ValueError("At least 2 distinct price levels are required for arc elasticity")

    arcs: list[float] = []
    for (p1, q1), (p2, q2) in zip(sorted_levels[:-1], sorted_levels[1:]):
        pct_q = (q2 - q1) / (0.5 * (q1 + q2))
        pct_p = (p2 - p1) / (0.5 * (p1 + p2))
        arcs.append(pct_q / pct_p)

    mean_arc = float(np.mean(arcs))
    if slope > 1e-12:
        sign_cls = "UPWARD_SLOPING"
    elif slope < -1e-12:
        sign_cls = "DOWNWARD_SLOPING"
    else:
        sign_cls = "FLAT"

    is_upward = slope > 1e-12
    has_upward_seg = any(a > 1e-12 for a in arcs)

    warnings: list[str] = []
    if is_upward:
        warnings.append(
            f"Upward-sloping demand detected (OLS elasticity = {slope:.4f} > 0)."
        )
    elif has_upward_seg:
        warnings.append(
            "One or more price segments exhibit positive (upward-sloping) arc elasticity."
        )
    if r_squared < 0.7:
        warnings.append(
            f"Noisy or non-log-linear demand fit (R^2 = {r_squared:.4f} < 0.70, RMSE_lnQ = {rmse:.4f})."
        )

    return ElasticityResult(
        n_observations=len(observations),
        n_distinct_prices=len(sorted_levels),
        elasticity_ols=slope,
        intercept_log=intercept,
        r_squared=r_squared,
        rmse_log_q=rmse,
        arc_elasticities=tuple(arcs),
        mean_arc_elasticity=mean_arc,
        sign_classification=sign_cls,
        is_upward_sloping=is_upward,
        has_upward_segments=has_upward_seg,
        warnings=tuple(warnings),
        assumptions=DEFAULT_ELASTICITY_ASSUMPTIONS,
    )
