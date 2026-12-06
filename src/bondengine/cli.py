"""Command-line entrypoint for bondengine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

from bondengine.curve import (
    BondQuote,
    DepositQuote,
    ExtrapolationMethod,
    InterpolationMethod,
    bootstrap_curve,
    price_batch_on_curve,
    price_bond_on_curve,
)
from bondengine.elasticity import estimate_demand_elasticity
from bondengine.io import (
    InputValidationError,
    load_bonds,
    load_curve_quotes,
    load_demand_observations,
    load_holidays,
)
from bondengine.pricing import price_batch_from_yield, yield_from_price
from bondengine.risk import risk_batch


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="bondengine",
        description="Deterministic, high-throughput bond pricing engine.",
    )
    parser.add_argument(
        "--data-dir",
        default="data/sample",
        help="Path to directory containing bonds.csv, curve_quotes.csv, demand.csv, holidays.json",
    )
    parser.add_argument(
        "--interpolation",
        default="LOG_LINEAR_DF",
        choices=["LOG_LINEAR_DF", "LINEAR_ZERO"],
        help="Yield curve interpolation method.",
    )
    parser.add_argument(
        "--extrapolation",
        default="RAISE",
        choices=["RAISE", "FLAT_FORWARD", "FLAT_ZERO"],
        help="Yield curve extrapolation policy beyond the last node.",
    )
    return parser


def run_pipeline(
    data_dir: str | Path,
    *,
    interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
    extrapolation: ExtrapolationMethod = ExtrapolationMethod.RAISE,
) -> dict[str, Any]:
    """Execute end-to-end bootstrap, curve pricing, yield/risk analytics, and elasticity."""
    base = Path(data_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"Data directory not found: {base}")

    calendar = load_holidays(base / "holidays.json")
    quotes = load_curve_quotes(base / "curve_quotes.csv")
    bond_records = load_bonds(base / "bonds.csv")
    demand_obs = load_demand_observations(base / "demand.csv")

    curve = bootstrap_curve(
        quotes,
        interpolation=interpolation,
        calendar=calendar,
        extrapolation=extrapolation,
    )

    max_curve_reprice_err = 0.0
    for q in quotes:
        if isinstance(q, DepositQuote):
            tau = (q.maturity_date - q.settlement_date).days / (
                365.0 if q.day_count.value == "ACT/365F" else 360.0
            )
            implied = (1.0 / curve.discount_factor(q.maturity_date) - 1.0) / tau
            max_curve_reprice_err = max(max_curve_reprice_err, abs(implied - q.rate))
        elif isinstance(q, BondQuote):
            repriced = price_bond_on_curve(q.to_bond_spec(), curve.anchor_date, curve, calendar=calendar)
            max_curve_reprice_err = max(
                max_curve_reprice_err, abs(repriced["clean_price"] - q.clean_price)
            )

    bonds = [r.bond for r in bond_records]
    setts = [r.settlement_date for r in bond_records]
    curve_batch = price_batch_on_curve(bonds, setts, curve, calendar=calendar)

    yield_bonds = [r.bond for r in bond_records if r.yield_input is not None]
    yield_setts = [r.settlement_date for r in bond_records if r.yield_input is not None]
    yield_inputs = [float(r.yield_input) for r in bond_records if r.yield_input is not None]

    y_batch = (
        price_batch_from_yield(yield_bonds, yield_setts, yield_inputs, calendar=calendar)
        if yield_bonds
        else None
    )
    r_batch = (
        risk_batch(yield_bonds, yield_setts, yield_inputs, calendar=calendar)
        if yield_bonds
        else None
    )

    yield_lookup: dict[str, dict[str, float]] = {}
    if y_batch is not None and r_batch is not None:
        for i, b in enumerate(yield_bonds):
            solved_y = yield_from_price(
                b, yield_setts[i], float(y_batch.clean_price[i]), calendar=calendar
            )
            yield_lookup[b.bond_id] = {
                "yield_input": yield_inputs[i],
                "clean_price": float(y_batch.clean_price[i]),
                "dirty_price": float(y_batch.dirty_price[i]),
                "accrued_interest": float(y_batch.accrued_interest[i]),
                "yield_roundtrip_error": abs(solved_y - yield_inputs[i]),
                "macaulay_duration": float(r_batch.macaulay_duration[i]),
                "modified_duration": float(r_batch.modified_duration[i]),
                "convexity": float(r_batch.convexity[i]),
                "dv01": float(r_batch.dv01[i]),
            }

    bond_outputs: list[dict[str, Any]] = []
    for idx, rec in enumerate(bond_records):
        bid = rec.bond.bond_id
        curve_clean = float(curve_batch.clean_price[idx])
        curve_implied_y = yield_from_price(
            rec.bond, rec.settlement_date, curve_clean, calendar=calendar
        )
        entry: dict[str, Any] = {
            "bond_id": bid,
            "bond_type": rec.bond.bond_type.value,
            "settlement_date": rec.settlement_date.isoformat(),
            "current_outstanding": float(curve_batch.current_outstanding[idx]),
            "curve_pricing": {
                "clean_price": curve_clean,
                "dirty_price": float(curve_batch.dirty_price[idx]),
                "accrued_interest": float(curve_batch.accrued_interest[idx]),
                "clean_pv": float(curve_batch.clean_pv[idx]),
                "dirty_pv": float(curve_batch.dirty_pv[idx]),
                "implied_yield": curve_implied_y,
            },
        }
        if bid in yield_lookup:
            entry["yield_pricing_and_risk"] = yield_lookup[bid]
        bond_outputs.append(entry)

    elast = estimate_demand_elasticity(demand_obs)

    return {
        "status": "ok",
        "numpy_version": np.__version__,
        "curve": {
            "anchor_date": curve.anchor_date.isoformat(),
            "interpolation": curve.interpolation.value,
            "extrapolation": curve.extrapolation.value,
            "nodes": [
                {
                    "date": d.isoformat(),
                    "time": t,
                    "discount_factor": df,
                    "zero_rate": curve.zero_rate(d),
                }
                for d, t, df in zip(curve.node_dates, curve.node_times, curve.discount_factors)
            ],
            "max_reprice_error": max_curve_reprice_err,
        },
        "bonds": bond_outputs,
        "elasticity": {
            "n_observations": elast.n_observations,
            "n_distinct_prices": elast.n_distinct_prices,
            "elasticity_ols": elast.elasticity_ols,
            "r_squared": elast.r_squared,
            "rmse_log_q": elast.rmse_log_q,
            "mean_arc_elasticity": elast.mean_arc_elasticity,
            "sign_classification": elast.sign_classification,
            "warnings": list(elast.warnings),
            "assumptions": list(elast.assumptions),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        payload = run_pipeline(
            args.data_dir,
            interpolation=InterpolationMethod(args.interpolation),
            extrapolation=ExtrapolationMethod(args.extrapolation),
        )
    except (InputValidationError, ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
