"""Strict CSV/JSON input loaders with file, row, and field error diagnostics."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
import json
import math
from pathlib import Path
from typing import Any

from bondengine.calendar import BusinessDayConvention, HolidayCalendar, parse_business_day_convention
from bondengine.cashflows import BondSpec, BondType, parse_bond_type
from bondengine.curve import BondQuote, DepositQuote
from bondengine.daycount import DayCountConvention, parse_day_count
from bondengine.elasticity import DemandObservation
from bondengine.schedule import StubType, parse_stub_type


class InputValidationError(ValueError):
    """Structured input validation error naming file, row, and field."""

    def __init__(self, file_name: str, row: int | str, field: str, message: str) -> None:
        self.file_name = file_name
        self.row = row
        self.field = field
        self.message = message
        super().__init__(f"{file_name} row {row} field '{field}': {message}")


@dataclass(frozen=True)
class BondRecord:
    """Parsed bond input row pairing BondSpec with settlement_date and optional yield_input."""

    bond: BondSpec
    settlement_date: date
    yield_input: float | None


def _parse_iso_date(raw: str, file_name: str, row: int, field: str) -> date:
    val = raw.strip()
    if not val:
        raise InputValidationError(file_name, row, field, "missing required date")
    try:
        return date.fromisoformat(val)
    except ValueError as exc:
        raise InputValidationError(file_name, row, field, f"invalid ISO date {raw!r}") from exc


def _parse_finite_float(raw: str, file_name: str, row: int, field: str) -> float:
    val = raw.strip()
    if not val:
        raise InputValidationError(file_name, row, field, "missing required float")
    try:
        num = float(val)
    except ValueError as exc:
        raise InputValidationError(file_name, row, field, f"invalid float {raw!r}") from exc
    if not math.isfinite(num):
        raise InputValidationError(file_name, row, field, f"non-finite float {raw!r}")
    return num


def _parse_int(raw: str, file_name: str, row: int, field: str) -> int:
    val = raw.strip()
    if not val:
        raise InputValidationError(file_name, row, field, "missing required integer")
    try:
        return int(val)
    except ValueError as exc:
        raise InputValidationError(file_name, row, field, f"invalid integer {raw!r}") from exc


def _parse_bool(raw: str, file_name: str, row: int, field: str) -> bool:
    val = raw.strip().lower()
    if val in {"true", "1", "yes"}:
        return True
    if val in {"false", "0", "no"}:
        return False
    raise InputValidationError(file_name, row, field, f"invalid boolean {raw!r}")


def _read_csv_rows(path: Path, required_columns: tuple[str, ...]) -> list[tuple[int, dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    file_name = path.name
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise InputValidationError(file_name, 1, "<header>", "empty CSV file")
        missing_cols = [c for c in required_columns if c not in reader.fieldnames]
        if missing_cols:
            raise InputValidationError(
                file_name, 1, missing_cols[0], f"missing required column(s): {missing_cols}"
            )
        rows: list[tuple[int, dict[str, str]]] = []
        for idx, row in enumerate(reader, start=2):
            if None in row:
                raise InputValidationError(
                    file_name, idx, "<extra_columns>", "row has more columns than header"
                )
            for col in required_columns:
                if row.get(col) is None:
                    raise InputValidationError(file_name, idx, col, "missing column value in row")
            rows.append((idx, row))
    if not rows:
        raise InputValidationError(file_name, 1, "<rows>", "CSV file contains no data rows")
    return rows


def load_holidays(path: Path) -> HolidayCalendar:
    """Load and validate a holiday calendar JSON file."""
    if not path.is_file():
        raise FileNotFoundError(f"Required input file not found: {path}")
    file_name = path.name
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InputValidationError(file_name, exc.lineno, "<json>", exc.msg) from exc

    if not isinstance(data, dict):
        raise InputValidationError(file_name, 1, "<root>", "JSON root must be an object")
    name = data.get("calendar_name", "CUSTOM")
    if not isinstance(name, str) or not name.strip():
        raise InputValidationError(file_name, 1, "calendar_name", "must be a non-empty string")
    raw_hols = data.get("holidays")
    if not isinstance(raw_hols, list):
        raise InputValidationError(file_name, 1, "holidays", "must be a list of ISO date strings")

    dates: list[date] = []
    for idx, item in enumerate(raw_hols, start=1):
        if not isinstance(item, str):
            raise InputValidationError(file_name, idx, "holidays", f"expected ISO date string, got {item!r}")
        dates.append(_parse_iso_date(item, file_name, idx, "holidays"))
    return HolidayCalendar.from_dates(dates, name=name)


def load_curve_quotes(path: Path) -> list[DepositQuote | BondQuote]:
    """Load and validate market curve quotes from CSV."""
    required = (
        "instrument_id",
        "instrument_type",
        "settlement_date",
        "maturity_date",
        "rate",
        "frequency",
        "day_count",
        "business_day_conv",
        "clean_price",
    )
    rows = _read_csv_rows(path, required)
    file_name = path.name
    quotes: list[DepositQuote | BondQuote] = []

    for row_num, row in rows:
        inst_id = row["instrument_id"].strip()
        if not inst_id:
            raise InputValidationError(file_name, row_num, "instrument_id", "must be non-empty")
        inst_type = row["instrument_type"].strip().upper()
        sett = _parse_iso_date(row["settlement_date"], file_name, row_num, "settlement_date")
        mat = _parse_iso_date(row["maturity_date"], file_name, row_num, "maturity_date")
        if sett >= mat:
            raise InputValidationError(
                file_name, row_num, "maturity_date", f"must be > settlement_date ({sett})"
            )
        rate = _parse_finite_float(row["rate"], file_name, row_num, "rate")
        freq = _parse_int(row["frequency"], file_name, row_num, "frequency")
        try:
            dc = parse_day_count(row["day_count"])
        except ValueError as exc:
            raise InputValidationError(file_name, row_num, "day_count", str(exc)) from exc
        try:
            bdc = parse_business_day_convention(row["business_day_conv"])
        except ValueError as exc:
            raise InputValidationError(file_name, row_num, "business_day_conv", str(exc)) from exc

        if inst_type == "DEPOSIT":
            try:
                quotes.append(
                    DepositQuote(
                        instrument_id=inst_id,
                        settlement_date=sett,
                        maturity_date=mat,
                        rate=rate,
                        day_count=dc,
                    )
                )
            except ValueError as exc:
                raise InputValidationError(file_name, row_num, "rate", str(exc)) from exc
        elif inst_type in {"PAR_BOND", "BOND"}:
            clean_px = _parse_finite_float(row["clean_price"], file_name, row_num, "clean_price")
            try:
                quotes.append(
                    BondQuote(
                        instrument_id=inst_id,
                        settlement_date=sett,
                        maturity_date=mat,
                        coupon_rate=rate,
                        clean_price=clean_px,
                        frequency=freq,
                        day_count=dc,
                        business_day_conv=bdc,
                    )
                )
            except ValueError as exc:
                raise InputValidationError(file_name, row_num, "clean_price", str(exc)) from exc
        else:
            raise InputValidationError(
                file_name,
                row_num,
                "instrument_type",
                f"unsupported instrument_type {row['instrument_type']!r}",
            )
    return quotes


def load_bonds(path: Path) -> list[BondRecord]:
    """Load and validate bond definitions from CSV."""
    required = (
        "bond_id",
        "bond_type",
        "issue_date",
        "maturity_date",
        "settlement_date",
        "notional",
        "coupon_rate",
        "frequency",
        "day_count",
        "business_day_conv",
        "stub_type",
        "end_of_month",
        "yield_input",
        "amortization_schedule",
    )
    rows = _read_csv_rows(path, required)
    file_name = path.name
    records: list[BondRecord] = []

    for row_num, row in rows:
        bond_id = row["bond_id"].strip()
        if not bond_id:
            raise InputValidationError(file_name, row_num, "bond_id", "must be non-empty")
        try:
            btype: BondType = parse_bond_type(row["bond_type"])
        except ValueError as exc:
            raise InputValidationError(file_name, row_num, "bond_type", str(exc)) from exc

        issue = _parse_iso_date(row["issue_date"], file_name, row_num, "issue_date")
        maturity = _parse_iso_date(row["maturity_date"], file_name, row_num, "maturity_date")
        sett = _parse_iso_date(row["settlement_date"], file_name, row_num, "settlement_date")
        if issue >= maturity:
            raise InputValidationError(
                file_name, row_num, "maturity_date", f"must be > issue_date ({issue})"
            )
        if sett < issue or sett >= maturity:
            raise InputValidationError(
                file_name,
                row_num,
                "settlement_date",
                f"must satisfy issue_date ({issue}) <= settlement_date < maturity_date ({maturity})",
            )

        notional = _parse_finite_float(row["notional"], file_name, row_num, "notional")
        if notional <= 0.0:
            raise InputValidationError(file_name, row_num, "notional", f"must be > 0, got {notional}")

        cpn = _parse_finite_float(row["coupon_rate"], file_name, row_num, "coupon_rate")
        if cpn < 0.0:
            raise InputValidationError(file_name, row_num, "coupon_rate", f"must be >= 0, got {cpn}")

        freq = _parse_int(row["frequency"], file_name, row_num, "frequency")
        try:
            dc: DayCountConvention = parse_day_count(row["day_count"])
        except ValueError as exc:
            raise InputValidationError(file_name, row_num, "day_count", str(exc)) from exc
        try:
            bdc: BusinessDayConvention = parse_business_day_convention(row["business_day_conv"])
        except ValueError as exc:
            raise InputValidationError(file_name, row_num, "business_day_conv", str(exc)) from exc
        try:
            stub: StubType = parse_stub_type(row["stub_type"])
        except ValueError as exc:
            raise InputValidationError(file_name, row_num, "stub_type", str(exc)) from exc

        eom = _parse_bool(row["end_of_month"], file_name, row_num, "end_of_month")

        y_raw = row["yield_input"].strip()
        y_val: float | None = (
            _parse_finite_float(y_raw, file_name, row_num, "yield_input") if y_raw else None
        )

        amort_raw = row["amortization_schedule"].strip()
        amort: tuple[float, ...] | None = None
        if amort_raw:
            parts = [p.strip() for p in amort_raw.split(";")]
            parsed_parts: list[float] = []
            for p in parts:
                parsed_parts.append(
                    _parse_finite_float(p, file_name, row_num, "amortization_schedule")
                )
            amort = tuple(parsed_parts)

        try:
            spec = BondSpec(
                bond_id=bond_id,
                bond_type=btype,
                issue_date=issue,
                maturity_date=maturity,
                notional=notional,
                coupon_rate=cpn,
                frequency=freq,
                day_count=dc,
                business_day_conv=bdc,
                stub_type=stub,
                end_of_month=eom,
                amortization_schedule=amort,
            )
        except ValueError as exc:
            field_hint = "amortization_schedule" if "amortization" in str(exc).lower() else "bond_type"
            raise InputValidationError(file_name, row_num, field_hint, str(exc)) from exc

        records.append(BondRecord(bond=spec, settlement_date=sett, yield_input=y_val))
    return records


def load_demand_observations(path: Path) -> list[DemandObservation]:
    """Load and validate demand price-quantity observations from CSV."""
    required = ("observation_id", "price", "quantity")
    rows = _read_csv_rows(path, required)
    file_name = path.name
    obs: list[DemandObservation] = []

    for row_num, row in rows:
        obs_id = row["observation_id"].strip()
        if not obs_id:
            raise InputValidationError(file_name, row_num, "observation_id", "must be non-empty")
        price = _parse_finite_float(row["price"], file_name, row_num, "price")
        if price <= 0.0:
            raise InputValidationError(file_name, row_num, "price", f"must be > 0, got {price}")
        qty = _parse_finite_float(row["quantity"], file_name, row_num, "quantity")
        if qty <= 0.0:
            raise InputValidationError(file_name, row_num, "quantity", f"must be > 0, got {qty}")
        obs.append(DemandObservation(observation_id=obs_id, price=price, quantity=qty))
    return obs


def load_sample_counts(data_dir: str | Path) -> dict[str, Any]:
    """Validate and load all input files in data_dir, returning summary counts."""
    base = Path(data_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"Data directory not found: {base}")

    cal = load_holidays(base / "holidays.json")
    quotes = load_curve_quotes(base / "curve_quotes.csv")
    bonds = load_bonds(base / "bonds.csv")
    demand = load_demand_observations(base / "demand.csv")
    return {
        "bonds_loaded": len(bonds),
        "curve_quotes_loaded": len(quotes),
        "demand_observations_loaded": len(demand),
        "holidays_loaded": len(cal.holidays),
    }
