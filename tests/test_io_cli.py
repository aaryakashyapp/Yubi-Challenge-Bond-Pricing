"""Tests for strict CSV/JSON input validation and end-to-end CLI execution."""

import json
from pathlib import Path
import shutil
import pytest

from bondengine import cli, io


def test_cli_end_to_end_on_sample_data(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["--data-dir", "data/sample"])
    assert rc == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["status"] == "ok"
    assert payload["curve"]["max_reprice_error"] < 1e-10
    assert len(payload["bonds"]) == 3
    for b in payload["bonds"]:
        assert b["curve_pricing"]["dirty_price"] == pytest.approx(
            b["curve_pricing"]["clean_price"] + b["curve_pricing"]["accrued_interest"], abs=1e-12
        )
        assert b["yield_pricing_and_risk"]["yield_roundtrip_error"] < 1e-10
    assert payload["elasticity"]["n_observations"] == 5
    assert payload["elasticity"]["sign_classification"] == "DOWNWARD_SLOPING"


def _copy_sample_dir(tmp_path: Path) -> Path:
    dest = tmp_path / "sample"
    shutil.copytree(Path("data/sample"), dest)
    return dest


def test_bad_bond_row_names_file_row_field_and_exits_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _copy_sample_dir(tmp_path)
    bonds_file = d / "bonds.csv"
    lines = bonds_file.read_text(encoding="utf-8").splitlines()
    # Corrupt row 3 (second data row, CSV line 3) coupon_rate to negative
    lines[2] = lines[2].replace(",0.0,2,ACT/365F", ",-0.05,2,ACT/365F")
    bonds_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rc = cli.main(["--data-dir", str(d)])
    assert rc != 0
    err = capsys.readouterr().err
    assert "bonds.csv" in err
    assert "row 3" in err
    assert "coupon_rate" in err


def test_bad_demand_and_quote_rows_name_file_row_field(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _copy_sample_dir(tmp_path)
    demand_file = d / "demand.csv"
    lines = demand_file.read_text(encoding="utf-8").splitlines()
    lines[3] = "obs_3,100.0,-10.0"
    demand_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rc = cli.main(["--data-dir", str(d)])
    assert rc != 0
    err = capsys.readouterr().err
    assert "demand.csv" in err
    assert "row 4" in err
    assert "quantity" in err

    # Fix demand.csv and corrupt curve_quotes.csv row 2 date
    shutil.copy(Path("data/sample/demand.csv"), demand_file)
    quotes_file = d / "curve_quotes.csv"
    qlines = quotes_file.read_text(encoding="utf-8").splitlines()
    qlines[1] = qlines[1].replace("2026-07-15", "2026-99-99")
    quotes_file.write_text("\n".join(qlines) + "\n", encoding="utf-8")

    rc2 = cli.main(["--data-dir", str(d)])
    assert rc2 != 0
    err2 = capsys.readouterr().err
    assert "curve_quotes.csv" in err2
    assert "row 2" in err2
    assert "maturity_date" in err2


def test_bad_holidays_json_and_missing_dir(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = _copy_sample_dir(tmp_path)
    (d / "holidays.json").write_text('{"calendar_name": "X", "holidays": ["bad-date"]}', encoding="utf-8")
    rc = cli.main(["--data-dir", str(d)])
    assert rc != 0
    err = capsys.readouterr().err
    assert "holidays.json" in err
    assert "row 1" in err
    assert "holidays" in err

    with pytest.raises(io.InputValidationError):
        io.load_holidays(d / "holidays.json")
