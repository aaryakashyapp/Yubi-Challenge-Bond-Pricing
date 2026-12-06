"""Smoke tests for package imports and sample CLI execution."""

from pathlib import Path

from bondengine import cli, io


def test_sample_data_loads() -> None:
    counts = io.load_sample_counts(Path("data/sample"))
    assert counts["bonds_loaded"] == 3
    assert counts["curve_quotes_loaded"] == 4
    assert counts["demand_observations_loaded"] == 5
    assert counts["holidays_loaded"] == 3


def test_cli_main_exits_zero() -> None:
    assert cli.main(["--data-dir", "data/sample"]) == 0
