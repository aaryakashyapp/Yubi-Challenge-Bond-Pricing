"""Stress tests: large batches, long maturities, negative rates, malformed files, unseen datasets."""

from datetime import date, timedelta
import json
from pathlib import Path
import random
import numpy as np
import pytest

from bondengine import cli
from bondengine.cashflows import BondSpec, BondType
from bondengine.curve import BondQuote, DepositQuote, bootstrap_curve, price_bond_on_curve
from bondengine.daycount import DayCountConvention
from bondengine.pricing import price_batch_from_yield, price_from_yield, yield_from_price
from bondengine.risk import bond_risk, risk_batch


def test_stress_large_batch_10000_bonds() -> None:
    rng = random.Random(12345)
    n = 10000
    dcs = list(DayCountConvention)
    bonds: list[BondSpec] = []
    setts: list[date] = []
    yields: list[float] = []
    for i in range(n):
        btype = (BondType.FIXED, BondType.ZERO, BondType.AMORTIZING)[i % 3]
        freq = (1, 2, 4)[i % 3]
        years = 2 + (i % 6)
        issue = date(2026, 1, 15) + timedelta(days=i % 20)
        mat = date(issue.year + years, issue.month, issue.day)
        cpn = 0.0 if btype == BondType.ZERO else 0.03 + 0.005 * (i % 8)
        amort = tuple([1.0 / (years * freq)] * (years * freq)) if btype == BondType.AMORTIZING else None
        bonds.append(
            BondSpec(
                bond_id=f"STRESS_{i}",
                bond_type=btype,
                issue_date=issue,
                maturity_date=mat,
                notional=100.0,
                coupon_rate=cpn,
                frequency=freq,
                day_count=dcs[i % len(dcs)],
                amortization_schedule=amort,
            )
        )
        setts.append(issue + timedelta(days=rng.randint(0, 60)))
        yields.append(rng.uniform(-0.01, 0.12))

    p_batch = price_batch_from_yield(bonds, setts, yields)
    r_batch = risk_batch(bonds, setts, yields)
    assert p_batch.clean_price.shape == (n,)
    assert np.all(np.isfinite(p_batch.clean_price))
    assert np.all(np.isfinite(r_batch.dv01))

    # Spot-check parity against scalar across 25 indices
    for idx in range(0, n, n // 25):
        sp = price_from_yield(bonds[idx], setts[idx], yields[idx])
        sr = bond_risk(bonds[idx], setts[idx], yields[idx])
        assert p_batch.clean_price[idx] == pytest.approx(sp.clean_price, abs=1e-10)
        assert r_batch.modified_duration[idx] == pytest.approx(sr.modified_duration, abs=1e-10)


def test_stress_long_maturity_and_negative_rates() -> None:
    # 40-year semi-annual bond with extreme negative yield near -1.5 and high yield 0.40
    bond = BondSpec(
        "LONG_40Y",
        BondType.FIXED,
        date(2026, 1, 15),
        date(2066, 1, 15),
        notional=100.0,
        coupon_rate=0.035,
        frequency=2,
        day_count=DayCountConvention.THIRTY_360,
    )
    for y in (-0.05, 0.0, 0.40):
        res = price_from_yield(bond, date(2026, 7, 15), y)
        solved = yield_from_price(bond, date(2026, 7, 15), res.clean_price)
        assert solved == pytest.approx(y, abs=1e-9)

    # All-negative yield curve bootstrap
    anchor = date(2026, 1, 15)
    quotes = [
        DepositQuote("D6M", anchor, date(2026, 7, 15), rate=-0.015),
        DepositQuote("D1Y", anchor, date(2027, 1, 15), rate=-0.012),
        BondQuote("B2Y", anchor, date(2028, 1, 15), coupon_rate=0.005, clean_price=103.0),
    ]
    curve = bootstrap_curve(quotes)
    assert all(df > 1.0 for df in curve.discount_factors)
    assert price_bond_on_curve(quotes[2].to_bond_spec(), anchor, curve)["clean_price"] == pytest.approx(
        103.0, abs=1e-10
    )


def test_stress_malformed_input_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    d = tmp_path / "bad_data"
    d.mkdir()
    (d / "holidays.json").write_text('{"calendar_name": "X", "holidays": []}', encoding="utf-8")
    (d / "curve_quotes.csv").write_text(
        "instrument_id,instrument_type,settlement_date,maturity_date,rate,frequency,day_count,business_day_conv,clean_price\n"
        "D1,DEPOSIT,2026-01-15,2026-07-15,0.04,2,ACT/360,FOLLOWING,\n",
        encoding="utf-8",
    )
    (d / "demand.csv").write_text(
        "observation_id,price,quantity\n1,100,10\n2,105,8\n", encoding="utf-8"
    )
    # NaN in bonds.csv
    (d / "bonds.csv").write_text(
        "bond_id,bond_type,issue_date,maturity_date,settlement_date,notional,coupon_rate,frequency,day_count,business_day_conv,stub_type,end_of_month,yield_input,amortization_schedule\n"
        "B1,FIXED,2026-01-15,2027-01-15,2026-01-15,nan,0.05,2,30/360,UNADJUSTED,SHORT_FIRST,false,0.05,\n",
        encoding="utf-8",
    )
    assert cli.main(["--data-dir", str(d)]) != 0
    err = capsys.readouterr().err
    assert "bonds.csv" in err and "row 2" in err and "notional" in err

    # Corrupted JSON
    (d / "holidays.json").write_text("{bad json", encoding="utf-8")
    assert cli.main(["--data-dir", str(d)]) != 0
    assert "holidays.json" in capsys.readouterr().err


def test_unseen_second_dataset_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Completely different dates (2028-2034), IDs, holidays, frequencies, and upward-sloping demand
    u = tmp_path / "unseen"
    u.mkdir()
    (u / "holidays.json").write_text(
        json.dumps({"calendar_name": "UNSEEN_CAL", "holidays": ["2028-05-01", "2029-11-01"]}),
        encoding="utf-8",
    )
    (u / "curve_quotes.csv").write_text(
        "instrument_id,instrument_type,settlement_date,maturity_date,rate,frequency,day_count,business_day_conv,clean_price\n"
        "UNSEEN_3M,DEPOSIT,2028-03-01,2028-06-01,0.032,4,ACT/360,MODIFIED_FOLLOWING,\n"
        "UNSEEN_1Y,DEPOSIT,2028-03-01,2029-03-01,0.035,1,ACT/365F,MODIFIED_FOLLOWING,\n"
        "UNSEEN_3Y,PAR_BOND,2028-03-01,2031-03-01,0.038,2,ACT/ACT_ICMA,FOLLOWING,100.0\n"
        "UNSEEN_5Y,BOND,2028-03-01,2033-03-01,0.042,1,30E/360,FOLLOWING,100.5\n",
        encoding="utf-8",
    )
    (u / "bonds.csv").write_text(
        "bond_id,bond_type,issue_date,maturity_date,settlement_date,notional,coupon_rate,frequency,day_count,business_day_conv,stub_type,end_of_month,yield_input,amortization_schedule\n"
        "ALPHA_5Y,FIXED,2028-03-01,2033-03-01,2028-06-15,5000.0,0.045,2,ACT/ACT_ICMA,FOLLOWING,SHORT_FIRST,false,0.041,\n"
        "BETA_ZERO,ZERO,2028-03-01,2031-03-01,2028-03-01,1000.0,0.0,1,ACT/365F,UNADJUSTED,SHORT_FIRST,false,,\n"
        "GAMMA_AMORT,AMORTIZING,2028-03-01,2030-03-01,2028-09-01,2000.0,0.05,2,30E/360,MODIFIED_FOLLOWING,SHORT_FIRST,false,0.04,0.1;0.2;0.3;0.4\n",
        encoding="utf-8",
    )
    (u / "demand.csv").write_text(
        "observation_id,price,quantity\n"
        "u1,98.0,500.0\n"
        "u2,100.0,540.0\n"
        "u3,103.0,590.0\n",
        encoding="utf-8",
    )

    rc = cli.main(["--data-dir", str(u), "--interpolation", "LINEAR_ZERO"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "ok"
    assert out["curve"]["interpolation"] == "LINEAR_ZERO"
    assert out["curve"]["max_reprice_error"] < 1e-10
    assert [b["bond_id"] for b in out["bonds"]] == ["ALPHA_5Y", "BETA_ZERO", "GAMMA_AMORT"]
    # GAMMA_AMORT settled on 2028-09-01 (after first 0.1 redemption), so current_outstanding = 1800.0
    assert out["bonds"][2]["current_outstanding"] == pytest.approx(1800.0)
    # BETA_ZERO had empty yield_input
    assert "yield_pricing_and_risk" not in out["bonds"][1]
    assert out["elasticity"]["sign_classification"] == "UPWARD_SLOPING"
    assert len(out["elasticity"]["warnings"]) >= 1
