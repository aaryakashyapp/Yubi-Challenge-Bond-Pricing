"""Hand-worked unit and edge-case tests for bondengine.daycount."""

from datetime import date, datetime
import pytest

from bondengine.daycount import DayCountConvention, year_fraction


def test_thirty_360_us_bond_basis_31st_and_feb_rules() -> None:
    # Rule: D1=31 -> 30; D2=31 and D1==30 -> D2=30; NO February adjustment.
    # 1) 2026-01-31 to 2026-03-31: D1=31->30, D2=31->30 => 2*30 + 0 = 60/360
    assert year_fraction(date(2026, 1, 31), date(2026, 3, 31), "30/360") == pytest.approx(60 / 360.0)

    # 2) 2026-01-30 to 2026-03-31: D1=30, D2=31->30 => 2*30 + 0 = 60/360
    assert year_fraction(date(2026, 1, 30), date(2026, 3, 31), "30/360") == pytest.approx(60 / 360.0)

    # 3) 2026-01-29 to 2026-03-31: D1=29 (!=30), so D2 stays 31 => 2*30 + (31-29) = 62/360
    assert year_fraction(date(2026, 1, 29), date(2026, 3, 31), "30/360") == pytest.approx(62 / 360.0)

    # 4) Non-leap Feb EOM 2026-02-28 to 2026-03-31: NO Feb adjustment, D1=28, D2=31 => 1*30 + (31-28) = 33/360
    assert year_fraction(date(2026, 2, 28), date(2026, 3, 31), "30/360") == pytest.approx(33 / 360.0)

    # 5) Leap Feb EOM 2024-02-29 to 2024-03-31: NO Feb adjustment, D1=29, D2=31 => 1*30 + (31-29) = 32/360
    assert year_fraction(date(2024, 2, 29), date(2024, 3, 31), "30/360") == pytest.approx(32 / 360.0)

    # 6) 2024-02-29 to 2025-02-28: (1*360 + 0 + (28-29)) / 360 = 359/360
    assert year_fraction(date(2024, 2, 29), date(2025, 2, 28), "30/360") == pytest.approx(359 / 360.0)


def test_thirty_e_360_rules() -> None:
    # Rule: any D1=31 -> 30 and any D2=31 -> 30.
    # 1) 2026-01-29 to 2026-03-31: D1=29, D2=30 => 2*30 + (30-29) = 61/360
    assert year_fraction(date(2026, 1, 29), date(2026, 3, 31), "30E/360") == pytest.approx(61 / 360.0)

    # 2) 2026-02-28 to 2026-03-31: D1=28, D2=30 => 1*30 + (30-28) = 32/360
    assert year_fraction(date(2026, 2, 28), date(2026, 3, 31), "30E/360") == pytest.approx(32 / 360.0)

    # 3) 2026-01-31 to 2026-03-31: D1=30, D2=30 => 60/360
    assert year_fraction(date(2026, 1, 31), date(2026, 3, 31), "30E/360") == pytest.approx(60 / 360.0)


def test_actual_360_and_365f_leap_and_nonleap() -> None:
    # 2024-01-01 to 2025-01-01 includes 2024-02-29 => 366 actual days
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "Act/360") == pytest.approx(366 / 360.0)
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "Act/365F") == pytest.approx(366 / 365.0)

    # 2025-01-01 to 2026-01-01 => 365 actual days
    assert year_fraction(date(2025, 1, 1), date(2026, 1, 1), "Act/360") == pytest.approx(365 / 360.0)
    assert year_fraction(date(2025, 1, 1), date(2026, 1, 1), "Act/365F") == pytest.approx(1.0)

    # 2024-02-28 to 2024-03-01 => 2 actual days (Feb 28 -> Feb 29 -> Mar 1)
    assert year_fraction(date(2024, 2, 28), date(2024, 3, 1), DayCountConvention.ACT_360) == pytest.approx(2 / 360.0)
    assert year_fraction(date(2024, 2, 28), date(2024, 3, 1), DayCountConvention.ACT_365F) == pytest.approx(2 / 365.0)


def test_act_act_icma_regular_short_and_long_stub() -> None:
    # Regular non-leap semi-annual: 2026-01-15 to 2026-07-15
    # Days: 16(Jan)+28(Feb)+31(Mar)+30(Apr)+31(May)+30(Jun)+15(Jul) = 181 => 181/(2*181) = 0.5
    assert year_fraction(
        date(2026, 1, 15),
        date(2026, 7, 15),
        "Act/Act ICMA",
        freq=2,
        ref_start=date(2026, 1, 15),
        ref_end=date(2026, 7, 15),
    ) == pytest.approx(0.5)

    # Regular leap semi-annual: 2024-01-15 to 2024-07-15 => 182 days => 182/(2*182) = 0.5
    assert year_fraction(
        date(2024, 1, 15),
        date(2024, 7, 15),
        "Act/Act ICMA",
        freq=2,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
    ) == pytest.approx(0.5)

    # Short stub: 2026-03-01 to 2026-07-15 inside ref (2026-01-15, 2026-07-15)
    # Accrual days: 30(Mar 1..31)+30(Apr)+31(May)+30(Jun)+15(Jul) = 136 => 136 / (2 * 181) = 136/362
    assert year_fraction(
        date(2026, 3, 1),
        date(2026, 7, 15),
        "Act/Act ICMA",
        freq=2,
        ref_start=date(2026, 1, 15),
        ref_end=date(2026, 7, 15),
    ) == pytest.approx(136 / 362.0)

    # Long first stub: 2026-01-15 to 2026-09-15 split into quasi-coupon refs
    # Ref1 (2025-09-15..2026-03-15): 15(Sep)+31(Oct)+30(Nov)+31(Dec)+31(Jan)+28(Feb)+15(Mar) = 181 days
    #   Overlap [2026-01-15..2026-03-15]: 16(Jan)+28(Feb)+15(Mar) = 59 days => 59 / (2 * 181) = 59/362
    # Ref2 (2026-03-15..2026-09-15): 16(Mar)+30(Apr)+31(May)+30(Jun)+31(Jul)+31(Aug)+15(Sep) = 184 days
    #   Overlap [2026-03-15..2026-09-15]: 184 days => 184 / (2 * 184) = 0.5
    expected_long = 59 / 362.0 + 0.5
    assert year_fraction(
        date(2026, 1, 15),
        date(2026, 9, 15),
        "Act/Act ICMA",
        freq=2,
        ref_periods=((date(2025, 9, 15), date(2026, 3, 15)), (date(2026, 3, 15), date(2026, 9, 15))),
    ) == pytest.approx(expected_long)


def test_daycount_equal_dates_and_validation() -> None:
    d = date(2026, 5, 1)
    assert year_fraction(d, d, "30/360") == 0.0
    assert year_fraction(d, d, "Act/Act ICMA", freq=2, ref_start=d, ref_end=date(2026, 11, 1)) == 0.0

    with pytest.raises(ValueError, match="must be <= end date"):
        year_fraction(date(2026, 5, 2), date(2026, 5, 1), "Act/365F")

    with pytest.raises(ValueError, match="Unsupported day-count"):
        year_fraction(date(2026, 1, 1), date(2026, 2, 1), "ACT/366")

    with pytest.raises(ValueError, match="requires freq"):
        year_fraction(date(2026, 1, 1), date(2026, 2, 1), "Act/Act ICMA")

    with pytest.raises(ValueError, match="do not cover"):
        year_fraction(
            date(2026, 1, 1),
            date(2026, 8, 1),
            "Act/Act ICMA",
            freq=2,
            ref_start=date(2026, 1, 1),
            ref_end=date(2026, 7, 1),
        )

    with pytest.raises(TypeError, match="datetime.date"):
        year_fraction(datetime(2026, 1, 1), date(2026, 2, 1), "Act/360")

    with pytest.raises(ValueError, match="contiguous"):
        year_fraction(
            date(2026, 1, 15),
            date(2026, 9, 15),
            "Act/Act ICMA",
            freq=2,
            ref_periods=(
                (date(2025, 9, 15), date(2026, 3, 15)),
                (date(2026, 3, 16), date(2026, 9, 15)),
            ),
        )
