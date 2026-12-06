"""Hand-worked unit and edge-case tests for bondengine.elasticity."""

import pytest

from bondengine.elasticity import DemandObservation, estimate_demand_elasticity


def test_exact_constant_elasticity_downward_sloping() -> None:
    # Q = 10000 * P^(-2.0) => exact OLS elasticity = -2.0, R^2 = 1.0, RMSE = 0.0
    obs = [
        DemandObservation("1", 10.0, 100.0),
        DemandObservation("2", 20.0, 25.0),
        DemandObservation("3", 25.0, 16.0),
        DemandObservation("4", 50.0, 4.0),
    ]
    res = estimate_demand_elasticity(obs)
    assert res.n_observations == 4
    assert res.n_distinct_prices == 4
    assert res.elasticity_ols == pytest.approx(-2.0, abs=1e-12)
    assert res.r_squared == pytest.approx(1.0, abs=1e-12)
    assert res.rmse_log_q == pytest.approx(0.0, abs=1e-12)
    assert res.sign_classification == "DOWNWARD_SLOPING"
    assert res.is_upward_sloping is False
    assert res.has_upward_segments is False
    assert res.warnings == ()
    # Hand-worked arc for (10,100)->(20,25): ((25-100)/62.5) / ((20-10)/15) = -1.2 / (2/3) = -1.8
    assert res.arc_elasticities[0] == pytest.approx(-1.8, abs=1e-12)


def test_upward_sloping_and_noisy_data_reported_transparently() -> None:
    # Upward-sloping observations: Q = 2 * P^(+1.5)
    up_obs = [
        DemandObservation("u1", 100.0, 2000.0),
        DemandObservation("u2", 110.0, 2307.37946597),
        DemandObservation("u3", 121.0, 2662.0),
    ]
    res_up = estimate_demand_elasticity(up_obs)
    assert res_up.n_observations == 3
    assert res_up.elasticity_ols == pytest.approx(1.5, abs=1e-6)
    assert res_up.sign_classification == "UPWARD_SLOPING"
    assert res_up.is_upward_sloping is True
    assert res_up.has_upward_segments is True
    assert any("Upward-sloping" in w for w in res_up.warnings)

    # Noisy / non-monotonic data with repeated price points
    noisy_obs = [
        DemandObservation("n1", 95.0, 100.0),
        DemandObservation("n2", 95.0, 110.0),
        DemandObservation("n3", 100.0, 115.0),
        DemandObservation("n4", 105.0, 90.0),
        DemandObservation("n5", 110.0, 98.0),
    ]
    res_noisy = estimate_demand_elasticity(noisy_obs)
    assert res_noisy.n_observations == 5
    assert res_noisy.n_distinct_prices == 4
    assert 0.0 <= res_noisy.r_squared < 0.7
    assert res_noisy.rmse_log_q > 0.0
    assert res_noisy.has_upward_segments is True
    assert any("R^2" in w for w in res_noisy.warnings)


def test_elasticity_validation() -> None:
    with pytest.raises(ValueError, match="price must be finite and > 0"):
        DemandObservation("bad", 0.0, 10.0)
    with pytest.raises(ValueError, match="quantity must be finite and > 0"):
        DemandObservation("bad", 100.0, -5.0)
    with pytest.raises(ValueError, match="At least 2"):
        estimate_demand_elasticity([DemandObservation("only1", 100.0, 10.0)])
    with pytest.raises(ValueError, match="identical price"):
        estimate_demand_elasticity(
            [DemandObservation("a", 100.0, 10.0), DemandObservation("b", 100.0, 12.0)]
        )
