"""Unit tests for risk_model.stress_testing."""

import numpy as np
import pandas as pd
import pytest

from risk_model.stress_testing import (
    compute_drawdown,
    historical_scenario_stress_test,
    hypothetical_shock_test,
    IndustryCapitalFramework,
    reverse_stress_test,
    ReverseStressStatus,
    standard_deviation_shock_test,
    worst_rolling_return,
)


@pytest.fixture
def simple_price_path():
    # Rises to a peak, then crashes, then partially recovers.
    prices = pd.Series([100, 110, 120, 90, 60, 70, 80])
    dates = pd.Series(pd.date_range("2024-01-01", periods=len(prices), freq="D"))
    return prices, dates


def test_max_drawdown_value_and_dates(simple_price_path):
    prices, dates = simple_price_path
    result = compute_drawdown(prices, dates)
    assert result.max_drawdown == pytest.approx(60 / 120 - 1)
    assert result.peak_date == dates.iloc[2]
    assert result.trough_date == dates.iloc[4]


def test_drawdown_series_never_positive(simple_price_path):
    prices, dates = simple_price_path
    result = compute_drawdown(prices, dates)
    assert (result.drawdown_series <= 1e-12).all()


def test_worst_rolling_return(simple_price_path):
    prices, _ = simple_price_path
    worst_ret, end_idx = worst_rolling_return(prices, window=2)
    assert worst_ret == pytest.approx(60 / 120 - 1)


def test_historical_scenario_stress_test_shapes(simple_price_path):
    prices, dates = simple_price_path
    results = historical_scenario_stress_test(prices, dates, current_price=100, windows=(2,))
    # one scenario per window + one for max drawdown
    assert len(results) == 2
    for r in results:
        assert r.shocked_price < 100  # all scenarios in this fixture are losses


def test_hypothetical_shock_test_values():
    results = hypothetical_shock_test(current_price=200, shocks=(-0.10, -0.20))
    assert results[0].shocked_price == pytest.approx(180)
    assert results[1].shocked_price == pytest.approx(160)


def test_standard_deviation_shock_bidirectional_symmetry():
    returns = pd.Series(np.random.default_rng(5).normal(0, 0.02, 500))
    results = standard_deviation_shock_test(returns, current_price=100, std_multiples=(3.0,))
    assert len(results) == 2  # down and up
    down, up = results
    assert down.shock_return == pytest.approx(-up.shock_return)
    assert down.shocked_price < 100 < up.shocked_price


def test_standard_deviation_shock_unidirectional():
    returns = pd.Series(np.random.default_rng(5).normal(0, 0.02, 500))
    results = standard_deviation_shock_test(
        returns, current_price=100, std_multiples=(3.0, 5.0), bidirectional=False
    )
    assert len(results) == 2  # only down shocks
    assert all(r.shocked_price < 100 for r in results)


def test_standard_deviation_shock_severity_scales_with_multiple():
    returns = pd.Series(np.random.default_rng(5).normal(0, 0.02, 500))
    results = standard_deviation_shock_test(
        returns, current_price=100, std_multiples=(3.0, 10.0), bidirectional=False
    )
    assert results[1].shocked_price < results[0].shocked_price  # 10-sigma more severe than 3-sigma


def test_standard_deviation_shock_rejects_invalid_price():
    returns = pd.Series(np.random.default_rng(5).normal(0, 0.02, 100))
    with pytest.raises(ValueError):
        standard_deviation_shock_test(returns, current_price=-1)


def test_reverse_stress_test_requires_explicit_framework():
    with pytest.raises(ValueError, match="explicit framework"):
        reverse_stress_test(
            current_price=100,
            position_shares=10_000,
            equity_capital=500_000,
            other_assets_value=600_000,
            capital_ratio_threshold=1.80,
        )


def test_reverse_stress_test_breaking_shock_is_negative():
    result = reverse_stress_test(
        current_price=100,
        position_shares=10_000,
        equity_capital=500_000,
        other_assets_value=600_000,
        capital_ratio_threshold=1.80,
        framework=IndustryCapitalFramework.SECURITIES_FIRM_VN,
    )
    assert result.status == ReverseStressStatus.BREACHABLE
    assert result.breaking_shock < 0
    assert result.breaking_price == pytest.approx(100 * (1 + result.breaking_shock))


def test_reverse_stress_test_ratio_recovers_at_breaking_point():
    equity, other_assets, price, shares = 500_000, 600_000, 100, 10_000
    result = reverse_stress_test(
        price,
        shares,
        equity,
        other_assets,
        capital_ratio_threshold=1.80,
        framework=IndustryCapitalFramework.SECURITIES_FIRM_VN,
    )
    shocked_position = price * shares * (1 + result.breaking_shock)
    implied_ratio = (equity + shocked_position) / other_assets
    assert implied_ratio == pytest.approx(1.80, abs=1e-6)


def test_reverse_stress_test_detects_already_breached():
    # equity + position value already below threshold * other_assets ->
    # the firm is already out of compliance with zero shock applied.
    result = reverse_stress_test(
        current_price=100,
        position_shares=10_000,   # position value = 1,000,000
        equity_capital=500_000,
        other_assets_value=2_000_000,  # current ratio = 1,500,000 / 2,000,000 = 0.75 (75%)
        capital_ratio_threshold=1.80,
        framework=IndustryCapitalFramework.SECURITIES_FIRM_VN,
    )
    assert result.status == ReverseStressStatus.ALREADY_BREACHED
    assert result.breaking_shock is None
    assert result.breaking_price is None
    assert result.current_capital_ratio < result.capital_ratio_threshold


def test_reverse_stress_test_detects_resilient_beyond_full_loss():
    # Equity capital alone already exceeds the threshold requirement, so
    # even wiping out the position entirely (-100%) would not breach it.
    result = reverse_stress_test(
        current_price=100,
        position_shares=100,       # position value = 10,000 (small)
        equity_capital=10_000_000,  # huge equity cushion
        other_assets_value=1_000_000,
        capital_ratio_threshold=1.80,
        framework=IndustryCapitalFramework.SECURITIES_FIRM_VN,
    )
    assert result.status == ReverseStressStatus.RESILIENT_BEYOND_FULL_LOSS
    assert result.breaking_shock is None
    assert result.breaking_price is None


def test_reverse_stress_test_summary_is_a_string_for_all_statuses():
    breachable = reverse_stress_test(
        100, 10_000, 500_000, 600_000, 1.80, framework=IndustryCapitalFramework.SECURITIES_FIRM_VN
    )
    already = reverse_stress_test(
        100, 10_000, 500_000, 2_000_000, 1.80, framework=IndustryCapitalFramework.SECURITIES_FIRM_VN
    )
    resilient = reverse_stress_test(
        100, 100, 10_000_000, 1_000_000, 1.80, framework=IndustryCapitalFramework.SECURITIES_FIRM_VN
    )
    for result in (breachable, already, resilient):
        assert isinstance(result.summary(), str) and len(result.summary()) > 0


def test_reverse_stress_test_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        reverse_stress_test(
            current_price=-1,
            position_shares=100,
            equity_capital=1,
            other_assets_value=1,
            framework=IndustryCapitalFramework.SECURITIES_FIRM_VN,
        )
    with pytest.raises(ValueError):
        reverse_stress_test(
            current_price=100,
            position_shares=0,
            equity_capital=1,
            other_assets_value=1,
            framework=IndustryCapitalFramework.SECURITIES_FIRM_VN,
        )
