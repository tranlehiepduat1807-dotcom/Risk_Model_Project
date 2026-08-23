"""Unit tests for risk_model.value_at_risk."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from risk_model.value_at_risk import (
    StudentTVaRResult,
    expected_shortfall_historical,
    liquidity_adjusted_var,
    scale_var_horizon,
    summarize_var,
    var_cornish_fisher,
    var_historical,
    var_historical_multiday,
    var_monte_carlo,
    var_parametric,
    var_student_t,
)


@pytest.fixture
def normal_returns():
    rng = np.random.default_rng(42)
    return pd.Series(rng.normal(loc=0.0, scale=0.02, size=10_000))


def test_var_parametric_zero_mean_matches_z_score(normal_returns):
    # For mu=0, VaR_parametric = -z_alpha * sigma; check against known z-scores.
    var_99 = var_parametric(normal_returns, confidence_level=0.99)
    expected = 2.326347874 * normal_returns.std(ddof=1)  # z_0.01 magnitude
    assert var_99 == pytest.approx(expected, rel=0.05)


def test_var_increases_with_confidence(normal_returns):
    var_95 = var_parametric(normal_returns, confidence_level=0.95)
    var_99 = var_parametric(normal_returns, confidence_level=0.99)
    assert var_99 > var_95


def test_var_historical_matches_empirical_quantile():
    returns = pd.Series(np.linspace(-0.10, 0.10, 1001))  # uniform grid
    var_95 = var_historical(returns, confidence_level=0.95)
    assert var_95 == pytest.approx(0.09, abs=0.005)


def test_var_monte_carlo_converges_to_parametric(normal_returns):
    var_p = var_parametric(normal_returns, confidence_level=0.99)
    var_mc = var_monte_carlo(normal_returns, confidence_level=0.99, n_simulations=200_000)
    assert var_mc == pytest.approx(var_p, rel=0.05)


def test_expected_shortfall_at_least_var(normal_returns):
    var_99 = var_historical(normal_returns, confidence_level=0.99)
    es_99 = expected_shortfall_historical(normal_returns, confidence_level=0.99)
    assert es_99 >= var_99


def test_invalid_confidence_level_raises(normal_returns):
    with pytest.raises(ValueError):
        var_parametric(normal_returns, confidence_level=1.5)
    with pytest.raises(ValueError):
        var_historical(normal_returns, confidence_level=0.0)


def test_scale_var_horizon_square_root_rule():
    var_1d = 0.02
    var_10d = scale_var_horizon(var_1d, 10)
    assert var_10d == pytest.approx(0.02 * np.sqrt(10))


def test_scale_var_horizon_rejects_non_positive_horizon():
    with pytest.raises(ValueError):
        scale_var_horizon(0.02, 0)


def test_summarize_var_report_fields(normal_returns):
    report = summarize_var(normal_returns, confidence_level=0.99)
    assert report.confidence_level == 0.99
    assert report.expected_shortfall >= report.historical
    currency = report.to_currency(position_value=10_000)
    assert currency["historical"] == pytest.approx(report.historical * 10_000)


def test_var_student_t_close_to_parametric_for_near_normal_data(normal_returns):
    # For genuinely normal data, fitted t d.o.f. should be large and
    # var_student_t should be close to var_parametric.
    var_p = var_parametric(normal_returns, confidence_level=0.99)
    var_t = var_student_t(normal_returns, confidence_level=0.99)
    assert var_t == pytest.approx(var_p, rel=0.15)


def test_var_student_t_flags_low_nu_outlier_window():
    rng = np.random.default_rng(1)
    values = rng.normal(0.0, 0.01, 100)
    values[50] = -0.80
    returns = pd.Series(values)
    result = var_student_t(returns, confidence_level=0.99)
    assert isinstance(result, StudentTVaRResult)
    assert result.reliable is False
    assert result.warning is not None
    assert "nu=" in result.warning
    assert result.var >= 0


def test_var_student_t_reliable_for_clean_normal_data(normal_returns):
    result = var_student_t(normal_returns, confidence_level=0.99)
    assert isinstance(result, float)
    assert result > 0


def test_var_student_t_exceeds_parametric_for_fat_tailed_data():
    rng = np.random.default_rng(3)
    fat_tailed = pd.Series(stats.t.rvs(df=3, size=5000, random_state=3) * 0.01)
    var_p = var_parametric(fat_tailed, confidence_level=0.99)
    var_t = var_student_t(fat_tailed, confidence_level=0.99)
    # Fat-tailed distribution should show meaningfully higher tail VaR
    # under a Student-t fit than under a Normal assumption.
    assert var_t > var_p


def test_var_cornish_fisher_equals_parametric_for_symmetric_normal(normal_returns):
    var_p = var_parametric(normal_returns, confidence_level=0.99)
    var_cf = var_cornish_fisher(normal_returns, confidence_level=0.99)
    # With near-zero skew/kurtosis, Cornish-Fisher collapses to parametric.
    assert var_cf == pytest.approx(var_p, rel=0.1)


def test_var_historical_multiday_positive_and_scales_up_with_horizon():
    rng = np.random.default_rng(11)
    returns = pd.Series(rng.normal(0.0, 0.02, 2000))
    var_5d = var_historical_multiday(returns, horizon_days=5, confidence_level=0.99)
    var_10d = var_historical_multiday(returns, horizon_days=10, confidence_level=0.99)
    assert var_5d > 0
    assert var_10d > var_5d  # longer horizon should show larger cumulative loss


def test_var_historical_multiday_requires_enough_data():
    returns = pd.Series(np.random.default_rng(0).normal(0, 0.01, 5))
    with pytest.raises(ValueError):
        var_historical_multiday(returns, horizon_days=10)


def test_liquidity_adjusted_var_at_least_market_var():
    lvar = liquidity_adjusted_var(
        var_market=0.05,
        price=14_250,
        position_shares=1_000_000,
        avg_daily_volume=2_000_000,
        bid_ask_spread_pct=0.01,
    )
    assert lvar["lvar_pct"] >= lvar["market_var_pct"]
    assert lvar["lvar_currency"] == pytest.approx(lvar["lvar_pct"] * 14_250 * 1_000_000)


def test_liquidity_adjusted_var_increases_with_position_size():
    kwargs = dict(var_market=0.05, price=100, avg_daily_volume=1_000_000)
    small = liquidity_adjusted_var(position_shares=10_000, **kwargs)
    large = liquidity_adjusted_var(position_shares=500_000, **kwargs)
    assert large["impact_cost_pct"] > small["impact_cost_pct"]


def test_liquidity_adjusted_var_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        liquidity_adjusted_var(var_market=0.05, price=-1, position_shares=100, avg_daily_volume=1000)
