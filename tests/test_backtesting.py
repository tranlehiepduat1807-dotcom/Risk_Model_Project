"""Unit tests for risk_model.backtesting."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from risk_model.backtesting import (
    basel_traffic_light,
    christoffersen_independence_test,
    conditional_coverage_test,
    kupiec_pof_test,
    pit_backtest,
    pit_backtest_student_t,
    rolling_var_backtest,
    TrafficLightZone,
)
from risk_model.value_at_risk import var_historical


@pytest.fixture
def synthetic_series():
    rng = np.random.default_rng(7)
    n = 1000
    returns = pd.Series(rng.normal(0.0, 0.02, n))
    dates = pd.Series(pd.date_range("2020-01-01", periods=n, freq="B"))
    return returns, dates


def test_rolling_backtest_output_length(synthetic_series):
    returns, dates = synthetic_series
    result = rolling_var_backtest(returns, dates, var_historical, window=250, confidence_level=0.99)
    assert result.n_obs == len(returns) - 250


def test_rolling_backtest_exception_rate_near_theoretical(synthetic_series):
    returns, dates = synthetic_series
    result = rolling_var_backtest(returns, dates, var_historical, window=250, confidence_level=0.99)
    # With well-specified i.i.d. normal data, exception rate should be roughly 1%.
    assert result.exception_rate == pytest.approx(0.01, abs=0.02)


def test_rolling_backtest_requires_enough_data():
    returns = pd.Series(np.random.default_rng(0).normal(0, 0.01, 100))
    dates = pd.Series(pd.date_range("2020-01-01", periods=100, freq="B"))
    with pytest.raises(ValueError):
        rolling_var_backtest(returns, dates, var_historical, window=250)


def test_kupiec_test_does_not_reject_well_calibrated_model(synthetic_series):
    returns, dates = synthetic_series
    result = rolling_var_backtest(returns, dates, var_historical, window=250, confidence_level=0.99)
    kupiec = kupiec_pof_test(result)
    assert kupiec.p_value > 0.01  # should not strongly reject a correctly specified model


@pytest.mark.parametrize(
    "n_exceptions,expected_zone",
    [
        (0, TrafficLightZone.GREEN),
        (4, TrafficLightZone.GREEN),
        (5, TrafficLightZone.YELLOW),
        (9, TrafficLightZone.YELLOW),
        (10, TrafficLightZone.RED),
        (25, TrafficLightZone.RED),
    ],
)
def test_basel_traffic_light_boundaries(n_exceptions, expected_zone):
    assert basel_traffic_light(n_exceptions) == expected_zone


def test_christoffersen_independence_not_rejected_for_random_exceptions(synthetic_series):
    # i.i.d. normal data -> exceptions should occur roughly independently.
    returns, dates = synthetic_series
    result = rolling_var_backtest(returns, dates, var_historical, window=250, confidence_level=0.99)
    lr_ind, p_ind = christoffersen_independence_test(result)
    assert lr_ind >= 0
    assert p_ind > 0.01


def test_christoffersen_detects_clustered_exceptions():
    # Manually construct a BacktestResult with all exceptions clustered
    # together (a "crisis burst") -- independence should be rejected.
    import pandas as pd
    from risk_model.backtesting import BacktestResult

    n = 500
    exceptions = pd.Series([False] * 200 + [True] * 15 + [False] * (n - 215))
    dummy = pd.Series(np.zeros(n))
    result = BacktestResult(
        dates=pd.Series(pd.date_range("2020-01-01", periods=n, freq="B")),
        var_forecast=dummy,
        realized_return=dummy,
        exceptions=exceptions,
        confidence_level=0.99,
    )
    lr_ind, p_ind = christoffersen_independence_test(result)
    assert p_ind < 0.01  # strongly clustered -> independence rejected


def test_conditional_coverage_combines_both_subtests(synthetic_series):
    returns, dates = synthetic_series
    result = rolling_var_backtest(returns, dates, var_historical, window=250, confidence_level=0.99)
    cc = conditional_coverage_test(result)
    kupiec = kupiec_pof_test(result)
    lr_ind, _ = christoffersen_independence_test(result)
    assert cc.lr_conditional_coverage == pytest.approx(kupiec.likelihood_ratio + lr_ind)


def test_pit_backtest_not_rejected_for_well_specified_normal_model():
    # Realized returns drawn exactly from the forecast distribution ->
    # PIT values should be uniform and the KS test should not reject.
    rng = np.random.default_rng(21)
    n = 2000
    forecast_mean = pd.Series(np.zeros(n))
    forecast_std = pd.Series(np.full(n, 0.02))
    realized = pd.Series(rng.normal(0.0, 0.02, n))
    result = pit_backtest(realized, forecast_mean, forecast_std)
    assert result.n_obs == n
    assert result.p_value > 0.01
    assert not result.reject_null
    assert ((result.pit_values >= 0) & (result.pit_values <= 1)).all()


def test_pit_backtest_rejects_misspecified_volatility():
    # Model forecasts a much smaller std than actually realized -> PIT
    # values should cluster near 0/1, and KS should reject uniformity.
    rng = np.random.default_rng(22)
    n = 2000
    forecast_mean = pd.Series(np.zeros(n))
    forecast_std = pd.Series(np.full(n, 0.005))  # far too small
    realized = pd.Series(rng.normal(0.0, 0.03, n))  # actual vol much higher
    result = pit_backtest(realized, forecast_mean, forecast_std)
    assert result.reject_null
    assert result.p_value < 0.01


def test_pit_backtest_rejects_length_mismatch():
    with pytest.raises(ValueError):
        pit_backtest(pd.Series([0.01, 0.02]), pd.Series([0.0]), pd.Series([0.02]))


def test_pit_backtest_accepts_custom_cdf_function():
    rng = np.random.default_rng(23)
    n = 400
    forecast_mean = pd.Series(np.zeros(n))
    forecast_std = pd.Series(np.full(n, 0.02))
    realized = pd.Series(rng.normal(0.0, 0.02, n))
    default_result = pit_backtest(realized, forecast_mean, forecast_std)
    custom_result = pit_backtest(
        realized,
        forecast_mean,
        forecast_std,
        cdf_fn=lambda x, loc, scale: stats.norm.cdf(x, loc=loc, scale=scale),
    )
    assert custom_result.ks_statistic == pytest.approx(default_result.ks_statistic)
    assert custom_result.p_value == pytest.approx(default_result.p_value)


def test_pit_backtest_student_t_wrapper_returns_valid_result():
    rng = np.random.default_rng(24)
    forecast_mean = pd.Series(np.zeros(300))
    forecast_std = pd.Series(np.full(300, 0.015))
    realized = pd.Series(rng.normal(0.0, 0.015, 300))
    result = pit_backtest_student_t(realized, forecast_mean, forecast_std, df=5.0)
    assert result.n_obs == 300
    assert ((result.pit_values >= 0) & (result.pit_values <= 1)).all()


def test_pit_backtest_rejects_non_positive_std():
    n = 10
    with pytest.raises(ValueError):
        pit_backtest(pd.Series(np.zeros(n)), pd.Series(np.zeros(n)), pd.Series(np.zeros(n)))
