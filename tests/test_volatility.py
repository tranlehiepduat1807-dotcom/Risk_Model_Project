"""Unit tests for risk_model.volatility."""

import numpy as np
import pandas as pd
import pytest

from risk_model.volatility import EWMAVolatility, GARCH11


@pytest.fixture
def garch_like_returns():
    """Simulate a return series with genuine volatility clustering so
    that GARCH estimation has a non-trivial (alpha, beta) to recover."""
    rng = np.random.default_rng(1)
    n = 2000
    omega, alpha, beta = 0.05, 0.10, 0.85
    sigma2 = np.empty(n)
    r = np.empty(n)
    sigma2[0] = omega / (1 - alpha - beta)
    r[0] = rng.normal(0, np.sqrt(sigma2[0]))
    for t in range(1, n):
        sigma2[t] = omega + alpha * r[t - 1] ** 2 + beta * sigma2[t - 1]
        r[t] = rng.normal(0, np.sqrt(sigma2[t]))
    return pd.Series(r / 100)  # convert to decimal-ish scale


def test_ewma_fit_produces_positive_variance(garch_like_returns):
    model = EWMAVolatility().fit(garch_like_returns)
    assert (model.conditional_variance_ > 0).all()


def test_ewma_forecast_next_is_positive(garch_like_returns):
    model = EWMAVolatility().fit(garch_like_returns)
    forecast = model.forecast_next(garch_like_returns.iloc[-1])
    assert forecast > 0


def test_ewma_requires_fit_before_use():
    model = EWMAVolatility()
    with pytest.raises(RuntimeError):
        model.annualized_volatility()


def test_garch_stationarity_recovered(garch_like_returns):
    model = GARCH11().fit(garch_like_returns)
    assert 0 < model.params_.persistence < 1


def test_garch_forecast_converges_to_long_run(garch_like_returns):
    model = GARCH11().fit(garch_like_returns)
    forecast = model.forecast_volatility(horizon=500, annualized=False)
    long_run_daily_vol = np.sqrt(model.params_.long_run_variance)
    assert forecast[-1] == pytest.approx(long_run_daily_vol, rel=0.05)


def test_garch_var_forecast_is_positive(garch_like_returns):
    model = GARCH11().fit(garch_like_returns)
    var_99 = model.var_forecast(confidence_level=0.99)
    assert var_99 > 0


def test_garch_requires_fit_before_use():
    model = GARCH11()
    with pytest.raises(RuntimeError):
        model.conditional_volatility()
