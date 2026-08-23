"""Unit tests for risk_model.returns."""

import numpy as np
import pandas as pd
import pytest

from risk_model.returns import ReturnSeries, compute_log_returns, descriptive_stats


def test_compute_log_returns_length():
    prices = pd.Series([100.0, 105.0, 102.0, 108.0])
    r = compute_log_returns(prices)
    assert len(r) == len(prices) - 1


def test_compute_log_returns_values():
    prices = pd.Series([100.0, 110.0])
    r = compute_log_returns(prices)
    expected = np.log(110.0 / 100.0)
    assert r.iloc[0] == pytest.approx(expected)


def test_compute_log_returns_rejects_non_positive_prices():
    prices = pd.Series([100.0, -5.0, 102.0])
    with pytest.raises(ValueError):
        compute_log_returns(prices)


def test_descriptive_stats_known_distribution():
    rng = np.random.default_rng(0)
    returns = pd.Series(rng.normal(loc=0.001, scale=0.02, size=5000))
    stats = descriptive_stats(returns)
    assert stats.n_obs == 5000
    assert stats.mean_daily == pytest.approx(0.001, abs=0.002)
    assert stats.std_daily == pytest.approx(0.02, abs=0.002)
    # Normally distributed data should not strongly reject normality.
    assert stats.jarque_bera_pvalue > 0.001


def test_return_series_from_prices():
    prices = pd.Series([100.0, 102.0, 101.0, 105.0])
    rs = ReturnSeries.from_prices(prices)
    assert len(rs.returns) == 3
    assert rs.last_price == pytest.approx(105.0)
    stats = rs.stats()
    assert stats.n_obs == 3
