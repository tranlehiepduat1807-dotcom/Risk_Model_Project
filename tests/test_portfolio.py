"""Unit tests for risk_model.portfolio."""

import numpy as np
import pandas as pd
import pytest

from risk_model.portfolio import (
    correlation_breakdown_stress,
    covariance_from_returns,
    portfolio_var,
)


@pytest.fixture
def two_asset_setup():
    # Two assets, equal individual variance, correlation 0.3.
    std = np.array([0.02, 0.02])
    corr = np.array([[1.0, 0.3], [0.3, 1.0]])
    cov = corr * np.outer(std, std)
    weights = np.array([0.5, 0.5])
    return weights, cov


def test_portfolio_var_less_than_undiversified(two_asset_setup):
    weights, cov = two_asset_setup
    result = portfolio_var(weights, cov, confidence_level=0.99)
    assert result.portfolio_var < result.undiversified_var
    assert result.diversification_benefit > 0


def test_portfolio_var_equals_undiversified_at_perfect_correlation():
    std = np.array([0.02, 0.03])
    corr = np.array([[1.0, 1.0], [1.0, 1.0]])
    cov = corr * np.outer(std, std)
    weights = np.array([0.6, 0.4])
    result = portfolio_var(weights, cov, confidence_level=0.99)
    assert result.portfolio_var == pytest.approx(result.undiversified_var, rel=1e-6)
    assert result.diversification_benefit == pytest.approx(0.0, abs=1e-8)


def test_component_var_sums_to_portfolio_var(two_asset_setup):
    weights, cov = two_asset_setup
    result = portfolio_var(weights, cov, confidence_level=0.99)
    assert result.component_var.sum() == pytest.approx(result.portfolio_var, rel=1e-6)


def test_portfolio_var_rejects_shape_mismatch():
    weights = np.array([0.5, 0.5, 0.0])
    cov = np.eye(2)
    with pytest.raises(ValueError):
        portfolio_var(weights, cov)


def test_covariance_from_returns_matches_pandas():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(0, 0.02, (500, 3)), columns=["A", "B", "C"])
    cov = covariance_from_returns(df)
    np.testing.assert_allclose(cov, df.cov(ddof=1).to_numpy())


def test_correlation_breakdown_preserves_variance():
    std = np.array([0.02, 0.03, 0.015])
    corr = np.array([[1.0, 0.2, 0.1], [0.2, 1.0, 0.4], [0.1, 0.4, 1.0]])
    cov = corr * np.outer(std, std)
    stressed = correlation_breakdown_stress(cov, stressed_correlation=0.95)
    np.testing.assert_allclose(np.diag(stressed), np.diag(cov), rtol=1e-6)
    off_diag = stressed[0, 1] / (std[0] * std[1])
    assert off_diag == pytest.approx(0.95)


def test_correlation_breakdown_reduces_diversification_benefit():
    std = np.array([0.02, 0.02])
    weights = np.array([0.5, 0.5])
    calm_cov = np.array([[0.3, 0.05], [0.05, 0.3]]) * np.outer(std, std) / 0.3
    calm_result = portfolio_var(weights, calm_cov)
    stressed_cov = correlation_breakdown_stress(calm_cov, stressed_correlation=0.95)
    stressed_result = portfolio_var(weights, stressed_cov)
    assert stressed_result.diversification_benefit < calm_result.diversification_benefit
