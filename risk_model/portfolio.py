"""
Portfolio-level Value at Risk: variance-covariance aggregation,
diversification benefit, and risk decomposition.

Every other module in this library operates on a **single asset**. In
practice, a securities firm's proprietary trading book or margin lending
book holds dozens of positions simultaneously, and summing single-asset
VaR figures across positions overstates true portfolio risk because it
ignores the **diversification benefit** -- unless all assets are
perfectly correlated, the portfolio's combined volatility is less than
the sum of its parts.

This module implements the standard closed-form Variance-Covariance
(Delta-Normal) approach to portfolio VaR, plus risk decomposition tools
(Component VaR, Marginal VaR) that answer the practically important
question "which position is contributing the most risk?" -- not
answerable from single-asset VaR figures alone.

References
----------
Jorion, P. (2007). *Value at Risk*, 3rd ed., Ch. 7 ("Portfolio Risk:
Analytical Methods") and Ch. 9 ("Monitoring Risk: Component and
Incremental VaR").
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class PortfolioVaRResult:
    """Result of a variance-covariance portfolio VaR calculation.

    Attributes
    ----------
    confidence_level : float
        Confidence level used.
    portfolio_var : float
        Portfolio VaR as a positive fraction of total portfolio value.
    portfolio_volatility : float
        Portfolio return standard deviation (same period as the input
        covariance matrix, e.g. daily).
    undiversified_var : float
        The naive sum of each asset's standalone VaR, i.e. what VaR
        would be if all assets were perfectly correlated (rho = 1).
        Always ``>= portfolio_var`` unless correlations are exactly 1.
    diversification_benefit : float
        ``undiversified_var - portfolio_var``, in the same units as
        VaR (positive fraction). The risk "saved" by not being
        perfectly correlated.
    component_var : numpy.ndarray
        Per-asset contribution to total portfolio VaR. Sums exactly to
        ``portfolio_var`` (a property of Euler's theorem applied to the
        homogeneous portfolio-variance function).
    marginal_var : numpy.ndarray
        Per-asset sensitivity: the approximate change in portfolio VaR
        for a small increase in that asset's weight, holding other
        weights fixed (in absolute, not percentage, weight terms).
    """

    confidence_level: float
    portfolio_var: float
    portfolio_volatility: float
    undiversified_var: float
    diversification_benefit: float
    component_var: np.ndarray
    marginal_var: np.ndarray


def portfolio_var(
    weights: np.ndarray,
    cov_matrix: np.ndarray,
    confidence_level: float = 0.99,
) -> PortfolioVaRResult:
    """Compute Variance-Covariance portfolio VaR and its decomposition.

    Portfolio variance: ``sigma_p^2 = w' * Sigma * w``, where ``w`` is
    the vector of position weights (or absolute exposures) and
    ``Sigma`` is the return covariance matrix. Portfolio VaR follows the
    same Delta-Normal logic as :func:`risk_model.value_at_risk.var_parametric`
    applied to the aggregated portfolio return.

    **Component VaR** decomposes total portfolio VaR into additive
    per-asset contributions using each asset's correlation with the rest
    of the portfolio:

    ``ComponentVaR_i = w_i * (Sigma @ w)_i / sigma_p * z_alpha``

    These sum exactly to portfolio VaR (Euler's homogeneous function
    theorem), which is what makes Component VaR useful for risk
    budgeting: it tells you not just "how risky is asset i alone" but
    "how much of the portfolio's *actual* risk is asset i responsible
    for, net of its diversification effect."

    **Marginal VaR** is the per-unit-weight sensitivity
    ``MarginalVaR_i = ComponentVaR_i / w_i``, useful for deciding whether
    to marginally increase or decrease a position.

    Parameters
    ----------
    weights : numpy.ndarray, shape (n_assets,)
        Position weights or absolute currency exposures. Signs matter
        (a negative weight represents a short position); the function
        does not require weights to sum to 1.
    cov_matrix : numpy.ndarray, shape (n_assets, n_assets)
        Return covariance matrix, in the same return units and
        frequency as the desired VaR horizon (e.g. daily log-return
        covariance for 1-day VaR).
    confidence_level : float, optional
        Confidence level, e.g. 0.99.

    Returns
    -------
    PortfolioVaRResult

    Raises
    ------
    ValueError
        If shapes are inconsistent or confidence_level is out of range.
    """
    weights = np.asarray(weights, dtype=float)
    cov_matrix = np.asarray(cov_matrix, dtype=float)
    n = len(weights)
    if cov_matrix.shape != (n, n):
        raise ValueError(
            f"cov_matrix shape {cov_matrix.shape} inconsistent with {n} assets."
        )
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")

    z = abs(stats.norm.ppf(1 - confidence_level))

    portfolio_variance = float(weights @ cov_matrix @ weights)
    if portfolio_variance < 0:
        raise ValueError("cov_matrix is not positive semi-definite (negative variance).")
    sigma_p = np.sqrt(portfolio_variance)
    port_var = z * sigma_p

    marginal_contribution = cov_matrix @ weights  # (Sigma @ w)_i
    component_var = np.divide(
        weights * marginal_contribution * z,
        sigma_p,
        out=np.zeros_like(weights),
        where=sigma_p > 0,
    )
    marginal_var = np.divide(
        component_var, weights, out=np.zeros_like(weights), where=weights != 0
    )

    standalone_vol = np.sqrt(np.diag(cov_matrix))
    undiversified_var = float(z * np.sum(np.abs(weights) * standalone_vol))

    return PortfolioVaRResult(
        confidence_level=confidence_level,
        portfolio_var=float(port_var),
        portfolio_volatility=float(sigma_p),
        undiversified_var=undiversified_var,
        diversification_benefit=float(undiversified_var - port_var),
        component_var=component_var,
        marginal_var=marginal_var,
    )


def covariance_from_returns(returns_df: pd.DataFrame) -> np.ndarray:
    """Build a sample covariance matrix from a wide DataFrame of asset
    returns.

    Parameters
    ----------
    returns_df : pandas.DataFrame
        Columns are assets, rows are aligned time periods, values are
        log returns.

    Returns
    -------
    numpy.ndarray
        Sample covariance matrix (ddof=1), shape
        ``(n_assets, n_assets)``, in the same column order as
        ``returns_df``.
    """
    return returns_df.cov(ddof=1).to_numpy()


def correlation_breakdown_stress(
    cov_matrix: np.ndarray, stressed_correlation: float = 0.95
) -> np.ndarray:
    """Stress a covariance matrix by forcing all pairwise correlations
    toward a single high value, simulating a market panic.

    A well-documented empirical regularity: cross-asset correlations
    that are moderate in calm markets tend to spike toward 1.0 during
    systemic crises ("correlation breakdown" or "correlation go-to-one"),
    eliminating diversification benefit exactly when it is needed most.
    This function rebuilds the covariance matrix with each asset's
    original variance preserved but all pairwise correlations replaced
    by ``stressed_correlation``, so :func:`portfolio_var` can be re-run
    under the stressed matrix to see how much diversification benefit
    would be lost.

    Parameters
    ----------
    cov_matrix : numpy.ndarray, shape (n_assets, n_assets)
        Original (calm-market) covariance matrix.
    stressed_correlation : float, optional
        The pairwise correlation to impose during the stress scenario.
        Default 0.95 (near-total breakdown, a standard stress
        assumption; use 1.0 for the theoretical worst case).

    Returns
    -------
    numpy.ndarray
        Stressed covariance matrix, same shape as input, with original
        variances on the diagonal preserved.
    """
    if not -1.0 <= stressed_correlation <= 1.0:
        raise ValueError("stressed_correlation must be in [-1, 1].")
    std = np.sqrt(np.diag(cov_matrix))
    n = len(std)
    stressed_corr = np.full((n, n), stressed_correlation)
    np.fill_diagonal(stressed_corr, 1.0)
    return stressed_corr * np.outer(std, std)
