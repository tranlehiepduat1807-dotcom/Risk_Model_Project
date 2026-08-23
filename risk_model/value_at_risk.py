"""
Value at Risk (VaR) and Expected Shortfall (ES) estimation.

Implements the three VaR methodologies covered in the GARP FRM and CFA
curricula and used across global risk desks:

1. **Parametric (Variance-Covariance / Delta-Normal)** -- assumes returns
   are normally distributed.
2. **Historical Simulation** -- non-parametric, uses the empirical
   distribution of realized returns directly.
3. **Monte Carlo Simulation** -- simulates a large number of return paths
   from a fitted distribution.

All VaR and ES figures are returned as **positive numbers representing a
loss magnitude** (i.e. a VaR of 0.05 means a potential loss of 5% of
position value), consistent with common industry convention.

References
----------
Jorion, P. (2007). *Value at Risk*, 3rd ed., Ch. 5, 9, 12.
Basel Committee on Banking Supervision. *Minimum Capital Requirements for
Market Risk* (FRTB), 2019 -- Expected Shortfall replaces VaR as the primary
regulatory risk metric under the internal models approach.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

#: Time horizons commonly required by regulators (Basel: minimum 10-day
#: capital horizon, scaled from 1-day VaR via the square-root-of-time rule).
DEFAULT_CONFIDENCE_LEVELS = (0.95, 0.99)


def var_parametric(returns: pd.Series, confidence_level: float = 0.99) -> float:
    """Compute VaR under the Variance-Covariance (Delta-Normal) method.

    Assumes returns are i.i.d. and normally distributed:
    ``VaR = -(mu + z_alpha * sigma)``, where ``z_alpha`` is the
    ``(1 - confidence_level)`` quantile of the standard normal
    distribution.

    Parameters
    ----------
    returns : pandas.Series
        Historical log return series used to estimate ``mu`` and ``sigma``.
    confidence_level : float, optional
        Confidence level, e.g. 0.99 for 99% VaR. Must be in (0, 1).

    Returns
    -------
    float
        VaR as a positive fraction of position value (e.g. 0.05 = 5% loss).

    Notes
    -----
    This method is analytically simple and fast but tends to
    **underestimate tail risk** for return series with excess kurtosis
    ("fat tails"), which is the norm for daily equity returns. Compare
    against :func:`var_historical` before relying on this method alone.
    """
    _validate_confidence_level(confidence_level)
    mu = returns.mean()
    sigma = returns.std(ddof=1)
    z = stats.norm.ppf(1 - confidence_level)
    return float(-(mu + z * sigma))


@dataclass(frozen=True)
class StudentTVaRResult:
    """Student-t VaR result with a reliability flag.

    When the fitted degrees of freedom are too low, the fitted t-distribution
    can become numerically unstable and materially overstate tail risk. The
    ``reliable`` flag and warning text allow callers to treat such output as a
    diagnostic result rather than silently relying on it.
    """

    var: float
    nu: float
    reliable: bool
    warning: str | None = None


def var_student_t(
    returns: pd.Series,
    confidence_level: float = 0.99,
    *,
    min_nu: float = 2.5,
    fallback: str = "cornish_fisher",
) -> float | StudentTVaRResult:
    """Compute VaR under a fitted Student's t distribution.

    Addresses the main weakness of :func:`var_parametric`: daily equity
    returns typically exhibit **excess kurtosis** (fat tails) -- formally
    testable via a Jarque-Bera normality test (see
    :func:`risk_model.returns.descriptive_stats`). The Student's t
    distribution has heavier tails than the Normal (controlled by its
    degrees-of-freedom parameter, ``nu``) and is the standard fat-tailed
    alternative used in the GARP FRM curriculum when normality is
    rejected.

    The degrees of freedom are estimated by MLE via
    ``scipy.stats.t.fit``, then the distribution is rescaled so its
    variance matches the sample variance before extracting the VaR
    quantile (a standard convention, since the raw Student-t scale
    parameter does not equal the standard deviation).

    Parameters
    ----------
    returns : pandas.Series
        Historical log return series.
    confidence_level : float, optional
        Confidence level, e.g. 0.99.
    min_nu : float, optional
        Reliability floor for the fitted Student-t degrees-of-freedom.
        Values below this threshold are treated as numerically unstable and
        may overstate tail risk materially when a single extreme event is
        present in the estimation window.
    fallback : str, optional
        Fallback VaR method used when the fitted ``nu`` falls below
        ``min_nu``. Supported values are ``"cornish_fisher"``
        (default), ``"historical"``, and ``"parametric"``.

    Returns
    -------
    float | StudentTVaRResult
        VaR as a positive fraction of position value, or a
        :class:`StudentTVaRResult` when the fitted distribution is deemed
        unstable due to very low ``nu``.

    Notes
    -----
    If the fitted degrees of freedom ``nu`` come out very large (e.g.
    > 30), the Student-t distribution is numerically close to Normal,
    and this method will produce results similar to
    :func:`var_parametric` -- that is itself informative evidence about
    the shape of the return distribution.
    """
    _validate_confidence_level(confidence_level)
    nu, loc, scale = stats.t.fit(returns)
    sample_std = returns.std(ddof=1)
    t_std = scale * np.sqrt(nu / (nu - 2)) if nu > 2 else scale
    adj_scale = scale * (sample_std / t_std) if t_std > 0 else scale
    quantile = stats.t.ppf(1 - confidence_level, df=nu, loc=returns.mean(), scale=adj_scale)
    var_est = float(-quantile)

    if nu < min_nu:
        fallback_method = (fallback or "cornish_fisher").lower()
        if fallback_method == "cornish_fisher":
            fallback_var = var_cornish_fisher(returns, confidence_level)
        elif fallback_method == "historical":
            fallback_var = var_historical(returns, confidence_level)
        elif fallback_method == "parametric":
            fallback_var = var_parametric(returns, confidence_level)
        else:
            raise ValueError(
                "Unsupported fallback method for var_student_t: "
                f"{fallback!r}. Supported values are 'cornish_fisher', 'historical', and 'parametric'."
            )
        fallback_var = max(float(fallback_var), 1e-12)
        warning = (
            f"Estimated degrees of freedom (nu={nu:.2f}) is below the reliability threshold "
            f"of {min_nu:.2f} — the fitted distribution may be numerically unstable and "
            "overstate tail risk. Consider a longer estimation window or a robust/trimmed fit."
        )
        return StudentTVaRResult(var=float(fallback_var), nu=float(nu), reliable=False, warning=warning)

    return var_est


def var_cornish_fisher(returns: pd.Series, confidence_level: float = 0.99) -> float:
    """Compute VaR via the Cornish-Fisher expansion.

    Adjusts the standard normal quantile ``z_alpha`` for the sample's
    skewness and excess kurtosis, producing a modified quantile
    ``z_CF`` that better reflects a fat-tailed / skewed return
    distribution without requiring a full distributional fit:

    ``z_CF = z + (S/6)(z^2 - 1) + (K/24)(z^3 - 3z) - (S^2/36)(2z^3 - 5z)``

    where ``S`` is skewness, ``K`` is excess kurtosis, and ``z`` is the
    standard normal quantile at ``1 - confidence_level``. VaR is then
    ``-(mu + z_CF * sigma)``, analogous to :func:`var_parametric` but
    with the higher-moment correction applied to the quantile itself.

    This is the standard technique referenced in the GARP FRM curriculum
    for adjusting parametric VaR under non-normality without switching
    to a full alternative distribution.

    Parameters
    ----------
    returns : pandas.Series
        Historical log return series.
    confidence_level : float, optional
        Confidence level, e.g. 0.99.

    Returns
    -------
    float
        VaR as a positive fraction of position value.
    """
    _validate_confidence_level(confidence_level)
    mu = returns.mean()
    sigma = returns.std(ddof=1)
    s = stats.skew(returns)
    k = stats.kurtosis(returns)  # excess kurtosis
    z = stats.norm.ppf(1 - confidence_level)

    z_cf = (
        z
        + (s / 6) * (z**2 - 1)
        + (k / 24) * (z**3 - 3 * z)
        - (s**2 / 36) * (2 * z**3 - 5 * z)
    )
    return float(-(mu + z_cf * sigma))


def var_historical(returns: pd.Series, confidence_level: float = 0.99) -> float:
    """Compute VaR via Historical Simulation.

    Uses the empirical quantile of realized returns directly, without
    assuming any parametric distribution. This makes it robust to fat
    tails and skewness, at the cost of requiring a sufficiently long and
    representative history.

    Parameters
    ----------
    returns : pandas.Series
        Historical log return series.
    confidence_level : float, optional
        Confidence level, e.g. 0.99 for 99% VaR.

    Returns
    -------
    float
        VaR as a positive fraction of position value.
    """
    _validate_confidence_level(confidence_level)
    quantile = np.percentile(returns, (1 - confidence_level) * 100)
    return float(-quantile)


def var_monte_carlo(
    returns: pd.Series,
    confidence_level: float = 0.99,
    n_simulations: int = 100_000,
    random_state: int | None = 42,
) -> float:
    """Compute VaR via Monte Carlo simulation.

    Fits a normal distribution to the historical returns and simulates
    ``n_simulations`` synthetic return paths, then takes the empirical
    quantile of the simulated distribution. For a normal fit this
    converges to :func:`var_parametric` as ``n_simulations -> infinity``;
    the simulation-based approach becomes valuable once extended to
    richer distributions (e.g. Student-t, or full portfolio revaluation
    with non-linear instruments such as options).

    Parameters
    ----------
    returns : pandas.Series
        Historical log return series used to fit the simulation
        distribution.
    confidence_level : float, optional
        Confidence level, e.g. 0.99 for 99% VaR.
    n_simulations : int, optional
        Number of Monte Carlo paths. Default 100,000.
    random_state : int or None, optional
        Seed for reproducibility. Default 42.

    Returns
    -------
    float
        VaR as a positive fraction of position value.
    """
    _validate_confidence_level(confidence_level)
    mu = returns.mean()
    sigma = returns.std(ddof=1)
    rng = np.random.default_rng(random_state)
    simulated = rng.normal(mu, sigma, n_simulations)
    quantile = np.percentile(simulated, (1 - confidence_level) * 100)
    return float(-quantile)


def expected_shortfall_historical(returns: pd.Series, confidence_level: float = 0.99) -> float:
    """Compute Expected Shortfall (ES / CVaR) via Historical Simulation.

    ES is the average loss **conditional on** the loss exceeding the VaR
    threshold, i.e. ``ES = -E[r | r <= -VaR]``. Unlike VaR, ES is a
    coherent risk measure (sub-additive) and captures the severity of
    tail losses, not just their probability. Under the Basel FRTB
    framework, ES at the 97.5% confidence level has replaced VaR as the
    primary metric for regulatory market-risk capital.

    Parameters
    ----------
    returns : pandas.Series
        Historical log return series.
    confidence_level : float, optional
        Confidence level, e.g. 0.99 for 99% ES.

    Returns
    -------
    float
        Expected Shortfall as a positive fraction of position value.
        Always ``>= VaR`` at the same confidence level.
    """
    _validate_confidence_level(confidence_level)
    threshold = np.percentile(returns, (1 - confidence_level) * 100)
    tail_losses = returns[returns <= threshold]
    if tail_losses.empty:
        # Degenerate case: fall back to the single worst observation.
        return float(-returns.min())
    return float(-tail_losses.mean())


@dataclass(frozen=True)
class VaRReport:
    """Summary of VaR/ES estimates across methods for a single confidence
    level.

    Attributes
    ----------
    confidence_level : float
        Confidence level used (e.g. 0.99).
    parametric : float
        Variance-Covariance VaR.
    historical : float
        Historical Simulation VaR.
    monte_carlo : float
        Monte Carlo VaR.
    expected_shortfall : float
        Historical Expected Shortfall (CVaR).
    """

    confidence_level: float
    parametric: float
    historical: float
    monte_carlo: float
    expected_shortfall: float

    def to_currency(self, position_value: float) -> dict[str, float]:
        """Convert fractional VaR/ES figures into currency loss amounts.

        Parameters
        ----------
        position_value : float
            Current market value of the position (e.g. last close price
            times number of shares).

        Returns
        -------
        dict
            Mapping of method name to absolute currency loss.
        """
        return {
            "parametric": self.parametric * position_value,
            "historical": self.historical * position_value,
            "monte_carlo": self.monte_carlo * position_value,
            "expected_shortfall": self.expected_shortfall * position_value,
        }


def summarize_var(
    returns: pd.Series,
    confidence_level: float = 0.99,
    n_simulations: int = 100_000,
    random_state: int | None = 42,
) -> VaRReport:
    """Compute all three VaR methods plus Expected Shortfall in one call.

    Parameters
    ----------
    returns : pandas.Series
        Historical log return series.
    confidence_level : float, optional
        Confidence level, e.g. 0.99 for 99%.
    n_simulations : int, optional
        Monte Carlo path count.
    random_state : int or None, optional
        Monte Carlo random seed.

    Returns
    -------
    VaRReport
    """
    return VaRReport(
        confidence_level=confidence_level,
        parametric=var_parametric(returns, confidence_level),
        historical=var_historical(returns, confidence_level),
        monte_carlo=var_monte_carlo(returns, confidence_level, n_simulations, random_state),
        expected_shortfall=expected_shortfall_historical(returns, confidence_level),
    )


def scale_var_horizon(var_1day: float, horizon_days: int) -> float:
    """Scale a 1-day VaR to a longer horizon via the square-root-of-time rule.

    ``VaR_h = VaR_1 * sqrt(h)``

    This is the standard Basel approximation for scaling VaR from a 1-day
    base horizon to the regulatory 10-day capital horizon.

    .. warning::
        This rule is only exact when returns are i.i.d. and normally
        distributed (no autocorrelation, no volatility clustering). For
        series with significant GARCH persistence (``alpha + beta`` close
        to 1 -- see :mod:`risk_model.volatility`), the square-root rule can
        materially misstate multi-day risk, because shocks do not decay
        or aggregate the way i.i.d. theory assumes. The FRTB (Fundamental
        Review of the Trading Book) standard therefore requires banks to
        compute the 10-day horizon **directly** from overlapping 10-day
        returns (see :func:`var_historical_multiday`) or via a full
        Monte Carlo / GARCH-simulated price trajectory, rather than
        scaling the 1-day figure. Use this function only as a fast
        approximation, and cross-check it against
        :func:`var_historical_multiday` before relying on it for capital
        calculations.

    Parameters
    ----------
    var_1day : float
        1-day VaR (as a positive fraction).
    horizon_days : int
        Target horizon in trading days (e.g. 10).

    Returns
    -------
    float
        Scaled VaR for the target horizon.
    """
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive.")
    return float(var_1day * np.sqrt(horizon_days))


def var_historical_multiday(
    returns: pd.Series, horizon_days: int = 10, confidence_level: float = 0.99
) -> float:
    """Compute multi-day VaR directly from overlapping multi-day returns.

    Rather than scaling a 1-day VaR by ``sqrt(h)`` (which assumes i.i.d.
    normal returns), this builds the empirical distribution of actual
    ``horizon_days``-day cumulative log returns observed in history
    (overlapping windows, e.g. day 1-10, day 2-11, day 3-12, ...) and
    takes its empirical quantile directly. This correctly reflects
    autocorrelation and volatility clustering in the data, consistent
    with the FRTB requirement to compute the regulatory 10-day VaR from
    genuine multi-day P&L observations rather than a scaled 1-day figure.

    Parameters
    ----------
    returns : pandas.Series
        Daily log return series.
    horizon_days : int, optional
        Horizon in trading days. Default 10 (the standard Basel capital
        horizon).
    confidence_level : float, optional
        Confidence level, e.g. 0.99.

    Returns
    -------
    float
        VaR as a positive fraction of position value, for the full
        ``horizon_days``-day horizon.

    Notes
    -----
    Overlapping windows are not independent observations of each other,
    so the resulting quantile estimate has a smaller effective sample
    size than its raw count suggests, and can understate estimation
    uncertainty for short histories. At least 2-3 years of daily data is
    recommended before relying on this method for a 10-day horizon.
    """
    _validate_confidence_level(confidence_level)
    if horizon_days <= 0:
        raise ValueError("horizon_days must be positive.")
    # Cumulative log return over each rolling horizon-day window.
    cum_returns = returns.rolling(horizon_days).sum().dropna()
    if cum_returns.empty:
        raise ValueError(
            f"Not enough observations ({len(returns)}) for a {horizon_days}-day horizon."
        )
    quantile = np.percentile(cum_returns, (1 - confidence_level) * 100)
    return float(-quantile)


def liquidity_adjusted_var(
    var_market: float,
    price: float,
    position_shares: float,
    avg_daily_volume: float,
    bid_ask_spread_pct: float | None = None,
    impact_coefficient: float = 0.1,
) -> dict[str, float]:
    """Compute Liquidity-Adjusted VaR (LVaR).

    Standard VaR implicitly assumes a position can be liquidated
    instantly at the last traded price. In practice, liquidating a
    position that is large relative to the stock's average trading
    volume moves the price against the seller (market impact), and even
    small trades cross a bid-ask spread. LVaR adds these costs on top of
    market-risk VaR:

    ``LVaR = VaR_market + 0.5 * Price * Spread + Price_Impact_Penalty``

    Parameters
    ----------
    var_market : float
        Market-risk VaR as a positive fraction (from
        :func:`var_historical`, :func:`var_parametric`, etc.).
    price : float
        Current price per share.
    position_shares : float
        Number of shares held.
    avg_daily_volume : float
        Average daily trading volume (ADTV, in shares) -- used as the
        liquidity-depth proxy for the market impact term.
    bid_ask_spread_pct : float or None, optional
        Bid-ask spread as a fraction of price (e.g. 0.005 for 0.5%). If
        None, the spread cost term is omitted (set to 0) -- **this
        library's data loader does not capture intraday bid-ask quotes**,
        so this parameter must be supplied externally (e.g. from an
        order-book snapshot) if a precise spread cost is required.
    impact_coefficient : float, optional
        Sensitivity of the price-impact penalty to
        ``position_shares / avg_daily_volume``. Default 0.1 is an
        illustrative "square-root market impact model" coefficient
        (``impact = coefficient * sqrt(position / ADTV)``), a common
        simplified form used in execution-cost literature; it should be
        calibrated against realized execution data before production
        use, not treated as a universal constant.

    Returns
    -------
    dict
        ``{"market_var_pct": ..., "spread_cost_pct": ...,
        "impact_cost_pct": ..., "lvar_pct": ..., "lvar_currency": ...}``

    Notes
    -----
    This is a simplified, illustrative LVaR formulation intended to make
    the *existence* of liquidity risk visible in the model output. A
    production implementation for a Vietnamese brokerage should
    calibrate the impact coefficient against actual order-book depth and
    historical execution slippage, and should account for HOSE's daily
    price-band limits (+/-7%) and the possibility of one-sided
    (no-buyer) markets during crisis liquidations, which this simplified
    square-root model does not capture.
    """
    if price <= 0 or position_shares < 0 or avg_daily_volume <= 0:
        raise ValueError("price and avg_daily_volume must be positive; position_shares >= 0.")

    spread_cost_pct = 0.5 * (bid_ask_spread_pct or 0.0)
    participation = position_shares / avg_daily_volume
    impact_cost_pct = impact_coefficient * np.sqrt(max(participation, 0.0))

    lvar_pct = var_market + spread_cost_pct + impact_cost_pct
    position_value = price * position_shares
    return {
        "market_var_pct": float(var_market),
        "spread_cost_pct": float(spread_cost_pct),
        "impact_cost_pct": float(impact_cost_pct),
        "lvar_pct": float(lvar_pct),
        "lvar_currency": float(lvar_pct * position_value),
    }


def _validate_confidence_level(confidence_level: float) -> None:
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level}.")
