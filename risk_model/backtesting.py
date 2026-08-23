"""
VaR model backtesting.

Implements the standard tools used by regulators and internal model
validation teams to judge whether a VaR model is well-calibrated:

1. **Rolling backtest** -- re-estimate VaR each day on a trailing window
   and compare against the next realized return, counting "exceptions"
   (days where the realized loss exceeds the VaR forecast).
2. **Kupiec Proportion-of-Failures (POF) test** -- a likelihood-ratio test
   of whether the observed exception rate is statistically consistent
   with the model's stated confidence level.
3. **Christoffersen tests** -- independence and conditional coverage,
   checking whether exceptions cluster in time rather than occurring
   randomly.
4. **PIT / Kolmogorov-Smirnov distributional backtest** -- as IOSCO
   (1999) notes, a 99%-confidence exception count gives supervisors "only
   a small number of exceptions from which to draw diagnostic
   inferences." Every VaR method implicitly produces a full forecast
   P&L distribution, not just its 99th percentile, and that whole
   distribution can be used to "increase greatly the power of the test."
   This module implements that recommendation via the Probability
   Integral Transform.
5. **Basel Traffic Light** -- the supervisory classification (Green /
   Yellow / Red) based on the number of exceptions in a trailing 250-day
   window, which determines the regulatory capital multiplier applied to
   a bank's/broker's internal VaR model (see
   :mod:`risk_model.regulatory_capital` for the multiplier lookup and
   full capital calculation).

References
----------
Basel Committee on Banking Supervision. *Supervisory Framework for the Use
of Backtesting in Conjunction with the Internal Models Approach to Market
Risk Capital Requirements*, 1996.
Kupiec, P. (1995). "Techniques for Verifying the Accuracy of Risk
Measurement Models." *Journal of Derivatives*, 3(2), 73-84.
Christoffersen, P.F. (1998). "Evaluating Interval Forecasts."
*International Economic Review*, 39(4), 841-862.
IOSCO Technical Committee. *Recognising a Firm's Internal Market Risk
Model for the Purposes of Calculating Required Regulatory Capital:
Guidance to Supervisors*, May 1999, p.18 (Appendix 1: "all VaR methods
produce as a by-product...an estimate of the entire P&L distribution.
The whole distribution may be used in backtesting, to increase greatly
the power of the test.").
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class BacktestResult:
    """Result of a rolling VaR backtest.

    Attributes
    ----------
    dates : pandas.Series
        Dates of each out-of-sample forecast.
    var_forecast : pandas.Series
        VaR forecast (positive loss fraction) for each date.
    realized_return : pandas.Series
        Actual realized log return on each date.
    exceptions : pandas.Series
        Boolean series, ``True`` where the realized loss exceeded the VaR
        forecast (i.e. ``-realized_return > var_forecast``).
    confidence_level : float
        Confidence level the VaR forecasts were computed at.
    """

    dates: pd.Series
    var_forecast: pd.Series
    realized_return: pd.Series
    exceptions: pd.Series
    confidence_level: float

    @property
    def n_obs(self) -> int:
        """Total number of out-of-sample forecast days."""
        return len(self.exceptions)

    @property
    def n_exceptions(self) -> int:
        """Total number of exceptions observed."""
        return int(self.exceptions.sum())

    @property
    def exception_rate(self) -> float:
        """Observed exception rate (n_exceptions / n_obs)."""
        return self.n_exceptions / self.n_obs if self.n_obs else float("nan")

    @property
    def expected_rate(self) -> float:
        """Theoretical exception rate implied by the confidence level."""
        return 1 - self.confidence_level

    def as_frame(self) -> pd.DataFrame:
        """Return the backtest as a tidy DataFrame."""
        return pd.DataFrame(
            {
                "date": self.dates.values,
                "var_forecast": self.var_forecast.values,
                "realized_return": self.realized_return.values,
                "exception": self.exceptions.values,
            }
        )


def rolling_var_backtest(
    returns: pd.Series,
    dates: pd.Series,
    var_fn,
    window: int = 250,
    confidence_level: float = 0.99,
) -> BacktestResult:
    """Run a rolling out-of-sample VaR backtest.

    At each time ``t >= window``, estimates VaR using the trailing
    ``window`` returns (i.e. ``returns[t-window:t]``, strictly excluding
    the realized return at ``t``) and compares the forecast against the
    return actually realized at ``t``. This avoids look-ahead bias.

    Parameters
    ----------
    returns : pandas.Series
        Full log return series, ordered ascending in time, 0-indexed.
    dates : pandas.Series
        Dates aligned 1:1 with ``returns``.
    var_fn : callable
        A function ``var_fn(window_returns, confidence_level) -> float``
        such as :func:`risk_model.value_at_risk.var_historical`.
    window : int, optional
        Trailing estimation window length in trading days. Basel requires
        a minimum of 1 year (~250 days) of data for internal VaR models.
    confidence_level : float, optional
        Confidence level to backtest, e.g. 0.99.

    Returns
    -------
    BacktestResult

    Raises
    ------
    ValueError
        If ``returns`` has fewer than ``window + 1`` observations.
    """
    returns = returns.reset_index(drop=True)
    dates = dates.reset_index(drop=True)
    if len(returns) <= window:
        raise ValueError(
            f"Need more than {window} observations to backtest, got {len(returns)}."
        )

    var_forecasts, actuals, out_dates = [], [], []
    for t in range(window, len(returns)):
        est_window = returns.iloc[t - window : t]
        var_forecasts.append(var_fn(est_window, confidence_level))
        actuals.append(returns.iloc[t])
        out_dates.append(dates.iloc[t])

    var_forecast = pd.Series(var_forecasts, name="var_forecast")
    realized_return = pd.Series(actuals, name="realized_return")
    exceptions = (-realized_return > var_forecast).rename("exception")

    return BacktestResult(
        dates=pd.Series(out_dates, name="date"),
        var_forecast=var_forecast,
        realized_return=realized_return,
        exceptions=exceptions,
        confidence_level=confidence_level,
    )


@dataclass(frozen=True)
class KupiecTestResult:
    """Result of the Kupiec Proportion-of-Failures (POF) test.

    Attributes
    ----------
    likelihood_ratio : float
        The LR test statistic, asymptotically chi-squared with 1 degree
        of freedom under the null hypothesis.
    p_value : float
        p-value of the test. A p-value below the chosen significance
        threshold (conventionally 0.05) rejects the null hypothesis that
        the model's exception rate matches its stated confidence level.
    reject_null : bool
        Convenience flag: ``True`` if ``p_value < significance_level``.
    """

    likelihood_ratio: float
    p_value: float
    reject_null: bool


def kupiec_pof_test(backtest: BacktestResult, significance_level: float = 0.05) -> KupiecTestResult:
    """Run the Kupiec (1995) Proportion-of-Failures likelihood-ratio test.

    Tests ``H0: observed exception rate == 1 - confidence_level`` against
    ``H1: observed exception rate != 1 - confidence_level``, using the
    likelihood ratio

    ``LR_POF = -2 * ln[ (1-p)^(n-x) * p^x / ((1 - x/n)^(n-x) * (x/n)^x) ]``

    where ``p`` is the theoretical failure rate, ``n`` is the number of
    observations, and ``x`` is the number of exceptions. Under H0,
    ``LR_POF ~ chi-squared(1)``.

    Parameters
    ----------
    backtest : BacktestResult
        Output of :func:`rolling_var_backtest`.
    significance_level : float, optional
        Significance threshold for the ``reject_null`` decision. Default
        0.05 (standard 5% significance).

    Returns
    -------
    KupiecTestResult
    """
    n = backtest.n_obs
    x = backtest.n_exceptions
    p = backtest.expected_rate

    if x == 0:
        lr = -2 * n * np.log(1 - p)
    elif x == n:
        lr = -2 * n * np.log(p)
    else:
        obs_rate = x / n
        log_l_null = (n - x) * np.log(1 - p) + x * np.log(p)
        log_l_alt = (n - x) * np.log(1 - obs_rate) + x * np.log(obs_rate)
        lr = -2 * (log_l_null - log_l_alt)

    p_value = float(1 - stats.chi2.cdf(lr, df=1))
    return KupiecTestResult(
        likelihood_ratio=float(lr),
        p_value=p_value,
        reject_null=p_value < significance_level,
    )


@dataclass(frozen=True)
class ChristoffersenTestResult:
    """Result of the Christoffersen (1998) Conditional Coverage test.

    Attributes
    ----------
    lr_independence : float
        The likelihood-ratio statistic for the independence sub-test
        (``LR_ind``), asymptotically chi-squared with 1 degree of
        freedom under the null of independence.
    p_value_independence : float
        p-value for the independence sub-test. A small p-value rejects
        independence, i.e. exceptions are clustering rather than
        occurring randomly.
    lr_conditional_coverage : float
        The combined statistic ``LR_cc = LR_uc + LR_ind``, asymptotically
        chi-squared with 2 degrees of freedom under the joint null of
        correct coverage *and* independence.
    p_value_conditional_coverage : float
        p-value for the combined conditional-coverage test.
    reject_independence : bool
        ``True`` if ``p_value_independence`` falls below the
        significance threshold.
    reject_conditional_coverage : bool
        ``True`` if ``p_value_conditional_coverage`` falls below the
        significance threshold.
    """

    lr_independence: float
    p_value_independence: float
    lr_conditional_coverage: float
    p_value_conditional_coverage: float
    reject_independence: bool
    reject_conditional_coverage: bool


def christoffersen_independence_test(
    backtest: BacktestResult, significance_level: float = 0.05
) -> tuple[float, float]:
    """Christoffersen (1998) test of independence among VaR exceptions.

    The Kupiec POF test (:func:`kupiec_pof_test`) only checks whether the
    *total* exception count matches the theoretical rate
    ("unconditional coverage") -- it is blind to *when* those exceptions
    occur. A model with 17 exceptions spread evenly across 5 years is
    healthy; a model with the same 17 exceptions clustered inside a
    3-week crisis indicates the model fails to adapt exactly when it
    matters most (a firm can be insolvent before the model is corrected).
    This test detects that failure mode by modeling the exception
    indicator series as a two-state (0/1) first-order Markov chain and
    testing whether the transition probabilities depend on the previous
    day's state.

    Under independence, ``P(exception today | exception yesterday)``
    should equal ``P(exception today | no exception yesterday)``. The
    test statistic is:

    ``LR_ind = -2 * ln[ L(pi_hat) / L(pi_01_hat, pi_11_hat) ]``

    where ``pi_hat`` is the unconditional exception probability and
    ``pi_01_hat``, ``pi_11_hat`` are the Markov transition probabilities
    estimated from the observed 0->1 and 1->1 transition counts.

    Parameters
    ----------
    backtest : BacktestResult
        Output of :func:`rolling_var_backtest`.
    significance_level : float, optional
        Unused directly here (kept for interface symmetry with
        :func:`kupiec_pof_test`); significance is applied by the caller,
        e.g. via :func:`conditional_coverage_test`.

    Returns
    -------
    tuple[float, float]
        ``(lr_independence, p_value)``.

    References
    ----------
    Christoffersen, P.F. (1998). "Evaluating Interval Forecasts."
    *International Economic Review*, 39(4), 841-862.
    """
    exc = backtest.exceptions.astype(int).to_numpy()
    n = len(exc)

    # Count Markov-chain transitions: n_ij = count of state i -> state j.
    n00 = n01 = n10 = n11 = 0
    for t in range(1, n):
        prev, curr = exc[t - 1], exc[t]
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        else:
            n11 += 1

    pi01 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    pi_hat = (n01 + n11) / (n00 + n01 + n10 + n11) if n > 1 else 0.0

    def _log_lik(p01: float, p11: float) -> float:
        ll = 0.0
        if n00 > 0:
            ll += n00 * np.log(max(1 - p01, 1e-12))
        if n01 > 0:
            ll += n01 * np.log(max(p01, 1e-12))
        if n10 > 0:
            ll += n10 * np.log(max(1 - p11, 1e-12))
        if n11 > 0:
            ll += n11 * np.log(max(p11, 1e-12))
        return ll

    log_l_restricted = _log_lik(pi_hat, pi_hat)  # H0: transitions equal (independence)
    log_l_unrestricted = _log_lik(pi01, pi11)  # H1: transitions differ (clustering)

    lr_ind = -2 * (log_l_restricted - log_l_unrestricted)
    lr_ind = max(lr_ind, 0.0)  # guard tiny negative values from floating-point noise
    p_value = float(1 - stats.chi2.cdf(lr_ind, df=1))
    return float(lr_ind), p_value


def conditional_coverage_test(
    backtest: BacktestResult, significance_level: float = 0.05
) -> ChristoffersenTestResult:
    """Christoffersen (1998) Conditional Coverage test: LR_cc = LR_uc + LR_ind.

    Combines :func:`kupiec_pof_test` (unconditional coverage -- is the
    exception *rate* correct?) with
    :func:`christoffersen_independence_test` (are exceptions
    *independent* over time?) into the full conditional-coverage test
    required by the GARP FRM curriculum and referenced in Basel
    backtesting guidance as the more complete diagnostic. A model can
    pass Kupiec (correct average rate) while still failing conditional
    coverage (exceptions clustered in crises) -- only the combined test
    catches both failure modes.

    Parameters
    ----------
    backtest : BacktestResult
        Output of :func:`rolling_var_backtest`.
    significance_level : float, optional
        Significance threshold for the reject-decision flags. Default
        0.05.

    Returns
    -------
    ChristoffersenTestResult
    """
    kupiec = kupiec_pof_test(backtest, significance_level)
    lr_ind, p_ind = christoffersen_independence_test(backtest, significance_level)

    lr_cc = kupiec.likelihood_ratio + lr_ind
    p_cc = float(1 - stats.chi2.cdf(lr_cc, df=2))

    return ChristoffersenTestResult(
        lr_independence=lr_ind,
        p_value_independence=p_ind,
        lr_conditional_coverage=lr_cc,
        p_value_conditional_coverage=p_cc,
        reject_independence=p_ind < significance_level,
        reject_conditional_coverage=p_cc < significance_level,
    )


class TrafficLightZone(str, Enum):
    """Basel Traffic Light classification for internal VaR models."""

    GREEN = "Green"
    YELLOW = "Yellow"
    RED = "Red"


#: Basel-specified exception count thresholds for a 250-day window at the
#: 99% confidence level. See BCBS (1996), Table 2.
_GREEN_MAX_EXCEPTIONS = 4
_YELLOW_MAX_EXCEPTIONS = 9


def basel_traffic_light(n_exceptions_250d: int) -> TrafficLightZone:
    """Classify a VaR model per the Basel Traffic Light approach.

    Parameters
    ----------
    n_exceptions_250d : int
        Number of VaR exceptions observed in the most recent 250 trading
        days, at the 99% confidence level.

    Returns
    -------
    TrafficLightZone
        ``GREEN`` (0-4 exceptions): model considered accurate; standard
        capital multiplier applies.
        ``YELLOW`` (5-9 exceptions): inconclusive; regulators may apply
        an increasing capital multiplier.
        ``RED`` (10+ exceptions): model considered inaccurate; must be
        revised, with the maximum capital multiplier applied in the
        interim.
    """
    if n_exceptions_250d <= _GREEN_MAX_EXCEPTIONS:
        return TrafficLightZone.GREEN
    if n_exceptions_250d <= _YELLOW_MAX_EXCEPTIONS:
        return TrafficLightZone.YELLOW
    return TrafficLightZone.RED


@dataclass(frozen=True)
class PITBacktestResult:
    """Result of a Probability Integral Transform (PIT) distributional
    backtest.

    Attributes
    ----------
    pit_values : numpy.ndarray
        The transformed series. Under a correctly specified model, these
        are i.i.d. Uniform(0, 1).
    ks_statistic : float
        The Kolmogorov-Smirnov test statistic comparing ``pit_values``
        against the Uniform(0,1) CDF.
    p_value : float
        p-value of the KS test. A small p-value rejects the null
        hypothesis that the model's full forecast distribution matches
        the realized outcomes.
    reject_null : bool
        ``True`` if ``p_value`` falls below the significance threshold.
    n_obs : int
        Number of observations used.
    """

    pit_values: np.ndarray
    ks_statistic: float
    p_value: float
    reject_null: bool
    n_obs: int


def pit_backtest(
    realized_returns: pd.Series,
    forecast_mean: pd.Series,
    forecast_std: pd.Series,
    significance_level: float = 0.05,
    *,
    cdf_fn=None,
) -> PITBacktestResult:
    """Probability Integral Transform (PIT) backtest using the full
    forecast distribution, per IOSCO (1999) guidance.

    The default implementation assumes a Normal forecast distribution,
    but callers may provide a custom CDF function (for example the Student-t
    CDF for a fat-tailed VaR model). This preserves backward compatibility
    without forcing users to implement ad-hoc PIT code for non-Normal
    distributions.

    Parameters
    ----------
    realized_returns : pandas.Series
        Actual realized log returns, one value per forecast day.
    forecast_mean : pandas.Series
        The model's forecast conditional mean for each day, aligned 1:1
        with ``realized_returns``.
    forecast_std : pandas.Series
        The model's forecast conditional standard deviation for each day,
        aligned 1:1 with ``realized_returns``.
    significance_level : float, optional
        Significance threshold for the ``reject_null`` decision. Default
        0.05.
    cdf_fn : callable, optional
        CDF used to evaluate the forecast distribution at each realized
        return. It must accept ``(x, loc, scale)`` and return the CDF
        value for each observation. Default is ``scipy.stats.norm.cdf``.

    Returns
    -------
    PITBacktestResult
    """
    realized_returns = realized_returns.reset_index(drop=True)
    forecast_mean = forecast_mean.reset_index(drop=True)
    forecast_std = forecast_std.reset_index(drop=True)
    n = len(realized_returns)
    if not (len(forecast_mean) == n and len(forecast_std) == n):
        raise ValueError("realized_returns, forecast_mean, and forecast_std must be the same length.")
    if (forecast_std <= 0).any():
        raise ValueError("forecast_std must be strictly positive for every observation.")

    if cdf_fn is None:
        cdf_fn = stats.norm.cdf

    pit_values = cdf_fn(realized_returns.to_numpy(), loc=forecast_mean.to_numpy(), scale=forecast_std.to_numpy())
    ks_stat, p_value = stats.kstest(pit_values, "uniform")

    return PITBacktestResult(
        pit_values=np.asarray(pit_values, dtype=float),
        ks_statistic=float(ks_stat),
        p_value=float(p_value),
        reject_null=p_value < significance_level,
        n_obs=n,
    )


def pit_backtest_student_t(
    realized_returns: pd.Series,
    forecast_mean: pd.Series,
    forecast_std: pd.Series,
    df: float = 5.0,
    significance_level: float = 0.05,
) -> PITBacktestResult:
    """PIT test using a Student-t forecast distribution.

    Convenience wrapper for the common case where a Student-t VaR model is used
    to generate the forecast distribution. It reuses the same PIT machinery as
    :func:`pit_backtest`, but swaps in the Student-t CDF with the supplied
    degrees of freedom.
    """
    return pit_backtest(
        realized_returns,
        forecast_mean,
        forecast_std,
        significance_level=significance_level,
        cdf_fn=lambda x, loc, scale: stats.t.cdf(x, df=df, loc=loc, scale=scale),
    )


def pit_backtest_for_garch(
    model,
    realized_returns: pd.Series,
    significance_level: float = 0.05,
) -> PITBacktestResult:
    """Run a PIT backtest on a fitted GARCH(1,1) model.

    This helper turns the model's one-step-ahead forecast mean and volatility
    into a daily PIT test, which is useful when assessing whether the Normal
    innovation assumption in the GARCH model is consistent with the observed
    return distribution.
    """
    if model is None or getattr(model, "params_", None) is None:
        raise ValueError("A fitted GARCH11 model is required for pit_backtest_for_garch().")

    mu = pd.Series(np.full(len(realized_returns), model.params_.mu / model._scale))
    std = pd.Series(np.full(len(realized_returns), model.forecast_volatility(horizon=1, annualized=False)[0] / model._scale))
    return pit_backtest(realized_returns, mu, std, significance_level=significance_level)
