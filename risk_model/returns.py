"""
Return computation and descriptive risk statistics.

Log returns (continuously compounded) are used throughout this library
rather than simple returns, consistent with standard quantitative risk
practice: they are time-additive, symmetric, and better approximate the
Brownian-motion assumptions underlying parametric VaR and GARCH models.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

#: Standard number of trading days per year used for annualization
#: (US/European/Vietnamese equity market convention).
TRADING_DAYS_PER_YEAR = 252


def compute_log_returns(prices: pd.Series) -> pd.Series:
    """Compute continuously compounded (log) returns.

    Parameters
    ----------
    prices : pandas.Series
        Price series ordered ascending in time.

    Returns
    -------
    pandas.Series
        Log returns, ``r_t = ln(P_t / P_{t-1})``. The first element is
        dropped (no prior observation), so the result has length
        ``len(prices) - 1``.
    """
    if (prices <= 0).any():
        raise ValueError("Prices must be strictly positive to compute log returns.")
    log_returns = np.log(prices / prices.shift(1)).dropna()
    log_returns.name = "log_return"
    return log_returns


@dataclass(frozen=True)
class DescriptiveStats:
    """Container for standard risk-relevant descriptive statistics.

    Attributes
    ----------
    n_obs : int
        Number of return observations.
    mean_daily : float
        Arithmetic mean daily log return.
    std_daily : float
        Daily standard deviation (volatility).
    annualized_return : float
        Mean daily return scaled to an annual figure
        (``mean_daily * TRADING_DAYS_PER_YEAR``).
    annualized_volatility : float
        Daily volatility scaled to an annual figure
        (``std_daily * sqrt(TRADING_DAYS_PER_YEAR)``).
    skewness : float
        Sample skewness. Near zero indicates a roughly symmetric
        distribution.
    excess_kurtosis : float
        Sample excess kurtosis (kurtosis - 3). Positive values indicate
        fatter tails than the normal distribution ("leptokurtic"), a
        common feature of daily equity returns.
    min_return : float
        Minimum single-day return observed.
    max_return : float
        Maximum single-day return observed.
    jarque_bera_stat : float
        Jarque-Bera test statistic for normality.
    jarque_bera_pvalue : float
        p-value for the Jarque-Bera normality test. A small p-value
        (conventionally < 0.05) rejects the null hypothesis that returns
        are normally distributed -- relevant when deciding whether
        parametric (Normal) VaR is appropriate.
    """

    n_obs: int
    mean_daily: float
    std_daily: float
    annualized_return: float
    annualized_volatility: float
    skewness: float
    excess_kurtosis: float
    min_return: float
    max_return: float
    jarque_bera_stat: float
    jarque_bera_pvalue: float

    def as_dict(self) -> dict:
        """Return the statistics as a plain dictionary."""
        return self.__dict__.copy()


def descriptive_stats(
    returns: pd.Series, trading_days_per_year: int = TRADING_DAYS_PER_YEAR
) -> DescriptiveStats:
    """Compute standard descriptive risk statistics for a return series.

    Parameters
    ----------
    returns : pandas.Series
        Log return series, e.g. from :func:`compute_log_returns`.
    trading_days_per_year : int, optional
        Annualization factor. Defaults to 252 (standard equity market
        convention).

    Returns
    -------
    DescriptiveStats
        Dataclass of computed statistics.
    """
    r = returns.dropna()
    jb_stat, jb_pvalue = stats.jarque_bera(r)
    return DescriptiveStats(
        n_obs=len(r),
        mean_daily=float(r.mean()),
        std_daily=float(r.std(ddof=1)),
        annualized_return=float(r.mean() * trading_days_per_year),
        annualized_volatility=float(r.std(ddof=1) * np.sqrt(trading_days_per_year)),
        skewness=float(stats.skew(r)),
        excess_kurtosis=float(stats.kurtosis(r)),  # scipy returns excess kurtosis by default
        min_return=float(r.min()),
        max_return=float(r.max()),
        jarque_bera_stat=float(jb_stat),
        jarque_bera_pvalue=float(jb_pvalue),
    )


@dataclass
class ReturnSeries:
    """Convenience wrapper bundling prices, returns, and dates together.

    Parameters
    ----------
    dates : pandas.Series
        Dates aligned with ``returns`` (i.e. excluding the first price
        observation).
    prices : pandas.Series
        Full price series (length ``n``).
    returns : pandas.Series
        Log return series (length ``n - 1``), set automatically from
        ``prices`` if not provided.

    Examples
    --------
    >>> import pandas as pd
    >>> prices = pd.Series([100, 102, 101, 105])
    >>> rs = ReturnSeries.from_prices(prices)
    >>> len(rs.returns)
    3
    """

    dates: pd.Series
    prices: pd.Series
    returns: pd.Series = field(init=False)

    def __post_init__(self) -> None:
        self.returns = compute_log_returns(self.prices)

    @classmethod
    def from_prices(cls, prices: pd.Series, dates: pd.Series | None = None) -> "ReturnSeries":
        """Build a :class:`ReturnSeries` from a raw price series.

        Parameters
        ----------
        prices : pandas.Series
            Ascending-time price series.
        dates : pandas.Series, optional
            Corresponding dates. If omitted, the price series' index is
            used.

        Returns
        -------
        ReturnSeries
        """
        if dates is None:
            dates = pd.Series(prices.index)
        return cls(dates=dates.reset_index(drop=True), prices=prices.reset_index(drop=True))

    @property
    def last_price(self) -> float:
        """The most recent price observation."""
        return float(self.prices.iloc[-1])

    def stats(self) -> DescriptiveStats:
        """Compute descriptive statistics for the underlying return series."""
        return descriptive_stats(self.returns)
