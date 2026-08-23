"""
Conditional volatility models: EWMA (RiskMetrics) and GARCH(1,1).

Both models address the well-documented phenomenon of **volatility
clustering** in financial return series (large moves tend to be followed
by large moves, of either sign) by letting the conditional variance evolve
over time rather than assuming it is constant.

References
----------
J.P. Morgan / Reuters. *RiskMetrics -- Technical Document*, 4th ed., 1996.
  (EWMA with decay factor lambda = 0.94 for daily data.)
Bollerslev, T. (1986). "Generalized Autoregressive Conditional
  Heteroskedasticity." *Journal of Econometrics*, 31(3), 307-327.
Engle, R.F. (1982). "Autoregressive Conditional Heteroscedasticity with
  Estimates of the Variance of United Kingdom Inflation." *Econometrica*,
  50(4), 987-1007.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

#: RiskMetrics standard decay factor for daily equity data.
RISKMETRICS_LAMBDA_DAILY = 0.94

TRADING_DAYS_PER_YEAR = 252


@dataclass
class EWMAVolatility:
    """Exponentially Weighted Moving Average volatility (RiskMetrics).

    The conditional variance recursion is:

    ``sigma_t^2 = lambda * sigma_{t-1}^2 + (1 - lambda) * r_{t-1}^2``

    which gives exponentially decaying weight to older observations, so
    the estimate reacts faster to new shocks than an equally-weighted
    rolling window while still being simple to compute and requiring no
    parameter estimation.

    Parameters
    ----------
    decay_factor : float, optional
        The lambda smoothing parameter, in (0, 1). RiskMetrics recommends
        0.94 for daily data and 0.97 for monthly data. Default 0.94.

    Attributes
    ----------
    conditional_variance_ : numpy.ndarray or None
        Fitted conditional variance series, set after calling
        :meth:`fit`.
    """

    decay_factor: float = RISKMETRICS_LAMBDA_DAILY
    conditional_variance_: np.ndarray | None = field(default=None, init=False, repr=False)

    def fit(self, returns: pd.Series) -> "EWMAVolatility":
        """Fit the EWMA recursion to a return series.

        Parameters
        ----------
        returns : pandas.Series
            Log return series.

        Returns
        -------
        EWMAVolatility
            self, with ``conditional_variance_`` populated.
        """
        r = returns.to_numpy()
        n = len(r)
        var = np.empty(n)
        var[0] = r[: min(30, n)].var() if n >= 2 else r[0] ** 2
        lam = self.decay_factor
        for t in range(1, n):
            var[t] = lam * var[t - 1] + (1 - lam) * r[t - 1] ** 2
        self.conditional_variance_ = var
        return self

    def annualized_volatility(self) -> np.ndarray:
        """Return the fitted conditional volatility, annualized.

        Returns
        -------
        numpy.ndarray
            ``sqrt(conditional_variance_ * 252)``.
        """
        self._check_fitted()
        return np.sqrt(self.conditional_variance_ * TRADING_DAYS_PER_YEAR)

    def forecast_next(self, last_return: float) -> float:
        """Forecast next-period variance given the most recent return.

        Parameters
        ----------
        last_return : float
            The most recently realized log return.

        Returns
        -------
        float
            Forecast conditional variance for the next period.
        """
        self._check_fitted()
        return float(
            self.decay_factor * self.conditional_variance_[-1]
            + (1 - self.decay_factor) * last_return**2
        )

    def _check_fitted(self) -> None:
        if self.conditional_variance_ is None:
            raise RuntimeError("Call .fit(returns) before accessing fitted values.")


@dataclass
class GARCH11Params:
    """Estimated parameters of a GARCH(1,1) model.

    Attributes
    ----------
    mu : float
        Constant mean return (in the same units as the input returns,
        typically percent).
    omega : float
        Constant term in the variance recursion.
    alpha : float
        ARCH coefficient: weight on the lagged squared residual (reaction
        to the most recent shock).
    beta : float
        GARCH coefficient: weight on the lagged conditional variance
        (persistence of volatility).
    log_likelihood : float
        Log-likelihood at the fitted parameters.
    """

    mu: float
    omega: float
    alpha: float
    beta: float
    log_likelihood: float

    @property
    def persistence(self) -> float:
        """``alpha + beta``. Values close to 1 indicate highly persistent
        (slow mean-reverting) volatility -- common for emerging-market
        financial-sector equities."""
        return self.alpha + self.beta

    @property
    def long_run_variance(self) -> float:
        """Unconditional (long-run) variance the process reverts to:
        ``omega / (1 - alpha - beta)``.

        Raises
        ------
        ValueError
            If the process is non-stationary (``alpha + beta >= 1``).
        """
        if self.persistence >= 1:
            raise ValueError(
                "Model is non-stationary (alpha + beta >= 1); long-run variance is undefined."
            )
        return self.omega / (1 - self.persistence)


class GARCH11:
    """GARCH(1,1) conditional volatility model, estimated by Maximum
    Likelihood.

    Model specification
    --------------------
    ``r_t = mu + eps_t``,  ``eps_t = sigma_t * z_t``,  ``z_t ~ N(0, 1)``

    ``sigma_t^2 = omega + alpha * eps_{t-1}^2 + beta * sigma_{t-1}^2``

    Estimation uses Nelder-Mead optimization (derivative-free, robust to
    the constrained parameter space) to maximize the Gaussian
    log-likelihood, subject to the stationarity constraint
    ``alpha + beta < 1`` and non-negativity of ``omega, alpha, beta``.

    Notes
    -----
    Returns are conventionally rescaled to percentage units (i.e.
    multiplied by 100) before fitting, which improves numerical
    conditioning of the optimizer without altering the model's economic
    content.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> r = pd.Series(rng.normal(0, 1, 500))
    >>> model = GARCH11().fit(r)
    >>> model.params_.persistence < 1
    True
    """

    def __init__(self) -> None:
        self.params_: GARCH11Params | None = None
        self._scale: float = 100.0
        self._conditional_variance: np.ndarray | None = None
        self._last_returns_scaled: np.ndarray | None = None

    def fit(self, returns: pd.Series, max_iter: int = 20_000) -> "GARCH11":
        """Estimate GARCH(1,1) parameters via Maximum Likelihood.

        Parameters
        ----------
        returns : pandas.Series
            Log return series (in decimal units, e.g. 0.01 = 1%).
        max_iter : int, optional
            Maximum optimizer iterations.

        Returns
        -------
        GARCH11
            self, with ``params_`` populated.
        """
        r = returns.to_numpy() * self._scale  # rescale to percent for numerical stability

        x0 = np.array([r.mean(), 0.05 * r.var(), 0.08, 0.85])
        result = minimize(
            self._negative_log_likelihood,
            x0,
            args=(r,),
            method="Nelder-Mead",
            options={"maxiter": max_iter, "xatol": 1e-8, "fatol": 1e-8},
        )
        if not result.success:
            raise RuntimeError(f"GARCH(1,1) optimization failed to converge: {result.message}")

        mu, omega, alpha, beta = result.x
        self.params_ = GARCH11Params(
            mu=float(mu), omega=float(omega), alpha=float(alpha), beta=float(beta),
            log_likelihood=float(-result.fun),
        )
        self._conditional_variance = self._compute_conditional_variance(r, self.params_)
        self._last_returns_scaled = r
        return self

    @staticmethod
    def _negative_log_likelihood(params: np.ndarray, r: np.ndarray) -> float:
        mu, omega, alpha, beta = params
        if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 1:
            return 1e10  # penalize infeasible region rather than raising
        eps = r - mu
        sigma2 = GARCH11._compute_conditional_variance(
            r, GARCH11Params(mu, omega, alpha, beta, log_likelihood=np.nan)
        )
        log_lik = -0.5 * np.sum(np.log(2 * np.pi * sigma2) + eps**2 / sigma2)
        return -log_lik

    @staticmethod
    def _compute_conditional_variance(r: np.ndarray, params: GARCH11Params) -> np.ndarray:
        eps = r - params.mu
        n = len(r)
        sigma2 = np.empty(n)
        sigma2[0] = np.var(r)
        for t in range(1, n):
            sigma2[t] = params.omega + params.alpha * eps[t - 1] ** 2 + params.beta * sigma2[t - 1]
        return sigma2

    def conditional_volatility(self, annualized: bool = True) -> np.ndarray:
        """Return the in-sample fitted conditional volatility series.

        Parameters
        ----------
        annualized : bool, optional
            If True (default), scale to an annualized figure
            (``sqrt(sigma2 * 252) / 100``, back in decimal return units).
            If False, return daily conditional volatility in percent
            units.

        Returns
        -------
        numpy.ndarray
        """
        self._check_fitted()
        if annualized:
            return np.sqrt(self._conditional_variance * TRADING_DAYS_PER_YEAR) / self._scale
        return np.sqrt(self._conditional_variance)

    def forecast_volatility(self, horizon: int = 20, annualized: bool = True) -> np.ndarray:
        """Forecast conditional volatility for future periods.

        Multi-step GARCH forecasts revert geometrically toward the
        long-run variance:

        ``E[sigma^2_{t+h}] = sigma_inf^2 + (alpha+beta)^h * (sigma^2_{t+1} - sigma_inf^2)``

        Parameters
        ----------
        horizon : int, optional
            Number of future periods (trading days) to forecast.
        annualized : bool, optional
            If True, return annualized volatility in decimal units;
            otherwise daily volatility in percent units.

        Returns
        -------
        numpy.ndarray
            Forecast volatility for periods ``t+1 ... t+horizon``.
        """
        self._check_fitted()
        p = self.params_
        long_run_var = p.long_run_variance
        eps_last = self._last_returns_scaled[-1] - p.mu
        var_next = p.omega + p.alpha * eps_last**2 + p.beta * self._conditional_variance[-1]

        fc_var = np.empty(horizon)
        fc_var[0] = var_next
        for h in range(1, horizon):
            fc_var[h] = long_run_var + (p.persistence**h) * (var_next - long_run_var)

        if annualized:
            return np.sqrt(fc_var * TRADING_DAYS_PER_YEAR) / self._scale
        return np.sqrt(fc_var)

    def var_forecast(self, confidence_level: float = 0.99) -> float:
        """1-day-ahead parametric VaR using the GARCH volatility forecast.

        Combines the GARCH conditional-mean and next-period conditional
        volatility forecast with a normal quantile, analogous to
        :func:`risk_model.value_at_risk.var_parametric` but using a
        time-varying (rather than unconditional) volatility estimate.

        Warning
        -------
        GARCH-based VaR is not automatically "better" than historical VaR.
        In the real-world PNJ/ORS validation set, a GARCH(1,1) model with
        Normal innovations was less reliable than a simple historical
        simulation in a PIT/KS check (KS = 0.1107, p = 0.0054 vs.
        historical simulation KS = 0.0753, p = 0.0416, while a Student-t
        rolling model was the only specification to pass the full-distribution
        test). This is because GARCH captures volatility clustering but still
        assumes Gaussian innovations, whereas equity returns often display
        excess kurtosis beyond what conditional heteroskedasticity alone can
        explain.

        Parameters
        ----------
        confidence_level : float, optional
            Confidence level, e.g. 0.99.

        Returns
        -------
        float
            1-day VaR as a positive fraction of position value.
        """
        from scipy import stats as _stats

        self._check_fitted()
        p = self.params_
        sigma_next = self.forecast_volatility(horizon=1, annualized=False)[0] / self._scale
        mu_decimal = p.mu / self._scale
        z = _stats.norm.ppf(1 - confidence_level)
        return float(-(mu_decimal + z * sigma_next))

    def _check_fitted(self) -> None:
        if self.params_ is None:
            raise RuntimeError("Call .fit(returns) before accessing fitted values.")
