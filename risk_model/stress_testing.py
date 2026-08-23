"""
Stress testing and scenario analysis.

VaR models are estimated from a limited historical window and, by
construction, describe "normal" market conditions. Regulators (Basel,
IOSCO) require these models to be supplemented with **stress testing** --
evaluating portfolio impact under extreme historical or hypothetical
scenarios that may fall outside the estimation window entirely.

This module covers four complementary techniques:

1. **Drawdown analysis** -- the largest peak-to-trough decline actually
   observed in history.
2. **Historical scenario replay** -- applying the worst realized N-day
   return to the current position.
3. **Hypothetical shocks** -- regulator-style flat percentage shocks
   applied directly to the current position, independent of history.
4. **Standard-deviation shocks** -- shocks sized as multiples of the
   position's own estimated volatility, applied in both directions, as
   specifically illustrated in IOSCO's 1999 supervisory guidance.

References
----------
Basel Committee on Banking Supervision. *Principles for Sound Stress
Testing Practices and Supervision*, 2009.
IOSCO. *Objectives and Principles of Securities Regulation*, 2017.
IOSCO Technical Committee. *Recognising a Firm's Internal Market Risk
Model for the Purposes of Calculating Required Regulatory Capital:
Guidance to Supervisors*, May 1999, Appendix 2, p.19: "One form of
stress testing is to change certain assumptions within the model in
response to defined shocks -- eg a 10 standard deviation shift. If a
firm's strategy includes the possibility that it may have short
positions in a risk factor, that risk factor should be shifted both up
and down."

Limitations
-----------
This module operates on a **single-asset** price series and therefore
cannot model correlation breakdown (the well-documented phenomenon where
cross-asset correlations spike toward 1.0 during market panics, eroding
diversification precisely when it is needed most). Simulating that
requires a covariance/correlation matrix across multiple assets -- see
:mod:`risk_model.portfolio` for the multi-asset extension.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DrawdownResult:
    """Result of a maximum drawdown analysis.

    Attributes
    ----------
    max_drawdown : float
        The largest peak-to-trough decline, as a negative fraction
        (e.g. -0.30 = a 30% decline).
    peak_date : pandas.Timestamp
        Date of the peak preceding the maximum drawdown.
    trough_date : pandas.Timestamp
        Date of the trough (lowest point) of the maximum drawdown.
    drawdown_series : pandas.Series
        Full drawdown series, ``price / cumulative_max(price) - 1``,
        aligned with the input dates.
    """

    max_drawdown: float
    peak_date: pd.Timestamp
    trough_date: pd.Timestamp
    drawdown_series: pd.Series


def compute_drawdown(prices: pd.Series, dates: pd.Series) -> DrawdownResult:
    """Compute the full drawdown series and the maximum drawdown episode.

    Parameters
    ----------
    prices : pandas.Series
        Price series ordered ascending in time.
    dates : pandas.Series
        Dates aligned 1:1 with ``prices``.

    Returns
    -------
    DrawdownResult
    """
    prices = prices.reset_index(drop=True)
    dates = dates.reset_index(drop=True)

    cumulative_max = prices.cummax()
    drawdown = prices / cumulative_max - 1.0

    trough_idx = drawdown.idxmin()
    # peak is the most recent point at/before the trough where price == cumulative_max
    peak_idx = prices.iloc[: trough_idx + 1].idxmax()

    return DrawdownResult(
        max_drawdown=float(drawdown.iloc[trough_idx]),
        peak_date=dates.iloc[peak_idx],
        trough_date=dates.iloc[trough_idx],
        drawdown_series=drawdown,
    )


@dataclass(frozen=True)
class ScenarioResult:
    """A single stress scenario's impact on a position.

    Attributes
    ----------
    label : str
        Human-readable scenario name.
    shock_return : float
        The scenario return applied (negative for a loss scenario).
    shocked_price : float
        Resulting price after applying the shock to the current position.
    """

    label: str
    shock_return: float
    shocked_price: float


def worst_rolling_return(prices: pd.Series, window: int) -> tuple[float, int]:
    """Find the worst realized rolling-window return in history.

    Parameters
    ----------
    prices : pandas.Series
        Price series ordered ascending in time.
    window : int
        Rolling window length in trading days (e.g. 5 for a 1-week
        scenario, 20 for a ~1-month scenario).

    Returns
    -------
    tuple[float, int]
        ``(worst_return, end_index)`` -- the worst rolling return and the
        integer position (into ``prices``) at which that window ends.
    """
    rolling_return = prices.pct_change(window)
    end_idx = rolling_return.idxmin()
    return float(rolling_return.iloc[end_idx]), int(end_idx)


def historical_scenario_stress_test(
    prices: pd.Series,
    dates: pd.Series,
    current_price: float,
    windows: tuple[int, ...] = (5, 20),
) -> list[ScenarioResult]:
    """Replay historically observed worst-case moves against the current
    position.

    For each window length in ``windows``, finds the worst realized
    rolling return of that length anywhere in history, and applies it to
    ``current_price`` to show what the position would be worth if that
    scenario recurred today. Also includes the all-time maximum drawdown
    as a scenario.

    Parameters
    ----------
    prices : pandas.Series
        Historical price series.
    dates : pandas.Series
        Dates aligned with ``prices``.
    current_price : float
        Current position price to shock.
    windows : tuple[int, ...], optional
        Rolling window lengths (in trading days) to evaluate. Default
        ``(5, 20)`` for 1-week and ~1-month scenarios.

    Returns
    -------
    list[ScenarioResult]
    """
    results = []
    for w in windows:
        worst_ret, end_idx = worst_rolling_return(prices, w)
        end_date = dates.iloc[end_idx]
        results.append(
            ScenarioResult(
                label=f"Worst {w}-day historical move (ending {end_date.date()})",
                shock_return=worst_ret,
                shocked_price=current_price * (1 + worst_ret),
            )
        )

    dd = compute_drawdown(prices, dates)
    results.append(
        ScenarioResult(
            label=f"Historical maximum drawdown ({dd.peak_date.date()} to {dd.trough_date.date()})",
            shock_return=dd.max_drawdown,
            shocked_price=current_price * (1 + dd.max_drawdown),
        )
    )
    return results


class ReverseStressStatus(str, Enum):
    """Classification of a reverse stress test outcome.

    Attributes
    ----------
    ALREADY_BREACHED
        The capital ratio is already at or below the threshold *before*
        any shock is applied -- the firm is already out of compliance
        today. No "breaking shock" exists because there is nothing left
        to break.
    BREACHABLE
        The firm currently has a compliant capital ratio, and a price
        decline strictly between 0% and -100% would bring the ratio down
        to the threshold. ``breaking_shock`` is the answer to "how much
        can this position fall before we breach?"
    RESILIENT_BEYOND_FULL_LOSS
        Even a full loss of the position (-100%) would not bring the
        ratio down to the threshold, given the firm's other capital. The
        position is too small, relative to overall capital, for this
        reverse stress test to bind.
    """

    ALREADY_BREACHED = "already_breached"
    BREACHABLE = "breachable"
    RESILIENT_BEYOND_FULL_LOSS = "resilient_beyond_full_loss"


class IndustryCapitalFramework(str, Enum):
    """Reference capital frameworks used in reverse stress tests.

    The framework is a required input because capital-ratio thresholds are not
    universal across sectors. A securities firm in Vietnam may legitimately
    use a 180% available-equity trigger, while a generic corporate balance
    sheet would not employ the same rule without a different regulatory or
    internal capital definition.
    """

    SECURITIES_FIRM_VN = "securities_firm_vn"
    GENERIC_CORPORATE = "generic_corporate"


@dataclass(frozen=True)
class ReverseStressTestResult:
    """Result of a reverse stress test.

    Attributes
    ----------
    status : ReverseStressStatus
        Which of the three outcomes applies. Always check this before
        interpreting ``breaking_shock`` -- a numeric value alone can be
        misleading without it (see class docstring on
        :class:`ReverseStressStatus`).
    current_capital_ratio : float
        The capital ratio *today*, at zero shock (e.g. 2.30 = 230%).
    capital_ratio_threshold : float
        The regulatory threshold being tested against (e.g. 1.80 = 180%).
    breaking_shock : float or None
        The negative return (shock) at which the capital ratio reaches
        exactly ``capital_ratio_threshold``, as a signed fraction (e.g.
        -0.42 = a 42% price decline). ``None`` if ``status`` is
        ``ALREADY_BREACHED`` (no shock needed -- already breached) or
        ``RESILIENT_BEYOND_FULL_LOSS`` (no finite shock within [-100%, 0%]
        reaches the threshold).
    breaking_price : float or None
        The price level corresponding to ``breaking_shock``. ``None``
        under the same conditions as ``breaking_shock``.
    """

    status: ReverseStressStatus
    current_capital_ratio: float
    capital_ratio_threshold: float
    breaking_shock: float | None
    breaking_price: float | None

    def summary(self) -> str:
        """Human-readable one-line interpretation of the result."""
        if self.status is ReverseStressStatus.ALREADY_BREACHED:
            return (
                f"Already breached today: capital ratio {self.current_capital_ratio:.1%} "
                f"is already at or below the {self.capital_ratio_threshold:.0%} threshold, "
                f"with no additional price shock applied."
            )
        if self.status is ReverseStressStatus.RESILIENT_BEYOND_FULL_LOSS:
            return (
                f"Resilient: current capital ratio is {self.current_capital_ratio:.1%}. "
                f"Even a full 100% loss of this position would not bring the ratio down "
                f"to the {self.capital_ratio_threshold:.0%} threshold, given other capital."
            )
        return (
            f"Breach point: a {self.breaking_shock:.1%} price move "
            f"(from current ratio {self.current_capital_ratio:.1%}) would bring the capital "
            f"ratio down to the {self.capital_ratio_threshold:.0%} threshold, at a price of "
            f"{self.breaking_price:,.0f}."
        )


def reverse_stress_test(
    current_price: float,
    position_shares: float,
    equity_capital: float,
    other_assets_value: float,
    capital_ratio_threshold: float | None = None,
    *,
    framework: IndustryCapitalFramework | str | None = None,
) -> ReverseStressTestResult:
    """Reverse stress test: find the shock that breaches a capital
    adequacy threshold.

    The caller must explicitly declare the capital framework being used; the
    180% threshold for Vietnam securities firms is a sector-specific rule, not a
    universal default for all corporate balance sheets.

    Parameters
    ----------
    current_price : float
        Current price per share of the stressed position.
    position_shares : float
        Number of shares held in the stressed position.
    equity_capital : float
        The firm's equity capital available to absorb losses.
    other_assets_value : float
        Value of other risk-weighted assets/liabilities used as the
        denominator of the capital ratio.
    capital_ratio_threshold : float, optional
        Threshold to test against. If ``framework`` is
        ``IndustryCapitalFramework.SECURITIES_FIRM_VN``, the default is 1.80
        (180%). For a generic corporate framework, this value must be supplied
        explicitly by the caller.
    framework : IndustryCapitalFramework or str, optional
        Required capital framework being used. This prevents silent use of the
        Vietnam securities-firm 180% rule on other sectors.

    Returns
    -------
    ReverseStressTestResult
    """
    if framework is None:
        raise ValueError(
            "Reverse stress test requires an explicit framework. "
            "Use IndustryCapitalFramework.SECURITIES_FIRM_VN for a Vietnamese securities firm "
            "or IndustryCapitalFramework.GENERIC_CORPORATE for a generic corporate balance sheet."
        )

    framework = IndustryCapitalFramework(framework)
    if capital_ratio_threshold is None:
        if framework is IndustryCapitalFramework.SECURITIES_FIRM_VN:
            capital_ratio_threshold = 1.80
        else:
            raise ValueError(
                "capital_ratio_threshold must be provided when framework=IndustryCapitalFramework.GENERIC_CORPORATE. "
                "The library intentionally avoids a universal default threshold."
            )

    if current_price <= 0 or other_assets_value <= 0:
        raise ValueError("current_price and other_assets_value must be positive.")
    if position_shares <= 0:
        raise ValueError("position_shares must be > 0 for a reverse stress test to be meaningful.")

    position_value = current_price * position_shares
    current_ratio = (equity_capital + position_value) / other_assets_value

    if current_ratio <= capital_ratio_threshold:
        return ReverseStressTestResult(
            status=ReverseStressStatus.ALREADY_BREACHED,
            current_capital_ratio=float(current_ratio),
            capital_ratio_threshold=float(capital_ratio_threshold),
            breaking_shock=None,
            breaking_price=None,
        )

    target_numerator = capital_ratio_threshold * other_assets_value
    breaking_shock = (target_numerator - equity_capital - position_value) / position_value

    if breaking_shock <= -1.0:
        return ReverseStressTestResult(
            status=ReverseStressStatus.RESILIENT_BEYOND_FULL_LOSS,
            current_capital_ratio=float(current_ratio),
            capital_ratio_threshold=float(capital_ratio_threshold),
            breaking_shock=None,
            breaking_price=None,
        )

    return ReverseStressTestResult(
        status=ReverseStressStatus.BREACHABLE,
        current_capital_ratio=float(current_ratio),
        capital_ratio_threshold=float(capital_ratio_threshold),
        breaking_shock=float(breaking_shock),
        breaking_price=float(current_price * (1 + breaking_shock)),
    )


def hypothetical_shock_test(
    current_price: float, shocks: tuple[float, ...] = (-0.05, -0.10, -0.20, -0.30)
) -> list[ScenarioResult]:
    """Apply flat hypothetical percentage shocks to the current position.

    This is the simplest and most common regulator-style stress test:
    apply a fixed shock (e.g. -10%, -20%) regardless of historical
    precedent, to assess margin/capital adequacy under severe but
    plausible scenarios.

    Parameters
    ----------
    current_price : float
        Current position price to shock.
    shocks : tuple[float, ...], optional
        Shock magnitudes as signed fractions. Default
        ``(-0.05, -0.10, -0.20, -0.30)``.

    Returns
    -------
    list[ScenarioResult]
    """
    return [
        ScenarioResult(
            label=f"Hypothetical shock {shock:+.0%}",
            shock_return=shock,
            shocked_price=current_price * (1 + shock),
        )
        for shock in shocks
    ]


def standard_deviation_shock_test(
    returns: pd.Series,
    current_price: float,
    std_multiples: tuple[float, ...] = (3.0, 5.0, 10.0),
    bidirectional: bool = True,
) -> list[ScenarioResult]:
    """Apply shocks sized as multiples of estimated daily volatility, per
    IOSCO's illustrated stress-testing method.

    IOSCO's 1999 guidance to supervisors gives this as a concrete example
    of stress testing: "change certain assumptions within the model in
    response to defined shocks -- eg a 10 standard deviation shift,"
    explicitly noting that "if a firm's strategy includes the
    possibility that it may have short positions in a risk factor, that
    risk factor should be shifted both up and down."

    Unlike :func:`hypothetical_shock_test` (which uses fixed percentage
    shocks common to all assets) or :func:`historical_scenario_stress_test`
    (which replays what actually happened), this method scales the shock
    to *this specific asset's own volatility* -- a 10-sigma move means
    something very different for a low-volatility blue chip than for a
    volatile small-cap broker stock, and this function makes that
    asset-specific severity explicit and comparable across scenarios.

    Parameters
    ----------
    returns : pandas.Series
        Historical log return series, used to estimate daily volatility
        (sample standard deviation).
    current_price : float
        Current position price to shock.
    std_multiples : tuple[float, ...], optional
        Multiples of daily standard deviation to test. Default
        ``(3.0, 5.0, 10.0)`` -- IOSCO's own example uses a 10-sigma
        shift; smaller multiples are included here to show the
        progression of severity.
    bidirectional : bool, optional
        If True (default), generate both up and down shocks for each
        multiple, per IOSCO's explicit instruction to shift risk factors
        "both up and down" when a short position is possible. If False,
        only downside (loss) shocks are generated.

    Returns
    -------
    list[ScenarioResult]
        Ordered by ascending severity multiple; for each multiple, the
        downside scenario precedes the upside scenario when
        ``bidirectional=True``.
    """
    if current_price <= 0:
        raise ValueError("current_price must be positive.")
    daily_std = float(returns.std(ddof=1))

    results = []
    for k in std_multiples:
        down_shock = -k * daily_std
        results.append(
            ScenarioResult(
                label=f"{k:.0f}-sigma shock (down, sigma={daily_std:.2%})",
                shock_return=down_shock,
                shocked_price=current_price * (1 + down_shock),
            )
        )
        if bidirectional:
            up_shock = k * daily_std
            results.append(
                ScenarioResult(
                    label=f"{k:.0f}-sigma shock (up, sigma={daily_std:.2%})",
                    shock_return=up_shock,
                    shocked_price=current_price * (1 + up_shock),
                )
            )
    return results
