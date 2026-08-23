"""
Conversion of Value-at-Risk model output into required regulatory capital.

A VaR number by itself is not a capital requirement. IOSCO's May 1999
guidance to supervisors is explicit that a recognized internal VaR model
is only the starting point of the capital calculation: "the market risk
capital charge should be increased over and above the VaR output" via
(1) a scaling **multiplier** tied to the model's backtesting track record
(see :mod:`risk_model.backtesting`), and (2) additive **buffers** for
risks the VaR model does not capture at all (event risk, concentration
risk, illiquidity, operational and legal risk). This module implements
that conversion.

References
----------
Basel Committee on Banking Supervision. *Amendment to the Capital Accord
to Incorporate Market Risks*, January 1996 (the multiplier / "plus
factor" table by backtesting zone).
IOSCO Technical Committee. *Methodologies for Determining Capital
Standards for Internationally Active Securities Firms Which Permit the
Use of Models Under Prescribed Conditions*, May 1998.
IOSCO Technical Committee. *Recognising a Firm's Internal Market Risk
Model for the Purposes of Calculating Required Regulatory Capital:
Guidance to Supervisors*, May 1999, Section I, p.8: "two types of
explicit buffers should be introduced into the capital calculation:
[1] A cushion against model risks...[2] a cushion for operational risk
and other non-modelled risks."
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from risk_model.backtesting import TrafficLightZone

#: Basel Committee (1996) "plus factor" added to the base multiplier of
#: 3.0, by number of backtesting exceptions in the trailing 250-day
#: window. See BCBS, *Amendment to the Capital Accord to Incorporate
#: Market Risks*, Jan 1996, Section B.4(iii), Table 2. 0-4 exceptions
#: (Green Zone) add nothing; 10+ exceptions (Red Zone) add the maximum
#: 1.00, giving a multiplier of 4.0.
_BASE_MULTIPLIER = 3.0
_PLUS_FACTOR_TABLE = {5: 0.40, 6: 0.50, 7: 0.65, 8: 0.75, 9: 0.85}
_MAX_PLUS_FACTOR = 1.00


def basel_capital_multiplier(n_exceptions_250d: int) -> float:
    """Look up the Basel backtesting-based capital multiplier ("k factor").

    Implements the exact BCBS (1996) plus-factor table: the multiplier
    applied to a firm's VaR-based capital charge starts at a floor of
    3.0 (Green Zone, <=4 exceptions in the trailing 250 days) and rises
    with each additional exception in the Yellow Zone (5-9 exceptions),
    reaching the ceiling of 4.0 in the Red Zone (10+ exceptions).

    Parameters
    ----------
    n_exceptions_250d : int
        Number of VaR backtesting exceptions in the trailing 250 trading
        days, at the 99% confidence level (see
        :func:`risk_model.backtesting.basel_traffic_light`, which
        classifies the same count into Green/Yellow/Red).

    Returns
    -------
    float
        The multiplier, in ``[3.0, 4.0]``.

    Examples
    --------
    >>> basel_capital_multiplier(0)
    3.0
    >>> basel_capital_multiplier(7)
    3.65
    >>> basel_capital_multiplier(12)
    4.0
    """
    if n_exceptions_250d < 0:
        raise ValueError("n_exceptions_250d cannot be negative.")
    if n_exceptions_250d <= 4:
        return _BASE_MULTIPLIER
    if n_exceptions_250d >= 10:
        return _BASE_MULTIPLIER + _MAX_PLUS_FACTOR
    return _BASE_MULTIPLIER + _PLUS_FACTOR_TABLE[n_exceptions_250d]


@dataclass(frozen=True)
class RegulatoryCapitalResult:
    """Breakdown of a VaR-model-based regulatory capital calculation.

    Attributes
    ----------
    multiplier : float
        The backtesting-based capital multiplier applied (from
        :func:`basel_capital_multiplier`).
    scaled_var_charge : float
        ``multiplier * average_var_60d`` -- the core market-risk capital
        charge before buffers, as a positive fraction of position value.
    latest_var_charge : float
        The most recent single day's VaR (unscaled) -- Basel requires
        firms to use the *greater* of this and the scaled 60-day average
        charge, since a sharp recent volatility spike may not yet be
        reflected in a 60-day average.
    market_risk_capital_charge : float
        ``max(latest_var_charge, scaled_var_charge)`` -- the Basel market
        risk capital charge, before non-modelled-risk buffers.
    model_risk_buffer : float
        Additive buffer for risks the VaR model itself may understate
        (event risk, concentration risk in the portfolio, illiquidity),
        as a positive fraction of position value.
    non_modelled_risk_buffer : float
        Additive buffer for risks entirely outside the VaR model's scope
        (operational risk, legal risk), as a positive fraction of
        position value.
    total_capital_charge : float
        Sum of ``market_risk_capital_charge``, ``model_risk_buffer``,
        and ``non_modelled_risk_buffer`` -- the fraction of position
        value to be held as regulatory capital.
    total_capital_currency : float
        ``total_capital_charge * position_value``.
    """

    multiplier: float
    scaled_var_charge: float
    latest_var_charge: float
    market_risk_capital_charge: float
    model_risk_buffer: float
    non_modelled_risk_buffer: float
    total_capital_charge: float
    total_capital_currency: float


def compute_regulatory_capital(
    daily_var_history: pd.Series,
    n_exceptions_250d: int,
    position_value: float,
    model_risk_buffer_pct: float = 0.0,
    non_modelled_risk_buffer_pct: float = 0.0,
    window: int = 60,
) -> RegulatoryCapitalResult:
    """Convert a VaR forecast history into a full regulatory capital
    charge, per the Basel/IOSCO framework.

    Implements the standard formula for market risk capital under the
    internal models approach:

    ``Market Risk Charge = max(VaR_latest, multiplier * mean(VaR_last_60))``

    then adds explicit buffers for risks the VaR model does not capture,
    exactly as IOSCO's 1999 guidance specifies: "two types of explicit
    buffers should be introduced into the capital calculation: a cushion
    against model risks...[and] a cushion for operational risk and other
    non-modelled risks."

    Parameters
    ----------
    daily_var_history : pandas.Series
        Trailing history of daily 1-day VaR forecasts (positive
        fractions), at least ``window`` observations long, most recent
        last.
    n_exceptions_250d : int
        Number of backtesting exceptions in the trailing 250 days (see
        :func:`risk_model.backtesting.rolling_var_backtest`), used to
        look up the multiplier via :func:`basel_capital_multiplier`.
    position_value : float
        Current market value of the position/portfolio being capitalized.
    model_risk_buffer_pct : float, optional
        Additive buffer, as a fraction of position value, for risks the
        VaR model may understate (event risk, concentration,
        illiquidity). Default 0.0 -- the firm/supervisor must set this
        based on portfolio-specific judgement; there is no universal
        formula (IOSCO 1999 explicitly declines to prescribe one).
    non_modelled_risk_buffer_pct : float, optional
        Additive buffer, as a fraction of position value, for risks
        entirely outside VaR's scope (operational, legal). Default 0.0,
        with the same caveat as above.
    window : int, optional
        Number of trailing days to average for the scaled VaR charge.
        Default 60 (the Basel standard).

    Returns
    -------
    RegulatoryCapitalResult

    Raises
    ------
    ValueError
        If ``daily_var_history`` has fewer than ``window`` observations,
        or if any input is negative.
    """
    if len(daily_var_history) < window:
        raise ValueError(
            f"Need at least {window} days of VaR history, got {len(daily_var_history)}."
        )
    if position_value < 0:
        raise ValueError("position_value must be non-negative.")
    if model_risk_buffer_pct < 0 or non_modelled_risk_buffer_pct < 0:
        raise ValueError("Buffers must be non-negative.")

    multiplier = basel_capital_multiplier(n_exceptions_250d)
    avg_var_60d = float(daily_var_history.tail(window).mean())
    scaled_var_charge = multiplier * avg_var_60d
    latest_var_charge = float(daily_var_history.iloc[-1])
    market_risk_capital_charge = max(latest_var_charge, scaled_var_charge)

    total_capital_charge = (
        market_risk_capital_charge + model_risk_buffer_pct + non_modelled_risk_buffer_pct
    )

    return RegulatoryCapitalResult(
        multiplier=multiplier,
        scaled_var_charge=scaled_var_charge,
        latest_var_charge=latest_var_charge,
        market_risk_capital_charge=market_risk_capital_charge,
        model_risk_buffer=model_risk_buffer_pct,
        non_modelled_risk_buffer=non_modelled_risk_buffer_pct,
        total_capital_charge=total_capital_charge,
        total_capital_currency=total_capital_charge * position_value,
    )


@dataclass(frozen=True)
class ModelRecognitionChecklist:
    """Self-assessment checklist against IOSCO's (1999) Eight-Point
    Framework for supervisory recognition of an internal market risk
    model.

    This does not automate a supervisor's judgement -- IOSCO is explicit
    that qualitative standards (personnel competence, internal audit
    independence, board-level oversight) require human assessment and
    cannot be reduced to a formula. Rather, this is a structured
    reminder of the areas IOSCO expects to be evidenced before a model
    is fit for regulatory reliance, so that quantitative work (VaR,
    backtesting, stress testing) is not mistaken for the whole of model
    validation.

    Attributes
    ----------
    integrated_into_risk_management : bool
        Is the model actually used for day-to-day risk management (not
        built solely to minimize regulatory capital)?
    parameters_approved_by_supervisor : bool
        Are holding period, confidence level, and historical observation
        window documented and agreed with the supervisor?
    backtesting_in_place : bool
        Is a regular backtesting programme running, with results
        reaching senior management (see :mod:`risk_model.backtesting`)?
    stress_testing_in_place : bool
        Is a stress-testing programme running that is *not* limited to
        the VaR model's own scope (see
        :mod:`risk_model.stress_testing`)?
    independent_risk_function : bool
        Is model validation and risk reporting organizationally
        independent of the trading desk?
    adequate_resources : bool
        Does the firm have sufficient skilled staff in risk management
        and internal audit to operate and challenge the model?
    capital_buffers_defined : bool
        Are model-risk and non-modelled-risk capital buffers explicitly
        defined (see :func:`compute_regulatory_capital`)?
    board_level_oversight : bool
        Has senior management/the board approved the model's use and
        continued to monitor it?
    """

    integrated_into_risk_management: bool = False
    parameters_approved_by_supervisor: bool = False
    backtesting_in_place: bool = False
    stress_testing_in_place: bool = False
    independent_risk_function: bool = False
    adequate_resources: bool = False
    capital_buffers_defined: bool = False
    board_level_oversight: bool = False

    def outstanding_items(self) -> list[str]:
        """Return the human-readable labels of unmet checklist items."""
        labels = {
            "integrated_into_risk_management": "Model integrated into day-to-day risk management",
            "parameters_approved_by_supervisor": "VaR parameters (holding period, confidence level, window) approved by supervisor",
            "backtesting_in_place": "Regular backtesting programme in place",
            "stress_testing_in_place": "Stress testing programme in place (beyond VaR model scope)",
            "independent_risk_function": "Risk management independent of trading desk",
            "adequate_resources": "Adequate skilled resources in risk management and internal audit",
            "capital_buffers_defined": "Model-risk and non-modelled-risk capital buffers defined",
            "board_level_oversight": "Board / senior management oversight of model use",
        }
        return [label for field, label in labels.items() if not getattr(self, field)]

    def is_ready_for_recognition(self) -> bool:
        """``True`` only if every checklist item is satisfied.

        Note this indicates *readiness to apply*, not supervisory
        approval -- per IOSCO 1999, actual recognition remains a
        case-by-case supervisory judgement that this checklist cannot
        substitute for.
        """
        return len(self.outstanding_items()) == 0
