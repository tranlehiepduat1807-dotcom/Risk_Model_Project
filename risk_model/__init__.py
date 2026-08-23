"""
risk_model
==========

A lightweight, dependency-minimal market risk analytics library implementing
industry-standard risk measurement techniques used in securities firms and
banks worldwide.

Methodology follows internationally recognized standards and references:

- Basel Committee on Banking Supervision (BCBS), *Minimum Capital Requirements
  for Market Risk* (Fundamental Review of the Trading Book, FRTB), 2019.
- Basel Committee, *Supervisory Framework for the Use of Backtesting in
  Conjunction with the Internal Models Approach to Market Risk Capital
  Requirements* (the "Traffic Light" approach), 1996.
- J.P. Morgan / Reuters, *RiskMetrics -- Technical Document*, 4th ed., 1996.
- P. Jorion, *Value at Risk: The New Benchmark for Managing Financial Risk*,
  3rd ed., McGraw-Hill, 2007.
- Kupiec, P. (1995). "Techniques for Verifying the Accuracy of Risk
  Measurement Models." *Journal of Derivatives*, 3(2), 73-84.
- Bollerslev, T. (1986). "Generalized Autoregressive Conditional
  Heteroskedasticity." *Journal of Econometrics*, 31(3), 307-327.
- IOSCO, *Objectives and Principles of Securities Regulation*, 2017.

Modules
-------
data_loader
    Ingestion and cleaning of OHLCV price history into a canonical schema.
returns
    Return computation and descriptive risk statistics.
value_at_risk
    Parametric, Historical Simulation, and Monte Carlo VaR, plus
    Expected Shortfall (CVaR).
backtesting
    Rolling VaR backtesting, Kupiec POF test, Basel Traffic Light
    classification.
volatility
    EWMA (RiskMetrics) and GARCH(1,1) conditional volatility models.
stress_testing
    Drawdown analysis, historical scenario replay, hypothetical shocks,
    and standard-deviation shocks.
regulatory_capital
    Conversion of VaR output into full regulatory capital (Basel
    multiplier + buffers) and an IOSCO model-recognition checklist.

Notes
-----
This library is intended for educational and analytical use. It does not
constitute investment advice, and any capital or regulatory calculation
derived from it should be independently validated before production use.
"""

from importlib.metadata import PackageNotFoundError, version

from risk_model.returns import ReturnSeries, compute_log_returns, descriptive_stats
from risk_model.value_at_risk import (
    StudentTVaRResult,
    expected_shortfall_historical,
    liquidity_adjusted_var,
    var_cornish_fisher,
    var_historical,
    var_historical_multiday,
    var_monte_carlo,
    var_parametric,
    var_student_t,
)
from risk_model.volatility import EWMAVolatility, GARCH11
from risk_model.backtesting import (
    basel_traffic_light,
    christoffersen_independence_test,
    conditional_coverage_test,
    kupiec_pof_test,
    pit_backtest,
    pit_backtest_for_garch,
    pit_backtest_student_t,
    rolling_var_backtest,
)
from risk_model.portfolio import correlation_breakdown_stress, portfolio_var
from risk_model.stress_testing import (
    IndustryCapitalFramework,
    ReverseStressStatus,
    reverse_stress_test,
    standard_deviation_shock_test,
)
from risk_model.regulatory_capital import (
    ModelRecognitionChecklist,
    basel_capital_multiplier,
    compute_regulatory_capital,
)

try:
    __version__ = version("risk-model")
except PackageNotFoundError:  # package not installed, running from source
    __version__ = "0.1.0"

__all__ = [
    "ReturnSeries",
    "compute_log_returns",
    "descriptive_stats",
    "StudentTVaRResult",
    "var_parametric",
    "var_historical",
    "var_historical_multiday",
    "var_monte_carlo",
    "var_student_t",
    "var_cornish_fisher",
    "liquidity_adjusted_var",
    "expected_shortfall_historical",
    "EWMAVolatility",
    "GARCH11",
    "rolling_var_backtest",
    "kupiec_pof_test",
    "christoffersen_independence_test",
    "conditional_coverage_test",
    "pit_backtest",
    "pit_backtest_student_t",
    "pit_backtest_for_garch",
    "basel_traffic_light",
    "portfolio_var",
    "correlation_breakdown_stress",
    "reverse_stress_test",
    "IndustryCapitalFramework",
    "ReverseStressStatus",
    "standard_deviation_shock_test",
    "basel_capital_multiplier",
    "compute_regulatory_capital",
    "ModelRecognitionChecklist",
    "__version__",
]
