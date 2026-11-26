# Market-Risk-Model

A lightweight, dependency-minimal **market risk analytics library** implementing industry-standard risk measurement techniques used by securities firms, banks, and asset managers worldwide.

Built as a learning + production-style reference implementation for equity market risk management: **Value at Risk (VaR)**, **Expected Shortfall (ES)**, **model backtesting**, **GARCH/EWMA volatility modeling**, and **stress testing** — following the methodologies specified by the Basel Committee, GARP's FRM curriculum, and IOSCO's securities-regulation principles.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)]()
[![License: MIT](https://img.shields.io/badge/license-MIT-green)]()

---

## Table of Contents

- [Why this library](#why-this-library)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Module overview](#module-overview)
- [Methodology](#methodology)
  - [1. Descriptive statistics](#1-descriptive-statistics)
  - [2. Value at Risk](#2-value-at-risk)
  - [3. Backtesting](#3-backtesting)
  - [4. Stress testing](#4-stress-testing)
  - [5. Volatility modeling (EWMA / GARCH)](#5-volatility-modeling-ewma--garch)
- [Design principles](#design-principles)
- [Testing](#testing)
- [Project structure](#project-structure)
- [References](#references)
- [Disclaimer](#disclaimer)

---

## Why this library

Most public VaR tutorials stop at a single formula. Real risk-management practice — as practiced on a securities-firm risk desk and tested under FRM/CFA curricula — requires **all** of the following working together:

1. Multiple VaR methodologies cross-validated against each other (parametric vs. historical vs. Monte Carlo).
2. **Backtesting** the chosen model against realized outcomes (a VaR model that has never been backtested has no regulatory or practical credibility).
3. **Stress testing** to cover scenarios outside the VaR model's estimation window.
4. **Time-varying volatility models** (EWMA, GARCH) because the "assume constant volatility" simplification embedded in basic VaR understates risk during volatility clustering.

This package implements all four in a small, fully type-hinted, unit-tested, documented codebase.

## Installation

```bash
git clone <repo-url>
cd risk_model_project
pip install -e ".[dev,plot]"
```

Or, without installing as a package:

```bash
pip install -r requirements.txt
python examples/run_tps_analysis.py path/to/prices.csv
```

**Requirements:** Python ≥ 3.10, NumPy ≥ 1.24, pandas ≥ 2.0, SciPy ≥ 1.10.

## Quick start

```python
from risk_model.data_loader import load_price_history
from risk_model.returns import compute_log_returns, descriptive_stats
from risk_model.value_at_risk import summarize_var
from risk_model.volatility import GARCH11

# 1. Load & clean OHLCV data
df = load_price_history("TPS_prices.csv")

# 2. Compute log returns
returns = compute_log_returns(df["close"])

# 3. Descriptive risk statistics
stats = descriptive_stats(returns)
print(f"Annualized volatility: {stats.annualized_volatility:.2%}")

# 4. VaR + Expected Shortfall (all 3 methods, one call)
report = summarize_var(returns.tail(250), confidence_level=0.99)
print(f"99% 1-day Historical VaR: {report.historical:.2%}")
print(f"99% 1-day Expected Shortfall: {report.expected_shortfall:.2%}")

# 5. GARCH(1,1) conditional volatility forecast
garch = GARCH11().fit(returns)
print(f"Volatility persistence (alpha+beta): {garch.params_.persistence:.3f}")
print(f"20-day volatility forecast: {garch.forecast_volatility(horizon=20)[-1]:.2%}")
```

Run the full worked example against a real dataset:

```bash
python examples/run_risk_analysis.py examples/sample_data/TPS_prices.csv
```

## Module overview

| Module | Responsibility |
|---|---|
| `risk_model.data_loader` | Parse & validate vendor OHLCV CSV exports into a canonical schema |
| `risk_model.returns` | Log-return computation, descriptive/risk statistics, normality testing |
| `risk_model.value_at_risk` | Parametric (Normal / Student-t / Cornish-Fisher), Historical Simulation (1-day and direct multi-day), Monte Carlo VaR; Expected Shortfall; Liquidity-Adjusted VaR; horizon scaling |
| `risk_model.backtesting` | Rolling out-of-sample VaR backtest, Kupiec POF test, Christoffersen independence & conditional coverage tests, Basel Traffic Light classification |
| `risk_model.volatility` | EWMA (RiskMetrics) and GARCH(1,1) conditional volatility, multi-step forecasting |
| `risk_model.stress_testing` | Max drawdown, historical scenario replay, hypothetical shocks, reverse stress testing |
| `risk_model.portfolio` | Multi-asset Variance-Covariance portfolio VaR, Component/Marginal VaR, correlation-breakdown stress |
| `risk_model.regulatory_capital` | Basel capital multiplier lookup, full VaR-to-capital conversion (multiplier + buffers), IOSCO model-recognition checklist |

## Methodology

### 1. Descriptive statistics

Log returns `r_t = ln(P_t / P_{t-1})` are used throughout (time-additive, better suited to the Brownian-motion assumptions behind parametric VaR and GARCH than simple returns). `descriptive_stats()` reports annualized return/volatility, skewness, **excess kurtosis** (fat-tail indicator), and a **Jarque-Bera normality test** — used to decide whether parametric (Normal) VaR is appropriate for a given asset.

### 2. Value at Risk

Three methodologies are implemented side by side, as covered in the GARP FRM and CFA curricula:

| Method | Assumption | Strength | Weakness |
|---|---|---|---|
| **Parametric (Variance-Covariance)** | Returns ~ Normal(μ, σ) | Fast, analytically simple | Underestimates tail risk for fat-tailed series |
| **Historical Simulation** | None (empirical distribution) | Captures actual fat tails / skew | Requires long, representative history |
| **Monte Carlo** | Simulates from a fitted distribution | Extensible to non-linear payoffs (options) | As good as the fitted distribution |

**Expected Shortfall (ES / CVaR)** — the average loss *conditional on* exceeding VaR — is also provided. Under Basel's **FRTB** (Fundamental Review of the Trading Book), ES at 97.5% confidence has replaced VaR as the primary regulatory capital metric, since ES is a coherent (sub-additive) risk measure and VaR is not.

Multi-day horizons are obtained via the Basel **square-root-of-time rule**: `VaR_h = VaR_1 * sqrt(h)`.

### 3. Backtesting

A VaR model is only as credible as its out-of-sample track record. `rolling_var_backtest()` re-estimates VaR each day on a strictly trailing window (no look-ahead bias) and flags **exceptions** where the realized loss exceeds the forecast. Two standard evaluation tools are provided:

- **Kupiec Proportion-of-Failures (POF) test** — a likelihood-ratio test of whether the observed exception rate is statistically consistent with the model's stated confidence level.
- **Basel Traffic Light** — the supervisory Green / Yellow / Red classification based on exception counts in a trailing 250-day window, which determines the regulatory capital multiplier applied to a firm's internal VaR model.

### 4. Stress testing

VaR describes "normal" conditions by construction. `stress_testing` supplements it with:

- **Maximum drawdown** — the largest peak-to-trough decline actually observed.
- **Historical scenario replay** — applying the worst realized N-day move (e.g. worst 5-day, worst 20-day) to the current position.
- **Hypothetical shocks** — flat regulator-style shocks (e.g. -10%, -20%, -30%) independent of history.

### 5. Volatility modeling (EWMA / GARCH)

Daily returns exhibit **volatility clustering**: large moves cluster together rather than occurring independently. Two models capture this:

- **EWMA (RiskMetrics, λ=0.94)** — exponentially weighted variance recursion, simple and parameter-free (decay factor fixed by convention).
- **GARCH(1,1)** (Bollerslev, 1986) — `σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}`, estimated by Maximum Likelihood. The `α+β` "persistence" parameter indicates how slowly volatility shocks decay; forecasts mean-revert geometrically toward the model's long-run variance.

GARCH-based VaR (`GARCH11.var_forecast()`) combines the time-varying volatility forecast with a normal quantile — more responsive to current market conditions than a fixed 250-day historical window, at the cost of potentially understating risk during a "false calm" before a shock (mitigated by running stress tests alongside it).

## Design principles

This codebase follows conventions used in professional quantitative-finance and data-science engineering:

- **Type hints everywhere** — function signatures are self-documenting and mypy-checkable.
- **NumPy-style docstrings** — every public function/class documents parameters, returns, and (where relevant) the underlying formula and academic reference.
- **Dataclasses for structured results** — `VaRReport`, `BacktestResult`, `KupiecTestResult`, `DrawdownResult`, etc., instead of loose dicts/tuples, so IDEs and type checkers catch mistakes.
- **No look-ahead bias** — backtesting strictly separates the estimation window from the forecast target.
- **No silent failures** — invalid inputs (e.g. confidence level outside (0,1), non-positive prices) raise explicit `ValueError`; unfitted models raise `RuntimeError` rather than returning `None`.
- **Separation of concerns** — data loading, statistics, risk metrics, backtesting, and stress testing are independent modules with no circular dependencies, so each can be tested and reused in isolation.
- **Reproducibility** — all stochastic methods (Monte Carlo VaR) accept an explicit `random_state`.

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

The test suite (31 tests across 5 modules) covers: correctness of return/statistic calculations against known closed-form values, VaR ordering properties (ES ≥ VaR, VaR increases with confidence), Monte Carlo convergence to the parametric solution, Kupiec test behavior on well-specified synthetic data, Basel Traffic Light boundary conditions, GARCH parameter recovery on simulated GARCH-generating-process data, and drawdown/scenario arithmetic on hand-computable fixtures.

## Project structure

```
risk_model_project/
├── risk_model/
│   ├── __init__.py          # public API surface
│   ├── data_loader.py       # CSV ingestion & validation
│   ├── returns.py           # log returns & descriptive stats
│   ├── value_at_risk.py     # VaR (3 methods) + Expected Shortfall
│   ├── backtesting.py       # rolling backtest, Kupiec test, Traffic Light
│   ├── volatility.py        # EWMA + GARCH(1,1)
│   └── stress_testing.py    # drawdown & scenario analysis
├── tests/                   # pytest unit tests (1:1 with modules)
├── examples/
│   └── run_tps_analysis.py  # full worked example on real data
├── pyproject.toml
├── requirements.txt
└── README.md
```

## References

1. Basel Committee on Banking Supervision (BCBS). *Minimum Capital Requirements for Market Risk* (FRTB), 2019.
2. Basel Committee on Banking Supervision. *Supervisory Framework for the Use of Backtesting in Conjunction with the Internal Models Approach to Market Risk Capital Requirements*, 1996.
3. J.P. Morgan / Reuters. *RiskMetrics — Technical Document*, 4th ed., 1996.
4. Jorion, P. *Value at Risk: The New Benchmark for Managing Financial Risk*, 3rd ed., McGraw-Hill, 2007.
5. Kupiec, P. (1995). "Techniques for Verifying the Accuracy of Risk Measurement Models." *Journal of Derivatives*, 3(2), 73–84.
6. Bollerslev, T. (1986). "Generalized Autoregressive Conditional Heteroskedasticity." *Journal of Econometrics*, 31(3), 307–327.
7. Engle, R.F. (1982). "Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation." *Econometrica*, 50(4), 987–1007.
8. IOSCO. *Objectives and Principles of Securities Regulation*, 2017.

## Model limitations & response to peer review

This library underwent an internal peer review against GARP/Basel standards
and Vietnamese securities-market practice. All six findings were assessed as
valid and addressed as follows:

| # | Finding | Resolution |
|---|---|---|
| 1 | The sqrt-time rule (`scale_var_horizon`) assumes i.i.d. normal returns and can misstate multi-day risk when volatility is highly persistent (as evidenced by this library's own GARCH(1,1) fit, alpha+beta approx 0.93 on TPS data) | Added `var_historical_multiday()`, which computes VaR directly from overlapping multi-day returns per the FRTB standard. On the TPS dataset, direct 10-day VaR (32.3%) is materially higher than the sqrt-scaled figure (20.0%) -- a ~12 point understatement, confirming the concern empirically |
| 2 | `var_parametric()` assumes normality despite fat tails (Jarque-Bera rejects normality at p < 0.0001 on TPS returns) | Added `var_student_t()` and `var_cornish_fisher()` as fat-tail-aware alternatives |
| 3 | Kupiec POF testing alone checks exception *frequency* but not *clustering* -- a model can pass Kupiec while failing badly during a crisis if exceptions bunch together | Added `christoffersen_independence_test()` and `conditional_coverage_test()`. On the TPS backtest, Kupiec does not reject the model (p=0.41) but the Christoffersen independence test **does** (p approx 0.0000) -- exceptions visibly cluster in Jun 2021, Oct-Dec 2022, and Mar-Apr 2025, exactly the failure mode the review warned about |
| 4 | The model ignores liquidity risk (bid-ask spread, market impact) | Added `liquidity_adjusted_var()`. Note: the CSV data source has no intraday bid-ask quotes, so spread cost must be supplied externally; market impact uses trading volume as a proxy. Treat this as illustrative, not a calibrated production LVaR |
| 5 | Stress scenarios were static percentage shocks only | Added `reverse_stress_test()`, solving for the shock that breaches a capital-ratio threshold (default 180%, per UBCKNN's financial safety ratio regulation). Correlation breakdown during panics cannot be modeled on a single asset -- see finding 6 / `risk_model.portfolio` |
| 6 | The model runs a single asset; summing single-asset VaRs ignores diversification | Added `risk_model.portfolio` (new module): `portfolio_var()`, Component/Marginal VaR decomposition, and `correlation_breakdown_stress()`. Not demonstrable on the single-stock TPS dataset alone -- requires a multi-asset return panel |

These upgrades move the library from an academic single-asset reference
implementation toward practices used in production risk desks, while
being explicit about what remains simplified (see each function's
docstring for method-specific caveats).

## Alignment with IOSCO's 1999 supervisory guidance

A second review pass compared this library against IOSCO Technical
Committee, *Recognising a Firm's Internal Market Risk Model for the
Purposes of Calculating Required Regulatory Capital: Guidance to
Supervisors* (May 1999) -- the founding international guidance on how
supervisors should evaluate a firm's internal VaR model. Three gaps were
identified and closed:

| Gap vs. IOSCO (1999) | Resolution |
|---|---|
| Backtesting (Kupiec, Christoffersen) only tests the 99th-percentile exception count, which IOSCO notes gives supervisors "only a small number of exceptions from which to draw diagnostic inferences" (Appendix 1, p.18) | Added `backtesting.pit_backtest()`: a Probability Integral Transform + Kolmogorov-Smirnov test using the model's *entire* forecast distribution, exactly as IOSCO recommends to "increase greatly the power of the test." On the TPS backtest, this **rejects** the model (p≈0.0000) even though Kupiec alone did not -- direct empirical confirmation of the added power IOSCO describes |
| No formula converting VaR output into an actual regulatory capital requirement (IOSCO Section I, p.8: "two types of explicit buffers should be introduced...a cushion against model risks...[and] a cushion for operational risk and other non-modelled risks") | Added `regulatory_capital.py`: `basel_capital_multiplier()` (the exact BCBS 1996 plus-factor table, 3.0-4.0) and `compute_regulatory_capital()`, implementing `max(latest VaR, multiplier x 60-day average VaR) + model-risk buffer + non-modelled-risk buffer` |
| Stress testing lacked IOSCO's specifically illustrated method: shocks sized in standard deviations, applied in both directions | Added `stress_testing.standard_deviation_shock_test()`, following IOSCO's own example ("a 10 standard deviation shift...shifted both up and down") |
| Model recognition also depends on qualitative/governance factors (board oversight, independent risk function, adequate resources) that no formula can substitute for | Added `regulatory_capital.ModelRecognitionChecklist`: a structured self-assessment against IOSCO's Eight-Point Framework, explicit that it indicates *readiness to apply*, not a substitute for supervisory judgement |

## Known limitations addressed in v2

The next validation cycle focused on five issues that remained after the initial peer-review / IOSCO upgrades:

- Student-t VaR now detects when the fitted degrees of freedom are too low (`nu < 2.5`) and returns a `StudentTVaRResult` with a clear warning instead of silently overstating tail risk during a one-off extreme event. The caller can explicitly request a fallback method such as Cornish-Fisher.
- Reverse stress testing no longer silently defaults to a 180% securities-firm threshold. The caller must declare a capital framework (`IndustryCapitalFramework`), which prevents accidental misuse of the UBCKNN rule for generic corporate balance sheets.
- GARCH(1,1) output now carries an explicit reliability caveat in the docstring and the example script runs a PIT test after printing the GARCH VaR, warning when the Normal innovation assumption is rejected.
- PIT testing is generalized: `pit_backtest()` accepts a custom `cdf_fn`, and `pit_backtest_student_t()` wraps the Student-t backtest commonly used in model comparison exercises.
- The example workflow now warns on the securities-versus-generic framework choice and highlights the fact that GARCH/Student-t diagnostics should be treated more carefully than a headline VaR number alone.

## Disclaimer

This library is provided for **educational and analytical purposes**. It does not constitute investment advice. Any capital adequacy, margin, or regulatory calculation derived from it should be independently validated by a qualified risk professional before production or regulatory use.
