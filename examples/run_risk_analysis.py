"""
End-to-end example: apply the `risk_model` package to TPS (Tien Phong
Securities) historical price data.

Usage
-----
    python examples/run_tps_analysis.py path/to/Tien_Phong_Securities_Stock_Price_History.csv

This script reproduces, via the library API, the full analysis workflow:
descriptive statistics -> VaR (3 methods) + Expected Shortfall ->
backtesting -> stress testing -> GARCH(1,1) volatility forecasting.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow running without install

from risk_model.backtesting import (
    basel_traffic_light,
    conditional_coverage_test,
    kupiec_pof_test,
    pit_backtest, # pyright: ignore[reportUnknownVariableType]
    pit_backtest_for_garch, # pyright: ignore[reportUnknownVariableType]
    rolling_var_backtest, # pyright: ignore[reportUnknownVariableType]
)
from risk_model.data_loader import load_price_history
from risk_model.regulatory_capital import (
    ModelRecognitionChecklist,
    basel_capital_multiplier,
    compute_regulatory_capital,
)
from risk_model.returns import compute_log_returns, descriptive_stats
from risk_model.stress_testing import (
    IndustryCapitalFramework,
    historical_scenario_stress_test,
    hypothetical_shock_test,
    reverse_stress_test,
    standard_deviation_shock_test,
    ReverseStressStatus,
)
from risk_model.value_at_risk import (
    StudentTVaRResult,
    liquidity_adjusted_var,
    scale_var_horizon,
    summarize_var,
    var_cornish_fisher,
    var_historical,
    var_historical_multiday,
    var_student_t,
)
from risk_model.volatility import EWMAVolatility, GARCH11


def section(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def _print_student_t_var(result, label: str = "Student-t VaR") -> None: # pyright: ignore[reportUnknownParameterType, reportMissingParameterType]
    if isinstance(result, StudentTVaRResult):
        print(f"  {label:<20s}: {result.var:.2%}  (nu={result.nu:.2f}, reliable={result.reliable})")
        if result.warning:
            print(f"    WARNING: {result.warning}")
    else:
        print(f"  {label:<20s}: {result:.2%}")


def main(csv_path: str, industry: str = "securities") -> None:
    df = load_price_history(csv_path)
    returns = compute_log_returns(df["close"])
    dates = df["date"].iloc[1:].reset_index(drop=True)
    last_price = float(df["close"].iloc[-1])

    # ---- Level 1: Descriptive statistics -------------------------------
    section("LEVEL 1 -- Descriptive Statistics")
    stats = descriptive_stats(returns)
    print(f"Observations           : {stats.n_obs}")
    print(f"Annualized return       : {stats.annualized_return:.2%}")
    print(f"Annualized volatility   : {stats.annualized_volatility:.2%}")
    print(f"Excess kurtosis         : {stats.excess_kurtosis:.3f}  (fat tails if > 0)")
    print(f"Jarque-Bera p-value     : {stats.jarque_bera_pvalue:.4f}  (normality rejected if < 0.05)")

    # ---- Level 2: Value at Risk ------------------------------------------
    section("LEVEL 2 -- Value at Risk (VaR) and Expected Shortfall")
    recent_window = returns.tail(250)
    for cl in (0.95, 0.99):
        report = summarize_var(recent_window, confidence_level=cl)
        currency = report.to_currency(last_price)
        print(f"\n--- Confidence level {cl:.0%} ---")
        print(f"Parametric VaR   : {report.parametric:.2%}  ({currency['parametric']:,.0f} VND/share)")
        print(f"Historical VaR   : {report.historical:.2%}  ({currency['historical']:,.0f} VND/share)")
        print(f"Monte Carlo VaR  : {report.monte_carlo:.2%}  ({currency['monte_carlo']:,.0f} VND/share)")
        print(f"Expected Shortfall: {report.expected_shortfall:.2%}  ({currency['expected_shortfall']:,.0f} VND/share)")

    var_99_hist = var_historical(recent_window, confidence_level=0.99)
    var_10d_scaled = scale_var_horizon(var_99_hist, horizon_days=10)
    var_10d_direct = var_historical_multiday(returns.tail(500), horizon_days=10, confidence_level=0.99)
    print(f"\n10-day VaR (99%, sqrt-time scaling)      : {var_10d_scaled:.2%}")
    print(f"10-day VaR (99%, direct FRTB-style)       : {var_10d_direct:.2%}")
    print(f"  -> gap: {abs(var_10d_direct - var_10d_scaled):.2%} points (sqrt-T rule reliability check)")

    print(f"\nFat-tail-aware VaR (99%) comparison:")
    student_t_var = var_student_t(recent_window, 0.99)
    _print_student_t_var(student_t_var, label="Student-t VaR")
    print(f"  Cornish-Fisher VaR  : {var_cornish_fisher(recent_window, 0.99):.2%}")

    # Liquidity-Adjusted VaR (LVaR): market-risk VaR plus a spread + market-
    # impact cost, for an illustrative position size. The CSV data source
    # has no intraday bid-ask quotes, so the spread is a placeholder
    # assumption (typical VN small/mid-cap spread) -- treat as illustrative.
    illustrative_position_shares = 500_000
    adtv_60d = float(df["volume"].tail(60).mean())
    print(f"\nLiquidity-Adjusted VaR (LVaR), illustrative position of "
          f"{illustrative_position_shares:,} shares:")
    print(f"  60-day Average Daily Volume (ADTV): {adtv_60d:,.0f} shares")
    for cl in (0.95, 0.99):
        market_var = var_historical(recent_window, confidence_level=cl)
        lvar = liquidity_adjusted_var(
            var_market=market_var,
            price=last_price,
            position_shares=illustrative_position_shares,
            avg_daily_volume=adtv_60d,
            bid_ask_spread_pct=0.01,  # placeholder assumption -- see note above
        )
        print(f"  --- {cl:.0%} confidence ---")
        print(f"    Market VaR     : {lvar['market_var_pct']:.2%}")
        print(f"    + Spread cost  : {lvar['spread_cost_pct']:.2%}")
        print(f"    + Impact cost  : {lvar['impact_cost_pct']:.2%}")
        print(f"    = LVaR total   : {lvar['lvar_pct']:.2%}  ({lvar['lvar_currency']:,.0f} VND)")

    # ---- Level 3: Backtesting -------------------------------------------
    section("LEVEL 3 -- VaR Backtesting")
    backtest = rolling_var_backtest(
        returns, dates, var_fn=var_historical, window=250, confidence_level=0.99
    )
    print(f"Forecast days       : {backtest.n_obs}")
    print(f"Exceptions          : {backtest.n_exceptions} (rate {backtest.exception_rate:.2%}, "
          f"expected {backtest.expected_rate:.2%})")

    kupiec = kupiec_pof_test(backtest)
    print(f"Kupiec POF test     : LR={kupiec.likelihood_ratio:.3f}, p-value={kupiec.p_value:.3f}, "
          f"reject model = {kupiec.reject_null}")

    cc = conditional_coverage_test(backtest)
    print(f"Christoffersen independence test : p-value={cc.p_value_independence:.4f}, "
          f"reject independence = {cc.reject_independence}")
    print(f"Combined Conditional Coverage    : p-value={cc.p_value_conditional_coverage:.4f}, "
          f"reject model = {cc.reject_conditional_coverage}")
    if cc.reject_independence:
        print("  -> WARNING: exceptions are clustering in time, even though Kupiec alone did not flag it.")

    # PIT / Kolmogorov-Smirnov test using the FULL forecast distribution,
    # not just the 99th percentile -- per IOSCO (1999) Appendix 1 guidance
    # that this "increases greatly the power of the test."
    roll_mean = returns.rolling(250).mean().shift(1).dropna()
    roll_std = returns.rolling(250).std().shift(1).dropna()
    realized_aligned = returns.loc[roll_mean.index].reset_index(drop=True)
    pit = pit_backtest(realized_aligned, roll_mean.reset_index(drop=True), roll_std.reset_index(drop=True))
    print(f"\nPIT / Kolmogorov-Smirnov test (full-distribution backtest, IOSCO 1999):")
    print(f"  N obs={pit.n_obs}, KS stat={pit.ks_statistic:.4f}, p-value={pit.p_value:.4f}, "
          f"reject model = {pit.reject_null}")
    if pit.reject_null and not kupiec.reject_null:
        print("  -> NOTE: Kupiec (tail-only) did not reject the model, but the full-distribution")
        print("     PIT test does -- exactly the added diagnostic power IOSCO's guidance describes.")

    recent_250_exceptions = int(backtest.exceptions.tail(250).sum())
    zone = basel_traffic_light(recent_250_exceptions)
    print(f"Basel Traffic Light : {recent_250_exceptions} exceptions in last 250 days -> {zone.value} zone")

    # ---- Level 4: Stress testing -----------------------------------------
    section("LEVEL 4 -- Stress Testing")
    scenarios = historical_scenario_stress_test(df["close"], df["date"], last_price, windows=(5, 20))
    for s in scenarios:
        print(f"{s.label:55s} {s.shock_return:+.2%}  ->  {s.shocked_price:,.0f} VND")

    print()
    for s in hypothetical_shock_test(last_price):
        print(f"{s.label:25s}  ->  {s.shocked_price:,.0f} VND")

    print("\nReverse stress test (illustrative capital figures):")
    framework = IndustryCapitalFramework.SECURITIES_FIRM_VN if industry == "securities" else IndustryCapitalFramework.GENERIC_CORPORATE
    if industry == "securities":
        print("  NOTE: using the Vietnam securities-firm capital framework (180% threshold).")
    else:
        print("  NOTE: using a generic corporate capital framework. No universal 180% threshold is assumed.")
    rst = reverse_stress_test(
        current_price=last_price,
        position_shares=500_000,
        equity_capital=6_000_000_000,
        other_assets_value=5_700_000_000,
        capital_ratio_threshold=1.80 if framework is IndustryCapitalFramework.SECURITIES_FIRM_VN else 1.30,
        framework=framework,
    )
    print(f"  Current capital ratio     : {rst.current_capital_ratio:.1%}")
    print(f"  Regulatory threshold      : {rst.capital_ratio_threshold:.0%}")
    print(f"  Status                    : {rst.status.value}")
    if rst.status == ReverseStressStatus.BREACHABLE:
        print(f"  Breaking shock            : {rst.breaking_shock:.2%}")
        print(f"  Breaking price            : {rst.breaking_price:,.0f} VND")
    print(f"  Interpretation            : {rst.summary()}")

    print("\nStandard-deviation shock test (IOSCO 1999, Appendix 2 example):")
    for s in standard_deviation_shock_test(recent_window, last_price, std_multiples=(3, 5, 10)):
        print(f"  {s.label:40s} {s.shock_return:+.2%}  ->  {s.shocked_price:,.0f} VND")

    # ---- Level 5: GARCH(1,1) volatility ------------------------------------
    section("LEVEL 5 -- GARCH(1,1) Volatility Forecasting")
    garch = GARCH11().fit(returns)
    p = garch.params_
    print(f"alpha (ARCH)        : {p.alpha:.4f}") # pyright: ignore[reportOptionalMemberAccess]
    print(f"beta (GARCH)        : {p.beta:.4f}") # pyright: ignore[reportOptionalMemberAccess]
    print(f"alpha + beta        : {p.persistence:.4f}  (persistence)") # pyright: ignore[reportOptionalMemberAccess]
    print(f"Long-run volatility : {(p.long_run_variance * 252) ** 0.5 / 100:.2%}") # pyright: ignore[reportOptionalMemberAccess]

    forecast = garch.forecast_volatility(horizon=20) # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    print(f"Volatility forecast : day 1 = {forecast[0]:.2%}, day 20 = {forecast[-1]:.2%}")

    garch_var_99 = garch.var_forecast(confidence_level=0.99)
    print(f"GARCH-based 1-day VaR (99%): {garch_var_99:.2%}  ({garch_var_99 * last_price:,.0f} VND/share)")
    garch_pit = pit_backtest_for_garch(garch, returns)
    print(f"GARCH PIT / KS test      : KS={garch_pit.ks_statistic:.4f}, p-value={garch_pit.p_value:.4f}, reject={garch_pit.reject_null}")
    if garch_pit.reject_null:
        print("  -> WARNING: GARCH(1,1) model with Normal innovations is rejected by the PIT test; conditional volatility alone does not fully capture fat tails.")

    ewma = EWMAVolatility().fit(returns)
    ewma_vol = ewma.annualized_volatility() # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]
    print(f"EWMA (RiskMetrics) current annualized volatility: {ewma_vol[-1]:.2%}")

    # ---- Level 6: Regulatory Capital & Model Governance (IOSCO 1999) ------
    section("LEVEL 6 -- Regulatory Capital & Model Governance (IOSCO 1999)")
    multiplier = basel_capital_multiplier(recent_250_exceptions)
    print(f"Basel capital multiplier for {recent_250_exceptions} exceptions: {multiplier}")

    position_value = last_price * 500_000
    var_history_90d = backtest.var_forecast.tail(90)
    capital = compute_regulatory_capital(
        daily_var_history=var_history_90d,
        n_exceptions_250d=recent_250_exceptions,
        position_value=position_value,
        model_risk_buffer_pct=0.02,       # illustrative -- firm/supervisor must set based on judgement
        non_modelled_risk_buffer_pct=0.01,  # illustrative -- operational/legal risk buffer
    )
    print(f"Latest VaR charge          : {capital.latest_var_charge:.2%}")
    print(f"Scaled VaR charge (60d avg): {capital.scaled_var_charge:.2%}")
    print(f"Market risk capital charge : {capital.market_risk_capital_charge:.2%}")
    print(f"+ Model risk buffer        : {capital.model_risk_buffer:.2%}")
    print(f"+ Non-modelled risk buffer : {capital.non_modelled_risk_buffer:.2%}")
    print(f"= TOTAL regulatory capital : {capital.total_capital_charge:.2%} "
          f"({capital.total_capital_currency:,.0f} VND)")

    print("\nIOSCO Eight-Point model recognition checklist (illustrative status):")
    checklist = ModelRecognitionChecklist(
        integrated_into_risk_management=True,
        backtesting_in_place=True,
        stress_testing_in_place=True,
    )
    print(f"Ready for supervisory recognition? {checklist.is_ready_for_recognition()}")
    print("Outstanding items:")
    for item in checklist.outstanding_items():
        print(f"  - {item}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the TPS risk-model analysis on an OHLCV price history CSV.")
    parser.add_argument("csv_path", help="Path to the input CSV file.")
    parser.add_argument(
        "--industry",
        choices=("securities", "generic"),
        default="securities",
        help="Capital framework to use for the reverse-stress section. Securities firms may use the 180% VN rule; generic corporates should not silently inherit it.",
    )
    args = parser.parse_args()
    main(args.csv_path, industry=args.industry)
