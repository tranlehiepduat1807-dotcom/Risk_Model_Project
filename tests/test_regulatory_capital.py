"""Unit tests for risk_model.regulatory_capital."""

import numpy as np
import pandas as pd
import pytest

from risk_model.regulatory_capital import (
    ModelRecognitionChecklist,
    basel_capital_multiplier,
    compute_regulatory_capital,
)


@pytest.mark.parametrize(
    "n_exceptions,expected_multiplier",
    [
        (0, 3.0),
        (4, 3.0),
        (5, 3.40),
        (6, 3.50),
        (7, 3.65),
        (8, 3.75),
        (9, 3.85),
        (10, 4.0),
        (25, 4.0),
    ],
)
def test_basel_capital_multiplier_table(n_exceptions, expected_multiplier):
    assert basel_capital_multiplier(n_exceptions) == pytest.approx(expected_multiplier)


def test_basel_capital_multiplier_rejects_negative():
    with pytest.raises(ValueError):
        basel_capital_multiplier(-1)


def test_basel_capital_multiplier_monotonic():
    values = [basel_capital_multiplier(n) for n in range(0, 15)]
    assert all(values[i] <= values[i + 1] for i in range(len(values) - 1))


@pytest.fixture
def var_history():
    rng = np.random.default_rng(0)
    return pd.Series(np.abs(rng.normal(0.05, 0.01, 90)))  # 90 days of daily VaR forecasts


def test_compute_regulatory_capital_uses_max_of_latest_and_scaled(var_history):
    result = compute_regulatory_capital(
        daily_var_history=var_history, n_exceptions_250d=0, position_value=1_000_000
    )
    expected_scaled = result.multiplier * var_history.tail(60).mean()
    expected_latest = var_history.iloc[-1]
    assert result.market_risk_capital_charge == pytest.approx(max(expected_scaled, expected_latest))


def test_compute_regulatory_capital_adds_buffers(var_history):
    base = compute_regulatory_capital(var_history, 0, 1_000_000)
    with_buffers = compute_regulatory_capital(
        var_history, 0, 1_000_000, model_risk_buffer_pct=0.01, non_modelled_risk_buffer_pct=0.005
    )
    assert with_buffers.total_capital_charge == pytest.approx(
        base.market_risk_capital_charge + 0.01 + 0.005
    )


def test_compute_regulatory_capital_currency_conversion(var_history):
    result = compute_regulatory_capital(var_history, 0, position_value=2_000_000)
    assert result.total_capital_currency == pytest.approx(result.total_capital_charge * 2_000_000)


def test_compute_regulatory_capital_higher_multiplier_for_more_exceptions(var_history):
    green = compute_regulatory_capital(var_history, 0, 1_000_000)
    red = compute_regulatory_capital(var_history, 15, 1_000_000)
    assert red.multiplier > green.multiplier
    assert red.total_capital_charge >= green.total_capital_charge


def test_compute_regulatory_capital_requires_enough_history():
    short_history = pd.Series(np.full(10, 0.05))
    with pytest.raises(ValueError):
        compute_regulatory_capital(short_history, 0, 1_000_000)


def test_compute_regulatory_capital_rejects_negative_inputs(var_history):
    with pytest.raises(ValueError):
        compute_regulatory_capital(var_history, 0, position_value=-1)
    with pytest.raises(ValueError):
        compute_regulatory_capital(var_history, 0, 1_000_000, model_risk_buffer_pct=-0.01)


def test_model_recognition_checklist_defaults_incomplete():
    checklist = ModelRecognitionChecklist()
    assert not checklist.is_ready_for_recognition()
    assert len(checklist.outstanding_items()) == 8


def test_model_recognition_checklist_complete():
    checklist = ModelRecognitionChecklist(
        integrated_into_risk_management=True,
        parameters_approved_by_supervisor=True,
        backtesting_in_place=True,
        stress_testing_in_place=True,
        independent_risk_function=True,
        adequate_resources=True,
        capital_buffers_defined=True,
        board_level_oversight=True,
    )
    assert checklist.is_ready_for_recognition()
    assert checklist.outstanding_items() == []


def test_model_recognition_checklist_partial():
    checklist = ModelRecognitionChecklist(integrated_into_risk_management=True, backtesting_in_place=True)
    assert not checklist.is_ready_for_recognition()
    outstanding = checklist.outstanding_items()
    assert len(outstanding) == 6
    assert "Board / senior management oversight of model use" in outstanding
