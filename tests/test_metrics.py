"""Tests for error metrics module.

Validates MSE, MAD, proportional bias, std, and compare_estimators table.
"""

import numpy as np
import pandas as pd
import pytest

from src.metrics import (
    compute_mse,
    compute_mad,
    compute_proportional_bias,
    compute_std,
    compare_estimators,
)


def make_series(values, name="s"):
    idx = pd.date_range("2020-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=idx, name=name)


# ---------------------------------------------------------------------------
# MSE
# ---------------------------------------------------------------------------

def test_mse_zero_when_perfect():
    s = make_series([1.0, 2.0, 3.0])
    assert compute_mse(s, s) == pytest.approx(0.0)


def test_mse_known_value():
    est = make_series([1.0, 2.0, 3.0])
    bench = make_series([1.5, 2.5, 3.5])
    assert compute_mse(est, bench) == pytest.approx(0.25)


def test_mse_non_negative():
    rng = np.random.default_rng(0)
    est = make_series(rng.random(100))
    bench = make_series(rng.random(100))
    assert compute_mse(est, bench) >= 0


def test_mse_nan_dropped():
    est = make_series([1.0, np.nan, 3.0])
    bench = make_series([1.0, 2.0, 3.0])
    # NaN dropped: only (1-1)^2 and (3-3)^2 remain => MSE=0
    assert compute_mse(est, bench) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# MAD
# ---------------------------------------------------------------------------

def test_mad_zero_when_perfect():
    s = make_series([0.1, 0.2, 0.3])
    assert compute_mad(s, s) == pytest.approx(0.0)


def test_mad_known_value():
    est = make_series([1.0, 2.0, 3.0])
    bench = make_series([1.5, 2.5, 3.5])
    assert compute_mad(est, bench) == pytest.approx(0.5)


def test_mad_non_negative():
    rng = np.random.default_rng(1)
    est = make_series(rng.random(50))
    bench = make_series(rng.random(50))
    assert compute_mad(est, bench) >= 0


# ---------------------------------------------------------------------------
# Proportional bias
# ---------------------------------------------------------------------------

def test_prop_bias_zero_when_equal():
    s = make_series([1.0, 2.0, 3.0])
    assert compute_proportional_bias(s, s) == pytest.approx(0.0)


def test_prop_bias_positive_overestimate():
    est = make_series([2.0, 4.0, 6.0])
    bench = make_series([1.0, 2.0, 3.0])
    # mean(est/bench - 1) = mean(2-1) = 1.0
    assert compute_proportional_bias(est, bench) == pytest.approx(1.0)


def test_prop_bias_negative_underestimate():
    est = make_series([0.5, 1.0])
    bench = make_series([1.0, 2.0])
    # mean(0.5, 0.5) - 1 = -0.5
    assert compute_proportional_bias(est, bench) == pytest.approx(-0.5)


def test_prop_bias_excludes_zero_benchmark():
    est = make_series([1.0, 2.0])
    bench = make_series([0.0, 2.0])
    # Only second pair used: 2/2 - 1 = 0
    assert compute_proportional_bias(est, bench) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Std
# ---------------------------------------------------------------------------

def test_std_known_value():
    s = make_series([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
    expected = float(pd.Series([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]).std(ddof=1))
    assert compute_std(s) == pytest.approx(expected)


def test_std_non_negative():
    rng = np.random.default_rng(2)
    s = make_series(rng.random(50))
    assert compute_std(s) >= 0


def test_std_single_value_nan():
    s = make_series([1.0])
    # ddof=1 with single obs is undefined
    result = compute_std(s)
    assert np.isnan(result)


# ---------------------------------------------------------------------------
# compare_estimators
# ---------------------------------------------------------------------------

def test_compare_estimators_returns_dataframe():
    bench = make_series(np.abs(np.random.randn(50)) * 0.01)
    estimators = {
        "CC": bench * 1.5,
        "GK": bench * 1.1,
        "PK": bench * 1.2,
    }
    result = compare_estimators(estimators, bench)
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {"Estimator", "MSE", "MAD", "Prop.Bias", "Std.Dev"}
    assert len(result) == 3


def test_compare_estimators_sorted_by_mse():
    bench = make_series(np.ones(50) * 0.01)
    estimators = {
        "Bad": bench * 2.0,   # large MSE
        "Good": bench * 1.01,  # small MSE
    }
    result = compare_estimators(estimators, bench)
    assert result.iloc[0]["Estimator"] == "Good"
    assert result.iloc[1]["Estimator"] == "Bad"


def test_compare_estimators_metrics_in_range():
    rng = np.random.default_rng(3)
    bench = make_series(np.abs(rng.normal(0.01, 0.005, 100)))
    est = make_series(np.abs(rng.normal(0.01, 0.005, 100)))
    result = compare_estimators({"est": est}, bench)
    assert result["MSE"].iloc[0] >= 0
    assert result["MAD"].iloc[0] >= 0
    assert result["Std.Dev"].iloc[0] >= 0
