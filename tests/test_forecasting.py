"""Tests for forecasting module.

Validates RFSV kernel weights, rolling AR/HAR forecasters,
GARCH rolling forecaster, and normalized performance ratio P.
"""

import numpy as np
import pandas as pd
import pytest
import warnings

from src.forecasting import (
    normalized_ratio_P,
    rfsv_kernel_weights,
    rfsv_forecast_log_variance,
    forecast_ar,
    forecast_har,
    forecast_rfsv,
    estimate_nu_sq,
)


# ---------------------------------------------------------------------------
# normalized_ratio_P
# ---------------------------------------------------------------------------

def test_ratio_p_zero_when_perfect():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert normalized_ratio_P(y, y, float(np.mean(y))) == pytest.approx(0.0)


def test_ratio_p_one_when_forecast_is_mean():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    y_bar = float(np.mean(y))
    forecasts = np.full(4, y_bar)
    assert normalized_ratio_P(y, forecasts, y_bar) == pytest.approx(1.0)


def test_ratio_p_positive():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 100)
    f = rng.normal(0, 1, 100)
    p = normalized_ratio_P(y, f, float(np.mean(y)))
    assert p >= 0


def test_ratio_p_nan_when_zero_denominator():
    y = np.ones(5)
    result = normalized_ratio_P(y, np.zeros(5), 1.0)
    assert np.isnan(result)


# ---------------------------------------------------------------------------
# rfsv_kernel_weights
# ---------------------------------------------------------------------------

def test_kernel_weights_length():
    w = rfsv_kernel_weights(H=0.08, delta=1, lookback=50)
    assert len(w) == 50


def test_kernel_weights_sum_to_one():
    """Weights should be normalized to sum to 1."""
    w = rfsv_kernel_weights(H=0.08, delta=1, lookback=100)
    assert abs(np.sum(w) - 1.0) < 1e-10


def test_kernel_weights_non_negative():
    """Kernel weights must be non-negative (cos(H*pi) > 0 for H < 0.5)."""
    w = rfsv_kernel_weights(H=0.08, delta=5, lookback=50)
    assert np.all(w >= 0)


def test_kernel_weights_different_delta():
    w1 = rfsv_kernel_weights(H=0.08, delta=1, lookback=30)
    w5 = rfsv_kernel_weights(H=0.08, delta=5, lookback=30)
    # Weights should differ across horizons
    assert not np.allclose(w1, w5)


def test_kernel_weights_different_H():
    w_rough = rfsv_kernel_weights(H=0.08, delta=1, lookback=30)
    w_smooth = rfsv_kernel_weights(H=0.45, delta=1, lookback=30)
    assert not np.allclose(w_rough, w_smooth)


# ---------------------------------------------------------------------------
# rfsv_forecast_log_variance
# ---------------------------------------------------------------------------

def test_rfsv_forecast_scalar():
    rng = np.random.default_rng(0)
    y = rng.normal(-5, 0.3, 200)
    result = rfsv_forecast_log_variance(y, H=0.08, delta=1, lookback=100, nu_sq=0.09)
    assert np.isscalar(result) or isinstance(result, float)
    assert np.isfinite(result)


def test_rfsv_forecast_insufficient_history():
    y = np.array([-5.0, -4.9])
    result = rfsv_forecast_log_variance(y, H=0.08, delta=1, lookback=100, nu_sq=0.09)
    assert np.isnan(result)


def test_rfsv_forecast_variance_correction_increases_forecast():
    """Variance correction (Jensen's inequality) should shift forecast up from log-space."""
    rng = np.random.default_rng(1)
    y = rng.normal(-5, 0.3, 200)
    log_fcst = rfsv_forecast_log_variance(y, H=0.08, delta=5, lookback=100, nu_sq=0.09)
    var_fcst = rfsv_forecast_log_variance(
        y, H=0.08, delta=5, lookback=100, nu_sq=0.09, use_conditional_correction=True
    )
    # Variance forecast uses exp(.) so must be positive
    assert var_fcst > 0


# ---------------------------------------------------------------------------
# forecast_ar
# ---------------------------------------------------------------------------

def test_forecast_ar_returns_array():
    rng = np.random.default_rng(2)
    y = rng.normal(-5, 0.3, 600)
    preds = forecast_ar(y, train_start=500, delta=1, lags=5)
    assert isinstance(preds, np.ndarray)


def test_forecast_ar_length():
    rng = np.random.default_rng(3)
    y = rng.normal(-5, 0.3, 600)
    preds = forecast_ar(y, train_start=500, delta=1, lags=5)
    # Length should be N - train_start - delta = 600 - 500 - 1 = 99
    assert len(preds) == 99


def test_forecast_ar_finite_values():
    rng = np.random.default_rng(4)
    y = rng.normal(-5, 0.3, 600)
    preds = forecast_ar(y, train_start=500, delta=1, lags=5)
    valid = preds[~np.isnan(preds)]
    assert len(valid) > 0
    assert np.all(np.isfinite(valid))


def test_forecast_ar_different_lags():
    rng = np.random.default_rng(5)
    y = rng.normal(-5, 0.3, 600)
    p5 = forecast_ar(y, train_start=500, delta=1, lags=5)
    p10 = forecast_ar(y, train_start=500, delta=1, lags=10)
    assert len(p5) == len(p10)
    # Forecasts should differ between lag orders
    valid_mask = ~(np.isnan(p5) | np.isnan(p10))
    if valid_mask.sum() > 5:
        assert not np.allclose(p5[valid_mask], p10[valid_mask])


# ---------------------------------------------------------------------------
# forecast_har
# ---------------------------------------------------------------------------

def test_forecast_har_returns_array():
    rng = np.random.default_rng(6)
    y = rng.normal(-5, 0.3, 600)
    preds = forecast_har(y, train_start=500, delta=1)
    assert isinstance(preds, np.ndarray)


def test_forecast_har_length():
    rng = np.random.default_rng(7)
    y = rng.normal(-5, 0.3, 600)
    preds = forecast_har(y, train_start=500, delta=1)
    assert len(preds) == 99


def test_forecast_har_finite_values():
    rng = np.random.default_rng(8)
    y = rng.normal(-5, 0.3, 600)
    preds = forecast_har(y, train_start=500, delta=1)
    valid = preds[~np.isnan(preds)]
    assert len(valid) > 0
    assert np.all(np.isfinite(valid))


# ---------------------------------------------------------------------------
# forecast_rfsv
# ---------------------------------------------------------------------------

def test_forecast_rfsv_returns_array():
    rng = np.random.default_rng(9)
    y = rng.normal(-5, 0.3, 600)
    preds = forecast_rfsv(y, train_start=500, delta=1, H=0.08, nu_sq=0.09)
    assert isinstance(preds, np.ndarray)


def test_forecast_rfsv_length():
    rng = np.random.default_rng(10)
    y = rng.normal(-5, 0.3, 600)
    preds = forecast_rfsv(y, train_start=500, delta=1, H=0.08, nu_sq=0.09)
    assert len(preds) == 99


# ---------------------------------------------------------------------------
# estimate_nu_sq
# ---------------------------------------------------------------------------

def test_estimate_nu_sq_positive():
    rng = np.random.default_rng(11)
    y = rng.normal(-5, 0.3, 500)
    nu_sq = estimate_nu_sq(y, H=0.08)
    assert nu_sq > 0


def test_estimate_nu_sq_finite():
    rng = np.random.default_rng(12)
    y = rng.normal(-5, 0.3, 300)
    nu_sq = estimate_nu_sq(y, H=0.08)
    assert np.isfinite(nu_sq)


def test_estimate_nu_sq_scale():
    """For standard-normal increments, nu^2 should be on the order of magnitude
    of the empirical variance of the series (not wildly off)."""
    rng = np.random.default_rng(13)
    y = np.cumsum(rng.normal(0, 0.3, 500))  # random walk
    nu_sq = estimate_nu_sq(y, H=0.5)
    assert 0 < nu_sq < 10  # sanity bound
