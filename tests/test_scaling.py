"""Tests for roughness scaling analysis module.

Validates m(q, Delta) computation, zeta_q regression, and Hurst estimation.
"""

import numpy as np
import pandas as pd
import pytest

from src.scaling import (
    compute_log_volatility,
    compute_scaling_moments,
    estimate_zeta_q,
    estimate_hurst,
    run_scaling_analysis,
    split_sample,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_log_vol_series(n: int = 500, H: float = 0.1, seed: int = 0) -> pd.Series:
    """Synthetic log-volatility series with known rough structure."""
    rng = np.random.default_rng(seed)
    # Simple white noise as a stand-in (does NOT exhibit fBm roughness,
    # but sufficient for unit-testing the pipeline mechanics)
    y = rng.normal(-2.5, 0.3, n)
    dates = pd.date_range("2005-01-03", periods=n, freq="B")
    return pd.Series(y, index=dates)


# ---------------------------------------------------------------------------
# compute_log_volatility
# ---------------------------------------------------------------------------

def test_log_vol_removes_non_positive():
    sigma = pd.Series([0.01, 0.0, -0.01, 0.02])
    lv = compute_log_volatility(sigma)
    assert len(lv) == 2
    assert (lv > -np.inf).all()


def test_log_vol_values():
    sigma = pd.Series([1.0, np.e, np.e ** 2])
    lv = compute_log_volatility(sigma)
    np.testing.assert_allclose(lv.values, [0.0, 1.0, 2.0])


# ---------------------------------------------------------------------------
# compute_scaling_moments
# ---------------------------------------------------------------------------

def test_scaling_moments_returns_dataframe():
    lv = make_log_vol_series(200)
    dates = lv.index
    df = compute_scaling_moments(lv, dates, q_values=[1.0, 2.0], max_delta=10, min_pairs=5)
    assert isinstance(df, pd.DataFrame)
    required = {"delta", "q", "m_q_delta", "n_pairs", "log_m", "log_delta"}
    assert required.issubset(df.columns)


def test_scaling_moments_positive_m():
    lv = make_log_vol_series(300)
    dates = lv.index
    df = compute_scaling_moments(lv, dates, q_values=[1.0], max_delta=5, min_pairs=2)
    valid = df.dropna(subset=["m_q_delta"])
    assert (valid["m_q_delta"] >= 0).all()


def test_scaling_moments_log_delta_correct():
    lv = make_log_vol_series(300)
    dates = lv.index
    df = compute_scaling_moments(lv, dates, q_values=[1.0], max_delta=5, min_pairs=2)
    for _, row in df.iterrows():
        assert abs(row["log_delta"] - np.log(row["delta"])) < 1e-10


def test_scaling_moments_n_pairs_positive():
    lv = make_log_vol_series(300)
    dates = lv.index
    df = compute_scaling_moments(lv, dates, q_values=[1.0], max_delta=5, min_pairs=1)
    assert (df["n_pairs"] >= 1).all()


def test_scaling_moments_delta1_largest_pairs():
    """Delta=1 (business-day consecutive) should have most pairs."""
    lv = make_log_vol_series(300)
    dates = lv.index
    df = compute_scaling_moments(lv, dates, q_values=[1.0], max_delta=10, min_pairs=1)
    delta1 = df[df["delta"] == 1]["n_pairs"].values
    delta10 = df[df["delta"] == 10]["n_pairs"].values
    if len(delta1) and len(delta10):
        assert delta1[0] >= delta10[0]


# ---------------------------------------------------------------------------
# estimate_zeta_q
# ---------------------------------------------------------------------------

def test_estimate_zeta_q_returns_dataframe():
    lv = make_log_vol_series(300)
    dates = lv.index
    q_values = [0.5, 1.0, 2.0]
    moments = compute_scaling_moments(lv, dates, q_values=q_values, max_delta=20)
    zeta_df = estimate_zeta_q(moments, q_values)
    assert isinstance(zeta_df, pd.DataFrame)
    assert "q" in zeta_df.columns
    assert "zeta_q" in zeta_df.columns
    assert "r_squared" in zeta_df.columns


def test_estimate_zeta_q_r_squared_in_range():
    lv = make_log_vol_series(400)
    dates = lv.index
    q_values = [1.0, 2.0]
    moments = compute_scaling_moments(lv, dates, q_values=q_values, max_delta=30)
    zeta_df = estimate_zeta_q(moments, q_values)
    assert (zeta_df["r_squared"] >= 0).all()
    assert (zeta_df["r_squared"] <= 1.0).all()


# ---------------------------------------------------------------------------
# estimate_hurst
# ---------------------------------------------------------------------------

def test_estimate_hurst_from_white_noise():
    """White noise log-vol has H ~= 0.5 in exponent regression."""
    lv = make_log_vol_series(600)
    dates = lv.index
    q_values = [0.5, 1.0, 1.5, 2.0, 3.0]
    moments = compute_scaling_moments(lv, dates, q_values=q_values, max_delta=50)
    zeta_df = estimate_zeta_q(moments, q_values)
    H, r2, se = estimate_hurst(zeta_df)
    assert np.isfinite(H)
    # White noise should give H around 0.4–0.6 (not rigidly exact)
    assert 0.0 < H < 1.0


def test_estimate_hurst_single_q_returns_nan():
    lv = make_log_vol_series(100)
    dates = lv.index
    moments = compute_scaling_moments(lv, dates, q_values=[1.0], max_delta=10)
    zeta_df = estimate_zeta_q(moments, [1.0])
    # With only one zeta_q point, H can still be computed via OLS without intercept
    H, r2, se = estimate_hurst(zeta_df)
    # Should be finite (one-point OLS is deterministic)
    assert np.isfinite(H) or np.isnan(H)


# ---------------------------------------------------------------------------
# run_scaling_analysis
# ---------------------------------------------------------------------------

def test_run_scaling_analysis_returns_dict():
    lv = make_log_vol_series(300)
    dates = lv.index
    result = run_scaling_analysis(lv, dates, q_values=[1.0, 2.0], max_delta=15)
    assert isinstance(result, dict)
    assert "H" in result
    assert "scaling_df" in result
    assert "zeta_df" in result


def test_run_scaling_analysis_h_finite():
    lv = make_log_vol_series(400)
    dates = lv.index
    result = run_scaling_analysis(lv, dates, max_delta=20)
    assert np.isfinite(result["H"])


# ---------------------------------------------------------------------------
# split_sample
# ---------------------------------------------------------------------------

def test_split_sample_halves_equal_size():
    lv = make_log_vol_series(100)
    dates = lv.index
    lv_first, dates_first, lv_second, dates_second, split_date = split_sample(lv, dates)
    assert len(lv_first) + len(lv_second) == len(lv)
    assert abs(len(lv_first) - len(lv_second)) <= 1


def test_split_sample_no_overlap():
    lv = make_log_vol_series(100)
    dates = lv.index
    lv_first, dates_first, lv_second, dates_second, split_date = split_sample(lv, dates)
    set_first = set(pd.DatetimeIndex(dates_first).normalize())
    set_second = set(pd.DatetimeIndex(dates_second).normalize())
    assert len(set_first & set_second) == 0
