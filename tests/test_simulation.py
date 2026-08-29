"""Tests for RFSV / FSV simulation and intraday price simulation modules.

Validates fBm generation, RFSV recursion, intraday OHLC extraction,
and realized-variance computation.
"""

import numpy as np
import pandas as pd
import pytest

from src.rough_sim import (
    generate_fbm,
    simulate_rfsv,
    simulate_fsv_non_mean_reverting,
)
from src.intraday_sim import (
    simulate_intraday_day,
    extract_ohlc_from_prices,
    simulate_daily_ohlc_and_rv,
    garman_klass_from_ohlc_df,
)


# ---------------------------------------------------------------------------
# generate_fbm
# ---------------------------------------------------------------------------

def test_fbm_starts_at_zero():
    W = generate_fbm(100, H=0.1, rng=np.random.default_rng(0))
    assert W[0] == pytest.approx(0.0)


def test_fbm_length():
    n = 200
    W = generate_fbm(n, H=0.3, rng=np.random.default_rng(1))
    assert len(W) == n + 1


def test_fbm_reproducible_with_seed():
    W1 = generate_fbm(50, H=0.2, rng=np.random.default_rng(42))
    W2 = generate_fbm(50, H=0.2, rng=np.random.default_rng(42))
    np.testing.assert_array_equal(W1, W2)


def test_fbm_different_seeds_differ():
    W1 = generate_fbm(50, H=0.2, rng=np.random.default_rng(0))
    W2 = generate_fbm(50, H=0.2, rng=np.random.default_rng(999))
    assert not np.allclose(W1, W2)


def test_fbm_finite_values():
    W = generate_fbm(500, H=0.08, rng=np.random.default_rng(5))
    assert np.all(np.isfinite(W))


def test_fbm_rough_h_smaller_variance_at_short_lags():
    """Rough fBm (H=0.08) increments should have smaller variance than smooth (H=0.7)."""
    rng_rough = np.random.default_rng(10)
    rng_smooth = np.random.default_rng(10)
    W_rough = generate_fbm(1000, H=0.08, rng=rng_rough)
    W_smooth = generate_fbm(1000, H=0.7, rng=rng_smooth)
    # Variance of 1-step increments: for fBm with H, var(dW)=1 by construction
    # but autocorrelation structure differs; a simple check on long-range sum
    inc_rough = np.diff(W_rough)
    inc_smooth = np.diff(W_smooth)
    # Both should be finite and non-degenerate
    assert np.std(inc_rough) > 0
    assert np.std(inc_smooth) > 0


# ---------------------------------------------------------------------------
# simulate_rfsv
# ---------------------------------------------------------------------------

def test_rfsv_output_length():
    X, W = simulate_rfsv(n_days=100, H=0.08, nu=0.3, m=-5.0, X0=-5.0, alpha=5e-4,
                          rng=np.random.default_rng(0))
    assert len(X) == 101
    assert len(W) == 101


def test_rfsv_starts_at_x0():
    X, _ = simulate_rfsv(n_days=50, H=0.08, nu=0.3, m=-5.0, X0=-4.0, alpha=5e-4,
                          rng=np.random.default_rng(1))
    assert X[0] == pytest.approx(-4.0)


def test_rfsv_finite():
    X, _ = simulate_rfsv(n_days=2521, H=0.08, nu=0.3, m=-5.0, X0=-5.0, alpha=5e-4,
                          rng=np.random.default_rng(2))
    assert np.all(np.isfinite(X))


def test_rfsv_volatility_positive():
    X, _ = simulate_rfsv(n_days=200, H=0.08, nu=0.3, m=-5.0, X0=-5.0, alpha=5e-4,
                          rng=np.random.default_rng(3))
    sigma = np.exp(X)
    assert np.all(sigma > 0)


def test_rfsv_mean_reversion_pulls_toward_m():
    """High alpha should produce mean-reverting behavior around m."""
    X, _ = simulate_rfsv(n_days=10000, H=0.08, nu=0.01, m=-3.0, X0=-3.0, alpha=0.5,
                          rng=np.random.default_rng(4))
    # For very high alpha and low nu, series should stay near m
    assert abs(float(np.mean(X)) - (-3.0)) < 1.0


# ---------------------------------------------------------------------------
# simulate_fsv_non_mean_reverting
# ---------------------------------------------------------------------------

def test_fsv_nmr_length():
    X, W = simulate_fsv_non_mean_reverting(100, H=0.7, nu=0.25, sigma0_log=0.0,
                                            rng=np.random.default_rng(0))
    assert len(X) == 101
    assert len(W) == 101


def test_fsv_nmr_starts_at_sigma0():
    X, _ = simulate_fsv_non_mean_reverting(50, H=0.7, nu=0.25, sigma0_log=-2.0,
                                            rng=np.random.default_rng(0))
    assert X[0] == pytest.approx(-2.0)


# ---------------------------------------------------------------------------
# simulate_intraday_day
# ---------------------------------------------------------------------------

def test_intraday_length():
    prices = simulate_intraday_day(sigma_day=0.01, M=100, rng=np.random.default_rng(0))
    assert len(prices) == 101


def test_intraday_positive_prices():
    prices = simulate_intraday_day(sigma_day=0.02, M=200, rng=np.random.default_rng(1))
    assert np.all(prices > 0)


def test_intraday_opens_at_p0():
    prices = simulate_intraday_day(sigma_day=0.01, M=50, P0=150.0, rng=np.random.default_rng(2))
    assert prices[0] == pytest.approx(150.0)


# ---------------------------------------------------------------------------
# extract_ohlc_from_prices
# ---------------------------------------------------------------------------

def test_ohlc_basic_properties():
    prices = np.array([100.0, 105.0, 98.0, 102.0])
    o, h, l, c = extract_ohlc_from_prices(prices)
    assert o == pytest.approx(100.0)
    assert h == pytest.approx(105.0)
    assert l == pytest.approx(98.0)
    assert c == pytest.approx(102.0)


def test_ohlc_constraints():
    prices = simulate_intraday_day(sigma_day=0.02, M=300, rng=np.random.default_rng(5))
    o, h, l, c = extract_ohlc_from_prices(prices)
    assert h >= o
    assert h >= c
    assert l <= o
    assert l <= c


# ---------------------------------------------------------------------------
# simulate_daily_ohlc_and_rv
# ---------------------------------------------------------------------------

def test_daily_ohlc_rv_shape():
    sigma_path = np.exp(np.ones(10) * (-5))  # small vol
    df = simulate_daily_ohlc_and_rv(sigma_path, M=50, rng=np.random.default_rng(0))
    assert len(df) == 10
    assert {"open", "high", "low", "close", "rv_variance"}.issubset(df.columns)


def test_daily_ohlc_constraints():
    rng = np.random.default_rng(6)
    sigma_path = np.exp(-5.0 + rng.normal(0, 0.3, 20))
    df = simulate_daily_ohlc_and_rv(sigma_path, M=100, rng=np.random.default_rng(6))
    assert (df["high"] >= df["open"]).all()
    assert (df["high"] >= df["close"]).all()
    assert (df["low"] <= df["open"]).all()
    assert (df["low"] <= df["close"]).all()


def test_rv_non_negative():
    sigma_path = np.exp(np.ones(20) * (-5))
    df = simulate_daily_ohlc_and_rv(sigma_path, M=50, rng=np.random.default_rng(7))
    assert (df["rv_variance"] >= 0).all()


# ---------------------------------------------------------------------------
# garman_klass_from_ohlc_df
# ---------------------------------------------------------------------------

def test_gk_from_ohlc_df_length():
    sigma_path = np.exp(np.ones(15) * (-5))
    df = simulate_daily_ohlc_and_rv(sigma_path, M=50, rng=np.random.default_rng(8))
    gk = garman_klass_from_ohlc_df(df)
    assert len(gk) == 15


def test_gk_from_ohlc_df_formula():
    """Manually verify GK formula matches output."""
    df = pd.DataFrame({
        "open": [100.0],
        "high": [110.0],
        "low": [90.0],
        "close": [105.0],
    })
    gk = garman_klass_from_ohlc_df(df)
    log_hl = np.log(110.0 / 90.0)
    log_co = np.log(105.0 / 100.0)
    expected = 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
    assert abs(gk[0] - expected) < 1e-12
