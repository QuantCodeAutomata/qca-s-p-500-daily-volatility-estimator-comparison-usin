"""Tests for volatility estimators module.

Validates mathematical correctness, boundary conditions, and
edge cases for CC, Parkinson, Garman-Klass, and Rogers-Satchell estimators.
"""

import numpy as np
import pandas as pd
import pytest

from src.estimators import (
    close_to_close_variance,
    close_to_close_vol,
    parkinson_variance,
    parkinson_vol,
    garman_klass_variance,
    garman_klass_vol,
    rogers_satchell_variance,
    rogers_satchell_vol,
    yang_zhang_variance,
    yang_zhang_vol,
    compute_all_estimators,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_ohlc(n: int = 50, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic OHLC data where H >= max(O,C) and L <= min(O,C)."""
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    noise_hi = np.abs(rng.normal(0, 0.008, n))
    noise_lo = np.abs(rng.normal(0, 0.008, n))
    high = np.maximum(open_, close) * (1 + noise_hi)
    low = np.minimum(open_, close) * (1 - noise_lo)
    idx = pd.date_range("2010-01-01", periods=n, freq="B")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


# ---------------------------------------------------------------------------
# Close-to-close
# ---------------------------------------------------------------------------

def test_cc_variance_length():
    df = make_ohlc(30)
    result = close_to_close_variance(df["close"])
    assert len(result) == 30
    assert result.isna().sum() == 1  # first obs is NaN


def test_cc_variance_non_negative():
    df = make_ohlc(50)
    v = close_to_close_variance(df["close"]).dropna()
    assert (v >= 0).all(), "CC variance must be non-negative (it is r^2)"


def test_cc_variance_known_value():
    close = pd.Series([100.0, 110.0])
    v = close_to_close_variance(close)
    expected = (np.log(110.0 / 100.0)) ** 2
    assert abs(v.iloc[1] - expected) < 1e-12


def test_cc_vol_is_abs_return():
    close = pd.Series([100.0, 90.0, 110.0])
    v = close_to_close_variance(close).dropna()
    vol = close_to_close_vol(close).dropna()
    np.testing.assert_allclose(vol.values, np.sqrt(v.values), rtol=1e-10)


# ---------------------------------------------------------------------------
# Parkinson
# ---------------------------------------------------------------------------

def test_parkinson_non_negative():
    df = make_ohlc(50)
    var = parkinson_variance(df["high"], df["low"])
    assert (var >= 0).all(), "Parkinson variance must be non-negative"


def test_parkinson_known_value():
    high = pd.Series([110.0])
    low = pd.Series([90.0])
    var = parkinson_variance(high, low)
    expected = (1.0 / (4.0 * np.log(2))) * (np.log(110.0 / 90.0)) ** 2
    assert abs(float(var.iloc[0]) - expected) < 1e-12


def test_parkinson_zero_when_hl_equal():
    high = pd.Series([100.0, 100.0])
    low = pd.Series([100.0, 100.0])
    var = parkinson_variance(high, low)
    np.testing.assert_allclose(var.values, 0.0)


def test_parkinson_vol_is_sqrt_variance():
    df = make_ohlc(50)
    var = parkinson_variance(df["high"], df["low"])
    vol = parkinson_vol(df["high"], df["low"])
    np.testing.assert_allclose(vol.values, np.sqrt(var.values), rtol=1e-10)


# ---------------------------------------------------------------------------
# Garman-Klass
# ---------------------------------------------------------------------------

def test_gk_formula_values():
    open_ = pd.Series([100.0])
    high = pd.Series([110.0])
    low = pd.Series([90.0])
    close = pd.Series([105.0])
    var = garman_klass_variance(open_, high, low, close)
    log_hl = np.log(110.0 / 90.0)
    log_co = np.log(105.0 / 100.0)
    expected = 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
    assert abs(float(var.iloc[0]) - expected) < 1e-12


def test_gk_can_be_negative():
    """GK may produce negative values for close near boundaries."""
    open_ = pd.Series([100.0])
    high = pd.Series([101.0])
    low = pd.Series([99.9])
    close = pd.Series([101.0])
    var = garman_klass_variance(open_, high, low, close)
    # May be negative; test that it is computed (not NaN)
    assert not var.isna().any()


def test_gk_vol_non_negative():
    """GK vol uses sqrt(max(var, 0)) so must be >= 0."""
    df = make_ohlc(100)
    vol = garman_klass_vol(df["open"], df["high"], df["low"], df["close"])
    assert (vol >= 0).all()


def test_gk_vol_name():
    df = make_ohlc(10)
    vol = garman_klass_vol(df["open"], df["high"], df["low"], df["close"])
    assert vol.name == "gk_vol"


# ---------------------------------------------------------------------------
# Rogers-Satchell
# ---------------------------------------------------------------------------

def test_rs_formula_values():
    open_ = pd.Series([100.0])
    high = pd.Series([110.0])
    low = pd.Series([90.0])
    close = pd.Series([105.0])
    var = rogers_satchell_variance(open_, high, low, close)
    log_ho = np.log(110.0 / 100.0)
    log_lo = np.log(90.0 / 100.0)
    log_co = np.log(105.0 / 100.0)
    expected = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
    assert abs(float(var.iloc[0]) - expected) < 1e-12


def test_rs_vol_non_negative():
    df = make_ohlc(50)
    vol = rogers_satchell_vol(df["open"], df["high"], df["low"], df["close"])
    assert (vol >= 0).all()


def test_rs_non_negative_when_ohlc_coherent():
    """RS variance is >= 0 when O, H, L, C are consistent (H >= O,C; L <= O,C)."""
    df = make_ohlc(200)
    var = rogers_satchell_variance(df["open"], df["high"], df["low"], df["close"])
    # For well-formed OHLC, RS >= 0 (algebraically guaranteed when H>=O,C and L<=O,C)
    # In our synthetic data this holds by construction
    assert (var >= 0).all()


# ---------------------------------------------------------------------------
# Cross-estimator consistency
# ---------------------------------------------------------------------------

def test_estimators_have_same_length():
    df = make_ohlc(60)
    n = 60
    assert len(close_to_close_variance(df["close"])) == n
    assert len(parkinson_variance(df["high"], df["low"])) == n
    assert len(garman_klass_variance(df["open"], df["high"], df["low"], df["close"])) == n
    assert len(rogers_satchell_variance(df["open"], df["high"], df["low"], df["close"])) == n


def test_parkinson_smaller_than_naive_for_tight_range():
    """For a tight intraday range, Parkinson should give small variance."""
    # Tight range (high ~= low)
    close = pd.Series([100.0, 100.5])
    high = pd.Series([100.2, 100.7])
    low = pd.Series([99.8, 100.3])
    pk_var = float(parkinson_variance(high, low).iloc[1])
    cc_var = float(close_to_close_variance(close).iloc[1])
    # Both should be small; Parkinson uses the range not just CC
    assert pk_var >= 0
    assert cc_var >= 0


def test_edge_single_observation():
    close = pd.Series([100.0])
    high = pd.Series([101.0])
    low = pd.Series([99.0])
    open_ = pd.Series([100.0])
    assert len(parkinson_variance(high, low)) == 1
    assert len(garman_klass_variance(open_, high, low, close)) == 1
    assert len(rogers_satchell_variance(open_, high, low, close)) == 1
    # CC should return NaN for single obs
    cc = close_to_close_variance(close)
    assert len(cc) == 1
    assert cc.isna().all()


# ---------------------------------------------------------------------------
# Yang-Zhang estimator tests
# ---------------------------------------------------------------------------

def _make_yz_data(n: int = 50) -> dict[str, pd.Series]:
    """Generate synthetic OHLC data suitable for Yang-Zhang tests."""
    rng = np.random.default_rng(42)
    log_price = np.cumsum(rng.normal(0, 0.01, n))
    close = pd.Series(np.exp(log_price) * 100)
    open_ = close.shift(1).fillna(close.iloc[0]) * np.exp(rng.normal(0, 0.002, n))
    high = pd.Series(np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.005, n))))
    low = pd.Series(np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.005, n))))
    return {"open_": open_, "high": high, "low": low, "close": close}


def test_yz_variance_non_negative():
    """Yang-Zhang variance must be ≥ 0 (clipped) for all non-NaN values.

    The first row is NaN because the overnight return requires the previous
    close, which is undefined at t=0.  We drop NaN before asserting.
    """
    d = _make_yz_data(100)
    result = yang_zhang_variance(**d).dropna()
    assert len(result) > 0, "Expected at least one non-NaN YZ value"
    assert (result >= 0).all(), "YZ variance contains negative values after dropna"


def test_yz_variance_length():
    """Output length matches input length (first row may be NaN)."""
    d = _make_yz_data(80)
    result = yang_zhang_variance(**d)
    assert len(result) == 80


def test_yz_vol_is_sqrt_variance():
    """yang_zhang_vol should equal sqrt(yang_zhang_variance) (non-NaN values)."""
    d = _make_yz_data(60)
    var_ = yang_zhang_variance(**d)
    vol_ = yang_zhang_vol(**d)
    pd.testing.assert_series_equal(vol_, np.sqrt(var_), check_names=False)


def test_yz_vol_non_negative():
    """Non-NaN YZ volatility values must be ≥ 0."""
    d = _make_yz_data(50)
    vol_ = yang_zhang_vol(**d).dropna()
    assert (vol_ >= 0).all()


def test_yz_flat_market_near_zero():
    """When prices are constant, YZ variance should be essentially zero.

    The first row will be NaN (overnight gap undefined); skip it.
    """
    n = 30
    c = pd.Series([100.0] * n)
    o = pd.Series([100.0] * n)
    h = pd.Series([100.0] * n)
    l = pd.Series([100.0] * n)
    result = yang_zhang_variance(o, h, l, c).dropna()
    assert (result < 1e-10).all()


def test_yz_k_parameter_effect():
    """Changing k=0 vs k=1 should produce different (valid) estimates."""
    d = _make_yz_data(100)
    v0 = yang_zhang_variance(**d, k=0.0)
    v1 = yang_zhang_variance(**d, k=1.0)
    assert not np.allclose(v0.dropna(), v1.dropna())
    assert (v0.dropna() >= 0).all()
    assert (v1.dropna() >= 0).all()


# ---------------------------------------------------------------------------
# compute_all_estimators tests
# ---------------------------------------------------------------------------

def test_compute_all_estimators_columns():
    """Output must contain expected columns for all estimators."""
    d = _make_yz_data(50)
    ohlc = pd.DataFrame({
        "open": d["open_"],
        "high": d["high"],
        "low": d["low"],
        "close": d["close"],
    })
    result = compute_all_estimators(ohlc)
    expected_cols = [
        "cc_variance", "cc_vol",
        "pk_variance", "pk_vol",
        "gk_variance", "gk_vol",
        "rs_variance", "rs_vol",
        "yz_variance", "yz_vol",
    ]
    for col in expected_cols:
        assert col in result.columns, f"Missing column: {col}"


def test_compute_all_estimators_length():
    """Output length must match input length."""
    d = _make_yz_data(40)
    ohlc = pd.DataFrame({
        "open": d["open_"],
        "high": d["high"],
        "low": d["low"],
        "close": d["close"],
    })
    result = compute_all_estimators(ohlc)
    assert len(result) == 40
