"""
Rough-volatility scaling analysis.

Implements:
  - Exact calendar-day lag matching for log-volatility increments.
  - m(q, Delta) moment computation.
  - Log-log OLS regressions to estimate zeta_q.
  - Hurst exponent H estimation from zeta_q ~ q slope.

Reference: Gatheral et al. (2018), "Volatility is rough".
"""

from datetime import timedelta
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm


# ---------------------------------------------------------------------------
# Log-volatility helper
# ---------------------------------------------------------------------------

def compute_log_volatility(sigma: pd.Series) -> pd.Series:
    """Filter strictly positive values and return log(sigma).

    Parameters
    ----------
    sigma: Daily volatility series (positive values only kept).

    Returns
    -------
    Series of log(sigma) at dates with sigma > 0.
    """
    pos = sigma[sigma > 0]
    return np.log(pos)


# ---------------------------------------------------------------------------
# Scaling moments
# ---------------------------------------------------------------------------

def compute_scaling_moments(
    log_vol: pd.Series,
    dates: pd.DatetimeIndex,
    q_values: List[float],
    max_delta: int = 410,
    min_pairs: int = 10,
) -> pd.DataFrame:
    """Compute m(q, Delta) for each q and Delta using exact calendar-day lags.

    For each Delta (calendar days), finds all pairs (t, t') such that
    t' - t = exactly Delta calendar days and both are in the date set.
    Friday-to-Monday counts as Delta=3.

    Parameters
    ----------
    log_vol:   Log-volatility Series indexed by date.
    dates:     DatetimeIndex of available trading dates.
    q_values:  List of moment orders q.
    max_delta: Maximum calendar-day lag (inclusive).
    min_pairs: Minimum pairs required to record a (q, delta) entry.

    Returns
    -------
    Long-format DataFrame with columns:
        delta, q, m_q_delta, n_pairs, log_m, log_delta.
    """
    # Build fast date->logvol lookup
    date_to_lv: dict = {pd.Timestamp(d): float(v) for d, v in log_vol.items()}
    sorted_dates = sorted(date_to_lv.keys())

    records = []
    for delta in range(1, max_delta + 1):
        td = timedelta(days=delta)
        increments = []
        for dt in sorted_dates:
            dt_lag = dt + td
            if dt_lag in date_to_lv:
                increments.append(date_to_lv[dt_lag] - date_to_lv[dt])
        n = len(increments)
        if n < min_pairs:
            continue
        arr = np.array(increments)
        for q in q_values:
            m_q = float(np.mean(np.abs(arr) ** q))
            records.append(
                {
                    "delta": delta,
                    "q": q,
                    "m_q_delta": m_q,
                    "n_pairs": n,
                    "log_m": np.log(m_q) if m_q > 0 else np.nan,
                    "log_delta": np.log(delta),
                }
            )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Zeta_q estimation
# ---------------------------------------------------------------------------

def estimate_zeta_q(
    scaling_df: pd.DataFrame,
    q_values: List[float],
) -> pd.DataFrame:
    """Estimate scaling exponents zeta_q from log-log OLS regressions.

    For each q: log m(q, Delta) = intercept + zeta_q * log(Delta) + error.

    Parameters
    ----------
    scaling_df: Output of compute_scaling_moments.
    q_values:   Moment orders to include.

    Returns
    -------
    DataFrame with columns [q, zeta_q, intercept, r_squared].
    """
    rows = []
    for q in q_values:
        sub = scaling_df[scaling_df["q"] == q].dropna(subset=["log_m", "log_delta"])
        if len(sub) < 5:
            continue
        X = sm.add_constant(sub["log_delta"].values)
        y = sub["log_m"].values
        res = sm.OLS(y, X).fit()
        rows.append(
            {
                "q": q,
                "zeta_q": float(res.params[1]),
                "intercept": float(res.params[0]),
                "r_squared": float(res.rsquared),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Hurst estimation
# ---------------------------------------------------------------------------

def estimate_hurst(zeta_df: pd.DataFrame) -> Tuple[float, float, float]:
    """Estimate Hurst exponent H as slope of zeta_q vs q (no intercept).

    Fits: zeta_q = H * q (no-intercept OLS).

    Parameters
    ----------
    zeta_df: Output of estimate_zeta_q.

    Returns
    -------
    Tuple (H, r_squared, slope_std_err).
    """
    if len(zeta_df) < 2:
        return np.nan, np.nan, np.nan
    q_vals = zeta_df["q"].values.reshape(-1, 1)
    zeta_vals = zeta_df["zeta_q"].values
    # No-intercept OLS: zeta_q = H * q
    res = sm.OLS(zeta_vals, q_vals).fit()
    H = float(res.params[0])
    r2 = float(res.rsquared)
    se = float(res.bse[0]) if len(res.bse) > 0 else np.nan
    return H, r2, se


# ---------------------------------------------------------------------------
# Full scaling pipeline
# ---------------------------------------------------------------------------

def run_scaling_analysis(
    log_vol: pd.Series,
    dates: pd.DatetimeIndex,
    q_values: Optional[List[float]] = None,
    max_delta: int = 410,
    sample_name: str = "full",
) -> dict:
    """Full roughness scaling pipeline for one asset/sample.

    Steps: compute_scaling_moments -> estimate_zeta_q -> estimate_hurst.

    Parameters
    ----------
    log_vol:     Log-volatility Series (positive-filtered).
    dates:       DatetimeIndex matching log_vol.index.
    q_values:    Moment orders; defaults to [0.5, 1.0, 1.5, 2.0, 3.0].
    max_delta:   Maximum calendar-day lag.
    sample_name: Label for this run (e.g., 'full', 'first_half').

    Returns
    -------
    Dict with keys: scaling_df, zeta_df, H, r2_H, se_H, sample_name.
    """
    if q_values is None:
        q_values = [0.5, 1.0, 1.5, 2.0, 3.0]

    scaling_df = compute_scaling_moments(log_vol, dates, q_values, max_delta)
    zeta_df = estimate_zeta_q(scaling_df, q_values)
    H, r2_H, se_H = estimate_hurst(zeta_df)

    return {
        "scaling_df": scaling_df,
        "zeta_df": zeta_df,
        "H": H,
        "r2_H": r2_H,
        "se_H": se_H,
        "sample_name": sample_name,
    }


# ---------------------------------------------------------------------------
# Sample splitting
# ---------------------------------------------------------------------------

def split_sample(
    log_vol: pd.Series,
    dates: pd.DatetimeIndex,
) -> tuple:
    """Split by observation count midpoint.

    Returns
    -------
    (lv_first, dates_first, lv_second, dates_second, split_date)
    """
    n = len(log_vol)
    mid = n // 2
    lv_arr = log_vol.values
    d_arr = np.array(dates)

    lv_first = pd.Series(lv_arr[:mid], index=dates[:mid])
    lv_second = pd.Series(lv_arr[mid:], index=dates[mid:])
    split_date = dates[mid]

    return lv_first, dates[:mid], lv_second, dates[mid:], split_date
