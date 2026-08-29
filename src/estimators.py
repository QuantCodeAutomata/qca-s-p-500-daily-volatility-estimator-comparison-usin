"""
Daily volatility estimators from OHLC data.

Implements close-to-close, Parkinson, Garman-Klass, and Rogers-Satchell
variance/volatility proxies using natural logarithms, no annualization.

Reference: Garman & Klass (1980); Parkinson (1980); Rogers & Satchell (1991).
"""

import warnings
from typing import Union

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Close-to-close
# ---------------------------------------------------------------------------

def close_to_close_variance(close: pd.Series) -> pd.Series:
    """Compute close-to-close variance proxy r_t^2.

    r_t = log(C_t) - log(C_{t-1}); variance proxy = r_t^2.

    Parameters
    ----------
    close: Daily close price series.

    Returns
    -------
    Series named 'cc_variance'.
    """
    log_ret = np.log(close).diff()
    result = log_ret ** 2
    result.name = "cc_variance"
    return result


def close_to_close_vol(close: pd.Series) -> pd.Series:
    """Compute close-to-close volatility proxy |r_t|.

    Parameters
    ----------
    close: Daily close price series.

    Returns
    -------
    Series named 'cc_vol'.
    """
    log_ret = np.log(close).diff()
    result = log_ret.abs()
    result.name = "cc_vol"
    return result


# ---------------------------------------------------------------------------
# Parkinson
# ---------------------------------------------------------------------------

def parkinson_variance(high: pd.Series, low: pd.Series) -> pd.Series:
    """Compute Parkinson daily variance estimator.

    sigma_P^2 = (1 / (4 * log 2)) * (log(H/L))^2

    Always >= 0 (squared term). Returns 0 when H == L.

    Parameters
    ----------
    high: Daily high prices.
    low:  Daily low prices.

    Returns
    -------
    Series named 'pk_variance'.
    """
    log_hl = np.log(high / low)
    result = (1.0 / (4.0 * np.log(2))) * log_hl ** 2
    result = result.clip(lower=0)
    result.name = "pk_variance"
    return result


def parkinson_vol(high: pd.Series, low: pd.Series) -> pd.Series:
    """Compute Parkinson daily volatility: sqrt(sigma_P^2).

    Returns
    -------
    Series named 'pk_vol'.
    """
    var = parkinson_variance(high, low)
    result = np.sqrt(var)
    result.name = "pk_vol"
    return result


# ---------------------------------------------------------------------------
# Garman-Klass
# ---------------------------------------------------------------------------

def garman_klass_variance(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """Compute Garman-Klass practical variance estimator (can be negative).

    sigma_GK^2 = 0.5*(log(H/L))^2 - (2*log(2)-1)*(log(C/O))^2

    Note: may be slightly negative when the open-close move dominates the
    high-low range. Negative values are returned as-is; callers should
    decide the handling strategy.

    Parameters
    ----------
    open_: Daily open prices.
    high:  Daily high prices.
    low:   Daily low prices.
    close: Daily close prices.

    Returns
    -------
    Series named 'gk_variance' (not clipped).
    """
    log_hl = np.log(high / low)
    log_co = np.log(close / open_)
    result = 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
    result.name = "gk_variance"
    return result


def garman_klass_vol(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """Compute Garman-Klass daily volatility: sqrt(max(sigma_GK^2, 0)).

    Returns
    -------
    Series named 'gk_vol'. Zero on non-positive variance dates.
    """
    var = garman_klass_variance(open_, high, low, close)
    result = np.sqrt(var.clip(lower=0))
    result.name = "gk_vol"
    return result


# ---------------------------------------------------------------------------
# Rogers-Satchell
# ---------------------------------------------------------------------------

def rogers_satchell_variance(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """Compute Rogers-Satchell daily variance estimator.

    sigma_RS^2 = log(H/O)*(log(H/O) - log(C/O))
               + log(L/O)*(log(L/O) - log(C/O))

    Can be slightly negative in pathological data (e.g. extreme overnight gaps).

    Returns
    -------
    Series named 'rs_variance' (not clipped).
    """
    log_ho = np.log(high / open_)
    log_lo = np.log(low / open_)
    log_co = np.log(close / open_)
    result = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
    result.name = "rs_variance"
    return result


def rogers_satchell_vol(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """Compute Rogers-Satchell daily volatility: sqrt(max(sigma_RS^2, 0)).

    Returns
    -------
    Series named 'rs_vol'. Zero on non-positive variance dates.
    """
    var = rogers_satchell_variance(open_, high, low, close)
    result = np.sqrt(var.clip(lower=0))
    result.name = "rs_vol"
    return result


# ---------------------------------------------------------------------------
# Combined estimator
# ---------------------------------------------------------------------------

def yang_zhang_variance(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    k: float = 0.2537,
) -> pd.Series:
    """Yang-Zhang (2000) daily variance estimator.

    Combines overnight variance, open-to-close variance, and Rogers-Satchell
    variance into an unbiased, minimum-variance estimator accounting for
    overnight gaps.

    sigma_YZ^2 = sigma_O^2 + k * sigma_OC^2 + (1-k) * sigma_RS^2

    where:
        sigma_O^2  = (log(O_t / C_{t-1}))^2  (overnight squared return)
        sigma_OC^2 = (log(C_t / O_t))^2       (open-to-close squared return)
        sigma_RS^2 = Rogers-Satchell variance
        k ≈ 0.2537 (asymptotic optimal weight, Yang & Zhang 2000)

    Parameters
    ----------
    open_: Daily open prices.
    high:  Daily high prices.
    low:   Daily low prices.
    close: Daily close prices.
    k:     Weight on open-to-close component (default 0.2537).

    Returns
    -------
    Series of non-negative daily Yang-Zhang variance estimates.
    """
    log_oc = np.log(close / open_)                       # open-to-close log return
    log_on = np.log(open_ / close.shift(1))              # overnight log return
    rs = rogers_satchell_variance(open_, high, low, close)

    yz = log_on ** 2 + k * log_oc ** 2 + (1 - k) * rs
    return yz.clip(lower=0.0).rename("yz_variance")


def yang_zhang_vol(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """Yang-Zhang daily volatility (sqrt of Yang-Zhang variance)."""
    return np.sqrt(yang_zhang_variance(open_, high, low, close)).rename("yz_vol")


def compute_all_estimators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all four variance and volatility estimators from OHLC data.

    Parameters
    ----------
    df: DataFrame with columns [open, high, low, close].

    Returns
    -------
    DataFrame with columns:
        cc_variance, cc_vol,
        pk_variance, pk_vol,
        gk_variance, gk_vol,
        rs_variance, rs_vol.
    """
    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing columns: {missing}")

    o, h, l, c = df["open"], df["high"], df["low"], df["close"]

    gk_var = garman_klass_variance(o, h, l, c)
    rs_var = rogers_satchell_variance(o, h, l, c)

    n_neg_gk = (gk_var < 0).sum()
    n_neg_rs = (rs_var < 0).sum()
    if n_neg_gk > 0:
        warnings.warn(
            f"[estimators] {n_neg_gk} negative Garman-Klass variance values "
            f"({100*n_neg_gk/len(gk_var):.2f}% of sample)."
        )
    if n_neg_rs > 0:
        warnings.warn(
            f"[estimators] {n_neg_rs} negative Rogers-Satchell variance values "
            f"({100*n_neg_rs/len(rs_var):.2f}% of sample)."
        )

    out = pd.DataFrame(
        {
            "cc_variance": close_to_close_variance(c),
            "cc_vol": close_to_close_vol(c),
            "pk_variance": parkinson_variance(h, l),
            "pk_vol": parkinson_vol(h, l),
            "gk_variance": gk_var,
            "gk_vol": garman_klass_vol(o, h, l, c),
            "rs_variance": rs_var,
            "rs_vol": rogers_satchell_vol(o, h, l, c),
            "yz_variance": yang_zhang_variance(o, h, l, c),
            "yz_vol": yang_zhang_vol(o, h, l, c),
        },
        index=df.index,
    )
    return out
