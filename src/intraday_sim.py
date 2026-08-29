"""
Intraday price simulation and OHLC / realized-volatility extraction.

Given a daily volatility path (from RFSV or FSV), simulates log-GBM intraday
price paths at a configurable frequency, then extracts:
  - Daily OHLC
  - Daily realized variance (sum of squared intraday log-returns)
  - Daily Garman-Klass variance from simulated OHLC

Custom — Context7 found no library equivalent (paper-specific GBM discretization).
"""

from typing import Optional, Tuple

import numpy as np
import pandas as pd


def simulate_intraday_day(
    sigma_day: float,
    M: int,
    P0: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Simulate intraday log-GBM prices for one day with constant volatility.

    Uses Itô-corrected discretization:
      log P_{j+1} = log P_j - 0.5 * sigma^2 * delta + sigma * sqrt(delta) * U_j
    where delta = 1/M (day fraction), U_j ~ N(0,1) IID.

    Parameters
    ----------
    sigma_day: Daily volatility (annualized if desired, but kept daily here).
    M:         Number of intraday steps (observations per day).
    P0:        Opening price (default 1.0; only relative moves matter).
    rng:       NumPy random Generator.

    Returns
    -------
    1D array of length M+1 (prices at time 0, 1/M, 2/M, ..., 1 day).
    """
    if rng is None:
        rng = np.random.default_rng()

    delta = 1.0 / M
    U = rng.standard_normal(M)
    log_returns = -0.5 * sigma_day ** 2 * delta + sigma_day * np.sqrt(delta) * U
    log_prices = np.concatenate(([np.log(P0)], np.log(P0) + np.cumsum(log_returns)))
    return np.exp(log_prices)


def extract_ohlc_from_prices(prices: np.ndarray) -> Tuple[float, float, float, float]:
    """Extract OHLC from an intraday price path.

    Parameters
    ----------
    prices: 1D array of intraday prices.

    Returns
    -------
    (open, high, low, close).
    """
    return float(prices[0]), float(prices.max()), float(prices.min()), float(prices[-1])


def simulate_daily_ohlc_and_rv(
    sigma_path: np.ndarray,
    M: int,
    rng: Optional[np.random.Generator] = None,
) -> pd.DataFrame:
    """Simulate daily OHLC and realized variance for an entire path.

    Parameters
    ----------
    sigma_path: 1D array of daily volatilities (length n_days).
    M:          Intraday steps per day.
    rng:        Random Generator.

    Returns
    -------
    DataFrame with columns [open, high, low, close, rv_variance]
    indexed 0..n_days-1.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_days = len(sigma_path)
    rows = []
    P_prev_close = 1.0  # carry forward for continuity (optional)

    for i in range(n_days):
        sigma = sigma_path[i]
        prices = simulate_intraday_day(sigma, M, P0=1.0, rng=rng)
        o, h, l, c = extract_ohlc_from_prices(prices)
        log_rets = np.diff(np.log(prices))
        rv_var = float(np.sum(log_rets ** 2))
        rows.append({"open": o, "high": h, "low": l, "close": c, "rv_variance": rv_var})

    return pd.DataFrame(rows)


def garman_klass_from_ohlc_df(df: pd.DataFrame) -> np.ndarray:
    """Compute GK variance from DataFrame with [open, high, low, close].

    Returns array of GK variance values.
    """
    log_hl = np.log(df["high"].values / df["low"].values)
    log_co = np.log(df["close"].values / df["open"].values)
    return 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
