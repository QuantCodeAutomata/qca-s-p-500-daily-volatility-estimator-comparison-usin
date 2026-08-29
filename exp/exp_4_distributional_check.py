"""
Experiment 4: Distributional Check of Log-Volatility Increments.

Graphically assesses whether daily GK log-volatility increments are
approximately Gaussian and whether they scale according to Delta^H.
"""

import os
import sys
from datetime import timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.data_loader import load_ohlc_massive
from src.estimators import garman_klass_vol
from src.plots import plot_increment_histograms, plot_rescaled_increments
from src.scaling import compute_log_volatility, run_scaling_analysis

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

FROM_DATE = "2005-04-19"
TO_DATE = "2015-04-22"
SPY_TICKER = "SPY"  # SP100 proxy
Q_VALUES = [0.5, 1.0, 1.5, 2.0, 3.0]
MAX_DELTA = 410
SELECTED_DELTAS = [1, 5, 10, 20, 50]


def _collect_increments(log_vol: pd.Series, deltas: list) -> dict:
    """Build increment arrays for each Delta using exact calendar-day matching."""
    date_to_lv = {pd.Timestamp(d): float(v) for d, v in log_vol.items()}
    sorted_dates = sorted(date_to_lv.keys())
    increments = {}
    for delta in deltas:
        td = timedelta(days=delta)
        arr = []
        for dt in sorted_dates:
            dt_lag = dt + td
            if dt_lag in date_to_lv:
                arr.append(date_to_lv[dt_lag] - date_to_lv[dt])
        increments[delta] = np.array(arr)
    return increments


def run_exp4(ohlc: pd.DataFrame = None) -> dict:
    """Execute Experiment 4 and return H estimate and increment stats."""
    print("=" * 60)
    print("EXP 4: Distributional Check of Log-Vol Increments (SP100)")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    if ohlc is None:
        print(f"\n[1] Loading OHLC for {SPY_TICKER} ({FROM_DATE} to {TO_DATE}) ...")
        ohlc = load_ohlc_massive(SPY_TICKER, FROM_DATE, TO_DATE)
    if ohlc.empty:
        print("   No OHLC data; cannot run Exp 4.")
        return {}
    print(f"   {len(ohlc)} trading days loaded.")

    # ------------------------------------------------------------------
    # 2. Compute GK log-volatility
    # ------------------------------------------------------------------
    print("\n[2] Computing GK log-volatility ...")
    sigma = garman_klass_vol(ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"])
    pos_mask = sigma > 0
    n_excl = (~pos_mask).sum()
    print(f"   Excluded {n_excl} non-positive GK days.")
    sigma = sigma[pos_mask]
    log_vol = compute_log_volatility(sigma)
    dates = log_vol.index
    print(f"   Log-vol series: {len(log_vol)} observations.")

    # ------------------------------------------------------------------
    # 3. Estimate H internally
    # ------------------------------------------------------------------
    print("\n[3] Estimating H via scaling regression ...")
    res = run_scaling_analysis(log_vol, dates, Q_VALUES, MAX_DELTA, "full")
    H = res["H"]
    print(f"   Estimated H = {H:.4f}")

    # ------------------------------------------------------------------
    # 4. Collect increments for selected lags
    # ------------------------------------------------------------------
    print(f"\n[4] Collecting increments for Delta in {SELECTED_DELTAS} ...")
    increments_dict = _collect_increments(log_vol, SELECTED_DELTAS)
    for delta, arr in increments_dict.items():
        mu, sig = arr.mean(), arr.std(ddof=1)
        print(f"   Delta={delta:3d}:  N={len(arr):5d}  mean={mu:.4f}  std={sig:.4f}")

    # ------------------------------------------------------------------
    # 5. Plots
    # ------------------------------------------------------------------
    print("\n[5] Generating distribution plots ...")
    plot_increment_histograms(
        increments_dict, H, "SP100 (SPY proxy)",
        save_path=os.path.join(RESULTS_DIR, "exp4_increment_histograms.png"),
    )
    print("   Histogram plot saved.")

    plot_rescaled_increments(
        increments_dict, H, "SP100 (SPY proxy)",
        save_path=os.path.join(RESULTS_DIR, "exp4_rescaled_increments.png"),
    )
    print("   Rescaled KDE plot saved.")

    # ------------------------------------------------------------------
    # 6. Summary
    # ------------------------------------------------------------------
    stats_rows = []
    for delta, arr in increments_dict.items():
        stats_rows.append(
            {
                "delta": delta,
                "n_pairs": len(arr),
                "mean": arr.mean(),
                "std": arr.std(ddof=1),
                "skew": float(pd.Series(arr).skew()),
                "kurt": float(pd.Series(arr).kurt()),
            }
        )
    stats_df = pd.DataFrame(stats_rows)
    out_csv = os.path.join(RESULTS_DIR, "exp4_increment_stats.csv")
    stats_df.to_csv(out_csv, index=False)
    print(f"\n  Increment statistics saved to {out_csv}")
    print(stats_df.to_string(index=False, float_format="%.4f"))

    return {"H": H, "increments": increments_dict, "stats": stats_df}


if __name__ == "__main__":
    run_exp4()
