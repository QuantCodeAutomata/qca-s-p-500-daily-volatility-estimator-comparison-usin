"""
Experiment 1: S&P 500 Daily Volatility Estimator Comparison.

Compares CC, Parkinson, Garman-Klass, and Rogers-Satchell volatility
estimators against a realized-volatility benchmark for S&P 500,
January 2000 – April 2015.

Benchmark priority:
  1. Oxford-Man Realized Library (rv5 field, 5-min RV) if reachable.
  2. Yang-Zhang synthetic proxy (minimum-variance OHLC estimator) as fallback.
     Documented clearly in all outputs.

Note: CC, PK, GK, RS are evaluated against the RV benchmark *excluding*
the YZ estimator itself from the comparison so the benchmark remains
independent of the compared set.
"""

import os
import sys
import warnings
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.data_loader import (
    build_synthetic_rv_proxy,
    load_ohlc_massive,
    load_oxford_man_rv,
)
from src.estimators import compute_all_estimators
from src.metrics import compare_estimators
from src.plots import plot_gk_vs_rv_scatter, plot_volatility_timeseries

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

FROM_DATE = "2000-01-01"
TO_DATE = "2015-04-30"
SPY_TICKER = "SPY"  # S&P 500 proxy via Massive (SPY ETF, closely tracks SPX)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _drop_nans(*series: pd.Series) -> tuple[pd.Series, ...]:
    """Drop rows where any of the given series has NaN; align on common index."""
    df = pd.concat(series, axis=1).dropna()
    return tuple(df.iloc[:, i] for i in range(df.shape[1]))


def _save_qc_report(
    ohlc_len: int,
    rv_len: int,
    common_len: int,
    n_neg_gk: int,
    n_neg_rs: int,
    rv_source: str,
    date_range: tuple,
) -> None:
    qc_path = os.path.join(RESULTS_DIR, "exp1_qc_report.txt")
    with open(qc_path, "w") as f:
        f.write("EXP 1 QC Report\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n\n")
        f.write(f"RV benchmark source : {rv_source}\n")
        f.write(f"OHLC observations   : {ohlc_len}\n")
        f.write(f"RV observations     : {rv_len}\n")
        f.write(f"Aligned observations: {common_len}\n")
        f.write(f"Date range (aligned): {date_range[0]} to {date_range[1]}\n")
        f.write(f"Negative GK variance: {n_neg_gk}\n")
        f.write(f"Negative RS variance: {n_neg_rs}\n")
    print(f"   QC report saved to {qc_path}")


# ---------------------------------------------------------------------------
# Main experiment function
# ---------------------------------------------------------------------------

def run_exp1() -> pd.DataFrame:
    """Execute Experiment 1 and return metrics table.

    Returns
    -------
    DataFrame with columns [Estimator, MSE, MAD, Prop.Bias, Std.Dev].
    """
    print("=" * 60)
    print("EXP 1: Volatility Estimator Comparison (SP500)")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load OHLC data
    # ------------------------------------------------------------------
    print(f"\n[1] Loading OHLC for {SPY_TICKER} ({FROM_DATE} to {TO_DATE}) ...")
    ohlc = load_ohlc_massive(SPY_TICKER, FROM_DATE, TO_DATE)
    if ohlc.empty:
        warnings.warn("No OHLC data loaded; cannot run Exp 1.")
        return pd.DataFrame()
    print(f"   {len(ohlc)} trading days loaded.")

    # ------------------------------------------------------------------
    # 2. Load realized-volatility benchmark
    #    Try Oxford-Man first; fall back to Yang-Zhang synthetic proxy.
    # ------------------------------------------------------------------
    print("\n[2] Loading RV benchmark ...")
    cache = os.path.join(os.path.dirname(__file__), "..", "data", "oxford_man_rv.csv")
    rv_df = load_oxford_man_rv(symbol=".SPX", cache_path=cache)

    if rv_df.empty:
        print(
            "   Oxford-Man RV unavailable. Falling back to Yang-Zhang (YZ) "
            "synthetic proxy computed from OHLC.\n"
            "   Note: YZ is the minimum-variance OHLC estimator (Yang & Zhang 2000). "
            "CC, PK, GK, RS are compared against YZ as the benchmark. "
            "YZ itself is excluded from the comparison set to maintain independence."
        )
        rv_df = build_synthetic_rv_proxy(ohlc)
        rv_source = "Yang-Zhang synthetic proxy (Oxford-Man unavailable)"
        rv_label = "Yang-Zhang (benchmark)"
    else:
        print(f"   {len(rv_df)} RV observations loaded.")
        print("   RV field used: rv5 (5-min realized variance) -> rv = sqrt(rv5)")
        rv_source = "Oxford-Man Realized Library (rv5, 5-min RV)"
        rv_label = "Oxford-Man RV (benchmark)"

    # ------------------------------------------------------------------
    # 3. Align datasets
    # ------------------------------------------------------------------
    print("\n[3] Aligning OHLC and RV on common trading dates ...")
    common_idx = ohlc.index.intersection(rv_df.index)
    if len(common_idx) == 0:
        warnings.warn("No common dates between OHLC and RV; cannot run Exp 1.")
        return pd.DataFrame()

    ohlc_aligned = ohlc.loc[common_idx].copy()
    rv_aligned = rv_df.loc[common_idx, "rv"].copy()

    n_missing_ohlc = len(ohlc) - len(common_idx)
    n_missing_rv = len(rv_df) - len(common_idx)
    print(
        f"   Common dates: {len(common_idx)}  "
        f"({common_idx[0].date()} to {common_idx[-1].date()})"
    )
    print(
        f"   QC: OHLC dates not in RV: {n_missing_ohlc}; "
        f"RV dates not in OHLC: {n_missing_rv}"
    )

    # ------------------------------------------------------------------
    # 4. Compute estimators
    # ------------------------------------------------------------------
    print("\n[4] Computing volatility estimators ...")
    est_df = compute_all_estimators(ohlc_aligned)

    n_neg_gk = int((est_df["gk_variance"] < 0).sum())
    n_neg_rs = int((est_df["rs_variance"] < 0).sum())
    print(f"   Negative GK variance: {n_neg_gk}  |  Negative RS variance: {n_neg_rs}")

    # ------------------------------------------------------------------
    # 5. Build estimator dict (volatility units)
    #    Exclude YZ from comparison when used as benchmark.
    # ------------------------------------------------------------------
    estimators = {
        "CC": est_df["cc_vol"],
        "Parkinson": est_df["pk_vol"],
        "Garman-Klass": est_df["gk_vol"],
        "Rogers-Satchell": est_df["rs_vol"],
    }

    # ------------------------------------------------------------------
    # 6. Compute metrics (drop NaN rows per estimator independently)
    # ------------------------------------------------------------------
    print("\n[5] Computing comparison metrics ...")
    metrics_table = compare_estimators(estimators, rv_aligned)
    metrics_table["RV_source"] = rv_source

    print("\n  Estimator Comparison Table:")
    print(
        metrics_table[["Estimator", "MSE", "MAD", "Prop.Bias", "Std.Dev"]].to_string(
            index=False, float_format="%.6e"
        )
    )

    # ------------------------------------------------------------------
    # 7. Save metrics table
    # ------------------------------------------------------------------
    out_csv = os.path.join(RESULTS_DIR, "exp1_metrics_table.csv")
    metrics_table.to_csv(out_csv, index=False)
    print(f"\n  Metrics saved to {out_csv}")

    # ------------------------------------------------------------------
    # 8. QC report
    # ------------------------------------------------------------------
    _save_qc_report(
        ohlc_len=len(ohlc),
        rv_len=len(rv_df),
        common_len=len(common_idx),
        n_neg_gk=n_neg_gk,
        n_neg_rs=n_neg_rs,
        rv_source=rv_source,
        date_range=(common_idx[0].date(), common_idx[-1].date()),
    )

    # ------------------------------------------------------------------
    # 9. Generate diagnostic figures
    # ------------------------------------------------------------------
    print("\n[6] Generating diagnostic figures ...")

    plot_volatility_timeseries(
        rv=rv_aligned,
        gk=est_df["gk_vol"],
        title=(
            f"S&P 500 (SPY): {rv_label} vs Garman-Klass "
            f"Daily Volatility ({FROM_DATE[:4]}–{TO_DATE[:4]})"
        ),
        save_path=os.path.join(RESULTS_DIR, "exp1_rv_vs_gk_timeseries.png"),
    )
    print("   Time-series plot saved.")

    plot_gk_vs_rv_scatter(
        gk=est_df["gk_vol"],
        rv=rv_aligned,
        save_path=os.path.join(RESULTS_DIR, "exp1_gk_vs_rv_scatter.png"),
    )
    print("   Scatter plot saved.")

    # All-estimators panel plot
    _plot_all_estimators(est_df, rv_aligned, rv_label)
    print("   All-estimators panel plot saved.")

    # ------------------------------------------------------------------
    # 10. Qualitative ranking check
    # ------------------------------------------------------------------
    print("\n[7] Qualitative ranking check:")
    sorted_table = metrics_table.sort_values("MSE")
    best = sorted_table["Estimator"].iloc[0]
    worst = sorted_table["Estimator"].iloc[-1]
    print(f"   Best  (lowest MSE) : {best}")
    print(f"   Worst (highest MSE): {worst}")

    cc_mse = metrics_table.loc[metrics_table["Estimator"] == "CC", "MSE"].values[0]
    gk_mse = metrics_table.loc[metrics_table["Estimator"] == "Garman-Klass", "MSE"].values[0]
    if gk_mse < cc_mse:
        print("   PASS: GK MSE < CC MSE – range estimators beat close-to-close")
    else:
        print("   NOTE: GK MSE >= CC MSE – data/proxy differences apply")

    return metrics_table


def _plot_all_estimators(
    est_df: pd.DataFrame,
    rv: pd.Series,
    rv_label: str,
) -> None:
    """Produce a 4-panel comparison plot of each estimator vs RV benchmark."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharex=False, sharey=False)
    pairs = [
        ("cc_vol", "CC"),
        ("pk_vol", "Parkinson"),
        ("gk_vol", "Garman-Klass"),
        ("rs_vol", "Rogers-Satchell"),
    ]
    for ax, (col, name) in zip(axes.flat, pairs):
        vol = est_df[col].dropna()
        rv_sub = rv.reindex(vol.index).dropna()
        vol = vol.reindex(rv_sub.index)
        ax.scatter(rv_sub, vol, s=2, alpha=0.4, color="steelblue", label=name)
        lims = [
            min(rv_sub.min(), vol.min()),
            max(rv_sub.max(), vol.max()),
        ]
        ax.plot(lims, lims, "r--", linewidth=1, label="45° line")
        ax.set_xlabel(rv_label, fontsize=8)
        ax.set_ylabel(f"{name} vol", fontsize=8)
        ax.set_title(name, fontsize=10)
        ax.legend(fontsize=7, markerscale=3)

    fig.suptitle(
        f"S&P 500 (SPY): Estimators vs {rv_label}", fontsize=12
    )
    plt.tight_layout()
    save_path = os.path.join(RESULTS_DIR, "exp1_all_estimators_scatter.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_exp1()
