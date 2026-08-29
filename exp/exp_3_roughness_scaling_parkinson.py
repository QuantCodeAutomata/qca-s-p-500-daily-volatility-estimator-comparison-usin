"""
Experiment 3: Alternative-Proxy Roughness Verification (Parkinson).

Replicates the roughness scaling analysis using Parkinson daily volatility
to verify rough-volatility is not proxy-specific.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.data_loader import load_all_assets
from src.estimators import parkinson_vol
from src.plots import plot_scaling_log_log, plot_zeta_vs_q
from src.scaling import (
    compute_log_volatility,
    run_scaling_analysis,
    split_sample,
)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

FROM_DATE = "2005-04-19"
TO_DATE = "2015-04-22"
Q_VALUES = [0.5, 1.0, 1.5, 2.0, 3.0]
MAX_DELTA = 410

# Published Parkinson H estimates (Gatheral et al. 2018) for validation
PUBLISHED_H_PK = {
    "SP100": 0.0822,
    "IBEX35": 0.0644,
    "FTSE100": 0.0774,
    "INDU": 0.0800,
    "GOOGLE": 0.0603,
    "BCOM": 0.0127,
}


def run_exp3(asset_data: dict = None) -> pd.DataFrame:
    """Execute Experiment 3 and return Parkinson H summary table."""
    print("=" * 60)
    print("EXP 3: Roughness Scaling (Parkinson)")
    print("=" * 60)

    if asset_data is None:
        print("\n[1] Loading OHLC data for all 16 assets ...")
        asset_data = load_all_assets(FROM_DATE, TO_DATE)
    else:
        print("\n[1] Using provided asset data.")

    if not asset_data:
        warnings.warn("No asset data available; cannot run Exp 3.")
        return pd.DataFrame()

    summary_rows = []

    for asset_name, ohlc in asset_data.items():
        print(f"\n[Scaling PK] {asset_name} ({len(ohlc)} days) ...")
        if len(ohlc) < 100:
            warnings.warn(f"   Too few observations for {asset_name}; skipping.")
            continue

        # Compute Parkinson volatility and log-volatility
        sigma = parkinson_vol(ohlc["high"], ohlc["low"])
        pos_mask = sigma > 0
        n_excluded = (~pos_mask).sum()
        if n_excluded > 0:
            print(f"   Excluded {n_excluded} zero/invalid Parkinson days.")
        sigma = sigma[pos_mask]
        log_vol = compute_log_volatility(sigma)
        dates = log_vol.index

        # Full-sample scaling
        res_full = run_scaling_analysis(log_vol, dates, Q_VALUES, MAX_DELTA, "full")
        H_full = res_full["H"]

        # Sample splits
        lv_1, d_1, lv_2, d_2, split_date = split_sample(log_vol, dates)
        res_h1 = run_scaling_analysis(lv_1, d_1, Q_VALUES, MAX_DELTA, "first_half")
        res_h2 = run_scaling_analysis(lv_2, d_2, Q_VALUES, MAX_DELTA, "second_half")

        H_h1, H_h2 = res_h1["H"], res_h2["H"]
        print(f"   H_full={H_full:.4f}  H_h1={H_h1:.4f}  H_h2={H_h2:.4f}")

        summary_rows.append(
            {
                "Asset": asset_name,
                "H_full_Parkinson": H_full,
                "H_first_half": H_h1,
                "H_second_half": H_h2,
                "R2_H_full": res_full["r2_H"],
                "n_days": len(log_vol),
            }
        )

        # Plots for selected assets
        if asset_name in ("SP100", "IBEX35"):
            sdf = res_full["scaling_df"]
            zdf = res_full["zeta_df"]
            if not sdf.empty and not zdf.empty:
                plot_scaling_log_log(
                    sdf, Q_VALUES, f"{asset_name} (Parkinson)", zdf,
                    save_path=os.path.join(RESULTS_DIR, f"exp3_pk_scaling_{asset_name}.png"),
                )
                plot_zeta_vs_q(
                    zdf, H_full, f"{asset_name} (Parkinson)",
                    save_path=os.path.join(RESULTS_DIR, f"exp3_pk_zeta_q_{asset_name}.png"),
                )

    summary_df = pd.DataFrame(summary_rows)
    out_csv = os.path.join(RESULTS_DIR, "exp3_parkinson_hurst_summary.csv")
    summary_df.to_csv(out_csv, index=False)

    print("\n\n  Parkinson Roughness Summary Table:")
    print(summary_df.to_string(index=False, float_format="%.4f"))

    print("\n  Qualitative validation vs published Parkinson H values:")
    for asset, pub_h in PUBLISHED_H_PK.items():
        row = summary_df[summary_df["Asset"] == asset]
        if row.empty:
            print(f"   {asset}: not found in results.")
            continue
        est_h = float(row["H_full_Parkinson"].iloc[0])
        diff = abs(est_h - pub_h)
        print(f"   {asset}: estimated H={est_h:.4f}, published H={pub_h:.4f}, |diff|={diff:.4f}")

    print(f"\n  Results saved to {out_csv}")
    return summary_df


if __name__ == "__main__":
    run_exp3()
