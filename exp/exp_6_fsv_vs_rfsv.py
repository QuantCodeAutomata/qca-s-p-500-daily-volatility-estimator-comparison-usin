"""
Experiment 6: FSV vs RFSV Discrimination via Simulation.

Simulates classical FSV (H=0.7) and RFSV (H=0.08) and compares their
recovered scaling behaviors to demonstrate that smooth-persistence FSV
is inconsistent with empirical roughness patterns.

Published expected H_recovered:
  - FSV H=0.7: RV proxy ~0.69, GK proxy ~0.64
  - RFSV H=0.08: both proxies show rough scaling
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.intraday_sim import (
    garman_klass_from_ohlc_df,
    simulate_daily_ohlc_and_rv,
)
from src.rough_sim import simulate_fsv_non_mean_reverting, simulate_rfsv
from src.scaling import run_scaling_analysis

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

N_DAYS = 2521
M_INTRADAY = 390
Q_VALUES = [1.0, 2.0, 3.0, 4.0, 5.0]
MAX_DELTA = 200

# Scenario parameters (from paper Table 2)
SCENARIOS = {
    "FSV_toy": {"H": 0.7, "nu": 0.25, "alpha": 0.0, "m": 0.0, "X0": 0.0, "mean_rev": False},
    "FSV_mean_rev": {"H": 0.7, "nu": 0.25, "alpha": 0.25, "m": -4.5, "X0": -4.5, "mean_rev": True},
    "RFSV": {"H": 0.08, "nu": 0.45, "alpha": 5e-4, "m": -5.0, "X0": -5.0, "mean_rev": True},
}

# Discretization test parameters
INTRADAY_FREQS = {
    "1min": 480,    # 8 hours * 60 min
    "5min": 96,
    "10min": 48,
}


def simulate_scenario(params: dict, seed: int = 42) -> dict:
    """Simulate one FSV/RFSV scenario and return log-vol series dict."""
    rng = np.random.default_rng(seed)
    H = params["H"]
    nu = params["nu"]
    mean_rev = params["mean_rev"]

    if mean_rev:
        X, _ = simulate_rfsv(N_DAYS, H, nu, params["m"], params["X0"], params["alpha"], rng=rng)
        sigma_latent = np.exp(X[1:])
        y_latent = X[1:]
    else:
        X, _ = simulate_fsv_non_mean_reverting(N_DAYS, H, nu, sigma0_log=params["X0"], rng=rng)
        sigma_latent = np.exp(X[1:])
        y_latent = X[1:]

    rng2 = np.random.default_rng(seed + 100)
    sim_ohlc = simulate_daily_ohlc_and_rv(sigma_latent, M_INTRADAY, rng=rng2)

    rv_var = sim_ohlc["rv_variance"].values
    gk_var = garman_klass_from_ohlc_df(sim_ohlc)
    gk_var = np.maximum(gk_var, 0)

    # Use calendar-day freq so each sim step = 1 calendar day
    idx = pd.date_range("2005-04-19", periods=N_DAYS, freq="D")

    y_rv = np.where(rv_var > 0, 0.5 * np.log(np.where(rv_var > 0, rv_var, 1.0)), np.nan)
    y_gk = np.where(gk_var > 0, 0.5 * np.log(np.where(gk_var > 0, gk_var, 1.0)), np.nan)

    def _s(y):
        return pd.Series(y, index=idx).dropna()

    return {"Latent": _s(y_latent), "RV": _s(y_rv), "GK": _s(y_gk)}


def run_exp6() -> pd.DataFrame:
    """Execute Experiment 6 and return H comparison table."""
    print("=" * 60)
    print("EXP 6: FSV vs RFSV Discrimination")
    print("=" * 60)

    summary_rows = []

    # ------------------------------------------------------------------
    # Part A & B: Scenario comparison
    # ------------------------------------------------------------------
    fig_rows = len(SCENARIOS)
    fig, axes = plt.subplots(fig_rows, 3, figsize=(15, 5 * fig_rows))

    for row_idx, (scenario_name, params) in enumerate(SCENARIOS.items()):
        print(f"\n[Scenario] {scenario_name}: H={params['H']}, nu={params['nu']}, "
              f"alpha={params.get('alpha', 0)}")
        series_dict = simulate_scenario(params, seed=42)

        for col_idx, (series_name, series) in enumerate(series_dict.items()):
            print(f"   Running scaling for {series_name} ...")
            res = run_scaling_analysis(series, series.index, Q_VALUES, MAX_DELTA, series_name)
            H_est = res["H"]
            print(f"   {series_name}: H = {H_est:.4f}")

            summary_rows.append(
                {
                    "Scenario": scenario_name,
                    "Series": series_name,
                    "H_input": params["H"],
                    "H_estimated": H_est,
                    "R2": res["r2_H"],
                }
            )

            # Plot
            ax = axes[row_idx, col_idx]
            sdf = res["scaling_df"]
            zdf = res["zeta_df"]
            for i, q in enumerate(Q_VALUES):
                sub = sdf[sdf["q"] == q].dropna(subset=["log_m", "log_delta"])
                ax.scatter(sub["log_delta"], sub["log_m"], s=4, alpha=0.5)
                if not zdf.empty:
                    zrow = zdf[zdf["q"] == q]
                    if not zrow.empty:
                        z, ic = float(zrow["zeta_q"].iloc[0]), float(zrow["intercept"].iloc[0])
                        ld = sub["log_delta"].values
                        if len(ld) > 0:
                            ax.plot(ld, ic + z * ld, lw=1.2, label=f"q={q}")
            ax.set_title(f"{scenario_name} | {series_name}\nH_est={H_est:.4f}, H_in={params['H']}")
            ax.set_xlabel("log Δ")
            ax.set_ylabel("log m(q,Δ)")
            if col_idx == 0:
                ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp6_fsv_rfsv_scaling.png"), bbox_inches="tight")
    plt.close()
    print("\n   Scaling comparison plot saved.")

    # ------------------------------------------------------------------
    # Part C: Discretization test (FSV_mean_rev scenario)
    # ------------------------------------------------------------------
    print("\n[Part C] Discretization/frequency test ...")
    fsv_params = SCENARIOS["FSV_mean_rev"]
    rng = np.random.default_rng(99)
    X_fsv, _ = simulate_rfsv(
        N_DAYS, fsv_params["H"], fsv_params["nu"],
        fsv_params["m"], fsv_params["X0"], fsv_params["alpha"], rng=rng
    )
    sigma_fsv = np.exp(X_fsv[1:])

    fig2, ax2 = plt.subplots(figsize=(8, 5))
    colors = ["blue", "green", "orange"]
    idx2 = pd.date_range("2005-04-19", periods=N_DAYS, freq="D")

    for (freq_name, M), color in zip(INTRADAY_FREQS.items(), colors):
        rng_f = np.random.default_rng(200)
        sim_f = simulate_daily_ohlc_and_rv(sigma_fsv, M, rng=rng_f)
        rv_f = sim_f["rv_variance"].values
        pos = rv_f > 0
        y_rv_f = np.where(pos, 0.5 * np.log(np.where(pos, rv_f, 1.0)), np.nan)
        s_rv_f = pd.Series(y_rv_f, index=idx2).dropna()
        res_f = run_scaling_analysis(s_rv_f, s_rv_f.index, [1.0, 2.0], min(MAX_DELTA, 100), freq_name)
        H_f = res_f["H"]
        print(f"   {freq_name} ({M} obs/day): H_RV = {H_f:.4f}")
        sdf_f = res_f["scaling_df"]
        sub_q2 = sdf_f[sdf_f["q"] == 2.0].dropna(subset=["log_m", "log_delta"])
        ax2.plot(sub_q2["log_delta"], sub_q2["log_m"], color=color, label=f"{freq_name} (H={H_f:.4f})")
        summary_rows.append({
            "Scenario": f"FSV_discret_{freq_name}",
            "Series": "RV",
            "H_input": fsv_params["H"],
            "H_estimated": H_f,
            "R2": res_f["r2_H"],
        })

    ax2.set_xlabel("log Δ")
    ax2.set_ylabel("log m(2,Δ)")
    ax2.set_title("FSV Discretization Test: RV scaling at different intraday frequencies")
    ax2.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp6_discretization_test.png"), bbox_inches="tight")
    plt.close()
    print("   Discretization test plot saved.")

    # ------------------------------------------------------------------
    # Save summary
    # ------------------------------------------------------------------
    summary_df = pd.DataFrame(summary_rows)
    out_csv = os.path.join(RESULTS_DIR, "exp6_fsv_rfsv_H_comparison.csv")
    summary_df.to_csv(out_csv, index=False)
    print(f"\n  Summary saved to {out_csv}")
    print(summary_df.to_string(index=False, float_format="%.4f"))

    return summary_df


if __name__ == "__main__":
    run_exp6()
