"""
Experiment 5: RFSV Simulation Validation.

Simulates an RFSV latent volatility path, generates intraday prices,
recovers daily realized and GK volatility proxies, and tests whether
recovered proxies preserve the latent rough scaling.

Parameters from paper: H=0.08, nu=0.3, m=-5, X0=-5, alpha=5e-4, 2521 days.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.intraday_sim import (
    garman_klass_from_ohlc_df,
    simulate_daily_ohlc_and_rv,
)
from src.rough_sim import simulate_rfsv
from src.scaling import compute_log_volatility, run_scaling_analysis

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Paper parameters
N_DAYS = 2521
H_SIM = 0.08
NU = 0.3
M_LOG = -5.0   # long-run mean of log-vol
X0 = -5.0
ALPHA = 5e-4
M_INTRADAY = 390  # intraday steps per day (~1-min for 6.5-hour session)
RANDOM_SEED = 42
Q_VALUES = [0.5, 1.0, 1.5, 2.0, 3.0]
MAX_DELTA = 200  # reduced for simulation (no calendar gap effect)


def run_exp5() -> dict:
    """Execute Experiment 5 and return scaling comparison."""
    print("=" * 60)
    print("EXP 5: RFSV Simulation Validation")
    print("=" * 60)
    print(f"  H={H_SIM}, nu={NU}, m={M_LOG}, X0={X0}, alpha={ALPHA}, days={N_DAYS}")

    rng = np.random.default_rng(RANDOM_SEED)

    # ------------------------------------------------------------------
    # 1. Simulate latent RFSV log-volatility
    # ------------------------------------------------------------------
    print("\n[1] Simulating RFSV latent log-volatility path ...")
    X, W_H = simulate_rfsv(N_DAYS, H_SIM, NU, M_LOG, X0, ALPHA, rng=rng)
    sigma_latent = np.exp(X[1:])  # shape (N_DAYS,); X[0] is X0

    # ------------------------------------------------------------------
    # 2. Simulate intraday prices and extract OHLC + RV
    # ------------------------------------------------------------------
    print(f"\n[2] Simulating intraday prices ({M_INTRADAY} steps/day) ...")
    rng2 = np.random.default_rng(RANDOM_SEED + 1)
    sim_df = simulate_daily_ohlc_and_rv(sigma_latent, M_INTRADAY, rng=rng2)
    print(f"   Intraday simulation done: {len(sim_df)} days.")

    # GK variance from simulated OHLC
    gk_var = garman_klass_from_ohlc_df(sim_df)
    gk_var_clipped = np.maximum(gk_var, 0)

    # RV variance from intraday returns
    rv_var = sim_df["rv_variance"].values

    # ------------------------------------------------------------------
    # 3. Compute log-volatility for each series
    # ------------------------------------------------------------------
    # Latent: log sigma = X[1:]  (already in log space)
    y_latent = X[1:]

    # RV proxy
    rv_pos = rv_var > 0
    y_rv = np.where(rv_pos, 0.5 * np.log(np.where(rv_pos, rv_var, 1.0)), np.nan)

    # GK proxy
    gk_pos = gk_var_clipped > 0
    y_gk = np.where(gk_pos, 0.5 * np.log(np.where(gk_pos, gk_var_clipped, 1.0)), np.nan)

    # Create pandas Series with integer day index
    # Use daily (not business-day) freq: each sim step = 1 calendar day
    idx = pd.date_range("2005-04-19", periods=N_DAYS, freq="D")

    def _make_series(y):
        s = pd.Series(y, index=idx)
        return s.dropna()

    s_latent = _make_series(y_latent)
    s_rv = _make_series(y_rv)
    s_gk = _make_series(y_gk)

    print(f"   Latent: {len(s_latent)} obs  RV: {len(s_rv)} obs  GK: {len(s_gk)} obs")

    # ------------------------------------------------------------------
    # 4. Scaling analysis for each series
    # ------------------------------------------------------------------
    print("\n[3] Running scaling analysis (may take a few minutes) ...")

    results = {}
    for name, series in [("Latent", s_latent), ("RV", s_rv), ("GK", s_gk)]:
        print(f"   {name} ...")
        res = run_scaling_analysis(series, series.index, Q_VALUES, MAX_DELTA, name)
        results[name] = res
        print(f"   {name}: H = {res['H']:.4f}")

    # ------------------------------------------------------------------
    # 5. Save results
    # ------------------------------------------------------------------
    sim_rows = [
        {"Series": name, "H_estimated": res["H"], "R2": res["r2_H"]}
        for name, res in results.items()
    ]
    sim_df_out = pd.DataFrame(sim_rows)
    out_csv = os.path.join(RESULTS_DIR, "exp5_simulation_H_comparison.csv")
    sim_df_out.to_csv(out_csv, index=False)
    print(f"\n  H comparison saved to {out_csv}")
    print(sim_df_out.to_string(index=False, float_format="%.4f"))

    # ------------------------------------------------------------------
    # 6. Scaling comparison plot
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ["blue", "green", "red"]
    for ax, (name, res), color in zip(axes, results.items(), colors):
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
        ax.set_title(f"{name} (H={res['H']:.4f})")
        ax.set_xlabel("log Δ")
        ax.set_ylabel("log m(q,Δ)")
        ax.legend(fontsize=8)
    fig.suptitle(f"RFSV Simulation: Scaling (input H={H_SIM})", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp5_simulation_scaling.png"), bbox_inches="tight")
    plt.close()
    print("   Scaling comparison plot saved.")

    print(f"\n  Expected: latent H ~ {H_SIM}, recovered H values close but potentially biased.")
    return results


if __name__ == "__main__":
    run_exp5()
