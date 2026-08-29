"""
Experiment 7: Forecasting Daily Log-Variance and Variance with RFSV vs Benchmarks.

Evaluates RFSV forecasts against AR(5), AR(10), HAR(3), and GARCH(1,1)
for daily GK volatility across 16 assets, April 2005 – April 2015.

Forecast horizons: 1, 5, 21 days.
Normalized performance ratio P = SSE_model / SSE_mean.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.data_loader import load_all_assets
from src.estimators import garman_klass_variance
from src.forecasting import (
    forecast_ar,
    forecast_garch,
    forecast_har,
    forecast_rfsv,
)
from src.scaling import run_scaling_analysis

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

FROM_DATE = "2005-04-19"
TO_DATE = "2015-04-22"
Q_VALUES = [0.5, 1.0, 1.5, 2.0, 3.0]
MAX_DELTA = 410
HORIZONS = [1, 5, 21]
WINDOW = 500  # rolling estimation window

# Published SP100 log-variance P values (Gatheral et al. 2018)
PUBLISHED_LOGVAR = {
    1: {"AR5": 0.451, "AR10": 0.446, "HAR": 0.443, "RFSV": 0.466},
    5: {"AR5": 0.644, "AR10": 0.635, "HAR": 0.546, "RFSV": 0.557},
    21: {"AR5": 0.897, "AR10": 0.894, "HAR": 0.734, "RFSV": 0.718},
}
PUBLISHED_VAR = {
    1: {"AR5": 0.901, "AR10": 1.01, "HAR": 0.769, "GARCH": 0.873, "RFSV": 0.655},
    5: {"AR5": 1.00, "AR10": 0.96, "HAR": 1.06, "GARCH": 1.14, "RFSV": 0.76},
    21: {"AR5": 1.42, "AR10": 1.33, "HAR": 0.989, "GARCH": 1.72, "RFSV": 0.898},
}


def normalized_ratio(actual: np.ndarray, forecast: np.ndarray, global_mean: float) -> float:
    """Compute P = sum((actual-forecast)^2) / sum((actual-mean)^2)."""
    sse_model = np.sum((actual - forecast) ** 2)
    sse_mean = np.sum((actual - global_mean) ** 2)
    if sse_mean <= 0:
        return np.nan
    return float(sse_model / sse_mean)


def estimate_rfsv_params(log_var: pd.Series) -> tuple:
    """
    Estimate H and nu^2 from log m(2, Delta) regression.
    nu^2 = exp(intercept) from log m(2,Delta) = intercept + 2H*log(Delta).
    Returns (H, nu_sq).
    """
    res = run_scaling_analysis(log_var, log_var.index, [1.0, 2.0], MAX_DELTA, "param_est")
    H = res["H"]
    zdf = res["zeta_df"]
    nu_sq = np.nan
    if not zdf.empty:
        row = zdf[zdf["q"] == 2.0]
        if not row.empty:
            intercept = float(row["intercept"].iloc[0])
            # log m(2,Delta) = intercept + 2H*log(Delta)
            # At Delta=1: log m(2,1) ≈ intercept = log(E[|d|^2]) ≈ log(nu^2)
            nu_sq = float(np.exp(intercept))
    return H, nu_sq


def run_asset_forecasting(
    asset_name: str, ohlc: pd.DataFrame
) -> list:
    """Run full forecasting pipeline for one asset; return list of result rows."""
    print(f"\n  [{asset_name}] Computing GK variance and log-variance ...")

    v_t = garman_klass_variance(ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"])
    pos_mask = v_t > 0
    v_t = v_t[pos_mask]
    if len(v_t) < WINDOW + max(HORIZONS) + 50:
        warnings.warn(f"    Too few observations for {asset_name}; skipping.")
        return []

    y_t = np.log(v_t)  # log-variance series
    n = len(y_t)
    global_mean_y = float(y_t.mean())
    global_mean_v = float(v_t.mean())

    # Estimate RFSV parameters from the full series
    print(f"    Estimating RFSV params (H, nu^2) ...")
    try:
        H, nu_sq = estimate_rfsv_params(y_t)
    except Exception as e:
        warnings.warn(f"    RFSV param estimation failed: {e}. Using H=0.08, nu_sq=0.04.")
        H, nu_sq = 0.08, 0.04
    if np.isnan(H) or H <= 0:
        H = 0.08
    if np.isnan(nu_sq) or nu_sq <= 0:
        nu_sq = 0.04
    print(f"    H={H:.4f}, nu^2={nu_sq:.4e}")

    rows = []

    for horizon in HORIZONS:
        print(f"    Horizon={horizon} ...")
        start = WINDOW
        # forecast_ar/har/rfsv all return n_out = N - train_start - delta elements,
        # where element k is the forecast for y[train_start + k + delta].
        T_out = n - horizon - start  # align with forecast function output length
        if T_out <= 0:
            warnings.warn(f"    Not enough data for horizon {horizon}.")
            continue

        actual_y = np.array([float(y_t.iloc[start + k + horizon]) for k in range(T_out)])
        actual_v = np.exp(actual_y)

        # ---- Log-variance forecasts ----
        # AR(5)
        fcast_ar5_y = forecast_ar(y_t.values, WINDOW, horizon, lags=5)
        fcast_ar5_y = fcast_ar5_y[:T_out]

        # AR(10)
        fcast_ar10_y = forecast_ar(y_t.values, WINDOW, horizon, lags=10)
        fcast_ar10_y = fcast_ar10_y[:T_out]

        # HAR(3)
        fcast_har_y = forecast_har(y_t.values, WINDOW, horizon)
        fcast_har_y = fcast_har_y[:T_out]

        # RFSV log-variance forecast
        fcast_rfsv_y = forecast_rfsv(y_t.values, WINDOW, horizon, H, nu_sq)
        fcast_rfsv_y = fcast_rfsv_y[:T_out]

        P_ar5_y = normalized_ratio(actual_y, fcast_ar5_y, global_mean_y)
        P_ar10_y = normalized_ratio(actual_y, fcast_ar10_y, global_mean_y)
        P_har_y = normalized_ratio(actual_y, fcast_har_y, global_mean_y)
        P_rfsv_y = normalized_ratio(actual_y, fcast_rfsv_y, global_mean_y)

        # ---- Variance forecasts ----
        # AR(5) on variance
        fcast_ar5_v = forecast_ar(v_t.values, WINDOW, horizon, lags=5)
        fcast_ar5_v = fcast_ar5_v[:T_out]

        # AR(10) on variance
        fcast_ar10_v = forecast_ar(v_t.values, WINDOW, horizon, lags=10)
        fcast_ar10_v = fcast_ar10_v[:T_out]

        # HAR on variance
        fcast_har_v = forecast_har(v_t.values, WINDOW, horizon)
        fcast_har_v = fcast_har_v[:T_out]

        # GARCH(1,1) on variance (from log returns implied by sqrt-GK)
        fcast_garch_v = forecast_garch(v_t.values, WINDOW, horizon)
        fcast_garch_v = fcast_garch_v[:T_out]

        # RFSV variance forecast with Gaussian correction
        fcast_rfsv_v = np.exp(fcast_rfsv_y + 2.0 * _c_correction(H) * nu_sq * (horizon ** (2.0 * H)))

        P_ar5_v = normalized_ratio(actual_v, fcast_ar5_v, global_mean_v)
        P_ar10_v = normalized_ratio(actual_v, fcast_ar10_v, global_mean_v)
        P_har_v = normalized_ratio(actual_v, fcast_har_v, global_mean_v)
        P_garch_v = normalized_ratio(actual_v, fcast_garch_v, global_mean_v)
        P_rfsv_v = normalized_ratio(actual_v, fcast_rfsv_v, global_mean_v)

        rows.append(
            {
                "Asset": asset_name,
                "Horizon": horizon,
                "H": H,
                "nu_sq": nu_sq,
                # Log-variance P
                "P_AR5_logvar": P_ar5_y,
                "P_AR10_logvar": P_ar10_y,
                "P_HAR_logvar": P_har_y,
                "P_RFSV_logvar": P_rfsv_y,
                # Variance P
                "P_AR5_var": P_ar5_v,
                "P_AR10_var": P_ar10_v,
                "P_HAR_var": P_har_v,
                "P_GARCH_var": P_garch_v,
                "P_RFSV_var": P_rfsv_v,
            }
        )

    return rows


def _c_correction(H: float) -> float:
    """Gaussian correction constant c = Gamma(3/2-H) / (Gamma(H+1/2)*Gamma(2-2H))."""
    from scipy.special import gamma
    try:
        return float(gamma(1.5 - H) / (gamma(H + 0.5) * gamma(2.0 - 2.0 * H)))
    except Exception:
        return 1.0


def run_exp7(asset_data: dict = None) -> pd.DataFrame:
    """Execute Experiment 7 and return forecasting P-ratio table."""
    print("=" * 60)
    print("EXP 7: Forecasting Log-Variance & Variance (RFSV vs Benchmarks)")
    print("=" * 60)

    if asset_data is None:
        print("\n[1] Loading OHLC data for all 16 assets ...")
        asset_data = load_all_assets(FROM_DATE, TO_DATE)
    else:
        print("\n[1] Using provided asset data.")

    if not asset_data:
        warnings.warn("No asset data; cannot run Exp 7.")
        return pd.DataFrame()

    all_rows = []
    for asset_name, ohlc in asset_data.items():
        rows = run_asset_forecasting(asset_name, ohlc)
        all_rows.extend(rows)

    if not all_rows:
        warnings.warn("No forecasting results generated.")
        return pd.DataFrame()

    results_df = pd.DataFrame(all_rows)

    out_csv = os.path.join(RESULTS_DIR, "exp7_forecast_P_ratios.csv")
    results_df.to_csv(out_csv, index=False)
    print(f"\n\n  P-ratio table saved to {out_csv}")

    # Summary: print log-variance P table
    print("\n  Log-Variance P Ratios:")
    logvar_cols = ["Asset", "Horizon", "P_AR5_logvar", "P_AR10_logvar", "P_HAR_logvar", "P_RFSV_logvar"]
    print(results_df[logvar_cols].to_string(index=False, float_format="%.4f"))

    print("\n  Variance P Ratios:")
    var_cols = ["Asset", "Horizon", "P_AR5_var", "P_AR10_var", "P_HAR_var", "P_GARCH_var", "P_RFSV_var"]
    print(results_df[var_cols].to_string(index=False, float_format="%.4f"))

    # Published comparison for SP100
    sp100 = results_df[results_df["Asset"] == "SP100"]
    if not sp100.empty:
        print("\n  SP100 Log-Var P vs Published:")
        print("  " + "=" * 50)
        for h in HORIZONS:
            row = sp100[sp100["Horizon"] == h]
            if row.empty:
                continue
            pub = PUBLISHED_LOGVAR.get(h, {})
            r = row.iloc[0]
            print(f"  h={h:2d}: AR5={r.P_AR5_logvar:.3f}(pub:{pub.get('AR5','?')}) "
                  f"AR10={r.P_AR10_logvar:.3f}(pub:{pub.get('AR10','?')}) "
                  f"HAR={r.P_HAR_logvar:.3f}(pub:{pub.get('HAR','?')}) "
                  f"RFSV={r.P_RFSV_logvar:.3f}(pub:{pub.get('RFSV','?')})")

    # Plot SP100 P ratios across horizons
    if not sp100.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        models_lv = ["P_AR5_logvar", "P_AR10_logvar", "P_HAR_logvar", "P_RFSV_logvar"]
        labels_lv = ["AR(5)", "AR(10)", "HAR", "RFSV"]
        models_v = ["P_AR5_var", "P_AR10_var", "P_HAR_var", "P_GARCH_var", "P_RFSV_var"]
        labels_v = ["AR(5)", "AR(10)", "HAR", "GARCH", "RFSV"]
        horizons_vals = [1, 5, 21]
        for col_m, labels, ax, title in [
            (models_lv, labels_lv, axes[0], "Log-Variance P Ratio"),
            (models_v, labels_v, axes[1], "Variance P Ratio"),
        ]:
            for m, lb in zip(col_m, labels):
                vals = [float(sp100.loc[sp100["Horizon"] == h, m].values[0])
                        if not sp100.loc[sp100["Horizon"] == h].empty else np.nan
                        for h in horizons_vals]
                ax.plot(horizons_vals, vals, marker="o", label=lb)
            ax.axhline(1.0, color="gray", linestyle="--", lw=1, label="Benchmark=1")
            ax.set_xlabel("Horizon (days)")
            ax.set_ylabel("P ratio (lower=better)")
            ax.set_title(f"SP100 – {title}")
            ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "exp7_sp100_forecast_P_ratios.png"), bbox_inches="tight")
        plt.close()
        print("\n  SP100 P-ratio plot saved.")

    return results_df


if __name__ == "__main__":
    run_exp7()
