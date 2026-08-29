"""
Visualization utilities for rough-volatility experiments.

All plots use matplotlib/seaborn, are properly labeled,
and optionally saved to disk.
"""

from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for server environments
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as sp_stats
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams.update({"figure.dpi": 100, "font.size": 11})

_COLORS = plt.cm.tab10.colors  # type: ignore


# ---------------------------------------------------------------------------
# Experiment 1 plots
# ---------------------------------------------------------------------------

def plot_volatility_timeseries(
    rv: pd.Series,
    gk: pd.Series,
    title: str = "Realized vs Garman-Klass Volatility",
    save_path: Optional[str] = None,
) -> None:
    """Overlay time-series of realized volatility and GK volatility.

    Parameters
    ----------
    rv:        Realized volatility series (daily).
    gk:        GK volatility series (daily).
    title:     Figure title.
    save_path: If given, save figure to this path.
    """
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(rv.index, rv.values, color=_COLORS[0], lw=0.8, label="Realized Vol (Oxford-Man RV5)")
    ax.plot(gk.index, gk.values, color=_COLORS[1], lw=0.8, alpha=0.8, label="Garman-Klass Vol")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Volatility")
    ax.set_title(title)
    ax.legend(loc="upper right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_gk_vs_rv_scatter(
    gk: pd.Series,
    rv: pd.Series,
    save_path: Optional[str] = None,
) -> None:
    """Scatter plot of GK volatility vs realized volatility.

    Parameters
    ----------
    gk:        GK volatility series.
    rv:        Realized volatility benchmark.
    save_path: If given, save figure to this path.
    """
    combined = pd.concat([gk, rv], axis=1).dropna()
    g_vals, r_vals = combined.iloc[:, 0].values, combined.iloc[:, 1].values
    corr = np.corrcoef(g_vals, r_vals)[0, 1]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(r_vals, g_vals, s=4, alpha=0.4, color=_COLORS[0])
    lim_max = max(r_vals.max(), g_vals.max()) * 1.05
    ax.plot([0, lim_max], [0, lim_max], "k--", lw=1, label="45° line")
    ax.set_xlabel("Realized Volatility (Oxford-Man)")
    ax.set_ylabel("Garman-Klass Volatility")
    ax.set_title(f"GK vs RV  (ρ = {corr:.3f})")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Scaling plots (Experiments 2, 3, 5, 6)
# ---------------------------------------------------------------------------

def plot_scaling_log_log(
    scaling_df: pd.DataFrame,
    q_values: List[float],
    asset_name: str,
    zeta_df: Optional[pd.DataFrame] = None,
    save_path: Optional[str] = None,
) -> None:
    """Log m(q,Δ) vs log Δ for each q with optional regression overlay.

    Parameters
    ----------
    scaling_df: Output of compute_scaling_moments.
    q_values:   Moment orders to plot.
    asset_name: Asset label for title.
    zeta_df:    If provided, overlay fitted regression lines.
    save_path:  If given, save figure to this path.
    """
    fig, ax = plt.subplots(figsize=(9, 6))
    for i, q in enumerate(q_values):
        sub = scaling_df[scaling_df["q"] == q].dropna(subset=["log_m", "log_delta"])
        color = _COLORS[i % len(_COLORS)]
        ax.scatter(sub["log_delta"], sub["log_m"], s=6, color=color, alpha=0.6)
        if zeta_df is not None:
            zrow = zeta_df[zeta_df["q"] == q]
            if not zrow.empty:
                zeta = float(zrow["zeta_q"].iloc[0])
                intercept = float(zrow["intercept"].iloc[0])
                ld = sub["log_delta"].values
                ax.plot(ld, intercept + zeta * ld, color=color, lw=1.5, label=f"q={q}")
            else:
                ax.plot([], [], color=color, label=f"q={q}")
        else:
            ax.plot(sub["log_delta"], sub["log_m"], color=color, lw=1.2, label=f"q={q}")

    ax.set_xlabel("log Δ (calendar days)")
    ax.set_ylabel("log m(q, Δ)")
    ax.set_title(f"{asset_name}: Scaling log m(q,Δ) vs log Δ")
    ax.legend(title="q", loc="upper left", fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_zeta_vs_q(
    zeta_df: pd.DataFrame,
    H: float,
    asset_name: str,
    save_path: Optional[str] = None,
) -> None:
    """Plot zeta_q vs q with fitted H*q line.

    Parameters
    ----------
    zeta_df:   Output of estimate_zeta_q.
    H:         Estimated Hurst exponent.
    asset_name: Asset label.
    save_path: If given, save figure.
    """
    q_vals = zeta_df["q"].values
    z_vals = zeta_df["zeta_q"].values

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(q_vals, z_vals, s=60, zorder=5, color=_COLORS[0], label="zeta_q")
    q_fine = np.linspace(0, q_vals.max() * 1.05, 100)
    ax.plot(q_fine, H * q_fine, "r--", lw=1.5, label=f"H·q (H={H:.4f})")
    ax.set_xlabel("q")
    ax.set_ylabel("ζ_q")
    ax.set_title(f"{asset_name}: ζ_q vs q  (H = {H:.4f})")
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Distributional plots (Experiment 4)
# ---------------------------------------------------------------------------

def plot_increment_histograms(
    increments_dict: Dict[int, np.ndarray],
    H: float,
    asset_name: str,
    save_path: Optional[str] = None,
) -> None:
    """Multi-panel histogram of log-vol increments with Gaussian overlay.

    Parameters
    ----------
    increments_dict: {delta: increments_array}.
    H:               Hurst exponent (for annotation).
    asset_name:      Asset label.
    save_path:       If given, save figure.
    """
    deltas = sorted(increments_dict.keys())
    n = len(deltas)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    axes = np.array(axes).flatten() if n > 1 else [axes]

    for ax, delta in zip(axes, deltas):
        arr = increments_dict[delta]
        mu, sigma = arr.mean(), arr.std(ddof=1)
        ax.hist(arr, bins=50, density=True, alpha=0.55, color=_COLORS[0], label="Empirical")
        x = np.linspace(arr.min(), arr.max(), 300)
        ax.plot(x, sp_stats.norm.pdf(x, mu, sigma), "r-", lw=1.8, label=f"N({mu:.3f},{sigma:.3f})")
        ax.set_title(f"Δ = {delta} days")
        ax.set_xlabel("Increment")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle(f"{asset_name}: Log-vol increments (H={H:.4f})", y=1.01)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def plot_rescaled_increments(
    increments_dict: Dict[int, np.ndarray],
    H: float,
    asset_name: str,
    save_path: Optional[str] = None,
) -> None:
    """KDE of increments rescaled by Δ^H on a common axis.

    Parameters
    ----------
    increments_dict: {delta: increments_array}.
    H:               Hurst exponent for rescaling.
    asset_name:      Asset label.
    save_path:       If given, save figure.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    deltas = sorted(increments_dict.keys())
    for i, delta in enumerate(deltas):
        arr = increments_dict[delta] / (delta ** H)
        color = _COLORS[i % len(_COLORS)]
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(arr)
        x = np.linspace(-6, 6, 400)
        ax.plot(x, kde(x), color=color, lw=1.5, label=f"Δ={delta}")

    # Overlay standard Gaussian
    x = np.linspace(-6, 6, 400)
    ax.plot(x, sp_stats.norm.pdf(x), "k--", lw=2, label="N(0,1)")
    ax.set_xlabel(f"Increment / Δ^{H:.3f}")
    ax.set_ylabel("Density")
    ax.set_title(f"{asset_name}: Rescaled increments (H={H:.4f})")
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Forecasting heatmap (Experiment 7)
# ---------------------------------------------------------------------------

def plot_forecast_heatmap(
    pivot: pd.DataFrame,
    title: str,
    save_path: Optional[str] = None,
) -> None:
    """Heatmap of normalized forecast error ratio P.

    Parameters
    ----------
    pivot:     DataFrame with assets as index and (model, horizon) as columns.
    title:     Figure title.
    save_path: If given, save figure.
    """
    fig, ax = plt.subplots(figsize=(max(10, pivot.shape[1] * 1.2), max(6, pivot.shape[0] * 0.5)))
    sns.heatmap(
        pivot.astype(float),
        annot=True,
        fmt=".3f",
        cmap="RdYlGn_r",
        center=1.0,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.close()
