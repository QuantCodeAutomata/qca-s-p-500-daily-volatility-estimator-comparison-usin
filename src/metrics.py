"""
Error metrics for volatility estimator comparison.

Implements MSE, MAD, proportional bias, and standard deviation
for comparing estimators against a realized-volatility benchmark.
"""

from typing import Dict

import numpy as np
import pandas as pd


def _align(estimated: pd.Series, benchmark: pd.Series) -> tuple:
    """Align two series on common non-NaN indices."""
    combined = pd.concat([estimated, benchmark], axis=1).dropna()
    return combined.iloc[:, 0], combined.iloc[:, 1]


def compute_mse(estimated: pd.Series, benchmark: pd.Series) -> float:
    """Mean squared error: mean((estimated - benchmark)^2).

    Parameters
    ----------
    estimated: Estimator series.
    benchmark: Realized-volatility benchmark.

    Returns
    -------
    float MSE.
    """
    e, b = _align(estimated, benchmark)
    return float(np.mean((e.values - b.values) ** 2))


def compute_mad(estimated: pd.Series, benchmark: pd.Series) -> float:
    """Mean absolute deviation: mean(|estimated - benchmark|).

    Returns
    -------
    float MAD.
    """
    e, b = _align(estimated, benchmark)
    return float(np.mean(np.abs(e.values - b.values)))


def compute_proportional_bias(estimated: pd.Series, benchmark: pd.Series) -> float:
    """Proportional bias: mean(estimated/benchmark - 1).

    Dates where benchmark == 0 are excluded.

    Returns
    -------
    float proportional bias.
    """
    e, b = _align(estimated, benchmark)
    mask = b.values != 0
    if mask.sum() == 0:
        return np.nan
    return float(np.mean(e.values[mask] / b.values[mask] - 1))


def compute_std(series: pd.Series) -> float:
    """Sample standard deviation of series.

    Returns
    -------
    float standard deviation (ddof=1).
    """
    return float(series.dropna().std(ddof=1))


def compare_estimators(
    estimators: Dict[str, pd.Series],
    benchmark: pd.Series,
) -> pd.DataFrame:
    """Compute comparison table for multiple estimators vs a benchmark.

    Parameters
    ----------
    estimators: Dict {name: Series}.
    benchmark:  Realized-volatility benchmark series.

    Returns
    -------
    DataFrame with columns [Estimator, MSE, MAD, Prop.Bias, Std.Dev],
    sorted by MSE ascending.
    """
    rows = []
    for name, est in estimators.items():
        rows.append(
            {
                "Estimator": name,
                "MSE": compute_mse(est, benchmark),
                "MAD": compute_mad(est, benchmark),
                "Prop.Bias": compute_proportional_bias(est, benchmark),
                "Std.Dev": compute_std(est),
            }
        )
    result = pd.DataFrame(rows).sort_values("MSE").reset_index(drop=True)
    return result
