"""
RFSV / FSV simulation.

Provides:
  - Fractional Brownian motion (fBm) generation via Davies-Harte (exact method).
  - RFSV / FSV daily log-volatility recursion:
    X_{n+1} - X_n = nu*(W_{n+1}^H - W_n^H) + alpha*(m - X_n)
  - Non-mean-reverting FSV baseline:
    X_t = X_0 + nu * W_t^H

Reference: Gatheral et al. (2018); Davies & Harte (1987).
"""

from typing import Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Fractional Brownian motion — Davies-Harte method
# Custom — Context7 found no library equivalent (exact DH construction)
# ---------------------------------------------------------------------------

def _acf_fbm(H: float, n: int) -> np.ndarray:
    """Autocovariance function of fBm increments (fGn).

    gamma(k) = 0.5*(|k+1|^{2H} - 2*|k|^{2H} + |k-1|^{2H})

    Parameters
    ----------
    H: Hurst exponent.
    n: Length of fGn (number of increments).

    Returns
    -------
    Array of length n with gamma(0), gamma(1), ..., gamma(n-1).
    """
    k = np.arange(n, dtype=float)
    gamma = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * np.abs(k) ** (2 * H) + np.abs(k - 1) ** (2 * H))
    return gamma


def generate_fbm(
    n: int,
    H: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate a fractional Brownian motion path W_0, W_1, ..., W_n.

    Uses the Davies-Harte (circulant embedding) exact method.
    Unit-variance fGn: Var(W_{t+1} - W_t) = 1 for all t.

    Parameters
    ----------
    n:   Number of steps (path has length n+1, indices 0..n).
    H:   Hurst exponent in (0,1).
    rng: NumPy random Generator for reproducibility.

    Returns
    -------
    1D array of length n+1 starting at W_0 = 0.
    """
    if rng is None:
        rng = np.random.default_rng()

    m = 2 * n

    # Correct circulant first row: [gamma(0), ..., gamma(n), gamma(n-1), ..., gamma(1)]
    # gamma(k) = 0.5*((k+1)^{2H} - 2*k^{2H} + |k-1|^{2H}) — fGn autocovariance
    k_arr = np.arange(n + 1, dtype=float)
    gamma = 0.5 * (
        (k_arr + 1) ** (2 * H)
        - 2 * k_arr ** (2 * H)
        + np.abs(k_arr - 1) ** (2 * H)
    )
    c = np.empty(m)
    c[: n + 1] = gamma                # gamma(0) ... gamma(n)
    c[n + 1 :] = gamma[n - 1 : 0 : -1]  # gamma(n-1) ... gamma(1)

    # Eigenvalues via rfft of circulant first row (all should be >= 0)
    lam = np.real(np.fft.rfft(c))
    lam = np.maximum(lam, 0.0)         # clamp numerical negatives

    kk = len(lam)  # = m // 2 + 1

    # Davies-Harte: build Hermitian spectral weights
    # Scaling: E[|W[k]|^2] = lam[k]/m so that Cov(fgn[j], fgn[j+l]) = gamma(l)
    V1 = rng.standard_normal(kk)
    V2 = rng.standard_normal(kk)
    W = np.empty(kk, dtype=complex)
    W[0] = np.sqrt(lam[0] / m) * V1[0]           # real (DC)
    W[-1] = np.sqrt(lam[-1] / m) * V1[-1]         # real (Nyquist, m even)
    mid = slice(1, kk - 1)
    W[mid] = np.sqrt(lam[mid] / (2 * m)) * (V1[mid] + 1j * V2[mid])

    # irfft and multiply by m: yields fGn with Var = gamma(0) = 1
    # (Analytical: Cov(irfft(W)[j]*m, irfft(W)[j+l]*m) = gamma(l))
    fgn = np.fft.irfft(W, n=m)[:n] * m   # length n

    # Cumulative sum → fBm path W_0 = 0, W_1, ..., W_n
    path = np.concatenate(([0.0], np.cumsum(fgn)))
    return path


# ---------------------------------------------------------------------------
# RFSV / FSV log-volatility recursion
# ---------------------------------------------------------------------------

def simulate_rfsv(
    n_days: int,
    H: float,
    nu: float,
    m: float,
    X0: float,
    alpha: float,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate RFSV log-volatility path via discrete recursion.

    X_{t+1} - X_t = nu*(W_{t+1}^H - W_t^H) + alpha*(m - X_t)

    Parameters
    ----------
    n_days: Number of daily steps (output length n_days+1).
    H:      Hurst exponent.
    nu:     Volatility-of-volatility parameter.
    m:      Long-run mean of log-volatility.
    X0:     Initial log-volatility.
    alpha:  Mean-reversion speed.
    rng:    Random Generator.

    Returns
    -------
    (X, W_H): X[i] is log-volatility on day i; W_H is fBm path.
    """
    W_H = generate_fbm(n_days, H, rng=rng)  # length n_days+1
    X = np.empty(n_days + 1)
    X[0] = X0
    for t in range(n_days):
        dW = W_H[t + 1] - W_H[t]
        X[t + 1] = X[t] + nu * dW + alpha * (m - X[t])
    return X, W_H


def simulate_fsv_non_mean_reverting(
    n_days: int,
    H: float,
    nu: float,
    sigma0_log: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Non-mean-reverting FSV: X_t = X_0 + nu * W_t^H.

    Parameters
    ----------
    n_days:     Number of daily steps.
    H:          Hurst exponent (smooth: H > 0.5).
    nu:         Vol-of-vol scaling.
    sigma0_log: Starting log-volatility X_0.
    rng:        Random Generator.

    Returns
    -------
    (X, W_H).
    """
    W_H = generate_fbm(n_days, H, rng=rng)
    X = sigma0_log + nu * W_H
    return X, W_H
