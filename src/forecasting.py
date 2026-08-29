"""
Volatility forecasting models for daily log-variance and variance.

Implements:
  - RFSV conditional-expectation kernel forecaster
  - AR(p) direct multi-step forecaster
  - HAR(3) direct multi-step forecaster  (Corsi 2009)
  - GARCH(1,1) multi-step variance forecaster

Using arch for GARCH.  # Context7 confirmed: arch package GARCH implementation
Custom — RFSV kernel: Context7 found no library equivalent (paper Eq. RFSV kernel)
"""

import warnings
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.special as sp_special
import statsmodels.api as sm
from arch import arch_model


# ---------------------------------------------------------------------------
# Normalized performance ratio P
# ---------------------------------------------------------------------------

def normalized_ratio_P(
    actuals: np.ndarray,
    forecasts: np.ndarray,
    y_bar: float,
) -> float:
    """Compute normalized forecast error ratio P.

    P = sum((y_actual - y_hat)^2) / sum((y_actual - y_bar)^2)

    A value P < 1 indicates the model beats a naive mean forecast.

    Parameters
    ----------
    actuals:   Out-of-sample actual values.
    forecasts: Model forecasts aligned with actuals.
    y_bar:     Global mean (full-sample empirical mean).

    Returns
    -------
    float P.
    """
    ss_model = np.sum((actuals - forecasts) ** 2)
    ss_mean = np.sum((actuals - y_bar) ** 2)
    if ss_mean == 0:
        return np.nan
    return float(ss_model / ss_mean)


# ---------------------------------------------------------------------------
# RFSV kernel forecaster
# ---------------------------------------------------------------------------

def rfsv_kernel_weights(
    H: float,
    delta: int,
    lookback: int,
) -> np.ndarray:
    """Compute RFSV conditional-expectation kernel weights.

    The kernel (from Gatheral et al. 2018):
        w(u) = (cos(H*pi)/pi) * Delta^{H+1/2} / ((u + Delta) * u^{H+1/2})

    Discretised on u = 1, 2, ..., lookback (integer calendar days).

    Parameters
    ----------
    H:        Hurst exponent.
    delta:    Forecast horizon in days.
    lookback: Number of past observations to include.

    Returns
    -------
    Weights array of length lookback (most-recent-last ordering reversed
    to most-distant-first; weight[0] corresponds to lag=lookback).
    """
    u = np.arange(1, lookback + 1, dtype=float)  # u=1 is most recent
    coeff = np.cos(H * np.pi) / np.pi
    w = coeff * (delta ** (H + 0.5)) / ((u + delta) * (u ** (H + 0.5)))
    # Normalize to prevent scale drift
    w_sum = np.sum(w)
    if w_sum > 0:
        w = w / w_sum
    # Reverse so that index 0 corresponds to the most distant observation
    return w[::-1]


def rfsv_forecast_log_variance(
    y: np.ndarray,
    H: float,
    delta: int,
    lookback: int,
    nu_sq: float,
    use_conditional_correction: bool = False,
) -> float:
    """Forecast log-variance at horizon delta using RFSV kernel.

    E[y_{t+delta} | F_t] ≈ sum_{j=1}^{lookback} w_j * y_{t-j+1}

    Parameters
    ----------
    y:                            Recent log-variance history, shape (>=lookback,).
    H:                            Hurst exponent.
    delta:                        Forecast horizon (calendar days).
    lookback:                     Historical window size.
    nu_sq:                        Estimated nu^2.
    use_conditional_correction:   If True, return variance forecast instead.

    Returns
    -------
    Scalar log-variance forecast; or variance forecast if correction enabled.
    """
    if len(y) < lookback:
        return np.nan

    history = y[-lookback:]  # shape (lookback,), most recent is last
    weights = rfsv_kernel_weights(H, delta, lookback)  # shape (lookback,)
    y_hat_log = float(np.dot(weights, history))

    if use_conditional_correction:
        # E[sigma_{t+delta}^2 | F_t] = exp(y_hat + correction)
        # correction = 2 * c * nu^2 * delta^{2H}
        # c = Gamma(3/2 - H) / (Gamma(H + 1/2) * Gamma(2 - 2H))
        c = float(
            sp_special.gamma(1.5 - H)
            / (sp_special.gamma(H + 0.5) * sp_special.gamma(2.0 - 2.0 * H))
        )
        correction = 2.0 * c * nu_sq * (delta ** (2.0 * H))
        return float(np.exp(y_hat_log + correction))

    return y_hat_log


# ---------------------------------------------------------------------------
# AR(p) direct multi-step forecaster
# ---------------------------------------------------------------------------

def ar_forecast_rolling(
    y: np.ndarray,
    p: int,
    delta: int,
    train_start: int,
) -> np.ndarray:
    """Rolling out-of-sample AR(p) direct horizon-delta forecasts.

    At each step k >= train_start, estimate AR(p) on y[k-train_start:k],
    then predict y[k+delta] by regressing on k, k-1, ..., k-p+1.

    Parameters
    ----------
    y:           Full log-variance array.
    p:           AR lag order.
    delta:       Forecast horizon.
    train_start: Minimum training window size (500 per paper).

    Returns
    -------
    Tuple (actuals, forecasts) arrays aligned.
    """
    N = len(y)
    forecasts = []
    actuals = []

    for k in range(train_start, N - delta):
        y_train = y[max(0, k - train_start) : k]
        if len(y_train) < p + 1:
            continue
        # Build design matrix: rows are X_t = [1, y_{t-1}, ..., y_{t-p}]
        # Target: y_{t+delta} (direct)
        n_tr = len(y_train)
        X_rows, y_rows = [], []
        for t in range(p, n_tr - delta):
            X_rows.append([1.0] + list(y_train[t - p : t][::-1]))
            y_rows.append(y_train[t + delta])
        if len(X_rows) < 5:
            continue
        X_arr = np.array(X_rows)
        y_arr = np.array(y_rows)
        try:
            coef, *_ = np.linalg.lstsq(X_arr, y_arr, rcond=None)
        except Exception:
            continue

        # Forecast at position k
        x_pred = np.array([1.0] + list(y[k - p : k][::-1]))
        pred = float(np.dot(coef, x_pred))
        forecasts.append(pred)
        actuals.append(y[k + delta])

    return np.array(actuals), np.array(forecasts)


# ---------------------------------------------------------------------------
# HAR(3) direct multi-step forecaster
# ---------------------------------------------------------------------------

def har_forecast_rolling(
    y: np.ndarray,
    delta: int,
    train_start: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rolling HAR(3) direct horizon-delta forecasts.

    Corsi (2009) HAR-RV structure:
        y_{t+delta} = c + beta_d * y_t + beta_w * y_t^(w) + beta_m * y_t^(m) + e
    where y_t^(w) = mean(y_{t-4},...,y_t) (5-day), y_t^(m) = mean(y_{t-19},...,y_t) (20-day).

    Parameters
    ----------
    y:           Full log-variance array.
    delta:       Forecast horizon.
    train_start: Rolling training window.

    Returns
    -------
    (actuals, forecasts) arrays.
    """
    N = len(y)
    forecasts = []
    actuals = []

    for k in range(train_start, N - delta):
        y_train = y[max(0, k - train_start) : k]
        n_tr = len(y_train)
        if n_tr < 25:
            continue

        # Build HAR features
        X_rows, y_rows = [], []
        for t in range(20, n_tr - delta):
            y_d = y_train[t]  # daily
            y_w = float(np.mean(y_train[t - 4 : t + 1]))  # 5-day
            y_m = float(np.mean(y_train[t - 19 : t + 1]))  # 20-day
            X_rows.append([1.0, y_d, y_w, y_m])
            y_rows.append(y_train[t + delta])
        if len(X_rows) < 5:
            continue
        X_arr = np.array(X_rows)
        y_arr = np.array(y_rows)
        try:
            coef, *_ = np.linalg.lstsq(X_arr, y_arr, rcond=None)
        except Exception:
            continue

        # Forecast at position k
        if k < 20:
            continue
        y_d = y[k - 1]
        y_w = float(np.mean(y[k - 5 : k]))
        y_m = float(np.mean(y[k - 20 : k]))
        x_pred = np.array([1.0, y_d, y_w, y_m])
        pred = float(np.dot(coef, x_pred))
        forecasts.append(pred)
        actuals.append(y[k + delta])

    return np.array(actuals), np.array(forecasts)


# ---------------------------------------------------------------------------
# GARCH(1,1) variance forecaster
# ---------------------------------------------------------------------------

def garch_forecast_rolling(
    returns: np.ndarray,
    delta: int,
    train_start: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rolling GARCH(1,1) multi-step variance forecasts.

    Fits GARCH(1,1) with zero mean on returns.
    Multi-step forecast for h steps:
        var_{t+h} = omega/(1-alpha-beta) + (alpha+beta)^{h-1} * (alpha*e_t^2 + beta*h_t)
    simplified as:
        var_{t+h} = omega * sum_{i=0}^{h-2}(alpha+beta)^i + (alpha+beta)^{h-1} * var_t

    Parameters
    ----------
    returns:     Return series (not variance).
    delta:       Forecast horizon (days).
    train_start: Rolling window size.

    Returns
    -------
    (actuals_var, forecasts_var) in variance units.
    """
    N = len(returns)
    forecasts = []
    actuals_var = []

    step = 10  # Re-fit every 10 steps for speed
    last_params = None

    for k in range(train_start, N - delta, step):
        r_train = returns[max(0, k - train_start) : k]
        if len(r_train) < 100:
            continue

        try:
            am = arch_model(r_train, vol="Garch", p=1, q=1, mean="Zero", rescale=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = am.fit(disp="off", show_warning=False)
            last_params = {
                "omega": float(res.params["omega"]),
                "alpha[1]": float(res.params["alpha[1]"]),
                "beta[1]": float(res.params["beta[1]"]),
            }
        except Exception:
            pass

        if last_params is None:
            continue

        omega = last_params["omega"]
        alpha1 = last_params["alpha[1]"]
        beta1 = last_params["beta[1]"]
        ab = alpha1 + beta1

        # Current period variance estimate: use GARCH(1,1) conditional variance
        # Approximate: h_t ≈ omega + alpha*(r_{t-1})^2 + beta*h_{t-1}
        # Iterate from sample mean variance
        h0 = float(np.var(r_train))
        h_curr = h0
        for r in r_train:
            h_curr = omega + alpha1 * r ** 2 + beta1 * h_curr

        # Multi-step forecast
        if ab < 1.0:
            var_lr = omega / (1.0 - ab)
        else:
            var_lr = h_curr

        # Iterate for subsequent steps
        for step_k in range(step):
            k_t = k + step_k
            if k_t >= N - delta:
                break
            # Current variance at step k_t: update with actual returns
            r_new = returns[k : k_t + 1] if k_t >= k else np.array([])
            h = h_curr
            for r in r_new:
                h = omega + alpha1 * r ** 2 + beta1 * h

            # h-step ahead forecast
            if delta == 1:
                f_var = h
            else:
                # E[h_{t+delta}] = var_lr + (ab^{delta-1})*(h - var_lr)
                f_var = var_lr + (ab ** (delta - 1)) * (h - var_lr)
                f_var = max(f_var, 1e-12)

            # Actual at k_t+delta: use squared return as proxy
            if k_t + delta < N:
                act_var = float(returns[k_t + delta] ** 2)
                forecasts.append(f_var)
                actuals_var.append(act_var)

    return np.array(actuals_var), np.array(forecasts)


# ---------------------------------------------------------------------------
# RFSV rolling forecaster
# ---------------------------------------------------------------------------

def rfsv_forecast_rolling(
    log_var: np.ndarray,
    H: float,
    nu_sq: float,
    delta: int,
    train_start: int,
    lookback: int = 500,
    variance_target: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rolling RFSV log-variance (or variance) forecasts.

    Parameters
    ----------
    log_var:        Full log-variance array.
    H:              Hurst exponent (estimated from this series).
    nu_sq:          Estimated nu^2.
    delta:          Forecast horizon.
    train_start:    Minimum observations before first forecast.
    lookback:       RFSV kernel lookback window.
    variance_target: If True, return variance-space forecasts and actuals.

    Returns
    -------
    (actuals, forecasts) arrays.
    """
    N = len(log_var)
    forecasts = []
    actuals = []

    for k in range(train_start, N - delta):
        history = log_var[max(0, k - lookback) : k]
        if len(history) < 10:
            continue
        if variance_target:
            pred = rfsv_forecast_log_variance(
                history, H, delta, min(lookback, len(history)), nu_sq,
                use_conditional_correction=True,
            )
            act = float(np.exp(log_var[k + delta]))  # variance
        else:
            pred = rfsv_forecast_log_variance(
                history, H, delta, min(lookback, len(history)), nu_sq,
            )
            act = float(log_var[k + delta])
        if not np.isfinite(pred):
            continue
        forecasts.append(pred)
        actuals.append(act)

    return np.array(actuals), np.array(forecasts)


# ---------------------------------------------------------------------------
# Complete per-asset forecasting pipeline
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Simple array-returning wrappers (used by exp_7)
# ---------------------------------------------------------------------------

def forecast_ar(
    y: np.ndarray,
    train_start: int,
    delta: int,
    lags: int = 5,
) -> np.ndarray:
    """Rolling AR(lags) direct delta-step forecasts.

    Returns array of length n_out where element k is forecast for y[train_start+k+delta],
    made using y[:train_start+k].

    Parameters
    ----------
    y:           Full series array.
    train_start: First forecast origin.
    delta:       Forecast horizon.
    lags:        AR lag order p.

    Returns
    -------
    np.ndarray of forecasts (may contain np.nan where fitting fails).
    """
    N = len(y)
    n_out = N - train_start - delta
    if n_out <= 0:
        return np.array([])

    forecasts = np.full(n_out, np.nan)

    coef_cache: Optional[np.ndarray] = None

    for k in range(n_out):
        origin = train_start + k
        y_train = y[:origin]
        n_tr = len(y_train)
        if n_tr < lags + delta + 2:
            continue

        # Fit every 10 steps; reuse coefficients otherwise
        if k % 10 == 0 or coef_cache is None:
            X_rows, y_rows = [], []
            for t in range(lags, n_tr - delta):
                X_rows.append([1.0] + list(y_train[t - lags:t][::-1]))
                y_rows.append(y_train[t + delta])
            if len(X_rows) < 5:
                continue
            try:
                coef_cache, *_ = np.linalg.lstsq(np.array(X_rows), np.array(y_rows), rcond=None)
            except Exception:
                coef_cache = None
                continue

        if coef_cache is None:
            continue
        x_pred = np.array([1.0] + list(y[origin - lags:origin][::-1]))
        forecasts[k] = float(np.dot(coef_cache, x_pred))

    return forecasts


def forecast_har(
    y: np.ndarray,
    train_start: int,
    delta: int,
) -> np.ndarray:
    """Rolling HAR(3) direct delta-step forecasts.

    Returns array of length n_out = N - train_start - delta.
    """
    N = len(y)
    n_out = N - train_start - delta
    if n_out <= 0:
        return np.array([])

    forecasts = np.full(n_out, np.nan)
    coef_cache: Optional[np.ndarray] = None

    for k in range(n_out):
        origin = train_start + k
        if origin < 20:
            continue
        y_train = y[:origin]
        n_tr = len(y_train)
        if n_tr < 25:
            continue

        if k % 10 == 0 or coef_cache is None:
            X_rows, y_rows = [], []
            for t in range(20, n_tr - delta):
                y_d = y_train[t]
                y_w = float(np.mean(y_train[max(0, t - 4):t + 1]))
                y_m = float(np.mean(y_train[max(0, t - 19):t + 1]))
                X_rows.append([1.0, y_d, y_w, y_m])
                y_rows.append(y_train[t + delta])
            if len(X_rows) < 5:
                continue
            try:
                coef_cache, *_ = np.linalg.lstsq(np.array(X_rows), np.array(y_rows), rcond=None)
            except Exception:
                coef_cache = None
                continue

        if coef_cache is None:
            continue
        y_d = y[origin - 1] if origin >= 1 else np.nan
        y_w = float(np.mean(y[max(0, origin - 5):origin])) if origin >= 5 else np.nan
        y_m = float(np.mean(y[max(0, origin - 20):origin])) if origin >= 20 else np.nan
        if any(np.isnan([y_d, y_w, y_m])):
            continue
        x_pred = np.array([1.0, y_d, y_w, y_m])
        forecasts[k] = float(np.dot(coef_cache, x_pred))

    return forecasts


def forecast_garch(
    v: np.ndarray,
    train_start: int,
    delta: int,
    refit_every: int = 25,
) -> np.ndarray:
    """Rolling GARCH(1,1) multi-step variance forecasts.

    Parameters
    ----------
    v:           Variance proxy series (e.g. GK variance).
    train_start: First forecast origin.
    delta:       Forecast horizon.
    refit_every: Re-estimate GARCH every this many steps.

    Returns
    -------
    Forecasts array, length N - train_start - delta.
    """
    N = len(v)
    n_out = N - train_start - delta
    if n_out <= 0:
        return np.array([])

    # Use sqrt(v) as pseudo-returns for GARCH; center around zero
    pseudo_returns = np.sqrt(np.maximum(v, 1e-20)) - np.mean(np.sqrt(np.maximum(v, 1e-20)))

    forecasts = np.full(n_out, np.nan)
    last_params: Optional[dict] = None

    for k in range(n_out):
        origin = train_start + k
        r_train = pseudo_returns[:origin]
        if len(r_train) < 100:
            continue

        if k % refit_every == 0:
            try:
                am = arch_model(r_train * 100, vol="Garch", p=1, q=1, mean="Zero", rescale=False)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = am.fit(disp="off", show_warning=False)
                last_params = {
                    "omega": float(res.params["omega"]) / 1e4,
                    "alpha": float(res.params["alpha[1]"]),
                    "beta": float(res.params["beta[1]"]),
                }
            except Exception:
                pass

        if last_params is None:
            continue

        omega = last_params["omega"]
        alpha = last_params["alpha"]
        beta = last_params["beta"]
        ab = alpha + beta
        ab = min(ab, 0.9999)

        h0 = float(np.var(r_train))
        h_curr = h0
        for r in r_train[-50:]:  # warm-up with last 50 steps
            h_curr = omega + alpha * r ** 2 + beta * h_curr

        var_lr = omega / max(1.0 - ab, 1e-6)
        if delta == 1:
            f_var = h_curr
        else:
            f_var = var_lr + (ab ** (delta - 1)) * (h_curr - var_lr)
        f_var = max(f_var, 1e-12)

        # Scale back from pseudo-return to variance units
        # pseudo_return = sqrt(v) - mean_sqrt_v, so h_curr is var(pseudo_returns) ≈ var(sqrt(v))
        # We scale to match the mean variance in training data
        mean_v_train = float(np.mean(v[:origin]))
        scale_factor = mean_v_train / max(float(np.var(pseudo_returns[:origin])), 1e-20)
        forecasts[k] = f_var * scale_factor

    return forecasts


def forecast_rfsv(
    y: np.ndarray,
    train_start: int,
    delta: int,
    H: float,
    nu_sq: float,
    lookback: int = 500,
) -> np.ndarray:
    """Rolling RFSV log-variance forecasts.

    Returns array of length N - train_start - delta.
    """
    N = len(y)
    n_out = N - train_start - delta
    if n_out <= 0:
        return np.array([])

    weights = rfsv_kernel_weights(H, delta, lookback)
    forecasts = np.full(n_out, np.nan)

    for k in range(n_out):
        origin = train_start + k
        history = y[max(0, origin - lookback):origin]
        if len(history) < 5:
            continue
        lb = min(lookback, len(history))
        w = rfsv_kernel_weights(H, delta, lb)
        forecasts[k] = float(np.dot(w, history[-lb:]))

    return forecasts


def estimate_nu_sq(
    log_vol: np.ndarray,
    H: float,
) -> float:
    """Estimate nu^2 from m(2, Delta) regression intercept.

    From the regression: log m(2, Delta) ≈ intercept + 2H*log(Delta)
    => nu^2 ≈ exp(intercept).

    Parameters
    ----------
    log_vol: Log-volatility (not log-variance) array.
    H:       Estimated Hurst exponent.

    Returns
    -------
    float nu^2 estimate.
    """
    # Use the first 100 lags for estimation
    max_lag = min(100, len(log_vol) // 4)
    m2_list = []
    log_delta_list = []
    lv_arr = log_vol
    N = len(lv_arr)
    for delta in range(1, max_lag + 1):
        increments = lv_arr[delta:] - lv_arr[:N - delta]
        m2 = float(np.mean(increments ** 2))
        if m2 > 0:
            m2_list.append(np.log(m2))
            log_delta_list.append(np.log(delta))
    if len(m2_list) < 5:
        return 0.09  # fallback default
    X = sm.add_constant(np.array(log_delta_list))
    y = np.array(m2_list)
    res = sm.OLS(y, X).fit()
    intercept = float(res.params[0])
    nu_sq = float(np.exp(intercept))
    return nu_sq
