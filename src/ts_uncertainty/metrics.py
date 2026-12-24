"""Scaled forecast metrics, matching fev-bench (`fev.metrics.MASE` / `SQL`) with `fallback=False`.

Per target j with seasonal period m_j, history x (before the forecast start) and horizon H:

    a_j     = 1/(T-m_j) * sum_{t=m_j+1}^{T} |x_{t,j} - x_{t-m_j,j}|        (NaN differences skipped)
    MASE_j  = 1/a_j * 1/H * sum_h |y_hj - f_hj|
    SQL_j   = 1/a_j * 1/H * sum_h 1/|Q| * sum_q 2 * rho_q(y_hj, f^q_hj)

NaNs in the horizon are skipped. By default (`fallback=True`) a scale that is undefined (history not
longer than m), zero or degenerate is replaced (see `seasonal_scale`), so every target gets a finite
score. With `fallback=False`, as in fev, such a target gets a NaN score and is left out when averaging
over targets (mean of the per-target ratios).
"""

import warnings

import numpy as np


def _naive_scale(y_past: np.ndarray, m: int) -> np.ndarray:
    """Mean absolute lag-m difference per target, NaN if the history is not longer than m."""
    if y_past.shape[0] <= m:
        return np.full(y_past.shape[1], np.nan)
    with warnings.catch_warnings():  # all-NaN differences -> NaN, without a warning
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(np.abs(y_past[m:] - y_past[:-m]), axis=0)  # NaNs in history are ignored


def seasonal_scale(
    y_past: np.ndarray,
    seasonal_period: int | np.ndarray = 1,
    fallback: bool = True,
    rel_tol: float = 1e-3,
) -> np.ndarray:
    """
    In-sample mean absolute seasonal-naive error per target (the MASE / SQL denominator):
        a_j = 1/(T-m_j) * sum_{t=m_j+1}^{T} |y_{t,j} - y_{t-m_j,j}|

    fallback=False (as fev-bench): the plain scale; NaN if the history is not longer than
        m_j or has no observed lag-m pair, 0 for a series the seasonal naive forecasts perfectly.
    fallback=True (default): a missing or degenerate scale (<= rel_tol * std of the history, e.g. a noise-free
        periodic series) is replaced, so a tiny forecast error doesn't blow up the scaled metric:
            seasonal naive (m) -> naive (m = 1) -> std of the history -> 1 (series scale ≈ 1)
        Then the result is always > 0.

    y_past: shape (n_past, n_targets), history BEFORE the forecast start
    seasonal_period: one int m for all targets or one per target, shape (n_targets,)
    rel_tol: only with fallback=True; a scale <= rel_tol * std(history) counts as degenerate,
        0 disables this (except for a scale of exactly 0)
    returns: shape (n_targets,)
    """
    y_past = np.asarray(y_past, dtype=float)
    if y_past.ndim != 2:
        raise ValueError(f"y_past must have shape (n_past, n_targets), got {y_past.shape}")
    n_targets = y_past.shape[1]
    periods = np.broadcast_to(np.asarray(seasonal_period, dtype=int), (n_targets,))
    if np.any(periods < 1):
        raise ValueError(f"seasonal_period must be >= 1, got {seasonal_period}")

    scale = np.full(n_targets, np.nan)
    for m in np.unique(periods):
        cols = periods == m
        scale[cols] = _naive_scale(y_past[:, cols], m)
    if not fallback:
        return scale

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        std = np.nanstd(y_past, axis=0) if y_past.shape[0] > 0 else np.full(n_targets, np.nan)  # (n_targets,)

    def degenerate(s):
        return np.isnan(s) | (s <= rel_tol * std)

    if (bad := degenerate(scale)).any():  # seasonal naive is perfect or undefined: plain naive
        scale[bad] = _naive_scale(y_past[:, bad], 1)
    if (bad := degenerate(scale)).any():  # naive is perfect too: spread of the history
        scale[bad] = std[bad]
    if (bad := degenerate(scale) | (scale <= 0)).any():  # constant history: no data scale at all
        scale[bad] = 1.0
    return scale


def _scale_errors(errors: np.ndarray, scale: np.ndarray, eps: float, multioutput: str) -> np.ndarray | float:
    """errors / scale per target; NaN where the scale is undefined or zero (excluded, as in fev)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = errors / np.clip(scale, eps, None)  # (n_targets,)
    scaled = np.where(np.isfinite(scaled), scaled, np.nan)
    if multioutput == "raw_values":
        return scaled
    if np.isnan(scaled).all():
        return np.nan
    return float(np.nanmean(scaled))  # mean of the per-target ratios


def _check_train(y_train: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    y_train = np.asarray(y_train, dtype=float)
    if y_train.ndim != 2 or y_train.shape[1:] != y_true.shape[1:]:
        raise ValueError(
            f"y_train must have shape (n_past, n_targets) with the targets of y_true {y_true.shape}, got {y_train.shape}"
        )
    return y_train


def _horizon_mean(x: np.ndarray) -> np.ndarray:
    """Mean over the horizon (axis 0), NaN steps skipped, NaN if all are missing."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(x, axis=0)


def mean_absolute_scaled_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    sp: int | np.ndarray = 1,
    multioutput: str = "raw_values",
    eps: float = 0.0,
    fallback: bool = True,
) -> np.ndarray | float:
    """
    MASE (Hyndman & Koehler), identical to fev.metrics.MASE per target.

    y_true, y_pred: shape (H, n_targets), y_train: shape (n_past, n_targets)
    sp: seasonal period of the naive scale, one int or one per target (n_targets,)
    multioutput: "raw_values" -> (n_targets,), NaN for targets without a valid scale;
        anything else -> mean over the valid targets
    eps: lower bound of the scale (fev's `epsilon`, default 0)
    fallback: replace missing / degenerate scales (default) instead of excluding the target as fev does,
        see seasonal_scale
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"y_true and y_pred must have same shape, got {y_true.shape} vs {y_pred.shape}")
    y_train = _check_train(y_train, y_true)

    mae = _horizon_mean(np.abs(y_true - y_pred))  # (n_targets,)
    return _scale_errors(mae, seasonal_scale(y_train, sp, fallback=fallback), eps, multioutput)


def quantile_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantiles: list,
    multioutput: str = 'raw_values',
) -> np.ndarray:
    """
    Calculates the (pinball) quantile loss, unscaled and without fev's factor 2.

    y_true: shape (n_samples, n_targets)
    y_pred: shape (n_samples, n_targets, n_quantiles)
    quantiles: list of floats (e.g., [0.1, 0.2, ..., 0.9])
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    q = np.asarray(quantiles, dtype=float).reshape(1, 1, -1)

    if y_true.shape != y_pred.shape[:-1]:
        raise ValueError(
            f"y_true shape {y_true.shape} must match y_pred shape "
            f"{y_pred.shape} without the quantile dimension"
        )

    diff = y_true[..., np.newaxis] - y_pred  # shape: (n_samples, n_targets, n_quantiles)
    ql = np.maximum(q * diff, (q - 1) * diff)

    # average over quantiles, then over samples -> shape (n_targets,)
    ql_per_sample = ql.mean(axis=-1)
    output_errors = np.average(ql_per_sample, axis=0)

    if multioutput == "raw_values":
        return output_errors
    return np.average(output_errors)


def scaled_quantile_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    quantiles: list,
    seasonal_period: int | np.ndarray = 1,
    multioutput: str = "raw_values",
    eps: float = 0.0,
    fallback: bool = True,
) -> np.ndarray | float:
    """
    Scaled quantile loss (SQL), identical to fev.metrics.SQL per target:

        SQL_j = 1/a_j * 1/H * sum_h 1/|Q| * sum_q 2 * rho_q(y_hj, f^q_hj)

    y_true: shape (H, n_targets)                 future values
    y_pred: shape (H, n_targets, n_quantiles)    quantile forecasts
    y_train: shape (n_past, n_targets)           history used for the scale
    seasonal_period: one int or one per target, shape (n_targets,), see seasonal_scale
    multioutput, eps, fallback: as in mean_absolute_scaled_error
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    q = np.asarray(quantiles, dtype=float).reshape(1, 1, -1)

    if y_true.shape != y_pred.shape[:-1]:
        raise ValueError(
            f"y_true shape {y_true.shape} must match y_pred shape "
            f"{y_pred.shape} without the quantile dimension"
        )
    y_train = _check_train(y_train, y_true)

    diff = y_true[..., np.newaxis] - y_pred
    ql = 2.0 * np.maximum(q * diff, (q - 1) * diff)  # (H, n_targets, n_quantiles)
    ql_per_target = _horizon_mean(ql.mean(axis=-1))  # (n_targets,), NaN steps in the horizon skipped
    return _scale_errors(ql_per_target, seasonal_scale(y_train, seasonal_period, fallback=fallback), eps, multioutput)
