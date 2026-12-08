"""Evaluation metrics implemented from scratch with NumPy."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def _validate_pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Validate two 1D finite float64 arrays of identical non-zero length."""
    true_arr = np.asarray(y_true, dtype=np.float64)
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    if true_arr.ndim != 1 or pred_arr.ndim != 1:
        raise ValueError(
            f"y_true and y_pred must be 1D arrays; got shapes {true_arr.shape} and {pred_arr.shape}."
        )
    if true_arr.size == 0 or pred_arr.size == 0:
        raise ValueError("y_true and y_pred must not be empty.")
    if true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"y_true and y_pred must have identical shapes; got {true_arr.shape} and {pred_arr.shape}."
        )
    if not np.isfinite(true_arr).all():
        raise ValueError("y_true contains NaN or infinite values.")
    if not np.isfinite(pred_arr).all():
        raise ValueError("y_pred contains NaN or infinite values.")
    return true_arr, pred_arr


def mean_absolute_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Mean Absolute Error: mean(|y - y_hat|)."""
    true_arr, pred_arr = _validate_pair(y_true, y_pred)
    return float(np.mean(np.abs(true_arr - pred_arr)))


def mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Mean Squared Error: mean((y - y_hat)^2)."""
    true_arr, pred_arr = _validate_pair(y_true, y_pred)
    diff = true_arr - pred_arr
    return float(np.mean(diff * diff))


def root_mean_squared_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Root Mean Squared Error: sqrt(MSE)."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mean_bias_error(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Mean Bias Error: mean(y_hat - y).

    Positive values indicate overprediction; negative values indicate underprediction.
    """
    true_arr, pred_arr = _validate_pair(y_true, y_pred)
    return float(np.mean(pred_arr - true_arr))


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Coefficient of Determination: 1 - SS_res / SS_tot.

    Undefined when target values are constant (SS_tot == 0), in which case
    ``float('nan')`` is returned.
    """
    true_arr, pred_arr = _validate_pair(y_true, y_pred)
    ss_res = float(np.sum((true_arr - pred_arr) ** 2))
    centered = true_arr - np.mean(true_arr)
    ss_tot = float(np.sum(centered * centered))
    if ss_tot == 0.0:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def skill_score_from_mse(mse_model: float, mse_reference: float) -> float:
    """Compute MSE-based skill score: 1 - MSE_model / MSE_reference.

    Undefined when ``mse_reference <= 0`` (zero baseline error), returning ``float('nan')``.
    """
    model_val = float(mse_model)
    ref_val = float(mse_reference)
    if not (np.isfinite(model_val) and np.isfinite(ref_val)):
        raise ValueError("MSE values must be finite.")
    if model_val < 0.0 or ref_val < 0.0:
        raise ValueError("MSE values must be non-negative.")
    if ref_val == 0.0:
        return float("nan")
    return float(1.0 - model_val / ref_val)


def mse_skill_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_reference: ArrayLike,
) -> float:
    """Compute MSE-based skill score against a reference forecast series.

    Returns ``float('nan')`` when the reference forecast has zero MSE.
    """
    true_arr, pred_arr = _validate_pair(y_true, y_pred)
    _, ref_arr = _validate_pair(true_arr, y_reference)
    mse_model = float(np.mean((true_arr - pred_arr) ** 2))
    mse_ref = float(np.mean((true_arr - ref_arr) ** 2))
    return skill_score_from_mse(mse_model, mse_ref)


def evaluate_predictions(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    y_persistence: ArrayLike | None = None,
    y_climatology: ArrayLike | None = None,
) -> dict[str, Any]:
    """Compute the full set of regression and skill metrics for a prediction vector."""
    true_arr, pred_arr = _validate_pair(y_true, y_pred)
    mse = mean_squared_error(true_arr, pred_arr)
    result: dict[str, Any] = {
        "n_samples": int(true_arr.size),
        "mae": mean_absolute_error(true_arr, pred_arr),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(true_arr, pred_arr),
        "mbe": mean_bias_error(true_arr, pred_arr),
    }
    if y_persistence is not None:
        result["skill_persistence"] = mse_skill_score(true_arr, pred_arr, y_persistence)
    if y_climatology is not None:
        result["skill_climatology"] = mse_skill_score(true_arr, pred_arr, y_climatology)
    return result
