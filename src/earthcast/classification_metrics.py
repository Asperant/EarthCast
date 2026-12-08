"""Binary classification evaluation metrics implemented from scratch in NumPy."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike


def _validate_binary_targets(y_true: ArrayLike) -> np.ndarray:
    arr = np.asarray(y_true)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"y_true must be a non-empty 1D array; got shape {arr.shape}.")
    try:
        arr_f = arr.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_true must be numeric binary labels {0, 1}.") from exc
    if not np.isfinite(arr_f).all() or not np.isin(arr_f, [0.0, 1.0]).all():
        raise ValueError("y_true must contain only binary values 0 and 1.")
    return arr_f.astype(np.int64)


def _validate_binary_pair(y_true: ArrayLike, y_pred: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    t_arr = _validate_binary_targets(y_true)
    p_raw = np.asarray(y_pred)
    if p_raw.ndim != 1 or p_raw.shape != t_arr.shape:
        raise ValueError(
            f"y_pred must be a 1D array matching y_true shape {t_arr.shape}; got {p_raw.shape}."
        )
    try:
        p_f = p_raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_pred must be numeric binary labels {0, 1}.") from exc
    if not np.isfinite(p_f).all() or not np.isin(p_f, [0.0, 1.0]).all():
        raise ValueError("y_pred must contain only binary values 0 and 1.")
    return t_arr, p_f.astype(np.int64)


def _validate_score_pair(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    require_probabilities: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    t_arr = _validate_binary_targets(y_true)
    s_arr = np.asarray(y_score, dtype=np.float64)
    if s_arr.ndim != 1 or s_arr.shape != t_arr.shape:
        raise ValueError(
            f"y_score must be a 1D array matching y_true shape {t_arr.shape}; got {s_arr.shape}."
        )
    if not np.isfinite(s_arr).all():
        raise ValueError("y_score contains NaN or infinite values.")
    if require_probabilities and ((s_arr < 0.0).any() or (s_arr > 1.0).any()):
        raise ValueError("Probabilities must lie in [0.0, 1.0].")
    return t_arr, s_arr


def confusion_matrix_counts(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, int]:
    """Compute binary confusion matrix counts (tn, fp, fn, tp)."""
    t_arr, p_arr = _validate_binary_pair(y_true, y_pred)
    tn = int(np.sum((t_arr == 0) & (p_arr == 0)))
    fp = int(np.sum((t_arr == 0) & (p_arr == 1)))
    fn = int(np.sum((t_arr == 1) & (p_arr == 0)))
    tp = int(np.sum((t_arr == 1) & (p_arr == 1)))
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def confusion_matrix_array(y_true: ArrayLike, y_pred: ArrayLike) -> np.ndarray:
    """Return 2x2 confusion matrix [[tn, fp], [fn, tp]]."""
    c = confusion_matrix_counts(y_true, y_pred)
    return np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]], dtype=np.int64)


def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    t_arr, p_arr = _validate_binary_pair(y_true, y_pred)
    return float(np.mean(t_arr == p_arr))


def precision_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute TP / (TP + FP); returns NaN when no positive predictions exist."""
    c = confusion_matrix_counts(y_true, y_pred)
    denom = c["tp"] + c["fp"]
    return float("nan") if denom == 0 else float(c["tp"] / denom)


def recall_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute sensitivity TP / (TP + FN); returns NaN when no positive targets exist."""
    c = confusion_matrix_counts(y_true, y_pred)
    denom = c["tp"] + c["fn"]
    return float("nan") if denom == 0 else float(c["tp"] / denom)


def specificity_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute specificity TN / (TN + FP); returns NaN when no negative targets exist."""
    c = confusion_matrix_counts(y_true, y_pred)
    denom = c["tn"] + c["fp"]
    return float("nan") if denom == 0 else float(c["tn"] / denom)


def balanced_accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute mean of sensitivity (recall) and specificity; NaN if single-class y_true."""
    rec = recall_score(y_true, y_pred)
    spec = specificity_score(y_true, y_pred)
    if np.isnan(rec) or np.isnan(spec):
        return float("nan")
    return float(0.5 * (rec + spec))


def f1_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute 2*TP / (2*TP + FP + FN); returns NaN when precision/recall denominator is zero."""
    c = confusion_matrix_counts(y_true, y_pred)
    denom = 2 * c["tp"] + c["fp"] + c["fn"]
    return float("nan") if denom == 0 else float((2.0 * c["tp"]) / denom)


def matthews_corrcoef(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Compute Matthews Correlation Coefficient; returns NaN when any marginal sum is zero."""
    c = confusion_matrix_counts(y_true, y_pred)
    tp, tn, fp, fn = float(c["tp"]), float(c["tn"]), float(c["fp"]), float(c["fn"])
    denom_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denom_sq <= 0.0:
        return float("nan")
    return float((tp * tn - fp * fn) / np.sqrt(denom_sq))


def binary_log_loss(y_true: ArrayLike, y_prob: ArrayLike, *, eps: float = 1e-15) -> float:
    """Compute binary cross-entropy loss with probability clipping."""
    if eps <= 0.0 or eps >= 0.5:
        raise ValueError("eps must lie in (0, 0.5).")
    t_arr, p_arr = _validate_score_pair(y_true, y_prob, require_probabilities=True)
    p_clipped = np.clip(p_arr, eps, 1.0 - eps)
    return float(-np.mean(t_arr * np.log(p_clipped) + (1 - t_arr) * np.log(1.0 - p_clipped)))


def brier_score_loss(y_true: ArrayLike, y_prob: ArrayLike) -> float:
    """Compute Brier score: mean((p - y)^2)."""
    t_arr, p_arr = _validate_score_pair(y_true, y_prob, require_probabilities=True)
    diff = p_arr - t_arr.astype(np.float64)
    return float(np.mean(diff * diff))


def roc_curve_points(
    y_true: ArrayLike, y_score: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact ROC curve (fpr, tpr, thresholds) handling tied scores identically to sklearn."""
    t_arr, s_arr = _validate_score_pair(y_true, y_score, require_probabilities=False)
    n_pos = int(np.sum(t_arr == 1))
    n_neg = int(np.sum(t_arr == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC curve requires both positive and negative targets.")

    desc_order = np.argsort(-s_arr, kind="mergesort")
    s_sorted = s_arr[desc_order]
    t_sorted = t_arr[desc_order]

    # Collapse ties at identical score thresholds
    distinct_idx = np.where(np.diff(s_sorted) != 0.0)[0]
    threshold_idx = np.r_[distinct_idx, s_sorted.size - 1]
    tps = np.cumsum(t_sorted)[threshold_idx]
    fps = (threshold_idx + 1) - tps
    thresholds = s_sorted[threshold_idx]

    # Prepend origin (0, 0)
    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    thresholds = np.r_[np.inf, thresholds]
    tpr = tps.astype(np.float64) / float(n_pos)
    fpr = fps.astype(np.float64) / float(n_neg)
    return fpr, tpr, thresholds


def roc_auc_score(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Compute exact ROC-AUC via trapezoidal integration over tie-collapsed ROC points."""
    t_arr, s_arr = _validate_score_pair(y_true, y_score, require_probabilities=False)
    n_pos = int(np.sum(t_arr == 1))
    n_neg = int(np.sum(t_arr == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    fpr, tpr, _ = roc_curve_points(t_arr, s_arr)
    return float(np.trapezoid(tpr, fpr))


def precision_recall_curve_points(
    y_true: ArrayLike, y_score: ArrayLike
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact step-wise precision-recall curve (precision, recall, thresholds) with ties."""
    t_arr, s_arr = _validate_score_pair(y_true, y_score, require_probabilities=False)
    n_pos = int(np.sum(t_arr == 1))
    if n_pos == 0:
        raise ValueError("Precision-recall curve requires at least one positive target.")

    desc_order = np.argsort(-s_arr, kind="mergesort")
    s_sorted = s_arr[desc_order]
    t_sorted = t_arr[desc_order]

    distinct_idx = np.where(np.diff(s_sorted) != 0.0)[0]
    threshold_idx = np.r_[distinct_idx, s_sorted.size - 1]
    tps = np.cumsum(t_sorted)[threshold_idx]
    fps = (threshold_idx + 1) - tps
    thresholds = s_sorted[threshold_idx]

    precisions = tps.astype(np.float64) / np.maximum(1, tps + fps)
    recalls = tps.astype(np.float64) / float(n_pos)

    # Match sklearn convention: reverse order and append (precision=1, recall=0)
    last_ind = tps.searchsorted(tps[-1]) + 1
    sl = slice(last_ind)
    precisions_out = np.r_[precisions[sl][::-1], 1.0]
    recalls_out = np.r_[recalls[sl][::-1], 0.0]
    thresholds_out = thresholds[sl][::-1]
    return precisions_out, recalls_out, thresholds_out


def average_precision_score(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Compute exact step-wise Average Precision: sum((R_k - R_{k-1}) * P_k).

    Distinct from trapezoidal PR-AUC, which linearly interpolates between points
    and can overestimate performance under sharp precision drops or tied scores.
    Returns NaN when y_true has no positive targets.
    """
    t_arr, s_arr = _validate_score_pair(y_true, y_score, require_probabilities=False)
    if int(np.sum(t_arr == 1)) == 0:
        return float("nan")
    precisions, recalls, _ = precision_recall_curve_points(t_arr, s_arr)
    return float(-np.sum(np.diff(recalls) * precisions[:-1]))


def trapezoidal_pr_auc(y_true: ArrayLike, y_score: ArrayLike) -> float:
    """Compute trapezoidal area under the precision-recall curve (distinct from AP)."""
    t_arr, s_arr = _validate_score_pair(y_true, y_score, require_probabilities=False)
    if int(np.sum(t_arr == 1)) == 0:
        return float("nan")
    precisions, recalls, _ = precision_recall_curve_points(t_arr, s_arr)
    order = np.argsort(recalls)
    return float(np.trapezoid(precisions[order], recalls[order]))


def calibration_curve_bins(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute uniform-width [0, 1] reliability bins and Expected Calibration Error (ECE)."""
    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    t_arr, p_arr = _validate_score_pair(y_true, y_prob, require_probabilities=True)
    edges = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)
    n_total = len(t_arr)
    ece = 0.0
    bins_out: list[dict[str, Any]] = []

    for b_idx in range(n_bins):
        left = float(edges[b_idx])
        right = float(edges[b_idx + 1])
        if b_idx == n_bins - 1:
            mask = (p_arr >= left) & (p_arr <= right)
        else:
            mask = (p_arr >= left) & (p_arr < right)
        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(p_arr[mask]))
            frac_pos = float(np.mean(t_arr[mask]))
            gap = abs(frac_pos - mean_conf)
            ece += (count / n_total) * gap
        else:
            mean_conf = None
            frac_pos = None
            gap = None
        bins_out.append(
            {
                "bin_index": b_idx,
                "bin_left": left,
                "bin_right": right,
                "count": count,
                "mean_predicted_probability": mean_conf,
                "observed_positive_frequency": frac_pos,
                "abs_calibration_gap": gap,
            }
        )

    return {"n_bins": n_bins, "binning_strategy": "uniform_width", "ece": float(ece), "bins": bins_out}


def evaluate_classification(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    y_prob: ArrayLike | None = None,
    y_score: ArrayLike | None = None,
) -> dict[str, Any]:
    """Compute complete binary classification metrics without fabricating probabilities."""
    t_arr, p_arr = _validate_binary_pair(y_true, y_pred)
    cm = confusion_matrix_counts(t_arr, p_arr)
    fp_rate = (
        float("nan")
        if (cm["tn"] + cm["fp"]) == 0
        else float(cm["fp"] / (cm["tn"] + cm["fp"]))
    )

    result: dict[str, Any] = {
        "n_samples": int(len(t_arr)),
        "positive_count": int(np.sum(t_arr == 1)),
        "negative_count": int(np.sum(t_arr == 0)),
        "prevalence": float(np.mean(t_arr == 1)),
        **cm,
        "accuracy": accuracy_score(t_arr, p_arr),
        "balanced_accuracy": balanced_accuracy_score(t_arr, p_arr),
        "precision": precision_score(t_arr, p_arr),
        "recall": recall_score(t_arr, p_arr),
        "specificity": specificity_score(t_arr, p_arr),
        "false_positive_rate": fp_rate,
        "f1": f1_score(t_arr, p_arr),
        "mcc": matthews_corrcoef(t_arr, p_arr),
        "average_precision": None,
        "roc_auc": None,
        "brier_score": None,
        "log_loss": None,
        "ece": None,
    }

    ranking_scores = y_prob if y_prob is not None else y_score
    if ranking_scores is not None:
        result["average_precision"] = average_precision_score(t_arr, ranking_scores)
        result["roc_auc"] = roc_auc_score(t_arr, ranking_scores)

    if y_prob is not None:
        result["brier_score"] = brier_score_loss(t_arr, y_prob)
        result["log_loss"] = binary_log_loss(t_arr, y_prob)
        result["ece"] = calibration_curve_bins(t_arr, y_prob, n_bins=10)["ece"]

    return result
