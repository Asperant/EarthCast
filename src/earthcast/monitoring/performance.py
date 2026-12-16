"""Rolling performance metrics for evaluated monitoring windows (with explicit undefined handling)."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def compute_window_performance(
    conn: sqlite3.Connection,
    *,
    window_id: int,
    evaluated_rows: list[sqlite3.Row],
) -> dict[str, Any]:
    """Compute rolling regression and classification metrics over deduplicated EVALUATED rows."""
    seen_keys: set[tuple[str, str, str]] = set()
    dedup_rows: list[sqlite3.Row] = []
    for r in evaluated_rows:
        key = (str(r["forecast_origin_utc"]), str(r["model_release"]), str(r["input_fingerprint"]))
        if key not in seen_keys:
            seen_keys.add(key)
            dedup_rows.append(r)
    evaluated_rows = dedup_rows
    n = len(evaluated_rows)
    reasons: dict[str, str] = {}

    if n == 0:
        reasons["all"] = "no_evaluated_observations_in_window"
        res = {
            "window_id": window_id,
            "evaluated_count": 0,
            "positive_count": 0,
            "negative_count": 0,
            "temp_mae": None,
            "temp_rmse": None,
            "temp_mbe": None,
            "temp_r2": None,
            "rain_ap": None,
            "rain_roc_auc": None,
            "rain_f1": None,
            "rain_precision": None,
            "rain_recall": None,
            "rain_fpr": None,
            "rain_brier": None,
            "undefined_reasons": reasons,
        }
        with conn:
            conn.execute(
                """
                INSERT INTO performance_results(
                    window_id, evaluated_count, positive_count, negative_count,
                    temp_mae, temp_rmse, temp_mbe, temp_r2,
                    rain_ap, rain_roc_auc, rain_f1, rain_precision, rain_recall, rain_fpr, rain_brier,
                    undefined_reasons_json
                ) VALUES (?, 0, 0, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, ?)
                """,
                (window_id, json.dumps(reasons)),
            )
        return res

    y_t_true = np.array([float(r["actual_temp_c"]) for r in evaluated_rows], dtype=np.float64)
    y_t_pred = np.array([float(r["temp_pred_c"]) for r in evaluated_rows], dtype=np.float64)
    err_t = y_t_pred - y_t_true

    temp_mae = float(np.mean(np.abs(err_t)))
    temp_rmse = float(np.sqrt(np.mean(err_t**2)))
    temp_mbe = float(np.mean(err_t))

    ss_tot = float(np.sum((y_t_true - np.mean(y_t_true)) ** 2))
    if n >= 2 and ss_tot > 1e-12:
        ss_res = float(np.sum(err_t**2))
        temp_r2: float | None = float(1.0 - ss_res / ss_tot)
    else:
        temp_r2 = None
        reasons["temp_r2"] = "insufficient_samples_or_zero_target_variance"

    y_r_true = np.array([int(r["actual_rain"]) for r in evaluated_rows], dtype=np.int64)
    y_r_prob = np.array([float(r["rain_prob"]) for r in evaluated_rows], dtype=np.float64)
    y_r_dec = np.array([int(r["rain_decision"]) for r in evaluated_rows], dtype=np.int64)

    pos_count = int(np.sum(y_r_true == 1))
    neg_count = int(np.sum(y_r_true == 0))
    rain_brier = float(np.mean((y_r_prob - y_r_true.astype(np.float64)) ** 2))

    if pos_count > 0 and neg_count > 0:
        rain_ap: float | None = float(average_precision_score(y_r_true, y_r_prob))
        rain_roc_auc: float | None = float(roc_auc_score(y_r_true, y_r_prob))
    else:
        rain_ap = None
        rain_roc_auc = None
        reasons["rain_ap"] = "single_class_window_requires_both_pos_and_neg"
        reasons["rain_roc_auc"] = "single_class_window_requires_both_pos_and_neg"

    tp = int(np.sum((y_r_dec == 1) & (y_r_true == 1)))
    fp = int(np.sum((y_r_dec == 1) & (y_r_true == 0)))
    fn = int(np.sum((y_r_dec == 0) & (y_r_true == 1)))
    tn = int(np.sum((y_r_dec == 0) & (y_r_true == 0)))

    if tp + fp > 0:
        rain_precision: float | None = float(tp / (tp + fp))
    else:
        rain_precision = None
        reasons["rain_precision"] = "zero_predicted_positives"

    if tp + fn > 0:
        rain_recall: float | None = float(tp / (tp + fn))
    else:
        rain_recall = None
        reasons["rain_recall"] = "zero_actual_positives"

    if fp + tn > 0:
        rain_fpr: float | None = float(fp / (fp + tn))
    else:
        rain_fpr = None
        reasons["rain_fpr"] = "zero_actual_negatives"

    if rain_precision is not None and rain_recall is not None and (rain_precision + rain_recall) > 0:
        rain_f1: float | None = float(2.0 * rain_precision * rain_recall / (rain_precision + rain_recall))
    elif tp + fp + fn == 0:
        rain_f1 = None
        reasons["rain_f1"] = "no_positives_predicted_or_observed"
    else:
        rain_f1 = 0.0 if (pos_count > 0 and (tp + fp) > 0) else None
        if rain_f1 is None:
            reasons["rain_f1"] = "undefined_precision_or_recall"

    with conn:
        conn.execute(
            """
            INSERT INTO performance_results(
                window_id, evaluated_count, positive_count, negative_count,
                temp_mae, temp_rmse, temp_mbe, temp_r2,
                rain_ap, rain_roc_auc, rain_f1, rain_precision, rain_recall, rain_fpr, rain_brier,
                undefined_reasons_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                window_id,
                n,
                pos_count,
                neg_count,
                temp_mae,
                temp_rmse,
                temp_mbe,
                temp_r2,
                rain_ap,
                rain_roc_auc,
                rain_f1,
                rain_precision,
                rain_recall,
                rain_fpr,
                rain_brier,
                json.dumps(reasons, sort_keys=True),
            ),
        )

    return {
        "window_id": window_id,
        "evaluated_count": n,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "temp_mae": temp_mae,
        "temp_rmse": temp_rmse,
        "temp_mbe": temp_mbe,
        "temp_r2": temp_r2,
        "rain_ap": rain_ap,
        "rain_roc_auc": rain_roc_auc,
        "rain_f1": rain_f1,
        "rain_precision": rain_precision,
        "rain_recall": rain_recall,
        "rain_fpr": rain_fpr,
        "rain_brier": rain_brier,
        "undefined_reasons": reasons,
    }
