"""Data and prediction drift diagnostics against fixed 2015-2022 training baselines."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from earthcast.monitoring.contracts import (
    MONITORED_INPUT_FEATURES,
    MONITORED_OUTPUT_FEATURES,
    DriftThresholds,
)


def compute_psi(current_values: np.ndarray, bin_edges: list[float], bin_probs: list[float]) -> float | None:
    """Population Stability Index using baseline quantile edges and epsilon smoothing."""
    if len(current_values) < 2:
        return None
    if len(bin_edges) < 2 or len(bin_edges) != len(bin_probs) + 1:
        raise ValueError(
            f"Inconsistent baseline histogram dimensions: {len(bin_edges)} edges vs {len(bin_probs)} probs."
        )
    edges = np.asarray(bin_edges, dtype=np.float64)
    ext_edges = edges.copy()
    ext_edges[0] = -np.inf
    ext_edges[-1] = np.inf
    counts, _ = np.histogram(current_values, bins=ext_edges)
    cur_p = (counts.astype(np.float64) + 1e-6) / float(counts.sum() + 1e-6 * len(counts))
    base_p = np.asarray(bin_probs, dtype=np.float64)
    if len(cur_p) != len(base_p):
        raise ValueError(f"Histogram bin count mismatch: current={len(cur_p)} vs baseline={len(base_p)}.")
    base_p = np.clip(base_p, 1e-6, None)
    base_p = base_p / base_p.sum()
    return float(np.sum((cur_p - base_p) * np.log(cur_p / base_p)))


def evaluate_window_drift(
    conn: sqlite3.Connection,
    *,
    window_id: int,
    prediction_rows: list[sqlite3.Row],
    baselines: dict[str, Any],
    baseline_scope: str = "global",
    thresholds: DriftThresholds | None = None,
) -> list[dict[str, Any]]:
    """Compute input & prediction drift metrics with minimum sample support and OOR separation."""
    thr = thresholds or DriftThresholds()
    scopes = baselines.get("scopes") or {}
    scope_data = scopes.get(baseline_scope) or scopes.get("global")
    if scope_data is None:
        raise ValueError(f"Baseline scope {baseline_scope!r} not found.")
    base_features: dict[str, Any] = scope_data["features"]

    parsed_inputs: list[dict[str, Any]] = [json.loads(r["input_summary_json"]) for r in prediction_rows]
    results: list[dict[str, Any]] = []

    all_features = [(f, "input") for f in MONITORED_INPUT_FEATURES] + [(f, "output") for f in MONITORED_OUTPUT_FEATURES]

    with conn:
        for feat_name, feat_kind in all_features:
            if feat_kind == "input":
                raw_vals = [inp.get(feat_name) for inp in parsed_inputs]
            elif feat_name == "pred_temp_c":
                raw_vals = [r["temp_pred_c"] for r in prediction_rows]
            else:
                raw_vals = [r["rain_prob"] for r in prediction_rows]

            total_n = len(raw_vals)
            b_feat = base_features[feat_name]
            b_min = float(b_feat["min"])
            b_max = float(b_feat["max"])
            b_mean = float(b_feat["mean"])
            b_std = float(b_feat["std"])

            if total_n == 0:
                res = {
                    "window_id": window_id,
                    "feature_name": feat_name,
                    "feature_kind": feat_kind,
                    "baseline_scope": baseline_scope,
                    "sample_count": 0,
                    "psi": None,
                    "ks_stat": None,
                    "ks_pvalue": None,
                    "wasserstein": None,
                    "oor_rate": None,
                    "missing_rate": None,
                    "current_mean": None,
                    "current_std": None,
                    "baseline_mean": b_mean,
                    "baseline_std": b_std,
                    "status": "INSUFFICIENT_DATA",
                    "detail_reason": "empty_window",
                }
                results.append(res)
                continue

            arr = np.array([np.nan if v is None else float(v) for v in raw_vals], dtype=np.float64)
            finite_mask = np.isfinite(arr)
            missing_rate = float(1.0 - np.mean(finite_mask))
            finite = arr[finite_mask]
            reservoir = np.asarray(b_feat["sample_reservoir"], dtype=np.float64)

            if len(finite) == 0:
                psi = ks_stat = ks_p = wass = oor_rate = cur_mean = cur_std = None
                status = "CRITICAL"
                reason = "all_values_missing_or_non_finite"
            elif len(finite) < thr.min_samples_for_drift:
                cur_mean = float(np.mean(finite))
                cur_std = float(np.std(finite))
                oor_rate = float(np.mean((finite < b_min) | (finite > b_max)))
                psi = ks_stat = ks_p = wass = None
                status = "INSUFFICIENT_DATA"
                reason = f"insufficient_sample_support_lt_{thr.min_samples_for_drift}"
            else:
                cur_mean = float(np.mean(finite))
                cur_std = float(np.std(finite))
                oor_rate = float(np.mean((finite < b_min) | (finite > b_max)))
                psi = compute_psi(finite, b_feat["bin_edges"], b_feat["bin_probs"])
                ks_res = ks_2samp(finite, reservoir)
                ks_stat = float(ks_res.statistic)
                ks_p = float(ks_res.pvalue)  # Informational only; weather series are temporally dependent
                wass = float(wasserstein_distance(finite, reservoir))

                status = "OK"
                reasons: list[str] = []
                if missing_rate >= thr.missing_critical:
                    status = "CRITICAL"
                    reasons.append("missing_rate_critical")
                elif missing_rate >= thr.missing_warning:
                    status = "WARNING"
                    reasons.append("missing_rate_warning")

                if oor_rate >= thr.oor_critical:
                    status = "CRITICAL"
                    reasons.append("oor_rate_critical")
                elif oor_rate >= thr.oor_warning and status != "CRITICAL":
                    status = "WARNING"
                    reasons.append("oor_rate_warning")

                if psi is not None:
                    if psi >= thr.psi_critical:
                        status = "CRITICAL"
                        reasons.append("psi_critical")
                    elif psi >= thr.psi_warning and status != "CRITICAL":
                        status = "WARNING"
                        reasons.append("psi_warning")

                if ks_stat is not None:
                    if ks_stat >= thr.ks_critical:
                        status = "CRITICAL"
                        reasons.append("ks_critical")
                    elif ks_stat >= thr.ks_warning and status != "CRITICAL":
                        status = "WARNING"
                        reasons.append("ks_warning")

                reason = ",".join(reasons) if reasons else "within_baseline_bounds"

            conn.execute(
                """
                INSERT INTO drift_results(
                    window_id, feature_name, feature_kind, baseline_scope, sample_count,
                    psi, ks_stat, ks_pvalue, wasserstein, oor_rate, missing_rate,
                    current_mean, current_std, baseline_mean, baseline_std, status, detail_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    window_id,
                    feat_name,
                    feat_kind,
                    baseline_scope,
                    int(len(finite)),
                    psi,
                    ks_stat,
                    ks_p,
                    wass,
                    oor_rate,
                    missing_rate,
                    cur_mean,
                    cur_std,
                    b_mean,
                    b_std,
                    status,
                    reason,
                ),
            )
            results.append(
                {
                    "window_id": window_id,
                    "feature_name": feat_name,
                    "feature_kind": feat_kind,
                    "baseline_scope": baseline_scope,
                    "sample_count": int(len(finite)),
                    "psi": psi,
                    "ks_stat": ks_stat,
                    "ks_pvalue": ks_p,
                    "ks_note": "temporal_dependence_caution",
                    "wasserstein": wass,
                    "oor_rate": oor_rate,
                    "missing_rate": missing_rate,
                    "current_mean": cur_mean,
                    "current_std": cur_std,
                    "baseline_mean": b_mean,
                    "baseline_std": b_std,
                    "status": status,
                    "detail_reason": reason,
                }
            )
    return results
