"""End-to-end leakage-safe Task 05 binary classification experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import average_precision_score as sk_ap
from sklearn.metrics import brier_score_loss as sk_brier
from sklearn.metrics import f1_score as sk_f1
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.metrics import roc_auc_score as sk_roc_auc
from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB
from sklearn.neighbors import KNeighborsClassifier as SklearnKNN
from sklearn.svm import SVC as SklearnSVC
from sklearn.svm import LinearSVC as SklearnLinearSVC

from earthcast.classification_data import (
    DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    DEFAULT_CLASSIFICATION_TRAIN_PATH,
    DEFAULT_CLASSIFICATION_VAL_PATH,
    validate_classification_paths_before_read,
)
from earthcast.classification_metrics import (
    calibration_curve_bins,
    evaluate_classification,
    precision_recall_curve_points,
    roc_curve_points,
    trapezoidal_pr_auc,
)
from earthcast.classification_visualization import generate_classification_figures
from earthcast.experiments import (
    CURRENT_CONDITION_FEATURES,
    CYCLICAL_CALENDAR_FEATURES,
    TEMPERATURE_LAG_FEATURES,
    FeatureGroupSpec,
    load_feature_manifest,
)
from earthcast.models.classification_baselines import (
    CalendarProbabilityBaseline,
    HistoricalPrevalenceBaseline,
    MajorityClassBaseline,
    PrecipitationPersistenceBaseline,
)
from earthcast.models.knn import KNNClassifier
from earthcast.models.logistic_regression import (
    LogisticRegression,
    compute_logistic_objective_and_grads,
    compute_sample_weights,
)
from earthcast.models.naive_bayes import GaussianNaiveBayes
from earthcast.models.svm import LinearSVM, compute_hinge_objective_and_subgrads
from earthcast.optimization.adam import Adam
from earthcast.optimization.base import finite_difference_gradient_check
from earthcast.optimization.gradient_descent import GradientDescent
from earthcast.optimization.momentum import Momentum
from earthcast.optimization.rmsprop import RMSProp
from earthcast.preprocessing import Standardizer

DEFAULT_FEATURE_MANIFEST = Path("reports/features/feature-manifest.json")
DEFAULT_REPORTS_DIR = Path("reports/modeling/task05")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/modeling/task05")


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy types and non-finite floats for strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = _sanitize_json(payload)
    path.write_text(json.dumps(cleaned, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _git_provenance() -> dict[str, Any]:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
        ).stdout
        tracked_dirty = [
            line for line in status.splitlines() if line and not line.startswith("??")
        ]
        diff_text = subprocess.run(
            ["git", "diff", "HEAD"], check=True, capture_output=True, text=True
        ).stdout
        diff_sha = hashlib.sha256(diff_text.encode("utf-8")).hexdigest() if diff_text else None
        return {
            "git_commit": head,
            "git_tracked_tree_clean": len(tracked_dirty) == 0,
            "git_tracked_dirty_files": tracked_dirty,
            "git_diff_sha256": diff_sha,
        }
    except (subprocess.SubprocessError, OSError):
        return {
            "git_commit": None,
            "git_tracked_tree_clean": None,
            "git_tracked_dirty_files": [],
            "git_diff_sha256": None,
        }


def build_classification_feature_groups(manifest: dict[str, Any]) -> list[FeatureGroupSpec]:
    """Build predeclared Task 05 feature groups A..D validated against the manifest."""
    allowlist = tuple(item["feature_name"] for item in manifest["features"])
    allowset = set(allowlist)

    group_a = tuple(CURRENT_CONDITION_FEATURES)
    group_b = tuple(CURRENT_CONDITION_FEATURES) + tuple(CYCLICAL_CALENDAR_FEATURES)

    meteo_prefixes = (
        "precipitation_",
        "relative_humidity_2m_",
        "dew_point_2m_",
        "surface_pressure_",
        "pressure_msl_",
        "cloud_cover_",
    )
    meteo_history = tuple(
        col
        for col in allowlist
        if col not in group_b
        and (col.startswith(meteo_prefixes) or col in TEMPERATURE_LAG_FEATURES)
    )
    group_c = group_b + meteo_history

    groups = [
        FeatureGroupSpec(
            key="A_current_conditions",
            label="Group A: Current meteorological conditions",
            description="11 current-origin ERA5 weather and wind vector features at time t.",
            features=group_a,
        ),
        FeatureGroupSpec(
            key="B_current_and_calendar",
            label="Group B: Current conditions + cyclical calendar",
            description="19 features combining current origin weather with diurnal/seasonal cycles.",
            features=group_b,
        ),
        FeatureGroupSpec(
            key="C_meteo_history",
            label="Group C: Meteorological history (moisture, pressure, cloud, precip lags/rolling)",
            description=(
                "Current conditions, cyclical calendar, temperature lags, and historical "
                "precipitation, humidity, dew point, pressure, and cloud cover dynamics."
            ),
            features=group_c,
        ),
        FeatureGroupSpec(
            key="D_full_features",
            label="Group D: Full 140 engineered features",
            description="Complete 140-feature allowlist from Task 02 manifest.",
            features=allowlist,
        ),
    ]
    for grp in groups:
        unknown = [c for c in grp.features if c not in allowset]
        if unknown:
            raise ValueError(f"Group '{grp.key}' contains non-allowlisted features: {unknown}")
        if len(set(grp.features)) != len(grp.features):
            raise ValueError(f"Group '{grp.key}' contains duplicate feature names.")
    return groups


def _validate_classification_frames(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_columns: list[str],
    *,
    horizon_hours: int = 24,
    rain_threshold_mm: float = 1.0,
    split_manifest: dict[str, Any] | None = None,
    forbidden_years: tuple[int, ...] = (2025,),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Verify loaded schemas, ordering, labels, manifest bounds, zero 2025 leakage, and split 2023/2024."""
    from earthcast.models.baselines import _validate_utc_timestamps

    if split_manifest is not None:
        if "horizon_hours" in split_manifest and int(split_manifest["horizon_hours"]) != horizon_hours:
            raise ValueError(
                f"Split manifest horizon ({split_manifest['horizon_hours']}) != {horizon_hours}."
            )
        if "rain_threshold_mm" in split_manifest and not np.isclose(
            float(split_manifest["rain_threshold_mm"]), rain_threshold_mm
        ):
            raise ValueError(
                f"Split manifest threshold ({split_manifest['rain_threshold_mm']}) != {rain_threshold_mm}."
            )

    required = {
        "forecast_origin",
        "target_timestamp",
        "target_rain_24h",
        "target_precipitation_sum_24h",
        *feature_columns,
    }
    expected_delta = pd.Timedelta(hours=horizon_hours)

    for name, frame in (("train", train_df), ("validation", val_df)):
        if frame.empty:
            raise ValueError(f"{name} dataset is empty.")
        missing = sorted(required - set(frame.columns))
        if missing:
            raise ValueError(f"{name} dataset missing required columns: {missing[:10]}")

        origins = _validate_utc_timestamps(frame["forecast_origin"])
        targets = _validate_utc_timestamps(frame["target_timestamp"])

        if origins.duplicated().any():
            raise ValueError(f"{name} forecast_origin contains duplicate timestamps.")
        if not origins.is_monotonic_increasing:
            raise ValueError(
                f"{name} forecast_origin is not sorted in strictly increasing chronological order."
            )
        if not ((targets - origins) == expected_delta).all():
            raise ValueError(f"{name} target_timestamp does not match exact {horizon_hours}h horizon.")

        if forbidden_years:
            bad_origin = sorted(set(origins.year.unique()).intersection(forbidden_years))
            bad_target = sorted(set(targets.year.unique()).intersection(forbidden_years))
            if bad_origin or bad_target:
                raise ValueError(
                    f"{name} dataset contains forbidden holdout observations: "
                    f"origins={bad_origin}, targets={bad_target}."
                )

        feature_mat = frame[feature_columns].to_numpy(dtype=np.float64)
        if not np.isfinite(feature_mat).all():
            raise ValueError(f"{name} dataset contains NaN or infinite feature values.")

        p_sum = frame["target_precipitation_sum_24h"].to_numpy(dtype=np.float64)
        if not np.isfinite(p_sum).all() or (p_sum < 0.0).any():
            raise ValueError(f"{name} target_precipitation_sum_24h must be finite and non-negative.")

        y_raw = frame["target_rain_24h"].to_numpy()
        if not np.isin(y_raw, [0, 1]).all():
            raise ValueError(f"{name} target_rain_24h must be strictly binary {{0, 1}}.")
        y_vals = y_raw.astype(np.int64)
        expected_y = (p_sum >= rain_threshold_mm).astype(np.int64)
        if not np.array_equal(y_vals, expected_y):
            raise ValueError(
                f"{name} target_rain_24h is inconsistent with target_precipitation_sum_24h >= {rain_threshold_mm}."
            )

        if split_manifest is not None and name in split_manifest.get("splits", {}):
            sp_meta = split_manifest["splits"][name]
            expected_count = int(sp_meta["usable_sample_count"])
            if len(frame) != expected_count:
                raise ValueError(
                    f"{name} sample count ({len(frame)}) does not match manifest ({expected_count})."
                )
            start_ts = pd.Timestamp(sp_meta["origin_start_inclusive_utc"]).tz_convert("UTC")
            end_ts = pd.Timestamp(sp_meta["origin_end_exclusive_utc"]).tz_convert("UTC")
            if (origins < start_ts).any() or (targets >= end_ts).any():
                raise ValueError(
                    f"{name} timestamps fall outside split manifest bounds [{start_ts}, {end_ts})."
                )

    train_clean = train_df.reset_index(drop=True)
    val_clean = val_df.reset_index(drop=True)

    tr_max_target = _validate_utc_timestamps(train_clean["target_timestamp"]).max()
    va_min_origin = _validate_utc_timestamps(val_clean["forecast_origin"]).min()
    if tr_max_target >= va_min_origin:
        raise ValueError("Chronological overlap detected between train target and validation origin.")

    val_origins = _validate_utc_timestamps(val_clean["forecast_origin"])
    val_targets = _validate_utc_timestamps(val_clean["target_timestamp"])

    dev_2023 = val_clean.loc[(val_origins.year == 2023) & (val_targets.year == 2023)].reset_index(
        drop=True
    )
    eval_2024 = val_clean.loc[(val_origins.year == 2024) & (val_targets.year == 2024)].reset_index(
        drop=True
    )
    if dev_2023.empty or eval_2024.empty:
        raise ValueError("Validation dataset must yield non-empty 2023 dev and 2024 eval subsplits.")
    return train_clean, dev_2023, eval_2024


def _season_from_month(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter (DJF)"
    if month in (3, 4, 5):
        return "Spring (MAM)"
    if month in (6, 7, 8):
        return "Summer (JJA)"
    return "Autumn (SON)"


def compute_exploratory_classification_analysis(
    train_df: pd.DataFrame,
    dev_2023: pd.DataFrame,
    eval_2024: pd.DataFrame,
    val_combined: pd.DataFrame,
    feature_columns: list[str],
) -> dict[str, Any]:
    """Compute EDA statistics strictly on 2015-2022 training plus split counts."""
    splits_summary = {}
    for split_name, frame in (
        ("train_2015_2022", train_df),
        ("dev_2023", dev_2023),
        ("eval_2024", eval_2024),
        ("validation_2023_2024_combined", val_combined),
    ):
        y = frame["target_rain_24h"].to_numpy(dtype=np.int64)
        p_sum = frame["target_precipitation_sum_24h"].to_numpy(dtype=np.float64)
        pos = int(np.sum(y == 1))
        neg = int(np.sum(y == 0))
        splits_summary[split_name] = {
            "sample_count": int(len(y)),
            "positive_count": pos,
            "negative_count": neg,
            "positive_prevalence": float(np.mean(y)),
            "imbalance_ratio_neg_to_pos": float(neg / pos) if pos > 0 else None,
            "mean_24h_precip_mm": float(np.mean(p_sum)),
            "p95_24h_precip_mm": float(np.percentile(p_sum, 95)),
            "max_24h_precip_mm": float(np.max(p_sum)),
        }

    # Training-only temporal & feature analysis
    tr_origins = pd.to_datetime(train_df["forecast_origin"], utc=True)
    tr_y = train_df["target_rain_24h"].to_numpy(dtype=np.float64)
    tr_p = train_df["target_precipitation_sum_24h"].to_numpy(dtype=np.float64)

    eda_df = pd.DataFrame(
        {
            "month": tr_origins.dt.month.to_numpy(),
            "hour_utc": tr_origins.dt.hour.to_numpy(),
            "season": [_season_from_month(int(m)) for m in tr_origins.dt.month],
            "y": tr_y,
            "precip_24h": tr_p,
        }
    )

    monthly_rows = []
    for month, grp in eda_df.groupby("month"):
        monthly_rows.append(
            {
                "month": int(month),
                "sample_count": int(len(grp)),
                "positive_count": int(grp["y"].sum()),
                "prevalence": float(grp["y"].mean()),
                "mean_precip_24h_mm": float(grp["precip_24h"].mean()),
            }
        )

    diurnal_rows = []
    for hour, grp in eda_df.groupby("hour_utc"):
        diurnal_rows.append(
            {
                "hour_utc": int(hour),
                "sample_count": int(len(grp)),
                "prevalence": float(grp["y"].mean()),
                "mean_precip_24h_mm": float(grp["precip_24h"].mean()),
            }
        )

    seasonal_rows = []
    for season in ("Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Autumn (SON)"):
        grp = eda_df[eda_df["season"] == season]
        if not grp.empty:
            seasonal_rows.append(
                {
                    "season": season,
                    "sample_count": int(len(grp)),
                    "prevalence": float(grp["y"].mean()),
                    "mean_precip_24h_mm": float(grp["precip_24h"].mean()),
                }
            )

    y_centered = tr_y - float(np.mean(tr_y))
    y_norm = float(np.sqrt(np.sum(y_centered * y_centered)))
    corr_rows = []
    X_tr = train_df[feature_columns].to_numpy(dtype=np.float64)
    for idx, col in enumerate(feature_columns):
        x = X_tr[:, idx]
        x_centered = x - float(np.mean(x))
        x_norm = float(np.sqrt(np.sum(x_centered * x_centered)))
        corr = float(np.dot(x_centered, y_centered) / (x_norm * y_norm)) if x_norm > 0 and y_norm > 0 else 0.0
        corr_rows.append({"feature": col, "pearson_corr": corr, "abs_corr": abs(corr)})
    corr_rows.sort(key=lambda r: r["abs_corr"], reverse=True)

    return {
        "analysis_scope": "Monthly, diurnal, seasonal, and correlation statistics computed exclusively on 2015-2022 training data.",
        "splits": splits_summary,
        "train_monthly_prevalence": monthly_rows,
        "train_diurnal_prevalence": diurnal_rows,
        "train_seasonal_prevalence": seasonal_rows,
        "top_feature_correlations": corr_rows[:25],
    }


def _stratified_subsample_indices(y: np.ndarray, max_samples: int, seed: int = 42) -> np.ndarray:
    """Select deterministic stratified chronological training indices for expensive O(N^2) models."""
    if len(y) <= max_samples:
        return np.arange(len(y), dtype=np.int64)
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = max(1, int(round(max_samples * (len(pos_idx) / len(y)))))
    n_neg = max(1, max_samples - n_pos)
    chosen_pos = rng.choice(pos_idx, size=min(n_pos, len(pos_idx)), replace=False)
    chosen_neg = rng.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False)
    combined = np.sort(np.concatenate([chosen_pos, chosen_neg]))
    return combined.astype(np.int64)


def _select_best_threshold_on_dev(
    y_dev: np.ndarray,
    y_prob_dev: np.ndarray,
    model_name: str,
    grid: np.ndarray,
) -> tuple[float, list[dict[str, Any]]]:
    rows = []
    best_thresh = 0.5
    best_f1 = -1.0
    for t in grid:
        pred = (y_prob_dev >= t).astype(np.int64)
        res = evaluate_classification(y_dev, pred, y_prob=y_prob_dev)
        f1_val = float(res["f1"])
        rows.append(
            {
                "model_name": model_name,
                "threshold": float(t),
                "precision": float(res["precision"]),
                "recall": float(res["recall"]),
                "f1": f1_val,
                "balanced_accuracy": float(res["balanced_accuracy"]),
                "mcc": float(res["mcc"]),
            }
        )
        if f1_val > best_f1 + 1e-12:
            best_f1 = f1_val
            best_thresh = float(t)
    return best_thresh, rows


def _fit_calibration_2023(
    y_dev: np.ndarray,
    prob_dev: np.ndarray,
    prob_eval: np.ndarray,
    method: str,
) -> np.ndarray:
    """Fit post-hoc probability calibration strictly on 2023 dev and transform 2024 eval."""
    p_dev_clip = np.clip(prob_dev, 1e-6, 1.0 - 1e-6)
    p_eval_clip = np.clip(prob_eval, 1e-6, 1.0 - 1e-6)
    if method == "sigmoid":
        logit_dev = np.log(p_dev_clip / (1.0 - p_dev_clip)).reshape(-1, 1)
        logit_eval = np.log(p_eval_clip / (1.0 - p_eval_clip)).reshape(-1, 1)
        cal = SklearnLogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        cal.fit(logit_dev, y_dev)
        return cal.predict_proba(logit_eval)[:, 1]
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p_dev_clip, y_dev)
        return np.asarray(iso.predict(p_eval_clip), dtype=np.float64)
    raise ValueError(f"Unsupported calibration method: {method}")


def _make_leaderboard_row(
    *,
    model_id: str,
    display_name: str,
    family: str,
    feature_group: str,
    threshold_strategy: str,
    threshold_value: float | None,
    split_name: str,
    metrics: dict[str, Any],
    training_scope: str,
    convergence_status: str,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "display_name": display_name,
        "family": family,
        "feature_group": feature_group,
        "threshold_strategy": threshold_strategy,
        "threshold_value": threshold_value,
        "split": split_name,
        "training_scope": training_scope,
        "convergence_status": convergence_status,
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "specificity": metrics["specificity"],
        "f1": metrics["f1"],
        "mcc": metrics["mcc"],
        "roc_auc": metrics["roc_auc"],
        "pr_auc": metrics["pr_auc"],
        "trapezoidal_pr_auc": metrics["trapezoidal_pr_auc"],
        "log_loss": metrics["log_loss"],
        "brier_score": metrics["brier_score"],
        "ece": metrics["ece"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "tp": metrics["tp"],
        "notes": notes,
    }


def _run_gradient_checks(X_tr_std: np.ndarray, y_tr: np.ndarray) -> dict[str, Any]:
    """Run central finite-difference gradient verification for LogisticRegression and LinearSVM."""
    idx_chk = _stratified_subsample_indices(y_tr, max_samples=32, seed=42)
    X_chk = X_tr_std[idx_chk, :12]
    y_chk = y_tr[idx_chk]
    rng = np.random.default_rng(42)
    w_init = rng.normal(0.0, 0.05, size=X_chk.shape[1])
    b_init = np.array([0.05], dtype=np.float64)

    # 1. Unweighted Logistic Regression
    _, grad_w, grad_b = compute_logistic_objective_and_grads(X_chk, y_chk, w_init, float(b_init[0]), l2_lambda=1e-2)
    log_unw = finite_difference_gradient_check(
        lambda p: compute_logistic_objective_and_grads(X_chk, y_chk, p[0], float(p[1][0]), l2_lambda=1e-2)[0],
        [w_init, b_init],
        [grad_w, np.array([grad_b], dtype=np.float64)],
        epsilon=1e-6,
    )

    # 2. Balanced Logistic Regression
    sw = compute_sample_weights(y_chk, "balanced")
    _, grad_w_b, grad_b_b = compute_logistic_objective_and_grads(
        X_chk, y_chk, w_init, float(b_init[0]), l2_lambda=1e-2, sample_weights=sw
    )
    log_bal = finite_difference_gradient_check(
        lambda p: compute_logistic_objective_and_grads(
            X_chk, y_chk, p[0], float(p[1][0]), l2_lambda=1e-2, sample_weights=sw
        )[0],
        [w_init, b_init],
        [grad_w_b, np.array([grad_b_b], dtype=np.float64)],
        epsilon=1e-6,
    )

    # 3. Linear SVM hinge objective away from kink |1 - margin| <= 1e-4
    y_signed = np.where(y_chk == 1, 1.0, -1.0)
    # Choose weights where no sample lies on margin==1 kink
    w_svm = np.full(X_chk.shape[1], 0.02, dtype=np.float64)
    b_svm = np.array([0.13], dtype=np.float64)
    margins = y_signed * (X_chk @ w_svm + float(b_svm[0]))
    min_kink_dist = float(np.min(np.abs(1.0 - margins)))
    _, grad_w_s, grad_b_s = compute_hinge_objective_and_subgrads(
        X_chk, y_signed, w_svm, float(b_svm[0]), l2_lambda=1e-2
    )
    svm_chk = finite_difference_gradient_check(
        lambda p: compute_hinge_objective_and_subgrads(
            X_chk, y_signed, p[0], float(p[1][0]), l2_lambda=1e-2
        )[0],
        [w_svm, b_svm],
        [grad_w_s, np.array([grad_b_s], dtype=np.float64)],
        epsilon=1e-6,
    )

    return {
        "logistic_unweighted": {
            "max_abs_error": log_unw["max_abs_error"],
            "max_rel_error": log_unw["max_rel_error"],
            "checked_elements": log_unw["checked_elements"],
        },
        "logistic_balanced": {
            "max_abs_error": log_bal["max_abs_error"],
            "max_rel_error": log_bal["max_rel_error"],
            "checked_elements": log_bal["checked_elements"],
        },
        "linear_svm_away_from_kink": {
            "min_distance_to_hinge_kink": min_kink_dist,
            "max_abs_error": svm_chk["max_abs_error"],
            "max_rel_error": svm_chk["max_rel_error"],
            "checked_elements": svm_chk["checked_elements"],
        },
    }


def _eval_with_pr_auc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    y_prob: np.ndarray | None = None,
    y_score: np.ndarray | None = None,
) -> dict[str, Any]:
    res = evaluate_classification(y_true, y_pred, y_prob=y_prob, y_score=y_score)
    res["pr_auc"] = res["average_precision"]
    ranking = y_prob if y_prob is not None else y_score
    res["trapezoidal_pr_auc"] = (
        trapezoidal_pr_auc(y_true, ranking) if ranking is not None else None
    )
    return res


def _roc_curve_dict(y_true: np.ndarray, scores: np.ndarray, roc_auc: float) -> dict[str, Any]:
    fpr, tpr, _ = roc_curve_points(y_true, scores)
    return {"fpr": fpr, "tpr": tpr, "roc_auc": roc_auc}


def _pr_curve_dict(y_true: np.ndarray, scores: np.ndarray, pr_auc: float) -> dict[str, Any]:
    precision, recall, _ = precision_recall_curve_points(y_true, scores)
    return {"precision": precision, "recall": recall, "pr_auc": pr_auc}


def _conv_status(model: Any) -> str:
    if getattr(model, "diverged_", False):
        return str(getattr(model, "convergence_reason_", "diverged"))
    if getattr(model, "converged_", False):
        return "converged"
    return str(getattr(model, "convergence_reason_", "max_epochs"))


def _evaluate_model_splits(
    *,
    y_dev: np.ndarray,
    y_eval: np.ndarray,
    y_val_comb: np.ndarray,
    pred_dev: np.ndarray,
    pred_eval: np.ndarray,
    pred_comb: np.ndarray,
    prob_dev: np.ndarray | None = None,
    prob_eval: np.ndarray | None = None,
    prob_comb: np.ndarray | None = None,
    score_dev: np.ndarray | None = None,
    score_eval: np.ndarray | None = None,
    score_comb: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    return {
        "dev_2023": _eval_with_pr_auc(y_dev, pred_dev, y_prob=prob_dev, y_score=score_dev),
        "eval_2024": _eval_with_pr_auc(y_eval, pred_eval, y_prob=prob_eval, y_score=score_eval),
        "combined_2023_2024": _eval_with_pr_auc(
            y_val_comb, pred_comb, y_prob=prob_comb, y_score=score_comb
        ),
    }


def run_classification_experiments(
    *,
    train_path: Path = DEFAULT_CLASSIFICATION_TRAIN_PATH,
    val_path: Path = DEFAULT_CLASSIFICATION_VAL_PATH,
    split_manifest_path: Path = DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    feature_manifest_path: Path = DEFAULT_FEATURE_MANIFEST,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    quick: bool = False,
    require_canonical_paths: bool = True,
    expected_train_sha256: str | None = None,
    expected_val_sha256: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute complete Task 05 classification experiments under strict 2023->2024 protocol."""
    split_manifest = (
        json.loads(split_manifest_path.read_text(encoding="utf-8"))
        if split_manifest_path.exists()
        else None
    )
    if split_manifest is not None:
        out_files = split_manifest.get("output_files", {})
        if expected_train_sha256 is None and "train" in out_files:
            expected_train_sha256 = out_files["train"].get("sha256")
        if expected_val_sha256 is None and "validation" in out_files:
            expected_val_sha256 = out_files["validation"].get("sha256")

    train_resolved, val_resolved = validate_classification_paths_before_read(
        train_path,
        val_path,
        split_manifest=split_manifest,
        expected_train_sha256=expected_train_sha256,
        expected_val_sha256=expected_val_sha256,
        require_canonical_paths=require_canonical_paths,
    )

    feature_manifest = load_feature_manifest(feature_manifest_path)
    feature_columns = [item["feature_name"] for item in feature_manifest["features"]]
    feature_groups = build_classification_feature_groups(feature_manifest)
    group_map = {g.key: g for g in feature_groups}

    train_raw = pd.read_parquet(train_resolved)
    val_raw = pd.read_parquet(val_resolved)
    train_df, dev_2023, eval_2024 = _validate_classification_frames(
        train_raw,
        val_raw,
        feature_columns,
        split_manifest=split_manifest,
    )
    val_comb = pd.concat([dev_2023, eval_2024], ignore_index=True)

    y_tr = train_df["target_rain_24h"].to_numpy(dtype=np.int64)
    y_dev = dev_2023["target_rain_24h"].to_numpy(dtype=np.int64)
    y_eval = eval_2024["target_rain_24h"].to_numpy(dtype=np.int64)
    y_comb = val_comb["target_rain_24h"].to_numpy(dtype=np.int64)

    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Exploratory analysis (2015-2022 training only + split overview)
    class_dist = compute_exploratory_classification_analysis(
        train_df, dev_2023, eval_2024, val_comb, feature_columns
    )
    _write_json(reports_dir / "class-distribution.json", class_dist)

    feature_groups_payload = {
        "manifest_feature_count": len(feature_columns),
        "groups": [
            {
                "key": g.key,
                "label": g.label,
                "description": g.description,
                "feature_count": len(g.features),
                "features": list(g.features),
            }
            for g in feature_groups
        ],
    }
    _write_json(reports_dir / "feature-groups.json", feature_groups_payload)

    # Standardize full Group D features strictly on 2015-2022 training
    X_tr_full = train_df[feature_columns].to_numpy(dtype=np.float64)
    X_dev_full = dev_2023[feature_columns].to_numpy(dtype=np.float64)
    X_eval_full = eval_2024[feature_columns].to_numpy(dtype=np.float64)
    X_comb_full = val_comb[feature_columns].to_numpy(dtype=np.float64)

    scaler_full = Standardizer().fit(X_tr_full)
    X_tr_full_std = scaler_full.transform(X_tr_full)
    X_dev_full_std = scaler_full.transform(X_dev_full)
    X_eval_full_std = scaler_full.transform(X_eval_full)
    X_comb_full_std = scaler_full.transform(X_comb_full)
    scaler_full.save(artifacts_dir / "standardizer_group_d.json")

    grad_checks = _run_gradient_checks(X_tr_full_std, y_tr)
    _write_json(reports_dir / "gradient-check-results.json", grad_checks)

    leaderboard_rows: list[dict[str, Any]] = []
    all_metrics_records: list[dict[str, Any]] = []
    roc_curves_2024: dict[str, dict[str, Any]] = {}
    pr_curves_2024: dict[str, dict[str, Any]] = {}

    def record_model(
        *,
        model_id: str,
        display_name: str,
        family: str,
        feature_group: str,
        threshold_strategy: str,
        threshold_value: float | None,
        split_metrics: dict[str, dict[str, Any]],
        training_scope: str,
        convergence_status: str,
        notes: str = "",
    ) -> None:
        all_metrics_records.append(
            {
                "model_id": model_id,
                "display_name": display_name,
                "family": family,
                "feature_group": feature_group,
                "threshold_strategy": threshold_strategy,
                "threshold_value": threshold_value,
                "training_scope": training_scope,
                "convergence_status": convergence_status,
                "splits": split_metrics,
                "notes": notes,
            }
        )
        for sp_name in ("dev_2023", "eval_2024", "combined_2023_2024"):
            leaderboard_rows.append(
                _make_leaderboard_row(
                    model_id=model_id,
                    display_name=display_name,
                    family=family,
                    feature_group=feature_group,
                    threshold_strategy=threshold_strategy,
                    threshold_value=threshold_value,
                    split_name=sp_name,
                    metrics=split_metrics[sp_name],
                    training_scope=training_scope,
                    convergence_status=convergence_status,
                    notes=notes,
                )
            )

    # 2. Baselines
    maj = MajorityClassBaseline().fit(X_tr_full, y_tr)
    maj_splits = _evaluate_model_splits(
        y_dev=y_dev,
        y_eval=y_eval,
        y_val_comb=y_comb,
        pred_dev=maj.predict(X_dev_full),
        pred_eval=maj.predict(X_eval_full),
        pred_comb=maj.predict(X_comb_full),
    )
    record_model(
        model_id="baseline_majority",
        display_name="Majority Class Baseline",
        family="Baseline",
        feature_group="None",
        threshold_strategy="argmax_prior",
        threshold_value=0.5,
        split_metrics=maj_splits,
        training_scope="full_train",
        convergence_status="closed_form",
    )

    prev_bl = HistoricalPrevalenceBaseline().fit(X_tr_full, y_tr)
    prev_splits = _evaluate_model_splits(
        y_dev=y_dev,
        y_eval=y_eval,
        y_val_comb=y_comb,
        pred_dev=prev_bl.predict(X_dev_full),
        pred_eval=prev_bl.predict(X_eval_full),
        pred_comb=prev_bl.predict(X_comb_full),
        prob_dev=prev_bl.predict_proba(X_dev_full),
        prob_eval=prev_bl.predict_proba(X_eval_full),
        prob_comb=prev_bl.predict_proba(X_comb_full),
    )
    record_model(
        model_id="baseline_prevalence",
        display_name="Historical Prevalence Baseline",
        family="Baseline",
        feature_group="None",
        threshold_strategy="default_0.5",
        threshold_value=0.5,
        split_metrics=prev_splits,
        training_scope="full_train",
        convergence_status="closed_form",
    )

    cal_bl = CalendarProbabilityBaseline().fit(train_df, y_tr)
    cal_prob_dev = cal_bl.predict_proba(dev_2023)
    cal_prob_eval = cal_bl.predict_proba(eval_2024)
    cal_prob_comb = cal_bl.predict_proba(val_comb)
    cal_splits = _evaluate_model_splits(
        y_dev=y_dev,
        y_eval=y_eval,
        y_val_comb=y_comb,
        pred_dev=cal_bl.predict(dev_2023),
        pred_eval=cal_bl.predict(eval_2024),
        pred_comb=cal_bl.predict(val_comb),
        prob_dev=cal_prob_dev,
        prob_eval=cal_prob_eval,
        prob_comb=cal_prob_comb,
    )
    record_model(
        model_id="baseline_calendar",
        display_name="Calendar (Month, Hour) Baseline",
        family="Baseline",
        feature_group="Calendar",
        threshold_strategy="default_0.5",
        threshold_value=0.5,
        split_metrics=cal_splits,
        training_scope="full_train",
        convergence_status="closed_form",
    )
    roc_curves_2024["Calendar Baseline"] = _roc_curve_dict(
        y_eval, cal_prob_eval, cal_splits["eval_2024"]["roc_auc"]
    )
    pr_curves_2024["Calendar Baseline"] = _pr_curve_dict(
        y_eval, cal_prob_eval, cal_splits["eval_2024"]["pr_auc"]
    )

    pers_col = "precipitation_rolling_sum_24h"
    pers_bl = PrecipitationPersistenceBaseline(feature_column=pers_col).fit(train_df, y_tr)
    pers_splits = _evaluate_model_splits(
        y_dev=y_dev,
        y_eval=y_eval,
        y_val_comb=y_comb,
        pred_dev=pers_bl.predict(dev_2023),
        pred_eval=pers_bl.predict(eval_2024),
        pred_comb=pers_bl.predict(val_comb),
    )
    record_model(
        model_id="baseline_persistence",
        display_name="24h Precip Persistence Baseline",
        family="Baseline",
        feature_group="precipitation_rolling_sum_24h",
        threshold_strategy="rule_1.0mm",
        threshold_value=1.0,
        split_metrics=pers_splits,
        training_scope="full_train",
        convergence_status="rule_based",
    )

    # 3. Logistic Regression Optimizer Convergence (Group D)
    conv_epochs = 8 if quick else 30
    opt_candidates = {
        "GradientDescent (lr=0.10)": GradientDescent(learning_rate=0.10),
        "Momentum (lr=0.05, b=0.9)": Momentum(learning_rate=0.05, beta=0.9),
        "RMSProp (lr=0.003)": RMSProp(learning_rate=0.003),
        "Adam (lr=0.01)": Adam(learning_rate=0.01),
    }
    opt_histories: dict[str, dict[str, Any]] = {}
    for opt_label, opt_inst in opt_candidates.items():
        lr_opt = LogisticRegression(
            l2_lambda=1e-3,
            optimizer=opt_inst,
            batch_size=len(y_tr) if "GradientDescent" in opt_label else 512,
            max_epochs=conv_epochs,
            tol=1e-8,
            seed=seed,
        )
        lr_opt.fit(X_tr_full_std, y_tr)
        opt_histories[opt_label] = {
            "objective_history": lr_opt.objective_history_,
            "grad_norm_history": lr_opt.grad_norm_history_,
        }

    # 4. L2 Regularization sweep on 2023 dev (Group D)
    reg_grid = [1e-4, 1e-3, 1e-2] if quick else [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    reg_rows = []
    best_l2 = 1e-3
    best_dev_ll = float("inf")
    lr_epochs = 12 if quick else 45
    for lam in reg_grid:
        m = LogisticRegression(
            l2_lambda=lam,
            optimizer=Adam(learning_rate=0.01),
            batch_size=512,
            max_epochs=lr_epochs,
            tol=1e-6,
            seed=seed,
        )
        m.fit(X_tr_full_std, y_tr)
        tr_m = _eval_with_pr_auc(y_tr, m.predict(X_tr_full_std), y_prob=m.predict_proba(X_tr_full_std))
        dv_m = _eval_with_pr_auc(y_dev, m.predict(X_dev_full_std), y_prob=m.predict_proba(X_dev_full_std))
        reg_rows.append(
            {
                "l2_lambda": lam,
                "train_log_loss": tr_m["log_loss"],
                "dev_log_loss": dv_m["log_loss"],
                "dev_roc_auc": dv_m["roc_auc"],
                "dev_pr_auc": dv_m["pr_auc"],
                "dev_f1": dv_m["f1"],
                "l2_weight_norm": float(np.linalg.norm(m.coef_)),
                "status": _conv_status(m),
            }
        )
        if dv_m["log_loss"] < best_dev_ll:
            best_dev_ll = float(dv_m["log_loss"])
            best_l2 = float(lam)
    reg_sweep_df = pd.DataFrame(reg_rows)

    # 5. Feature group comparison & Unweighted vs Balanced Logistic Regression
    fg_rows = []
    thresh_grid = np.round(np.arange(0.10, 0.901, 0.025), 3)
    thresh_rows_all: list[dict[str, Any]] = []
    selected_thresholds: dict[str, float] = {}

    best_logreg_unw: LogisticRegression | None = None
    best_logreg_bal: LogisticRegression | None = None
    best_logreg_unw_probs_dev: np.ndarray | None = None
    best_logreg_unw_probs_eval: np.ndarray | None = None
    best_logreg_bal_probs_dev: np.ndarray | None = None
    best_logreg_bal_probs_eval: np.ndarray | None = None
    best_logreg_unw_thresh: float = 0.5
    best_logreg_bal_thresh: float = 0.5

    for grp in feature_groups:
        cols = list(grp.features)
        sc = Standardizer().fit(train_df[cols].to_numpy(dtype=np.float64))
        X_tr_g = sc.transform(train_df[cols].to_numpy(dtype=np.float64))
        X_dev_g = sc.transform(dev_2023[cols].to_numpy(dtype=np.float64))
        X_eval_g = sc.transform(eval_2024[cols].to_numpy(dtype=np.float64))
        X_comb_g = sc.transform(val_comb[cols].to_numpy(dtype=np.float64))

        for cw_label, cw_arg in (("unweighted", None), ("balanced", "balanced")):
            m = LogisticRegression(
                l2_lambda=best_l2,
                optimizer=Adam(learning_rate=0.01),
                batch_size=512,
                max_epochs=lr_epochs,
                tol=1e-6,
                class_weight=cw_arg,
                seed=seed,
            )
            m.fit(X_tr_g, y_tr)
            p_dev = m.predict_proba(X_dev_g)
            p_eval = m.predict_proba(X_eval_g)
            p_comb = m.predict_proba(X_comb_g)

            sp_default = _evaluate_model_splits(
                y_dev=y_dev,
                y_eval=y_eval,
                y_val_comb=y_comb,
                pred_dev=(p_dev >= 0.5).astype(np.int64),
                pred_eval=(p_eval >= 0.5).astype(np.int64),
                pred_comb=(p_comb >= 0.5).astype(np.int64),
                prob_dev=p_dev,
                prob_eval=p_eval,
                prob_comb=p_comb,
            )
            record_model(
                model_id=f"logreg_{cw_label}_{grp.key}_t050",
                display_name=f"LogReg ({cw_label}, {grp.key}, t=0.50)",
                family=f"LogisticRegression_{cw_label}",
                feature_group=grp.key,
                threshold_strategy="default_0.5",
                threshold_value=0.5,
                split_metrics=sp_default,
                training_scope="full_train",
                convergence_status=_conv_status(m),
            )
            fg_rows.append(
                {
                    "feature_group": grp.key,
                    "model_family": f"LogReg ({cw_label})",
                    "eval_2024_roc_auc": sp_default["eval_2024"]["roc_auc"],
                    "eval_2024_pr_auc": sp_default["eval_2024"]["pr_auc"],
                    "eval_2024_f1": sp_default["eval_2024"]["f1"],
                }
            )

            if grp.key == "D_full_features":
                t_name = f"LogReg ({cw_label}, Group D)"
                t_star, t_rows = _select_best_threshold_on_dev(y_dev, p_dev, t_name, thresh_grid)
                thresh_rows_all.extend(t_rows)
                selected_thresholds[t_name] = t_star

                sp_tuned = _evaluate_model_splits(
                    y_dev=y_dev,
                    y_eval=y_eval,
                    y_val_comb=y_comb,
                    pred_dev=(p_dev >= t_star).astype(np.int64),
                    pred_eval=(p_eval >= t_star).astype(np.int64),
                    pred_comb=(p_comb >= t_star).astype(np.int64),
                    prob_dev=p_dev,
                    prob_eval=p_eval,
                    prob_comb=p_comb,
                )
                record_model(
                    model_id=f"logreg_{cw_label}_{grp.key}_tuned2023",
                    display_name=f"LogReg ({cw_label}, D, t={t_star:.3f})",
                    family=f"LogisticRegression_{cw_label}_tuned",
                    feature_group=grp.key,
                    threshold_strategy="dev_2023_max_f1",
                    threshold_value=t_star,
                    split_metrics=sp_tuned,
                    training_scope="full_train",
                    convergence_status=_conv_status(m),
                )
                if cw_label == "unweighted":
                    best_logreg_unw = m
                    best_logreg_unw_probs_dev = p_dev
                    best_logreg_unw_probs_eval = p_eval
                    best_logreg_unw_thresh = t_star
                    m.save(artifacts_dir / "logreg_unweighted_group_d.json")
                    roc_curves_2024["Logistic (Group D)"] = _roc_curve_dict(
                        y_eval, p_eval, sp_default["eval_2024"]["roc_auc"]
                    )
                    pr_curves_2024["Logistic (Group D)"] = _pr_curve_dict(
                        y_eval, p_eval, sp_default["eval_2024"]["pr_auc"]
                    )
                else:
                    best_logreg_bal = m
                    best_logreg_bal_probs_dev = p_dev
                    best_logreg_bal_probs_eval = p_eval
                    best_logreg_bal_thresh = t_star
                    m.save(artifacts_dir / "logreg_balanced_group_d.json")

    assert best_logreg_unw is not None and best_logreg_bal is not None
    assert best_logreg_unw_probs_dev is not None and best_logreg_unw_probs_eval is not None
    assert best_logreg_bal_probs_dev is not None and best_logreg_bal_probs_eval is not None

    # Serialization round-trip check
    reloaded_lr = LogisticRegression.load(artifacts_dir / "logreg_unweighted_group_d.json")
    reload_diff_lr = float(np.max(np.abs(reloaded_lr.predict_proba(X_eval_full_std) - best_logreg_unw_probs_eval)))

    # 6. Gaussian Naive Bayes across B, C, D + var_smoothing check on D
    gnb_best_vs = 1e-9
    gnb_best_ll = float("inf")
    for vs in (1e-9, 1e-6, 1e-3):
        nb = GaussianNaiveBayes(var_smoothing=vs).fit(X_tr_full_std, y_tr)
        ll_dev = evaluate_classification(y_dev, nb.predict(X_dev_full_std), y_prob=nb.predict_proba(X_dev_full_std))[
            "log_loss"
        ]
        if ll_dev < gnb_best_ll:
            gnb_best_ll = float(ll_dev)
            gnb_best_vs = float(vs)

    best_gnb: GaussianNaiveBayes | None = None
    best_gnb_probs_dev: np.ndarray | None = None
    best_gnb_probs_eval: np.ndarray | None = None
    best_gnb_thresh: float = 0.5
    for grp_key in ("B_current_and_calendar", "C_meteo_history", "D_full_features"):
        cols = list(group_map[grp_key].features)
        sc = Standardizer().fit(train_df[cols].to_numpy(dtype=np.float64))
        X_tr_g = sc.transform(train_df[cols].to_numpy(dtype=np.float64))
        X_dev_g = sc.transform(dev_2023[cols].to_numpy(dtype=np.float64))
        X_eval_g = sc.transform(eval_2024[cols].to_numpy(dtype=np.float64))
        X_comb_g = sc.transform(val_comb[cols].to_numpy(dtype=np.float64))

        nb = GaussianNaiveBayes(var_smoothing=gnb_best_vs).fit(X_tr_g, y_tr)
        p_dev = nb.predict_proba(X_dev_g)
        p_eval = nb.predict_proba(X_eval_g)
        p_comb = nb.predict_proba(X_comb_g)
        sp_nb = _evaluate_model_splits(
            y_dev=y_dev,
            y_eval=y_eval,
            y_val_comb=y_comb,
            pred_dev=(p_dev >= 0.5).astype(np.int64),
            pred_eval=(p_eval >= 0.5).astype(np.int64),
            pred_comb=(p_comb >= 0.5).astype(np.int64),
            prob_dev=p_dev,
            prob_eval=p_eval,
            prob_comb=p_comb,
        )
        record_model(
            model_id=f"gaussian_nb_{grp_key}_t050",
            display_name=f"GaussianNB ({grp_key}, t=0.50)",
            family="GaussianNB",
            feature_group=grp_key,
            threshold_strategy="default_0.5",
            threshold_value=0.5,
            split_metrics=sp_nb,
            training_scope="full_train",
            convergence_status="closed_form",
        )
        fg_rows.append(
            {
                "feature_group": grp_key,
                "model_family": "GaussianNB",
                "eval_2024_roc_auc": sp_nb["eval_2024"]["roc_auc"],
                "eval_2024_pr_auc": sp_nb["eval_2024"]["pr_auc"],
                "eval_2024_f1": sp_nb["eval_2024"]["f1"],
            }
        )
        if grp_key == "D_full_features":
            t_star_nb, t_rows_nb = _select_best_threshold_on_dev(y_dev, p_dev, "GaussianNB (Group D)", thresh_grid)
            thresh_rows_all.extend(t_rows_nb)
            selected_thresholds["GaussianNB (Group D)"] = t_star_nb
            sp_nb_tuned = _evaluate_model_splits(
                y_dev=y_dev,
                y_eval=y_eval,
                y_val_comb=y_comb,
                pred_dev=(p_dev >= t_star_nb).astype(np.int64),
                pred_eval=(p_eval >= t_star_nb).astype(np.int64),
                pred_comb=(p_comb >= t_star_nb).astype(np.int64),
                prob_dev=p_dev,
                prob_eval=p_eval,
                prob_comb=p_comb,
            )
            record_model(
                model_id=f"gaussian_nb_{grp_key}_tuned2023",
                display_name=f"GaussianNB (D, t={t_star_nb:.3f})",
                family="GaussianNB_tuned",
                feature_group=grp_key,
                threshold_strategy="dev_2023_max_f1",
                threshold_value=t_star_nb,
                split_metrics=sp_nb_tuned,
                training_scope="full_train",
                convergence_status="closed_form",
            )
            best_gnb = nb
            best_gnb_probs_dev = p_dev
            best_gnb_probs_eval = p_eval
            best_gnb_thresh = t_star_nb
            nb.save(artifacts_dir / "gaussian_nb_group_d.json")
            roc_curves_2024["GaussianNB (Group D)"] = _roc_curve_dict(
                y_eval, p_eval, sp_nb["eval_2024"]["roc_auc"]
            )
            pr_curves_2024["GaussianNB (Group D)"] = _pr_curve_dict(
                y_eval, p_eval, sp_nb["eval_2024"]["pr_auc"]
            )

    assert best_gnb is not None and best_gnb_probs_dev is not None and best_gnb_probs_eval is not None

    # 7. KNN Classifier on Group C (explicitly bounded deterministic stratified training subset)
    cols_c = list(group_map["C_meteo_history"].features)
    sc_c = Standardizer().fit(train_df[cols_c].to_numpy(dtype=np.float64))
    X_tr_c = sc_c.transform(train_df[cols_c].to_numpy(dtype=np.float64))
    X_dev_c = sc_c.transform(dev_2023[cols_c].to_numpy(dtype=np.float64))
    X_eval_c = sc_c.transform(eval_2024[cols_c].to_numpy(dtype=np.float64))
    sc_c.transform(val_comb[cols_c].to_numpy(dtype=np.float64))

    subset_size = 800 if quick else 12000
    sub_idx = _stratified_subsample_indices(y_tr, max_samples=subset_size, seed=seed)
    X_tr_sub_c = X_tr_c[sub_idx]
    y_tr_sub = y_tr[sub_idx]

    knn_k_grid = [3, 11, 21] if quick else [3, 5, 11, 21, 51]
    knn_rows = []
    best_knn_cfg = {"n_neighbors": 11, "metric": "euclidean", "weights": "distance"}
    best_knn_pr = -1.0
    max_k = max(knn_k_grid)
    cached_dev_neighbors: dict[str, tuple[KNNClassifier, np.ndarray, np.ndarray]] = {}
    for metric_val in ("euclidean", "manhattan"):
        knn_base = KNNClassifier(
            n_neighbors=max_k,
            metric=metric_val,
            weights="uniform",
            chunk_size=256,
            train_chunk_size=2048,
        ).fit(X_tr_sub_c, y_tr_sub)
        dists_dev, idx_dev = knn_base.kneighbors(X_dev_c)
        cached_dev_neighbors[metric_val] = (knn_base, dists_dev, idx_dev)
        for k_val in knn_k_grid:
            for weights_val in ("uniform", "distance"):
                p_dev = knn_base.predict_proba_from_neighbors(
                    dists_dev, idx_dev, n_neighbors=k_val, weights=weights_val
                )
                dv_m = _eval_with_pr_auc(y_dev, (p_dev >= 0.5).astype(np.int64), y_prob=p_dev)
                knn_rows.append(
                    {
                        "n_neighbors": k_val,
                        "metric": metric_val,
                        "weights": weights_val,
                        "dev_roc_auc": dv_m["roc_auc"],
                        "dev_pr_auc": dv_m["pr_auc"],
                        "dev_f1": dv_m["f1"],
                        "dev_log_loss": dv_m["log_loss"],
                    }
                )
                if float(dv_m["pr_auc"]) > best_knn_pr:
                    best_knn_pr = float(dv_m["pr_auc"])
                    best_knn_cfg = {"n_neighbors": k_val, "metric": metric_val, "weights": weights_val}
    knn_sweep_df = pd.DataFrame(knn_rows)

    best_knn = KNNClassifier(**best_knn_cfg, chunk_size=256, train_chunk_size=2048).fit(X_tr_sub_c, y_tr_sub)
    base_m, d_best_dev, i_best_dev = cached_dev_neighbors[str(best_knn_cfg["metric"])]
    knn_p_dev = base_m.predict_proba_from_neighbors(
        d_best_dev,
        i_best_dev,
        n_neighbors=int(best_knn_cfg["n_neighbors"]),
        weights=str(best_knn_cfg["weights"]),
    )
    knn_p_eval = best_knn.predict_proba(X_eval_c)
    knn_p_comb = np.concatenate([knn_p_dev, knn_p_eval])
    sp_knn = _evaluate_model_splits(
        y_dev=y_dev,
        y_eval=y_eval,
        y_val_comb=y_comb,
        pred_dev=(knn_p_dev >= 0.5).astype(np.int64),
        pred_eval=(knn_p_eval >= 0.5).astype(np.int64),
        pred_comb=(knn_p_comb >= 0.5).astype(np.int64),
        prob_dev=knn_p_dev,
        prob_eval=knn_p_eval,
        prob_comb=knn_p_comb,
    )
    knn_scope = f"stratified_train_subset_n={len(y_tr_sub)}"
    record_model(
        model_id="knn_best_group_c_t050",
        display_name=f"KNN (K={best_knn_cfg['n_neighbors']}, {best_knn_cfg['metric'][:3]}, {best_knn_cfg['weights'][:4]})",
        family="KNN",
        feature_group="C_meteo_history",
        threshold_strategy="default_0.5",
        threshold_value=0.5,
        split_metrics=sp_knn,
        training_scope=knn_scope,
        convergence_status="nonparametric",
        notes=f"Trained on deterministic stratified 2015-2022 subset ({len(y_tr_sub)} rows) for O(N_train*N_eval) compute bound.",
    )
    t_star_knn, t_rows_knn = _select_best_threshold_on_dev(y_dev, knn_p_dev, "KNN (Group C)", thresh_grid)
    thresh_rows_all.extend(t_rows_knn)
    selected_thresholds["KNN (Group C)"] = t_star_knn
    sp_knn_tuned = _evaluate_model_splits(
        y_dev=y_dev,
        y_eval=y_eval,
        y_val_comb=y_comb,
        pred_dev=(knn_p_dev >= t_star_knn).astype(np.int64),
        pred_eval=(knn_p_eval >= t_star_knn).astype(np.int64),
        pred_comb=(knn_p_comb >= t_star_knn).astype(np.int64),
        prob_dev=knn_p_dev,
        prob_eval=knn_p_eval,
        prob_comb=knn_p_comb,
    )
    record_model(
        model_id="knn_best_group_c_tuned2023",
        display_name=f"KNN Best (Group C, t={t_star_knn:.3f})",
        family="KNN_tuned",
        feature_group="C_meteo_history",
        threshold_strategy="dev_2023_max_f1",
        threshold_value=t_star_knn,
        split_metrics=sp_knn_tuned,
        training_scope=knn_scope,
        convergence_status="nonparametric",
    )
    roc_curves_2024["KNN Best (Group C)"] = _roc_curve_dict(
        y_eval, knn_p_eval, sp_knn["eval_2024"]["roc_auc"]
    )
    pr_curves_2024["KNN Best (Group C)"] = _pr_curve_dict(
        y_eval, knn_p_eval, sp_knn["eval_2024"]["pr_auc"]
    )

    # 8. LinearSVM (Group D) + Reference RBF SVM (Group C subset)
    svm_l2_grid = [1e-3, 1e-2] if quick else [1e-4, 1e-3, 1e-2, 1e-1]
    svm_epochs = 12 if quick else 45
    svm_rows = []
    best_svm_l2_unw = 1e-2
    best_svm_pr_unw = -1.0
    for lam in svm_l2_grid:
        svm = LinearSVM(
            l2_lambda=lam,
            optimizer=Adam(learning_rate=0.005),
            batch_size=512,
            max_epochs=svm_epochs,
            tol=1e-6,
            seed=seed,
        )
        svm.fit(X_tr_full_std, y_tr)
        sc_dev = svm.decision_function(X_dev_full_std)
        dv_m = _eval_with_pr_auc(y_dev, svm.predict(X_dev_full_std), y_score=sc_dev)
        svm_rows.append(
            {
                "model_family": "LinearSVM",
                "l2_lambda": lam,
                "C_equiv": float(1.0 / (len(y_tr) * lam)),
                "dev_f1": dv_m["f1"],
                "dev_pr_auc": dv_m["pr_auc"],
                "dev_roc_auc": dv_m["roc_auc"],
            }
        )
        if float(dv_m["pr_auc"]) > best_svm_pr_unw:
            best_svm_pr_unw = float(dv_m["pr_auc"])
            best_svm_l2_unw = float(lam)

    svm_unw = LinearSVM(
        l2_lambda=best_svm_l2_unw,
        optimizer=Adam(learning_rate=0.005),
        batch_size=512,
        max_epochs=svm_epochs,
        tol=1e-6,
        class_weight=None,
        seed=seed,
    ).fit(X_tr_full_std, y_tr)
    svm_unw.save(artifacts_dir / "linear_svm_unweighted_group_d.json")
    reloaded_svm = LinearSVM.load(artifacts_dir / "linear_svm_unweighted_group_d.json")
    reload_diff_svm = float(
        np.max(np.abs(reloaded_svm.decision_function(X_eval_full_std) - svm_unw.decision_function(X_eval_full_std)))
    )

    svm_bal = LinearSVM(
        l2_lambda=best_svm_l2_unw,
        optimizer=Adam(learning_rate=0.005),
        batch_size=512,
        max_epochs=svm_epochs,
        tol=1e-6,
        class_weight="balanced",
        seed=seed,
    ).fit(X_tr_full_std, y_tr)
    svm_bal.save(artifacts_dir / "linear_svm_balanced_group_d.json")

    for svm_id, svm_lbl, svm_obj in (
        ("linear_svm_unweighted_d", "LinearSVM (unweighted, D)", svm_unw),
        ("linear_svm_balanced_d", "LinearSVM (balanced, D)", svm_bal),
    ):
        sc_dev = svm_obj.decision_function(X_dev_full_std)
        sc_eval = svm_obj.decision_function(X_eval_full_std)
        sc_comb = svm_obj.decision_function(X_comb_full_std)
        sp_s = _evaluate_model_splits(
            y_dev=y_dev,
            y_eval=y_eval,
            y_val_comb=y_comb,
            pred_dev=svm_obj.predict(X_dev_full_std),
            pred_eval=svm_obj.predict(X_eval_full_std),
            pred_comb=svm_obj.predict(X_comb_full_std),
            score_dev=sc_dev,
            score_eval=sc_eval,
            score_comb=sc_comb,
        )
        record_model(
            model_id=svm_id,
            display_name=svm_lbl,
            family="LinearSVM",
            feature_group="D_full_features",
            threshold_strategy="margin_0.0",
            threshold_value=0.0,
            split_metrics=sp_s,
            training_scope="full_train",
            convergence_status=_conv_status(svm_obj),
        )
    roc_curves_2024["LinearSVM (balanced, D)"] = _roc_curve_dict(
        y_eval,
        svm_bal.decision_function(X_eval_full_std),
        [r for r in all_metrics_records if r["model_id"] == "linear_svm_balanced_d"][0]["splits"][
            "eval_2024"
        ]["roc_auc"],
    )
    pr_curves_2024["LinearSVM (balanced, D)"] = _pr_curve_dict(
        y_eval,
        svm_bal.decision_function(X_eval_full_std),
        [r for r in all_metrics_records if r["model_id"] == "linear_svm_balanced_d"][0]["splits"][
            "eval_2024"
        ]["pr_auc"],
    )

    # Reference RBF SVM (sklearn) on Group C stratified subset
    rbf_c_grid = [0.5, 1.0] if quick else [0.1, 1.0, 5.0]
    best_rbf_c = 1.0
    best_rbf_pr = -1.0
    for c_val in rbf_c_grid:
        rbf = SklearnSVC(C=c_val, kernel="rbf", gamma="scale")
        rbf.fit(X_tr_sub_c, y_tr_sub)
        sc_dev = rbf.decision_function(X_dev_c)
        dv_m = _eval_with_pr_auc(y_dev, (sc_dev >= 0.0).astype(np.int64), y_score=sc_dev)
        svm_rows.append(
            {
                "model_family": "RBF_SVM_ref",
                "l2_lambda": float("nan"),
                "C_equiv": float(c_val),
                "dev_f1": dv_m["f1"],
                "dev_pr_auc": dv_m["pr_auc"],
                "dev_roc_auc": dv_m["roc_auc"],
            }
        )
        if float(dv_m["pr_auc"]) > best_rbf_pr:
            best_rbf_pr = float(dv_m["pr_auc"])
            best_rbf_c = float(c_val)

    best_rbf = SklearnSVC(C=best_rbf_c, kernel="rbf", gamma="scale").fit(X_tr_sub_c, y_tr_sub)
    rbf_sc_dev = best_rbf.decision_function(X_dev_c)
    rbf_sc_eval = best_rbf.decision_function(X_eval_c)
    rbf_sc_comb = np.concatenate([rbf_sc_dev, rbf_sc_eval])
    sp_rbf = _evaluate_model_splits(
        y_dev=y_dev,
        y_eval=y_eval,
        y_val_comb=y_comb,
        pred_dev=(rbf_sc_dev >= 0.0).astype(np.int64),
        pred_eval=(rbf_sc_eval >= 0.0).astype(np.int64),
        pred_comb=(rbf_sc_comb >= 0.0).astype(np.int64),
        score_dev=rbf_sc_dev,
        score_eval=rbf_sc_eval,
        score_comb=rbf_sc_comb,
    )
    record_model(
        model_id="rbf_svm_sklearn_ref_c",
        display_name=f"RBF SVM ref (C={best_rbf_c}, Group C)",
        family="RBF_SVM_reference",
        feature_group="C_meteo_history",
        threshold_strategy="margin_0.0",
        threshold_value=0.0,
        split_metrics=sp_rbf,
        training_scope=knn_scope,
        convergence_status="libsvm_exact",
        notes="Bounded scikit-learn nonlinear RBF reference on stratified training subset.",
    )
    roc_curves_2024["RBF SVM (ref, C)"] = _roc_curve_dict(
        y_eval, rbf_sc_eval, sp_rbf["eval_2024"]["roc_auc"]
    )
    pr_curves_2024["RBF SVM (ref, C)"] = _pr_curve_dict(
        y_eval, rbf_sc_eval, sp_rbf["eval_2024"]["pr_auc"]
    )
    svm_sweep_df = pd.DataFrame(svm_rows)

    # 9. Scikit-learn reference verification
    c_equiv_lr = 1.0 / (len(y_tr) * best_l2)
    sk_lr_unw = SklearnLogisticRegression(C=c_equiv_lr, max_iter=1000, tol=1e-8).fit(X_tr_full_std, y_tr)
    sk_lr_bal = SklearnLogisticRegression(
        C=c_equiv_lr, class_weight="balanced", max_iter=1000, tol=1e-8
    ).fit(X_tr_full_std, y_tr)
    sk_nb = SklearnGaussianNB(var_smoothing=gnb_best_vs).fit(X_tr_full_std, y_tr)
    sk_knn = SklearnKNN(**best_knn_cfg).fit(X_tr_sub_c, y_tr_sub)
    c_equiv_svm = 1.0 / (len(y_tr) * best_svm_l2_unw)
    sk_lsvc = SklearnLinearSVC(loss="hinge", C=c_equiv_svm, max_iter=5000, random_state=seed).fit(
        X_tr_full_std, y_tr
    )

    sk_lr_unw_p = sk_lr_unw.predict_proba(X_eval_full_std)[:, 1]
    sk_lr_bal_p = sk_lr_bal.predict_proba(X_eval_full_std)[:, 1]
    sk_nb_p = sk_nb.predict_proba(X_eval_full_std)[:, 1]
    sk_knn_p = sk_knn.predict_proba(X_eval_c)[:, 1]
    sk_lsvc_sc = sk_lsvc.decision_function(X_eval_full_std)

    our_lr_unw_2024 = [r for r in all_metrics_records if r["model_id"] == "logreg_unweighted_D_full_features_t050"][0][
        "splits"
    ]["eval_2024"]
    ref_comparison = {
        "logistic_unweighted_group_d": {
            "C_sklearn": c_equiv_lr,
            "max_prob_abs_diff_2024": float(np.max(np.abs(best_logreg_unw_probs_eval - sk_lr_unw_p))),
            "mean_prob_abs_diff_2024": float(np.mean(np.abs(best_logreg_unw_probs_eval - sk_lr_unw_p))),
            "max_weight_abs_diff": float(np.max(np.abs(best_logreg_unw.coef_ - sk_lr_unw.coef_.ravel()))),
            "our_roc_auc": our_lr_unw_2024["roc_auc"],
            "sklearn_roc_auc": float(sk_roc_auc(y_eval, sk_lr_unw_p)),
            "our_pr_auc": our_lr_unw_2024["pr_auc"],
            "sklearn_pr_auc": float(sk_ap(y_eval, sk_lr_unw_p)),
        },
        "logistic_balanced_group_d": {
            "C_sklearn": c_equiv_lr,
            "max_prob_abs_diff_2024": float(np.max(np.abs(best_logreg_bal_probs_eval - sk_lr_bal_p))),
            "mean_prob_abs_diff_2024": float(np.mean(np.abs(best_logreg_bal_probs_eval - sk_lr_bal_p))),
            "our_roc_auc": [
                r for r in all_metrics_records if r["model_id"] == "logreg_balanced_D_full_features_t050"
            ][0]["splits"]["eval_2024"]["roc_auc"],
            "sklearn_roc_auc": float(sk_roc_auc(y_eval, sk_lr_bal_p)),
            "our_pr_auc": [
                r for r in all_metrics_records if r["model_id"] == "logreg_balanced_D_full_features_t050"
            ][0]["splits"]["eval_2024"]["pr_auc"],
            "sklearn_pr_auc": float(sk_ap(y_eval, sk_lr_bal_p)),
        },
        "gaussian_nb_group_d": {
            "var_smoothing": gnb_best_vs,
            "max_prob_abs_diff_2024": float(np.max(np.abs(best_gnb_probs_eval - sk_nb_p))),
            "our_roc_auc": float(evaluate_classification(y_eval, (best_gnb_probs_eval >= 0.5).astype(int), y_prob=best_gnb_probs_eval)["roc_auc"]),
            "sklearn_roc_auc": float(sk_roc_auc(y_eval, sk_nb_p)),
        },
        "knn_best_group_c_subset": {
            **best_knn_cfg,
            "subset_size": int(len(y_tr_sub)),
            "max_prob_abs_diff_2024": float(np.max(np.abs(knn_p_eval - sk_knn_p))),
            "our_pr_auc": sp_knn["eval_2024"]["pr_auc"],
            "sklearn_pr_auc": float(sk_ap(y_eval, sk_knn_p)),
        },
        "linear_svm_unweighted_group_d": {
            "C_sklearn": c_equiv_svm,
            "our_roc_auc": [r for r in all_metrics_records if r["model_id"] == "linear_svm_unweighted_d"][0][
                "splits"
            ]["eval_2024"]["roc_auc"],
            "sklearn_roc_auc": float(sk_roc_auc(y_eval, sk_lsvc_sc)),
            "our_pr_auc": [r for r in all_metrics_records if r["model_id"] == "linear_svm_unweighted_d"][0][
                "splits"
            ]["eval_2024"]["pr_auc"],
            "sklearn_pr_auc": float(sk_ap(y_eval, sk_lsvc_sc)),
        },
        "metrics_consistency_check_2024": {
            "roc_auc_abs_diff": abs(float(our_lr_unw_2024["roc_auc"]) - float(sk_roc_auc(y_eval, best_logreg_unw_probs_eval))),
            "pr_auc_abs_diff": abs(float(our_lr_unw_2024["pr_auc"]) - float(sk_ap(y_eval, best_logreg_unw_probs_eval))),
            "brier_abs_diff": abs(float(our_lr_unw_2024["brier_score"]) - float(sk_brier(y_eval, best_logreg_unw_probs_eval))),
            "log_loss_abs_diff": abs(float(our_lr_unw_2024["log_loss"]) - float(sk_log_loss(y_eval, best_logreg_unw_probs_eval))),
            "f1_abs_diff": abs(float(our_lr_unw_2024["f1"]) - float(sk_f1(y_eval, (best_logreg_unw_probs_eval >= 0.5).astype(int)))),
        },
    }
    _write_json(reports_dir / "reference-comparison.json", ref_comparison)

    # 10. Probability calibration (fit 2023 dev -> evaluate 2024 eval)
    cal_rows = []
    calibration_curves_plot: dict[str, dict[str, Any]] = {}
    for m_name, p_dev_raw, p_eval_raw in (
        ("Logistic (unweighted, D)", best_logreg_unw_probs_dev, best_logreg_unw_probs_eval),
        ("Logistic (balanced, D)", best_logreg_bal_probs_dev, best_logreg_bal_probs_eval),
        ("GaussianNB (D)", best_gnb_probs_dev, best_gnb_probs_eval),
        ("KNN Best (C)", knn_p_dev, knn_p_eval),
    ):
        for cal_method in ("uncalibrated", "sigmoid", "isotonic"):
            p_eval_cal = (
                p_eval_raw
                if cal_method == "uncalibrated"
                else _fit_calibration_2023(y_dev, p_dev_raw, p_eval_raw, cal_method)
            )
            ev = _eval_with_pr_auc(y_eval, (p_eval_cal >= 0.5).astype(np.int64), y_prob=p_eval_cal)
            cal_rows.append(
                {
                    "model": m_name,
                    "calibration": cal_method,
                    "eval_2024_log_loss": ev["log_loss"],
                    "eval_2024_brier_score": ev["brier_score"],
                    "eval_2024_ece": ev["ece"],
                    "eval_2024_roc_auc": ev["roc_auc"],
                    "eval_2024_pr_auc": ev["pr_auc"],
                }
            )
            if m_name in ("Logistic (unweighted, D)", "Logistic (balanced, D)") and cal_method in (
                "uncalibrated",
                "sigmoid",
                "isotonic",
            ):
                if m_name == "Logistic (unweighted, D)" or cal_method == "uncalibrated":
                    cal_label = f"{m_name} [{cal_method}]"
                    cal_data = calibration_curve_bins(y_eval, p_eval_cal, n_bins=10)
                    calibration_curves_plot[cal_label] = {
                        "bins": cal_data["bins"],
                        "ece": cal_data["ece"],
                        "brier": ev["brier_score"],
                        "probs": p_eval_cal,
                    }

    cal_df = pd.DataFrame(cal_rows)
    cal_df.to_csv(reports_dir / "calibration-results.csv", index=False)

    # 11. Error analysis on 2024 eval using best tuned Logistic (unweighted, Group D)
    pred_eval_best = (best_logreg_unw_probs_eval >= best_logreg_unw_thresh).astype(np.int64)
    eval_origins = pd.to_datetime(eval_2024["forecast_origin"], utc=True)
    rain_24h_mm = eval_2024["target_precipitation_sum_24h"].to_numpy(dtype=np.float64)
    err_frame = pd.DataFrame(
        {
            "season": [_season_from_month(int(m)) for m in eval_origins.dt.month],
            "y_true": y_eval,
            "y_pred": pred_eval_best,
            "y_prob": best_logreg_unw_probs_eval,
            "rain_24h_mm": rain_24h_mm,
            "relative_humidity_2m": eval_2024["relative_humidity_2m"].to_numpy(dtype=np.float64),
            "cloud_cover": eval_2024["cloud_cover"].to_numpy(dtype=np.float64),
            "surface_pressure": eval_2024["surface_pressure"].to_numpy(dtype=np.float64),
            "precipitation": eval_2024["precipitation"].to_numpy(dtype=np.float64),
        }
    )

    season_err_rows = []
    for season in ("Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Autumn (SON)"):
        sub = err_frame[err_frame["season"] == season]
        if sub.empty:
            continue
        ev_s = evaluate_classification(
            sub["y_true"].to_numpy(), sub["y_pred"].to_numpy(), y_prob=sub["y_prob"].to_numpy()
        )
        n_neg = ev_s["tn"] + ev_s["fp"]
        n_pos = ev_s["tp"] + ev_s["fn"]
        season_err_rows.append(
            {
                "season": season,
                "count": int(len(sub)),
                "tn": ev_s["tn"],
                "fp": ev_s["fp"],
                "fn": ev_s["fn"],
                "tp": ev_s["tp"],
                "fp_rate": float(ev_s["fp"] / n_neg) if n_neg > 0 else 0.0,
                "fn_rate": float(ev_s["fn"] / n_pos) if n_pos > 0 else 0.0,
                "precision": ev_s["precision"],
                "recall": ev_s["recall"],
                "f1": ev_s["f1"],
            }
        )

    def _bin_label(mm: float) -> str:
        if mm <= 0.0:
            return "0 mm (Dry)"
        if mm < 1.0:
            return "(0, 1) mm (Trace)"
        if mm < 5.0:
            return "[1, 5) mm (Light)"
        if mm < 20.0:
            return "[5, 20) mm (Moderate)"
        return ">= 20 mm (Heavy)"

    err_frame["rainfall_bin"] = [_bin_label(v) for v in err_frame["rain_24h_mm"]]
    bin_order = [
        "0 mm (Dry)",
        "(0, 1) mm (Trace)",
        "[1, 5) mm (Light)",
        "[5, 20) mm (Moderate)",
        ">= 20 mm (Heavy)",
    ]
    bin_err_rows = []
    for b_lbl in bin_order:
        sub = err_frame[err_frame["rainfall_bin"] == b_lbl]
        if not sub.empty:
            err_rate = float(np.mean(sub["y_true"] != sub["y_pred"]))
            bin_err_rows.append(
                {
                    "rainfall_bin": b_lbl,
                    "count": int(len(sub)),
                    "error_rate": err_rate,
                    "mean_pred_prob": float(sub["y_prob"].mean()),
                }
            )

    quadrant_means = {}
    for q_name, mask in (
        ("TP", (err_frame["y_true"] == 1) & (err_frame["y_pred"] == 1)),
        ("FP", (err_frame["y_true"] == 0) & (err_frame["y_pred"] == 1)),
        ("FN", (err_frame["y_true"] == 1) & (err_frame["y_pred"] == 0)),
        ("TN", (err_frame["y_true"] == 0) & (err_frame["y_pred"] == 0)),
    ):
        sub = err_frame.loc[mask]
        quadrant_means[q_name] = {
            "count": int(len(sub)),
            "mean_rh": float(sub["relative_humidity_2m"].mean()) if not sub.empty else None,
            "mean_cloud_cover": float(sub["cloud_cover"].mean()) if not sub.empty else None,
            "mean_surface_pressure": float(sub["surface_pressure"].mean()) if not sub.empty else None,
            "mean_current_precip_mm": float(sub["precipitation"].mean()) if not sub.empty else None,
            "mean_actual_24h_precip_mm": float(sub["rain_24h_mm"].mean()) if not sub.empty else None,
        }

    error_analysis = {
        "analyzed_model": f"LogReg (unweighted, Group D, threshold={best_logreg_unw_thresh:.3f} from 2023 dev)",
        "by_season": season_err_rows,
        "by_rainfall_bin": bin_err_rows,
        "quadrant_meteorological_means": quadrant_means,
    }
    _write_json(reports_dir / "error-analysis.json", error_analysis)

    # Save threshold table & leaderboard
    thresh_df = pd.DataFrame(thresh_rows_all)
    thresh_df.to_csv(reports_dir / "threshold-analysis.csv", index=False)

    leaderboard_df = pd.DataFrame(leaderboard_rows)
    leaderboard_df.to_csv(reports_dir / "leaderboard.csv", index=False)

    # Imbalance comparison dataframe for Figure 10 (2024 eval)
    eval_2024_lb = leaderboard_df[leaderboard_df["split"] == "eval_2024"].copy()
    imb_ids = [
        ("logreg_unweighted_D_full_features_t050", "LogReg Unw (t=0.50)"),
        ("logreg_balanced_D_full_features_t050", "LogReg Bal (t=0.50)"),
        ("logreg_unweighted_D_full_features_tuned2023", f"LogReg Unw (t={best_logreg_unw_thresh:.2f})"),
        ("logreg_balanced_D_full_features_tuned2023", f"LogReg Bal (t={best_logreg_bal_thresh:.2f})"),
        ("linear_svm_unweighted_d", "LinearSVM Unw"),
        ("linear_svm_balanced_d", "LinearSVM Bal"),
    ]
    imb_rows = []
    for mid, lbl in imb_ids:
        row = eval_2024_lb[eval_2024_lb["model_id"] == mid].iloc[0]
        imb_rows.append(
            {
                "strategy_label": lbl,
                "precision": float(row["precision"]),
                "recall": float(row["recall"]),
                "f1": float(row["f1"]),
            }
        )
    imb_df = pd.DataFrame(imb_rows)

    # Confusion matrix entries for Figure 14
    conf_ids = [
        ("baseline_calendar", "Calendar Baseline"),
        ("logreg_unweighted_D_full_features_t050", "LogReg Unw (t=0.50)"),
        ("logreg_unweighted_D_full_features_tuned2023", f"LogReg Unw (t={best_logreg_unw_thresh:.2f})"),
        ("linear_svm_balanced_d", "LinearSVM Balanced"),
    ]
    conf_entries = []
    for mid, lbl in conf_ids:
        row = eval_2024_lb[eval_2024_lb["model_id"] == mid].iloc[0]
        conf_entries.append(
            {
                "label": lbl,
                "tn": int(row["tn"]),
                "fp": int(row["fp"]),
                "fn": int(row["fn"]),
                "tp": int(row["tp"]),
            }
        )

    coef_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "weight": best_logreg_unw.coef_,
        }
    )

    # Generate all 18 figures
    generated_figs = generate_classification_figures(
        figures_dir=figures_dir,
        class_dist=class_dist,
        opt_histories=opt_histories,
        reg_sweep=reg_sweep_df,
        knn_sweep=knn_sweep_df,
        svm_sweep=svm_sweep_df,
        fg_df=pd.DataFrame(fg_rows),
        imb_df=imb_df,
        thresh_df=thresh_df,
        selected_thresholds=selected_thresholds,
        roc_curves=roc_curves_2024,
        pr_curves=pr_curves_2024,
        prevalence_2024=float(np.mean(y_eval)),
        confusion_entries=conf_entries,
        calibration_curves=calibration_curves_plot,
        error_analysis=error_analysis,
        coef_df=coef_df,
        leaderboard_2024=eval_2024_lb,
    )

    # Metrics JSON
    _write_json(
        reports_dir / "metrics.json",
        {
            "problem": {
                "target": "target_rain_24h",
                "threshold_mm": 1.0,
                "horizon_hours": 24,
                "splits": {
                    "train": "2015-2022",
                    "dev_2023": "2023 (hyperparameter, threshold, and calibration selection)",
                    "eval_2024": "2024 (frozen internal comparison)",
                    "holdout_2025": "STRICTLY UNTOUCHED",
                },
            },
            "selected_hyperparameters_2023": {
                "logistic_l2_lambda": best_l2,
                "logistic_unweighted_threshold": best_logreg_unw_thresh,
                "logistic_balanced_threshold": best_logreg_bal_thresh,
                "gaussian_nb_var_smoothing": gnb_best_vs,
                "gaussian_nb_threshold": best_gnb_thresh,
                "knn_best": best_knn_cfg,
                "knn_threshold": t_star_knn,
                "linear_svm_l2_lambda": best_svm_l2_unw,
                "rbf_svm_C": best_rbf_c,
            },
            "models": all_metrics_records,
        },
    )

    # Experiment config + provenance
    prov = _git_provenance()
    cfg_body = {
        "quick_mode": quick,
        "seed": seed,
        "best_l2_lambda": best_l2,
        "best_knn_cfg": best_knn_cfg,
        "knn_subset_size": int(len(y_tr_sub)),
        "best_svm_l2": best_svm_l2_unw,
        "best_rbf_c": best_rbf_c,
        "gnb_var_smoothing": gnb_best_vs,
    }
    config_sha = hashlib.sha256(json.dumps(cfg_body, sort_keys=True).encode("utf-8")).hexdigest()
    exp_config = {
        "provenance": {
            **prov,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "datasets": {
            "train_path": str(train_resolved),
            "train_sha256": _sha256_file(train_resolved),
            "val_path": str(val_resolved),
            "val_sha256": _sha256_file(val_resolved),
            "canonical_paths_enforced": require_canonical_paths,
        },
        "hyperparameters": cfg_body,
        "config_sha256": config_sha,
        "serialization_verification": {
            "logreg_group_d_max_prob_abs_diff": reload_diff_lr,
            "linear_svm_group_d_max_score_abs_diff": reload_diff_svm,
        },
        "generated_figures": [p.name for p in generated_figs],
        "holdout_policy": "2025 data was never read, hashed, predicted, or evaluated.",
    }
    _write_json(reports_dir / "experiment-config.json", exp_config)

    # Write summary.md
    best_row_2024 = eval_2024_lb.sort_values("pr_auc", ascending=False, na_position="last").iloc[0]
    best_f1_row_2024 = eval_2024_lb.sort_values("f1", ascending=False, na_position="last").iloc[0]
    cal_summary_row = eval_2024_lb[eval_2024_lb["model_id"] == "baseline_calendar"].iloc[0]

    table_rows = []
    for _, row in eval_2024_lb.sort_values("pr_auc", ascending=False, na_position="last").iterrows():
        roc_str = f"{row['roc_auc']:.4f}" if pd.notna(row["roc_auc"]) else "N/A"
        pr_str = f"{row['pr_auc']:.4f}" if pd.notna(row["pr_auc"]) else "N/A"
        ll_str = f"{row['log_loss']:.4f}" if pd.notna(row["log_loss"]) else "N/A"
        br_str = f"{row['brier_score']:.4f}" if pd.notna(row["brier_score"]) else "N/A"
        t_str = f"{row['threshold_value']:.3f}" if pd.notna(row["threshold_value"]) else "-"
        table_rows.append(
            f"| {row['display_name']} | {row['feature_group']} | {row['training_scope']} | "
            f"{t_str} | {roc_str} | {pr_str} | {row['f1']:.4f} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | {ll_str} | {br_str} | {row['convergence_status']} |"
        )

    summary_md = f"""# EarthCast Task 05: Binary Classification & 24h Rain Forecasting

## 1. Problem Formulation & Chronological Leakage Protocol

- **Target (`target_rain_24h`)**: Binary indicator equal to `1` if cumulative ERA5 precipitation over `(t, t+24h]` (i.e. `sum(precipitation(t+k), k=1..24)`) is `>= 1.0 mm`, and `0` otherwise.
- **Training Split (`2015–2022`)**: {class_dist['splits']['train_2015_2022']['sample_count']:,} hourly origins ({100.0 * class_dist['splits']['train_2015_2022']['positive_prevalence']:.2f}% rain prevalence). Used exclusively for scalers, model weights, priors, and EDA.
- **Development Split (`2023`, `dev_2023`)**: {class_dist['splits']['dev_2023']['sample_count']:,} samples ({100.0 * class_dist['splits']['dev_2023']['positive_prevalence']:.2f}% rain prevalence). Used strictly for regularization, `K`/`C`, threshold, and calibration selection.
- **Frozen Internal Comparison (`2024`, `eval_2024`)**: {class_dist['splits']['eval_2024']['sample_count']:,} samples ({100.0 * class_dist['splits']['eval_2024']['positive_prevalence']:.2f}% rain prevalence). Evaluated once using frozen 2023 configurations.
- **Holdout Test (`2025`)**: Strictly untouched. Never read, hashed, predicted, or evaluated.

## 2. Frozen 2024 Internal Evaluation Leaderboard

| Model | Features | Train Scope | Thr | ROC-AUC | PR-AUC | F1 | Precision | Recall | Log Loss | Brier | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
{chr(10).join(table_rows)}

## 3. Key Findings & Diagnostics

- **Best Frozen 2024 PR-AUC**: `{best_row_2024['display_name']}` achieved **PR-AUC = {best_row_2024['pr_auc']:.4f}** (ROC-AUC = {best_row_2024['roc_auc']:.4f}), compared with the Calendar Baseline (**PR-AUC = {cal_summary_row['pr_auc']:.4f}**, **ROC-AUC = {cal_summary_row['roc_auc']:.4f}**).
- **Best Frozen 2024 F1 Score**: `{best_f1_row_2024['display_name']}` achieved **F1 = {best_f1_row_2024['f1']:.4f}** (Precision = {best_f1_row_2024['precision']:.4f}, Recall = {best_f1_row_2024['recall']:.4f}).
- **Threshold Sensitivity**: Because Antalya 24h rainfall events represent a minority class (~16–19%), default threshold `0.50` on unweighted probabilistic models under-predicts positive events; freezing the 2023 F1-optimal threshold substantively improves 2024 recall and F1 without altering rank discrimination (ROC-AUC / PR-AUC).
- **Numerical & Reference Verification**:
  - Unweighted & balanced logistic gradient checks: max relative error `{grad_checks['logistic_unweighted']['max_rel_error']:.3e}` / `{grad_checks['logistic_balanced']['max_rel_error']:.3e}`.
  - LinearSVM hinge subgradient away from kink (`min_dist={grad_checks['linear_svm_away_from_kink']['min_distance_to_hinge_kink']:.3e}`): max relative error `{grad_checks['linear_svm_away_from_kink']['max_rel_error']:.3e}`.
  - Logistic Regression vs `sklearn.linear_model.LogisticRegression`: 2024 max probability diff = `{ref_comparison['logistic_unweighted_group_d']['max_prob_abs_diff_2024']:.3e}`.
  - JSON reload prediction parity (`max_abs_diff`): LogReg `{reload_diff_lr:.3e}`, LinearSVM `{reload_diff_svm:.3e}`.
- **Limitations**: KNN and RBF SVM reference models used a deterministic stratified 2015–2022 subset (`n={len(y_tr_sub):,}`) due to quadratic pairwise distance complexity (`O(N_train * N_eval)`). Non-smooth hinge SVM outputs margins rather than calibrated probabilities.
"""
    (reports_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    return {
        "reports_dir": str(reports_dir),
        "artifacts_dir": str(artifacts_dir),
        "figure_count": len(generated_figs),
        "best_2024_pr_auc_model": str(best_row_2024["display_name"]),
        "best_2024_pr_auc": float(best_row_2024["pr_auc"]),
        "best_2024_f1_model": str(best_f1_row_2024["display_name"]),
        "best_2024_f1": float(best_f1_row_2024["f1"]),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Task 05 precipitation binary classification experiments.")
    parser.add_argument("--train-path", type=Path, default=DEFAULT_CLASSIFICATION_TRAIN_PATH)
    parser.add_argument("--val-path", type=Path, default=DEFAULT_CLASSIFICATION_VAL_PATH)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_CLASSIFICATION_SPLIT_MANIFEST)
    parser.add_argument("--feature-manifest", type=Path, default=DEFAULT_FEATURE_MANIFEST)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--quick", action="store_true", help="Run reduced grids/subsets for fast verification.")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_arg_parser().parse_args(argv)
    result = run_classification_experiments(
        train_path=args.train_path,
        val_path=args.val_path,
        split_manifest_path=args.split_manifest,
        feature_manifest_path=args.feature_manifest,
        reports_dir=args.reports_dir,
        artifacts_dir=args.artifacts_dir,
        quick=args.quick,
        require_canonical_paths=(
            args.train_path == DEFAULT_CLASSIFICATION_TRAIN_PATH
            and args.val_path == DEFAULT_CLASSIFICATION_VAL_PATH
        ),
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
