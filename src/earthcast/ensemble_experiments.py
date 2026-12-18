"""End-to-end leakage-safe Task 07 tree, ensemble, and explainability experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import AdaBoostRegressor as SklearnAdaBoostRegressor
from sklearn.ensemble import ExtraTreesClassifier as SklearnExtraTreesClassifier
from sklearn.ensemble import ExtraTreesRegressor as SklearnExtraTreesRegressor
from sklearn.ensemble import GradientBoostingClassifier as SklearnGradientBoostingClassifier
from sklearn.ensemble import GradientBoostingRegressor as SklearnGradientBoostingRegressor
from sklearn.ensemble import HistGradientBoostingClassifier as SklearnHistGradientBoostingClassifier
from sklearn.ensemble import HistGradientBoostingRegressor as SklearnHistGradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier as SklearnRandomForestClassifier
from sklearn.ensemble import RandomForestRegressor as SklearnRandomForestRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.tree import DecisionTreeClassifier as SklearnDecisionTreeClassifier
from sklearn.tree import DecisionTreeRegressor as SklearnDecisionTreeRegressor
from threadpoolctl import threadpool_limits

from earthcast.classification_data import (
    DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    DEFAULT_CLASSIFICATION_TRAIN_PATH,
    DEFAULT_CLASSIFICATION_VAL_PATH,
    validate_classification_paths_before_read,
)
from earthcast.classification_experiments import (
    _select_best_threshold_on_dev,
    _stratified_subsample_indices,
    _validate_classification_frames,
)
from earthcast.classification_metrics import (
    average_precision_score,
    calibration_curve_bins,
    confusion_matrix_array,
    evaluate_classification,
    precision_recall_curve_points,
    roc_curve_points,
)
from earthcast.ensemble_analysis import (
    build_task07_feature_groups,
    compute_grouped_permutation_importance,
    compute_permutation_importance,
    compute_shap_summary,
    extract_walk_forward_fold_indices,
    paired_block_bootstrap,
)
from earthcast.ensemble_visualization import generate_ensemble_figures
from earthcast.experiments import (
    DEFAULT_SPLIT_MANIFEST_PATH,
    TRUSTED_REGRESSION_FINGERPRINTS,
    load_feature_manifest,
    load_split_manifest,
    validate_input_paths_before_read,
    validate_split_frames,
)
from earthcast.experiments import DEFAULT_TRAIN_PATH as DEFAULT_REG_TRAIN_PATH
from earthcast.experiments import DEFAULT_VAL_PATH as DEFAULT_REG_VAL_PATH
from earthcast.metrics import evaluate_predictions, r2_score, root_mean_squared_error
from earthcast.models import (
    BaggingClassifier,
    BaggingRegressor,
    BinaryAdaBoostClassifier,
    CalendarProbabilityBaseline,
    ClimatologyModel,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistoricalPrevalenceBaseline,
    KMeans,
    LinearSVM,
    LogisticRegression,
    NumPyLinearRegression,
    NumPyPCA,
    PersistenceModel,
    PrecipitationPersistenceBaseline,
    RandomForestClassifier,
    RandomForestRegressor,
    RidgeRegression,
)
from earthcast.optimization.adam import Adam
from earthcast.preprocessing import Standardizer
from earthcast.unsupervised_experiments import (
    CALENDAR_FEATURES,
    classify_regime_transitions,
)

LOGGER = logging.getLogger(__name__)

DEFAULT_FEATURE_MANIFEST = Path("reports/features/feature-manifest.json")
DEFAULT_REPORTS_DIR = Path("reports/modeling/task07")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/modeling/task07")
TASK06_KMEANS_ARTIFACT = Path("artifacts/modeling/task06/kmeans_weather_regimes.json")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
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
    path.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _git_provenance() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], text=True)
        dirty_tracked = [
            line[3:] for line in status.splitlines() if line and not line.startswith("??")
        ]
        diff_hash = (
            hashlib.sha256(
                subprocess.check_output(["git", "diff", "HEAD"]).strip()
            ).hexdigest()
            if dirty_tracked
            else None
        )
        return {
            "git_commit": commit,
            "git_tracked_tree_clean": len(dirty_tracked) == 0,
            "git_tracked_dirty_files": dirty_tracked,
            "git_diff_sha256": diff_hash,
        }
    except Exception:
        return {
            "git_commit": "unknown",
            "git_tracked_tree_clean": False,
            "git_tracked_dirty_files": [],
            "git_diff_sha256": None,
        }


def _save_sk_or_external(model: Any, path: Path, *, metadata: dict[str, Any] | None = None) -> int:
    """Persist reference library models in trusted native/joblib format with optional metadata sidecar."""
    import joblib

    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "save_model"):
        # XGBoost / CatBoost native format
        model.save_model(str(path))
    elif hasattr(model, "booster_") and hasattr(model.booster_, "save_model"):
        # LightGBM native text model
        model.booster_.save_model(str(path))
    else:
        joblib.dump(model, path, compress=3)
    if metadata is not None:
        meta_path = Path(f"{path}.meta.json")
        _write_json(meta_path, metadata)
    return int(path.stat().st_size)


def verify_selected_model_serialization(
    *,
    reg_val_path: Path = DEFAULT_REG_VAL_PATH,
    reg_train_path: Path = DEFAULT_REG_TRAIN_PATH,
    reg_split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
    cls_val_path: Path = DEFAULT_CLASSIFICATION_VAL_PATH,
    cls_train_path: Path = DEFAULT_CLASSIFICATION_TRAIN_PATH,
    cls_split_manifest_path: Path = DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    feature_manifest_path: Path = DEFAULT_FEATURE_MANIFEST,
    frozen_manifest_path: Path = DEFAULT_REPORTS_DIR / "frozen-selection-manifest.json",
    reg_artifact_path: Path = DEFAULT_ARTIFACTS_DIR / "selected_temperature_model.cbm",
    cls_artifact_path: Path = DEFAULT_ARTIFACTS_DIR / "selected_precipitation_model.txt",
    require_canonical_paths: bool = True,
) -> dict[str, Any]:
    """Verify native CatBoost (.cbm) and LightGBM (.txt) selected artifacts on guarded 2023 data."""
    import lightgbm as lgb
    from catboost import CatBoostRegressor

    reg_manifest = load_split_manifest(reg_split_manifest_path) if reg_split_manifest_path.exists() else None
    use_default_reg = (reg_train_path == DEFAULT_REG_TRAIN_PATH) and (reg_val_path == DEFAULT_REG_VAL_PATH)
    _, reg_va_res = validate_input_paths_before_read(
        reg_train_path,
        reg_val_path,
        split_manifest=reg_manifest,
        expected_train_sha256=TRUSTED_REGRESSION_FINGERPRINTS["train"] if use_default_reg else None,
        expected_val_sha256=TRUSTED_REGRESSION_FINGERPRINTS["validation"] if use_default_reg else None,
        require_canonical_paths=require_canonical_paths,
    )
    cls_manifest = (
        json.loads(cls_split_manifest_path.read_text(encoding="utf-8"))
        if cls_split_manifest_path.exists()
        else None
    )
    cls_exp_tr_sha = cls_manifest.get("output_files", {}).get("train", {}).get("sha256") if cls_manifest else None
    cls_exp_va_sha = cls_manifest.get("output_files", {}).get("validation", {}).get("sha256") if cls_manifest else None
    _, cls_va_res = validate_classification_paths_before_read(
        cls_train_path,
        cls_val_path,
        split_manifest=cls_manifest,
        expected_train_sha256=cls_exp_tr_sha,
        expected_val_sha256=cls_exp_va_sha,
        require_canonical_paths=require_canonical_paths,
    )

    frozen = json.loads(frozen_manifest_path.read_text(encoding="utf-8"))
    feature_ordering = list(frozen["feature_ordering"])
    manifest_feats = [item["feature_name"] for item in load_feature_manifest(feature_manifest_path)["features"]]
    if feature_ordering != manifest_feats:
        raise ValueError("Frozen manifest feature_ordering does not match feature-manifest.json.")

    reg_va_df = pd.read_parquet(reg_va_res)
    cls_va_df = pd.read_parquet(cls_va_res)
    for name, df in (("reg_val", reg_va_df), ("cls_val", cls_va_df)):
        years = pd.to_datetime(df["forecast_origin"], utc=True).dt.year
        if (years == 2025).any():
            raise ValueError(f"{name} contains forbidden 2025 observations.")

    r_orig = pd.to_datetime(reg_va_df["forecast_origin"], utc=True)
    r_targ = pd.to_datetime(reg_va_df["target_timestamp"], utc=True)
    reg_2023 = reg_va_df.loc[(r_orig.dt.year == 2023) & (r_targ.dt.year == 2023)].reset_index(drop=True)

    c_orig = pd.to_datetime(cls_va_df["forecast_origin"], utc=True)
    c_targ = pd.to_datetime(cls_va_df["target_timestamp"], utc=True)
    cls_2023 = cls_va_df.loc[(c_orig.dt.year == 2023) & (c_targ.dt.year == 2023)].reset_index(drop=True)

    X_reg_23 = reg_2023[feature_ordering].to_numpy(dtype=np.float64)
    y_reg_23 = reg_2023["target_temperature_24h"].to_numpy(dtype=np.float64)
    X_cls_23 = cls_2023[feature_ordering].to_numpy(dtype=np.float64)
    y_cls_23 = cls_2023["target_rain_24h"].to_numpy(dtype=np.int64)

    # 1. Verify native CatBoost .cbm artifact
    cb_loaded = CatBoostRegressor()
    cb_loaded.load_model(str(reg_artifact_path))
    cb_n_features = len(cb_loaded.feature_names_ or [])
    if cb_n_features != len(feature_ordering):
        raise ValueError(f"CatBoost artifact feature count ({cb_n_features}) != {len(feature_ordering)}.")
    reg_pred_23 = np.asarray(cb_loaded.predict(X_reg_23), dtype=np.float64)
    reg_rmse_23 = root_mean_squared_error(y_reg_23, reg_pred_23)
    expected_reg_rmse_23 = float(frozen["selected_temperature_model"]["selection_metric_value"])
    reg_rmse_diff = abs(reg_rmse_23 - expected_reg_rmse_23)

    # 2. Verify native LightGBM .txt Booster artifact
    lgb_booster = lgb.Booster(model_file=str(cls_artifact_path))
    lgb_n_features = int(lgb_booster.num_feature())
    if lgb_n_features != len(feature_ordering):
        raise ValueError(f"LightGBM artifact feature count ({lgb_n_features}) != {len(feature_ordering)}.")
    cls_prob_23 = np.asarray(lgb_booster.predict(X_cls_23), dtype=np.float64)
    if np.any(cls_prob_23 < 0.0) or np.any(cls_prob_23 > 1.0) or not np.isfinite(cls_prob_23).all():
        raise ValueError("Reloaded LightGBM Booster predict() did not return valid probabilities in [0, 1].")
    cls_ap_23 = average_precision_score(y_cls_23, cls_prob_23)
    expected_cls_ap_23 = float(frozen["selected_precipitation_model"]["selection_metric_value"])
    cls_ap_diff = abs(cls_ap_23 - expected_cls_ap_23)

    thr_23 = float(frozen["selected_precipitation_model"]["classification_threshold_2023"])
    platt_cfg = dict(frozen["selected_precipitation_model"]["calibration_platt_2023"])
    cls_bin_tuned = (cls_prob_23 >= thr_23).astype(np.int64)
    cls_bin_default = (cls_prob_23 >= 0.5).astype(np.int64)
    cls_platt_23 = _apply_platt(cls_prob_23, platt_cfg)
    ev_tuned_23 = evaluate_classification(y_cls_23, cls_bin_tuned, y_prob=cls_prob_23)
    ev_platt_23 = evaluate_classification(y_cls_23, (cls_platt_23 >= 0.5).astype(np.int64), y_prob=cls_platt_23)

    return {
        "verified_on_split": "dev_2023_only",
        "holdout_2025_accessed": False,
        "reg_samples_2023": int(len(reg_2023)),
        "cls_samples_2023": int(len(cls_2023)),
        "temperature_model": {
            "artifact_path": str(reg_artifact_path),
            "native_format": "catboost_cbm",
            "target_definition": "target_temperature_24h",
            "feature_count": cb_n_features,
            "feature_ordering_matches_manifest": True,
            "native_feature_names_sample": list(cb_loaded.feature_names_ or [])[:3],
            "tree_count": int(cb_loaded.tree_count_),
            "reloaded_dev_2023_rmse": float(reg_rmse_23),
            "manifest_dev_2023_rmse": expected_reg_rmse_23,
            "abs_rmse_diff": float(reg_rmse_diff),
            "prediction_semantics": "continuous_celsius",
        },
        "precipitation_model": {
            "artifact_path": str(cls_artifact_path),
            "native_format": "lightgbm_text_booster",
            "target_definition": "target_rain_24h (>= 1.0 mm over (t, t+24h])",
            "feature_count": lgb_n_features,
            "feature_ordering_matches_manifest": True,
            "native_feature_names_sample": list(lgb_booster.feature_name())[:3],
            "tree_count": int(lgb_booster.num_trees()),
            "decision_threshold_2023": thr_23,
            "calibration_platt_2023": platt_cfg,
            "reloaded_dev_2023_ap": float(cls_ap_23),
            "manifest_dev_2023_ap": expected_cls_ap_23,
            "abs_ap_diff": float(cls_ap_diff),
            "dev_2023_tuned_f1": float(ev_tuned_23["f1"]),
            "dev_2023_positive_count_tuned": int(np.sum(cls_bin_tuned)),
            "dev_2023_positive_count_default_050": int(np.sum(cls_bin_default)),
            "dev_2023_platt_ece": float(ev_platt_23["ece"]),
            "prediction_semantics": "booster.predict returns P(y=1); binary class requires >= decision_threshold_2023",
        },
    }


def _chronological_subset_indices(n_total: int, max_samples: int) -> np.ndarray:
    if n_total <= max_samples:
        return np.arange(n_total, dtype=np.int64)
    return np.unique(np.linspace(0, n_total - 1, num=max_samples, dtype=np.int64))


def _fit_2023_platt_and_isotonic(
    dev_probs: np.ndarray,
    y_dev: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    """Chronologically validate on 2nd-half 2023, then fit final calibrators on full dev_2023."""
    from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression

    mid = len(y_dev) // 2
    p_clipped = np.clip(dev_probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clipped / (1.0 - p_clipped)).reshape(-1, 1)

    # Chronological internal split check (first half -> second half of 2023)
    platt_half = SklearnLogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(
        logits[:mid], y_dev[:mid]
    )
    iso_half = IsotonicRegression(out_of_bounds="clip").fit(p_clipped[:mid], y_dev[:mid])
    p_platt_half2 = platt_half.predict_proba(logits[mid:])[:, 1]
    p_iso_half2 = iso_half.predict(p_clipped[mid:])

    ev_raw_h2 = evaluate_classification(y_dev[mid:], (p_clipped[mid:] >= 0.5).astype(int), y_prob=p_clipped[mid:])
    ev_platt_h2 = evaluate_classification(y_dev[mid:], (p_platt_half2 >= 0.5).astype(int), y_prob=p_platt_half2)
    ev_iso_h2 = evaluate_classification(y_dev[mid:], (p_iso_half2 >= 0.5).astype(int), y_prob=p_iso_half2)

    # Final calibrators fitted strictly on full dev_2023
    platt_full = SklearnLogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(logits, y_dev)
    iso_full = IsotonicRegression(out_of_bounds="clip").fit(p_clipped, y_dev)

    platt_state = {
        "method": "platt_sigmoid",
        "coef": float(platt_full.coef_[0, 0]),
        "intercept": float(platt_full.intercept_[0]),
        "dev_h2_ece_before": ev_raw_h2["ece"],
        "dev_h2_ece_after": ev_platt_h2["ece"],
        "dev_h2_brier_before": ev_raw_h2["brier_score"],
        "dev_h2_brier_after": ev_platt_h2["brier_score"],
    }
    iso_state = {
        "method": "isotonic",
        "model_obj": iso_full,
        "dev_h2_ece_before": ev_raw_h2["ece"],
        "dev_h2_ece_after": ev_iso_h2["ece"],
        "dev_h2_brier_before": ev_raw_h2["brier_score"],
        "dev_h2_brier_after": ev_iso_h2["brier_score"],
    }
    return (
        platt_state,
        iso_state,
        platt_full.predict_proba(logits)[:, 1],
        iso_full.predict(p_clipped),
    )


def _apply_platt(probs: np.ndarray, platt_state: dict[str, Any]) -> np.ndarray:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    z = platt_state["coef"] * logits + platt_state["intercept"]
    return np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))


def _tree_complexity_summary(model: Any) -> dict[str, Any]:
    """Extract n_trees, n_leaves, max_depth cleanly across custom and library models."""
    if hasattr(model, "nodes_"):
        return {
            "n_trees": 1,
            "n_leaves": int(model.n_leaves_),
            "n_nodes": int(model.n_nodes_),
            "max_depth": int(model.tree_depth_),
        }
    if hasattr(model, "estimators_") and isinstance(model.estimators_, list) and model.estimators_:
        ests = model.estimators_
        leaves = [getattr(e, "n_leaves_", 0) for e in ests]
        nodes = [getattr(e, "n_nodes_", 0) for e in ests]
        depths = [getattr(e, "tree_depth_", 0) for e in ests]
        return {
            "n_trees": int(len(ests)),
            "n_leaves": int(sum(leaves)),
            "n_nodes": int(sum(nodes)),
            "max_depth": int(max(depths)) if depths else 0,
        }
    if hasattr(model, "tree_"):
        return {
            "n_trees": 1,
            "n_leaves": int(model.get_n_leaves()),
            "n_nodes": int(model.tree_.node_count),
            "max_depth": int(model.get_depth()),
        }
    if hasattr(model, "estimators_") and hasattr(model.estimators_, "__len__"):
        # sklearn RF / ET / GBDT
        flat = np.ravel(model.estimators_).tolist()
        leaves = [e.get_n_leaves() if hasattr(e, "get_n_leaves") else 0 for e in flat]
        depths = [e.get_depth() if hasattr(e, "get_depth") else 0 for e in flat]
        return {
            "n_trees": int(len(flat)),
            "n_leaves": int(sum(leaves)) if any(leaves) else None,
            "n_nodes": int(sum(e.tree_.node_count for e in flat if hasattr(e, "tree_"))),
            "max_depth": int(max(depths)) if any(depths) else None,
        }
    if hasattr(model, "n_iter_"):
        return {
            "n_trees": int(model.n_iter_),
            "n_leaves": None,
            "n_nodes": None,
            "max_depth": getattr(model, "max_depth", None),
        }
    if hasattr(model, "best_iteration"):
        return {"n_trees": int(model.best_iteration + 1), "n_leaves": None, "n_nodes": None, "max_depth": None}
    if hasattr(model, "best_iteration_"):
        return {"n_trees": int(model.best_iteration_), "n_leaves": None, "n_nodes": None, "max_depth": None}
    if hasattr(model, "tree_count_"):
        return {"n_trees": int(model.tree_count_), "n_leaves": None, "n_nodes": None, "max_depth": None}
    return {"n_trees": 0, "n_leaves": None, "n_nodes": None, "max_depth": None}


def run_ensemble_experiments(
    *,
    reg_train_path: Path = DEFAULT_REG_TRAIN_PATH,
    reg_val_path: Path = DEFAULT_REG_VAL_PATH,
    reg_split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
    cls_train_path: Path = DEFAULT_CLASSIFICATION_TRAIN_PATH,
    cls_val_path: Path = DEFAULT_CLASSIFICATION_VAL_PATH,
    cls_split_manifest_path: Path = DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    feature_manifest_path: Path = DEFAULT_FEATURE_MANIFEST,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    quick: bool = False,
    require_canonical_paths: bool = True,
    seed: int = 42,
    n_jobs: int = 4,
) -> dict[str, Any]:
    """Execute complete Task 07 tree, ensemble, explainability, and uncertainty experiments."""
    t_pipeline_start = time.perf_counter()
    tracemalloc.start()
    n_jobs = max(1, int(n_jobs))

    # 1. Pre-read holdout & SHA-256 verification for BOTH regression and classification splits
    reg_manifest = load_split_manifest(reg_split_manifest_path) if reg_split_manifest_path.exists() else None
    use_default_reg = (reg_train_path == DEFAULT_REG_TRAIN_PATH) and (reg_val_path == DEFAULT_REG_VAL_PATH)
    reg_tr_res, reg_va_res = validate_input_paths_before_read(
        reg_train_path,
        reg_val_path,
        split_manifest=reg_manifest,
        expected_train_sha256=TRUSTED_REGRESSION_FINGERPRINTS["train"] if use_default_reg else None,
        expected_val_sha256=TRUSTED_REGRESSION_FINGERPRINTS["validation"] if use_default_reg else None,
        require_canonical_paths=require_canonical_paths,
    )

    cls_manifest = (
        json.loads(cls_split_manifest_path.read_text(encoding="utf-8"))
        if cls_split_manifest_path.exists()
        else None
    )
    cls_exp_tr_sha = cls_manifest.get("output_files", {}).get("train", {}).get("sha256") if cls_manifest else None
    cls_exp_va_sha = cls_manifest.get("output_files", {}).get("validation", {}).get("sha256") if cls_manifest else None
    cls_tr_res, cls_va_res = validate_classification_paths_before_read(
        cls_train_path,
        cls_val_path,
        split_manifest=cls_manifest,
        expected_train_sha256=cls_exp_tr_sha,
        expected_val_sha256=cls_exp_va_sha,
        require_canonical_paths=require_canonical_paths,
    )

    feature_manifest = load_feature_manifest(feature_manifest_path)
    feature_columns = [item["feature_name"] for item in feature_manifest["features"]]
    t7_groups = build_task07_feature_groups(feature_manifest)
    t7_group_map = {g.key: g for g in t7_groups}

    reg_tr_raw = pd.read_parquet(reg_tr_res)
    reg_va_raw = pd.read_parquet(reg_va_res)
    validate_split_frames(
        reg_tr_raw,
        reg_va_raw,
        horizon_hours=24,
        target_column="target_temperature_24h",
        allowlist=feature_columns,
        split_manifest=reg_manifest,
        forbidden_years=(2025,),
    )

    cls_tr_raw = pd.read_parquet(cls_tr_res)
    cls_va_raw = pd.read_parquet(cls_va_res)
    cls_tr_df, cls_dev_2023, cls_eval_2024 = _validate_classification_frames(
        cls_tr_raw,
        cls_va_raw,
        feature_columns,
        split_manifest=cls_manifest,
    )

    reg_va_orig = pd.to_datetime(reg_va_raw["forecast_origin"], utc=True)
    reg_va_targ = pd.to_datetime(reg_va_raw["target_timestamp"], utc=True)
    reg_dev_2023 = reg_va_raw.loc[
        (reg_va_orig.dt.year == 2023) & (reg_va_targ.dt.year == 2023)
    ].reset_index(drop=True)
    reg_eval_2024 = reg_va_raw.loc[
        (reg_va_orig.dt.year == 2024) & (reg_va_targ.dt.year == 2024)
    ].reset_index(drop=True)

    if not reg_tr_raw["forecast_origin"].equals(cls_tr_df["forecast_origin"]):
        raise ValueError("Train origin mismatch between regression and classification datasets.")
    if not reg_dev_2023["forecast_origin"].equals(cls_dev_2023["forecast_origin"]):
        raise ValueError("2023 dev origin mismatch between regression and classification datasets.")
    if not reg_eval_2024["forecast_origin"].equals(cls_eval_2024["forecast_origin"]):
        raise ValueError("2024 eval origin mismatch between regression and classification datasets.")

    train_df = reg_tr_raw.reset_index(drop=True)
    dev_df = reg_dev_2023
    eval_df = reg_eval_2024

    tr_origins = pd.DatetimeIndex(pd.to_datetime(train_df["forecast_origin"], utc=True))
    tr_targets = pd.DatetimeIndex(pd.to_datetime(train_df["target_timestamp"], utc=True))
    pd.DatetimeIndex(pd.to_datetime(dev_df["forecast_origin"], utc=True))
    eval_origins = pd.DatetimeIndex(pd.to_datetime(eval_df["forecast_origin"], utc=True))

    y_reg_tr = train_df["target_temperature_24h"].to_numpy(dtype=np.float64)
    y_reg_dev = dev_df["target_temperature_24h"].to_numpy(dtype=np.float64)
    y_reg_eval = eval_df["target_temperature_24h"].to_numpy(dtype=np.float64)

    y_cls_tr = cls_tr_df["target_rain_24h"].to_numpy(dtype=np.int64)
    y_cls_dev = cls_dev_2023["target_rain_24h"].to_numpy(dtype=np.int64)
    y_cls_eval = cls_eval_2024["target_rain_24h"].to_numpy(dtype=np.int64)

    temp_now_tr = train_df["temperature_2m"].to_numpy(dtype=np.float64)
    temp_now_dev = dev_df["temperature_2m"].to_numpy(dtype=np.float64)
    temp_now_eval = eval_df["temperature_2m"].to_numpy(dtype=np.float64)
    y_res_tr = y_reg_tr - temp_now_tr

    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 2. Construct representations A..F strictly fitted on 2015–2022 training data
    t_prep_start = time.perf_counter()
    d_cols = list(t7_group_map["D_full_140"].features)
    u4_cols = [c for c in d_cols if c not in CALENDAR_FEATURES]

    X_raw_tr: dict[str, np.ndarray] = {}
    X_raw_dev: dict[str, np.ndarray] = {}
    X_raw_eval: dict[str, np.ndarray] = {}
    for g in t7_groups:
        cols = list(g.features)
        X_raw_tr[g.key] = train_df[cols].to_numpy(dtype=np.float64)
        X_raw_dev[g.key] = dev_df[cols].to_numpy(dtype=np.float64)
        X_raw_eval[g.key] = eval_df[cols].to_numpy(dtype=np.float64)

    t_sc140 = time.perf_counter()
    sc_140 = Standardizer().fit(X_raw_tr["D_full_140"], feature_names=d_cols)
    X_140_tr_std = sc_140.transform(X_raw_tr["D_full_140"])
    X_140_dev_std = sc_140.transform(X_raw_dev["D_full_140"])
    X_140_eval_std = sc_140.transform(X_raw_eval["D_full_140"])
    sc_140_duration_sec = time.perf_counter() - t_sc140

    # Weather regime model (reproduce or verify Task 06 K=4 training-fitted model)
    sc_u4 = Standardizer().fit(train_df[u4_cols].to_numpy(dtype=np.float64), feature_names=u4_cols)
    X_u4_tr_std = sc_u4.transform(train_df[u4_cols].to_numpy(dtype=np.float64))
    X_u4_dev_std = sc_u4.transform(dev_df[u4_cols].to_numpy(dtype=np.float64))
    X_u4_eval_std = sc_u4.transform(eval_df[u4_cols].to_numpy(dtype=np.float64))

    if TASK06_KMEANS_ARTIFACT.exists() and not quick:
        regime_km = KMeans.load(TASK06_KMEANS_ARTIFACT)
        if list(regime_km.feature_names_in_ or ()) != u4_cols:
            raise ValueError("Task 06 KMeans artifact feature ordering mismatch.")
    else:
        regime_km = KMeans(n_clusters=4, init="k-means++", n_init=5 if quick else 10, max_iter=300, random_state=seed).fit(
            X_u4_tr_std, feature_names=u4_cols
        )

    reg_tr_lbl = regime_km.predict(X_u4_tr_std)
    reg_dev_lbl = regime_km.predict(X_u4_dev_std)
    reg_eval_lbl = regime_km.predict(X_u4_eval_std)
    reg_tr_dist = regime_km.transform(X_u4_tr_std)
    reg_dev_dist = regime_km.transform(X_u4_dev_std)
    reg_eval_dist = regime_km.transform(X_u4_eval_std)

    def _regime_names_from_train() -> dict[int, str]:
        from earthcast.unsupervised_experiments import _describe_regime

        gt = float(train_df["temperature_2m"].mean())
        grh = float(train_df["relative_humidity_2m"].mean())
        gcc = float(train_df["cloud_cover"].mean())
        gpr = float(train_df["precipitation"].mean())
        names: dict[int, str] = {}
        seen: dict[str, int] = {}
        for rid in range(regime_km.n_clusters):
            m = reg_tr_lbl == rid
            sub = train_df.loc[m]
            row = {
                "temp_mean_c": float(sub["temperature_2m"].mean()),
                "rh_mean_pct": float(sub["relative_humidity_2m"].mean()),
                "cloud_cover_mean_pct": float(sub["cloud_cover"].mean()),
                "precip_mean_mm_h": float(sub["precipitation"].mean()),
                "wind_speed_mean_kmh": float(sub["wind_speed_10m"].mean()),
                "shortwave_mean_wm2": float(sub["shortwave_radiation"].mean()),
            }
            base = _describe_regime(row, gt, grh, gcc, gpr)
            seen[base] = seen.get(base, 0) + 1
            names[rid] = base if seen[base] == 1 else f"{base} #{seen[base]}"
        return names

    regime_names = _regime_names_from_train()

    def _onehot(lbl: np.ndarray, k: int) -> np.ndarray:
        oh = np.zeros((len(lbl), k), dtype=np.float64)
        oh[np.arange(len(lbl)), lbl] = 1.0
        return oh

    e_cols = d_cols + [f"regime_onehot_{i}" for i in range(regime_km.n_clusters)] + [f"regime_dist_{i}" for i in range(regime_km.n_clusters)]
    X_raw_tr["E_full_plus_regimes"] = np.hstack([X_raw_tr["D_full_140"], _onehot(reg_tr_lbl, regime_km.n_clusters), reg_tr_dist])
    X_raw_dev["E_full_plus_regimes"] = np.hstack([X_raw_dev["D_full_140"], _onehot(reg_dev_lbl, regime_km.n_clusters), reg_dev_dist])
    X_raw_eval["E_full_plus_regimes"] = np.hstack([X_raw_eval["D_full_140"], _onehot(reg_eval_lbl, regime_km.n_clusters), reg_eval_dist])

    t_pca = time.perf_counter()
    pca_132 = NumPyPCA(n_components=min(132, len(X_140_tr_std), 140)).fit(X_140_tr_std, feature_names=d_cols)
    X_pca132_tr = pca_132.transform(X_140_tr_std)
    X_pca132_dev = pca_132.transform(X_140_dev_std)
    X_pca132_eval = pca_132.transform(X_140_eval_std)
    pca_duration_sec = time.perf_counter() - t_pca
    pca75_k = min(75, X_pca132_tr.shape[1])
    X_pca75_tr = X_pca132_tr[:, :pca75_k]
    X_pca75_dev = X_pca132_dev[:, :pca75_k]
    X_pca75_eval = X_pca132_eval[:, :pca75_k]
    preprocess_duration_sec = time.perf_counter() - t_prep_start

    _write_json(
        reports_dir / "feature-groups.json",
        {
            "groups": [
                {"key": g.key, "label": g.label, "description": g.description, "feature_count": len(g.features), "features": list(g.features)}
                for g in t7_groups
            ]
            + [
                {
                    "key": "E_full_plus_regimes",
                    "label": "E: Full 140F + non-ordinal weather regime indicators & distances",
                    "description": "140 raw features plus 4 training-fitted KMeans one-hot regime indicators and 4 centroid Euclidean distances.",
                    "feature_count": len(e_cols),
                    "features": e_cols,
                },
                {
                    "key": "F_pca",
                    "label": f"F: Train-fitted PCA projections (132F reg / {pca75_k}F cls)",
                    "description": "Controlled PCA comparison space fitted solely on standardized 2015–2022 training data.",
                    "feature_count": X_pca132_tr.shape[1],
                    "features": [f"PC{i + 1}" for i in range(X_pca132_tr.shape[1])],
                },
            ],
            "regime_names": {str(k): v for k, v in regime_names.items()},
        },
    )

    # Check optional external library availability cleanly
    ext_avail: dict[str, Any] = {}
    for lib in ("xgboost", "lightgbm", "catboost", "shap"):
        try:
            mod = __import__(lib)
            ext_avail[lib] = {"available": True, "version": str(getattr(mod, "__version__", "unknown"))}
        except Exception as exc:
            ext_avail[lib] = {"available": False, "blocker": f"{type(exc).__name__}: {exc}"}

    # Limit BLAS thread oversubscription during ensemble loops
    with threadpool_limits(limits=1, user_api="blas"):
        # 3. Walk-Forward Expanding Validation strictly inside 2015–2022
        wf_rows: list[dict[str, Any]] = []
        wf_years = [2021, 2022] if quick else [2019, 2020, 2021, 2022]
        for ev_year in wf_years:
            tr_idx, ev_idx = extract_walk_forward_fold_indices(tr_origins, tr_targets, ev_year)
            if len(tr_idx) == 0 or len(ev_idx) == 0:
                continue
            X_wf_tr = X_raw_tr["D_full_140"][tr_idx]
            X_wf_ev = X_raw_tr["D_full_140"][ev_idx]
            yr_tr, yr_ev = y_reg_tr[tr_idx], y_reg_tr[ev_idx]
            yc_tr, yc_ev = y_cls_tr[tr_idx], y_cls_tr[ev_idx]
            sc_wf = Standardizer().fit(X_wf_tr)

            # Linear references per fold
            ridge_wf = RidgeRegression(alpha=0.01, solver="analytical").fit(sc_wf.transform(X_wf_tr), yr_tr)
            wf_rows.append(
                {
                    "task": "regression",
                    "eval_year": ev_year,
                    "train_samples": int(len(tr_idx)),
                    "eval_samples": int(len(ev_idx)),
                    "model_label": "Ridge (alpha=0.01, 140F)",
                    "primary_metric": root_mean_squared_error(yr_ev, ridge_wf.predict(sc_wf.transform(X_wf_ev))),
                }
            )
            lr_wf = LogisticRegression(l2_lambda=1e-4, optimizer=Adam(0.01), batch_size=512, max_epochs=8 if quick else 20, seed=seed).fit(
                sc_wf.transform(X_wf_tr), yc_tr
            )
            wf_rows.append(
                {
                    "task": "classification",
                    "eval_year": ev_year,
                    "train_samples": int(len(tr_idx)),
                    "eval_samples": int(len(ev_idx)),
                    "model_label": "LogisticRegression (140F)",
                    "primary_metric": average_precision_score(yc_ev, lr_wf.predict_proba(sc_wf.transform(X_wf_ev))),
                }
            )

            # Tree ensembles per fold
            hgb_r_wf = SklearnHistGradientBoostingRegressor(max_iter=80 if quick else 150, learning_rate=0.05, max_depth=6, min_samples_leaf=30, random_state=seed).fit(X_wf_tr, yr_tr)
            wf_rows.append(
                {
                    "task": "regression",
                    "eval_year": ev_year,
                    "train_samples": int(len(tr_idx)),
                    "eval_samples": int(len(ev_idx)),
                    "model_label": "HistGradientBoosting",
                    "primary_metric": root_mean_squared_error(yr_ev, hgb_r_wf.predict(X_wf_ev)),
                }
            )
            hgb_c_wf = SklearnHistGradientBoostingClassifier(max_iter=80 if quick else 150, learning_rate=0.05, max_depth=6, min_samples_leaf=30, random_state=seed).fit(X_wf_tr, yc_tr)
            wf_rows.append(
                {
                    "task": "classification",
                    "eval_year": ev_year,
                    "train_samples": int(len(tr_idx)),
                    "eval_samples": int(len(ev_idx)),
                    "model_label": "HistGradientBoosting",
                    "primary_metric": average_precision_score(yc_ev, hgb_c_wf.predict_proba(X_wf_ev)[:, 1]),
                }
            )

            rf_r_wf = SklearnRandomForestRegressor(n_estimators=25 if quick else 60, max_depth=12, min_samples_leaf=20, max_features="sqrt", n_jobs=n_jobs, random_state=seed).fit(X_wf_tr, yr_tr)
            wf_rows.append(
                {
                    "task": "regression",
                    "eval_year": ev_year,
                    "train_samples": int(len(tr_idx)),
                    "eval_samples": int(len(ev_idx)),
                    "model_label": "RandomForest (sklearn)",
                    "primary_metric": root_mean_squared_error(yr_ev, rf_r_wf.predict(X_wf_ev)),
                }
            )
            rf_c_wf = SklearnRandomForestClassifier(n_estimators=25 if quick else 60, max_depth=12, min_samples_leaf=20, max_features="sqrt", n_jobs=n_jobs, random_state=seed).fit(X_wf_tr, yc_tr)
            wf_rows.append(
                {
                    "task": "classification",
                    "eval_year": ev_year,
                    "train_samples": int(len(tr_idx)),
                    "eval_samples": int(len(ev_idx)),
                    "model_label": "RandomForest (sklearn)",
                    "primary_metric": average_precision_score(yc_ev, rf_c_wf.predict_proba(X_wf_ev)[:, 1]),
                }
            )

            if ext_avail["lightgbm"]["available"]:
                from lightgbm import LGBMClassifier, LGBMRegressor

                lgb_r_wf = LGBMRegressor(n_estimators=80 if quick else 200, learning_rate=0.05, num_leaves=31, min_child_samples=30, n_jobs=n_jobs, random_state=seed, verbose=-1).fit(X_wf_tr, yr_tr)
                wf_rows.append(
                    {
                        "task": "regression",
                        "eval_year": ev_year,
                        "train_samples": int(len(tr_idx)),
                        "eval_samples": int(len(ev_idx)),
                        "model_label": "LightGBM",
                        "primary_metric": root_mean_squared_error(yr_ev, lgb_r_wf.predict(X_wf_ev)),
                    }
                )
                lgb_c_wf = LGBMClassifier(n_estimators=80 if quick else 200, learning_rate=0.05, num_leaves=31, min_child_samples=30, n_jobs=n_jobs, random_state=seed, verbose=-1).fit(X_wf_tr, yc_tr)
                wf_rows.append(
                    {
                        "task": "classification",
                        "eval_year": ev_year,
                        "train_samples": int(len(tr_idx)),
                        "eval_samples": int(len(ev_idx)),
                        "model_label": "LightGBM",
                        "primary_metric": average_precision_score(yc_ev, lgb_c_wf.predict_proba(X_wf_ev)[:, 1]),
                    }
                )

        wf_df = pd.DataFrame(wf_rows)
        wf_df.to_csv(reports_dir / "walk-forward-results.csv", index=False)

        # 4. Custom Tree Complexity & Exact-vs-Histogram/Reference Comparisons (2023 Dev Only)
        sub_n_custom = min(len(train_df), 200 if quick else 10000)
        sub_idx_r = _chronological_subset_indices(len(train_df), sub_n_custom)
        sub_idx_c = _stratified_subsample_indices(y_cls_tr, sub_n_custom, seed=seed)
        X_sub_r, y_sub_r = X_raw_tr["D_full_140"][sub_idx_r], y_reg_tr[sub_idx_r]
        X_sub_c, y_sub_c = X_raw_tr["D_full_140"][sub_idx_c], y_cls_tr[sub_idx_c]

        tree_rows: list[dict[str, Any]] = []
        depth_grid = [2, 4, 8, None] if quick else [2, 4, 6, 8, 12, 16, None]
        for d in depth_grid:
            dt_r = DecisionTreeRegressor(max_depth=d, min_samples_leaf=20, max_bins=64, random_state=seed).fit(
                X_sub_r, y_sub_r, feature_names=d_cols
            )
            t0_inf = time.perf_counter()
            p_dev_r = dt_r.predict(X_raw_dev["D_full_140"])
            inf_sec = time.perf_counter() - t0_inf
            sz_b = len(json.dumps(dt_r.to_state()).encode("utf-8"))
            tree_rows.append(
                {
                    "experiment": "depth_sweep",
                    "task": "regression",
                    "max_depth": d,
                    "min_samples_leaf": 20,
                    "train_scope": f"subset_n={sub_n_custom}",
                    "train_metric": root_mean_squared_error(y_sub_r, dt_r.predict(X_sub_r)),
                    "dev_2023_metric": root_mean_squared_error(y_reg_dev, p_dev_r),
                    "tree_depth": dt_r.tree_depth_,
                    "n_leaves": dt_r.n_leaves_,
                    "fit_duration_sec": dt_r.fit_duration_sec_,
                    "infer_duration_sec": inf_sec,
                    "serialized_bytes": sz_b,
                }
            )

            dt_c = DecisionTreeClassifier(criterion="gini", max_depth=d, min_samples_leaf=20, max_bins=64, random_state=seed).fit(
                X_sub_c, y_sub_c, feature_names=d_cols
            )
            t0_inf = time.perf_counter()
            p_dev_c = dt_c.predict_proba(X_raw_dev["D_full_140"])[:, 1]
            inf_sec_c = time.perf_counter() - t0_inf
            sz_bc = len(json.dumps(dt_c.to_state()).encode("utf-8"))
            tree_rows.append(
                {
                    "experiment": "depth_sweep",
                    "task": "classification",
                    "max_depth": d,
                    "min_samples_leaf": 20,
                    "train_scope": f"subset_n={sub_n_custom}",
                    "train_metric": average_precision_score(y_sub_c, dt_c.predict_proba(X_sub_c)[:, 1]),
                    "dev_2023_metric": average_precision_score(y_cls_dev, p_dev_c),
                    "tree_depth": dt_c.tree_depth_,
                    "n_leaves": dt_c.n_leaves_,
                    "fit_duration_sec": dt_c.fit_duration_sec_,
                    "infer_duration_sec": inf_sec_c,
                    "serialized_bytes": sz_bc,
                }
            )

        leaf_grid = [1, 5, 20, 100] if not quick else [1, 20, 50]
        for ml in leaf_grid:
            dt_r = DecisionTreeRegressor(max_depth=12, min_samples_leaf=ml, max_bins=64, random_state=seed).fit(X_sub_r, y_sub_r)
            t0_inf = time.perf_counter()
            p_leaf_r = dt_r.predict(X_raw_dev["D_full_140"])
            inf_leaf_r = time.perf_counter() - t0_inf
            tree_rows.append(
                {
                    "experiment": "leaf_sweep",
                    "task": "regression",
                    "max_depth": 12,
                    "min_samples_leaf": ml,
                    "train_scope": f"subset_n={sub_n_custom}",
                    "train_metric": root_mean_squared_error(y_sub_r, dt_r.predict(X_sub_r)),
                    "dev_2023_metric": root_mean_squared_error(y_reg_dev, p_leaf_r),
                    "tree_depth": dt_r.tree_depth_,
                    "n_leaves": dt_r.n_leaves_,
                    "fit_duration_sec": dt_r.fit_duration_sec_,
                    "infer_duration_sec": inf_leaf_r,
                    "serialized_bytes": len(json.dumps(dt_r.to_state()).encode("utf-8")),
                }
            )
            dt_c = DecisionTreeClassifier(max_depth=12, min_samples_leaf=ml, max_bins=64, random_state=seed).fit(X_sub_c, y_sub_c)
            t0_inf = time.perf_counter()
            p_leaf_c = dt_c.predict_proba(X_raw_dev["D_full_140"])[:, 1]
            inf_leaf_c = time.perf_counter() - t0_inf
            tree_rows.append(
                {
                    "experiment": "leaf_sweep",
                    "task": "classification",
                    "max_depth": 12,
                    "min_samples_leaf": ml,
                    "train_scope": f"subset_n={sub_n_custom}",
                    "train_metric": average_precision_score(y_sub_c, dt_c.predict_proba(X_sub_c)[:, 1]),
                    "dev_2023_metric": average_precision_score(y_cls_dev, p_leaf_c),
                    "tree_depth": dt_c.tree_depth_,
                    "n_leaves": dt_c.n_leaves_,
                    "fit_duration_sec": dt_c.fit_duration_sec_,
                    "infer_duration_sec": inf_leaf_c,
                    "serialized_bytes": len(json.dumps(dt_c.to_state()).encode("utf-8")),
                }
            )

        # Reference sklearn pruning (ccp_alpha) experiment explicitly labeled as sklearn
        for ccp in ([0.0, 0.05] if quick else [0.0, 0.005, 0.02, 0.05, 0.15]):
            t0_fit = time.perf_counter()
            sk_pr = SklearnDecisionTreeRegressor(max_depth=16, min_samples_leaf=10, ccp_alpha=ccp, random_state=seed).fit(X_raw_tr["D_full_140"], y_reg_tr)
            fit_ccp_s = time.perf_counter() - t0_fit
            t0_inf = time.perf_counter()
            p_ccp_dev = sk_pr.predict(X_raw_dev["D_full_140"])
            inf_ccp_s = time.perf_counter() - t0_inf
            tree_rows.append(
                {
                    "experiment": f"sklearn_ccp_alpha_{ccp}",
                    "task": "regression",
                    "max_depth": 16,
                    "min_samples_leaf": 10,
                    "train_scope": "full_train",
                    "train_metric": root_mean_squared_error(y_reg_tr, sk_pr.predict(X_raw_tr["D_full_140"])),
                    "dev_2023_metric": root_mean_squared_error(y_reg_dev, p_ccp_dev),
                    "tree_depth": int(sk_pr.get_depth()),
                    "n_leaves": int(sk_pr.get_n_leaves()),
                    "fit_duration_sec": fit_ccp_s,
                    "infer_duration_sec": inf_ccp_s,
                    "serialized_bytes": None,
                }
            )

        tree_df = pd.DataFrame(tree_rows)
        tree_df.to_csv(reports_dir / "tree-complexity-results.csv", index=False)

        # Full-train custom DecisionTreeRegressor (depth=8, min_samples_leaf=50, bin64) for structure figure & full benchmark
        custom_dt_full_r = DecisionTreeRegressor(max_depth=8, min_samples_leaf=50, max_bins=64, random_state=seed).fit(
            X_raw_tr["D_full_140"], y_reg_tr, feature_names=d_cols
        )
        custom_dt_full_c = DecisionTreeClassifier(criterion="gini", max_depth=8, min_samples_leaf=50, max_bins=64, random_state=seed).fit(
            X_raw_tr["D_full_140"], y_cls_tr, feature_names=d_cols
        )
        # Controlled custom exact vs max_bins=64 vs sklearn comparison on identical subset
        dt_exact_cmp = DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, max_bins=None, random_state=seed).fit(X_sub_r, y_sub_r, feature_names=d_cols)
        dt_bin_cmp = DecisionTreeRegressor(max_depth=6, min_samples_leaf=20, max_bins=64, random_state=seed).fit(X_sub_r, y_sub_r, feature_names=d_cols)
        sk_dt_cmp = SklearnDecisionTreeRegressor(max_depth=6, min_samples_leaf=20, random_state=seed).fit(X_sub_r, y_sub_r)
        dt_exact_cmp.save(artifacts_dir / "custom_decision_tree_reg_subset.json")
        reloaded_dt = DecisionTreeRegressor.load(artifacts_dir / "custom_decision_tree_reg_subset.json")
        dt_reload_diff = float(np.max(np.abs(reloaded_dt.predict(X_raw_dev["D_full_140"]) - dt_exact_cmp.predict(X_raw_dev["D_full_140"]))))

        dt_cls_exact = DecisionTreeClassifier(criterion="gini", max_depth=6, min_samples_leaf=20, max_bins=None, random_state=seed).fit(X_sub_c, y_sub_c)
        sk_dt_cls_cmp = SklearnDecisionTreeClassifier(criterion="gini", max_depth=6, min_samples_leaf=20, random_state=seed).fit(X_sub_c, y_sub_c)

        # 5. Custom Bagging, Random Forest, AdaBoost, Gradient Boosting (2023 Dev Curves)
        curve_rows: list[dict[str, Any]] = []
        oob_rows: list[dict[str, Any]] = []
        rf_sub_rows: list[dict[str, Any]] = []

        single_r = DecisionTreeRegressor(max_depth=10, min_samples_leaf=10, max_bins=64, random_state=seed).fit(X_sub_r, y_sub_r)
        single_r_dev = root_mean_squared_error(y_reg_dev, single_r.predict(X_raw_dev["D_full_140"]))
        single_c = DecisionTreeClassifier(max_depth=10, min_samples_leaf=10, max_bins=64, random_state=seed).fit(X_sub_c, y_sub_c)
        single_c_dev = average_precision_score(y_cls_dev, single_c.predict_proba(X_raw_dev["D_full_140"])[:, 1])

        n_est_curve = [5, 10] if quick else [5, 10, 25, 50]
        last_bag_r, last_bag_c, last_rf_r, last_rf_c = None, None, None, None
        for m_est in n_est_curve:
            bag_r = BaggingRegressor(n_estimators=m_est, max_depth=10, min_samples_leaf=10, max_bins=64, random_state=seed).fit(X_sub_r, y_sub_r, feature_names=d_cols)
            last_bag_r = bag_r
            curve_rows.append(
                {
                    "family": "Bagging",
                    "task": "regression",
                    "n_estimators": m_est,
                    "single_tree_dev_metric": single_r_dev,
                    "dev_2023_metric": root_mean_squared_error(y_reg_dev, bag_r.predict(X_raw_dev["D_full_140"])),
                    "oob_metric": bag_r.oob_score_,
                    "fit_duration_sec": bag_r.fit_duration_sec_,
                }
            )
            bag_c = BaggingClassifier(n_estimators=m_est, max_depth=10, min_samples_leaf=10, max_bins=64, random_state=seed).fit(X_sub_c, y_sub_c, feature_names=d_cols)
            last_bag_c = bag_c
            curve_rows.append(
                {
                    "family": "Bagging",
                    "task": "classification",
                    "n_estimators": m_est,
                    "single_tree_dev_metric": single_c_dev,
                    "dev_2023_metric": average_precision_score(y_cls_dev, bag_c.predict_proba(X_raw_dev["D_full_140"])[:, 1]),
                    "oob_metric": bag_c.oob_score_,
                    "fit_duration_sec": bag_c.fit_duration_sec_,
                }
            )

            rf_r = RandomForestRegressor(n_estimators=m_est, max_depth=10, min_samples_leaf=10, max_features="sqrt", max_bins=64, random_state=seed).fit(X_sub_r, y_sub_r, feature_names=d_cols)
            last_rf_r = rf_r
            p_rf_r_dev = rf_r.predict(X_raw_dev["D_full_140"])
            curve_rows.append(
                {
                    "family": "RandomForest",
                    "task": "regression",
                    "n_estimators": m_est,
                    "single_tree_dev_metric": single_r_dev,
                    "dev_2023_metric": root_mean_squared_error(y_reg_dev, p_rf_r_dev),
                    "oob_metric": rf_r.oob_score_,
                    "fit_duration_sec": rf_r.fit_duration_sec_,
                }
            )
            oob_rows.append(
                {
                    "task": "regression",
                    "n_estimators": m_est,
                    "oob_metric": rf_r.oob_score_,
                    "dev_r2_or_acc": r2_score(y_reg_dev, p_rf_r_dev),
                }
            )

            rf_c = RandomForestClassifier(n_estimators=m_est, max_depth=10, min_samples_leaf=10, max_features="sqrt", max_bins=64, random_state=seed).fit(X_sub_c, y_sub_c, feature_names=d_cols)
            last_rf_c = rf_c
            p_rf_c_dev = rf_c.predict_proba(X_raw_dev["D_full_140"])[:, 1]
            curve_rows.append(
                {
                    "family": "RandomForest",
                    "task": "classification",
                    "n_estimators": m_est,
                    "single_tree_dev_metric": single_c_dev,
                    "dev_2023_metric": average_precision_score(y_cls_dev, p_rf_c_dev),
                    "oob_metric": rf_c.oob_score_,
                    "fit_duration_sec": rf_c.fit_duration_sec_,
                }
            )
            oob_rows.append(
                {
                    "task": "classification",
                    "n_estimators": m_est,
                    "oob_metric": rf_c.oob_score_,
                    "dev_r2_or_acc": float(np.mean((p_rf_c_dev >= 0.5).astype(int) == y_cls_dev)),
                }
            )

        # Feature subsampling effect on tree correlation
        mf_grid: list[Any] = ["sqrt", 1.0] if quick else ["sqrt", 0.33, 0.5, 1.0]
        for mf in mf_grid:
            rf_corr = RandomForestRegressor(n_estimators=10 if quick else 20, max_depth=10, min_samples_leaf=10, max_features=mf, max_bins=64, random_state=seed).fit(X_sub_r, y_sub_r)
            rf_sub_rows.append(
                {
                    "max_features_label": str(mf),
                    "tree_corr": rf_corr.compute_tree_prediction_correlation(X_raw_dev["D_full_140"][:500]),
                    "dev_metric_norm": root_mean_squared_error(y_reg_dev, rf_corr.predict(X_raw_dev["D_full_140"])),
                }
            )

        assert last_bag_r is not None and last_bag_c is not None and last_rf_r is not None and last_rf_c is not None
        last_rf_r.save(artifacts_dir / "custom_rf_reg_subset.json")
        rf_reload_diff = float(np.max(np.abs(RandomForestRegressor.load(artifacts_dir / "custom_rf_reg_subset.json").predict(X_raw_dev["D_full_140"]) - last_rf_r.predict(X_raw_dev["D_full_140"]))))

        # Custom RF vs sklearn RF on identical subset
        sk_rf_r_sub = SklearnRandomForestRegressor(n_estimators=last_rf_r.n_estimators, max_depth=10, min_samples_leaf=10, max_features="sqrt", n_jobs=n_jobs, random_state=seed).fit(X_sub_r, y_sub_r)
        sk_rf_c_sub = SklearnRandomForestClassifier(n_estimators=last_rf_c.n_estimators, max_depth=10, min_samples_leaf=10, max_features="sqrt", n_jobs=n_jobs, random_state=seed).fit(X_sub_c, y_sub_c)

        # Custom Binary AdaBoost + sklearn AdaBoostRegressor library reference
        ada_n_est = 15 if quick else 40
        ada_cls = BinaryAdaBoostClassifier(n_estimators=ada_n_est, learning_rate=0.5, max_depth=1, max_bins=64, random_state=seed).fit(
            X_sub_c, y_sub_c, feature_names=d_cols
        )
        ada_stages = ada_cls.staged_decision_function(X_raw_dev["D_full_140"])
        ada_rows = []
        for idx_s, sc_s in enumerate(ada_stages):
            if idx_s >= len(ada_cls.training_error_history_):
                break
            ada_rows.append(
                {
                    "stage": idx_s + 1,
                    "train_error": ada_cls.training_error_history_[idx_s],
                    "weak_learner_weighted_error": float(ada_cls.estimator_errors_[idx_s]),
                    "dev_2023_ap": average_precision_score(y_cls_dev, sc_s),
                }
            )
        ada_df = pd.DataFrame(ada_rows)
        sk_ada_reg = SklearnAdaBoostRegressor(n_estimators=ada_n_est, learning_rate=0.5, random_state=seed).fit(X_sub_r, y_sub_r)

        # Custom Gradient Boosting (with 2023 early stopping) + sklearn reference comparison
        gb_n_est = 20 if quick else 80
        custom_gbr = GradientBoostingRegressor(
            n_estimators=gb_n_est, learning_rate=0.1, max_depth=3, min_samples_leaf=20, subsample=0.8, max_bins=64, early_stopping_rounds=10, random_state=seed
        ).fit(X_sub_r, y_sub_r, X_dev=X_raw_dev["D_full_140"], y_dev=y_reg_dev, feature_names=d_cols)
        custom_gbr.save(artifacts_dir / "custom_gbr_subset.json")
        gbr_reload_diff = float(np.max(np.abs(GradientBoostingRegressor.load(artifacts_dir / "custom_gbr_subset.json").predict(X_raw_dev["D_full_140"]) - custom_gbr.predict(X_raw_dev["D_full_140"]))))

        custom_gbc = GradientBoostingClassifier(
            n_estimators=gb_n_est, learning_rate=0.1, max_depth=3, min_samples_leaf=20, subsample=0.8, max_bins=64, leaf_update="newton", early_stopping_rounds=10, random_state=seed
        ).fit(X_sub_c, y_sub_c, X_dev=X_raw_dev["D_full_140"], y_dev=y_cls_dev, feature_names=d_cols)
        custom_gbc.save(artifacts_dir / "custom_gbc_subset.json")

        sk_gbr_sub = SklearnGradientBoostingRegressor(n_estimators=custom_gbr.best_iteration_, learning_rate=0.1, max_depth=3, min_samples_leaf=20, subsample=0.8, random_state=seed).fit(X_sub_r, y_sub_r)
        sk_gbc_sub = SklearnGradientBoostingClassifier(n_estimators=custom_gbc.best_iteration_, learning_rate=0.1, max_depth=3, min_samples_leaf=20, subsample=0.8, random_state=seed).fit(X_sub_c, y_sub_c)

        pd.DataFrame(curve_rows).to_csv(reports_dir / "ensemble-learning-curves.csv", index=False)

        ref_cmp = {
            "decision_tree_regressor_subset": {
                "subset_n": int(sub_n_custom),
                "custom_exact_dev_rmse": root_mean_squared_error(y_reg_dev, dt_exact_cmp.predict(X_raw_dev["D_full_140"])),
                "custom_bin64_dev_rmse": root_mean_squared_error(y_reg_dev, dt_bin_cmp.predict(X_raw_dev["D_full_140"])),
                "sklearn_exact_dev_rmse": root_mean_squared_error(y_reg_dev, sk_dt_cmp.predict(X_raw_dev["D_full_140"])),
                "save_load_max_abs_diff": dt_reload_diff,
            },
            "decision_tree_classifier_subset": {
                "subset_n": int(sub_n_custom),
                "custom_exact_dev_ap": average_precision_score(y_cls_dev, dt_cls_exact.predict_proba(X_raw_dev["D_full_140"])[:, 1]),
                "sklearn_exact_dev_ap": average_precision_score(y_cls_dev, sk_dt_cls_cmp.predict_proba(X_raw_dev["D_full_140"])[:, 1]),
            },
            "random_forest_subset": {
                "subset_n": int(sub_n_custom),
                "n_estimators": int(last_rf_r.n_estimators),
                "custom_reg_dev_rmse": root_mean_squared_error(y_reg_dev, last_rf_r.predict(X_raw_dev["D_full_140"])),
                "sklearn_reg_dev_rmse": root_mean_squared_error(y_reg_dev, sk_rf_r_sub.predict(X_raw_dev["D_full_140"])),
                "custom_cls_dev_ap": average_precision_score(y_cls_dev, last_rf_c.predict_proba(X_raw_dev["D_full_140"])[:, 1]),
                "sklearn_cls_dev_ap": average_precision_score(y_cls_dev, sk_rf_c_sub.predict_proba(X_raw_dev["D_full_140"])[:, 1]),
                "save_load_max_abs_diff": rf_reload_diff,
            },
            "gradient_boosting_subset": {
                "subset_n": int(sub_n_custom),
                "custom_reg_best_iter": int(custom_gbr.best_iteration_),
                "custom_reg_dev_rmse": root_mean_squared_error(y_reg_dev, custom_gbr.predict(X_raw_dev["D_full_140"])),
                "sklearn_reg_dev_rmse": root_mean_squared_error(y_reg_dev, sk_gbr_sub.predict(X_raw_dev["D_full_140"])),
                "custom_cls_best_iter": int(custom_gbc.best_iteration_),
                "custom_cls_dev_ap": average_precision_score(y_cls_dev, custom_gbc.predict_proba(X_raw_dev["D_full_140"])),
                "sklearn_cls_dev_ap": average_precision_score(y_cls_dev, sk_gbc_sub.predict_proba(X_raw_dev["D_full_140"])[:, 1]),
                "save_load_max_abs_diff": gbr_reload_diff,
            },
            "adaboost_subset": {
                "subset_n": int(sub_n_custom),
                "binary_cls_dev_ap": average_precision_score(y_cls_dev, ada_cls.decision_function(X_raw_dev["D_full_140"])),
                "sklearn_reg_ref_dev_rmse": root_mean_squared_error(y_reg_dev, sk_ada_reg.predict(X_raw_dev["D_full_140"])),
            },
        }
        _write_json(reports_dir / "custom-reference-comparison.json", ref_cmp)

        # 6. Full-Data Hyperparameter Search (Strictly 2015–2022 Train -> dev_2023 Selection)
        search_rows: list[dict[str, Any]] = []
        reg_candidates: dict[str, dict[str, Any]] = {}
        cls_candidates: dict[str, dict[str, Any]] = {}

        def _record_reg_search(family: str, cfg_id: str, params: dict[str, Any], model: Any, dev_pred: np.ndarray, fit_s: float, best_iter: int | None = None, rep_key: str = "D_full_140") -> None:
            rmse_23 = root_mean_squared_error(y_reg_dev, dev_pred)
            search_rows.append(
                {
                    "task": "regression",
                    "model_family": family,
                    "config_id": cfg_id,
                    "representation": rep_key,
                    "hyperparams_json": json.dumps(params, sort_keys=True),
                    "dev_2023_metric": rmse_23,
                    "selected_boosting_iter": best_iter,
                    "fit_duration_sec": fit_s,
                    "status": "completed",
                }
            )
            cur = reg_candidates.get(family)
            if cur is None or rmse_23 < cur["dev_2023_metric"]:
                reg_candidates[family] = {
                    "family": family,
                    "config_id": cfg_id,
                    "params": params,
                    "model": model,
                    "dev_2023_metric": rmse_23,
                    "dev_pred": dev_pred,
                    "fit_duration_sec": fit_s,
                    "best_iteration": best_iter,
                    "representation": rep_key,
                }

        def _record_cls_search(family: str, cfg_id: str, params: dict[str, Any], model: Any, dev_prob: np.ndarray, fit_s: float, best_iter: int | None = None, rep_key: str = "D_full_140") -> None:
            ap_23 = average_precision_score(y_cls_dev, dev_prob)
            search_rows.append(
                {
                    "task": "classification",
                    "model_family": family,
                    "config_id": cfg_id,
                    "representation": rep_key,
                    "hyperparams_json": json.dumps(params, sort_keys=True),
                    "dev_2023_metric": ap_23,
                    "selected_boosting_iter": best_iter,
                    "fit_duration_sec": fit_s,
                    "status": "completed",
                }
            )
            cur = cls_candidates.get(family)
            if cur is None or ap_23 > cur["dev_2023_metric"]:
                cls_candidates[family] = {
                    "family": family,
                    "config_id": cfg_id,
                    "params": params,
                    "model": model,
                    "dev_2023_metric": ap_23,
                    "dev_prob": dev_prob,
                    "fit_duration_sec": fit_s,
                    "best_iteration": best_iter,
                    "representation": rep_key,
                }

        X_tr_140 = X_raw_tr["D_full_140"]
        X_dv_140 = X_raw_dev["D_full_140"]
        X_ev_140 = X_raw_eval["D_full_140"]

        # 6A. Sklearn RandomForest & ExtraTrees
        rf_grid = (
            [{"n_estimators": 25, "max_depth": 10, "min_samples_leaf": 20, "max_features": "sqrt"}]
            if quick
            else [
                {"n_estimators": 80, "max_depth": 10, "min_samples_leaf": 20, "max_features": "sqrt"},
                {"n_estimators": 80, "max_depth": 14, "min_samples_leaf": 10, "max_features": "sqrt"},
                {"n_estimators": 100, "max_depth": 14, "min_samples_leaf": 20, "max_features": 0.33},
                {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 5, "max_features": "sqrt"},
                {"n_estimators": 80, "max_depth": 12, "min_samples_leaf": 40, "max_features": 0.5},
                {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 10, "max_features": "sqrt", "max_samples": 0.7},
            ]
        )
        for i, p in enumerate(rf_grid):
            t0 = time.perf_counter()
            m_r = SklearnRandomForestRegressor(n_jobs=n_jobs, random_state=seed, **p).fit(X_tr_140, y_reg_tr)
            _record_reg_search("RandomForest (sklearn)", f"rf_reg_{i}", p, m_r, m_r.predict(X_dv_140), time.perf_counter() - t0)

            for cw_idx, cw in enumerate((None,) if quick else (None, "balanced")):
                p_c = {**p, "class_weight": cw}
                t0 = time.perf_counter()
                m_c = SklearnRandomForestClassifier(n_jobs=n_jobs, random_state=seed, **p_c).fit(X_tr_140, y_cls_tr)
                _record_cls_search("RandomForest (sklearn)", f"rf_cls_{i}_{cw_idx}", p_c, m_c, m_c.predict_proba(X_dv_140)[:, 1], time.perf_counter() - t0)

        et_grid = (
            [{"n_estimators": 25, "max_depth": 12, "min_samples_leaf": 20, "max_features": "sqrt"}]
            if quick
            else [
                {"n_estimators": 100, "max_depth": 12, "min_samples_leaf": 10, "max_features": "sqrt"},
                {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 5, "max_features": "sqrt"},
                {"n_estimators": 100, "max_depth": 16, "min_samples_leaf": 20, "max_features": 0.5},
                {"n_estimators": 120, "max_depth": None, "min_samples_leaf": 10, "max_features": 0.33},
            ]
        )
        for i, p in enumerate(et_grid):
            t0 = time.perf_counter()
            m_r = SklearnExtraTreesRegressor(n_jobs=n_jobs, random_state=seed, **p).fit(X_tr_140, y_reg_tr)
            _record_reg_search("ExtraTrees (sklearn)", f"et_reg_{i}", p, m_r, m_r.predict(X_dv_140), time.perf_counter() - t0)

            t0 = time.perf_counter()
            m_c = SklearnExtraTreesClassifier(n_jobs=n_jobs, random_state=seed, **p).fit(X_tr_140, y_cls_tr)
            _record_cls_search("ExtraTrees (sklearn)", f"et_cls_{i}", p, m_c, m_c.predict_proba(X_dv_140)[:, 1], time.perf_counter() - t0)

        # 6B. Sklearn HistGradientBoosting
        hgb_grid = (
            [{"max_iter": 60, "learning_rate": 0.05, "max_depth": 6, "min_samples_leaf": 30, "l2_regularization": 0.1}]
            if quick
            else [
                {"max_iter": 250, "learning_rate": 0.03, "max_depth": 4, "min_samples_leaf": 30, "l2_regularization": 0.1},
                {"max_iter": 250, "learning_rate": 0.03, "max_depth": 6, "min_samples_leaf": 30, "l2_regularization": 1.0},
                {"max_iter": 250, "learning_rate": 0.05, "max_depth": 4, "min_samples_leaf": 50, "l2_regularization": 1.0},
                {"max_iter": 250, "learning_rate": 0.05, "max_depth": 6, "min_samples_leaf": 20, "l2_regularization": 0.1},
                {"max_iter": 250, "learning_rate": 0.08, "max_depth": 5, "min_samples_leaf": 40, "l2_regularization": 5.0},
                {"max_iter": 250, "learning_rate": 0.03, "max_depth": 8, "min_samples_leaf": 60, "l2_regularization": 2.0},
            ]
        )
        for i, p in enumerate(hgb_grid):
            t0 = time.perf_counter()
            m_r = SklearnHistGradientBoostingRegressor(early_stopping=False, random_state=seed, **p).fit(X_tr_140, y_reg_tr)
            _record_reg_search("HistGradientBoosting (sklearn)", f"hgb_reg_{i}", p, m_r, m_r.predict(X_dv_140), time.perf_counter() - t0, best_iter=int(m_r.n_iter_))

            for cw_idx, cw in enumerate((None,) if quick else (None, "balanced")):
                p_c = {**p, "class_weight": cw}
                t0 = time.perf_counter()
                m_c = SklearnHistGradientBoostingClassifier(early_stopping=False, random_state=seed, **p_c).fit(X_tr_140, y_cls_tr)
                _record_cls_search("HistGradientBoosting (sklearn)", f"hgb_cls_{i}_{cw_idx}", p_c, m_c, m_c.predict_proba(X_dv_140)[:, 1], time.perf_counter() - t0, best_iter=int(m_c.n_iter_))

        # 6C. External Libraries: XGBoost, LightGBM, CatBoost (2023 early stopping!)
        neg_cnt = float(np.sum(y_cls_tr == 0))
        pos_cnt = float(np.sum(y_cls_tr == 1))
        pos_ratio = neg_cnt / max(1.0, pos_cnt)

        if ext_avail["xgboost"]["available"]:
            from xgboost import XGBClassifier, XGBRegressor

            xgb_grid = (
                [{"n_estimators": 100, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0}]
                if quick
                else [
                    {"n_estimators": 600, "learning_rate": 0.03, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "reg_alpha": 0.0},
                    {"n_estimators": 600, "learning_rate": 0.03, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 5.0, "reg_alpha": 0.5},
                    {"n_estimators": 600, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0, "reg_alpha": 0.1},
                    {"n_estimators": 600, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.7, "colsample_bytree": 0.6, "reg_lambda": 5.0, "reg_alpha": 1.0},
                    {"n_estimators": 600, "learning_rate": 0.02, "max_depth": 6, "subsample": 0.85, "colsample_bytree": 0.8, "reg_lambda": 10.0, "reg_alpha": 1.0},
                    {"n_estimators": 600, "learning_rate": 0.04, "max_depth": 3, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0, "reg_alpha": 0.0},
                ]
            )
            for i, p in enumerate(xgb_grid):
                t0 = time.perf_counter()
                m_r = XGBRegressor(tree_method="hist", n_jobs=n_jobs, early_stopping_rounds=30, random_state=seed, **p).fit(
                    X_tr_140, y_reg_tr, eval_set=[(X_dv_140, y_reg_dev)], verbose=False
                )
                _record_reg_search("XGBoost", f"xgb_reg_{i}", p, m_r, m_r.predict(X_dv_140), time.perf_counter() - t0, best_iter=int(m_r.best_iteration + 1))

                for sp_idx, spw in enumerate((1.0,) if quick else (1.0, pos_ratio)):
                    p_c = {**p, "scale_pos_weight": float(spw)}
                    t0 = time.perf_counter()
                    m_c = XGBClassifier(tree_method="hist", eval_metric="aucpr", n_jobs=n_jobs, early_stopping_rounds=30, random_state=seed, **p_c).fit(
                        X_tr_140, y_cls_tr, eval_set=[(X_dv_140, y_cls_dev)], verbose=False
                    )
                    _record_cls_search("XGBoost", f"xgb_cls_{i}_{sp_idx}", p_c, m_c, m_c.predict_proba(X_dv_140)[:, 1], time.perf_counter() - t0, best_iter=int(m_c.best_iteration + 1))

        if ext_avail["lightgbm"]["available"]:
            import lightgbm as lgb
            from lightgbm import LGBMClassifier, LGBMRegressor

            lgb_grid = (
                [{"n_estimators": 100, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 30, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0}]
                if quick
                else [
                    {"n_estimators": 600, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 30, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
                    {"n_estimators": 600, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 30, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 5.0},
                    {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0},
                    {"n_estimators": 600, "learning_rate": 0.04, "num_leaves": 63, "min_child_samples": 60, "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 10.0},
                    {"n_estimators": 600, "learning_rate": 0.02, "num_leaves": 31, "min_child_samples": 40, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 5.0},
                    {"n_estimators": 600, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 20, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 0.5},
                ]
            )
            for i, p in enumerate(lgb_grid):
                t0 = time.perf_counter()
                m_r = LGBMRegressor(subsample_freq=1, n_jobs=n_jobs, random_state=seed, verbose=-1, **p).fit(
                    X_tr_140, y_reg_tr, eval_X=X_dv_140, eval_y=y_reg_dev, callbacks=[lgb.early_stopping(30, verbose=False)]
                )
                _record_reg_search("LightGBM", f"lgb_reg_{i}", p, m_r, m_r.predict(X_dv_140), time.perf_counter() - t0, best_iter=int(m_r.best_iteration_))

                for cw_idx, cw in enumerate((None,) if quick else (None, "balanced")):
                    p_c = {**p, "class_weight": cw}
                    t0 = time.perf_counter()
                    m_c = LGBMClassifier(subsample_freq=1, n_jobs=n_jobs, random_state=seed, verbose=-1, **p_c).fit(
                        X_tr_140, y_cls_tr, eval_X=X_dv_140, eval_y=y_cls_dev, eval_metric="average_precision", callbacks=[lgb.early_stopping(30, verbose=False)]
                    )
                    _record_cls_search("LightGBM", f"lgb_cls_{i}_{cw_idx}", p_c, m_c, m_c.predict_proba(X_dv_140)[:, 1], time.perf_counter() - t0, best_iter=int(m_c.best_iteration_))

        if ext_avail["catboost"]["available"]:
            from catboost import CatBoostClassifier, CatBoostRegressor

            cb_grid = (
                [{"iterations": 120, "learning_rate": 0.05, "depth": 5, "l2_leaf_reg": 3.0}]
                if quick
                else [
                    {"iterations": 600, "learning_rate": 0.03, "depth": 5, "l2_leaf_reg": 3.0},
                    {"iterations": 600, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 5.0},
                    {"iterations": 600, "learning_rate": 0.03, "depth": 7, "l2_leaf_reg": 8.0},
                    {"iterations": 600, "learning_rate": 0.05, "depth": 4, "l2_leaf_reg": 2.0},
                ]
            )
            for i, p in enumerate(cb_grid):
                t0 = time.perf_counter()
                m_r = CatBoostRegressor(thread_count=n_jobs, random_seed=seed, allow_writing_files=False, verbose=0, **p).fit(
                    X_tr_140, y_reg_tr, eval_set=(X_dv_140, y_reg_dev), early_stopping_rounds=30
                )
                _record_reg_search("CatBoost", f"cb_reg_{i}", p, m_r, m_r.predict(X_dv_140), time.perf_counter() - t0, best_iter=int(m_r.get_best_iteration() + 1))

                for cw_idx, acw in enumerate((None,) if quick else (None, "Balanced")):
                    p_c = {**p, "auto_class_weights": acw}
                    t0 = time.perf_counter()
                    m_c = CatBoostClassifier(eval_metric="PRAUC", thread_count=n_jobs, random_seed=seed, allow_writing_files=False, verbose=0, **p_c).fit(
                        X_tr_140, y_cls_tr, eval_set=(X_dv_140, y_cls_dev), early_stopping_rounds=30
                    )
                    _record_cls_search("CatBoost", f"cb_cls_{i}_{cw_idx}", p_c, m_c, m_c.predict_proba(X_dv_140)[:, 1], time.perf_counter() - t0, best_iter=int(m_c.get_best_iteration() + 1))

        # 6D. Feature Representation Experiments A..F + Residual Temperature Experiment (2023 Selection)
        rep_probe_reg_cls = [
            ("A_current_11", X_raw_tr["A_current_11"], X_raw_dev["A_current_11"], X_raw_eval["A_current_11"], list(t7_group_map["A_current_11"].features)),
            ("B_current_calendar_19", X_raw_tr["B_current_calendar_19"], X_raw_dev["B_current_calendar_19"], X_raw_eval["B_current_calendar_19"], list(t7_group_map["B_current_calendar_19"].features)),
            ("C_meteo_history_87", X_raw_tr["C_meteo_history_87"], X_raw_dev["C_meteo_history_87"], X_raw_eval["C_meteo_history_87"], list(t7_group_map["C_meteo_history_87"].features)),
            ("D_full_140", X_tr_140, X_dv_140, X_ev_140, d_cols),
            ("E_full_plus_regimes", X_raw_tr["E_full_plus_regimes"], X_raw_dev["E_full_plus_regimes"], X_raw_eval["E_full_plus_regimes"], e_cols),
            ("F_pca", X_pca132_tr, X_pca132_dev, X_pca132_eval, [f"PC{i + 1}" for i in range(X_pca132_tr.shape[1])]),
        ]
        rep_models_reg: dict[str, tuple[Any, np.ndarray, list[str]]] = {}
        rep_models_cls: dict[str, tuple[Any, np.ndarray, list[str]]] = {}
        for rk, r_tr, r_dv, r_ev, r_cols in rep_probe_reg_cls:
            t0 = time.perf_counter()
            m_rep_r = SklearnHistGradientBoostingRegressor(max_iter=80 if quick else 220, learning_rate=0.04, max_depth=5, min_samples_leaf=30, l2_regularization=1.0, random_state=seed).fit(r_tr, y_reg_tr)
            p_dv_r = m_rep_r.predict(r_dv)
            _record_reg_search(f"HGB Rep ({rk})", f"rep_reg_{rk}", {"rep": rk}, m_rep_r, p_dv_r, time.perf_counter() - t0, best_iter=int(m_rep_r.n_iter_), rep_key=rk)
            rep_models_reg[rk] = (m_rep_r, r_ev, r_cols)

            t0 = time.perf_counter()
            r_tr_c = X_pca75_tr if rk == "F_pca" else r_tr
            r_dv_c = X_pca75_dev if rk == "F_pca" else r_dv
            r_ev_c = X_pca75_eval if rk == "F_pca" else r_ev
            m_rep_c = SklearnHistGradientBoostingClassifier(max_iter=80 if quick else 220, learning_rate=0.04, max_depth=5, min_samples_leaf=30, l2_regularization=1.0, random_state=seed).fit(r_tr_c, y_cls_tr)
            p_dv_c = m_rep_c.predict_proba(r_dv_c)[:, 1]
            _record_cls_search(f"HGB Rep ({rk})", f"rep_cls_{rk}", {"rep": rk}, m_rep_c, p_dv_c, time.perf_counter() - t0, best_iter=int(m_rep_c.n_iter_), rep_key=rk)
            rep_models_cls[rk] = (m_rep_c, r_ev_c, r_cols)

        # Residual temperature forecasting experiment (predict T(t+24h) - T(t))
        res_models: list[tuple[str, Any, np.ndarray]] = []
        t0 = time.perf_counter()
        hgb_res = SklearnHistGradientBoostingRegressor(max_iter=80 if quick else 250, learning_rate=0.03, max_depth=6, min_samples_leaf=30, l2_regularization=1.0, random_state=seed).fit(X_tr_140, y_res_tr)
        hgb_res_dev = temp_now_dev + hgb_res.predict(X_dv_140)
        _record_reg_search("HistGradientBoosting Residual", "hgb_residual", {"target": "residual"}, hgb_res, hgb_res_dev, time.perf_counter() - t0, best_iter=int(hgb_res.n_iter_))
        res_models.append(("HistGradientBoosting Residual (140F)", hgb_res, hgb_res_dev))

        if ext_avail["lightgbm"]["available"]:
            import lightgbm as lgb
            from lightgbm import LGBMRegressor

            t0 = time.perf_counter()
            y_res_dev = y_reg_dev - temp_now_dev
            lgb_res = LGBMRegressor(n_estimators=100 if quick else 600, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5.0, n_jobs=n_jobs, random_state=seed, verbose=-1).fit(
                X_tr_140, y_res_tr, eval_X=X_dv_140, eval_y=y_res_dev, callbacks=[lgb.early_stopping(30, verbose=False)]
            )
            lgb_res_dev = temp_now_dev + lgb_res.predict(X_dv_140)
            _record_reg_search("LightGBM Residual", "lgb_residual", {"target": "residual"}, lgb_res, lgb_res_dev, time.perf_counter() - t0, best_iter=int(lgb_res.best_iteration_))
            res_models.append(("LightGBM Residual (140F)", lgb_res, lgb_res_dev))

        pd.DataFrame(search_rows).to_csv(reports_dir / "hyperparameter-search-results.csv", index=False)

        # 6E. Select BEST 2023 models & Tune 2023 Thresholds & Calibrators BEFORE 2024 Evaluation!
        main_reg_families = [
            f for f in ("RandomForest (sklearn)", "ExtraTrees (sklearn)", "HistGradientBoosting (sklearn)", "XGBoost", "LightGBM", "CatBoost", "HistGradientBoosting Residual", "LightGBM Residual")
            if f in reg_candidates
        ]
        selected_reg_entry = min((reg_candidates[f] for f in main_reg_families), key=lambda d: d["dev_2023_metric"])

        main_cls_families = [
            f for f in ("RandomForest (sklearn)", "ExtraTrees (sklearn)", "HistGradientBoosting (sklearn)", "XGBoost", "LightGBM", "CatBoost")
            if f in cls_candidates
        ]
        selected_cls_entry = max((cls_candidates[f] for f in main_cls_families), key=lambda d: d["dev_2023_metric"])

        # Tune F1 threshold & calibrators strictly on dev_2023 BEFORE Phase D evaluation
        thr_grid = np.linspace(0.05, 0.90, 35)
        cls_thresholds_2023: dict[str, float] = {}
        cls_calibrators_2023: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        for fam in main_cls_families:
            p23 = cls_candidates[fam]["dev_prob"]
            thr23, _ = _select_best_threshold_on_dev(y_cls_dev, p23, fam, thr_grid)
            cls_thresholds_2023[fam] = float(thr23)
            platt_st, iso_st, _, _ = _fit_2023_platt_and_isotonic(p23, y_cls_dev)
            cls_calibrators_2023[fam] = (platt_st, iso_st)

        # Fit reference baselines, linear models, and custom subset thresholds in Phase C
        t0 = time.perf_counter()
        pers_model = PersistenceModel(horizon_hours=24).fit(train_df)
        pers_fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        clim_model = ClimatologyModel(horizon_hours=24, target_timestamp_column="target_timestamp", target_value_column="target_temperature_24h").fit(train_df)
        clim_fit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        ols_140 = NumPyLinearRegression().fit(X_140_tr_std, y_reg_tr)
        ols_fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        ridge_140 = RidgeRegression(alpha=0.01, solver="analytical").fit(X_140_tr_std, y_reg_tr)
        ridge_fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        ridge_pca = RidgeRegression(alpha=0.01, solver="analytical").fit(X_pca132_tr, y_reg_tr)
        ridge_pca_fit_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        hist_bl = HistoricalPrevalenceBaseline().fit(cls_tr_df, y_cls_tr)
        hist_fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        cal_bl = CalendarProbabilityBaseline().fit(cls_tr_df, y_cls_tr)
        cal_fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        p_pers_bl = PrecipitationPersistenceBaseline().fit(cls_tr_df)
        ppers_fit_s = time.perf_counter() - t0

        c_cols = list(t7_group_map["C_meteo_history_87"].features)
        t0_prep87 = time.perf_counter()
        sc_87 = Standardizer().fit(X_raw_tr["C_meteo_history_87"], feature_names=c_cols)
        X_87_tr_std = sc_87.transform(X_raw_tr["C_meteo_history_87"])
        X_87_dev_std = sc_87.transform(X_raw_dev["C_meteo_history_87"])
        X_87_eval_std = sc_87.transform(X_raw_eval["C_meteo_history_87"])
        sc87_dur_s = time.perf_counter() - t0_prep87

        lr_epochs = 15 if quick else 45
        t0 = time.perf_counter()
        lr_87 = LogisticRegression(l2_lambda=1e-4, optimizer=Adam(0.01), batch_size=512, max_epochs=lr_epochs, seed=seed).fit(X_87_tr_std, y_cls_tr)
        lr87_fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        lr_140 = LogisticRegression(l2_lambda=1e-4, optimizer=Adam(0.01), batch_size=512, max_epochs=lr_epochs, seed=seed).fit(X_140_tr_std, y_cls_tr)
        lr140_fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        lr_pca75 = LogisticRegression(l2_lambda=1e-4, optimizer=Adam(0.01), batch_size=512, max_epochs=lr_epochs, seed=seed).fit(X_pca75_tr, y_cls_tr)
        lrpca_fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        svm_140 = LinearSVM(l2_lambda=1e-4, optimizer=Adam(0.01), batch_size=512, max_epochs=lr_epochs, seed=seed).fit(X_140_tr_std, y_cls_tr)
        svm140_fit_s = time.perf_counter() - t0

        lr87_23 = lr_87.predict_proba(X_87_dev_std)
        lr87_thr, _ = _select_best_threshold_on_dev(y_cls_dev, lr87_23, "LogisticRegression (87F)", thr_grid)
        lr140_23 = lr_140.predict_proba(X_140_dev_std)
        lr140_thr, _ = _select_best_threshold_on_dev(y_cls_dev, lr140_23, "LogisticRegression (140F)", thr_grid)
        lrpca_23 = lr_pca75.predict_proba(X_pca75_dev)
        lrpca_thr, _ = _select_best_threshold_on_dev(y_cls_dev, lrpca_23, f"PCA({pca75_k}) + LogReg", thr_grid)
        gbc_23 = custom_gbc.predict_proba(X_dv_140)
        gbc_thr, _ = _select_best_threshold_on_dev(y_cls_dev, gbc_23, "Custom GradBoost", thr_grid)

        rep_cls_thresholds: dict[str, float] = {}
        for rk in rep_models_cls:
            if rk == "D_full_140":
                continue
            p23_rk = cls_candidates[f"HGB Rep ({rk})"]["dev_prob"]
            thr_rk, _ = _select_best_threshold_on_dev(y_cls_dev, p23_rk, f"HGB ({rk})", thr_grid)
            rep_cls_thresholds[rk] = float(thr_rk)

        pca132_cols = [f"PC{i + 1}" for i in range(X_pca132_tr.shape[1])]
        pca75_cols = [f"PC{i + 1}" for i in range(pca75_k)]
        n_tr_full = int(len(train_df))

        def _cand_entry(
            *,
            model_label: str,
            task: str,
            model_family: str,
            representation: str,
            feature_ordering: list[str],
            preprocessing: str,
            hyperparameters: dict[str, Any],
            random_state: int | None,
            training_sample_scope: str,
            selected_boosting_iteration: int | None,
            classification_threshold: float | None,
            calibration_configuration: Any,
        ) -> dict[str, Any]:
            return {
                "model_label": model_label,
                "task": task,
                "model_family": model_family,
                "representation": representation,
                "feature_count": len(feature_ordering),
                "feature_ordering": feature_ordering,
                "preprocessing": preprocessing,
                "hyperparameters": hyperparameters,
                "random_state": random_state,
                "training_sample_scope": training_sample_scope,
                "selected_boosting_iteration": selected_boosting_iteration,
                "classification_threshold": classification_threshold,
                "calibration_configuration": calibration_configuration,
            }

        evaluated_candidates: list[dict[str, Any]] = [
            _cand_entry(model_label="Persistence (24h)", task="regression", model_family="Baseline", representation="Current", feature_ordering=["temperature_2m"], preprocessing="none", hyperparameters={"horizon_hours": 24}, random_state=None, training_sample_scope="rule_based", selected_boosting_iteration=None, classification_threshold=None, calibration_configuration=None),
            _cand_entry(model_label="Climatology", task="regression", model_family="Baseline", representation="Calendar", feature_ordering=["forecast_origin_month", "target_hour_utc"], preprocessing="train_only_calendar_groupby", hyperparameters={"horizon_hours": 24}, random_state=None, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=None, calibration_configuration=None),
            _cand_entry(model_label="OLS (140F)", task="regression", model_family="Linear", representation="D_full_140", feature_ordering=d_cols, preprocessing="Standardizer (train-only 2015-2022)", hyperparameters={"solver": "numpy.linalg.lstsq", "fit_intercept": True}, random_state=None, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=None, calibration_configuration=None),
            _cand_entry(model_label="Ridge (alpha=0.01, 140F)", task="regression", model_family="Linear", representation="D_full_140", feature_ordering=d_cols, preprocessing="Standardizer (train-only 2015-2022)", hyperparameters={"alpha": 0.01, "solver": "analytical"}, random_state=None, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=None, calibration_configuration=None),
            _cand_entry(model_label="PCA(132) + Ridge", task="regression", model_family="Linear", representation="F_pca", feature_ordering=pca132_cols, preprocessing="Standardizer(140F) + NumPyPCA(132, train-only)", hyperparameters={"alpha": 0.01, "solver": "analytical", "n_components": len(pca132_cols)}, random_state=None, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=None, calibration_configuration=None),
            _cand_entry(model_label="Custom DecisionTree (d=8)", task="regression", model_family="CustomTree", representation="D_full_140", feature_ordering=d_cols, preprocessing="none (raw features)", hyperparameters={"max_depth": 8, "min_samples_leaf": 50, "max_bins": 64}, random_state=seed, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=None, calibration_configuration=None),
            _cand_entry(model_label=f"Custom Bagging ({last_bag_r.n_estimators}t)", task="regression", model_family="CustomEnsemble", representation="D_full_140", feature_ordering=d_cols, preprocessing="none (raw features)", hyperparameters={"n_estimators": last_bag_r.n_estimators, "max_depth": 10, "min_samples_leaf": 10, "max_bins": 64}, random_state=seed, training_sample_scope=f"subset_n={sub_n_custom} (chronological)", selected_boosting_iteration=None, classification_threshold=None, calibration_configuration=None),
            _cand_entry(model_label=f"Custom RandomForest ({last_rf_r.n_estimators}t)", task="regression", model_family="CustomEnsemble", representation="D_full_140", feature_ordering=d_cols, preprocessing="none (raw features)", hyperparameters={"n_estimators": last_rf_r.n_estimators, "max_depth": 10, "min_samples_leaf": 10, "max_features": "sqrt", "max_bins": 64}, random_state=seed, training_sample_scope=f"subset_n={sub_n_custom} (chronological)", selected_boosting_iteration=None, classification_threshold=None, calibration_configuration=None),
            _cand_entry(model_label=f"Custom GradBoost ({custom_gbr.best_iteration_}s)", task="regression", model_family="CustomBoosting", representation="D_full_140", feature_ordering=d_cols, preprocessing="none (raw features)", hyperparameters={"n_estimators": gb_n_est, "learning_rate": 0.1, "max_depth": 3, "min_samples_leaf": 20, "subsample": 0.8, "max_bins": 64, "early_stopping_rounds": 10}, random_state=seed, training_sample_scope=f"subset_n={sub_n_custom} (chronological)", selected_boosting_iteration=int(custom_gbr.best_iteration_), classification_threshold=None, calibration_configuration=None),
        ]
        for fam in main_reg_families:
            evaluated_candidates.append(
                _cand_entry(
                    model_label=f"{fam} (140F)",
                    task="regression",
                    model_family="TreeEnsemble",
                    representation="D_full_140",
                    feature_ordering=d_cols,
                    preprocessing="none (raw features; residual subtracts temperature_2m)" if "Residual" in fam else "none (raw features)",
                    hyperparameters=reg_candidates[fam]["params"],
                    random_state=seed,
                    training_sample_scope=f"full_train (n={n_tr_full})",
                    selected_boosting_iteration=reg_candidates[fam]["best_iteration"],
                    classification_threshold=None,
                    calibration_configuration=None,
                )
            )
        for rk, (_, _, r_cols) in rep_models_reg.items():
            if rk == "D_full_140":
                continue
            cand_rk = reg_candidates[f"HGB Rep ({rk})"]
            prep_rk = "Standardizer(140F) + NumPyPCA(132)" if rk == "F_pca" else ("raw 140F + KMeans(K=4) onehot & distances" if rk == "E_full_plus_regimes" else "none (raw subset)")
            evaluated_candidates.append(
                _cand_entry(
                    model_label=f"HGB ({rk})",
                    task="regression",
                    model_family="TreeEnsemble",
                    representation=rk,
                    feature_ordering=r_cols,
                    preprocessing=prep_rk,
                    hyperparameters={"max_iter": 80 if quick else 220, "learning_rate": 0.04, "max_depth": 5, "min_samples_leaf": 30, "l2_regularization": 1.0},
                    random_state=seed,
                    training_sample_scope=f"full_train (n={n_tr_full})",
                    selected_boosting_iteration=cand_rk["best_iteration"],
                    classification_threshold=None,
                    calibration_configuration=None,
                )
            )

        evaluated_candidates.extend(
            [
                _cand_entry(model_label="Historical Prevalence", task="classification", model_family="Baseline", representation="None", feature_ordering=[], preprocessing="train_only_class_frequency", hyperparameters={}, random_state=None, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=0.5, calibration_configuration="none"),
                _cand_entry(model_label="Calendar (Month, Hour)", task="classification", model_family="Baseline", representation="Calendar", feature_ordering=["month", "hour_of_day"], preprocessing="train_only_calendar_groupby", hyperparameters={"smoothing": 1.0}, random_state=None, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=0.5, calibration_configuration="none"),
                _cand_entry(model_label="24h Precip Persistence", task="classification", model_family="Baseline", representation="precip_24h", feature_ordering=["precipitation_rolling_sum_24h"], preprocessing="none", hyperparameters={"rain_threshold_mm": 1.0}, random_state=None, training_sample_scope="rule_based", selected_boosting_iteration=None, classification_threshold=1.0, calibration_configuration="none"),
                _cand_entry(model_label="LogisticRegression (87F)", task="classification", model_family="Linear", representation="C_meteo_history_87", feature_ordering=c_cols, preprocessing="Standardizer (87F, train-only)", hyperparameters={"l2_lambda": 1e-4, "optimizer": "Adam(0.01)", "batch_size": 512, "max_epochs": lr_epochs}, random_state=seed, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=float(lr87_thr), calibration_configuration="none"),
                _cand_entry(model_label="LogisticRegression (140F)", task="classification", model_family="Linear", representation="D_full_140", feature_ordering=d_cols, preprocessing="Standardizer (140F, train-only)", hyperparameters={"l2_lambda": 1e-4, "optimizer": "Adam(0.01)", "batch_size": 512, "max_epochs": lr_epochs}, random_state=seed, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=float(lr140_thr), calibration_configuration="none"),
                _cand_entry(model_label=f"PCA({pca75_k}) + LogReg", task="classification", model_family="Linear", representation="F_pca", feature_ordering=pca75_cols, preprocessing=f"Standardizer(140F) + NumPyPCA({pca75_k}, train-only)", hyperparameters={"l2_lambda": 1e-4, "optimizer": "Adam(0.01)", "batch_size": 512, "max_epochs": lr_epochs}, random_state=seed, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=float(lrpca_thr), calibration_configuration="none"),
                _cand_entry(model_label="LinearSVM (140F, hinge)", task="classification", model_family="Linear", representation="D_full_140", feature_ordering=d_cols, preprocessing="Standardizer (140F, train-only)", hyperparameters={"l2_lambda": 1e-4, "optimizer": "Adam(0.01)", "batch_size": 512, "max_epochs": lr_epochs, "loss": "hinge"}, random_state=seed, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=0.0, calibration_configuration="none (uncalibrated margin)"),
                _cand_entry(model_label="Custom DecisionTree (d=8)", task="classification", model_family="CustomTree", representation="D_full_140", feature_ordering=d_cols, preprocessing="none (raw features)", hyperparameters={"criterion": "gini", "max_depth": 8, "min_samples_leaf": 50, "max_bins": 64}, random_state=seed, training_sample_scope=f"full_train (n={n_tr_full})", selected_boosting_iteration=None, classification_threshold=0.5, calibration_configuration="none"),
                _cand_entry(model_label=f"Custom Bagging ({last_bag_c.n_estimators}t)", task="classification", model_family="CustomEnsemble", representation="D_full_140", feature_ordering=d_cols, preprocessing="none (raw features)", hyperparameters={"n_estimators": last_bag_c.n_estimators, "max_depth": 10, "min_samples_leaf": 10, "max_bins": 64}, random_state=seed, training_sample_scope=f"subset_n={sub_n_custom} (stratified)", selected_boosting_iteration=None, classification_threshold=0.5, calibration_configuration="none"),
                _cand_entry(model_label=f"Custom RandomForest ({last_rf_c.n_estimators}t)", task="classification", model_family="CustomEnsemble", representation="D_full_140", feature_ordering=d_cols, preprocessing="none (raw features)", hyperparameters={"n_estimators": last_rf_c.n_estimators, "max_depth": 10, "min_samples_leaf": 10, "max_features": "sqrt", "max_bins": 64}, random_state=seed, training_sample_scope=f"subset_n={sub_n_custom} (stratified)", selected_boosting_iteration=None, classification_threshold=0.5, calibration_configuration="none"),
                _cand_entry(model_label=f"Custom BinaryAdaBoost ({len(ada_cls.estimators_)}s)", task="classification", model_family="CustomBoosting", representation="D_full_140", feature_ordering=d_cols, preprocessing="none (raw features)", hyperparameters={"n_estimators": ada_n_est, "learning_rate": 0.5, "max_depth": 1, "max_bins": 64}, random_state=seed, training_sample_scope=f"subset_n={sub_n_custom} (stratified)", selected_boosting_iteration=len(ada_cls.estimators_), classification_threshold=0.0, calibration_configuration="none (uncalibrated margin)"),
                _cand_entry(model_label=f"Custom GradBoost ({custom_gbc.best_iteration_}s)", task="classification", model_family="CustomBoosting", representation="D_full_140", feature_ordering=d_cols, preprocessing="none (raw features)", hyperparameters={"n_estimators": gb_n_est, "learning_rate": 0.1, "max_depth": 3, "min_samples_leaf": 20, "subsample": 0.8, "max_bins": 64, "leaf_update": "newton", "early_stopping_rounds": 10}, random_state=seed, training_sample_scope=f"subset_n={sub_n_custom} (stratified)", selected_boosting_iteration=int(custom_gbc.best_iteration_), classification_threshold=float(gbc_thr), calibration_configuration="none"),
            ]
        )
        for fam in main_cls_families:
            platt_st, _ = cls_calibrators_2023[fam]
            evaluated_candidates.append(
                _cand_entry(
                    model_label=f"{fam} (140F)",
                    task="classification",
                    model_family="TreeEnsemble",
                    representation="D_full_140",
                    feature_ordering=d_cols,
                    preprocessing="none (raw features)",
                    hyperparameters=cls_candidates[fam]["params"],
                    random_state=seed,
                    training_sample_scope=f"full_train (n={n_tr_full})",
                    selected_boosting_iteration=cls_candidates[fam]["best_iteration"],
                    classification_threshold=cls_thresholds_2023[fam],
                    calibration_configuration={"platt_2023": dict(platt_st), "isotonic_2023": "fitted_on_dev_2023"},
                )
            )
        for rk, (_, _, r_cols) in rep_models_cls.items():
            if rk == "D_full_140":
                continue
            cand_rk = cls_candidates[f"HGB Rep ({rk})"]
            c_cols_rk = pca75_cols if rk == "F_pca" else r_cols
            prep_rk = f"Standardizer(140F) + NumPyPCA({pca75_k})" if rk == "F_pca" else ("raw 140F + KMeans(K=4) onehot & distances" if rk == "E_full_plus_regimes" else "none (raw subset)")
            evaluated_candidates.append(
                _cand_entry(
                    model_label=f"HGB ({rk})",
                    task="classification",
                    model_family="TreeEnsemble",
                    representation=rk,
                    feature_ordering=c_cols_rk,
                    preprocessing=prep_rk,
                    hyperparameters={"max_iter": 80 if quick else 220, "learning_rate": 0.04, "max_depth": 5, "min_samples_leaf": 30, "l2_regularization": 1.0},
                    random_state=seed,
                    training_sample_scope=f"full_train (n={n_tr_full})",
                    selected_boosting_iteration=cand_rk["best_iteration"],
                    classification_threshold=rep_cls_thresholds[rk],
                    calibration_configuration="none",
                )
            )

        # Write FROZEN SELECTION MANIFEST strictly before ANY 2024 metric computation!
        frozen_manifest = {
            "frozen_before_2024_eval": True,
            "selection_split": "dev_2023 (8,736 intra-year origins)",
            "training_sample_identity": {
                "reg_train_sha256": _sha256_file(reg_tr_res),
                "cls_train_sha256": _sha256_file(cls_tr_res),
                "n_train": n_tr_full,
            },
            "feature_ordering": d_cols,
            "selected_temperature_model": {
                "model_identity": selected_reg_entry["family"],
                "config_id": selected_reg_entry["config_id"],
                "hyperparameters": selected_reg_entry["params"],
                "selected_boosting_iteration": selected_reg_entry["best_iteration"],
                "selection_metric": "dev_2023_rmse",
                "selection_metric_value": selected_reg_entry["dev_2023_metric"],
                "preprocessing": "none (raw features)",
                "feature_ordering": d_cols,
                "training_sample_scope": f"full_train (n={n_tr_full})",
                "random_state": seed,
            },
            "selected_precipitation_model": {
                "model_identity": selected_cls_entry["family"],
                "config_id": selected_cls_entry["config_id"],
                "hyperparameters": selected_cls_entry["params"],
                "selected_boosting_iteration": selected_cls_entry["best_iteration"],
                "selection_metric": "dev_2023_average_precision",
                "selection_metric_value": selected_cls_entry["dev_2023_metric"],
                "classification_threshold_2023": cls_thresholds_2023[selected_cls_entry["family"]],
                "calibration_platt_2023": {k: v for k, v in cls_calibrators_2023[selected_cls_entry["family"]][0].items()},
                "preprocessing": "none (raw features)",
                "feature_ordering": d_cols,
                "training_sample_scope": f"full_train (n={n_tr_full})",
                "random_state": seed,
            },
            "per_family_frozen_configs": {
                "regression": {
                    f: {
                        "config_id": reg_candidates[f]["config_id"],
                        "hyperparameters": reg_candidates[f]["params"],
                        "best_iteration": reg_candidates[f]["best_iteration"],
                        "dev_2023_rmse": reg_candidates[f]["dev_2023_metric"],
                    }
                    for f in main_reg_families
                },
                "classification": {
                    f: {
                        "config_id": cls_candidates[f]["config_id"],
                        "hyperparameters": cls_candidates[f]["params"],
                        "best_iteration": cls_candidates[f]["best_iteration"],
                        "dev_2023_ap": cls_candidates[f]["dev_2023_metric"],
                        "threshold_2023": cls_thresholds_2023[f],
                    }
                    for f in main_cls_families
                },
            },
            "evaluated_candidates": evaluated_candidates,
        }
        _write_json(reports_dir / "frozen-selection-manifest.json", frozen_manifest)

        # =========================================================================
        # PHASE D: FROZEN 2024 EVALUATION (NO FURTHER CONFIGURATION CHANGES!)
        # =========================================================================
        reg_lb_rows: list[dict[str, Any]] = []
        cls_lb_rows: list[dict[str, Any]] = []
        runtime_rows: list[dict[str, Any]] = []
        eval_reg_preds: dict[str, np.ndarray] = {}
        eval_cls_probs: dict[str, np.ndarray] = {}
        roc_plot_items: list[dict[str, Any]] = []
        pr_plot_items: list[dict[str, Any]] = []

        # Reference Baselines (Recomputed identically on year-isolated 2023 and 2024)
        pers_23 = pers_model.predict(dev_df)
        t0 = time.perf_counter()
        pers_24 = pers_model.predict(eval_df)
        pers_inf_s = time.perf_counter() - t0
        clim_23 = clim_model.predict(dev_df)
        t0 = time.perf_counter()
        clim_24 = clim_model.predict(eval_df)
        clim_inf_s = time.perf_counter() - t0

        n_fit_full = int(len(train_df))
        n_eval_rows = int(len(eval_df))

        def _fit_count_from_scope(scope: str) -> int:
            if scope.startswith("subset_n="):
                return int(scope.split("=", 1)[1])
            return n_fit_full

        def _add_reg_lb(
            label: str,
            family: str,
            rep: str,
            scope: str,
            p23: np.ndarray,
            p24: np.ndarray,
            fit_s: float,
            inf_s: float,
            comp_model: Any = None,
            *,
            preprocess_s: float = 0.0,
            timing_prov: str = "measured_perf_counter",
        ) -> None:
            ev23 = evaluate_predictions(y_reg_dev, p23, y_persistence=pers_23, y_climatology=clim_23)
            ev24 = evaluate_predictions(y_reg_eval, p24, y_persistence=pers_24, y_climatology=clim_24)
            eval_reg_preds[label] = p24
            fit_n = _fit_count_from_scope(scope)
            reg_lb_rows.append(
                {
                    "model_label": label,
                    "model_family": family,
                    "representation": rep,
                    "train_scope": scope,
                    "fit_sample_count": fit_n,
                    "eval_sample_count": n_eval_rows,
                    "dev_2023_rmse": ev23["rmse"],
                    "eval_2024_rmse": ev24["rmse"],
                    "eval_2024_mae": ev24["mae"],
                    "eval_2024_r2": ev24["r2"],
                    "eval_2024_mbe": ev24["mbe"],
                    "eval_2024_skill_pers": ev24["skill_persistence"],
                    "eval_2024_skill_clim": ev24["skill_climatology"],
                    "preprocess_duration_sec": preprocess_s,
                    "fit_duration_sec": fit_s,
                    "infer_duration_sec": inf_s,
                    "timing_provenance": timing_prov,
                }
            )
            cs = _tree_complexity_summary(comp_model) if comp_model is not None else {"n_trees": 0, "n_leaves": None, "n_nodes": None, "max_depth": None}
            runtime_rows.append(
                {
                    "task": "regression",
                    "model_label": label,
                    "train_scope": scope,
                    "fit_sample_count": fit_n,
                    "eval_sample_count": n_eval_rows,
                    "preprocess_duration_sec": preprocess_s,
                    "fit_duration_sec": fit_s,
                    "infer_duration_sec": inf_s,
                    "timing_provenance": timing_prov,
                    "eval_2024_metric": ev24["rmse"],
                    **cs,
                }
            )

        _add_reg_lb("Persistence (24h)", "Baseline", "Current", "rule_based", pers_23, pers_24, pers_fit_s, pers_inf_s)
        _add_reg_lb("Climatology", "Baseline", "Calendar", "full_train", clim_23, clim_24, clim_fit_s, clim_inf_s)

        ols_23 = ols_140.predict(X_140_dev_std)
        t0 = time.perf_counter()
        ols_24 = ols_140.predict(X_140_eval_std)
        ols_inf_s = time.perf_counter() - t0
        _add_reg_lb("OLS (140F)", "Linear", "D_full_140", "full_train", ols_23, ols_24, ols_fit_s, ols_inf_s, preprocess_s=sc_140_duration_sec)

        ridge_23 = ridge_140.predict(X_140_dev_std)
        t0 = time.perf_counter()
        ridge_24 = ridge_140.predict(X_140_eval_std)
        ridge_inf_s = time.perf_counter() - t0
        _add_reg_lb("Ridge (alpha=0.01, 140F)", "Linear", "D_full_140", "full_train", ridge_23, ridge_24, ridge_fit_s, ridge_inf_s, preprocess_s=sc_140_duration_sec)

        ridge_pca_23 = ridge_pca.predict(X_pca132_dev)
        t0 = time.perf_counter()
        ridge_pca_24 = ridge_pca.predict(X_pca132_eval)
        ridge_pca_inf_s = time.perf_counter() - t0
        _add_reg_lb("PCA(132) + Ridge", "Linear", "F_pca", "full_train", ridge_pca_23, ridge_pca_24, ridge_pca_fit_s, ridge_pca_inf_s, preprocess_s=sc_140_duration_sec + pca_duration_sec)

        # Custom tree/ensemble regression rows (explicitly distinguishing full_train vs subset)
        t0 = time.perf_counter()
        p_dt_full_24 = custom_dt_full_r.predict(X_ev_140)
        dt_full_inf_s = time.perf_counter() - t0
        _add_reg_lb("Custom DecisionTree (d=8)", "CustomTree", "D_full_140", "full_train", custom_dt_full_r.predict(X_dv_140), p_dt_full_24, custom_dt_full_r.fit_duration_sec_, dt_full_inf_s, custom_dt_full_r)

        t0 = time.perf_counter()
        p_bag_24 = last_bag_r.predict(X_ev_140)
        bag_inf_s = time.perf_counter() - t0
        _add_reg_lb(f"Custom Bagging ({last_bag_r.n_estimators}t)", "CustomEnsemble", "D_full_140", f"subset_n={sub_n_custom}", last_bag_r.predict(X_dv_140), p_bag_24, last_bag_r.fit_duration_sec_, bag_inf_s, last_bag_r)

        t0 = time.perf_counter()
        p_rf_24 = last_rf_r.predict(X_ev_140)
        rf_inf_s = time.perf_counter() - t0
        _add_reg_lb(f"Custom RandomForest ({last_rf_r.n_estimators}t)", "CustomEnsemble", "D_full_140", f"subset_n={sub_n_custom}", last_rf_r.predict(X_dv_140), p_rf_24, last_rf_r.fit_duration_sec_, rf_inf_s, last_rf_r)

        t0 = time.perf_counter()
        p_gbr_24 = custom_gbr.predict(X_ev_140)
        gbr_inf_s = time.perf_counter() - t0
        _add_reg_lb(f"Custom GradBoost ({custom_gbr.best_iteration_}s)", "CustomBoosting", "D_full_140", f"subset_n={sub_n_custom}", custom_gbr.predict(X_dv_140), p_gbr_24, custom_gbr.fit_duration_sec_, gbr_inf_s, custom_gbr)

        # Frozen optimized full-data library regression models
        for fam in main_reg_families:
            cand = reg_candidates[fam]
            mdl = cand["model"]
            t0 = time.perf_counter()
            if "Residual" in fam:
                p24 = temp_now_eval + mdl.predict(X_ev_140)
            else:
                p24 = mdl.predict(X_ev_140)
            inf_s = time.perf_counter() - t0
            _add_reg_lb(f"{fam} (140F)", "TreeEnsemble", "D_full_140", "full_train", cand["dev_pred"], p24, cand["fit_duration_sec"], inf_s, mdl)

        # Representation comparison rows on 2024
        for rk, (m_rep_r, r_ev, _) in rep_models_reg.items():
            if rk == "D_full_140":
                continue
            t0 = time.perf_counter()
            p24 = m_rep_r.predict(r_ev)
            rep_inf_s = time.perf_counter() - t0
            _add_reg_lb(f"HGB ({rk})", "TreeEnsemble", rk, "full_train", reg_candidates[f"HGB Rep ({rk})"]["dev_pred"], p24, reg_candidates[f"HGB Rep ({rk})"]["fit_duration_sec"], rep_inf_s, m_rep_r)

        reg_lb_df = pd.DataFrame(reg_lb_rows).sort_values("eval_2024_rmse", ascending=True).reset_index(drop=True)
        reg_lb_df.to_csv(reports_dir / "regression-leaderboard.csv", index=False)

        # Classification Reference Baselines & Frozen Ensembles
        def _add_cls_lb(
            label: str,
            family: str,
            rep: str,
            scope: str,
            p23: np.ndarray | None,
            p24: np.ndarray | None,
            thr: float,
            fit_s: float,
            inf_s: float,
            comp_model: Any = None,
            is_prob: bool = True,
            add_curves: bool = False,
            *,
            preprocess_s: float = 0.0,
            timing_prov: str = "measured_perf_counter",
        ) -> None:
            ap23 = average_precision_score(y_cls_dev, p23) if p23 is not None else float("nan")
            fit_n = _fit_count_from_scope(scope)
            if p24 is not None and is_prob:
                ev_def = evaluate_classification(y_cls_eval, (p24 >= 0.5).astype(int), y_prob=p24)
                ev_tun = evaluate_classification(y_cls_eval, (p24 >= thr).astype(int), y_prob=p24)
                eval_cls_probs[label] = p24
                if add_curves:
                    fpr, tpr, _ = roc_curve_points(y_cls_eval, p24)
                    rec_c, prec_c, _ = precision_recall_curve_points(y_cls_eval, p24)
                    roc_plot_items.append({"label": label, "fpr": fpr, "tpr": tpr, "auc": ev_def["roc_auc"]})
                    pr_plot_items.append({"label": label, "recall": rec_c, "precision": prec_c, "ap": ev_def["average_precision"]})
                cls_lb_rows.append(
                    {
                        "model_label": label,
                        "model_family": family,
                        "representation": rep,
                        "train_scope": scope,
                        "fit_sample_count": fit_n,
                        "eval_sample_count": n_eval_rows,
                        "threshold_2023": thr,
                        "dev_2023_pr_auc": ap23,
                        "eval_2024_pr_auc": ev_def["average_precision"],
                        "eval_2024_roc_auc": ev_def["roc_auc"],
                        "eval_2024_f1_default": ev_def["f1"],
                        "eval_2024_f1_tuned": ev_tun["f1"],
                        "eval_2024_precision_tuned": ev_tun["precision"],
                        "eval_2024_recall_tuned": ev_tun["recall"],
                        "eval_2024_mcc_tuned": ev_tun["mcc"],
                        "eval_2024_bacc_tuned": ev_tun["balanced_accuracy"],
                        "eval_2024_log_loss": ev_def["log_loss"],
                        "eval_2024_brier": ev_def["brier_score"],
                        "eval_2024_ece": ev_def["ece"],
                        "preprocess_duration_sec": preprocess_s,
                        "fit_duration_sec": fit_s,
                        "infer_duration_sec": inf_s,
                        "timing_provenance": timing_prov,
                    }
                )
                primary_24 = ev_def["average_precision"]
            elif p24 is not None:
                # Raw score / non-probabilistic margin (AdaBoost / LinearSVM / Rule)
                ev_rank = evaluate_classification(y_cls_eval, (p24 >= thr).astype(int), y_score=p24)
                cls_lb_rows.append(
                    {
                        "model_label": label,
                        "model_family": family,
                        "representation": rep,
                        "train_scope": scope,
                        "fit_sample_count": fit_n,
                        "eval_sample_count": n_eval_rows,
                        "threshold_2023": thr,
                        "dev_2023_pr_auc": ap23,
                        "eval_2024_pr_auc": ev_rank["average_precision"],
                        "eval_2024_roc_auc": ev_rank["roc_auc"],
                        "eval_2024_f1_default": ev_rank["f1"],
                        "eval_2024_f1_tuned": ev_rank["f1"],
                        "eval_2024_precision_tuned": ev_rank["precision"],
                        "eval_2024_recall_tuned": ev_rank["recall"],
                        "eval_2024_mcc_tuned": ev_rank["mcc"],
                        "eval_2024_bacc_tuned": ev_rank["balanced_accuracy"],
                        "eval_2024_log_loss": float("nan"),
                        "eval_2024_brier": float("nan"),
                        "eval_2024_ece": float("nan"),
                        "preprocess_duration_sec": preprocess_s,
                        "fit_duration_sec": fit_s,
                        "infer_duration_sec": inf_s,
                        "timing_provenance": timing_prov,
                    }
                )
                primary_24 = ev_rank["average_precision"]
            else:
                primary_24 = float("nan")

            cs = _tree_complexity_summary(comp_model) if comp_model is not None else {"n_trees": 0, "n_leaves": None, "n_nodes": None, "max_depth": None}
            runtime_rows.append(
                {
                    "task": "classification",
                    "model_label": label,
                    "train_scope": scope,
                    "fit_sample_count": fit_n,
                    "eval_sample_count": n_eval_rows,
                    "preprocess_duration_sec": preprocess_s,
                    "fit_duration_sec": fit_s,
                    "infer_duration_sec": inf_s,
                    "timing_provenance": timing_prov,
                    "eval_2024_metric": primary_24,
                    **cs,
                }
            )

        hist_23 = hist_bl.predict_proba(cls_dev_2023)
        t0 = time.perf_counter()
        hist_24 = hist_bl.predict_proba(cls_eval_2024)
        hist_inf_s = time.perf_counter() - t0

        cal_23 = cal_bl.predict_proba(cls_dev_2023)
        t0 = time.perf_counter()
        cal_24 = cal_bl.predict_proba(cls_eval_2024)
        cal_inf_s = time.perf_counter() - t0

        _add_cls_lb("Historical Prevalence", "Baseline", "None", "full_train", hist_23, hist_24, 0.5, hist_fit_s, hist_inf_s)
        _add_cls_lb("Calendar (Month, Hour)", "Baseline", "Calendar", "full_train", cal_23, cal_24, 0.5, cal_fit_s, cal_inf_s, add_curves=True)

        # Precip persistence rule
        t0 = time.perf_counter()
        pp_24 = p_pers_bl.predict(cls_eval_2024)
        ppers_inf_s = time.perf_counter() - t0
        ev_pp = evaluate_classification(y_cls_eval, pp_24)
        cls_lb_rows.append(
            {
                "model_label": "24h Precip Persistence",
                "model_family": "Baseline",
                "representation": "precip_24h",
                "train_scope": "rule_based",
                "fit_sample_count": n_fit_full,
                "eval_sample_count": n_eval_rows,
                "threshold_2023": 1.0,
                "dev_2023_pr_auc": float("nan"),
                "eval_2024_pr_auc": float("nan"),
                "eval_2024_roc_auc": float("nan"),
                "eval_2024_f1_default": ev_pp["f1"],
                "eval_2024_f1_tuned": ev_pp["f1"],
                "eval_2024_precision_tuned": ev_pp["precision"],
                "eval_2024_recall_tuned": ev_pp["recall"],
                "eval_2024_mcc_tuned": ev_pp["mcc"],
                "eval_2024_bacc_tuned": ev_pp["balanced_accuracy"],
                "eval_2024_log_loss": float("nan"),
                "eval_2024_brier": float("nan"),
                "eval_2024_ece": float("nan"),
                "preprocess_duration_sec": 0.0,
                "fit_duration_sec": ppers_fit_s,
                "infer_duration_sec": ppers_inf_s,
                "timing_provenance": "measured_perf_counter",
            }
        )

        # Evaluate Phase-C fitted LogisticRegression 87F, 140F, PCA(75), LinearSVM with frozen 2023 thresholds
        t0 = time.perf_counter()
        lr87_24 = lr_87.predict_proba(X_87_eval_std)
        lr87_inf_s = time.perf_counter() - t0
        _add_cls_lb("LogisticRegression (87F)", "Linear", "C_meteo_history_87", "full_train", lr87_23, lr87_24, lr87_thr, lr87_fit_s, lr87_inf_s, add_curves=True, preprocess_s=sc87_dur_s)

        t0 = time.perf_counter()
        lr140_24 = lr_140.predict_proba(X_140_eval_std)
        lr140_inf_s = time.perf_counter() - t0
        _add_cls_lb("LogisticRegression (140F)", "Linear", "D_full_140", "full_train", lr140_23, lr140_24, lr140_thr, lr140_fit_s, lr140_inf_s, add_curves=True, preprocess_s=sc_140_duration_sec)

        t0 = time.perf_counter()
        lrpca_24 = lr_pca75.predict_proba(X_pca75_eval)
        lrpca_inf_s = time.perf_counter() - t0
        _add_cls_lb(f"PCA({pca75_k}) + LogReg", "Linear", "F_pca", "full_train", lrpca_23, lrpca_24, lrpca_thr, lrpca_fit_s, lrpca_inf_s, preprocess_s=sc_140_duration_sec + pca_duration_sec)

        svm_23 = svm_140.decision_function(X_140_dev_std)
        t0 = time.perf_counter()
        svm_24 = svm_140.decision_function(X_140_eval_std)
        svm_inf_s = time.perf_counter() - t0
        _add_cls_lb("LinearSVM (140F, hinge)", "Linear", "D_full_140", "full_train", svm_23, svm_24, 0.0, svm140_fit_s, svm_inf_s, is_prob=False, preprocess_s=sc_140_duration_sec)

        # Custom tree/ensemble classifiers
        t0 = time.perf_counter()
        dtc_full_24 = custom_dt_full_c.predict_proba(X_ev_140)[:, 1]
        dtc_full_inf_s = time.perf_counter() - t0
        _add_cls_lb("Custom DecisionTree (d=8)", "CustomTree", "D_full_140", "full_train", custom_dt_full_c.predict_proba(X_dv_140)[:, 1], dtc_full_24, 0.5, custom_dt_full_c.fit_duration_sec_, dtc_full_inf_s, custom_dt_full_c)

        t0 = time.perf_counter()
        bagc_24 = last_bag_c.predict_proba(X_ev_140)[:, 1]
        bagc_inf_s = time.perf_counter() - t0
        _add_cls_lb(f"Custom Bagging ({last_bag_c.n_estimators}t)", "CustomEnsemble", "D_full_140", f"subset_n={sub_n_custom}", last_bag_c.predict_proba(X_dv_140)[:, 1], bagc_24, 0.5, last_bag_c.fit_duration_sec_, bagc_inf_s, last_bag_c)

        t0 = time.perf_counter()
        rfc_24 = last_rf_c.predict_proba(X_ev_140)[:, 1]
        rfc_inf_s = time.perf_counter() - t0
        _add_cls_lb(f"Custom RandomForest ({last_rf_c.n_estimators}t)", "CustomEnsemble", "D_full_140", f"subset_n={sub_n_custom}", last_rf_c.predict_proba(X_dv_140)[:, 1], rfc_24, 0.5, last_rf_c.fit_duration_sec_, rfc_inf_s, last_rf_c)

        t0 = time.perf_counter()
        ada_24 = ada_cls.decision_function(X_ev_140)
        ada_inf_s = time.perf_counter() - t0
        _add_cls_lb(f"Custom BinaryAdaBoost ({len(ada_cls.estimators_)}s)", "CustomBoosting", "D_full_140", f"subset_n={sub_n_custom}", ada_cls.decision_function(X_dv_140), ada_24, 0.0, ada_cls.fit_duration_sec_, ada_inf_s, ada_cls, is_prob=False)

        t0 = time.perf_counter()
        gbc_24 = custom_gbc.predict_proba(X_ev_140)
        gbc_inf_s = time.perf_counter() - t0
        _add_cls_lb(f"Custom GradBoost ({custom_gbc.best_iteration_}s)", "CustomBoosting", "D_full_140", f"subset_n={sub_n_custom}", gbc_23, gbc_24, gbc_thr, custom_gbc.fit_duration_sec_, gbc_inf_s, custom_gbc)

        # Frozen optimized full-data library classifiers + Calibration Table
        calib_rows: list[dict[str, Any]] = []
        calib_plot_items: list[dict[str, Any]] = []
        for fam in main_cls_families:
            cand = cls_candidates[fam]
            mdl = cand["model"]
            t0 = time.perf_counter()
            p24 = mdl.predict_proba(X_ev_140)[:, 1]
            inf_s = time.perf_counter() - t0
            thr23 = cls_thresholds_2023[fam]
            _add_cls_lb(f"{fam} (140F)", "TreeEnsemble", "D_full_140", "full_train", cand["dev_prob"], p24, thr23, cand["fit_duration_sec"], inf_s, mdl, add_curves=True)

            platt_st, iso_st = cls_calibrators_2023[fam]
            p24_platt = _apply_platt(p24, platt_st)
            p24_iso = iso_st["model_obj"].predict(np.clip(p24, 1e-6, 1.0 - 1e-6))

            for cname, cp24 in (("uncalibrated", p24), ("platt_2023", p24_platt), ("isotonic_2023", p24_iso)):
                ev_cal = evaluate_classification(y_cls_eval, (cp24 >= 0.5).astype(int), y_prob=cp24)
                calib_rows.append(
                    {
                        "model_family": fam,
                        "calibration_method": cname,
                        "eval_2024_pr_auc": ev_cal["average_precision"],
                        "eval_2024_log_loss": ev_cal["log_loss"],
                        "eval_2024_brier": ev_cal["brier_score"],
                        "eval_2024_ece": ev_cal["ece"],
                    }
                )
            if fam in {selected_cls_entry["family"], "RandomForest (sklearn)"}:
                def _calib_item(lbl: str, probs_c: np.ndarray) -> dict[str, Any]:
                    cb = calibration_curve_bins(y_cls_eval, probs_c, n_bins=10)
                    pts = [b for b in cb["bins"] if b["count"] > 0]
                    return {
                        "label": lbl,
                        "mean_pred": [b["mean_predicted_probability"] for b in pts],
                        "frac_pos": [b["observed_positive_frequency"] for b in pts],
                        "ece": float(cb["ece"]),
                    }

                calib_plot_items.append(_calib_item(f"{fam} Raw", p24))
                if fam == selected_cls_entry["family"]:
                    calib_plot_items.append(_calib_item(f"{fam} Platt(2023)", p24_platt))
                    calib_plot_items.append(_calib_item(f"{fam} Isotonic(2023)", p24_iso))

        # Add HGB Representation comparison rows using frozen Phase-C thresholds
        for rk, (m_rep_c, r_ev_c, _) in rep_models_cls.items():
            if rk == "D_full_140":
                continue
            p23_rk = cls_candidates[f"HGB Rep ({rk})"]["dev_prob"]
            thr_rk = rep_cls_thresholds[rk]
            t0 = time.perf_counter()
            p24_rk = m_rep_c.predict_proba(r_ev_c)[:, 1]
            rep_c_inf_s = time.perf_counter() - t0
            _add_cls_lb(f"HGB ({rk})", "TreeEnsemble", rk, "full_train", p23_rk, p24_rk, thr_rk, cls_candidates[f"HGB Rep ({rk})"]["fit_duration_sec"], rep_c_inf_s, m_rep_c)

        cls_lb_df = pd.DataFrame(cls_lb_rows).sort_values("eval_2024_pr_auc", ascending=False).reset_index(drop=True)
        cls_lb_df.to_csv(reports_dir / "classification-leaderboard.csv", index=False)
        pd.DataFrame(calib_rows).to_csv(reports_dir / "calibration-results.csv", index=False)
        rt_df = pd.DataFrame(runtime_rows)
        rt_df.to_csv(reports_dir / "runtime-benchmark.csv", index=False)

        # Save frozen selected models cleanly
        best_reg_label = f"{selected_reg_entry['family']} (140F)"
        best_reg_pred_24 = eval_reg_preds[best_reg_label]
        best_cls_label = f"{selected_cls_entry['family']} (140F)"
        best_cls_prob_24 = eval_cls_probs[best_cls_label]
        best_cls_thr = cls_thresholds_2023[selected_cls_entry["family"]]

        t_ser_start = time.perf_counter()
        reg_ext = ".json" if selected_reg_entry["family"] in {"XGBoost"} else (".txt" if selected_reg_entry["family"] == "LightGBM" else (".cbm" if selected_reg_entry["family"] == "CatBoost" else ".joblib"))
        cls_ext = ".json" if selected_cls_entry["family"] in {"XGBoost"} else (".txt" if selected_cls_entry["family"] == "LightGBM" else (".cbm" if selected_cls_entry["family"] == "CatBoost" else ".joblib"))
        reg_art_size = _save_sk_or_external(
            selected_reg_entry["model"],
            artifacts_dir / f"selected_temperature_model{reg_ext}",
            metadata={
                "model_identity": selected_reg_entry["family"],
                "config_id": selected_reg_entry["config_id"],
                "target_definition": "target_temperature_24h",
                "feature_count": len(d_cols),
                "feature_ordering": d_cols,
                "decision_threshold": None,
                "calibration_state": None,
                "prediction_semantics": "continuous_temperature_celsius",
            },
        )
        cls_art_size = _save_sk_or_external(
            selected_cls_entry["model"],
            artifacts_dir / f"selected_precipitation_model{cls_ext}",
            metadata={
                "model_identity": selected_cls_entry["family"],
                "config_id": selected_cls_entry["config_id"],
                "target_definition": "target_rain_24h (>= 1.0 mm over (t, t+24h])",
                "feature_count": len(d_cols),
                "feature_ordering": d_cols,
                "decision_threshold_2023": float(best_cls_thr),
                "calibration_state": {"platt_2023": {k: v for k, v in cls_calibrators_2023[selected_cls_entry["family"]][0].items()}},
                "prediction_semantics": "positive_class_probability_thresholded_at_decision_threshold_2023",
            },
        )
        serialization_duration_sec = time.perf_counter() - t_ser_start
        t_ana_start = time.perf_counter()

        # 7. Weather Regime & Summer Rain Error Analysis (Separate Denominators!)
        reg_regime_rows = []
        cls_regime_rows = []
        for rid in range(regime_km.n_clusters):
            m = reg_eval_lbl == rid
            cnt = int(np.sum(m))
            if cnt == 0:
                continue
            ev_r_ridge = evaluate_predictions(y_reg_eval[m], ridge_24[m])
            ev_r_ens = evaluate_predictions(y_reg_eval[m], best_reg_pred_24[m])
            reg_regime_rows.append(
                {
                    "regime_id": rid,
                    "regime_name": regime_names[rid],
                    "count": cnt,
                    "ridge_rmse": ev_r_ridge["rmse"],
                    "ridge_mae": ev_r_ridge["mae"],
                    "ensemble_rmse": ev_r_ens["rmse"],
                    "ensemble_mae": ev_r_ens["mae"],
                    "ensemble_mbe": ev_r_ens["mbe"],
                }
            )

            yt_m = y_cls_eval[m]
            p_lr_m = lr140_24[m]
            p_en_m = best_cls_prob_24[m]
            ev_c_lr = evaluate_classification(yt_m, (p_lr_m >= 0.5).astype(int), y_prob=p_lr_m)
            ev_c_en_def = evaluate_classification(yt_m, (p_en_m >= 0.5).astype(int), y_prob=p_en_m)
            ev_c_en_tun = evaluate_classification(yt_m, (p_en_m >= best_cls_thr).astype(int), y_prob=p_en_m)

            def _rates(ev: dict[str, Any]) -> tuple[float, float]:
                pos = ev["tp"] + ev["fn"]
                neg = ev["tn"] + ev["fp"]
                return (float(ev["fn"] / pos) if pos > 0 else float("nan"), float(ev["fp"] / neg) if neg > 0 else float("nan"))

            lr_fnr, lr_fpr = _rates(ev_c_lr)
            en_fnr_def, en_fpr_def = _rates(ev_c_en_def)
            en_fnr_tun, en_fpr_tun = _rates(ev_c_en_tun)
            cls_regime_rows.append(
                {
                    "regime_id": rid,
                    "regime_name": regime_names[rid],
                    "count": cnt,
                    "pos_count": int(np.sum(yt_m == 1)),
                    "prevalence": float(np.mean(yt_m == 1)),
                    "logreg_ap": ev_c_lr["average_precision"],
                    "logreg_f1_t050": ev_c_lr["f1"],
                    "logreg_fnr": lr_fnr,
                    "logreg_fpr": lr_fpr,
                    "ensemble_ap": ev_c_en_def["average_precision"],
                    "ensemble_brier": ev_c_en_def["brier_score"],
                    "ensemble_f1_t050": ev_c_en_def["f1"],
                    "ensemble_fnr_t050": en_fnr_def,
                    "ensemble_fpr_t050": en_fpr_def,
                    "ensemble_f1_tuned": ev_c_en_tun["f1"],
                    "ensemble_precision_tuned": ev_c_en_tun["precision"],
                    "ensemble_recall_tuned": ev_c_en_tun["recall"],
                    "ensemble_fnr": en_fnr_tun,
                    "ensemble_fpr": en_fpr_tun,
                    "confusion_tuned": {"tn": ev_c_en_tun["tn"], "fp": ev_c_en_tun["fp"], "fn": ev_c_en_tun["fn"], "tp": ev_c_en_tun["tp"]},
                }
            )

        # Separate season & R2∩JJA denominators (Section 19)
        jja_mask = np.asarray(eval_origins.month.isin([6, 7, 8]), dtype=bool)
        r2_mask = reg_eval_lbl == 2
        r2_jja_mask = r2_mask & jja_mask
        summer_rows = []
        for s_lbl, s_mask in (("All-Year R2", r2_mask), ("All-Regimes JJA", jja_mask), ("R2 ∩ JJA", r2_jja_mask)):
            if not np.any(s_mask):
                continue
            yt_s = y_cls_eval[s_mask]
            for m_lbl, prob_s, thr_s in (
                ("LogReg 140F (t=0.50)", lr140_24[s_mask], 0.5),
                (f"{selected_cls_entry['family']} (t=0.50)", best_cls_prob_24[s_mask], 0.5),
                (f"{selected_cls_entry['family']} (t={best_cls_thr:.3f})", best_cls_prob_24[s_mask], best_cls_thr),
            ):
                ev_s = evaluate_classification(yt_s, (prob_s >= thr_s).astype(int), y_prob=prob_s)
                pos_s = ev_s["tp"] + ev_s["fn"]
                neg_s = ev_s["tn"] + ev_s["fp"]
                summer_rows.append(
                    {
                        "slice_label": s_lbl,
                        "model_label": m_lbl,
                        "total_origins": int(np.sum(s_mask)),
                        "positive_origins": int(pos_s),
                        "ap": ev_s["average_precision"],
                        "precision": ev_s["precision"],
                        "recall": ev_s["recall"],
                        "f1": ev_s["f1"],
                        "fnr": float(ev_s["fn"] / pos_s) if pos_s > 0 else float("nan"),
                        "fpr": float(ev_s["fp"] / neg_s) if neg_s > 0 else float("nan"),
                        "tn": ev_s["tn"],
                        "fp": ev_s["fp"],
                        "fn": ev_s["fn"],
                        "tp": ev_s["tp"],
                    }
                )

        # Regime transitions on 2024 respecting unknown previous hours
        tr_m, pers_m, unk_m = classify_regime_transitions(eval_origins, reg_eval_lbl)
        _write_json(
            reports_dir / "weather-regime-errors.json",
            {
                "note": "Overlapping 24-hour positive forecast origins are not independent rain events.",
                "by_regime_regression": reg_regime_rows,
                "by_regime_classification": cls_regime_rows,
                "summer_and_r2_denominators": summer_rows,
                "regime_transitions_2024": {
                    "transition_count": int(np.sum(tr_m)),
                    "transition_ensemble_rmse": root_mean_squared_error(y_reg_eval[tr_m], best_reg_pred_24[tr_m]) if np.any(tr_m) else None,
                    "persistent_count": int(np.sum(pers_m)),
                    "persistent_ensemble_rmse": root_mean_squared_error(y_reg_eval[pers_m], best_reg_pred_24[pers_m]) if np.any(pers_m) else None,
                    "unknown_previous_count": int(np.sum(unk_m)),
                },
            },
        )

        # 8. Explainability: Impurity, Row & Block Permutation, Grouped Permutation, and SHAP
        explain_n = min(len(eval_df), 200 if quick else 2000)
        ex_idx = _chronological_subset_indices(len(eval_df), explain_n)
        X_ex = X_ev_140[ex_idx]
        y_ex_r = y_reg_eval[ex_idx]
        y_ex_c = y_cls_eval[ex_idx]

        # Focus top 35 candidate features by impurity importance for single-feature permutation speed
        imp_r_raw = getattr(selected_reg_entry["model"], "feature_importances_", np.ones(len(d_cols)))
        imp_c_raw = getattr(selected_cls_entry["model"], "feature_importances_", np.ones(len(d_cols)))
        top_idx_r = np.argsort(-imp_r_raw)[: min(35, len(d_cols))].tolist()
        top_idx_c = np.argsort(-imp_c_raw)[: min(35, len(d_cols))].tolist()

        def _reg_fn(X_in: np.ndarray) -> np.ndarray:
            if "Residual" in selected_reg_entry["family"]:
                t2m_idx = d_cols.index("temperature_2m")
                return X_in[:, t2m_idx] + selected_reg_entry["model"].predict(X_in)
            return selected_reg_entry["model"].predict(X_in)

        def _cls_fn(X_in: np.ndarray) -> np.ndarray:
            return selected_cls_entry["model"].predict_proba(X_in)[:, 1]

        perm_blk_r = compute_permutation_importance(_reg_fn, X_ex, y_ex_r, d_cols, task="regression", mode="block", block_size=24, n_repeats=2 if quick else 4, seed=seed, top_k_indices=top_idx_r)
        perm_row_r = compute_permutation_importance(_reg_fn, X_ex, y_ex_r, d_cols, task="regression", mode="row", n_repeats=2 if quick else 3, seed=seed, top_k_indices=top_idx_r)
        perm_blk_c = compute_permutation_importance(_cls_fn, X_ex, y_ex_c, d_cols, task="classification", mode="block", block_size=24, n_repeats=2 if quick else 4, seed=seed, top_k_indices=top_idx_c)
        perm_row_c = compute_permutation_importance(_cls_fn, X_ex, y_ex_c, d_cols, task="classification", mode="row", n_repeats=2 if quick else 3, seed=seed, top_k_indices=top_idx_c)

        grp_r = compute_grouped_permutation_importance(_reg_fn, X_ex, y_ex_r, d_cols, task="regression", mode="block", block_size=24, n_repeats=3 if quick else 5, seed=seed)
        grp_c = compute_grouped_permutation_importance(_cls_fn, X_ex, y_ex_c, d_cols, task="classification", mode="block", block_size=24, n_repeats=3 if quick else 5, seed=seed)

        # SHAP on bounded 2024 sample using compatible tree model (prefer LightGBM or XGBoost or selected)
        shap_n = min(len(eval_df), 120 if quick else 800)
        shap_idx = _chronological_subset_indices(len(eval_df), shap_n)
        shap_reg_target = reg_candidates.get("LightGBM", reg_candidates.get("XGBoost", selected_reg_entry))
        shap_cls_target = cls_candidates.get("LightGBM", cls_candidates.get("XGBoost", selected_cls_entry))
        shap_reg_df, shap_reg_meta = compute_shap_summary(shap_reg_target["model"], X_ev_140[shap_idx], d_cols, model_label=shap_reg_target["family"])
        shap_cls_df, shap_cls_meta = compute_shap_summary(shap_cls_target["model"], X_ev_140[shap_idx], d_cols, model_label=shap_cls_target["family"])

        fi_frames = [
            perm_blk_r.assign(task="regression", importance_type="block_permutation_24h"),
            perm_row_r.assign(task="regression", importance_type="row_permutation"),
            perm_blk_c.assign(task="classification", importance_type="block_permutation_24h"),
            perm_row_c.assign(task="classification", importance_type="row_permutation"),
        ]
        if shap_reg_df is not None:
            fi_frames.append(shap_reg_df.rename(columns={"mean_abs_shap": "importance_mean"}).assign(task="regression", importance_type="shap_tree_explainer", mode="shap", importance_std=0.0, baseline_score=0.0, feature_index=-1))
        if shap_cls_df is not None:
            fi_frames.append(shap_cls_df.rename(columns={"mean_abs_shap": "importance_mean"}).assign(task="classification", importance_type="shap_tree_explainer", mode="shap", importance_std=0.0, baseline_score=0.0, feature_index=-1))
        pd.concat(fi_frames, ignore_index=True).to_csv(reports_dir / "feature-importance.csv", index=False)

        pd.concat(
            [grp_r.assign(task="regression"), grp_c.assign(task="classification")],
            ignore_index=True,
        ).to_csv(reports_dir / "grouped-feature-importance.csv", index=False)

        # 9. Paired Temporal Block Bootstrap Uncertainty on 2024 (24h and 168h blocks)
        n_boot_rep = 60 if quick else 300
        blk_lengths = [24] if quick else [24, 168]
        unc_rows: list[dict[str, Any]] = []

        second_reg_lbl = [r["model_label"] for _, r in reg_lb_df.iterrows() if r["model_label"] != best_reg_label and r["train_scope"] == "full_train" and r["model_family"] == "TreeEnsemble"]
        second_cls_lbl = [r["model_label"] for _, r in cls_lb_df.iterrows() if r["model_label"] != best_cls_label and r["train_scope"] == "full_train" and r["model_family"] == "TreeEnsemble"]

        reg_pairs = [(f"{best_reg_label} vs Ridge 140F", best_reg_pred_24, ridge_24)]
        if second_reg_lbl:
            reg_pairs.append((f"{best_reg_label} vs {second_reg_lbl[0]}", best_reg_pred_24, eval_reg_preds[second_reg_lbl[0]]))

        cls_pairs = [(f"{best_cls_label} vs LogReg 140F", best_cls_prob_24, lr140_24)]
        if second_cls_lbl:
            cls_pairs.append((f"{best_cls_label} vs {second_cls_lbl[0]}", best_cls_prob_24, eval_cls_probs[second_cls_lbl[0]]))

        for bl in blk_lengths:
            if bl > len(y_reg_eval):
                continue
            for cmp_lbl, pa, pb in reg_pairs:
                for mtr in ("rmse", "mae"):
                    res_b = paired_block_bootstrap(y_reg_eval, pa, pb, metric=mtr, block_length=bl, n_replicates=n_boot_rep, seed=seed)
                    unc_rows.append({"comparison": cmp_lbl, **res_b})
            for cmp_lbl, pa, pb in cls_pairs:
                for mtr in ("ap", "brier"):
                    res_b = paired_block_bootstrap(y_cls_eval, pa, pb, metric=mtr, block_length=bl, n_replicates=n_boot_rep, seed=seed)
                    unc_rows.append({"comparison": cmp_lbl, **res_b})

        _write_json(
            reports_dir / "uncertainty-analysis.json",
            {
                "evaluation_period": "eval_2024",
                "n_replicates": n_boot_rep,
                "block_lengths_hours": blk_lengths,
                "assumptions": "Moving block bootstrap preserves local serial dependence within blocks; blocks are treated as approximately stationary replicates across 2024.",
                "comparisons": unc_rows,
            },
        )

        analysis_duration_sec = time.perf_counter() - t_ana_start

        # 10. Generate all 26 Figures
        t_viz_start = time.perf_counter()
        cm_def = confusion_matrix_array(y_cls_eval, (best_cls_prob_24 >= 0.5).astype(int))
        cm_tun = confusion_matrix_array(y_cls_eval, (best_cls_prob_24 >= best_cls_thr).astype(int))
        generated_figs = generate_ensemble_figures(
            figures_dir=figures_dir,
            sample_tree_reg=custom_dt_full_r,
            tree_df=tree_df,
            curves_df=pd.DataFrame(curve_rows),
            rf_sub_df=pd.DataFrame(rf_sub_rows),
            oob_df=pd.DataFrame(oob_rows),
            ada_df=ada_df,
            gb_reg_hist={"train_loss": custom_gbr.train_loss_history_, "dev_loss": custom_gbr.dev_loss_history_, "best_iteration": custom_gbr.best_iteration_},
            gb_cls_hist={"train_loss": custom_gbc.train_loss_history_, "dev_loss": custom_gbc.dev_loss_history_, "best_iteration": custom_gbc.best_iteration_},
            reg_lb=reg_lb_df,
            eval_origins=eval_origins,
            y_reg_eval=y_reg_eval,
            best_reg_pred=best_reg_pred_24,
            ridge_reg_pred=ridge_24,
            best_reg_name=best_reg_label,
            cls_lb=cls_lb_df,
            roc_curves=roc_plot_items,
            pr_curves=pr_plot_items,
            eval_prevalence=float(np.mean(y_cls_eval == 1)),
            cm_default=cm_def,
            cm_tuned=cm_tun,
            thr_tuned=best_cls_thr,
            best_cls_name=best_cls_label,
            calib_curves=calib_plot_items,
            regime_reg_df=pd.DataFrame(reg_regime_rows),
            regime_cls_df=pd.DataFrame(cls_regime_rows),
            summer_df=pd.DataFrame(summer_rows),
            perm_reg_df=perm_blk_r,
            perm_cls_df=perm_blk_c,
            grp_reg_df=grp_r,
            grp_cls_df=grp_c,
            shap_reg_df=shap_reg_df,
            shap_cls_df=shap_cls_df,
            perm_row_reg_df=perm_row_r,
            perm_row_cls_df=perm_row_c,
            wf_df=wf_df,
            rt_df=rt_df,
            unc_rows=unc_rows,
        )
        visualization_duration_sec = time.perf_counter() - t_viz_start

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_elapsed_sec = time.perf_counter() - t_pipeline_start

    prov = _git_provenance()
    cfg_body = {
        "quick_mode": quick,
        "seed": seed,
        "n_jobs": n_jobs,
        "custom_subset_size": sub_n_custom,
        "selected_reg_family": selected_reg_entry["family"],
        "selected_cls_family": selected_cls_entry["family"],
    }
    exp_config = {
        "provenance": {
            **prov,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
            "external_libraries": ext_avail,
        },
        "datasets": {
            "reg_train_path": str(reg_tr_res),
            "reg_train_sha256": _sha256_file(reg_tr_res),
            "reg_val_path": str(reg_va_res),
            "reg_val_sha256": _sha256_file(reg_va_res),
            "cls_train_path": str(cls_tr_res),
            "cls_train_sha256": _sha256_file(cls_tr_res),
            "cls_val_path": str(cls_va_res),
            "cls_val_sha256": _sha256_file(cls_va_res),
            "sample_counts": {
                "train_2015_2022": int(len(train_df)),
                "dev_2023": int(len(dev_df)),
                "eval_2024": int(len(eval_df)),
                "year_isolated_combined": int(len(dev_df) + len(eval_df)),
            },
        },
        "hyperparameters_and_budgets": cfg_body,
        "config_sha256": hashlib.sha256(json.dumps(cfg_body, sort_keys=True).encode("utf-8")).hexdigest(),
        "computational_budget": {
            "total_elapsed_sec": total_elapsed_sec,
            "peak_traced_memory_mb": float(peak_mem_bytes / (1024.0 * 1024.0)),
            "selected_reg_artifact_bytes": reg_art_size,
            "selected_cls_artifact_bytes": cls_art_size,
            "phase_timings_sec": {
                "preprocessing": preprocess_duration_sec,
                "standardizer_140": sc_140_duration_sec,
                "pca_132": pca_duration_sec,
                "serialization": serialization_duration_sec,
                "error_shap_uncertainty_analysis": analysis_duration_sec,
                "visualization": visualization_duration_sec,
            },
        },
        "shap_status": {"regression": shap_reg_meta, "classification": shap_cls_meta},
        "generated_figures": [p.name for p in generated_figs],
        "holdout_policy": "2025 data was never opened, hashed, predicted, or evaluated.",
    }
    _write_json(reports_dir / "experiment-config.json", exp_config)

    # Write concise summary.md
    top_reg = reg_lb_df.iloc[0]
    top_cls = cls_lb_df.iloc[0]
    sel_reg_row = reg_lb_df[reg_lb_df["model_label"] == best_reg_label].iloc[0]
    sel_cls_row = cls_lb_df[cls_lb_df["model_label"] == best_cls_label].iloc[0]

    summary_md = f"""# EarthCast Task 07: Decision Trees, Ensemble Learning & Explainability

## 1. Chronological Protocol & Frozen Selection

- **Training (`2015–2022`)**: {len(train_df):,} origins. Used exclusively to fit custom CART/ensemble models, library ensembles, scalers, PCA, and weather regimes.
- **Development Selection (`dev_2023`)**: {len(dev_df):,} intra-year 2023 origins. Used exclusively for hyperparameter tuning, boosting early stopping, F1 threshold selection, and Platt/Isotonic calibrator fitting before writing `frozen-selection-manifest.json`.
- **Frozen Internal Comparison (`eval_2024`)**: {len(eval_df):,} intra-year 2024 origins evaluated once after freezing. Note: 2024 is an internal comparison period, not an untouched holdout set.
- **Holdout (`2025`)**: Strictly untouched and blocked prior to file reads.

## 2. Frozen 2023 Selections vs Highest Observed 2024 Results

- **Selected 2023 Temperature Model**: `{best_reg_label}` (2023 RMSE = `{sel_reg_row['dev_2023_rmse']:.4f} °C` -> **2024 RMSE = `{sel_reg_row['eval_2024_rmse']:.4f} °C`**, MAE = `{sel_reg_row['eval_2024_mae']:.4f} °C`, R² = `{sel_reg_row['eval_2024_r2']:.4f}`).
- **Highest Observed 2024 Temperature Model**: `{top_reg['model_label']}` (2024 RMSE = `{top_reg['eval_2024_rmse']:.4f} °C`) vs Ridge 140F (`{reg_lb_df[reg_lb_df['model_label']=='Ridge (alpha=0.01, 140F)']['eval_2024_rmse'].iloc[0]:.4f} °C`).
- **Selected 2023 Precipitation Model**: `{best_cls_label}` (2023 AP = `{sel_cls_row['dev_2023_pr_auc']:.4f}`, tuned thr = `{best_cls_thr:.3f}` -> **2024 AP = `{sel_cls_row['eval_2024_pr_auc']:.4f}`**, ROC-AUC = `{sel_cls_row['eval_2024_roc_auc']:.4f}`, tuned F1 = `{sel_cls_row['eval_2024_f1_tuned']:.4f}`).
- **Highest Observed 2024 Precipitation Model**: `{top_cls['model_label']}` (2024 AP = `{top_cls['eval_2024_pr_auc']:.4f}`) vs LogReg 140F (`{cls_lb_df[cls_lb_df['model_label']=='LogisticRegression (140F)']['eval_2024_pr_auc'].iloc[0]:.4f}`).
- **Runtime**: `{total_elapsed_sec:.2f}s`, Peak traced memory: `{peak_mem_bytes / (1024.0 * 1024.0):.1f} MB`.
"""
    (reports_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    return {
        "reports_dir": str(reports_dir),
        "artifacts_dir": str(artifacts_dir),
        "selected_reg_model": best_reg_label,
        "selected_reg_2024_rmse": float(sel_reg_row["eval_2024_rmse"]),
        "selected_cls_model": best_cls_label,
        "selected_cls_2024_ap": float(sel_cls_row["eval_2024_pr_auc"]),
        "figure_count": len(generated_figs),
        "total_elapsed_sec": total_elapsed_sec,
        "peak_memory_mb": float(peak_mem_bytes / (1024.0 * 1024.0)),
    }


def reproduce_affected_task07_timings(
    *,
    reg_train_path: Path = DEFAULT_REG_TRAIN_PATH,
    reg_val_path: Path = DEFAULT_REG_VAL_PATH,
    reg_split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
    cls_train_path: Path = DEFAULT_CLASSIFICATION_TRAIN_PATH,
    cls_val_path: Path = DEFAULT_CLASSIFICATION_VAL_PATH,
    cls_split_manifest_path: Path = DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    feature_manifest_path: Path = DEFAULT_FEATURE_MANIFEST,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    require_canonical_paths: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Re-benchmark affected Task 07 timing entries using original configs & fingerprints.

    Preserves all historical Task 07 forecast accuracy metrics and previously measured
    tree-ensemble timings untouched; replaces hard-coded constant timings with real
    ``time.perf_counter`` measurements and marks any unrecoverable historical values as
    explicitly unavailable (NaN).
    """
    from earthcast.ensemble_visualization import plot_25_training_inference_cost

    reg_manifest = load_split_manifest(reg_split_manifest_path) if reg_split_manifest_path.exists() else None
    use_default_reg = (reg_train_path == DEFAULT_REG_TRAIN_PATH) and (reg_val_path == DEFAULT_REG_VAL_PATH)
    reg_tr_res, reg_va_res = validate_input_paths_before_read(
        reg_train_path,
        reg_val_path,
        split_manifest=reg_manifest,
        expected_train_sha256=TRUSTED_REGRESSION_FINGERPRINTS["train"] if use_default_reg else None,
        expected_val_sha256=TRUSTED_REGRESSION_FINGERPRINTS["validation"] if use_default_reg else None,
        require_canonical_paths=require_canonical_paths,
    )
    cls_manifest = (
        json.loads(cls_split_manifest_path.read_text(encoding="utf-8"))
        if cls_split_manifest_path.exists()
        else None
    )
    cls_exp_tr_sha = cls_manifest.get("output_files", {}).get("train", {}).get("sha256") if cls_manifest else None
    cls_exp_va_sha = cls_manifest.get("output_files", {}).get("validation", {}).get("sha256") if cls_manifest else None
    cls_tr_res, cls_va_res = validate_classification_paths_before_read(
        cls_train_path,
        cls_val_path,
        split_manifest=cls_manifest,
        expected_train_sha256=cls_exp_tr_sha,
        expected_val_sha256=cls_exp_va_sha,
        require_canonical_paths=require_canonical_paths,
    )

    exp_cfg_path = reports_dir / "experiment-config.json"
    exp_cfg = json.loads(exp_cfg_path.read_text(encoding="utf-8"))
    ds_meta = exp_cfg["datasets"]
    if _sha256_file(reg_tr_res) != ds_meta["reg_train_sha256"] or _sha256_file(cls_tr_res) != ds_meta["cls_train_sha256"]:
        raise ValueError("Dataset SHA-256 mismatch against original Task 07 experiment-config.json.")

    feature_manifest = load_feature_manifest(feature_manifest_path)
    feature_columns = [item["feature_name"] for item in feature_manifest["features"]]
    t7_groups = build_task07_feature_groups(feature_manifest)
    t7_group_map = {g.key: g for g in t7_groups}

    reg_tr_raw = pd.read_parquet(reg_tr_res)
    reg_va_raw = pd.read_parquet(reg_va_res)
    validate_split_frames(
        reg_tr_raw,
        reg_va_raw,
        horizon_hours=24,
        target_column="target_temperature_24h",
        allowlist=feature_columns,
        split_manifest=reg_manifest,
        forbidden_years=(2025,),
    )
    cls_tr_raw = pd.read_parquet(cls_tr_res)
    cls_va_raw = pd.read_parquet(cls_va_res)
    cls_tr_df, _, cls_eval_2024 = _validate_classification_frames(cls_tr_raw, cls_va_raw, feature_columns, split_manifest=cls_manifest)

    reg_va_orig = pd.to_datetime(reg_va_raw["forecast_origin"], utc=True)
    reg_va_targ = pd.to_datetime(reg_va_raw["target_timestamp"], utc=True)
    eval_df = reg_va_raw.loc[(reg_va_orig.dt.year == 2024) & (reg_va_targ.dt.year == 2024)].reset_index(drop=True)
    train_df = reg_tr_raw.reset_index(drop=True)

    d_cols = list(t7_group_map["D_full_140"].features)
    c_cols = list(t7_group_map["C_meteo_history_87"].features)
    u4_cols = [c for c in d_cols if c not in CALENDAR_FEATURES]
    X_tr_140 = train_df[d_cols].to_numpy(dtype=np.float64)
    X_ev_140 = eval_df[d_cols].to_numpy(dtype=np.float64)
    y_reg_tr = train_df["target_temperature_24h"].to_numpy(dtype=np.float64)
    y_cls_tr = cls_tr_df["target_rain_24h"].to_numpy(dtype=np.int64)

    n_fit_full = int(len(train_df))
    n_eval_rows = int(len(eval_df))

    measured: dict[tuple[str, str], dict[str, Any]] = {}
    with threadpool_limits(limits=1, user_api="blas"):
        t0 = time.perf_counter()
        sc_140 = Standardizer().fit(X_tr_140, feature_names=d_cols)
        X_140_tr_std = sc_140.transform(X_tr_140)
        X_140_eval_std = sc_140.transform(X_ev_140)
        sc140_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        sc_87 = Standardizer().fit(train_df[c_cols].to_numpy(dtype=np.float64), feature_names=c_cols)
        X_87_tr_std = sc_87.transform(train_df[c_cols].to_numpy(dtype=np.float64))
        X_87_eval_std = sc_87.transform(eval_df[c_cols].to_numpy(dtype=np.float64))
        sc87_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        pca_132 = NumPyPCA(n_components=min(132, len(X_140_tr_std), 140)).fit(X_140_tr_std, feature_names=d_cols)
        X_pca132_tr = pca_132.transform(X_140_tr_std)
        X_pca132_eval = pca_132.transform(X_140_eval_std)
        pca_s = time.perf_counter() - t0
        X_pca75_tr = X_pca132_tr[:, : min(75, X_pca132_tr.shape[1])]
        X_pca75_eval = X_pca132_eval[:, : min(75, X_pca132_tr.shape[1])]

        # Baselines
        for lbl, cls_obj, fit_args, pred_args, pred_fn in (
            ("Persistence (24h)", PersistenceModel(horizon_hours=24), (train_df,), (eval_df,), "predict"),
            ("Climatology", ClimatologyModel(horizon_hours=24, target_timestamp_column="target_timestamp", target_value_column="target_temperature_24h"), (train_df,), (eval_df,), "predict"),
        ):
            t0 = time.perf_counter()
            m = cls_obj.fit(*fit_args)
            fs = time.perf_counter() - t0
            t0 = time.perf_counter()
            getattr(m, pred_fn)(*pred_args)
            ins = time.perf_counter() - t0
            measured[("regression", lbl)] = {"fit": fs, "infer": ins, "prep": 0.0, "prov": "task08_targeted_rebenchmark"}

        for lbl, cls_obj, fit_args, pred_args, pred_fn in (
            ("Historical Prevalence", HistoricalPrevalenceBaseline(), (cls_tr_df, y_cls_tr), (cls_eval_2024,), "predict_proba"),
            ("Calendar (Month, Hour)", CalendarProbabilityBaseline(), (cls_tr_df, y_cls_tr), (cls_eval_2024,), "predict_proba"),
            ("24h Precip Persistence", PrecipitationPersistenceBaseline(), (cls_tr_df,), (cls_eval_2024,), "predict"),
        ):
            t0 = time.perf_counter()
            m = cls_obj.fit(*fit_args)
            fs = time.perf_counter() - t0
            t0 = time.perf_counter()
            getattr(m, pred_fn)(*pred_args)
            ins = time.perf_counter() - t0
            measured[("classification", lbl)] = {"fit": fs, "infer": ins, "prep": 0.0, "prov": "task08_targeted_rebenchmark"}

        # Linear models (OLS, PCA+Ridge, LogReg 87/140/PCA75, LinearSVM)
        t0 = time.perf_counter()
        ols = NumPyLinearRegression().fit(X_140_tr_std, y_reg_tr)
        fs = time.perf_counter() - t0
        t0 = time.perf_counter()
        ols.predict(X_140_eval_std)
        ins = time.perf_counter() - t0
        measured[("regression", "OLS (140F)")] = {"fit": fs, "infer": ins, "prep": sc140_s, "prov": "task08_targeted_rebenchmark"}

        t0 = time.perf_counter()
        rpca = RidgeRegression(alpha=0.01, solver="analytical").fit(X_pca132_tr, y_reg_tr)
        fs = time.perf_counter() - t0
        t0 = time.perf_counter()
        rpca.predict(X_pca132_eval)
        ins = time.perf_counter() - t0
        measured[("regression", "PCA(132) + Ridge")] = {"fit": fs, "infer": ins, "prep": sc140_s + pca_s, "prov": "task08_targeted_rebenchmark"}

        for lbl, X_tr_i, X_ev_i, mdl_cls, fn, prep_i in (
            ("LogisticRegression (87F)", X_87_tr_std, X_87_eval_std, LogisticRegression(l2_lambda=1e-4, optimizer=Adam(0.01), batch_size=512, max_epochs=45, seed=seed), "predict_proba", sc87_s),
            ("LogisticRegression (140F)", X_140_tr_std, X_140_eval_std, LogisticRegression(l2_lambda=1e-4, optimizer=Adam(0.01), batch_size=512, max_epochs=45, seed=seed), "predict_proba", sc140_s),
            ("PCA(75) + LogReg", X_pca75_tr, X_pca75_eval, LogisticRegression(l2_lambda=1e-4, optimizer=Adam(0.01), batch_size=512, max_epochs=45, seed=seed), "predict_proba", sc140_s + pca_s),
            ("LinearSVM (140F, hinge)", X_140_tr_std, X_140_eval_std, LinearSVM(l2_lambda=1e-4, optimizer=Adam(0.01), batch_size=512, max_epochs=45, seed=seed), "decision_function", sc140_s),
        ):
            t0 = time.perf_counter()
            mdl = mdl_cls.fit(X_tr_i, y_cls_tr)
            fs = time.perf_counter() - t0
            t0 = time.perf_counter()
            getattr(mdl, fn)(X_ev_i)
            ins = time.perf_counter() - t0
            measured[("classification", lbl)] = {"fit": fs, "infer": ins, "prep": prep_i, "prov": "task08_targeted_rebenchmark"}

        # HGB Representation comparisons: re-time eval_2024 inference with original fit configs (preserve original fit_duration_sec)
        sc_u4 = Standardizer().fit(train_df[u4_cols].to_numpy(dtype=np.float64), feature_names=u4_cols)
        regime_km = KMeans.load(TASK06_KMEANS_ARTIFACT) if TASK06_KMEANS_ARTIFACT.exists() else KMeans(n_clusters=4, init="k-means++", n_init=10, max_iter=300, random_state=seed).fit(sc_u4.transform(train_df[u4_cols].to_numpy(dtype=np.float64)))
        reg_tr_lbl = regime_km.predict(sc_u4.transform(train_df[u4_cols].to_numpy(dtype=np.float64)))
        reg_ev_lbl = regime_km.predict(sc_u4.transform(eval_df[u4_cols].to_numpy(dtype=np.float64)))
        reg_tr_dist = regime_km.transform(sc_u4.transform(train_df[u4_cols].to_numpy(dtype=np.float64)))
        reg_ev_dist = regime_km.transform(sc_u4.transform(eval_df[u4_cols].to_numpy(dtype=np.float64)))

        def _oh(lbl_arr: np.ndarray) -> np.ndarray:
            arr = np.zeros((len(lbl_arr), regime_km.n_clusters), dtype=np.float64)
            arr[np.arange(len(lbl_arr)), lbl_arr] = 1.0
            return arr

        rep_arrays = {
            "A_current_11": (train_df[list(t7_group_map["A_current_11"].features)].to_numpy(dtype=np.float64), eval_df[list(t7_group_map["A_current_11"].features)].to_numpy(dtype=np.float64), eval_df[list(t7_group_map["A_current_11"].features)].to_numpy(dtype=np.float64)),
            "B_current_calendar_19": (train_df[list(t7_group_map["B_current_calendar_19"].features)].to_numpy(dtype=np.float64), eval_df[list(t7_group_map["B_current_calendar_19"].features)].to_numpy(dtype=np.float64), eval_df[list(t7_group_map["B_current_calendar_19"].features)].to_numpy(dtype=np.float64)),
            "C_meteo_history_87": (train_df[c_cols].to_numpy(dtype=np.float64), eval_df[c_cols].to_numpy(dtype=np.float64), eval_df[c_cols].to_numpy(dtype=np.float64)),
            "E_full_plus_regimes": (np.hstack([X_tr_140, _oh(reg_tr_lbl), reg_tr_dist]), np.hstack([X_ev_140, _oh(reg_ev_lbl), reg_ev_dist]), np.hstack([X_ev_140, _oh(reg_ev_lbl), reg_ev_dist])),
            "F_pca": (X_pca132_tr, X_pca132_eval, X_pca75_eval),
        }
        for rk, (r_tr, r_ev_reg, r_ev_cls) in rep_arrays.items():
            m_r = SklearnHistGradientBoostingRegressor(max_iter=220, learning_rate=0.04, max_depth=5, min_samples_leaf=30, l2_regularization=1.0, random_state=seed).fit(r_tr, y_reg_tr)
            t0 = time.perf_counter()
            m_r.predict(r_ev_reg)
            ins_r = time.perf_counter() - t0
            measured[("regression", f"HGB ({rk})")] = {"fit": None, "infer": ins_r, "prep": 0.0, "prov": "task08_targeted_rebenchmark_infer"}

            r_tr_c = X_pca75_tr if rk == "F_pca" else r_tr
            m_c = SklearnHistGradientBoostingClassifier(max_iter=220, learning_rate=0.04, max_depth=5, min_samples_leaf=30, l2_regularization=1.0, random_state=seed).fit(r_tr_c, y_cls_tr)
            t0 = time.perf_counter()
            m_c.predict_proba(r_ev_cls)[:, 1]
            ins_c = time.perf_counter() - t0
            measured[("classification", f"HGB ({rk})")] = {"fit": None, "infer": ins_c, "prep": 0.0, "prov": "task08_targeted_rebenchmark_infer"}

        # Saved custom artifacts: re-time eval_2024 inference directly from trusted JSON artifacts
        for task_k, art_name, loader, fn, lbl in (
            ("regression", "custom_rf_reg_subset.json", RandomForestRegressor, "predict", "Custom RandomForest (50t)"),
            ("regression", "custom_gbr_subset.json", GradientBoostingRegressor, "predict", "Custom GradBoost (80s)"),
            ("classification", "custom_gbc_subset.json", GradientBoostingClassifier, "predict_proba", "Custom GradBoost (78s)"),
        ):
            ap = artifacts_dir / art_name
            if ap.exists():
                mdl_c = loader.load(ap)
                t0 = time.perf_counter()
                getattr(mdl_c, fn)(X_ev_140)
                ins_c = time.perf_counter() - t0
                measured[(task_k, lbl)] = {"fit": None, "infer": ins_c, "prep": 0.0, "prov": "task08_artifact_infer_rebenchmark"}

    unavailable_custom_infer = {
        ("regression", "Custom Bagging (50t)"),
        ("classification", "Custom Bagging (50t)"),
        ("classification", "Custom RandomForest (50t)"),
        ("classification", "Custom BinaryAdaBoost (40s)"),
    }

    def _apply_updates(df: pd.DataFrame, default_task: str | None = None) -> pd.DataFrame:
        out = df.copy()
        if "fit_sample_count" not in out.columns:
            out["fit_sample_count"] = out["train_scope"].apply(lambda s: int(str(s).split("=", 1)[1]) if str(s).startswith("subset_n=") else n_fit_full)
        if "eval_sample_count" not in out.columns:
            out["eval_sample_count"] = n_eval_rows
        if "preprocess_duration_sec" not in out.columns:
            out["preprocess_duration_sec"] = 0.0
        if "timing_provenance" not in out.columns:
            out["timing_provenance"] = "task07_original"

        for idx, row in out.iterrows():
            task_k = default_task if default_task is not None else str(row["task"])
            lbl = str(row["model_label"])
            key = (task_k, lbl)
            if key in measured:
                m_info = measured[key]
                if m_info["fit"] is not None:
                    out.at[idx, "fit_duration_sec"] = m_info["fit"]
                out.at[idx, "infer_duration_sec"] = m_info["infer"]
                out.at[idx, "preprocess_duration_sec"] = m_info["prep"]
                out.at[idx, "timing_provenance"] = m_info["prov"]
            elif key in unavailable_custom_infer:
                out.at[idx, "infer_duration_sec"] = float("nan")
                out.at[idx, "timing_provenance"] = "unavailable_historical_infer"
            elif lbl == "Ridge (alpha=0.01, 140F)":
                out.at[idx, "preprocess_duration_sec"] = sc140_s
                out.at[idx, "timing_provenance"] = "task07_original"
        return out

    reg_lb_df = _apply_updates(pd.read_csv(reports_dir / "regression-leaderboard.csv"), default_task="regression")
    cls_lb_df = _apply_updates(pd.read_csv(reports_dir / "classification-leaderboard.csv"), default_task="classification")
    rt_df = _apply_updates(pd.read_csv(reports_dir / "runtime-benchmark.csv"), default_task=None)

    reg_lb_df.to_csv(reports_dir / "regression-leaderboard.csv", index=False)
    cls_lb_df.to_csv(reports_dir / "classification-leaderboard.csv", index=False)
    rt_df.to_csv(reports_dir / "runtime-benchmark.csv", index=False)

    # Mark unmeasured 0.0 placeholders in tree-complexity-results.csv explicitly as unavailable (NaN)
    tree_path = reports_dir / "tree-complexity-results.csv"
    if tree_path.exists():
        tree_df = pd.read_csv(tree_path)
        for idx, r in tree_df.iterrows():
            exp_name = str(r["experiment"])
            if exp_name == "leaf_sweep" and float(r["infer_duration_sec"]) == 0.0:
                tree_df.at[idx, "infer_duration_sec"] = float("nan")
            if exp_name.startswith("sklearn_ccp_alpha_"):
                if float(r["fit_duration_sec"]) == 0.0:
                    tree_df.at[idx, "fit_duration_sec"] = float("nan")
                if float(r["infer_duration_sec"]) == 0.0:
                    tree_df.at[idx, "infer_duration_sec"] = float("nan")
                if float(r["serialized_bytes"]) == 0.0:
                    tree_df.at[idx, "serialized_bytes"] = float("nan")
        tree_df.to_csv(tree_path, index=False)

    # Re-render Fig 25 cleanly with unavailable markers
    plot_25_training_inference_cost(rt_df, reports_dir / "figures" / "25_training_inference_cost.png")

    exp_cfg["corrected_timing_provenance"] = {
        **_git_provenance(),
        "corrected_at_note": "Targeted Task 07 benchmark timing correction: replaced hard-coded timings with time.perf_counter() measurements using original configs/fingerprints and marked unrecoverable historical subset inference values as NaN (unavailable).",
        "thread_budget": {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        "eval_sample_count": n_eval_rows,
        "fit_sample_count_full": n_fit_full,
        "preprocessing_sec": {"standardizer_140": sc140_s, "standardizer_87": sc87_s, "pca_132": pca_s},
    }
    _write_json(exp_cfg_path, exp_cfg)
    return {
        "updated_regression_rows": int(len(reg_lb_df)),
        "updated_classification_rows": int(len(cls_lb_df)),
        "updated_runtime_rows": int(len(rt_df)),
        "rebenchmarked_entries": len(measured),
        "unavailable_infer_entries": len(unavailable_custom_infer),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Task 07 tree, ensemble, and explainability experiments.")
    parser.add_argument("--reg-train-path", type=Path, default=DEFAULT_REG_TRAIN_PATH)
    parser.add_argument("--reg-val-path", type=Path, default=DEFAULT_REG_VAL_PATH)
    parser.add_argument("--reg-split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST_PATH)
    parser.add_argument("--cls-train-path", type=Path, default=DEFAULT_CLASSIFICATION_TRAIN_PATH)
    parser.add_argument("--cls-val-path", type=Path, default=DEFAULT_CLASSIFICATION_VAL_PATH)
    parser.add_argument("--cls-split-manifest", type=Path, default=DEFAULT_CLASSIFICATION_SPLIT_MANIFEST)
    parser.add_argument("--feature-manifest", type=Path, default=DEFAULT_FEATURE_MANIFEST)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--quick", action="store_true", help="Run reduced grids/subsets for fast verification.")
    parser.add_argument("--correct-timings-only", action="store_true", help="Run targeted Task 07 timing correction without rerunning HP search.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    args = _build_arg_parser().parse_args(argv)
    use_canonical = (
        args.reg_train_path == DEFAULT_REG_TRAIN_PATH
        and args.reg_val_path == DEFAULT_REG_VAL_PATH
        and args.cls_train_path == DEFAULT_CLASSIFICATION_TRAIN_PATH
        and args.cls_val_path == DEFAULT_CLASSIFICATION_VAL_PATH
    )
    if args.correct_timings_only:
        res = reproduce_affected_task07_timings(
            reg_train_path=args.reg_train_path,
            reg_val_path=args.reg_val_path,
            reg_split_manifest_path=args.reg_split_manifest,
            cls_train_path=args.cls_train_path,
            cls_val_path=args.cls_val_path,
            cls_split_manifest_path=args.cls_split_manifest,
            feature_manifest_path=args.feature_manifest,
            reports_dir=args.reports_dir,
            artifacts_dir=args.artifacts_dir,
            require_canonical_paths=use_canonical,
            seed=args.seed,
        )
    else:
        res = run_ensemble_experiments(
            reg_train_path=args.reg_train_path,
            reg_val_path=args.reg_val_path,
            reg_split_manifest_path=args.reg_split_manifest,
            cls_train_path=args.cls_train_path,
            cls_val_path=args.cls_val_path,
            cls_split_manifest_path=args.cls_split_manifest,
            feature_manifest_path=args.feature_manifest,
            reports_dir=args.reports_dir,
            artifacts_dir=args.artifacts_dir,
            quick=args.quick,
            require_canonical_paths=use_canonical,
            seed=args.seed,
            n_jobs=args.n_jobs,
        )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
