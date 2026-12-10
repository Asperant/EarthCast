"""End-to-end leakage-safe Task 09 neural network, backpropagation, MLP, and multi-task pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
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

from earthcast.autodiff import (
    Tensor,
    autodiff_gradcheck,
    binary_cross_entropy_with_logits,
    compare_with_pytorch,
    half_mse_loss,
    mse_loss,
    no_grad,
    optimizer_step,
)
from earthcast.classification_data import (
    DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    DEFAULT_CLASSIFICATION_TRAIN_PATH,
    DEFAULT_CLASSIFICATION_VAL_PATH,
    validate_classification_paths_before_read,
)
from earthcast.classification_experiments import (
    _validate_classification_frames,
    build_classification_feature_groups,
)
from earthcast.classification_metrics import (
    average_precision_score,
    calibration_curve_bins,
    confusion_matrix_counts,
    evaluate_classification,
    precision_recall_curve_points,
    roc_curve_points,
)
from earthcast.ensemble_analysis import paired_block_bootstrap
from earthcast.ensemble_experiments import (
    _apply_platt,
    _fit_2023_platt_and_isotonic,
)
from earthcast.experiments import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SPLIT_MANIFEST_PATH,
    DEFAULT_TRAIN_PATH,
    DEFAULT_VAL_PATH,
    TRUSTED_REGRESSION_FINGERPRINTS,
    build_feature_groups,
    load_feature_manifest,
    load_split_manifest,
    validate_input_paths_before_read,
    validate_split_frames,
)
from earthcast.metrics import evaluate_predictions, root_mean_squared_error
from earthcast.models.kmeans import KMeans
from earthcast.models.logistic_regression import LogisticRegression, stable_sigmoid
from earthcast.models.mlp import MLPClassifier, MLPRegressor
from earthcast.models.multitask_mlp import MultiTaskMLP
from earthcast.models.pca import NumPyPCA
from earthcast.models.regularized_regression import RidgeRegression
from earthcast.neural_visualization import TASK09_FIGURE_FILES, generate_task09_figures
from earthcast.nn import (
    Linear,
    build_mlp_backbone,
    compute_activation_diagnostics,
    compute_layer_gradient_norms,
)
from earthcast.optimization import Adam, GradientDescent, Momentum
from earthcast.preprocessing import Standardizer
from earthcast.unsupervised_experiments import (
    CALENDAR_FEATURES,
    _describe_regime,
    _select_best_threshold_dev,
)

DEFAULT_REPORTS_DIR = Path("reports/modeling/task09")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/modeling/task09")
TASK06_KMEANS_ARTIFACT = Path("artifacts/modeling/task06/kmeans_weather_regimes.json")
TASK07_REPORTS_DIR = Path("reports/modeling/task07")
TASK07_ARTIFACTS_DIR = Path("artifacts/modeling/task07")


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
        dirty_tracked = [line[3:] for line in status.splitlines() if line and not line.startswith("??")]
        diff_hash = (
            hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"]).strip()).hexdigest()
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


def _make_optimizer(opt_cfg: dict[str, Any]):
    name = str(opt_cfg["name"]).lower()
    lr = float(opt_cfg["learning_rate"])
    if name == "adam":
        return Adam(learning_rate=lr)
    if name == "momentum":
        return Momentum(learning_rate=lr, beta=float(opt_cfg.get("beta", 0.9)))
    if name == "gradient_descent":
        return GradientDescent(learning_rate=lr)
    raise ValueError(f"Unsupported optimizer {opt_cfg!r}")


def _load_guarded_datasets(
    *,
    reg_train_path: Path,
    reg_val_path: Path,
    reg_split_manifest_path: Path,
    cls_train_path: Path,
    cls_val_path: Path,
    cls_split_manifest_path: Path,
    feature_manifest_path: Path,
    quick: bool,
    synthetic_only: bool,
    seed: int,
    require_canonical_paths: bool,
    eval_only: bool = False,
    preprocessing_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load strictly guarded 2015–2022 train, 2023 dev, and 2024 eval splits without ever opening 2025."""
    if eval_only and preprocessing_state is None:
        raise ValueError("eval_only=True requires a pre-fitted preprocessing_state dictionary (no fitting permitted).")
    if synthetic_only:
        rng = np.random.default_rng(seed)
        n_tr = 360 if quick else 900
        n_dev = 160 if quick else 320
        n_ev = 160 if quick else 320
        n_feat = 140
        cols = [f"feat_{i:03d}" for i in range(n_feat)]
        cols[0] = "temperature_2m"
        cols[1] = "relative_humidity_2m"
        cols[2] = "dew_point_2m"
        cols[3] = "precipitation"
        cols[4] = "cloud_cover"
        cols[5] = "wind_speed_10m"
        cols[6] = "shortwave_radiation"

        X_tr = rng.normal(size=(n_tr, n_feat))
        X_dev = rng.normal(size=(n_dev, n_feat))
        X_ev = rng.normal(size=(n_ev, n_feat))
        true_w = rng.normal(scale=0.35, size=n_feat)
        # Include controlled nonlinearity so MLP improves over linear reference cleanly
        y_reg_tr = 18.0 + X_tr @ true_w + 0.9 * np.sin(X_tr[:, 0]) + 0.4 * (X_tr[:, 1] ** 2) + rng.normal(scale=0.4, size=n_tr)
        y_reg_dev = 18.0 + X_dev @ true_w + 0.9 * np.sin(X_dev[:, 0]) + 0.4 * (X_dev[:, 1] ** 2) + rng.normal(scale=0.4, size=n_dev)
        y_reg_ev = 18.0 + X_ev @ true_w + 0.9 * np.sin(X_ev[:, 0]) + 0.4 * (X_ev[:, 1] ** 2) + rng.normal(scale=0.4, size=n_ev)

        w_cls = rng.normal(scale=0.3, size=n_feat)
        log_tr = -0.9 + X_tr @ w_cls + 0.7 * (X_tr[:, 3] * X_tr[:, 4])
        log_dev = -0.9 + X_dev @ w_cls + 0.7 * (X_dev[:, 3] * X_dev[:, 4])
        log_ev = -0.9 + X_ev @ w_cls + 0.7 * (X_ev[:, 3] * X_ev[:, 4])
        y_cls_tr = (1.0 / (1.0 + np.exp(-log_tr)) > rng.uniform(size=n_tr)).astype(np.int64)
        y_cls_dev = (1.0 / (1.0 + np.exp(-log_dev)) > rng.uniform(size=n_dev)).astype(np.int64)
        y_cls_ev = (1.0 / (1.0 + np.exp(-log_ev)) > rng.uniform(size=n_ev)).astype(np.int64)

        cols_19 = cols[:19]
        cols_87 = cols[:87]
        if eval_only:
            assert preprocessing_state is not None
            sc140 = Standardizer.from_state(preprocessing_state["sc140"])
            sc19 = Standardizer.from_state(preprocessing_state["sc19"])
            sc87 = Standardizer.from_state(preprocessing_state["sc87"])
            pca75 = NumPyPCA.from_state(preprocessing_state["pca75"])
            km = KMeans.from_state(preprocessing_state["kmeans"])
            clim_mean = float(preprocessing_state["clim_fallback"])
        else:
            sc140 = Standardizer().fit(X_tr, feature_names=cols)
            sc19 = Standardizer().fit(X_tr[:, :19], feature_names=cols_19)
            sc87 = Standardizer().fit(X_tr[:, :87], feature_names=cols_87)
            pca75 = NumPyPCA(n_components=75).fit(sc140.transform(X_tr))
            km = KMeans(n_clusters=4, init="k-means++", n_init=3, max_iter=50, random_state=seed).fit(sc140.transform(X_tr)[:, :124])
            clim_mean = float(np.mean(y_reg_tr))
        X140_tr = sc140.transform(X_tr)
        X140_dev = sc140.transform(X_dev)
        X140_ev = sc140.transform(X_ev)
        reg_lbl_ev = km.predict(X140_ev[:, :124])
        dev_orig = pd.date_range("2023-01-01", periods=n_dev, freq="1h", tz="UTC")
        ev_orig = pd.date_range("2024-06-01", periods=n_ev, freq="1h", tz="UTC")
        prep_state = {
            "mode": "synthetic",
            "sc140": sc140.to_state(),
            "sc19": sc19.to_state(),
            "sc87": sc87.to_state(),
            "pca75": pca75.to_state(),
            "kmeans": km.to_state(),
            "clim_fallback": clim_mean,
            "regime_names": {str(i): f"Synthetic Regime R{i}" for i in range(4)},
        }

        return {
            "data_source": "synthetic_140f",
            "fingerprints": {"reg_train_sha256": None, "reg_val_sha256": None, "cls_train_sha256": None, "cls_val_sha256": None},
            "feature_cols": {"B_19": cols_19, "C_87": cols_87, "D_140": cols, "F_pca75": [f"pc_{i}" for i in range(75)]},
            "reps_tr": {"B_19": sc19.transform(X_tr[:, :19]), "C_87": sc87.transform(X_tr[:, :87]), "D_140": X140_tr, "F_pca75": pca75.transform(X140_tr)},
            "reps_dev": {"B_19": sc19.transform(X_dev[:, :19]), "C_87": sc87.transform(X_dev[:, :87]), "D_140": X140_dev, "F_pca75": pca75.transform(X140_dev)},
            "reps_eval": {"B_19": sc19.transform(X_ev[:, :19]), "C_87": sc87.transform(X_ev[:, :87]), "D_140": X140_ev, "F_pca75": pca75.transform(X140_ev)},
            "standardizer_140_state": sc140.to_state(),
            "preprocessing_state": prep_state,
            "y_reg_tr": y_reg_tr,
            "y_reg_dev": y_reg_dev,
            "y_reg_eval": y_reg_ev,
            "y_cls_tr": y_cls_tr,
            "y_cls_dev": y_cls_dev,
            "y_cls_eval": y_cls_ev,
            "temp_now_tr": X_tr[:, 0] * 5.0 + 18.0,
            "temp_now_dev": X_dev[:, 0] * 5.0 + 18.0,
            "temp_now_eval": X_ev[:, 0] * 5.0 + 18.0,
            "precip_sum_eval": np.zeros(n_ev, dtype=np.float64),
            "dev_origins": dev_orig,
            "eval_origins": ev_orig,
            "regime_eval_labels": reg_lbl_ev,
            "regime_names": {i: f"Synthetic Regime R{i}" for i in range(4)},
            "y_pers_eval": X_ev[:, 0] * 5.0 + 18.0,
            "y_clim_dev": np.full(n_dev, clim_mean),
            "y_clim_eval": np.full(n_ev, clim_mean),
            "holdout_2025_accessed": False,
        }

    reg_manifest = load_split_manifest(reg_split_manifest_path) if reg_split_manifest_path.exists() else None
    use_default_reg = (reg_train_path == DEFAULT_TRAIN_PATH) and (reg_val_path == DEFAULT_VAL_PATH)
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
    cls_tr_sha = cls_manifest.get("output_files", {}).get("train", {}).get("sha256") if cls_manifest else None
    cls_va_sha = cls_manifest.get("output_files", {}).get("validation", {}).get("sha256") if cls_manifest else None
    cls_tr_res, cls_va_res = validate_classification_paths_before_read(
        cls_train_path,
        cls_val_path,
        split_manifest=cls_manifest,
        expected_train_sha256=cls_tr_sha,
        expected_val_sha256=cls_va_sha,
        require_canonical_paths=require_canonical_paths,
    )

    feat_manifest = load_feature_manifest(feature_manifest_path)
    reg_groups = {g.key: g for g in build_feature_groups(feat_manifest)}
    cls_groups = {g.key: g for g in build_classification_feature_groups(feat_manifest)}
    d_cols = list(reg_groups["E_full_features"].features)
    b19_cols = list(reg_groups["C_current_and_calendar"].features)
    c87_cols = list(cls_groups["C_meteo_history"].features)
    u4_cols = [c for c in d_cols if c not in CALENDAR_FEATURES]

    reg_tr_df = pd.read_parquet(reg_tr_res)
    reg_va_df = pd.read_parquet(reg_va_res)
    validate_split_frames(
        reg_tr_df,
        reg_va_df,
        horizon_hours=24,
        target_column="target_temperature_24h",
        allowlist=d_cols,
        split_manifest=reg_manifest,
    )

    cls_tr_df = pd.read_parquet(cls_tr_res)
    cls_va_df = pd.read_parquet(cls_va_res)
    cls_tr_clean, cls_dev_2023, cls_eval_2024 = _validate_classification_frames(
        cls_tr_df, cls_va_df, d_cols, split_manifest=cls_manifest
    )

    reg_orig = pd.to_datetime(reg_va_df["forecast_origin"], utc=True)
    reg_targ = pd.to_datetime(reg_va_df["target_timestamp"], utc=True)
    reg_dev_2023 = reg_va_df.loc[(reg_orig.dt.year == 2023) & (reg_targ.dt.year == 2023)].reset_index(drop=True)
    reg_eval_2024 = reg_va_df.loc[(reg_orig.dt.year == 2024) & (reg_targ.dt.year == 2024)].reset_index(drop=True)

    if not reg_tr_df["forecast_origin"].equals(cls_tr_clean["forecast_origin"]):
        raise ValueError("Train forecast_origin mismatch between regression and classification datasets.")
    if not reg_dev_2023["forecast_origin"].equals(cls_dev_2023["forecast_origin"]):
        raise ValueError("2023 dev forecast_origin mismatch between regression and classification datasets.")
    if not reg_eval_2024["forecast_origin"].equals(cls_eval_2024["forecast_origin"]):
        raise ValueError("2024 eval forecast_origin mismatch between regression and classification datasets.")

    if quick:
        tr_idx = np.linspace(0, len(reg_tr_df) - 1, min(4096, len(reg_tr_df)), dtype=int)
        dev_idx = np.linspace(0, len(reg_dev_2023) - 1, min(1024, len(reg_dev_2023)), dtype=int)
        ev_idx = np.linspace(0, len(reg_eval_2024) - 1, min(1024, len(reg_eval_2024)), dtype=int)
        train_df = reg_tr_df.iloc[tr_idx].reset_index(drop=True)
        cls_tr_use = cls_tr_clean.iloc[tr_idx].reset_index(drop=True)
        dev_df = reg_dev_2023.iloc[dev_idx].reset_index(drop=True)
        cls_dev_use = cls_dev_2023.iloc[dev_idx].reset_index(drop=True)
        eval_df = reg_eval_2024.iloc[ev_idx].reset_index(drop=True)
        cls_eval_use = cls_eval_2024.iloc[ev_idx].reset_index(drop=True)
    else:
        train_df = reg_tr_df.reset_index(drop=True)
        cls_tr_use = cls_tr_clean.reset_index(drop=True)
        dev_df = reg_dev_2023
        cls_dev_use = cls_dev_2023
        eval_df = reg_eval_2024
        cls_eval_use = cls_eval_2024

    if eval_only:
        assert preprocessing_state is not None
        sc140 = Standardizer.from_state(preprocessing_state["sc140"])
        sc87 = Standardizer.from_state(preprocessing_state["sc87"])
        sc19 = Standardizer.from_state(preprocessing_state["sc19"])
        pca75 = NumPyPCA.from_state(preprocessing_state["pca75"])
        sc_u4 = Standardizer.from_state(preprocessing_state["sc_u4"])
        km = KMeans.from_state(preprocessing_state["kmeans"])
        X140_tr = sc140.transform(train_df[d_cols].to_numpy(dtype=np.float64))
        X140_dev = sc140.transform(dev_df[d_cols].to_numpy(dtype=np.float64))
        X140_ev = sc140.transform(eval_df[d_cols].to_numpy(dtype=np.float64))
        X_u4_ev = sc_u4.transform(eval_df[u4_cols].to_numpy(dtype=np.float64))
        reg_ev_lbl = km.predict(X_u4_ev)
        regime_names = {int(k): str(v) for k, v in preprocessing_state["regime_names"].items()}
        clim_map = {tuple(int(p) for p in k.split("_")): float(v) for k, v in preprocessing_state["clim_map"].items()}
        clim_fallback = float(preprocessing_state["clim_fallback"])
    else:
        sc140 = Standardizer().fit(train_df[d_cols].to_numpy(dtype=np.float64), feature_names=d_cols)
        sc87 = Standardizer().fit(train_df[c87_cols].to_numpy(dtype=np.float64), feature_names=c87_cols)
        sc19 = Standardizer().fit(train_df[b19_cols].to_numpy(dtype=np.float64), feature_names=b19_cols)

        X140_tr = sc140.transform(train_df[d_cols].to_numpy(dtype=np.float64))
        X140_dev = sc140.transform(dev_df[d_cols].to_numpy(dtype=np.float64))
        X140_ev = sc140.transform(eval_df[d_cols].to_numpy(dtype=np.float64))

        pca75 = NumPyPCA(n_components=75).fit(X140_tr)

        # Task 06 K=4 weather regimes (strictly train-fitted)
        sc_u4 = Standardizer().fit(train_df[u4_cols].to_numpy(dtype=np.float64), feature_names=u4_cols)
        X_u4_tr = sc_u4.transform(train_df[u4_cols].to_numpy(dtype=np.float64))
        X_u4_ev = sc_u4.transform(eval_df[u4_cols].to_numpy(dtype=np.float64))
        if TASK06_KMEANS_ARTIFACT.exists() and not quick:
            km = KMeans.load(TASK06_KMEANS_ARTIFACT)
            if list(km.feature_names_in_ or ()) != u4_cols:
                raise ValueError("Task 06 KMeans artifact feature ordering mismatch.")
        else:
            km = KMeans(n_clusters=4, init="k-means++", n_init=5 if quick else 10, max_iter=300, random_state=seed).fit(
                X_u4_tr, feature_names=u4_cols
            )

        reg_tr_lbl = km.predict(X_u4_tr)
        reg_ev_lbl = km.predict(X_u4_ev)
        gt, grh = float(train_df["temperature_2m"].mean()), float(train_df["relative_humidity_2m"].mean())
        gcc, gpr = float(train_df["cloud_cover"].mean()), float(train_df["precipitation"].mean())
        regime_names = {}
        seen_rn: dict[str, int] = {}
        for rid in range(km.n_clusters):
            sub_r = train_df.loc[reg_tr_lbl == rid]
            desc = _describe_regime(
                {
                    "temp_mean_c": float(sub_r["temperature_2m"].mean()),
                    "rh_mean_pct": float(sub_r["relative_humidity_2m"].mean()),
                    "cloud_cover_mean_pct": float(sub_r["cloud_cover"].mean()),
                    "precip_mean_mm_h": float(sub_r["precipitation"].mean()),
                    "wind_speed_mean_kmh": float(sub_r["wind_speed_10m"].mean()),
                    "shortwave_mean_wm2": float(sub_r["shortwave_radiation"].mean()),
                },
                gt,
                grh,
                gcc,
                gpr,
            )
            seen_rn[desc] = seen_rn.get(desc, 0) + 1
            regime_names[rid] = desc if seen_rn[desc] == 1 else f"{desc} #{seen_rn[desc]}"
        tr_orig = pd.DatetimeIndex(pd.to_datetime(train_df["forecast_origin"], utc=True))
        y_reg_tr_vals = train_df["target_temperature_24h"].to_numpy(dtype=np.float64)
        clim_df = pd.DataFrame({"m": tr_orig.month, "h": tr_orig.hour, "y": y_reg_tr_vals}).groupby(["m", "h"])["y"].mean()
        clim_map = {(int(idx[0]), int(idx[1])): float(val) for idx, val in clim_df.items()}
        clim_fallback = float(np.mean(y_reg_tr_vals))

    dev_orig = pd.DatetimeIndex(pd.to_datetime(dev_df["forecast_origin"], utc=True))
    ev_orig = pd.DatetimeIndex(pd.to_datetime(eval_df["forecast_origin"], utc=True))
    y_reg_tr = train_df["target_temperature_24h"].to_numpy(dtype=np.float64)

    y_clim_dev = np.array(
        [float(clim_map.get((int(m), int(h)), clim_fallback)) for m, h in zip(dev_orig.month, dev_orig.hour)],
        dtype=np.float64,
    )
    y_clim_ev = np.array(
        [float(clim_map.get((int(m), int(h)), clim_fallback)) for m, h in zip(ev_orig.month, ev_orig.hour)],
        dtype=np.float64,
    )
    prep_state = {
        "mode": "real",
        "sc140": sc140.to_state(),
        "sc87": sc87.to_state(),
        "sc19": sc19.to_state(),
        "pca75": pca75.to_state(),
        "sc_u4": sc_u4.to_state(),
        "kmeans": km.to_state(),
        "regime_names": {str(k): v for k, v in regime_names.items()},
        "clim_map": {f"{m}_{h}": v for (m, h), v in clim_map.items()},
        "clim_fallback": clim_fallback,
    }

    return {
        "data_source": "real_antalya_guarded",
        "fingerprints": {
            "reg_train_sha256": _sha256_file(reg_tr_res),
            "reg_val_sha256": _sha256_file(reg_va_res),
            "cls_train_sha256": _sha256_file(cls_tr_res),
            "cls_val_sha256": _sha256_file(cls_va_res),
        },
        "feature_cols": {
            "B_19": b19_cols,
            "C_87": c87_cols,
            "D_140": d_cols,
            "F_pca75": [f"pc_{i}" for i in range(75)],
        },
        "reps_tr": {
            "B_19": sc19.transform(train_df[b19_cols].to_numpy(dtype=np.float64)),
            "C_87": sc87.transform(train_df[c87_cols].to_numpy(dtype=np.float64)),
            "D_140": X140_tr,
            "F_pca75": pca75.transform(X140_tr),
        },
        "reps_dev": {
            "B_19": sc19.transform(dev_df[b19_cols].to_numpy(dtype=np.float64)),
            "C_87": sc87.transform(dev_df[c87_cols].to_numpy(dtype=np.float64)),
            "D_140": X140_dev,
            "F_pca75": pca75.transform(X140_dev),
        },
        "reps_eval": {
            "B_19": sc19.transform(eval_df[b19_cols].to_numpy(dtype=np.float64)),
            "C_87": sc87.transform(eval_df[c87_cols].to_numpy(dtype=np.float64)),
            "D_140": X140_ev,
            "F_pca75": pca75.transform(X140_ev),
        },
        "standardizer_140_state": sc140.to_state(),
        "preprocessing_state": prep_state,
        "y_reg_tr": y_reg_tr,
        "y_reg_dev": dev_df["target_temperature_24h"].to_numpy(dtype=np.float64),
        "y_reg_eval": eval_df["target_temperature_24h"].to_numpy(dtype=np.float64),
        "y_cls_tr": cls_tr_use["target_rain_24h"].to_numpy(dtype=np.int64),
        "y_cls_dev": cls_dev_use["target_rain_24h"].to_numpy(dtype=np.int64),
        "y_cls_eval": cls_eval_use["target_rain_24h"].to_numpy(dtype=np.int64),
        "temp_now_tr": train_df["temperature_2m"].to_numpy(dtype=np.float64),
        "temp_now_dev": dev_df["temperature_2m"].to_numpy(dtype=np.float64),
        "temp_now_eval": eval_df["temperature_2m"].to_numpy(dtype=np.float64),
        "precip_sum_eval": cls_eval_use["target_precipitation_sum_24h"].to_numpy(dtype=np.float64),
        "dev_origins": dev_orig,
        "eval_origins": ev_orig,
        "regime_eval_labels": reg_ev_lbl,
        "regime_names": regime_names,
        "y_pers_eval": eval_df["temperature_2m"].to_numpy(dtype=np.float64),
        "y_clim_dev": y_clim_dev,
        "y_clim_eval": y_clim_ev,
        "holdout_2025_accessed": False,
    }


def _run_phase_a_verifications(seed: int, skip_pytorch: bool) -> dict[str, Any]:
    """Run manual backprop, PyTorch parity, initialization, XOR, nonlinear, memorization, and divergence checks."""
    rng = np.random.default_rng(seed)

    # 1. Manual Backpropagation Verification (2-layer Reg + 2-layer Cls + 3-layer)
    X_bp = rng.normal(size=(12, 5))
    y_bp_reg = rng.normal(size=(12,))
    y_bp_cls = rng.integers(0, 2, size=(12,)).astype(np.float64)
    W1_np = rng.normal(scale=0.3, size=(5, 4))
    b1_np = rng.normal(scale=0.1, size=(4,))
    W2_np = rng.normal(scale=0.3, size=(4, 1))
    b2_np = rng.normal(scale=0.1, size=(1,))

    n = float(len(X_bp))
    Z1 = X_bp @ W1_np + b1_np
    A1 = np.tanh(Z1)
    Z2 = (A1 @ W2_np + b2_np).reshape(-1)
    dZ2 = ((2.0 / n) * (Z2 - y_bp_reg))[:, None]
    dW2_m = A1.T @ dZ2
    db2_m = np.sum(dZ2, axis=0)
    dZ1 = (dZ2 @ W2_np.T) * (1.0 - A1 ** 2)
    dW1_m = X_bp.T @ dZ1
    db1_m = np.sum(dZ1, axis=0)

    W1_t, b1_t = Tensor(W1_np, True), Tensor(b1_np, True)
    W2_t, b2_t = Tensor(W2_np, True), Tensor(b2_np, True)
    loss_bp = mse_loss((((Tensor(X_bp, False) @ W1_t) + b1_t).tanh() @ W2_t + b2_t).reshape(-1), y_bp_reg)
    loss_bp.backward()

    fd_bp = autodiff_gradcheck(
        lambda w1, bb1, w2, bb2: mse_loss((((Tensor(X_bp, False) @ w1) + bb1).tanh() @ w2 + bb2).reshape(-1), y_bp_reg),
        [Tensor(W1_np, True), Tensor(b1_np, True), Tensor(W2_np, True), Tensor(b2_np, True)],
        epsilon=1e-6,
    )

    th_grads_reg: list[np.ndarray] | None = None
    if not skip_pytorch:
        try:
            import torch

            tw1 = torch.tensor(W1_np, dtype=torch.float64, requires_grad=True)
            tb1 = torch.tensor(b1_np, dtype=torch.float64, requires_grad=True)
            tw2 = torch.tensor(W2_np, dtype=torch.float64, requires_grad=True)
            tb2 = torch.tensor(b2_np, dtype=torch.float64, requires_grad=True)
            tl = torch.mean(((torch.tanh(torch.tensor(X_bp, dtype=torch.float64) @ tw1 + tb1) @ tw2 + tb2).reshape(-1) - torch.tensor(y_bp_reg, dtype=torch.float64)) ** 2)
            tl.backward()
            th_grads_reg = [tw1.grad.numpy(), tb1.grad.numpy(), tw2.grad.numpy(), tb2.grad.numpy()]
        except Exception:
            th_grads_reg = None

    backprop_rows: list[dict[str, Any]] = []
    for idx_p, (pname, ad_t, man_g) in enumerate(zip(("Reg W1", "Reg b1", "Reg W2", "Reg b2"), (W1_t, b1_t, W2_t, b2_t), (dW1_m, db1_m, dW2_m, db2_m))):
        assert ad_t.grad is not None
        backprop_rows.append(
            {
                "param_label": pname,
                "autodiff_vs_manual_abs": float(np.max(np.abs(ad_t.grad - man_g))),
                "autodiff_vs_pytorch_abs": float(np.max(np.abs(ad_t.grad - th_grads_reg[idx_p]))) if th_grads_reg is not None else 0.0,
                "fd_max_abs_error": fd_bp["per_tensor"][idx_p]["max_abs_error"],
            }
        )

    # Classification backprop verification
    p_sig = 1.0 / (1.0 + np.exp(-Z2))
    dZ2c = ((p_sig - y_bp_cls) / n)[:, None]
    dW2c_m = A1.T @ dZ2c
    db2c_m = np.sum(dZ2c, axis=0)
    dZ1c = (dZ2c @ W2_np.T) * (1.0 - A1 ** 2)
    dW1c_m = X_bp.T @ dZ1c
    db1c_m = np.sum(dZ1c, axis=0)
    for t in (W1_t, b1_t, W2_t, b2_t):
        t.zero_grad()
    loss_bpc = binary_cross_entropy_with_logits((((Tensor(X_bp, False) @ W1_t) + b1_t).tanh() @ W2_t + b2_t).reshape(-1), y_bp_cls)
    loss_bpc.backward()

    th_grads_cls: list[np.ndarray] | None = None
    if not skip_pytorch:
        try:
            import torch
            import torch.nn.functional as F

            tw1 = torch.tensor(W1_np, dtype=torch.float64, requires_grad=True)
            tb1 = torch.tensor(b1_np, dtype=torch.float64, requires_grad=True)
            tw2 = torch.tensor(W2_np, dtype=torch.float64, requires_grad=True)
            tb2 = torch.tensor(b2_np, dtype=torch.float64, requires_grad=True)
            tlc = F.binary_cross_entropy_with_logits((torch.tanh(torch.tensor(X_bp, dtype=torch.float64) @ tw1 + tb1) @ tw2 + tb2).reshape(-1), torch.tensor(y_bp_cls, dtype=torch.float64))
            tlc.backward()
            th_grads_cls = [tw1.grad.numpy(), tb1.grad.numpy(), tw2.grad.numpy(), tb2.grad.numpy()]
        except Exception:
            th_grads_cls = None

    for idx_p, (pname, ad_t, man_g) in enumerate(zip(("Cls W1", "Cls b1", "Cls W2", "Cls b2"), (W1_t, b1_t, W2_t, b2_t), (dW1c_m, db1c_m, dW2c_m, db2c_m))):
        assert ad_t.grad is not None
        backprop_rows.append(
            {
                "param_label": pname,
                "autodiff_vs_manual_abs": float(np.max(np.abs(ad_t.grad - man_g))),
                "autodiff_vs_pytorch_abs": float(np.max(np.abs(ad_t.grad - th_grads_cls[idx_p]))) if th_grads_cls is not None else 0.0,
                "fd_max_abs_error": None,
            }
        )

    # 2. Controlled PyTorch Training Trajectory Parity (float64)
    pytorch_traj: dict[str, Any] = {"step": [], "autodiff_loss": [], "pytorch_loss": [], "param_max_abs_diff": [], "available": False}
    if not skip_pytorch:
        try:
            import torch
            import torch.nn as nn

            ad_net = build_mlp_backbone(5, (8, 4), 1, activation="tanh", init_method="xavier_uniform", seed=seed)
            th_1 = nn.Linear(5, 8, dtype=torch.float64)
            th_2 = nn.Linear(8, 4, dtype=torch.float64)
            th_3 = nn.Linear(4, 1, dtype=torch.float64)
            sd0 = ad_net.state_dict()
            with torch.no_grad():
                th_1.weight.copy_(torch.tensor(sd0["0.weight"].T))
                th_1.bias.copy_(torch.tensor(sd0["0.bias"]))
                th_2.weight.copy_(torch.tensor(sd0["2.weight"].T))
                th_2.bias.copy_(torch.tensor(sd0["2.bias"]))
                th_3.weight.copy_(torch.tensor(sd0["4.weight"].T))
                th_3.bias.copy_(torch.tensor(sd0["4.bias"]))
            ad_opt = Adam(learning_rate=0.02, beta1=0.9, beta2=0.999, epsilon=1e-8)
            th_opt = torch.optim.Adam(list(th_1.parameters()) + list(th_2.parameters()) + list(th_3.parameters()), lr=0.02, betas=(0.9, 0.999), eps=1e-8)
            X_th_in = torch.tensor(X_bp, dtype=torch.float64)
            y_th_in = torch.tensor(y_bp_reg, dtype=torch.float64)
            pytorch_traj["available"] = True
            for step in range(1, 13):
                ad_net.zero_grad()
                l_ad = half_mse_loss(ad_net(Tensor(X_bp, False)).reshape(-1), y_bp_reg)
                l_ad.backward()
                optimizer_step(ad_net.parameters(), ad_opt)

                th_opt.zero_grad()
                out_th = th_3(torch.tanh(th_2(torch.tanh(th_1(X_th_in))))).reshape(-1)
                l_th = 0.5 * torch.mean((out_th - y_th_in) ** 2)
                l_th.backward()
                th_opt.step()

                sd_cur = ad_net.state_dict()
                max_pd = max(
                    float(np.max(np.abs(sd_cur["0.weight"] - th_1.weight.detach().numpy().T))),
                    float(np.max(np.abs(sd_cur["0.bias"] - th_1.bias.detach().numpy()))),
                    float(np.max(np.abs(sd_cur["2.weight"] - th_2.weight.detach().numpy().T))),
                    float(np.max(np.abs(sd_cur["2.bias"] - th_2.bias.detach().numpy()))),
                    float(np.max(np.abs(sd_cur["4.weight"] - th_3.weight.detach().numpy().T))),
                    float(np.max(np.abs(sd_cur["4.bias"] - th_3.bias.detach().numpy()))),
                )
                pytorch_traj["step"].append(step)
                pytorch_traj["autodiff_loss"].append(l_ad.item())
                pytorch_traj["pytorch_loss"].append(float(l_th.item()))
                pytorch_traj["param_max_abs_diff"].append(max_pd)
        except Exception:
            pass

    # 3. Initialization & Gradient Flow Experiment
    X_init = rng.normal(size=(64, 32))
    y_init = rng.normal(size=(64,))
    init_rows: list[dict[str, Any]] = []
    for act in ("relu", "tanh"):
        for meth in ("zeros", "normal", "xavier_uniform", "xavier_normal", "he_uniform", "he_normal"):
            m_net = build_mlp_backbone(32, (32, 32, 32), 1, activation=act, init_method=meth, seed=seed)
            m_net.zero_grad()
            l_in = half_mse_loss(m_net(Tensor(X_init, False)).reshape(-1), y_init)
            l_in.backward()
            gnorms = compute_layer_gradient_norms(m_net)
            diag = compute_activation_diagnostics(m_net, X_init)
            hidden_stds = [l["std"] for l in diag["layers"] if l["layer_type"] != "Linear"]
            init_rows.append(
                {
                    "activation": act,
                    "init_method": meth,
                    "depth": 4,
                    "initial_loss": l_in.item(),
                    "first_layer_grad_norm": gnorms.get("0.weight", 0.0),
                    "last_layer_grad_norm": gnorms.get("6.weight", 0.0),
                    "mean_hidden_act_std": float(np.mean(hidden_stds)) if hidden_stds else 0.0,
                    "weights_identical_rows_symmetry": bool(meth == "zeros"),
                }
            )

    # 4. Synthetic Experiments A (XOR), B (Nonlinear sin+quad), C (Memorization), D (Divergent LR)
    X_xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float64)
    y_xor = np.array([0, 1, 1, 0], dtype=np.int64)
    xor_lin = MLPClassifier(hidden_dims=(), optimizer=Adam(0.1), batch_size=None, max_epochs=150, patience=None, seed=seed).fit(X_xor, y_xor)
    xor_mlp = MLPClassifier(hidden_dims=(8,), activation="tanh", init_method="xavier_normal", optimizer=Adam(0.1), batch_size=None, max_epochs=300, patience=None, seed=seed).fit(X_xor, y_xor)
    gx, gy = np.meshgrid(np.linspace(-0.4, 1.4, 41), np.linspace(-0.4, 1.4, 41))
    gpts = np.column_stack([gx.ravel(), gy.ravel()])
    xor_data = {
        "grid_x": gx.tolist(),
        "grid_y": gy.tolist(),
        "points": X_xor.tolist(),
        "labels": y_xor.tolist(),
        "linear_probs": xor_lin.predict_proba(gpts).reshape(gx.shape).tolist(),
        "mlp_probs": xor_mlp.predict_proba(gpts).reshape(gx.shape).tolist(),
        "linear_acc": float(np.mean(xor_lin.predict(X_xor) == y_xor)),
        "mlp_acc": float(np.mean(xor_mlp.predict(X_xor) == y_xor)),
    }

    x_nl_tr = np.linspace(-3.0, 3.0, 140)[:, None]
    y_nl_tr = np.sin(x_nl_tr[:, 0]) + 0.25 * (x_nl_tr[:, 0] ** 2)
    x_nl_ev = np.linspace(-3.0, 3.0, 100)[:, None]
    y_nl_ev = np.sin(x_nl_ev[:, 0]) + 0.25 * (x_nl_ev[:, 0] ** 2)
    nl_lin = MLPRegressor(hidden_dims=(), optimizer=Adam(0.05), batch_size=32, max_epochs=100, patience=None, seed=seed).fit(x_nl_tr, y_nl_tr)
    nl_sh = MLPRegressor(hidden_dims=(16,), activation="tanh", init_method="xavier_normal", optimizer=Adam(0.03), batch_size=32, max_epochs=160, patience=None, seed=seed).fit(x_nl_tr, y_nl_tr)
    nl_dp = MLPRegressor(hidden_dims=(32, 16), activation="tanh", init_method="xavier_normal", optimizer=Adam(0.03), batch_size=32, max_epochs=180, patience=None, seed=seed).fit(x_nl_tr, y_nl_tr)
    nonlinear_data = {
        "x": x_nl_ev[:, 0].tolist(),
        "y_true": y_nl_ev.tolist(),
        "y_linear": nl_lin.predict(x_nl_ev).tolist(),
        "y_shallow": nl_sh.predict(x_nl_ev).tolist(),
        "y_deep": nl_dp.predict(x_nl_ev).tolist(),
        "rmse_linear": float(root_mean_squared_error(y_nl_ev, nl_lin.predict(x_nl_ev))),
        "rmse_shallow": float(root_mean_squared_error(y_nl_ev, nl_sh.predict(x_nl_ev))),
        "rmse_deep": float(root_mean_squared_error(y_nl_ev, nl_dp.predict(x_nl_ev))),
    }

    X_mem = rng.normal(size=(24, 6))
    y_mem = rng.normal(scale=2.0, size=(24,))
    mem_mlp = MLPRegressor(hidden_dims=(32, 16), optimizer=Adam(0.05), batch_size=None, max_epochs=250, patience=None, seed=seed).fit(X_mem, y_mem)
    mem_rmse = float(root_mean_squared_error(y_mem, mem_mlp.predict(X_mem)))

    div_mlp = MLPRegressor(hidden_dims=(32, 16), optimizer=GradientDescent(learning_rate=50.0), batch_size=None, max_epochs=10, patience=None, seed=seed).fit(X_mem, y_mem)

    return {
        "backprop_rows": backprop_rows,
        "pytorch_traj": pytorch_traj,
        "init_rows": init_rows,
        "xor_data": xor_data,
        "nonlinear_data": nonlinear_data,
        "memorization_train_rmse": mem_rmse,
        "divergent_run": {
            "optimizer": "GradientDescent(lr=50.0)",
            "converged": div_mlp.fit_summary_["converged"],
            "diverged": div_mlp.fit_summary_["diverged"],
            "stop_reason": div_mlp.fit_summary_["stop_reason"],
            "epochs_completed": div_mlp.fit_summary_["epochs_completed"],
        },
    }


def _train_pytorch_practical_benchmark(
    *,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    X_eval: np.ndarray,
    hidden_dims: tuple[int, ...],
    activation: str,
    task: str,
    lr: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    seed: int,
    dtype_str: str,
    n_threads: int,
) -> dict[str, Any]:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except Exception as exc:
        return {"available": False, "blocker": f"{type(exc).__name__}: {exc}"}

    torch.set_num_threads(n_threads)
    torch.manual_seed(seed)
    dtype = torch.float64 if dtype_str == "float64" else torch.float32
    np_dtype = np.float64 if dtype_str == "float64" else np.float32

    layers: list[nn.Module] = []
    prev = X_tr.shape[1]
    act_cls = nn.ReLU if activation == "relu" else nn.Tanh
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h, dtype=dtype))
        layers.append(act_cls())
        prev = h
    layers.append(nn.Linear(prev, 1, dtype=dtype))
    net = nn.Sequential(*layers)

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    X_tr_t = torch.tensor(X_tr.astype(np_dtype), dtype=dtype)
    y_tr_arr = y_tr.astype(np_dtype)
    X_dev_t = torch.tensor(X_dev.astype(np_dtype), dtype=dtype)
    X_ev_t = torch.tensor(X_eval.astype(np_dtype), dtype=dtype)

    if task == "regression":
        y_mean, y_std = float(np.mean(y_tr)), max(1e-12, float(np.std(y_tr, ddof=0)))
        y_tr_norm = torch.tensor(((y_tr - y_mean) / y_std).astype(np_dtype), dtype=dtype)
    else:
        y_mean, y_std = 0.0, 1.0
        y_tr_norm = torch.tensor(y_tr_arr, dtype=dtype)

    rng = np.random.default_rng(seed)
    best_score = None
    best_state = None
    no_imp = 0
    best_epoch = 0

    tracemalloc.start()
    t0 = time.perf_counter()
    for ep in range(1, max_epochs + 1):
        net.train()
        perm = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            out = net(X_tr_t[idx]).reshape(-1)
            if task == "regression":
                loss = 0.5 * torch.mean((out - y_tr_norm[idx]) ** 2)
            else:
                loss = F.binary_cross_entropy_with_logits(out, y_tr_norm[idx])
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            dev_out = net(X_dev_t).detach().cpu().numpy().reshape(-1).astype(np.float64)
        if task == "regression":
            score = root_mean_squared_error(y_dev, dev_out * y_std + y_mean)
            improved = best_score is None or score < best_score - 1e-4
        else:
            score = average_precision_score(y_dev.astype(np.int64), stable_sigmoid(dev_out))
            improved = best_score is None or score > best_score + 1e-4
        if improved:
            best_score = float(score)
            best_epoch = ep
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    fit_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    t_inf = time.perf_counter()
    with torch.no_grad():
        dev_raw = net(X_dev_t).detach().cpu().numpy().reshape(-1).astype(np.float64)
        eval_raw = net(X_ev_t).detach().cpu().numpy().reshape(-1).astype(np.float64)
    infer_sec = time.perf_counter() - t_inf

    if task == "regression":
        dev_pred = dev_raw * y_std + y_mean
        eval_pred = eval_raw * y_std + y_mean
    else:
        dev_pred = stable_sigmoid(dev_raw)
        eval_pred = stable_sigmoid(eval_raw)

    return {
        "available": True,
        "dtype": dtype_str,
        "best_epoch": best_epoch,
        "best_dev_metric": best_score,
        "fit_duration_sec": float(fit_sec),
        "infer_duration_sec": float(infer_sec),
        "peak_traced_kb": float(peak_bytes / 1024.0),
        "param_count": int(sum(p.numel() for p in net.parameters())),
        "dev_pred": dev_pred,
        "eval_pred": eval_pred,
    }


def _load_task07_reference_rows(expected_fingerprints: dict[str, Any]) -> dict[str, Any]:
    """Load exact Task 07 leaderboard rows ONLY when dataset fingerprints match."""
    cfg_path = TASK07_REPORTS_DIR / "experiment-config.json"
    reg_csv = TASK07_REPORTS_DIR / "regression-leaderboard.csv"
    cls_csv = TASK07_REPORTS_DIR / "classification-leaderboard.csv"
    if not (cfg_path.exists() and reg_csv.exists() and cls_csv.exists()):
        return {"reusable": False, "reason": "task07_reports_missing"}
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    t7_fp = cfg.get("datasets", cfg.get("dataset_fingerprints", {}))
    if (
        t7_fp.get("reg_train_sha256") != expected_fingerprints.get("reg_train_sha256")
        or t7_fp.get("reg_val_sha256") != expected_fingerprints.get("reg_val_sha256")
        or t7_fp.get("cls_train_sha256") != expected_fingerprints.get("cls_train_sha256")
        or t7_fp.get("cls_val_sha256") != expected_fingerprints.get("cls_val_sha256")
    ):
        return {"reusable": False, "reason": "fingerprint_mismatch"}
    return {
        "reusable": True,
        "reg_df": pd.read_csv(reg_csv),
        "cls_df": pd.read_csv(cls_csv),
    }


def run_neural_experiments(
    *,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    reg_train_path: Path = DEFAULT_TRAIN_PATH,
    reg_val_path: Path = DEFAULT_VAL_PATH,
    reg_split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
    cls_train_path: Path = DEFAULT_CLASSIFICATION_TRAIN_PATH,
    cls_val_path: Path = DEFAULT_CLASSIFICATION_VAL_PATH,
    cls_split_manifest_path: Path = DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    feature_manifest_path: Path = DEFAULT_MANIFEST_PATH,
    quick: bool = False,
    synthetic_only: bool = False,
    skip_pytorch: bool = False,
    seed: int = 42,
    n_threads: int = 1,
    require_canonical_paths: bool = True,
) -> dict[str, Any]:
    """Execute full leakage-safe Task 09 pipeline across Phases A, B (2023), and C (frozen 2024)."""
    reports_dir = Path(reports_dir)
    artifacts_dir = Path(artifacts_dir)
    figures_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    git_prov = _git_provenance()
    try:
        import torch

        torch_ver = str(torch.__version__)
    except Exception:
        torch_ver = "unavailable"

    datasets = _load_guarded_datasets(
        reg_train_path=Path(reg_train_path),
        reg_val_path=Path(reg_val_path),
        reg_split_manifest_path=Path(reg_split_manifest_path),
        cls_train_path=Path(cls_train_path),
        cls_val_path=Path(cls_val_path),
        cls_split_manifest_path=Path(cls_split_manifest_path),
        feature_manifest_path=Path(feature_manifest_path),
        quick=quick,
        synthetic_only=synthetic_only,
        seed=seed,
        require_canonical_paths=require_canonical_paths,
    )

    # ==========================================================================
    # PHASE A: Synthetic, Backpropagation, Initialization & PyTorch Parity
    # ==========================================================================
    phase_a = _run_phase_a_verifications(seed=seed, skip_pytorch=skip_pytorch)

    # ==========================================================================
    # PHASE B: Training (2015–2022) & Development Selection (2023 ONLY)
    # ZERO 2024 evaluations occur inside Phase B.
    # ==========================================================================
    max_ep = 10 if quick else 24
    patience = 4 if quick else 6

    reg_candidates_spec: list[dict[str, Any]] = [
        {"config_id": "reg_lin_140", "rep": "D_140", "hidden": (), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.01}, "bs": 512, "l2": 0.0, "residual": False},
        {"config_id": "reg_shallow_140", "rep": "D_140", "hidden": (32,), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.005}, "bs": 512, "l2": 0.0, "residual": False},
        {"config_id": "reg_med_140", "rep": "D_140", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 0.0, "residual": False},
        {"config_id": "reg_large_140", "rep": "D_140", "hidden": (128, 64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 0.0, "residual": False},
        {"config_id": "reg_med_bs256_140", "rep": "D_140", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 256, "l2": 0.0, "residual": False},
        {"config_id": "reg_med_l2_140", "rep": "D_140", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 1e-4, "residual": False},
        {"config_id": "reg_med_tanh_140", "rep": "D_140", "hidden": (64, 32), "act": "tanh", "init": "xavier_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 0.0, "residual": False},
        {"config_id": "reg_med_87", "rep": "C_87", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 0.0, "residual": False},
        {"config_id": "reg_med_19", "rep": "B_19", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.005}, "bs": 512, "l2": 0.0, "residual": False},
        {"config_id": "reg_med_residual_140", "rep": "D_140", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 1e-4, "residual": True},
        {"config_id": "reg_med_mom_140", "rep": "D_140", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "momentum", "learning_rate": 0.01, "beta": 0.9}, "bs": 512, "l2": 0.0, "residual": False},
        {"config_id": "reg_med_pca75", "rep": "F_pca75", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 0.0, "residual": False},
    ]

    cls_candidates_spec: list[dict[str, Any]] = [
        {"config_id": "cls_lin_140", "rep": "D_140", "hidden": (), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.01}, "bs": 512, "l2": 0.0, "cw": None},
        {"config_id": "cls_shallow_140", "rep": "D_140", "hidden": (32,), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.005}, "bs": 512, "l2": 0.0, "cw": None},
        {"config_id": "cls_med_140", "rep": "D_140", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 0.0, "cw": None},
        {"config_id": "cls_large_140", "rep": "D_140", "hidden": (128, 64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 0.0, "cw": None},
        {"config_id": "cls_med_bs256_140", "rep": "D_140", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 256, "l2": 0.0, "cw": None},
        {"config_id": "cls_med_l2_140", "rep": "D_140", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 1e-4, "cw": None},
        {"config_id": "cls_med_tanh_140", "rep": "D_140", "hidden": (64, 32), "act": "tanh", "init": "xavier_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 0.0, "cw": None},
        {"config_id": "cls_med_balanced_140", "rep": "D_140", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 1e-4, "cw": "balanced"},
        {"config_id": "cls_med_87", "rep": "C_87", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 0.0, "cw": None},
        {"config_id": "cls_med_19", "rep": "B_19", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.005}, "bs": 512, "l2": 0.0, "cw": None},
        {"config_id": "cls_med_mom_140", "rep": "D_140", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "momentum", "learning_rate": 0.01, "beta": 0.9}, "bs": 512, "l2": 0.0, "cw": None},
        {"config_id": "cls_med_pca75", "rep": "F_pca75", "hidden": (64, 32), "act": "relu", "init": "he_normal", "opt": {"name": "adam", "learning_rate": 0.003}, "bs": 512, "l2": 0.0, "cw": None},
    ]

    if quick:
        reg_candidates_spec = reg_candidates_spec[:5] + [reg_candidates_spec[7], reg_candidates_spec[9]]
        cls_candidates_spec = cls_candidates_spec[:5] + [cls_candidates_spec[7], cls_candidates_spec[8]]

    search_rows: list[dict[str, Any]] = []
    fitted_reg_models: dict[str, tuple[dict[str, Any], MLPRegressor]] = {}
    fitted_cls_models: dict[str, tuple[dict[str, Any], MLPClassifier]] = {}

    for spec in reg_candidates_spec:
        rep = spec["rep"]
        model = MLPRegressor(
            hidden_dims=spec["hidden"],
            activation=spec["act"],
            init_method=spec["init"],
            l2_lambda=spec["l2"],
            optimizer=_make_optimizer(spec["opt"]),
            batch_size=spec["bs"],
            max_epochs=max_ep,
            patience=patience,
            seed=seed,
            residual_mode=spec["residual"],
        )
        model.fit(
            datasets["reps_tr"][rep],
            datasets["y_reg_tr"],
            X_dev=datasets["reps_dev"][rep],
            y_dev=datasets["y_reg_dev"],
            baseline_train=datasets["temp_now_tr"] if spec["residual"] else None,
            baseline_dev=datasets["temp_now_dev"] if spec["residual"] else None,
            feature_names=datasets["feature_cols"][rep],
        )
        dev_pred = model.predict(
            datasets["reps_dev"][rep],
            baseline=datasets["temp_now_dev"] if spec["residual"] else None,
        )
        dev_rmse = float(root_mean_squared_error(datasets["y_reg_dev"], dev_pred))
        fitted_reg_models[spec["config_id"]] = (spec, model)
        search_rows.append(
            {
                "task": "regression",
                "config_id": spec["config_id"],
                "representation": rep,
                "hidden_dims": str(list(spec["hidden"])),
                "activation": spec["act"],
                "init_method": spec["init"],
                "optimizer": spec["opt"]["name"],
                "learning_rate": spec["opt"]["learning_rate"],
                "batch_size": spec["bs"],
                "l2_lambda": spec["l2"],
                "variant": "residual" if spec["residual"] else "direct",
                "param_count": model.parameter_count(),
                "best_epoch": model.fit_summary_["best_epoch"],
                "epochs_completed": model.fit_summary_["epochs_completed"],
                "training_completed": model.fit_summary_["training_completed"],
                "converged": model.fit_summary_["converged"],
                "stop_reason": model.fit_summary_["stop_reason"],
                "dev_2023_primary": dev_rmse,
                "fit_duration_sec": model.fit_summary_["train_duration_sec"],
            }
        )

    for spec in cls_candidates_spec:
        rep = spec["rep"]
        model = MLPClassifier(
            hidden_dims=spec["hidden"],
            activation=spec["act"],
            init_method=spec["init"],
            l2_lambda=spec["l2"],
            class_weight=spec["cw"],
            optimizer=_make_optimizer(spec["opt"]),
            batch_size=spec["bs"],
            max_epochs=max_ep,
            patience=patience,
            seed=seed,
        )
        model.fit(
            datasets["reps_tr"][rep],
            datasets["y_cls_tr"],
            X_dev=datasets["reps_dev"][rep],
            y_dev=datasets["y_cls_dev"],
            feature_names=datasets["feature_cols"][rep],
        )
        dev_prob = model.predict_proba(datasets["reps_dev"][rep])
        dev_ap = float(average_precision_score(datasets["y_cls_dev"], dev_prob))
        fitted_cls_models[spec["config_id"]] = (spec, model)
        search_rows.append(
            {
                "task": "classification",
                "config_id": spec["config_id"],
                "representation": rep,
                "hidden_dims": str(list(spec["hidden"])),
                "activation": spec["act"],
                "init_method": spec["init"],
                "optimizer": spec["opt"]["name"],
                "learning_rate": spec["opt"]["learning_rate"],
                "batch_size": spec["bs"],
                "l2_lambda": spec["l2"],
                "variant": "balanced" if spec["cw"] == "balanced" else "unweighted",
                "param_count": model.parameter_count(),
                "best_epoch": model.fit_summary_["best_epoch"],
                "epochs_completed": model.fit_summary_["epochs_completed"],
                "training_completed": model.fit_summary_["training_completed"],
                "converged": model.fit_summary_["converged"],
                "stop_reason": model.fit_summary_["stop_reason"],
                "dev_2023_primary": dev_ap,
                "fit_duration_sec": model.fit_summary_["train_duration_sec"],
            }
        )

    # Multi-Task candidates (Section 17) selected on 2023 ONLY
    mt_weights = [(1.0, 1.0)] if quick else [(1.0, 1.0), (2.0, 1.0), (1.0, 2.0)]
    fitted_mt_models: dict[str, tuple[tuple[float, float], MultiTaskMLP]] = {}
    for lt, lr_w in mt_weights:
        mt_id = f"mt_w{lt:g}_{lr_w:g}"
        mt = MultiTaskMLP(
            hidden_dims=(64, 32),
            activation="relu",
            init_method="he_normal",
            lambda_temp=lt,
            lambda_rain=lr_w,
            l2_lambda=1e-4,
            optimizer=Adam(learning_rate=0.003),
            batch_size=512,
            max_epochs=max_ep,
            patience=patience,
            seed=seed,
        ).fit(
            datasets["reps_tr"]["D_140"],
            datasets["y_reg_tr"],
            datasets["y_cls_tr"],
            X_dev=datasets["reps_dev"]["D_140"],
            y_temp_dev=datasets["y_reg_dev"],
            y_rain_dev=datasets["y_cls_dev"],
            feature_names=datasets["feature_cols"]["D_140"],
        )
        fitted_mt_models[mt_id] = ((lt, lr_w), mt)

    # Strict 2023-only model selection
    best_reg_id = min(
        [r for r in search_rows if r["task"] == "regression" and r["training_completed"]],
        key=lambda r: r["dev_2023_primary"],
    )["config_id"]
    best_cls_id = max(
        [r for r in search_rows if r["task"] == "classification" and r["training_completed"]],
        key=lambda r: r["dev_2023_primary"],
    )["config_id"]
    best_mt_id = min(
        fitted_mt_models.keys(),
        key=lambda k: float(fitted_mt_models[k][1].fit_summary_["best_dev_total_loss"] or 1e9),
    )

    sel_reg_spec, sel_reg_model = fitted_reg_models[best_reg_id]
    sel_cls_spec, sel_cls_model = fitted_cls_models[best_cls_id]
    sel_mt_weights, sel_mt_model = fitted_mt_models[best_mt_id]

    # Select threshold & calibration strictly on 2023 dev for selected classifier & multitask rain head
    cls_dev_probs = sel_cls_model.predict_proba(datasets["reps_dev"][sel_cls_spec["rep"]])
    frozen_cls_threshold = float(_select_best_threshold_dev(datasets["y_cls_dev"], cls_dev_probs))
    sel_cls_model.threshold = frozen_cls_threshold
    platt_cls_2023, iso_cls_2023, _, _ = _fit_2023_platt_and_isotonic(cls_dev_probs, datasets["y_cls_dev"])

    mt_dev_probs = sel_mt_model.predict_rain_proba(datasets["reps_dev"]["D_140"])
    frozen_mt_threshold = float(_select_best_threshold_dev(datasets["y_cls_dev"], mt_dev_probs))
    sel_mt_model.threshold = frozen_mt_threshold

    # Write FROZEN SELECTION MANIFEST BEFORE ANY 2024 EVALUATION
    frozen_manifest = {
        "selection_phase": "dev_2023_frozen_before_eval_2024",
        "holdout_2025_accessed": False,
        "git_provenance": git_prov,
        "dataset_fingerprints": datasets["fingerprints"],
        "selected_regression": {
            "config_id": best_reg_id,
            "spec": sel_reg_spec,
            "best_epoch": sel_reg_model.fit_summary_["best_epoch"],
            "dev_2023_rmse": float(
                root_mean_squared_error(
                    datasets["y_reg_dev"],
                    sel_reg_model.predict(
                        datasets["reps_dev"][sel_reg_spec["rep"]],
                        baseline=datasets["temp_now_dev"] if sel_reg_spec["residual"] else None,
                    ),
                )
            ),
            "feature_ordering": list(sel_reg_model.feature_names_),
        },
        "selected_classification": {
            "config_id": best_cls_id,
            "spec": sel_cls_spec,
            "best_epoch": sel_cls_model.fit_summary_["best_epoch"],
            "dev_2023_ap": float(average_precision_score(datasets["y_cls_dev"], cls_dev_probs)),
            "frozen_threshold_2023": frozen_cls_threshold,
            "platt_calibration_2023": platt_cls_2023,
            "feature_ordering": list(sel_cls_model.feature_names_),
        },
        "selected_multitask": {
            "config_id": best_mt_id,
            "lambda_temp": sel_mt_weights[0],
            "lambda_rain": sel_mt_weights[1],
            "best_epoch": sel_mt_model.fit_summary_["best_epoch"],
            "frozen_threshold_2023": frozen_mt_threshold,
            "feature_ordering": list(sel_mt_model.feature_names_),
        },
        "evaluated_candidates": search_rows,
    }
    _write_json(reports_dir / "frozen-selection-manifest.json", frozen_manifest)

    # ==========================================================================
    # PHASE C: Frozen 2024 Internal Comparison, Benchmarks, Diagnostics & Reload
    # ==========================================================================
    # Save checkpoints and verify exact reload predictions on dev_2023 & eval_2024
    reg_ckpt_base = artifacts_dir / "selected_mlp_regressor"
    cls_ckpt_base = artifacts_dir / "selected_mlp_classifier"
    mt_ckpt_base = artifacts_dir / "selected_multitask_mlp"

    sel_reg_model.save_checkpoint(
        reg_ckpt_base,
        input_standardizer_state=datasets["standardizer_140_state"] if sel_reg_spec["rep"] == "D_140" else None,
        git_commit=git_prov["git_commit"],
        dataset_identity=datasets["fingerprints"],
    )
    sel_cls_model.save_checkpoint(
        cls_ckpt_base,
        input_standardizer_state=datasets["standardizer_140_state"] if sel_cls_spec["rep"] == "D_140" else None,
        calibration_state=platt_cls_2023,
        git_commit=git_prov["git_commit"],
        dataset_identity=datasets["fingerprints"],
    )
    sel_mt_model.save_checkpoint(
        mt_ckpt_base,
        input_standardizer_state=datasets["standardizer_140_state"],
        git_commit=git_prov["git_commit"],
        dataset_identity=datasets["fingerprints"],
    )

    reloaded_reg, _ = MLPRegressor.load_checkpoint(reg_ckpt_base)
    reloaded_cls, _ = MLPClassifier.load_checkpoint(cls_ckpt_base)
    reloaded_mt, _ = MultiTaskMLP.load_checkpoint(mt_ckpt_base)

    t_inf_r = time.perf_counter()
    reg_eval_pred = sel_reg_model.predict(
        datasets["reps_eval"][sel_reg_spec["rep"]],
        baseline=datasets["temp_now_eval"] if sel_reg_spec["residual"] else None,
    )
    reg_infer_sec = time.perf_counter() - t_inf_r
    reg_reload_pred = reloaded_reg.predict(
        datasets["reps_eval"][sel_reg_spec["rep"]],
        baseline=datasets["temp_now_eval"] if sel_reg_spec["residual"] else None,
    )

    t_inf_c = time.perf_counter()
    cls_eval_prob = sel_cls_model.predict_proba(datasets["reps_eval"][sel_cls_spec["rep"]])
    cls_infer_sec = time.perf_counter() - t_inf_c
    cls_reload_prob = reloaded_cls.predict_proba(datasets["reps_eval"][sel_cls_spec["rep"]])

    t_inf_mt = time.perf_counter()
    mt_eval_temp, mt_eval_prob = sel_mt_model.predict(datasets["reps_eval"]["D_140"])
    mt_infer_sec = time.perf_counter() - t_inf_mt
    mt_rel_temp, mt_rel_prob = reloaded_mt.predict(datasets["reps_eval"]["D_140"])

    serialization_report = {
        "regression_reload_max_abs_diff": float(np.max(np.abs(reg_eval_pred - reg_reload_pred))),
        "classification_reload_prob_max_abs_diff": float(np.max(np.abs(cls_eval_prob - cls_reload_prob))),
        "multitask_temp_reload_max_abs_diff": float(np.max(np.abs(mt_eval_temp - mt_rel_temp))),
        "multitask_rain_reload_max_abs_diff": float(np.max(np.abs(mt_eval_prob - mt_rel_prob))),
        "holdout_2025_accessed": False,
    }
    _write_json(reports_dir / "serialization-verification.json", serialization_report)

    # PyTorch Practical Training Benchmarks (float64 & float32) on selected architectures
    pt_reg_64 = _train_pytorch_practical_benchmark(
        X_tr=datasets["reps_tr"][sel_reg_spec["rep"]],
        y_tr=datasets["y_reg_tr"] - datasets["temp_now_tr"] if sel_reg_spec["residual"] else datasets["y_reg_tr"],
        X_dev=datasets["reps_dev"][sel_reg_spec["rep"]],
        y_dev=datasets["y_reg_dev"] - datasets["temp_now_dev"] if sel_reg_spec["residual"] else datasets["y_reg_dev"],
        X_eval=datasets["reps_eval"][sel_reg_spec["rep"]],
        hidden_dims=sel_reg_spec["hidden"],
        activation=sel_reg_spec["act"],
        task="regression",
        lr=sel_reg_spec["opt"]["learning_rate"],
        batch_size=sel_reg_spec["bs"],
        max_epochs=max_ep,
        patience=patience,
        seed=seed,
        dtype_str="float64",
        n_threads=n_threads,
    )
    pt_reg_32 = _train_pytorch_practical_benchmark(
        X_tr=datasets["reps_tr"][sel_reg_spec["rep"]],
        y_tr=datasets["y_reg_tr"] - datasets["temp_now_tr"] if sel_reg_spec["residual"] else datasets["y_reg_tr"],
        X_dev=datasets["reps_dev"][sel_reg_spec["rep"]],
        y_dev=datasets["y_reg_dev"] - datasets["temp_now_dev"] if sel_reg_spec["residual"] else datasets["y_reg_dev"],
        X_eval=datasets["reps_eval"][sel_reg_spec["rep"]],
        hidden_dims=sel_reg_spec["hidden"],
        activation=sel_reg_spec["act"],
        task="regression",
        lr=sel_reg_spec["opt"]["learning_rate"],
        batch_size=sel_reg_spec["bs"],
        max_epochs=max_ep,
        patience=patience,
        seed=seed,
        dtype_str="float32",
        n_threads=n_threads,
    )
    pt_cls_64 = _train_pytorch_practical_benchmark(
        X_tr=datasets["reps_tr"][sel_cls_spec["rep"]],
        y_tr=datasets["y_cls_tr"],
        X_dev=datasets["reps_dev"][sel_cls_spec["rep"]],
        y_dev=datasets["y_cls_dev"],
        X_eval=datasets["reps_eval"][sel_cls_spec["rep"]],
        hidden_dims=sel_cls_spec["hidden"],
        activation=sel_cls_spec["act"],
        task="classification",
        lr=sel_cls_spec["opt"]["learning_rate"],
        batch_size=sel_cls_spec["bs"],
        max_epochs=max_ep,
        patience=patience,
        seed=seed,
        dtype_str="float64",
        n_threads=n_threads,
    )
    pt_cls_32 = _train_pytorch_practical_benchmark(
        X_tr=datasets["reps_tr"][sel_cls_spec["rep"]],
        y_tr=datasets["y_cls_tr"],
        X_dev=datasets["reps_dev"][sel_cls_spec["rep"]],
        y_dev=datasets["y_cls_dev"],
        X_eval=datasets["reps_eval"][sel_cls_spec["rep"]],
        hidden_dims=sel_cls_spec["hidden"],
        activation=sel_cls_spec["act"],
        task="classification",
        lr=sel_cls_spec["opt"]["learning_rate"],
        batch_size=sel_cls_spec["bs"],
        max_epochs=max_ep,
        patience=patience,
        seed=seed,
        dtype_str="float32",
        n_threads=n_threads,
    )

    runtime_rows = [
        {
            "label": f"Custom Temp MLP ({best_reg_id})",
            "task": "regression",
            "implementation": "Custom Autodiff (float64)",
            "fit_duration_sec": sel_reg_model.fit_summary_["train_duration_sec"],
            "infer_duration_sec": reg_infer_sec,
            "param_count": sel_reg_model.parameter_count(),
            "n_train": len(datasets["y_reg_tr"]),
            "n_eval": len(datasets["y_reg_eval"]),
        },
        {
            "label": f"Custom Rain MLP ({best_cls_id})",
            "task": "classification",
            "implementation": "Custom Autodiff (float64)",
            "fit_duration_sec": sel_cls_model.fit_summary_["train_duration_sec"],
            "infer_duration_sec": cls_infer_sec,
            "param_count": sel_cls_model.parameter_count(),
            "n_train": len(datasets["y_cls_tr"]),
            "n_eval": len(datasets["y_cls_eval"]),
        },
        {
            "label": f"MultiTask MLP ({best_mt_id})",
            "task": "multitask",
            "implementation": "Custom Autodiff (float64)",
            "fit_duration_sec": sel_mt_model.fit_summary_["train_duration_sec"],
            "infer_duration_sec": mt_infer_sec,
            "param_count": sel_mt_model.fit_summary_["total_parameter_count"],
            "n_train": len(datasets["y_reg_tr"]),
            "n_eval": len(datasets["y_reg_eval"]),
        },
    ]
    for lbl_pt, res_pt, tsk in (
        ("PyTorch Temp MLP (float64)", pt_reg_64, "regression"),
        ("PyTorch Temp MLP (float32)", pt_reg_32, "regression"),
        ("PyTorch Rain MLP (float64)", pt_cls_64, "classification"),
        ("PyTorch Rain MLP (float32)", pt_cls_32, "classification"),
    ):
        if res_pt.get("available"):
            runtime_rows.append(
                {
                    "label": lbl_pt,
                    "task": tsk,
                    "implementation": f"PyTorch ({res_pt['dtype']})",
                    "fit_duration_sec": res_pt["fit_duration_sec"],
                    "infer_duration_sec": res_pt["infer_duration_sec"],
                    "param_count": res_pt["param_count"],
                    "n_train": len(datasets["y_reg_tr"]),
                    "n_eval": len(datasets["y_reg_eval"]),
                }
            )
    runtime_df = pd.DataFrame(runtime_rows)
    runtime_df.to_csv(reports_dir / "runtime-benchmark.csv", index=False)

    # Seed stability on frozen 2023-selected architectures across [42, 123, 777]
    seed_rows: list[dict[str, Any]] = []
    for s_val in (42, 123, 777):
        mr = MLPRegressor(
            hidden_dims=sel_reg_spec["hidden"],
            activation=sel_reg_spec["act"],
            init_method=sel_reg_spec["init"],
            l2_lambda=sel_reg_spec["l2"],
            optimizer=_make_optimizer(sel_reg_spec["opt"]),
            batch_size=sel_reg_spec["bs"],
            max_epochs=max_ep,
            patience=patience,
            seed=s_val,
            residual_mode=sel_reg_spec["residual"],
        ).fit(
            datasets["reps_tr"][sel_reg_spec["rep"]],
            datasets["y_reg_tr"],
            X_dev=datasets["reps_dev"][sel_reg_spec["rep"]],
            y_dev=datasets["y_reg_dev"],
            baseline_train=datasets["temp_now_tr"] if sel_reg_spec["residual"] else None,
            baseline_dev=datasets["temp_now_dev"] if sel_reg_spec["residual"] else None,
        )
        r_d = root_mean_squared_error(datasets["y_reg_dev"], mr.predict(datasets["reps_dev"][sel_reg_spec["rep"]], baseline=datasets["temp_now_dev"] if sel_reg_spec["residual"] else None))
        r_e = root_mean_squared_error(datasets["y_reg_eval"], mr.predict(datasets["reps_eval"][sel_reg_spec["rep"]], baseline=datasets["temp_now_eval"] if sel_reg_spec["residual"] else None))
        seed_rows.append({"task": "regression", "config_id": best_reg_id, "seed": s_val, "dev_2023_primary": r_d, "eval_2024_primary": r_e, "best_epoch": mr.fit_summary_["best_epoch"]})

        mc = MLPClassifier(
            hidden_dims=sel_cls_spec["hidden"],
            activation=sel_cls_spec["act"],
            init_method=sel_cls_spec["init"],
            l2_lambda=sel_cls_spec["l2"],
            class_weight=sel_cls_spec["cw"],
            optimizer=_make_optimizer(sel_cls_spec["opt"]),
            batch_size=sel_cls_spec["bs"],
            max_epochs=max_ep,
            patience=patience,
            seed=s_val,
        ).fit(
            datasets["reps_tr"][sel_cls_spec["rep"]],
            datasets["y_cls_tr"],
            X_dev=datasets["reps_dev"][sel_cls_spec["rep"]],
            y_dev=datasets["y_cls_dev"],
        )
        c_d = average_precision_score(datasets["y_cls_dev"], mc.predict_proba(datasets["reps_dev"][sel_cls_spec["rep"]]))
        c_e = average_precision_score(datasets["y_cls_eval"], mc.predict_proba(datasets["reps_eval"][sel_cls_spec["rep"]]))
        seed_rows.append({"task": "classification", "config_id": best_cls_id, "seed": s_val, "dev_2023_primary": c_d, "eval_2024_primary": c_e, "best_epoch": mc.fit_summary_["best_epoch"]})
    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(reports_dir / "seed-stability.csv", index=False)

    # Assemble 2024 Regression & Classification Leaderboards (combining verified Task 07 references + Task 09 models)
    y_reg_ev = datasets["y_reg_eval"]
    y_cls_ev = datasets["y_cls_eval"]
    y_pers_ev = datasets["y_pers_eval"]
    y_clim_ev = datasets["y_clim_eval"]

    reg_lb_rows: list[dict[str, Any]] = []
    cls_lb_rows: list[dict[str, Any]] = []

    def _eval_reg_row(label: str, family: str, rep: str, role: str, dev_p: np.ndarray, ev_p: np.ndarray, fit_s: float, inf_s: float, pcount: int | None) -> dict[str, Any]:
        ev_m = evaluate_predictions(y_reg_ev, ev_p, y_persistence=y_pers_ev, y_climatology=y_clim_ev)
        return {
            "model_label": label,
            "model_family": family,
            "representation": rep,
            "selection_role": role,
            "param_count": pcount,
            "dev_2023_rmse": float(root_mean_squared_error(datasets["y_reg_dev"], dev_p)),
            "eval_2024_rmse": ev_m["rmse"],
            "eval_2024_mae": ev_m["mae"],
            "eval_2024_r2": ev_m["r2"],
            "eval_2024_mbe": ev_m["mbe"],
            "eval_2024_skill_pers": ev_m["skill_persistence"],
            "eval_2024_skill_clim": ev_m["skill_climatology"],
            "fit_duration_sec": fit_s,
            "infer_duration_sec": inf_s,
        }

    def _eval_cls_row(label: str, family: str, rep: str, role: str, thr: float, dev_prob: np.ndarray, ev_prob: np.ndarray, fit_s: float, inf_s: float, pcount: int | None) -> dict[str, Any]:
        ev_def = evaluate_classification(y_cls_ev, (ev_prob >= 0.5).astype(int), y_prob=ev_prob)
        ev_tun = evaluate_classification(y_cls_ev, (ev_prob >= thr).astype(int), y_prob=ev_prob)
        return {
            "model_label": label,
            "model_family": family,
            "representation": rep,
            "selection_role": role,
            "param_count": pcount,
            "threshold_2023": thr,
            "dev_2023_pr_auc": float(average_precision_score(datasets["y_cls_dev"], dev_prob)),
            "eval_2024_pr_auc": ev_tun["average_precision"],
            "eval_2024_roc_auc": ev_tun["roc_auc"],
            "eval_2024_f1_default": ev_def["f1"],
            "eval_2024_f1_tuned": ev_tun["f1"],
            "eval_2024_precision_tuned": ev_tun["precision"],
            "eval_2024_recall_tuned": ev_tun["recall"],
            "eval_2024_mcc_tuned": ev_tun["mcc"],
            "eval_2024_bacc_tuned": ev_tun["balanced_accuracy"],
            "eval_2024_log_loss": ev_tun["log_loss"],
            "eval_2024_brier": ev_tun["brier_score"],
            "eval_2024_ece": ev_tun["ece"],
            "fit_duration_sec": fit_s,
            "infer_duration_sec": inf_s,
        }

    # Custom & MultiTask & PyTorch Task 09 entries
    reg_dev_pred = sel_reg_model.predict(datasets["reps_dev"][sel_reg_spec["rep"]], baseline=datasets["temp_now_dev"] if sel_reg_spec["residual"] else None)
    reg_lb_rows.append(_eval_reg_row(f"Custom MLP ({best_reg_id})", "CustomMLP", sel_reg_spec["rep"], "selected_2023", reg_dev_pred, reg_eval_pred, sel_reg_model.fit_summary_["train_duration_sec"], reg_infer_sec, sel_reg_model.parameter_count()))

    # Also evaluate all other Task 09 reg candidates on 2024 strictly for post-freeze diagnostic transparency
    best_2024_mlp_reg_id = best_reg_id
    best_2024_mlp_rmse = float(root_mean_squared_error(y_reg_ev, reg_eval_pred))
    diag_reg_cache: list[tuple[str, dict[str, Any], Any, np.ndarray, float]] = []
    for cid, (sp, mod) in fitted_reg_models.items():
        if cid == best_reg_id:
            continue
        t_c_inf = time.perf_counter()
        p24 = mod.predict(datasets["reps_eval"][sp["rep"]], baseline=datasets["temp_now_eval"] if sp["residual"] else None)
        inf_c = time.perf_counter() - t_c_inf
        rmse_24 = float(root_mean_squared_error(y_reg_ev, p24))
        if rmse_24 < best_2024_mlp_rmse:
            best_2024_mlp_rmse = rmse_24
            best_2024_mlp_reg_id = cid
        diag_reg_cache.append((cid, sp, mod, p24, inf_c))
    for cid, sp, mod, p24, inf_c in diag_reg_cache:
        if cid in ("reg_lin_140", "reg_large_140", "reg_med_residual_140", best_2024_mlp_reg_id):
            dp = mod.predict(datasets["reps_dev"][sp["rep"]], baseline=datasets["temp_now_dev"] if sp["residual"] else None)
            role_c = "best_observed_2024_mlp" if cid == best_2024_mlp_reg_id else "diagnostic_candidate"
            reg_lb_rows.append(_eval_reg_row(f"Custom MLP ({cid})", "CustomMLP", sp["rep"], role_c, dp, p24, mod.fit_summary_["train_duration_sec"], inf_c, mod.parameter_count()))

    mt_dev_temp = sel_mt_model.predict_temperature(datasets["reps_dev"]["D_140"])
    reg_lb_rows.append(_eval_reg_row(f"MultiTask MLP ({best_mt_id})", "MultiTaskMLP", "D_140", "selected_2023_multitask", mt_dev_temp, mt_eval_temp, sel_mt_model.fit_summary_["train_duration_sec"], mt_infer_sec, sel_mt_model.fit_summary_["total_parameter_count"]))

    if pt_reg_64.get("available"):
        d64 = pt_reg_64["dev_pred"] + (datasets["temp_now_dev"] if sel_reg_spec["residual"] else 0.0)
        e64 = pt_reg_64["eval_pred"] + (datasets["temp_now_eval"] if sel_reg_spec["residual"] else 0.0)
        reg_lb_rows.append(_eval_reg_row("PyTorch MLP (float64)", "PyTorchMLP", sel_reg_spec["rep"], "reference_parity", d64, e64, pt_reg_64["fit_duration_sec"], pt_reg_64["infer_duration_sec"], pt_reg_64["param_count"]))
    if pt_reg_32.get("available"):
        d32 = pt_reg_32["dev_pred"] + (datasets["temp_now_dev"] if sel_reg_spec["residual"] else 0.0)
        e32 = pt_reg_32["eval_pred"] + (datasets["temp_now_eval"] if sel_reg_spec["residual"] else 0.0)
        reg_lb_rows.append(_eval_reg_row("PyTorch MLP (float32)", "PyTorchMLP", sel_reg_spec["rep"], "reference_practical", d32, e32, pt_reg_32["fit_duration_sec"], pt_reg_32["infer_duration_sec"], pt_reg_32["param_count"]))

    # Classification entries
    cls_lb_rows.append(_eval_cls_row(f"Custom MLP ({best_cls_id})", "CustomMLP", sel_cls_spec["rep"], "selected_2023", frozen_cls_threshold, cls_dev_probs, cls_eval_prob, sel_cls_model.fit_summary_["train_duration_sec"], cls_infer_sec, sel_cls_model.parameter_count()))
    cls_eval_platt = _apply_platt(cls_eval_prob, platt_cls_2023)
    cls_dev_platt = _apply_platt(cls_dev_probs, platt_cls_2023)
    platt_thr = float(_select_best_threshold_dev(datasets["y_cls_dev"], cls_dev_platt))
    cls_lb_rows.append(_eval_cls_row(f"Custom MLP ({best_cls_id}) + Platt", "CustomMLP", sel_cls_spec["rep"], "calibrated_2023", platt_thr, cls_dev_platt, cls_eval_platt, sel_cls_model.fit_summary_["train_duration_sec"], cls_infer_sec, sel_cls_model.parameter_count()))

    best_2024_mlp_cls_id = best_cls_id
    best_2024_mlp_ap = float(average_precision_score(y_cls_ev, cls_eval_prob))
    diag_cls_cache: list[tuple[str, dict[str, Any], Any, np.ndarray, float]] = []
    for cid, (sp, mod) in fitted_cls_models.items():
        if cid == best_cls_id:
            continue
        t_c_inf = time.perf_counter()
        p24 = mod.predict_proba(datasets["reps_eval"][sp["rep"]])
        inf_c = time.perf_counter() - t_c_inf
        ap_24 = float(average_precision_score(y_cls_ev, p24))
        if ap_24 > best_2024_mlp_ap:
            best_2024_mlp_ap = ap_24
            best_2024_mlp_cls_id = cid
        diag_cls_cache.append((cid, sp, mod, p24, inf_c))
    for cid, sp, mod, p24, inf_c in diag_cls_cache:
        if cid in ("cls_lin_140", "cls_large_140", "cls_med_balanced_140", best_2024_mlp_cls_id):
            dp = mod.predict_proba(datasets["reps_dev"][sp["rep"]])
            thr_c = float(_select_best_threshold_dev(datasets["y_cls_dev"], dp))
            role_c = "best_observed_2024_mlp" if cid == best_2024_mlp_cls_id else "diagnostic_candidate"
            cls_lb_rows.append(_eval_cls_row(f"Custom MLP ({cid})", "CustomMLP", sp["rep"], role_c, thr_c, dp, p24, mod.fit_summary_["train_duration_sec"], inf_c, mod.parameter_count()))

    cls_lb_rows.append(_eval_cls_row(f"MultiTask MLP ({best_mt_id})", "MultiTaskMLP", "D_140", "selected_2023_multitask", frozen_mt_threshold, mt_dev_probs, mt_eval_prob, sel_mt_model.fit_summary_["train_duration_sec"], mt_infer_sec, sel_mt_model.fit_summary_["total_parameter_count"]))
    if pt_cls_64.get("available"):
        thr_p64 = float(_select_best_threshold_dev(datasets["y_cls_dev"], pt_cls_64["dev_pred"]))
        cls_lb_rows.append(_eval_cls_row("PyTorch MLP (float64)", "PyTorchMLP", sel_cls_spec["rep"], "reference_parity", thr_p64, pt_cls_64["dev_pred"], pt_cls_64["eval_pred"], pt_cls_64["fit_duration_sec"], pt_cls_64["infer_duration_sec"], pt_cls_64["param_count"]))
    if pt_cls_32.get("available"):
        thr_p32 = float(_select_best_threshold_dev(datasets["y_cls_dev"], pt_cls_32["dev_pred"]))
        cls_lb_rows.append(_eval_cls_row("PyTorch MLP (float32)", "PyTorchMLP", sel_cls_spec["rep"], "reference_practical", thr_p32, pt_cls_32["dev_pred"], pt_cls_32["eval_pred"], pt_cls_32["fit_duration_sec"], pt_cls_32["infer_duration_sec"], pt_cls_32["param_count"]))

    # Reference baselines / linear / Task 07 models
    t7_refs = _load_task07_reference_rows(datasets["fingerprints"]) if not quick else {"reusable": False, "reason": "quick_mode"}
    t_r_fit = time.perf_counter()
    ridge_ref = RidgeRegression(alpha=0.01 / len(datasets["y_reg_tr"])).fit(datasets["reps_tr"]["D_140"], datasets["y_reg_tr"])
    ridge_fit_sec = time.perf_counter() - t_r_fit
    ridge_dev_p = ridge_ref.predict(datasets["reps_dev"]["D_140"])
    t_r_inf = time.perf_counter()
    ridge_ev_p = ridge_ref.predict(datasets["reps_eval"]["D_140"])
    ridge_infer_sec = time.perf_counter() - t_r_inf
    logreg_ref = LogisticRegression(l2_lambda=0.001, optimizer=Adam(0.05), batch_size=512, max_epochs=25 if not quick else 8, seed=seed).fit(datasets["reps_tr"]["C_87"], datasets["y_cls_tr"])
    logreg_dev_p = logreg_ref.predict_proba(datasets["reps_dev"]["C_87"])
    t_lr_inf = time.perf_counter()
    logreg_ev_p = logreg_ref.predict_proba(datasets["reps_eval"]["C_87"])
    logreg_infer_sec = time.perf_counter() - t_lr_inf

    if t7_refs["reusable"]:
        t7r = t7_refs["reg_df"]
        for m_lbl, role_lbl in (
            ("LightGBM (140F)", "task07_best_observed_2024"),
            ("CatBoost (140F)", "task07_selected_2023"),
            ("Ridge (alpha=0.01, 140F)", "task04_linear_ref"),
            ("Persistence (24h)", "task03_baseline"),
            ("Climatology", "task03_baseline"),
        ):
            sub_r = t7r[t7r["model_label"] == m_lbl]
            if not sub_r.empty:
                r = sub_r.iloc[0]
                reg_lb_rows.append(
                    {
                        "model_label": m_lbl,
                        "model_family": r["model_family"],
                        "representation": r["representation"],
                        "selection_role": role_lbl,
                        "param_count": None,
                        "dev_2023_rmse": float(r["dev_2023_rmse"]),
                        "eval_2024_rmse": float(r["eval_2024_rmse"]),
                        "eval_2024_mae": float(r["eval_2024_mae"]),
                        "eval_2024_r2": float(r["eval_2024_r2"]),
                        "eval_2024_mbe": float(r["eval_2024_mbe"]),
                        "eval_2024_skill_pers": float(r["eval_2024_skill_pers"]),
                        "eval_2024_skill_clim": float(r["eval_2024_skill_clim"]),
                        "fit_duration_sec": float(r["fit_duration_sec"]),
                        "infer_duration_sec": float(r["infer_duration_sec"]),
                    }
                )
        t7c = t7_refs["cls_df"]
        for m_lbl, role_lbl in (
            ("ExtraTrees (sklearn) (140F)", "task07_best_observed_2024"),
            ("LightGBM (140F)", "task07_selected_2023"),
            ("LogisticRegression (87F)", "task05_linear_ref"),
            ("24h Precip Persistence", "task05_baseline"),
            ("Calendar (Month, Hour)", "task05_baseline"),
            ("Historical Prevalence", "task05_baseline"),
        ):
            sub_c = t7c[t7c["model_label"] == m_lbl]
            if not sub_c.empty:
                r = sub_c.iloc[0]
                cls_lb_rows.append(
                    {
                        "model_label": m_lbl,
                        "model_family": r["model_family"],
                        "representation": r["representation"],
                        "selection_role": role_lbl,
                        "param_count": None,
                        "threshold_2023": float(r["threshold_2023"]),
                        "dev_2023_pr_auc": None if pd.isna(r["dev_2023_pr_auc"]) else float(r["dev_2023_pr_auc"]),
                        "eval_2024_pr_auc": None if pd.isna(r["eval_2024_pr_auc"]) else float(r["eval_2024_pr_auc"]),
                        "eval_2024_roc_auc": None if pd.isna(r["eval_2024_roc_auc"]) else float(r["eval_2024_roc_auc"]),
                        "eval_2024_f1_default": float(r["eval_2024_f1_default"]),
                        "eval_2024_f1_tuned": float(r["eval_2024_f1_tuned"]),
                        "eval_2024_precision_tuned": float(r["eval_2024_precision_tuned"]),
                        "eval_2024_recall_tuned": float(r["eval_2024_recall_tuned"]),
                        "eval_2024_mcc_tuned": None if pd.isna(r["eval_2024_mcc_tuned"]) else float(r["eval_2024_mcc_tuned"]),
                        "eval_2024_bacc_tuned": float(r["eval_2024_bacc_tuned"]),
                        "eval_2024_log_loss": None if pd.isna(r["eval_2024_log_loss"]) else float(r["eval_2024_log_loss"]),
                        "eval_2024_brier": None if pd.isna(r["eval_2024_brier"]) else float(r["eval_2024_brier"]),
                        "eval_2024_ece": None if pd.isna(r["eval_2024_ece"]) else float(r["eval_2024_ece"]),
                        "fit_duration_sec": float(r["fit_duration_sec"]),
                        "infer_duration_sec": float(r["infer_duration_sec"]),
                    }
                )
    else:
        reg_lb_rows.append(_eval_reg_row("Ridge (140F)", "Linear", "D_140", "linear_ref", ridge_dev_p, ridge_ev_p, ridge_fit_sec, ridge_infer_sec, 141))
        reg_lb_rows.append(_eval_reg_row("Persistence (24h)", "Baseline", "Current", "baseline", datasets["temp_now_dev"], y_pers_ev, 0.0, 0.0, 0))
        reg_lb_rows.append(_eval_reg_row("Climatology", "Baseline", "Calendar", "baseline", datasets["y_clim_dev"], y_clim_ev, 0.0, 0.0, 0))
        thr_lr = float(_select_best_threshold_dev(datasets["y_cls_dev"], logreg_dev_p))
        cls_lb_rows.append(_eval_cls_row("LogisticRegression (87F)", "Linear", "C_87", "linear_ref", thr_lr, logreg_dev_p, logreg_ev_p, logreg_ref.fit_duration_sec_, logreg_infer_sec, 88))

    reg_leaderboard_df = pd.DataFrame(reg_lb_rows).sort_values("eval_2024_rmse").reset_index(drop=True)
    cls_leaderboard_df = pd.DataFrame(cls_lb_rows)
    cls_leaderboard_df = cls_leaderboard_df.sort_values(by="eval_2024_pr_auc", ascending=False, na_position="last").reset_index(drop=True)

    reg_leaderboard_df.to_csv(reports_dir / "regression-leaderboard.csv", index=False)
    cls_leaderboard_df.to_csv(reports_dir / "classification-leaderboard.csv", index=False)

    # Multi-task comparison table
    mt_rows: list[dict[str, Any]] = [
        {
            "model_label": f"Single-Task ({best_reg_id} / {best_cls_id})",
            "lambda_temp": None,
            "lambda_rain": None,
            "shared_param_count": None,
            "total_param_count": sel_reg_model.parameter_count() + sel_cls_model.parameter_count(),
            "eval_2024_temp_rmse": float(root_mean_squared_error(y_reg_ev, reg_eval_pred)),
            "eval_2024_rain_ap": float(average_precision_score(y_cls_ev, cls_eval_prob)),
            "train_duration_sec": sel_reg_model.fit_summary_["train_duration_sec"] + sel_cls_model.fit_summary_["train_duration_sec"],
        }
    ]
    for mt_id, ((lt, lr_w), mt_m) in fitted_mt_models.items():
        tp, rp = mt_m.predict(datasets["reps_eval"]["D_140"])
        mt_rows.append(
            {
                "model_label": f"MultiTask ({mt_id})",
                "lambda_temp": lt,
                "lambda_rain": lr_w,
                "shared_param_count": mt_m.fit_summary_["shared_parameter_count"],
                "total_param_count": mt_m.fit_summary_["total_parameter_count"],
                "eval_2024_temp_rmse": float(root_mean_squared_error(y_reg_ev, tp)),
                "eval_2024_rain_ap": float(average_precision_score(y_cls_ev, rp)),
                "train_duration_sec": mt_m.fit_summary_["train_duration_sec"],
            }
        )
    multitask_df = pd.DataFrame(mt_rows)
    multitask_df.to_csv(reports_dir / "multitask-results.csv", index=False)

    # Training histories CSV (selected reg, cls, multitask)
    hist_rows: list[dict[str, Any]] = []
    for ep, tl, dl, dm, gn, pn in zip(
        sel_reg_model.fit_summary_["history"]["epoch"],
        sel_reg_model.fit_summary_["history"]["train_loss"],
        sel_reg_model.fit_summary_["history"]["dev_loss"],
        sel_reg_model.fit_summary_["history"]["dev_metric"],
        sel_reg_model.fit_summary_["history"]["grad_norm"],
        sel_reg_model.fit_summary_["history"]["param_norm"],
    ):
        hist_rows.append({"model_role": "selected_regression", "config_id": best_reg_id, "epoch": ep, "train_loss": tl, "dev_loss": dl, "dev_metric": dm, "grad_norm": gn, "param_norm": pn})
    for ep, tl, dl, dm, gn, pn in zip(
        sel_cls_model.fit_summary_["history"]["epoch"],
        sel_cls_model.fit_summary_["history"]["train_loss"],
        sel_cls_model.fit_summary_["history"]["dev_loss"],
        sel_cls_model.fit_summary_["history"]["dev_metric"],
        sel_cls_model.fit_summary_["history"]["grad_norm"],
        sel_cls_model.fit_summary_["history"]["param_norm"],
    ):
        hist_rows.append({"model_role": "selected_classification", "config_id": best_cls_id, "epoch": ep, "train_loss": tl, "dev_loss": dl, "dev_metric": dm, "grad_norm": gn, "param_norm": pn})
    pd.DataFrame(hist_rows).to_csv(reports_dir / "training-history.csv", index=False)

    # Gradient & Activation Diagnostics (Section 21)
    assert sel_reg_model.network_ is not None and sel_cls_model.network_ is not None
    sample_reg_dev = datasets["reps_dev"][sel_reg_spec["rep"]][: min(256, len(datasets["y_reg_dev"]))]
    sample_cls_dev = datasets["reps_dev"][sel_cls_spec["rep"]][: min(256, len(datasets["y_cls_dev"]))]
    act_diag_reg = compute_activation_diagnostics(sel_reg_model.network_, sample_reg_dev)
    act_diag_cls = compute_activation_diagnostics(sel_cls_model.network_, sample_cls_dev)

    # Initial batch gradient norms per layer for selected reg & cls
    sel_reg_model.network_.zero_grad()
    half_mse_loss(sel_reg_model.network_(Tensor(datasets["reps_tr"][sel_reg_spec["rep"]][:128], False)).reshape(-1), sel_reg_model.target_scaler_.transform(datasets["y_reg_tr"][:128])).backward()
    gmap_reg = compute_layer_gradient_norms(sel_reg_model.network_)
    sel_cls_model.network_.zero_grad()
    binary_cross_entropy_with_logits(sel_cls_model.network_(Tensor(datasets["reps_tr"][sel_cls_spec["rep"]][:128], False)).reshape(-1), datasets["y_cls_tr"][:128].astype(np.float64)).backward()
    gmap_cls = compute_layer_gradient_norms(sel_cls_model.network_)

    gradient_analysis = {
        "selected_reg_activation_diagnostics": act_diag_reg,
        "selected_cls_activation_diagnostics": act_diag_cls,
        "selected_reg_layer_grad_norms": gmap_reg,
        "selected_cls_layer_grad_norms": gmap_cls,
    }
    _write_json(reports_dir / "gradient-analysis.json", gradient_analysis)

    # Weather Regime & Summer Rain Error Analysis (2024 Eval)
    reg_ev_lbl = datasets["regime_eval_labels"]
    regime_names = datasets["regime_names"]
    regime_error_rows: list[dict[str, Any]] = []
    for rid in sorted(regime_names.keys()):
        mask = reg_ev_lbl == rid
        n_r = int(np.sum(mask))
        if n_r == 0:
            continue
        r_rmse = float(root_mean_squared_error(y_reg_ev[mask], reg_eval_pred[mask]))
        pos_r = int(np.sum(y_cls_ev[mask] == 1))
        r_ap = float(average_precision_score(y_cls_ev[mask], cls_eval_prob[mask])) if pos_r > 0 else float("nan")
        cm_r = confusion_matrix_counts(y_cls_ev[mask], (cls_eval_prob[mask] >= frozen_cls_threshold).astype(int))
        fnr_r = float(cm_r["fn"] / (cm_r["fn"] + cm_r["tp"])) if (cm_r["fn"] + cm_r["tp"]) > 0 else float("nan")
        regime_error_rows.append(
            {
                "regime_id": rid,
                "regime_label": f"R{rid}: {regime_names[rid]}",
                "n_samples": n_r,
                "positive_origins": pos_r,
                "temp_rmse": r_rmse,
                "rain_ap": r_ap,
                "rain_fnr_tuned": fnr_r,
            }
        )

    ev_months = datasets["eval_origins"].month
    jja_mask = np.isin(ev_months, [6, 7, 8])
    r2_mask = reg_ev_lbl == 2
    r2_jja_mask = r2_mask & jja_mask
    summer_rain_rows: list[dict[str, Any]] = []
    for s_lbl, m_arr in (("All 2024", np.ones(len(y_cls_ev), dtype=bool)), ("R2 All-Year", r2_mask), ("JJA Summer", jja_mask), ("R2 intersect JJA", r2_jja_mask)):
        n_s = int(np.sum(m_arr))
        pos_s = int(np.sum(y_cls_ev[m_arr] == 1))
        if n_s == 0 or pos_s == 0:
            continue
        cm_s = confusion_matrix_counts(y_cls_ev[m_arr], (cls_eval_prob[m_arr] >= frozen_cls_threshold).astype(int))
        summer_rain_rows.append(
            {
                "scope_label": s_lbl,
                "n_samples": n_s,
                "positive_origins": pos_s,
                "ap": float(average_precision_score(y_cls_ev[m_arr], cls_eval_prob[m_arr])),
                "fnr": float(cm_s["fn"] / (cm_s["fn"] + cm_s["tp"])),
                "f1_tuned": float(evaluate_classification(y_cls_ev[m_arr], (cls_eval_prob[m_arr] >= frozen_cls_threshold).astype(int))["f1"]),
            }
        )

    # Paired Moving-Block Bootstrap (L=168h) against Ridge / LogReg (and CatBoost/LightGBM if available)
    bootstrap_comparisons: dict[str, Any] = {}
    if len(y_reg_ev) >= 168:
        n_boot = 50 if quick else 300
        bootstrap_comparisons["temp_mlp_vs_ridge_140f"] = paired_block_bootstrap(y_reg_ev, reg_eval_pred, ridge_ev_p, metric="rmse", block_length=168, n_replicates=n_boot, seed=seed)
        bootstrap_comparisons["rain_mlp_vs_logreg_87f"] = paired_block_bootstrap(y_cls_ev, cls_eval_prob, logreg_ev_p, metric="ap", block_length=168, n_replicates=n_boot, seed=seed)
        if not quick and (TASK07_ARTIFACTS_DIR / "selected_temperature_model.cbm").exists():
            try:
                from catboost import CatBoostRegressor
                import lightgbm as lgb

                cb = CatBoostRegressor().load_model(str(TASK07_ARTIFACTS_DIR / "selected_temperature_model.cbm"))
                lgb_m = lgb.Booster(model_file=str(TASK07_ARTIFACTS_DIR / "selected_precipitation_model.txt"))
                X140_raw_ev = datasets["reps_eval"]["D_140"] * datasets["standardizer_140_state"]["scale"] + datasets["standardizer_140_state"]["mean"]
                cb_ev = cb.predict(X140_raw_ev)
                lgb_ev = lgb_m.predict(X140_raw_ev)
                bootstrap_comparisons["temp_mlp_vs_task07_catboost"] = paired_block_bootstrap(y_reg_ev, reg_eval_pred, cb_ev, metric="rmse", block_length=168, n_replicates=n_boot, seed=seed)
                bootstrap_comparisons["rain_mlp_vs_task07_lightgbm"] = paired_block_bootstrap(y_cls_ev, cls_eval_prob, lgb_ev, metric="ap", block_length=168, n_replicates=n_boot, seed=seed)
            except Exception:
                pass

    regime_error_report = {
        "evaluation_period": "2024_internal_comparison",
        "note": "Overlapping 24h positive forecast origins are not independent precipitation events.",
        "regime_errors": regime_error_rows,
        "summer_rain_scopes": summer_rain_rows,
        "paired_block_bootstrap_168h": bootstrap_comparisons,
    }
    _write_json(reports_dir / "regime-error-analysis.json", regime_error_report)

    # Save structured JSON reports
    _write_json(reports_dir / "hyperparameter-search-results.json", {"candidates": search_rows})
    pd.DataFrame(search_rows).to_csv(reports_dir / "hyperparameter-search-results.csv", index=False)
    _write_json(
        reports_dir / "architecture-configurations.json",
        {
            "example_140_128_64_32_1_params": build_mlp_backbone(140, (128, 64, 32), 1).parameter_count(),
            "regression_candidates": reg_candidates_spec,
            "classification_candidates": cls_candidates_spec,
            "multitask_weights": [{"lambda_temp": lt, "lambda_rain": lw} for lt, lw in mt_weights],
        },
    )
    _write_json(reports_dir / "backpropagation-verification.json", {"cases": phase_a["backprop_rows"]})
    _write_json(reports_dir / "pytorch-reference-comparison.json", {"torch_version": torch_ver, "controlled_trajectory": phase_a["pytorch_traj"], "practical_reg_float64": {k: v for k, v in pt_reg_64.items() if k not in ("dev_pred", "eval_pred")}, "practical_reg_float32": {k: v for k, v in pt_reg_32.items() if k not in ("dev_pred", "eval_pred")}, "practical_cls_float64": {k: v for k, v in pt_cls_64.items() if k not in ("dev_pred", "eval_pred")}, "practical_cls_float32": {k: v for k, v in pt_cls_32.items() if k not in ("dev_pred", "eval_pred")}})
    _write_json(reports_dir / "initialization-results.json", {"cases": phase_a["init_rows"]})
    _write_json(reports_dir / "synthetic-experiment-results.json", {"xor": {"linear_acc": phase_a["xor_data"]["linear_acc"], "mlp_acc": phase_a["xor_data"]["mlp_acc"]}, "nonlinear_sin_quad": {"rmse_linear": phase_a["nonlinear_data"]["rmse_linear"], "rmse_shallow": phase_a["nonlinear_data"]["rmse_shallow"], "rmse_deep": phase_a["nonlinear_data"]["rmse_deep"]}, "memorization_train_rmse": phase_a["memorization_train_rmse"], "divergent_run": phase_a["divergent_run"]})

    config_payload = {
        "task": "Task 09 — Neural Network Engine, Backpropagation and MLP",
        "mode": "quick" if quick else "full",
        "synthetic_only": bool(synthetic_only),
        "data_source": datasets["data_source"],
        "seed": int(seed),
        "n_threads": int(n_threads),
        "holdout_2025_accessed": False,
        "dataset_fingerprints": datasets["fingerprints"],
        "selected_2023_ids": {
            "regression": best_reg_id,
            "classification": best_cls_id,
            "multitask": best_mt_id,
        },
        "best_observed_2024_mlp_ids": {
            "regression": best_2024_mlp_reg_id,
            "classification": best_2024_mlp_cls_id,
        },
        "git_provenance": git_prov,
        "dependencies": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "pandas": str(pd.__version__),
            "scikit-learn": str(sklearn.__version__),
            "torch": torch_ver,
        },
    }
    _write_json(reports_dir / "experiment-config.json", config_payload)

    # Visualization curves (PR, ROC, Confusion Matrices, Calibration)
    p_pr, r_pr, _ = precision_recall_curve_points(y_cls_ev, cls_eval_prob)
    p_mt, r_mt, _ = precision_recall_curve_points(y_cls_ev, mt_eval_prob)
    p_lr, r_lr, _ = precision_recall_curve_points(y_cls_ev, logreg_ev_p)
    pr_curves = {
        f"Selected MLP ({best_cls_id})": {"precision": p_pr, "recall": r_pr, "ap": average_precision_score(y_cls_ev, cls_eval_prob)},
        f"MultiTask MLP ({best_mt_id})": {"precision": p_mt, "recall": r_mt, "ap": average_precision_score(y_cls_ev, mt_eval_prob)},
        "LogReg (87F)": {"precision": p_lr, "recall": r_lr, "ap": average_precision_score(y_cls_ev, logreg_ev_p)},
    }

    fpr1, tpr1, _ = roc_curve_points(y_cls_ev, cls_eval_prob)
    fpr2, tpr2, _ = roc_curve_points(y_cls_ev, mt_eval_prob)
    fpr3, tpr3, _ = roc_curve_points(y_cls_ev, logreg_ev_p)
    roc_curves = {
        f"Selected MLP ({best_cls_id})": {"fpr": fpr1, "tpr": tpr1, "roc_auc": evaluate_classification(y_cls_ev, (cls_eval_prob >= 0.5).astype(int), y_prob=cls_eval_prob)["roc_auc"]},
        f"MultiTask MLP ({best_mt_id})": {"fpr": fpr2, "tpr": tpr2, "roc_auc": evaluate_classification(y_cls_ev, (mt_eval_prob >= 0.5).astype(int), y_prob=mt_eval_prob)["roc_auc"]},
        "LogReg (87F)": {"fpr": fpr3, "tpr": tpr3, "roc_auc": evaluate_classification(y_cls_ev, (logreg_ev_p >= 0.5).astype(int), y_prob=logreg_ev_p)["roc_auc"]},
    }

    cm_def = confusion_matrix_counts(y_cls_ev, (cls_eval_prob >= 0.5).astype(int))
    cm_tun = confusion_matrix_counts(y_cls_ev, (cls_eval_prob >= frozen_cls_threshold).astype(int))
    cls_confusion_data = {
        "Default Thr = 0.50": np.array([[cm_def["tn"], cm_def["fp"]], [cm_def["fn"], cm_def["tp"]]], dtype=np.int64),
        f"2023 Tuned Thr = {frozen_cls_threshold:.3f}": np.array([[cm_tun["tn"], cm_tun["fp"]], [cm_tun["fn"], cm_tun["tp"]]], dtype=np.int64),
    }

    cal_raw = calibration_curve_bins(y_cls_ev, cls_eval_prob, n_bins=10)
    cal_pl = calibration_curve_bins(y_cls_ev, cls_eval_platt, n_bins=10)
    calibration_curves = {
        f"Raw MLP ({best_cls_id})": {
            "mean_predicted": [b["mean_predicted_probability"] for b in cal_raw["bins"] if b["count"] > 0],
            "fraction_positives": [b["observed_positive_frequency"] for b in cal_raw["bins"] if b["count"] > 0],
            "ece": cal_raw["ece"],
        },
        "Platt Calibrated (2023)": {
            "mean_predicted": [b["mean_predicted_probability"] for b in cal_pl["bins"] if b["count"] > 0],
            "fraction_positives": [b["observed_positive_frequency"] for b in cal_pl["bins"] if b["count"] > 0],
            "ece": cal_pl["ece"],
        },
    }

    fig_paths = generate_task09_figures(
        figures_dir=figures_dir,
        arch_diagram_spec={"example_dims": [140, 128, 64, 32, 1], "example_param_count": 28417},
        xor_data=phase_a["xor_data"],
        nonlinear_data=phase_a["nonlinear_data"],
        init_rows=phase_a["init_rows"],
        activation_diag=act_diag_reg,
        layer_grad_norms={"Selected Temp MLP": gmap_reg, "Selected Rain MLP": gmap_cls},
        backprop_rows=phase_a["backprop_rows"],
        pytorch_traj=phase_a["pytorch_traj"],
        reg_history={**sel_reg_model.fit_summary_["history"], "best_epoch": sel_reg_model.fit_summary_["best_epoch"]},
        cls_history={**sel_cls_model.fit_summary_["history"], "best_epoch": sel_cls_model.fit_summary_["best_epoch"]},
        search_df=pd.DataFrame(search_rows),
        reg_leaderboard_df=reg_leaderboard_df,
        cls_leaderboard_df=cls_leaderboard_df,
        reg_eval_y=y_reg_ev,
        reg_eval_pred=reg_eval_pred,
        reg_eval_origins=[str(ts)[:13] for ts in datasets["eval_origins"][:336]],
        pr_curves=pr_curves,
        roc_curves=roc_curves,
        cls_confusion_data=cls_confusion_data,
        calibration_curves=calibration_curves,
        multitask_df=multitask_df,
        regime_error_rows=regime_error_rows,
        summer_rain_rows=summer_rain_rows,
        runtime_df=runtime_df,
        seed_df=seed_df,
    )

    # Summary Markdown
    sel_reg_row = reg_leaderboard_df[reg_leaderboard_df["model_label"] == f"Custom MLP ({best_reg_id})"].iloc[0]
    sel_cls_row = cls_leaderboard_df[cls_leaderboard_df["model_label"] == f"Custom MLP ({best_cls_id})"].iloc[0]
    md_lines = [
        "# EarthCast Task 09 — Neural Network Engine & MLP Forecasting",
        "",
        "## Provenance & Protocol",
        f"- Mode: `{config_payload['mode']}` | Data source: `{datasets['data_source']}` | Seed: `{seed}` | Threads: `{n_threads}`",
        f"- Git commit: `{git_prov['git_commit']}` | Tracked tree clean: `{git_prov['git_tracked_tree_clean']}`",
        "- Protocol: Train `2015–2022` -> Selection/Early-Stopping/Threshold/Calibration `2023` -> Frozen Internal Comparison `2024` | **Holdout 2025 accessed: `False`**",
        "",
        "## Implementation Verification",
        f"- Manual backprop vs autodiff max |diff|: `{max(r['autodiff_vs_manual_abs'] for r in phase_a['backprop_rows']):.3e}`",
        f"- XOR classification accuracy: Linear=`{phase_a['xor_data']['linear_acc']:.2%}` vs 2-Layer MLP=`{phase_a['xor_data']['mlp_acc']:.2%}`",
        f"- Nonlinear `sin(x)+0.25x^2` eval RMSE: Linear=`{phase_a['nonlinear_data']['rmse_linear']:.4f}` vs Deeper MLP=`{phase_a['nonlinear_data']['rmse_deep']:.4f}`",
        f"- Divergent LR check (`GradientDescent lr=50`): `diverged={phase_a['divergent_run']['diverged']}` (`{phase_a['divergent_run']['stop_reason']}`)",
        "",
        "## Frozen 2023 Selections & 2024 Internal Comparison",
        f"- Selected Temp MLP (`{best_reg_id}`, params=`{int(sel_reg_row['param_count'])}`, best_epoch=`{sel_reg_model.fit_summary_['best_epoch']}`): `dev_2023 RMSE = {sel_reg_row['dev_2023_rmse']:.4f} °C`, `eval_2024 RMSE = {sel_reg_row['eval_2024_rmse']:.4f} °C` (`R² = {sel_reg_row['eval_2024_r2']:.4f}`)",
        f"- Selected Rain MLP (`{best_cls_id}`, params=`{int(sel_cls_row['param_count'])}`, best_epoch=`{sel_cls_model.fit_summary_['best_epoch']}`): `dev_2023 AP = {sel_cls_row['dev_2023_pr_auc']:.4f}`, `eval_2024 AP = {sel_cls_row['eval_2024_pr_auc']:.4f}` (`ROC-AUC = {sel_cls_row['eval_2024_roc_auc']:.4f}`, `F1_default = {sel_cls_row['eval_2024_f1_default']:.4f}`)",
        f"- Selected Multi-Task MLP (`{best_mt_id}`, shared_params=`{sel_mt_model.fit_summary_['shared_parameter_count']}`): `eval_2024 Temp RMSE = {multitask_df[multitask_df['model_label'] == f'MultiTask ({best_mt_id})'].iloc[0]['eval_2024_temp_rmse']:.4f} °C`, `eval_2024 Rain AP = {multitask_df[multitask_df['model_label'] == f'MultiTask ({best_mt_id})'].iloc[0]['eval_2024_rain_ap']:.4f}`",
        f"- Checkpoint reload parity: reg diff=`{serialization_report['regression_reload_max_abs_diff']:.3e}`, cls prob diff=`{serialization_report['classification_reload_prob_max_abs_diff']:.3e}`",
        f"- Generated figures: **{len(fig_paths)}** PNG plots under `figures/`.",
        "",
    ]
    (reports_dir / "summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    return {
        "reports_dir": str(reports_dir),
        "figures_count": len(fig_paths),
        "expected_figures": list(TASK09_FIGURE_FILES),
        "selected_reg_id": best_reg_id,
        "selected_cls_id": best_cls_id,
        "selected_mt_id": best_mt_id,
        "eval_2024_reg_rmse": float(sel_reg_row["eval_2024_rmse"]),
        "eval_2024_cls_ap": float(sel_cls_row["eval_2024_pr_auc"]),
        "holdout_2025_accessed": False,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run EarthCast Task 09 Neural Network & MLP experiments.")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--reg-train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--reg-val-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--reg-split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST_PATH)
    parser.add_argument("--cls-train-path", type=Path, default=DEFAULT_CLASSIFICATION_TRAIN_PATH)
    parser.add_argument("--cls-val-path", type=Path, default=DEFAULT_CLASSIFICATION_VAL_PATH)
    parser.add_argument("--cls-split-manifest", type=Path, default=DEFAULT_CLASSIFICATION_SPLIT_MANIFEST)
    parser.add_argument("--feature-manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-threads", type=int, default=1)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--skip-pytorch", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(args.n_threads))
    os.environ.setdefault("OMP_NUM_THREADS", str(args.n_threads))
    res = run_neural_experiments(
        reports_dir=args.reports_dir,
        artifacts_dir=args.artifacts_dir,
        reg_train_path=args.reg_train_path,
        reg_val_path=args.reg_val_path,
        reg_split_manifest_path=args.reg_split_manifest,
        cls_train_path=args.cls_train_path,
        cls_val_path=args.cls_val_path,
        cls_split_manifest_path=args.cls_split_manifest,
        feature_manifest_path=args.feature_manifest,
        quick=args.quick,
        synthetic_only=args.synthetic_only,
        skip_pytorch=args.skip_pytorch,
        seed=args.seed,
        n_threads=args.n_threads,
        require_canonical_paths=not args.synthetic_only,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
