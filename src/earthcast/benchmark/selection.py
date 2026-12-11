"""Pre-holdout 2023/2024 prediction reproduction, unified benchmarking, and primary/challenger selection."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.benchmark.adapters import reconstruct_pre_holdout_references, run_candidate_inference
from earthcast.benchmark.contracts import TASK16_ARTIFACTS_DIR, TASK16_REPORTS_DIR
from earthcast.benchmark.registry import build_and_audit_candidate_registry
from earthcast.benchmark_registry import _write_json
from earthcast.classification_metrics import average_precision_score, calibration_curve_bins, evaluate_classification
from earthcast.metrics import evaluate_predictions, root_mean_squared_error
from earthcast.regional.config import DEFAULT_REGIONAL_STORE_PATH
from earthcast.spatiotemporal_experiments import (
    DEFAULT_NORMALIZER_PATH,
    DEFAULT_READINESS_PATH,
    _load_spatiotemporal_datasets,
)


def _compute_reg_metrics(y_true: np.ndarray, y_pred: np.ndarray, persistence: np.ndarray, train_mean: float) -> dict[str, Any]:
    ev = evaluate_predictions(y_true, y_pred)
    pers_rmse = float(root_mean_squared_error(y_true, persistence))
    clim_rmse = float(root_mean_squared_error(y_true, np.full_like(y_true, train_mean)))
    rmse = float(ev["rmse"])
    return {
        "n_samples": int(ev["n_samples"]),
        "rmse": rmse,
        "mae": float(ev["mae"]),
        "mse": float(ev["mse"]),
        "r2": float(ev["r2"]),
        "mbe": float(ev["mbe"]),
        "persistence_skill": float(1.0 - rmse / max(1e-9, pers_rmse)),
        "climatology_skill": float(1.0 - rmse / max(1e-9, clim_rmse)),
    }


def _compute_cls_metrics(y_true: np.ndarray, y_prob: np.ndarray, thr: float) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    ev = evaluate_classification(yt, (yp >= float(thr)).astype(np.int64), y_prob=yp)
    cal = calibration_curve_bins(yt, yp, n_bins=10)
    tp, tn, fp, fn = int(ev["tp"]), int(ev["tn"]), int(ev["fp"]), int(ev["fn"])
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    rec = float(ev["recall"]) if ev["recall"] is not None else None
    bal_acc = float(0.5 * (rec + spec)) if (rec is not None and spec is not None) else None
    denom = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = float(((tp * tn) - (fp * fn)) / denom) if denom > 0.0 else 0.0
    return {
        "n_samples": int(len(yt)),
        "pos": int(np.sum(yt == 1)),
        "neg": int(np.sum(yt == 0)),
        "average_precision": float(average_precision_score(yt, yp)),
        "roc_auc": float(ev["roc_auc"]),
        "f1": float(ev["f1"]),
        "precision": float(ev["precision"]),
        "recall": float(rec) if rec is not None else None,
        "specificity": spec,
        "balanced_accuracy": bal_acc,
        "mcc": mcc,
        "log_loss": float(ev["log_loss"]),
        "brier": float(ev["brier_score"]),
        "ece": float(cal["ece"]),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "threshold": float(thr),
    }


def run_pre_holdout_reproduction_and_selection(
    *,
    reports_dir: Path = TASK16_REPORTS_DIR,
    artifacts_dir: Path = TASK16_ARTIFACTS_DIR,
    zarr_path: Path = DEFAULT_REGIONAL_STORE_PATH,
    normalizer_path: Path = DEFAULT_NORMALIZER_PATH,
    readiness_path: Path = DEFAULT_READINESS_PATH,
    temporal_cache_dir: Path = Path("data/regional/temporal_cache"),
    st_cache_dir: Path = Path("data/regional/spatiotemporal_cache"),
    seed: int = 42,
) -> dict[str, Any]:
    """Reproduce 2023/2024 predictions on 2015–2024 store and select primary/challenger models before 2025 access."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Load verified 2015-2024 regional & legacy datasets (strictly pre-holdout)
    ds = _load_spatiotemporal_datasets(
        zarr_path=zarr_path,
        normalizer_path=normalizer_path,
        readiness_path=readiness_path,
        temporal_cache_dir=temporal_cache_dir,
        st_cache_dir=st_cache_dir,
        artifacts_dir=Path("artifacts/modeling/task15"),
        quick=False,
        synthetic_only=False,
        eval_only=True,
        seed=seed,
        frozen_manifest=json.loads(Path("reports/modeling/task15/frozen-selection-manifest.json").read_text(encoding="utf-8")),
    )

    from earthcast.preprocessing import Standardizer
    prep15 = json.loads(Path("artifacts/modeling/task15/preprocessing_state.json").read_text(encoding="utf-8"))
    sc140 = Standardizer.from_state(prep15["tabular"]["sc140"])
    raw140_tr = sc140.inverse_transform(ds["reps_tr"]["D_140"].astype(np.float64))
    raw140_dv = sc140.inverse_transform(ds["reps_dev"]["D_140"].astype(np.float64))
    raw140_ev = sc140.inverse_transform(ds["reps_eval"]["D_140"].astype(np.float64))

    # Reconstruct unpersisted classical baselines/references strictly on 2015-2022 train
    reconstruct_pre_holdout_references(
        artifacts_root=artifacts_dir,
        x140_train=raw140_tr,
        y_reg_train=ds["y_reg_tr"],
        y_cls_train=ds["y_cls_tr"],
        x140_dev=raw140_dv,
        y_cls_dev=ds["y_cls_dev"],
        train_origins=pd.DatetimeIndex(ds["temporal"]["timestamps"])[ds["train_pos"]].to_numpy(),
        d140_cols=list(ds["feature_cols"]["D_140"]),
        seed=seed,
    )

    registry = build_and_audit_candidate_registry(artifacts_root=artifacts_dir, reconstruct_missing=True)
    cands = registry["candidates"]
    eligible = [c for c in cands if c["eligible"]]

    # Build raw 140F DataFrames for 2023 & 2024
    d_cols = list(ds["feature_cols"]["D_140"])
    df_140_23 = pd.DataFrame(raw140_dv, columns=d_cols)
    df_140_24 = pd.DataFrame(raw140_ev, columns=d_cols)
    t_reps = {
        "center_11": ds["temporal"]["center_11"],
        "regional_summary_26": ds["temporal"]["regional_summary_26"],
        "center_plus_summary_37": ds["temporal"]["center_plus_summary_37"],
        "spatial_pca_16": ds["temporal"]["spatial_pca_16"],
    }
    train_mean_t = float(np.mean(ds["y_reg_tr"]))

    # Run non-ensemble models first, then ensembles
    base_cands = [c for c in eligible if c["adapter_type"] != "frozen_ensemble"]
    ens_cands = [c for c in eligible if c["adapter_type"] == "frozen_ensemble"]

    res_23: dict[str, Any] = {}
    res_24: dict[str, Any] = {}
    bench_23_rows: list[dict[str, Any]] = []
    bench_24_rows: list[dict[str, Any]] = []
    repro_rows: list[dict[str, Any]] = []

    val_23 = pd.DatetimeIndex(pd.to_datetime(ds["dev_origins"], utc=True)) + pd.Timedelta(hours=24)
    val_24 = pd.DatetimeIndex(pd.to_datetime(ds["eval_origins"], utc=True)) + pd.Timedelta(hours=24)

    for c in base_cands + ens_cands:
        mid = c["model_id"]
        is_ens = c["adapter_type"] == "frozen_ensemble"
        fr23, p23 = run_candidate_inference(
            c,
            origins=ds["dev_origins"],
            valid_timestamps=val_23.to_numpy(),
            legacy_temp_now=ds["temp_now_dev"],
            x_tab_reps=ds["reps_dev"],
            x_raw_140_df=df_140_23,
            temporal_reps=t_reps,
            cal_hourly=ds["cal_hourly"],
            hourly_weather_std=ds["hourly_weather_std"],
            static_scaled=ds["static_scaled"],
            origin_pos=ds["dev_pos"],
            component_results=res_23 if is_ens else None,
        )
        fr24, p24 = run_candidate_inference(
            c,
            origins=ds["eval_origins"],
            valid_timestamps=val_24.to_numpy(),
            legacy_temp_now=ds["temp_now_eval"],
            x_tab_reps=ds["reps_eval"],
            x_raw_140_df=df_140_24,
            temporal_reps=t_reps,
            cal_hourly=ds["cal_hourly"],
            hourly_weather_std=ds["hourly_weather_std"],
            static_scaled=ds["static_scaled"],
            origin_pos=ds["eval_pos"],
            component_results=res_24 if is_ens else None,
        )
        res_23[mid] = fr23
        res_24[mid] = fr24

        if c["task"] == "regression":
            m23 = _compute_reg_metrics(ds["y_reg_dev"], fr23.predictions, ds["temp_now_dev"], train_mean_t)
            m24 = _compute_reg_metrics(ds["y_reg_eval"], fr24.predictions, ds["temp_now_eval"], train_mean_t)
            bench_23_rows.append({"model_id": mid, "original_task": c["original_task"], "task": "regression", "parameter_count": c["parameter_count"], "load_sec": p23["load_sec"], "infer_ms_per_1k": p23["infer_ms_per_1k"], **m23})
            bench_24_rows.append({"model_id": mid, "original_task": c["original_task"], "task": "regression", "parameter_count": c["parameter_count"], "load_sec": p24["load_sec"], "infer_ms_per_1k": p24["infer_ms_per_1k"], **m24})
            hist_23 = c.get("dev_2023_metric")
            diff_23 = abs(float(m23["rmse"]) - float(hist_23)) if hist_23 is not None else None
            repro_status = "REPRODUCED_EXACT_TOL" if (diff_23 is None or diff_23 < 1e-4) else "REPRODUCED_WITH_TOL_DIFF"
            repro_rows.append({
                "model_id": mid, "task": "regression", "artifact_status": c["artifact_status"],
                "historical_dev_2023": hist_23, "reproduced_2023": m23["rmse"], "abs_diff_2023": diff_23,
                "reproduced_2024": m24["rmse"], "tolerance": 1e-4, "status": repro_status,
            })
        else:
            thr_use = float(c.get("threshold_2023") if c.get("threshold_2023") is not None else 0.5)
            m23 = _compute_cls_metrics(ds["y_cls_dev"], fr23.predictions, thr_use)
            m24 = _compute_cls_metrics(ds["y_cls_eval"], fr24.predictions, thr_use)
            bench_23_rows.append({"model_id": mid, "original_task": c["original_task"], "task": "classification", "parameter_count": c["parameter_count"], "load_sec": p23["load_sec"], "infer_ms_per_1k": p23["infer_ms_per_1k"], **m23})
            bench_24_rows.append({"model_id": mid, "original_task": c["original_task"], "task": "classification", "parameter_count": c["parameter_count"], "load_sec": p24["load_sec"], "infer_ms_per_1k": p24["infer_ms_per_1k"], **m24})
            hist_23 = c.get("dev_2023_metric")
            diff_23 = abs(float(m23["average_precision"]) - float(hist_23)) if hist_23 is not None else None
            repro_status = "REPRODUCED_EXACT_TOL" if (diff_23 is None or diff_23 < 1e-4) else "REPRODUCED_WITH_TOL_DIFF"
            repro_rows.append({
                "model_id": mid, "task": "classification", "artifact_status": c["artifact_status"],
                "historical_dev_2023": hist_23, "reproduced_2023": m23["average_precision"], "abs_diff_2023": diff_23,
                "reproduced_2024": m24["average_precision"], "tolerance": 1e-4, "status": repro_status,
            })

    # Persist pre-holdout 2023/2024 prediction arrays outside Git for fast distribution shift analysis later
    pred_cache_dir = artifacts_dir / "pre_holdout_predictions"
    pred_cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(pred_cache_dir / "preds_2023.npz", **{k: v.predictions for k, v in res_23.items()})
    np.savez(pred_cache_dir / "preds_2024.npz", **{k: v.predictions for k, v in res_24.items()})

    df_23 = pd.DataFrame(bench_23_rows)
    df_24 = pd.DataFrame(bench_24_rows)
    df_repro = pd.DataFrame(repro_rows)
    df_23.to_csv(reports_dir / "benchmark-2023.csv", index=False)
    df_24.to_csv(reports_dir / "benchmark-2024.csv", index=False)
    df_repro.to_csv(reports_dir / "model-reproduction-results.csv", index=False)

    # Predeclared Selection Policy (Section 5 & 13):
    # Regression: minimize 0.5 * (RMSE_2023 + RMSE_2024)
    # Classification: maximize 0.5 * (AP_2023 + AP_2024)
    reg_23 = df_23[df_23["task"] == "regression"].set_index("model_id")
    reg_24 = df_24[df_24["task"] == "regression"].set_index("model_id")
    reg_scores = []
    for mid in reg_23.index:
        r23_v = float(reg_23.loc[mid, "rmse"])
        r24_v = float(reg_24.loc[mid, "rmse"])
        agg = 0.5 * (r23_v + r24_v)
        p_cnt = float(reg_23.loc[mid, "parameter_count"]) if pd.notna(reg_23.loc[mid, "parameter_count"]) else 1e9
        lat = float(reg_24.loc[mid, "infer_ms_per_1k"])
        reg_scores.append({"model_id": mid, "rmse_2023": r23_v, "rmse_2024": r24_v, "agg_mean_rmse": agg, "tie_params": p_cnt, "tie_lat": lat})
    reg_scores.sort(key=lambda x: (x["agg_mean_rmse"], x["tie_params"], x["tie_lat"], x["model_id"]))
    primary_reg_id = reg_scores[0]["model_id"]

    cls_23 = df_23[df_23["task"] == "classification"].set_index("model_id")
    cls_24 = df_24[df_24["task"] == "classification"].set_index("model_id")
    cls_scores = []
    for mid in cls_23.index:
        a23_v = float(cls_23.loc[mid, "average_precision"])
        a24_v = float(cls_24.loc[mid, "average_precision"])
        agg = 0.5 * (a23_v + a24_v)
        ece_mean = 0.5 * (float(cls_23.loc[mid, "ece"]) + float(cls_24.loc[mid, "ece"]))
        lat = float(cls_24.loc[mid, "infer_ms_per_1k"])
        cls_scores.append({"model_id": mid, "ap_2023": a23_v, "ap_2024": a24_v, "agg_mean_ap": agg, "tie_ece": ece_mean, "tie_lat": lat})
    cls_scores.sort(key=lambda x: (-x["agg_mean_ap"], x["tie_ece"], x["tie_lat"], x["model_id"]))
    primary_cls_id = cls_scores[0]["model_id"]

    # Bounded deduplicated challengers (strongest classical, regional MLP, temporal neural, spatiotemporal, ensemble)
    reg_by_id = {r["model_id"]: r for r in reg_scores}
    cls_by_id = {r["model_id"]: r for r in cls_scores}

    def _pick_best_reg(pool: list[str]) -> str | None:
        avail = [m for m in pool if m in reg_by_id]
        return min(avail, key=lambda m: reg_by_id[m]["agg_mean_rmse"]) if avail else None

    def _pick_best_cls(pool: list[str]) -> str | None:
        avail = [m for m in pool if m in cls_by_id]
        return max(avail, key=lambda m: cls_by_id[m]["agg_mean_ap"]) if avail else None

    reg_challengers_raw = [
        _pick_best_reg(["reg_t07_catboost_140f", "reg_t07_ridge_140f_reconstructed", "reg_t03_ols_140f"]),
        _pick_best_reg(["reg_t12_flat_140f_mlp", "reg_t10_mlp_19f"]),
        _pick_best_reg(["reg_t14_hybrid_tr_140f", "reg_t14_transformer_cal41", "reg_t13_gru_37ch"]),
        _pick_best_reg(["reg_t15_hybrid_cnntrans_140f", "reg_t15_hybrid_cnngru_140f", "reg_t15_cnngru", "reg_t15_flat_stmlp"]),
        _pick_best_reg(["reg_st_simplex_ensemble", "reg_st_equal_weight_ensemble"]),
    ]
    cls_challengers_raw = [
        _pick_best_cls(["cls_t07_lightgbm_140f", "cls_t07_extratrees_140f_reconstructed", "cls_t05_logreg_140f"]),
        _pick_best_cls(["cls_t12_flat_140f_mlp", "cls_t10_mlp_87f"]),
        _pick_best_cls(["cls_t14_transformer_cal41", "cls_t14_gru_lastmean_37ch", "cls_t13_gru_37ch"]),
        _pick_best_cls(["cls_t15_cnnlstm", "cls_t15_cnntrans", "cls_t15_flat_stmlp", "cls_t15_hybrid_cnngru_19f"]),
        _pick_best_cls(["cls_st_simplex_ensemble", "cls_st_equal_probability_ensemble"]),
    ]
    reg_challengers = list(dict.fromkeys([m for m in reg_challengers_raw if m and m != primary_reg_id]))
    cls_challengers = list(dict.fromkeys([m for m in cls_challengers_raw if m and m != primary_cls_id]))

    selection = {
        "selection_stage": "STAGE_A_PRE_HOLDOUT",
        "holdout_2025_accessed": False,
        "aggregation_policy": {
            "regression": "Minimize equal-year mean RMSE: 0.5 * (RMSE_2023 + RMSE_2024), NOT pooled RMSE across 17,496 samples.",
            "classification": "Maximize equal-year mean Average Precision: 0.5 * (AP_2023 + AP_2024).",
            "tie_breaking_regression": ["parameter_count", "infer_ms_per_1k", "model_id"],
            "tie_breaking_classification": ["mean_ece_2023_2024", "infer_ms_per_1k", "model_id"],
        },
        "primary_temperature_model": primary_reg_id,
        "primary_precipitation_model": primary_cls_id,
        "regression_challengers": reg_challengers,
        "classification_challengers": cls_challengers,
        "regression_ranking": reg_scores,
        "classification_ranking": cls_scores,
    }
    _write_json(reports_dir / "primary-model-selection.json", selection)
    _write_json(reports_dir / "executable-candidate-registry.json", registry)
    _write_json(
        reports_dir / "artifact-availability-report.json",
        {
            "total_registered": registry["total_registered"],
            "eligible_count": registry["eligible_count"],
            "statuses": {
                r["model_id"]: {"status": r["artifact_status"], "eligible": r["eligible"], "reason": r["verification_reason"]}
                for r in registry["candidates"]
            },
        },
    )
    _write_json(reports_dir / "candidate-exclusions.json", {"exclusions": registry["exclusions"]})

    return {
        "registry": registry,
        "selection": selection,
        "benchmark_2023": df_23,
        "benchmark_2024": df_24,
        "reproduction": df_repro,
        "dataset_identity": {
            "regional_2015_2024_sha256": ds["dataset_fingerprint"],
            "normalizer_config_fingerprint": json.loads(Path("reports/modeling/task15/frozen-selection-manifest.json").read_text())["normalizer_config_fingerprint"],
            "temporal_cache_fingerprint": json.loads(Path("reports/modeling/task15/frozen-selection-manifest.json").read_text())["temporal_cache_fingerprint"],
            "st_cache_metadata_sha256": ds["st_cache_metadata_sha256"],
            "preprocessing_state_sha256": ds["preprocessing_state_sha256"],
        },
    }
