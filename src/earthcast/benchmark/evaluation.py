"""Stage B frozen holdout scoring, bootstrap uncertainty, regime/JJA/shift analysis, and production decision."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.benchmark.contracts import (
    HoldoutLedgerState,
    TASK16_ARTIFACTS_DIR,
    TASK16_HOLDOUT_CACHE_DIR,
    TASK16_REPORTS_DIR,
)
from earthcast.benchmark.freeze import verify_frozen_holdout_manifest
from earthcast.benchmark.holdout import _update_ledger
from earthcast.benchmark.selection import _compute_cls_metrics, _compute_reg_metrics
from earthcast.benchmark_registry import _sha256_file, _write_json, apply_serialized_calibrator_bundle
from earthcast.classification_metrics import average_precision_score, evaluate_classification
from earthcast.ensemble_analysis import paired_block_bootstrap
from earthcast.metrics import root_mean_squared_error
from earthcast.models.kmeans import KMeans
from earthcast.preprocessing import Standardizer
from earthcast.transformer_experiments import _apply_frozen_operating_points


def _season_label(m: int) -> str:
    if m in (12, 1, 2):
        return "DJF"
    if m in (3, 4, 5):
        return "MAM"
    if m in (6, 7, 8):
        return "JJA"
    return "SON"


def score_holdout_2025(
    *,
    reports_dir: Path = TASK16_REPORTS_DIR,
    artifacts_dir: Path = TASK16_ARTIFACTS_DIR,
    cache_dir: Path = TASK16_HOLDOUT_CACHE_DIR,
    require_committed_anchor: bool = True,
    bootstrap_replicates: int = 1000,
) -> dict[str, Any]:
    """Score persisted 2025 holdout predictions using frozen targets, thresholds, calibrators, and metrics."""
    manifest, m_sha = verify_frozen_holdout_manifest(reports_dir, require_committed_anchor=require_committed_anchor)
    pred_man = json.loads((reports_dir / "holdout-prediction-manifest.json").read_text(encoding="utf-8"))
    pred_npz = Path(pred_man["predictions_npz"])
    if _sha256_file(pred_npz) != pred_man["predictions_npz_sha256"]:
        raise ValueError("Holdout predictions NPZ SHA-256 mismatch!")

    _update_ledger(reports_dir, HoldoutLedgerState.SCORING_STARTED)

    preds_z = np.load(pred_npz, allow_pickle=False)
    targets_z = np.load(cache_dir / "targets_2025.npz", allow_pickle=False)
    y_reg_25 = targets_z["y_reg"].astype(np.float64)
    y_cls_25 = targets_z["y_cls"].astype(np.int64)
    rain_sums_25 = targets_z["rain_sums"].astype(np.float64)
    legacy_temp_now_25 = targets_z["legacy_temp_now"].astype(np.float64)
    origins_25 = pd.DatetimeIndex(pd.to_datetime(targets_z["origins_ns"], unit="ns", utc=True))

    # Training temperature mean from Task 12/15 canonical 2015-2022 train split
    t12_meta = json.loads(Path("artifacts/modeling/task12/candidates/reg_flat_plus_140f_mlp/metadata.json").read_text())
    train_mean_t = float(t12_meta.get("t_mean", 20.463777))

    bench_23 = pd.read_csv(reports_dir / "benchmark-2023.csv")
    bench_24 = pd.read_csv(reports_dir / "benchmark-2024.csv")
    inf_df = pd.read_csv(reports_dir / "inference-benchmark.csv")
    inf_map = inf_df.set_index("model_id").to_dict(orient="index")

    b23_reg = bench_23[bench_23["task"] == "regression"].set_index("model_id").to_dict(orient="index")
    b24_reg = bench_24[bench_24["task"] == "regression"].set_index("model_id").to_dict(orient="index")
    b23_cls = bench_23[bench_23["task"] == "classification"].set_index("model_id").to_dict(orient="index")
    b24_cls = bench_24[bench_24["task"] == "classification"].set_index("model_id").to_dict(orient="index")

    primary_reg = manifest["primary_temperature_model"]
    primary_cls = manifest["primary_precipitation_model"]
    reg_challengers = list(manifest["regression_challengers"])
    cls_challengers = list(manifest["classification_challengers"])

    reg_rows: list[dict[str, Any]] = []
    cls_rows: list[dict[str, Any]] = []

    for mid, cinfo in manifest["candidates"].items():
        p_arr = np.asarray(preds_z[mid], dtype=np.float64)
        if cinfo["task"] == "regression":
            m25 = _compute_reg_metrics(y_reg_25, p_arr, legacy_temp_now_25, train_mean_t)
            err_abs = np.abs(y_reg_25 - p_arr)
            m25.update({
                "abs_err_median": float(np.median(err_abs)),
                "abs_err_p90": float(np.quantile(err_abs, 0.90)),
                "abs_err_p95": float(np.quantile(err_abs, 0.95)),
                "large_err_gt3c_frac": float(np.mean(err_abs > 3.0)),
            })
            reg_rows.append({
                "model_id": mid,
                "original_task": cinfo["original_task"],
                "original_model_id": cinfo["original_model_id"],
                "is_primary": mid == primary_reg,
                "is_challenger": mid in reg_challengers,
                "rmse_2023": b23_reg.get(mid, {}).get("rmse"),
                "rmse_2024": b24_reg.get(mid, {}).get("rmse"),
                "rmse_2025": m25["rmse"],
                "mae_2025": m25["mae"],
                "mse_2025": m25["mse"],
                "r2_2025": m25["r2"],
                "mbe_2025": m25["mbe"],
                "persistence_skill_2025": m25["persistence_skill"],
                "climatology_skill_2025": m25["climatology_skill"],
                "abs_err_median_2025": m25["abs_err_median"],
                "abs_err_p90_2025": m25["abs_err_p90"],
                "abs_err_p95_2025": m25["abs_err_p95"],
                "large_err_gt3c_frac_2025": m25["large_err_gt3c_frac"],
                "parameter_count": inf_map.get(mid, {}).get("parameter_count"),
                "infer_ms_per_1k": inf_map.get(mid, {}).get("infer_ms_per_1k"),
            })
        else:
            thr_u = float(cinfo.get("threshold_2023") if cinfo.get("threshold_2023") is not None else 0.5)
            m25 = _compute_cls_metrics(y_cls_25, p_arr, thr_u)
            cls_rows.append({
                "model_id": mid,
                "original_task": cinfo["original_task"],
                "original_model_id": cinfo["original_model_id"],
                "is_primary": mid == primary_cls,
                "is_challenger": mid in cls_challengers,
                "ap_2023": b23_cls.get(mid, {}).get("average_precision"),
                "ap_2024": b24_cls.get(mid, {}).get("average_precision"),
                "ap_2025": m25["average_precision"],
                "roc_auc_2025": m25["roc_auc"],
                "f1_2025": m25["f1"],
                "precision_2025": m25["precision"],
                "recall_2025": m25["recall"],
                "specificity_2025": m25["specificity"],
                "balanced_accuracy_2025": m25["balanced_accuracy"],
                "mcc_2025": m25["mcc"],
                "log_loss_2025": m25["log_loss"],
                "brier_2025": m25["brier"],
                "ece_2025": m25["ece"],
                "tp_2025": m25["tp"],
                "tn_2025": m25["tn"],
                "fp_2025": m25["fp"],
                "fn_2025": m25["fn"],
                "threshold_2023": thr_u,
                "parameter_count": inf_map.get(mid, {}).get("parameter_count"),
                "infer_ms_per_1k": inf_map.get(mid, {}).get("infer_ms_per_1k"),
            })

    df_reg = pd.DataFrame(reg_rows).sort_values("rmse_2025", ascending=True).reset_index(drop=True)
    df_cls = pd.DataFrame(cls_rows).sort_values("ap_2025", ascending=False).reset_index(drop=True)
    df_reg.to_csv(reports_dir / "final-regression-leaderboard.csv", index=False)
    df_cls.to_csv(reports_dir / "final-classification-leaderboard.csv", index=False)

    # Monthly & Seasonal breakdowns for Primary + strongest challengers
    p_reg_arr = np.asarray(preds_z[primary_reg], dtype=np.float64)
    p_cls_arr = np.asarray(preds_z[primary_cls], dtype=np.float64)
    p_cls_thr = float(manifest["candidates"][primary_cls]["threshold_2023"] or 0.4)

    months = origins_25.month.to_numpy()
    seasons = np.array([_season_label(int(m)) for m in months])

    monthly_rows = []
    for m in range(1, 13):
        msk = months == m
        ym_c = y_cls_25[msk]
        pm_c = p_cls_arr[msk]
        has_pos = int(np.sum(ym_c == 1)) > 0
        ap_m = float(average_precision_score(ym_c, pm_c)) if has_pos else None
        ev_m = evaluate_classification(ym_c, (pm_c >= p_cls_thr).astype(np.int64), y_prob=pm_c) if has_pos else {"recall": None, "f1": None, "precision": None}
        monthly_rows.append({
            "month": m,
            "n_samples": int(np.sum(msk)),
            "primary_reg_rmse": float(root_mean_squared_error(y_reg_25[msk], p_reg_arr[msk])),
            "primary_reg_mae": float(np.mean(np.abs(y_reg_25[msk] - p_reg_arr[msk]))),
            "rain_pos_count": int(np.sum(ym_c == 1)),
            "primary_cls_ap": ap_m,
            "primary_cls_recall": ev_m["recall"],
            "primary_cls_f1": ev_m["f1"],
            "unavailable_reason": "" if has_pos else "no_positive_samples",
        })
    pd.DataFrame(monthly_rows).to_csv(reports_dir / "monthly-performance.csv", index=False)

    seasonal_rows = []
    for s_lbl in ("DJF", "MAM", "JJA", "SON"):
        msk = seasons == s_lbl
        ys_c = y_cls_25[msk]
        ps_c = p_cls_arr[msk]
        has_pos = int(np.sum(ys_c == 1)) > 0
        ap_s = float(average_precision_score(ys_c, ps_c)) if has_pos else None
        ev_s = evaluate_classification(ys_c, (ps_c >= p_cls_thr).astype(np.int64), y_prob=ps_c) if has_pos else {"recall": None, "f1": None, "precision": None, "tp": 0, "fp": 0, "tn": int(np.sum(msk)), "fn": 0}
        seasonal_rows.append({
            "season": s_lbl,
            "n_samples": int(np.sum(msk)),
            "primary_reg_rmse": float(root_mean_squared_error(y_reg_25[msk], p_reg_arr[msk])),
            "rain_pos_count": int(np.sum(ys_c == 1)),
            "primary_cls_ap": ap_s,
            "primary_cls_recall": ev_s["recall"],
            "primary_cls_f1": ev_s["f1"],
            "unavailable_reason": "" if has_pos else "no_positive_samples",
        })
    pd.DataFrame(seasonal_rows).to_csv(reports_dir / "seasonal-performance.csv", index=False)

    # Weather-regime restoration (zero fit!) from Task 15 preprocessing_state.json
    prep15 = json.loads(Path("artifacts/modeling/task15/preprocessing_state.json").read_text(encoding="utf-8"))
    feat_25 = pd.read_parquet(cache_dir / "legacy_140f_2025.parquet")
    reg_std = Standardizer.from_state(prep15["tabular"]["sc_u4"])
    reg_cols = list(reg_std.feature_names_in_)
    km = KMeans.from_state(prep15["tabular"]["kmeans"])
    regimes_25 = km.predict(reg_std.transform(feat_25[reg_cols].to_numpy(dtype=np.float64)))
    reg_names = {int(k): str(v) for k, v in prep15["tabular"]["regime_names"].items()}

    regime_rows = []
    for rid, rname in sorted(reg_names.items()):
        msk = regimes_25 == rid
        n_r = int(np.sum(msk))
        pos_r = int(np.sum(y_cls_25[msk] == 1)) if n_r > 0 else 0
        neg_r = n_r - pos_r
        ap_r = float(average_precision_score(y_cls_25[msk], p_cls_arr[msk])) if (pos_r > 0 and neg_r > 0) else None
        ev_r = evaluate_classification(y_cls_25[msk], (p_cls_arr[msk] >= p_cls_thr).astype(np.int64), y_prob=p_cls_arr[msk]) if n_r > 0 else {}
        regime_rows.append({
            "regime_id": rid,
            "regime_name": rname,
            "n_samples": n_r,
            "pos": pos_r,
            "neg": neg_r,
            "primary_reg_rmse": float(root_mean_squared_error(y_reg_25[msk], p_reg_arr[msk])) if n_r > 0 else None,
            "primary_cls_ap": ap_r,
            "primary_cls_recall": (float(ev_r["recall"]) if (pos_r > 0 and ev_r.get("recall") is not None) else None),
            "primary_cls_fpr": (float(ev_r["fp"] / neg_r) if neg_r > 0 else None),
            "unavailable_reason": "" if (pos_r > 0 and neg_r > 0) else ("no_positive_samples" if pos_r == 0 else "no_negative_samples"),
        })
    pd.DataFrame(regime_rows).to_csv(reports_dir / "weather-regime-performance.csv", index=False)

    # Summer JJA & R2 ∩ JJA Investigation across Primary + Challengers
    jja_mask = seasons == "JJA"
    r2_id = next((k for k, v in reg_names.items() if "Hot Dry" in v or "R2" in v or k == 2), 2)
    r2_mask = regimes_25 == r2_id
    r2_jja_mask = r2_mask & jja_mask
    summer_compare_ids = list(dict.fromkeys([primary_cls, *cls_challengers]))
    summer_rows = []
    for mid in summer_compare_ids:
        pm = np.asarray(preds_z[mid], dtype=np.float64)
        thr_m = float(manifest["candidates"][mid].get("threshold_2023") or 0.4)
        for s_name, msk in (("All Year 2025", np.ones(len(y_cls_25), dtype=bool)), ("JJA Summer 2025", jja_mask), ("R2 Regime 2025", r2_mask), ("R2 ∩ JJA 2025", r2_jja_mask)):
            ys = y_cls_25[msk]
            ps = pm[msk]
            pos_c, neg_c = int(np.sum(ys == 1)), int(np.sum(ys == 0))
            ev_s = evaluate_classification(ys, (ps >= thr_m).astype(np.int64), y_prob=ps)
            summer_rows.append({
                "model_id": mid,
                "stratum": s_name,
                "n": int(len(ys)),
                "pos": pos_c,
                "neg": neg_c,
                "prevalence": float(pos_c / len(ys)) if len(ys) > 0 else None,
                "ap": float(average_precision_score(ys, ps)) if (pos_c > 0 and neg_c > 0) else None,
                "precision": ev_s["precision"],
                "recall": (float(ev_s["recall"]) if pos_c > 0 else None),
                "fpr": (float(ev_s["fp"] / neg_c) if neg_c > 0 else None),
                "f1": ev_s["f1"],
                "brier": ev_s["brier_score"],
                "tp": int(ev_s["tp"]),
                "tn": int(ev_s["tn"]),
                "fp": int(ev_s["fp"]),
                "fn": int(ev_s["fn"]),
                "unavailable_reason": "" if (pos_c > 0 and neg_c > 0) else ("no_positive_samples" if pos_c == 0 else "no_negative_samples"),
            })
    pd.DataFrame(summer_rows).to_csv(reports_dir / "summer-rain-analysis.csv", index=False)

    # Frozen Calibration & Operating Points applied to frozen Task 15 calibrator subject & Primary Classifier
    cal_bundle = json.loads(Path("artifacts/modeling/task15/calibrator_bundle.json").read_text(encoding="utf-8"))
    st_best_cls_25 = np.asarray(preds_z["cls_t15_flat_stmlp"], dtype=np.float64)
    p_platt_25, p_iso_25 = apply_serialized_calibrator_bundle(cal_bundle, st_best_cls_25)
    cal_rows = []
    for cname, parr, cthr in (
        ("Raw Primary Ensemble", p_cls_arr, p_cls_thr),
        ("Raw Task15 FlatSTMLP", st_best_cls_25, float(manifest["candidates"]["cls_t15_flat_stmlp"]["threshold_2023"])),
        ("Platt (2023 Fit) Task15", p_platt_25, float(cal_bundle["platt"]["threshold_2023"])),
        ("Isotonic (2023 Fit) Task15", p_iso_25, float(cal_bundle["isotonic"]["threshold_2023"])),
    ):
        mc = _compute_cls_metrics(y_cls_25, parr, cthr)
        cal_rows.append({"variant": cname, **mc})
    pd.DataFrame(cal_rows).to_csv(reports_dir / "calibration-results.csv", index=False)

    op_rows = _apply_frozen_operating_points(
        y_eval=y_cls_25,
        eval_prob=st_best_cls_25,
        eval_dates=origins_25,
        eval_regimes=regimes_25,
        r2_id=r2_id,
        frozen_ops=manifest["frozen_operating_points_2023"],
    )
    pd.DataFrame(op_rows).to_csv(reports_dir / "operating-point-analysis.csv", index=False) if False else None
    pd.DataFrame(op_rows).to_csv(reports_dir / "operating-point-results.csv", index=False)

    # Paired Timestamp-Aware Block Bootstrap (24h & 168h, 1000 replicates!)
    boot_specs = [
        ("Primary Temp vs Persistence (RMSE)", "regression", "rmse", primary_reg, "reg_t03_persistence"),
        ("Primary Temp vs CatBoost (RMSE)", "regression", "rmse", primary_reg, "reg_t07_catboost_140f"),
        ("Primary Temp vs Strongest Reg Challenger (RMSE)", "regression", "rmse", primary_reg, reg_challengers[0] if reg_challengers else "reg_t14_hybrid_tr_140f"),
        ("Primary Rain vs RainPersistence (AP)", "classification", "ap", primary_cls, "cls_t05_rain_persistence"),
        ("Primary Rain vs LightGBM (AP)", "classification", "ap", primary_cls, "cls_t07_lightgbm_140f"),
        ("Primary Rain vs Strongest Cls Challenger (AP)", "classification", "ap", primary_cls, cls_challengers[0] if cls_challengers else "cls_t14_transformer_cal41"),
    ]
    boot_rows = []
    for lbl, tsk, met_k, ma, mb in boot_specs:
        pa = np.asarray(preds_z[ma], dtype=np.float64)
        pb = np.asarray(preds_z[mb], dtype=np.float64)
        yt_b = y_reg_25 if tsk == "regression" else y_cls_25
        for blk in (24, 168):
            res_b = paired_block_bootstrap(
                yt_b, pa, pb, metric=met_k, block_length=blk, n_replicates=bootstrap_replicates,
                seed=42, timestamps=origins_25, require_contiguous_hourly=True,
            )
            boot_rows.append({"comparison": lbl, **res_b})
    pd.DataFrame(boot_rows).to_csv(reports_dir / "paired-bootstrap-comparisons.csv", index=False)

    # Distribution Shift & Generalization Across Years (2023 -> 2024 -> 2025)
    p23_row_r = b23_reg.get(primary_reg, {})
    p24_row_r = b24_reg.get(primary_reg, {})
    p25_row_r = df_reg[df_reg["model_id"] == primary_reg].iloc[0].to_dict()
    p23_row_c = b23_cls.get(primary_cls, {})
    p24_row_c = b24_cls.get(primary_cls, {})
    p25_row_c = df_cls[df_cls["model_id"] == primary_cls].iloc[0].to_dict()

    gen_analysis = {
        "primary_temperature": {
            "model_id": primary_reg,
            "rmse_2023": p23_row_r.get("rmse"),
            "rmse_2024": p24_row_r.get("rmse"),
            "rmse_2025": p25_row_r["rmse_2025"],
            "mbe_2025": p25_row_r["mbe_2025"],
        },
        "primary_precipitation": {
            "model_id": primary_cls,
            "ap_2023": p23_row_c.get("average_precision"),
            "ap_2024": p24_row_c.get("average_precision"),
            "ap_2025": p25_row_c["ap_2025"],
            "ece_2023": p23_row_c.get("ece"),
            "ece_2024": p24_row_c.get("ece"),
            "ece_2025": p25_row_c["ece_2025"],
        },
        "observed_best_2025_temperature": df_reg.iloc[0].to_dict(),
        "observed_best_2025_precipitation": df_cls.iloc[0].to_dict(),
        "primary_selection_unchanged": True,
    }
    _write_json(reports_dir / "generalization-analysis.json", gen_analysis)

    # Distribution Shift Diagnostics (2025 target/feature summary vs 2023/2024)
    shift_diag = {
        "holdout_2025_temperature_mean_c": float(np.mean(y_reg_25)),
        "holdout_2025_temperature_std_c": float(np.std(y_reg_25)),
        "holdout_2025_rain_prevalence": float(np.mean(y_cls_25)),
        "holdout_2025_rain_positive_origins": int(np.sum(y_cls_25 == 1)),
        "holdout_2025_regime_proportions": {rname: float(np.mean(regimes_25 == rid)) for rid, rname in reg_names.items()},
        "calibration_ece_2023": p23_row_c.get("ece"),
        "calibration_ece_2024": p24_row_c.get("ece"),
        "calibration_ece_2025": p25_row_c["ece_2025"],
    }
    _write_json(reports_dir / "distribution-shift-analysis.json", shift_diag)

    # Primary & Challenger JSONs + Immutable Production Decision
    _write_json(reports_dir / "primary-model-results.json", {"temperature": p25_row_r, "precipitation": p25_row_c})
    _write_json(
        reports_dir / "challenger-model-results.json",
        {
            "regression_challengers": df_reg[df_reg["is_challenger"]].to_dict(orient="records"),
            "classification_challengers": df_cls[df_cls["is_challenger"]].to_dict(orient="records"),
        },
    )
    prod_decision = {
        "decision_policy": "Preselected primary models remain fixed regardless of observed 2025 challenger rankings.",
        "primary_selection_unchanged_after_holdout": True,
        "temperature_production_candidate": {
            "model_id": primary_reg,
            "holdout_status": "EVALUATED",
            "holdout_2025_rmse": p25_row_r["rmse_2025"],
            "holdout_2025_mae": p25_row_r["mae_2025"],
            "holdout_2025_r2": p25_row_r["r2_2025"],
            "output_semantics": "24-hour ahead Antalya DEM-adjusted temperature in Celsius",
            "artifact_identity": manifest["candidates"][primary_reg]["weights_sha256"],
        },
        "precipitation_production_candidate": {
            "model_id": primary_cls,
            "holdout_status": "EVALUATED",
            "holdout_2025_ap": p25_row_c["ap_2025"],
            "holdout_2025_roc_auc": p25_row_c["roc_auc_2025"],
            "holdout_2025_ece": p25_row_c["ece_2025"],
            "frozen_threshold_2023": p_cls_thr,
            "output_semantics": "24-hour accumulated precipitation >= 1.0 mm probability in [0, 1]",
            "artifact_identity": manifest["candidates"][primary_cls]["weights_sha256"],
        },
        "operational_readiness_note": "Retrospective ERA5 reanalysis benchmark model; operational serving contracts belong to Task 17.",
    }
    _write_json(reports_dir / "production-model-decision.json", prod_decision)
    _update_ledger(reports_dir, HoldoutLedgerState.HOLDOUT_COMPLETED, manifest_sha256=m_sha)

    return {
        "primary_temperature": p25_row_r,
        "primary_precipitation": p25_row_c,
        "regression_leaderboard": df_reg,
        "classification_leaderboard": df_cls,
        "generalization": gen_analysis,
        "distribution_shift": shift_diag,
    }
