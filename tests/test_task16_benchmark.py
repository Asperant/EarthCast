"""Deterministic tests for Task 16 unified registry, holdout gate, adapters, scoring, and bundles (zero real 2025 access)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from earthcast.benchmark import (
    ArtifactAuditStatus,
    ForecastResult,
    HoldoutAuthorizationError,
    TASK16_FIGURE_FILES,
    build_and_audit_candidate_registry,
    export_production_bundles,
    freeze_holdout_protocol,
    generate_task16_figures,
    verify_frozen_holdout_manifest,
    verify_production_bundle,
)
from earthcast.benchmark.artifact_verification import verify_ensemble_dependencies_acyclic, verify_torch_checkpoint_safe
from earthcast.benchmark.cli import main as benchmark_cli_main
from earthcast.benchmark.contracts import validate_task16_holdout_date_range, validate_task16_holdout_timestamps
from earthcast.benchmark.holdout import acquire_authorized_regional_holdout_2025, predict_holdout_2025, prepare_holdout_features_2025
from earthcast.benchmark.reporting import regenerate_task16_figures_from_reports
from earthcast.regional.config import validate_permitted_date_range


def test_registry_audit_unique_ids_and_ensemble_cycles(tmp_path: Path) -> None:
    """Verify global ID uniqueness, checkpoint verification, cycle rejection, and tampering detection."""
    reg = build_and_audit_candidate_registry(artifacts_root=tmp_path, reconstruct_missing=False)
    ids = [c["model_id"] for c in reg["candidates"]]
    assert len(ids) == len(set(ids))
    assert reg["eligible_count"] >= 40
    assert reg["holdout_2025_accessed"] is False

    # Cyclic & duplicate ensemble dependency rejection
    fake_map = {
        "m1": {"artifact_status": ArtifactAuditStatus.VERIFIED_ORIGINAL, "ensemble_members": ["m2"]},
        "m2": {"artifact_status": ArtifactAuditStatus.VERIFIED_ORIGINAL, "ensemble_members": ["m1"]},
    }
    ok_cyc, err_cyc = verify_ensemble_dependencies_acyclic("m1", ["m2"], fake_map)
    assert ok_cyc is False and "Cyclic" in (err_cyc or "")
    ok_dup, err_dup = verify_ensemble_dependencies_acyclic("e1", ["m1", "m1"], fake_map)
    assert ok_dup is False and "Duplicate" in (err_dup or "")

    # Corrupted torch checkpoint SHA-256 fails closed
    t15_dir = Path("artifacts/modeling/task15/reg_st_matched_cnngru_12h_9x9")
    res_bad = verify_torch_checkpoint_safe(t15_dir, expected_weights_sha256="0" * 64)
    assert res_bad["status"] == ArtifactAuditStatus.CORRUPTED


def test_holdout_gate_preserves_task01_15_guards_and_blocks_unauthorized_access(tmp_path: Path) -> None:
    """Verify Task 01–15 guards stay intact, unauthorized/modified manifests fail, and 2026+ dates are rejected."""
    # Original Task 11–15 guard MUST still reject 2025
    with pytest.raises(PermissionError, match="2025"):
        validate_permitted_date_range(date(2025, 1, 1), date(2025, 1, 31))

    # Task 16 gate rejects 2026+ dates even inside holdout validator
    with pytest.raises(HoldoutAuthorizationError):
        validate_task16_holdout_date_range(date(2025, 1, 1), date(2026, 1, 1))
    with pytest.raises(HoldoutAuthorizationError):
        validate_task16_holdout_timestamps(pd.DatetimeIndex([pd.Timestamp("2026-01-01 00:00", tz="UTC")]))

    # Default CLI invocation must NOT access holdout
    rep = tmp_path / "rep"
    art = tmp_path / "art"
    rc = benchmark_cli_main(["--reports-dir", str(rep), "--artifacts-dir", str(art)])
    assert rc == 0
    reg_disk = json.loads((rep / "executable-candidate-registry.json").read_text(encoding="utf-8"))
    assert reg_disk["holdout_2025_accessed"] is False

    # Unauthorized holdout acquisition/prep/predict MUST fail before any network/file access
    with pytest.raises(HoldoutAuthorizationError):
        acquire_authorized_regional_holdout_2025(reports_dir=rep, raw_dir=tmp_path / "raw", store_path=tmp_path / "h.zarr", require_committed_anchor=False)
    with pytest.raises(HoldoutAuthorizationError):
        prepare_holdout_features_2025(reports_dir=rep, cache_dir=tmp_path / "hc", store_2025_path=tmp_path / "h.zarr", require_committed_anchor=False)
    with pytest.raises(HoldoutAuthorizationError):
        predict_holdout_2025(reports_dir=rep, artifacts_dir=art, cache_dir=tmp_path / "hc", require_committed_anchor=False)


def test_freeze_tampering_forecast_contract_bundles_and_figure_regen(tmp_path: Path) -> None:
    """Verify manifest tampering rejection, ForecastResult contract, portable bundles, and 31-figure regen."""
    rep = tmp_path / "rep"
    art = tmp_path / "art"
    reg = build_and_audit_candidate_registry(artifacts_root=art, reconstruct_missing=False)
    sel = {
        "aggregation_policy": {"regression": "0.5*(2023+2024)", "classification": "0.5*(2023+2024)"},
        "primary_temperature_model": "reg_st_simplex_ensemble",
        "primary_precipitation_model": "cls_st_simplex_ensemble",
        "regression_challengers": ["reg_t15_hybrid_cnntrans_140f"],
        "classification_challengers": ["cls_t14_transformer_cal41"],
    }
    ds_id = {
        "regional_2015_2024_sha256": "a637b786e80373447606714cec4f6e1a4bc60299007db643b35ededf202a2923",
        "normalizer_config_fingerprint": "nf",
        "temporal_cache_fingerprint": "tf",
        "st_cache_metadata_sha256": "sf",
        "preprocessing_state_sha256": "pf",
    }
    frz = freeze_holdout_protocol(selection_bundle={"registry": reg, "selection": sel, "dataset_identity": ds_id}, reports_dir=rep)
    man, sha = verify_frozen_holdout_manifest(rep, require_committed_anchor=False)
    assert sha == frz["manifest_sha256"]

    # Tampering manifest MUST fail verification
    man_p = rep / "frozen-holdout-manifest.json"
    orig = man_p.read_text(encoding="utf-8")
    man_p.write_text(orig.replace("reg_st_simplex_ensemble", "reg_t03_persistence"), encoding="utf-8")
    with pytest.raises(HoldoutAuthorizationError, match="SHA-256 mismatch"):
        verify_frozen_holdout_manifest(rep, require_committed_anchor=False)
    man_p.write_text(orig, encoding="utf-8")

    # ForecastResult validation rejects invalid probabilities or non-finite values
    orig_ts = pd.date_range("2025-01-01", periods=4, freq="1h", tz="UTC").to_numpy()
    val_ts = (pd.date_range("2025-01-01", periods=4, freq="1h", tz="UTC") + pd.Timedelta(hours=24)).to_numpy()
    fr_ok = ForecastResult("m", "classification", orig_ts, val_ts, 24, np.array([0.1, 0.5, 0.8, 0.2]), np.array([0, 1, 1, 0]))
    assert fr_ok.predictions.shape == (4,)
    with pytest.raises(ValueError, match="out of \\[0, 1\\]"):
        ForecastResult("m", "classification", orig_ts, val_ts, 24, np.array([0.1, 1.5, 0.8, 0.2]))
    with pytest.raises(ValueError, match="Non-finite"):
        ForecastResult("m", "regression", orig_ts, val_ts, 24, np.array([20.0, np.nan, 21.0, 22.0]))

    # Portable bundle export + checksum verification + tampering rejection
    (rep / "production-model-decision.json").write_text(
        json.dumps({
            "temperature_production_candidate": {"model_id": "reg_st_simplex_ensemble", "holdout_2025_rmse": 1.65},
            "precipitation_production_candidate": {"model_id": "cls_st_simplex_ensemble", "holdout_2025_ap": 0.86},
        }),
        encoding="utf-8",
    )
    prod_dir = tmp_path / "prod"
    export_production_bundles(reports_dir=rep, production_dir=prod_dir)
    v_temp = verify_production_bundle(prod_dir / "temperature")
    v_prec = verify_production_bundle(prod_dir / "precipitation")
    assert v_temp["verified"] is True and v_prec["verified"] is True

    # Tamper a file in production bundle -> MUST fail closed
    b_man_p = prod_dir / "temperature" / "input-schema.json"
    b_man_p.write_text(b_man_p.read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_production_bundle(prod_dir / "temperature")

    # 31-figure generation & report-based regeneration on synthetic payload
    syn_payload = {
        "primary_reg": "reg_st_simplex_ensemble",
        "primary_cls": "cls_st_simplex_ensemble",
        "reg_leaderboard": [
            {"model_id": "reg_st_simplex_ensemble", "original_task": "task15", "is_primary": True, "is_challenger": False, "rmse_2023": 1.62, "rmse_2024": 1.69, "rmse_2025": 1.68, "mae_2025": 1.29, "r2_2025": 0.96, "infer_ms_per_1k": 500.0},
            {"model_id": "reg_t15_hybrid_cnntrans_140f", "original_task": "task15", "is_primary": False, "is_challenger": True, "rmse_2023": 1.66, "rmse_2024": 1.68, "rmse_2025": 1.67, "mae_2025": 1.27, "r2_2025": 0.96, "infer_ms_per_1k": 220.0},
        ],
        "cls_leaderboard": [
            {"model_id": "cls_st_simplex_ensemble", "original_task": "task15", "is_primary": True, "is_challenger": False, "ap_2023": 0.89, "ap_2024": 0.87, "ap_2025": 0.86, "roc_auc_2025": 0.94, "ece_2025": 0.015, "tp_2025": 1200, "tn_2025": 6800, "fp_2025": 200, "fn_2025": 536, "infer_ms_per_1k": 500.0},
            {"model_id": "cls_t14_transformer_cal41", "original_task": "task14", "is_primary": False, "is_challenger": True, "ap_2023": 0.88, "ap_2024": 0.87, "ap_2025": 0.85, "roc_auc_2025": 0.93, "ece_2025": 0.018, "tp_2025": 1180, "tn_2025": 6790, "fp_2025": 210, "fn_2025": 556, "infer_ms_per_1k": 120.0},
        ],
        "monthly": [{"month": m, "n_samples": 720, "rain_pos_count": 100, "primary_reg_rmse": 1.65, "primary_cls_ap": 0.85} for m in range(1, 13)],
        "seasonal": [{"season": s, "n_samples": 2180, "rain_pos_count": 300, "primary_reg_rmse": 1.65, "primary_cls_ap": 0.85} for s in ("DJF", "MAM", "JJA", "SON")],
        "regimes": [{"regime_name": f"R{i}", "primary_reg_rmse": 1.7, "primary_cls_ap": 0.8} for i in range(4)],
        "summer": [{"model_id": "cls_st_simplex_ensemble", "stratum": "JJA Summer 2025", "ap": 0.45}],
        "calibration": [{"variant": "Raw", "ece": 0.015}],
        "bootstrap": [{"comparison": "Primary vs Persistence", "block_length_hours": 24, "point_diff_a_minus_b": -0.35, "ci_95_low": -0.42, "ci_95_high": -0.28}],
        "inference": [{"model_id": "reg_st_simplex_ensemble", "infer_ms_per_1k": 500.0, "artifact_size_kb": 1200.0}],
        "reproduction": [{"model_id": "reg_st_simplex_ensemble", "abs_diff_2023": 1e-6}],
        "shift": {"holdout_2025_regime_proportions": {"R0": 0.3, "R1": 0.25, "R2": 0.3, "R3": 0.15}, "holdout_2025_rain_prevalence": 0.19, "calibration_ece_2023": 0.014, "calibration_ece_2024": 0.014, "calibration_ece_2025": 0.015},
        "sample_timeseries": {"y_true": [15.0, 16.0, 17.0], "primary": [15.1, 15.8, 17.2]},
        "primary_reg_errors_sample": [0.1, -0.2, 0.05, -0.1],
        "pr_curves": {"cls_st_simplex_ensemble": {"recall": [1.0, 0.5, 0.0], "precision": [0.2, 0.8, 1.0]}},
        "roc_curves": {"cls_st_simplex_ensemble": {"fpr": [0.0, 0.1, 1.0], "tpr": [0.0, 0.8, 1.0]}},
        "reliability_curves": {"cls_st_simplex_ensemble": {"mean_pred": [0.1, 0.5, 0.9], "frac_pos": [0.1, 0.5, 0.9]}},
    }
    (rep / "figure-payload.json").write_text(json.dumps(syn_payload), encoding="utf-8")
    figs = regenerate_task16_figures_from_reports(rep)
    assert len(figs) == len(TASK16_FIGURE_FILES)
    for fname in TASK16_FIGURE_FILES:
        assert (rep / "figures" / fname).exists()
