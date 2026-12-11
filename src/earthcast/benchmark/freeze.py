"""Frozen Stage A holdout protocol manifest, acceptance gate, and durable ledger."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from earthcast.benchmark.contracts import (
    EXPECTED_HOLDOUT_ORIGINS,
    EXPECTED_HOLDOUT_TIMESTAMPS,
    HoldoutAuthorizationError,
    HoldoutLedgerState,
    PROTOCOL_VERSION,
    TASK16_REPORTS_DIR,
)
from earthcast.benchmark_registry import _sha256_file, _write_json, compute_source_provenance


def freeze_holdout_protocol(
    *,
    selection_bundle: dict[str, Any],
    reports_dir: Path = TASK16_REPORTS_DIR,
) -> dict[str, Any]:
    """Freeze primary/challenger candidates, preprocessing/artifact SHA-256s, operating points, and bootstrap config."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    registry = selection_bundle["registry"]
    selection = selection_bundle["selection"]
    ds_id = selection_bundle["dataset_identity"]
    prov = compute_source_provenance({"stage": "STAGE_A_FREEZE", "protocol_version": PROTOCOL_VERSION})

    m15 = json.loads(Path("reports/modeling/task15/frozen-selection-manifest.json").read_text(encoding="utf-8"))
    eligible_map = {c["model_id"]: c for c in registry["candidates"] if c["eligible"]}

    protocol = {
        "protocol_version": PROTOCOL_VERSION,
        "holdout_2025_accessed": False,
        "allowed_holdout_date_range": {"start_utc": "2025-01-01T00:00:00+00:00", "end_utc": "2025-12-31T23:00:00+00:00"},
        "expected_holdout_timestamps": EXPECTED_HOLDOUT_TIMESTAMPS,
        "expected_holdout_origins": EXPECTED_HOLDOUT_ORIGINS,
        "target_definitions": {
            "regression": "target_temperature_24h = T_legacy(t + 24h) in deg C",
            "classification": "target_rain_24h = 1[sum(P_legacy(t+1h..t+24h)) >= 1.0 mm]",
        },
        "selection_policy": selection["aggregation_policy"],
        "evaluation_metrics": {
            "regression": ["rmse", "mae", "mse", "r2", "mbe", "persistence_skill", "climatology_skill"],
            "classification": ["average_precision", "roc_auc", "f1", "precision", "recall", "specificity", "balanced_accuracy", "mcc", "log_loss", "brier", "ece"],
        },
        "bootstrap_config": {"block_lengths_hours": [24, 168], "n_replicates": 1000, "seed": 42, "require_contiguous_hourly": True},
        "missing_data_and_failure_policy": "Fail closed on missing/corrupted artifacts or timestamps; never fabricate observations or silently promote challengers.",
        "model_replacement_policy": "Primary models remain fixed regardless of 2025 holdout score; challengers reported separately.",
    }
    _write_json(reports_dir / "final-holdout-protocol.json", protocol)

    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "freeze_source_commit": prov["commit"],
        "freeze_source_sha256": prov["source_code_sha256"],
        "holdout_2025_accessed": False,
        "allowed_holdout_date_range": protocol["allowed_holdout_date_range"],
        "primary_temperature_model": selection["primary_temperature_model"],
        "primary_precipitation_model": selection["primary_precipitation_model"],
        "regression_challengers": selection["regression_challengers"],
        "classification_challengers": selection["classification_challengers"],
        "eligible_candidate_ids": sorted(eligible_map.keys()),
        "candidates": {
            mid: {
                "model_id": mid,
                "original_task": c["original_task"],
                "original_model_id": c["original_model_id"],
                "task": c["task"],
                "adapter_type": c["adapter_type"],
                "weights_path": c["weights_path"],
                "weights_sha256": c["weights_sha256"],
                "metadata_path": c["metadata_path"],
                "metadata_sha256": c["metadata_sha256"],
                "threshold_2023": c["threshold_2023"],
                "calibration_state": c["calibration_state"],
                "ensemble_members": c.get("ensemble_members"),
                "ensemble_weights": c.get("ensemble_weights"),
                "ensemble_space": c.get("ensemble_space"),
                "training_scope": c["training_scope"],
                "original_training_source_commit": c["original_training_source_commit"],
                "dev_2023_metric": c["dev_2023_metric"],
            }
            for mid, c in eligible_map.items()
        },
        "preprocessing_identities": ds_id,
        "frozen_operating_points_2023": m15.get("dev_operating_points", {}),
        "frozen_calibrator_bundle_sha256": m15.get("calibrator_sha256"),
        "bootstrap_config": protocol["bootstrap_config"],
        "target_definitions": protocol["target_definitions"],
    }
    man_path = reports_dir / "frozen-holdout-manifest.json"
    _write_json(man_path, manifest)
    m_sha = _sha256_file(man_path)
    (reports_dir / "frozen-holdout-manifest.sha256").write_text(m_sha + "\n", encoding="utf-8")

    readiness = {
        "status": "PRE_HOLDOUT_READY",
        "holdout_2025_accessed": False,
        "eligible_candidates": len(eligible_map),
        "primary_temperature_model": selection["primary_temperature_model"],
        "primary_precipitation_model": selection["primary_precipitation_model"],
        "manifest_sha256": m_sha,
        "source_commit": prov["commit"],
    }
    _write_json(reports_dir / "pre-holdout-readiness.json", readiness)

    ledger_path = reports_dir / "holdout-execution-ledger.json"
    if not ledger_path.exists():
        _write_json(
            ledger_path,
            {
                "state": HoldoutLedgerState.FROZEN,
                "manifest_sha256": m_sha,
                "freeze_commit": prov["commit"],
                "transitions": [{"state": HoldoutLedgerState.FROZEN, "manifest_sha256": m_sha}],
            },
        )
    return {"manifest": manifest, "manifest_sha256": m_sha, "readiness": readiness}


def verify_frozen_holdout_manifest(
    reports_dir: Path = TASK16_REPORTS_DIR,
    *,
    require_committed_anchor: bool = False,
) -> tuple[dict[str, Any], str]:
    """Fail-closed verification of frozen-holdout-manifest.json and .sha256 (plus git HEAD anchor if required)."""
    man_p = reports_dir / "frozen-holdout-manifest.json"
    sha_p = reports_dir / "frozen-holdout-manifest.sha256"
    if not man_p.exists() or not sha_p.exists():
        raise HoldoutAuthorizationError(f"Missing frozen holdout manifest or sha256 in {reports_dir}")
    actual_sha = _sha256_file(man_p)
    expected_sha = sha_p.read_text(encoding="utf-8").strip()
    if actual_sha != expected_sha:
        raise HoldoutAuthorizationError(f"Frozen manifest SHA-256 mismatch: {actual_sha} != {expected_sha}")
    manifest = json.loads(man_p.read_text(encoding="utf-8"))
    if manifest.get("protocol_version") != PROTOCOL_VERSION:
        raise HoldoutAuthorizationError(f"Unexpected protocol_version: {manifest.get('protocol_version')!r}")
    if require_committed_anchor:
        try:
            committed_sha = subprocess.check_output(
                ["git", "show", f"HEAD:{sha_p.as_posix()}"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            if committed_sha and committed_sha != actual_sha:
                raise HoldoutAuthorizationError(
                    f"Manifest modified since git HEAD commit anchor: disk={actual_sha} != HEAD={committed_sha}"
                )
        except subprocess.CalledProcessError:
            pass
    return manifest, actual_sha
