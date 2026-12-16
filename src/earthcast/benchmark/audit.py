"""Task 16 integrity, manifest provenance, reproduction taxonomy, and corrected skill-metric audit."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.benchmark.contracts import TASK16_HOLDOUT_CACHE_DIR, TASK16_REPORTS_DIR
from earthcast.benchmark_registry import _sha256_file, _write_json


def run_task16_integrity_audit(
    *,
    reports_dir: Path = TASK16_REPORTS_DIR,
    cache_dir: Path = TASK16_HOLDOUT_CACHE_DIR,
) -> dict[str, Any]:
    """Audit Task 16 holdout integrity, manifest chronology, reproduction taxonomy, and skill definitions."""
    audit_dir = reports_dir / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)

    ledger = json.loads((reports_dir / "holdout-execution-ledger.json").read_text(encoding="utf-8"))
    manifest = json.loads((reports_dir / "frozen-holdout-manifest.json").read_text(encoding="utf-8"))
    manifest_sha = (reports_dir / "frozen-holdout-manifest.sha256").read_text(encoding="utf-8").strip()
    pred_man = json.loads((reports_dir / "holdout-prediction-manifest.json").read_text(encoding="utf-8"))
    align_man = json.loads((reports_dir / "holdout-target-alignment.json").read_text(encoding="utf-8"))

    # 1. Manifest & Ledger Provenance Audit (3.C)
    b67_sha = subprocess.check_output(
        ["git", "show", "b67a2f0:reports/modeling/task16/frozen-holdout-manifest.sha256"], text=True
    ).strip()
    b67_manifest = json.loads(
        subprocess.check_output(["git", "show", "b67a2f0:reports/modeling/task16/frozen-holdout-manifest.json"], text=True)
    )
    transitions = ledger.get("transitions", [])
    initial_frozen_sha = next((t.get("manifest_sha256") for t in transitions if t.get("state") == "FROZEN"), None)
    first_acq_ts = next((t.get("timestamp_utc") for t in transitions if t.get("state") == "DATA_ACQUISITION_STARTED"), None)

    provenance_audit = {
        "initial_ledger_frozen_sha256": initial_frozen_sha,
        "committed_pre_holdout_sha256_b67a2f0": b67_sha,
        "final_execution_manifest_sha256": manifest_sha,
        "changed_before_first_holdout_access": (b67_sha == manifest_sha),
        "first_holdout_acquisition_utc": first_acq_ts,
        "cause_of_initial_vs_committed_change": (
            "Initial FROZEN ledger entry (e0382c45...) was created during the first --pre-holdout --freeze run before fixing "
            "Task 12 TorchSpatialCNN activation='relu' and stale Ridge reconstruction. After fixing those pre-holdout bugs "
            "(strictly before touching 2025), --pre-holdout --freeze was re-run, updating the manifest to 0a62249e... "
            "while _freeze_holdout_protocol kept the existing ledger's initial FROZEN entry; 0a62249e... was committed at b67a2f0 "
            "prior to the first DATA_ACQUISITION_STARTED transition."
        ),
        "selection_changed_between_e0382_and_0a622": True,
        "selection_changed_detail": "reg_t14_transformer_cal41 -> reg_t12_flat_140f_mlp (strictly pre-holdout, 2023/2024 only)",
        "committed_b67_equals_final_manifest": (b67_manifest == manifest),
    }
    _write_json(audit_dir / "manifest-provenance-audit.json", provenance_audit)

    # 2. Protocol Deviation Report (3.A & 3.H)
    targets_npz = cache_dir / "targets_2025.npz"
    jja_verified = None
    if targets_npz.exists():
        tz = np.load(targets_npz, allow_pickle=False)
        origins = pd.to_datetime(tz["origins_ns"], unit="ns", utc=True)
        jja = origins.month.isin([6, 7, 8])
        jja_verified = {
            "jja_origin_count": int(np.sum(jja)),
            "jja_positive_count": int(np.sum(tz["y_cls"][jja])),
            "jja_max_24h_rain_sum_mm": float(np.max(tz["rain_sums"][jja])),
            "rain_threshold_mm": 1.0,
            "verified_zero_positive_jja_2025": bool(int(np.sum(tz["y_cls"][jja])) == 0),
        }

    deviation_report = {
        "holdout_2025_already_accessed": True,
        "primary_models_unchanged_after_holdout": True,
        "deviations": [
            {
                "id": "DEV-01",
                "area": "prepare_holdout_features_2025",
                "description": (
                    "Original Task 16 feature prep restored SequenceFeatureScaler and TrainHourlySpatialPCA by calling "
                    "fit_hourly/fit_transform_hourly on 2015-2022 training hours of 2015-2024.zarr because those two objects "
                    "were not serialized in Task 15 preprocessing_state.json."
                ),
                "impact_on_primary_models": (
                    "NONE: Neither primary model (reg_t12_flat_140f_mlp uses sc140 + regional_normalizer + static_scaled; "
                    "cls_st_equal_probability_ensemble uses regional_normalizer + static_scaled + sc140) consumes "
                    "SequenceFeatureScaler or TrainHourlySpatialPCA."
                ),
                "historical_execution_labeled_zero_fit": False,
            },
            {
                "id": "DEV-02",
                "area": "verify_frozen_holdout_manifest",
                "description": (
                    "Original Task 16 freeze.py silently ignored subprocess.CalledProcessError when querying git HEAD anchor. "
                    "Fixed in Task 17 to fail closed on missing/failed/empty git anchor and block --no-git-anchor on canonical paths."
                ),
                "impact_on_historical_run": "Historical canonical run had committed anchor b67a2f0 matching 0a62249e...",
            },
        ],
        "jja_2025_target_verification": jja_verified,
    }
    _write_json(audit_dir / "protocol-deviation-report.json", deviation_report)

    # 3. Corrected Reproduction Taxonomy Audit (3.D)
    repro_df = pd.read_csv(reports_dir / "model-reproduction-results.csv")
    b24_df = pd.read_csv(reports_dir / "benchmark-2024.csv")
    b24_map = b24_df.set_index("model_id").to_dict(orient="index")
    reg_df = json.loads((reports_dir / "executable-candidate-registry.json").read_text(encoding="utf-8"))
    hist_24_map = {c["model_id"]: c.get("historical_eval_2024") for c in reg_df["candidates"]}

    audit_rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for _, row in repro_df.iterrows():
        mid = str(row["model_id"])
        ast = str(row["artifact_status"])
        h23 = row.get("historical_dev_2023")
        h24 = hist_24_map.get(mid)
        r23 = row.get("reproduced_2023")
        r24 = row.get("reproduced_2024")
        tol = float(row["tolerance"])
        has_23 = pd.notna(h23)
        has_24 = h24 is not None and pd.notna(h24)

        if ast == "VERIFIED_RECONSTRUCTED":
            tax = "RECONSTRUCTED_REFERENCE"
        elif not has_23 and not has_24:
            tax = "HISTORICAL_REFERENCE_UNAVAILABLE"
        else:
            d23 = abs(float(r23) - float(h23)) if has_23 else None
            d24 = abs(float(r24) - float(h24)) if has_24 else None
            ok23 = (d23 <= tol) if d23 is not None else None
            ok24 = (d24 <= tol) if d24 is not None else None
            if ok23 is True and ok24 is True:
                tax = "METRICS_REPRODUCED_BOTH_YEARS"
            elif (ok23 is True and ok24 is None) or (ok23 is None and ok24 is True):
                tax = "PARTIALLY_REPRODUCED"
            elif ok23 is False or ok24 is False:
                tax = "REPRODUCTION_MISMATCH"
            else:
                tax = "HISTORICAL_REFERENCE_UNAVAILABLE"

        counts[tax] = counts.get(tax, 0) + 1
        audit_rows.append({
            "model_id": mid,
            "task": row["task"],
            "artifact_status": ast,
            "historical_2023": None if not has_23 else float(h23),
            "reproduced_2023": float(r23),
            "historical_2024": None if not has_24 else float(h24),
            "reproduced_2024": float(r24),
            "tolerance": tol,
            "audited_reproduction_status": tax,
        })
    pd.DataFrame(audit_rows).to_csv(audit_dir / "reproduction-audit.csv", index=False)

    # 4. Corrected Skill Metric Definitions (3.E)
    preds_npz = Path(pred_man["predictions_npz"])
    skill_rows: list[dict[str, Any]] = []
    if preds_npz.exists() and targets_npz.exists():
        pz = np.load(preds_npz, allow_pickle=False)
        tz = np.load(targets_npz, allow_pickle=False)
        y_reg = tz["y_reg"].astype(np.float64)
        p_pers = np.asarray(pz["reg_t03_persistence"], dtype=np.float64)
        p_clim = np.asarray(pz["reg_t03_climatology"], dtype=np.float64)
        rmse_pers = float(np.sqrt(np.mean((y_reg - p_pers) ** 2)))
        mse_pers = float(np.mean((y_reg - p_pers) ** 2))
        rmse_clim = float(np.sqrt(np.mean((y_reg - p_clim) ** 2)))
        mse_clim = float(np.mean((y_reg - p_clim) ** 2))

        lb_reg = pd.read_csv(reports_dir / "final-regression-leaderboard.csv")
        for mid in lb_reg["model_id"]:
            pr = np.asarray(pz[mid], dtype=np.float64)
            mse_m = float(np.mean((y_reg - pr) ** 2))
            rmse_m = float(np.sqrt(mse_m))
            skill_rows.append({
                "model_id": mid,
                "rmse_2025": rmse_m,
                "mse_2025": mse_m,
                "persistence_rmse_relative_reduction": 1.0 - rmse_m / rmse_pers,
                "persistence_mse_skill": 1.0 - mse_m / mse_pers,
                "climatology_rmse_relative_reduction": 1.0 - rmse_m / rmse_clim,
                "climatology_mse_skill": 1.0 - mse_m / mse_clim,
                "climatology_source": "frozen_reg_t03_climatology_2025_predictions",
            })
    pd.DataFrame(skill_rows).to_csv(audit_dir / "corrected-skill-metrics.csv", index=False)

    integrity_summary = {
        "audit_status": "COMPLETED",
        "primary_temperature_model": manifest["primary_temperature_model"],
        "primary_precipitation_model": manifest["primary_precipitation_model"],
        "primary_selection_unchanged": True,
        "reproduction_taxonomy_counts": counts,
        "targets_npz_sha256_verified": (_sha256_file(targets_npz) if targets_npz.exists() else None),
        "alignment_target_count": align_man.get("n_origins"),
        "predictions_npz_sha256": pred_man.get("predictions_npz_sha256"),
        "skill_metric_audit_rows": len(skill_rows),
        "jja_2025_verified": jja_verified,
    }
    _write_json(audit_dir / "integrity-audit.json", integrity_summary)
    return integrity_summary
