"""Comprehensive deterministic unit and integration tests for Task 16 integrity fixes and Task 17 serving/API."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from earthcast.api.app import create_app
from earthcast.benchmark.contracts import TASK16_REPORTS_DIR, HoldoutAuthorizationError, HoldoutLedgerState
from earthcast.benchmark.freeze import verify_frozen_holdout_manifest
from earthcast.benchmark.holdout import _update_ledger
from earthcast.benchmark.reporting import verify_production_bundle
from earthcast.features import build_inference_feature_frame
from earthcast.serving.bundles import load_and_verify_bundle
from earthcast.serving.config import ServingConfig
from earthcast.serving.contracts import (
    ANTALYA_LAT,
    ANTALYA_LON,
    CANONICAL_LEGACY_RAW_COLUMNS,
    EXPECTED_LATITUDES_N_TO_S,
    EXPECTED_LONGITUDES_W_TO_E,
    REQUIRED_HISTORY_HOURS,
)
from earthcast.serving.errors import BundleIntegrityError, InferenceExecutionError
from earthcast.serving.predictor import ForecastService


def _synthetic_169h_payload(origin_iso: str = "2024-06-15T12:00:00Z") -> dict:
    end_ts = pd.Timestamp(origin_iso)
    ts_list = pd.date_range(end=end_ts, periods=REQUIRED_HISTORY_HOURS, freq="h", tz="UTC")
    legacy_rows = []
    for i, t in enumerate(ts_list):
        legacy_rows.append(
            {
                "timestamp_utc": t.isoformat(),
                "temperature_2m": 22.0 + 3.0 * np.sin(2.0 * np.pi * i / 24.0),
                "relative_humidity_2m": 55.0,
                "dew_point_2m": 12.0,
                "precipitation": 0.0,
                "surface_pressure": 1005.0,
                "pressure_msl": 1012.0,
                "wind_speed_10m": 3.5,
                "wind_direction_10m": 180.0,
                "cloud_cover": 20.0,
                "shortwave_radiation": 250.0,
            }
        )
    reg_ts = [t.isoformat() for t in ts_list[-12:]]
    reg_w = np.zeros((12, 11, 9, 9), dtype=np.float32)
    reg_w[:, 0, :, :] = 21.0
    reg_w[:, 1, :, :] = 11.0
    reg_w[:, 2, :, :] = 55.0
    reg_w[:, 4, :, :] = 990.0
    reg_w[:, 5, :, :] = 1012.0
    reg_w[:, 6, :, :] = 3.5
    reg_w[:, 8, :, :] = -1.0
    reg_w[:, 9, :, :] = 20.0
    reg_w[:, 10, :, :] = 250.0
    return {
        "forecast_origin_utc": end_ts.isoformat(),
        "location": {
            "name": "Antalya",
            "latitude": ANTALYA_LAT,
            "longitude": ANTALYA_LON,
            "latitudes": list(EXPECTED_LATITUDES_N_TO_S),
            "longitudes": list(EXPECTED_LONGITUDES_W_TO_E),
        },
        "legacy_observations": legacy_rows,
        "regional_timestamps_utc": reg_ts,
        "regional_weather": reg_w.tolist(),
    }


def test_task16_fail_closed_git_anchor_and_ledger(tmp_path: Path) -> None:
    rep = tmp_path / "task16_rep"
    rep.mkdir(parents=True, exist_ok=True)
    for fn in ("frozen-holdout-manifest.json", "frozen-holdout-manifest.sha256", "pre-holdout-readiness.json"):
        shutil.copy2(TASK16_REPORTS_DIR / fn, rep / fn)

    # Missing git anchor in untracked tmp_path must fail closed
    with pytest.raises(HoldoutAuthorizationError):
        verify_frozen_holdout_manifest(rep, require_committed_anchor=True)

    # Canonical path must reject --no-git-anchor bypass
    with pytest.raises(HoldoutAuthorizationError):
        verify_frozen_holdout_manifest(TASK16_REPORTS_DIR, require_committed_anchor=False)

    # Illegal ledger transition after HOLDOUT_COMPLETED must fail
    _update_ledger(rep, HoldoutLedgerState.HOLDOUT_COMPLETED)
    with pytest.raises(HoldoutAuthorizationError):
        _update_ledger(rep, HoldoutLedgerState.FROZEN)


def test_task16_audit_reports_exist_and_skill_formulas() -> None:
    audit_dir = TASK16_REPORTS_DIR / "audit"
    assert (audit_dir / "integrity-audit.json").exists()
    assert (audit_dir / "protocol-deviation-report.json").exists()
    assert (audit_dir / "manifest-provenance-audit.json").exists()
    df_rep = pd.read_csv(audit_dir / "reproduction-audit.csv")
    assert set(df_rep["audited_reproduction_status"]).issubset(
        {
            "PREDICTIONS_REPRODUCED",
            "METRICS_REPRODUCED_BOTH_YEARS",
            "PARTIALLY_REPRODUCED",
            "HISTORICAL_REFERENCE_UNAVAILABLE",
            "RECONSTRUCTED_REFERENCE",
            "REPRODUCTION_MISMATCH",
        }
    )
    df_sk = pd.read_csv(audit_dir / "corrected-skill-metrics.csv")
    row = df_sk.loc[df_sk["model_id"] == "reg_t12_flat_140f_mlp"].iloc[0]
    assert row["persistence_mse_skill"] > row["persistence_rmse_relative_reduction"]


def test_portable_bundle_verification_and_tamper_rejection(tmp_path: Path) -> None:
    t_bundle = load_and_verify_bundle(Path("artifacts/production/temperature"), expected_target="temperature")
    p_bundle = load_and_verify_bundle(Path("artifacts/production/precipitation"), expected_target="precipitation")
    assert t_bundle.bundle_manifest["model_id"] == "reg_t12_flat_140f_mlp"
    assert len(p_bundle.components) == 4

    # Copy temperature bundle to tmp and test tampering & path traversal rejection
    cp = tmp_path / "temp_bundle"
    shutil.copytree("artifacts/production/temperature", cp)
    assert verify_production_bundle(cp)["verified"] is True

    # Tamper a file
    (cp / "input-schema.json").write_text('{"tampered": true}', encoding="utf-8")
    with pytest.raises(BundleIntegrityError):
        load_and_verify_bundle(cp, expected_target="temperature")

    # Path traversal in checksums.json on a clean copy
    cp2 = tmp_path / "temp_bundle_2"
    shutil.copytree("artifacts/production/temperature", cp2)
    chk = json.loads((cp2 / "checksums.json").read_text(encoding="utf-8"))
    chk["../escape.txt"] = "0" * 64
    (cp2 / "checksums.json").write_text(json.dumps(chk), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsafe relative path"):
        verify_production_bundle(cp2)


def test_causal_inference_features_without_future_observations() -> None:
    payload = _synthetic_169h_payload()
    df = pd.DataFrame(payload["legacy_observations"]).rename(columns={"timestamp_utc": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    feat_df = build_inference_feature_frame(df[["timestamp", *CANONICAL_LEGACY_RAW_COLUMNS]])
    assert len(feat_df) == 1
    assert pd.Timestamp(feat_df["forecast_origin"].iloc[0]) == pd.Timestamp(payload["forecast_origin_utc"])


def test_serving_single_batch_parity_and_component_fail_closed() -> None:
    cfg = ServingConfig(replay_enabled=False)
    svc = ForecastService(cfg)
    svc.startup()
    payload = _synthetic_169h_payload()
    out1 = svc.predict_from_observations(
        legacy_rows=payload["legacy_observations"],
        regional_timestamps_utc=payload["regional_timestamps_utc"],
        regional_tensor=payload["regional_weather"],
        forecast_origins_utc=[payload["forecast_origin_utc"]],
    )[0]
    assert np.isfinite(out1.temperature_celsius)
    assert 0.0 <= out1.precipitation_probability <= 1.0
    assert abs(out1.precipitation_probability - float(np.mean(list(out1.component_probabilities.values())))) < 1e-12
    assert out1.predicted_rain == (out1.precipitation_probability >= 0.4)

    # Remove one component -> must fail closed, never renormalize!
    svc.precip_models.pop("cls_t15_factorized")
    with pytest.raises(InferenceExecutionError):
        svc.predict_from_observations(
            legacy_rows=payload["legacy_observations"],
            regional_timestamps_utc=payload["regional_timestamps_utc"],
            regional_tensor=payload["regional_weather"],
            forecast_origins_utc=[payload["forecast_origin_utc"]],
        )


def test_fastapi_endpoints_validation_replay_and_metrics() -> None:
    cfg = ServingConfig(replay_enabled=True, max_batch_size=4)
    app = create_app(cfg)
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        r_ready = client.get("/health/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["ready"] is True

        r_mdls = client.get("/api/v1/models")
        assert r_mdls.status_code == 200
        assert r_mdls.json()["temperature"]["model_id"] == "reg_t12_flat_140f_mlp"
        assert len(r_mdls.json()["precipitation"]["ensemble_members"]) == 4

        assert client.get("/api/v1/models/performance").status_code == 200
        assert client.get("/api/v1/metadata").status_code == 200
        assert client.get("/docs").status_code == 200

        # Valid forecast
        payload = _synthetic_169h_payload()
        r_fc = client.post("/api/v1/forecast", json=payload)
        assert r_fc.status_code == 200
        fc_j = r_fc.json()
        assert fc_j["operational_status"] == "retrospective_model"
        assert fc_j["mode"] == "supplied_observations"
        assert fc_j["data_source"]["source_provenance"] == "user_supplied_unverified_source"

        # Duplicate origins rejected
        b_dup = {
            "forecast_origins_utc": [payload["forecast_origin_utc"], payload["forecast_origin_utc"]],
            "location": payload["location"],
            "legacy_observations": payload["legacy_observations"],
            "regional_timestamps_utc": payload["regional_timestamps_utc"],
            "regional_weather": payload["regional_weather"],
        }
        assert client.post("/api/v1/forecast/batch", json=b_dup).status_code == 422

        # Batch forecast with two distinct valid origins (170h total)
        extra_ts = (pd.Timestamp(payload["forecast_origin_utc"]) + pd.Timedelta(hours=1)).isoformat()
        extra_legacy = {**payload["legacy_observations"][-1], "timestamp_utc": extra_ts}
        b_pay = {
            "forecast_origins_utc": [payload["forecast_origin_utc"], extra_ts],
            "location": payload["location"],
            "legacy_observations": [*payload["legacy_observations"], extra_legacy],
            "regional_timestamps_utc": [*payload["regional_timestamps_utc"], extra_ts],
            "regional_weather": [*payload["regional_weather"], payload["regional_weather"][-1]],
        }
        r_batch = client.post("/api/v1/forecast/batch", json=b_pay)
        assert r_batch.status_code == 200
        assert r_batch.json()["count"] == 2
        assert r_batch.json()["forecasts"][0]["data_source"]["latest_observation_utc"] == "2024-06-15T12:00:00+00:00"
        assert r_batch.json()["forecasts"][1]["data_source"]["latest_observation_utc"] == "2024-06-15T13:00:00+00:00"
        assert abs(r_batch.json()["forecasts"][0]["temperature"]["prediction_celsius"] - fc_j["temperature"]["prediction_celsius"]) < 1e-6

        # Oversized batch
        b_over = {**b_pay, "forecast_origins_utc": [payload["forecast_origin_utc"]] * 5}
        assert client.post("/api/v1/forecast/batch", json=b_over).status_code == 413

        # Unsupported region
        bad_reg = {**payload, "location": {"name": "Ankara", "latitude": 39.93, "longitude": 32.85}}
        assert client.post("/api/v1/forecast", json=bad_reg).status_code == 422

        # Sub-hourly / NaT forecast origin rejected
        assert client.post("/api/v1/forecast", json={**payload, "forecast_origin_utc": "2024-06-15T12:30:00Z"}).status_code == 422
        assert client.post("/api/v1/forecast", json={**payload, "forecast_origin_utc": "NaT"}).status_code == 422

        # Missing history (< 169h)
        bad_hist = {**payload, "legacy_observations": payload["legacy_observations"][-50:]}
        assert client.post("/api/v1/forecast", json=bad_hist).status_code == 422

        # Earlier batch origin with internal gap rejected even if second origin has 169h
        gapped_legacy = list(b_pay["legacy_observations"])
        gapped_legacy[5] = {**gapped_legacy[5], "timestamp_utc": "2024-06-01T00:00:00+00:00"}
        assert client.post("/api/v1/forecast/batch", json={**b_pay, "legacy_observations": gapped_legacy}).status_code == 422

        # Permitted 2024 replay vs forbidden 2025/2026 replay
        r_rep = client.post("/api/v1/replay/forecast", json={"forecast_origin_utc": "2024-01-15T12:00:00Z", "include_actuals": True})
        assert r_rep.status_code == 200
        rep_j = r_rep.json()
        assert rep_j["mode"] == "historical_replay"
        assert rep_j["data_source"]["source_provenance"] == "verified_historical_replay"
        assert rep_j["actual_observation"]["actual_temperature_24h_celsius"] is not None

        # End of 2024 replay must NOT read 2025 holdout for actual observations
        r_rep_eoy = client.post("/api/v1/replay/forecast", json={"forecast_origin_utc": "2024-12-31T12:00:00Z", "include_actuals": True})
        assert r_rep_eoy.status_code == 200
        eoy_obs = r_rep_eoy.json()["actual_observation"]
        assert eoy_obs["actual_temperature_24h_celsius"] is None
        assert "2024" in (eoy_obs.get("unavailable_reason") or "")

        assert client.post("/api/v1/replay/forecast", json={"forecast_origin_utc": "2025-01-15T12:00:00Z"}).status_code == 422
        assert client.post("/api/v1/replay/forecast", json={"forecast_origin_utc": "2026-01-01T00:00:00Z"}).status_code == 422

        # Prometheus metrics
        r_met = client.get("/metrics")
        assert r_met.status_code == 200
        assert "earthcast_requests_total" in r_met.text
        assert "earthcast_model_ready" in r_met.text


def test_replay_never_reads_test_24h_parquet(monkeypatch: pytest.MonkeyPatch) -> None:
    import pandas as pd

    from earthcast.serving.replay import HistoricalReplayProvider

    orig_read_parquet = pd.read_parquet

    def _guarded_read_parquet(path, *args, **kwargs):
        if "test_24h" in str(path):
            raise AssertionError(f"Replay attempted to read 2025 holdout file: {path}")
        return orig_read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", _guarded_read_parquet)
    provider = HistoricalReplayProvider()
    obs = provider.get_optional_actual_observation("2024-12-31T12:00:00Z")
    assert obs["actual_temperature_24h_celsius"] is None
    assert obs["unavailable_reason"] == "target_timestamp_exceeds_permitted_2024_boundary"


def test_trusted_bundle_rejects_local_checksum_rewriting(tmp_path: Path) -> None:
    from earthcast.serving.bundles import load_and_verify_bundle
    from earthcast.serving.errors import BundleIntegrityError

    t_dir = tmp_path / "temp"
    shutil.copytree("artifacts/production/temperature", t_dir)
    # Tamper with bundle-manifest.json and even update checksums.json to match locally
    meta_p = t_dir / "bundle-manifest.json"
    meta_p.write_text(meta_p.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    import hashlib
    cs_p = t_dir / "checksums.json"
    cs = json.loads(cs_p.read_text(encoding="utf-8"))
    cs["bundle-manifest.json"] = hashlib.sha256(meta_p.read_bytes()).hexdigest()
    cs_p.write_text(json.dumps(cs, indent=2), encoding="utf-8")

    with pytest.raises(BundleIntegrityError):
        load_and_verify_bundle(t_dir, expected_target="temperature")

