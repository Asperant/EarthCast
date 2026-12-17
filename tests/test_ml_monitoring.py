"""Tests for Task 18 persistent ML monitoring, baselines, delayed labels, drift, alerts, and API routes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from earthcast.api.app import create_app
from earthcast.monitoring.baselines import (
    _feature_stats_and_bins,
    build_training_baselines,
    load_training_baselines,
    verify_training_baselines,
)
from earthcast.monitoring.contracts import (
    ComponentOutputRecord,
    PredictionRecordInput,
    compute_causal_input_fingerprint,
)
from earthcast.monitoring.delayed_labels import resolve_delayed_labels
from earthcast.monitoring.drift import compute_psi, evaluate_window_drift
from earthcast.monitoring.performance import compute_window_performance
from earthcast.monitoring.recorder import MonitoringRecorder
from earthcast.monitoring.replay_simulation import (
    run_historical_monitoring_replay,
    run_synthetic_monitoring_scenario,
)
from earthcast.monitoring.reporting import get_monitoring_summary, list_alerts
from earthcast.serving.config import ServingConfig
from earthcast.serving.predictor import ForecastService
from earthcast.serving.replay import HistoricalReplayProvider


def test_training_baselines_2015_2022_and_synthetic_monitoring(tmp_path: Path) -> None:
    base_path = Path("artifacts/monitoring/training_baselines_v1.json")
    if not base_path.exists():
        baselines = build_training_baselines(output_path=base_path)
    else:
        baselines = load_training_baselines(base_path)

    verify_training_baselines(baselines)
    assert baselines["training_period"] == "2015-01-01T00:00:00Z..2022-12-31T23:00:00Z"
    assert baselines["prediction_baseline_source"] == "frozen_production_model_inference"
    assert baselines["diurnal_hours_covered"] == [0, 6, 12, 18]
    assert baselines["zero_2025_access"] is True
    for scope in ("global", "DJF", "MAM", "JJA", "SON"):
        assert scope in baselines["scopes"]
        assert "temperature_2m" in baselines["scopes"][scope]["features"]
        assert "pred_temp_c" in baselines["scopes"][scope]["features"]
        assert "target_temp_24h_c" in baselines["scopes"][scope]["target_distributions"]

    # Constant feature & inconsistent histogram dimension checks
    const_stats = _feature_stats_and_bins(np.full(50, 7.5))
    assert const_stats["is_constant"] is True
    assert len(const_stats["bin_edges"]) == 2
    assert len(const_stats["bin_probs"]) == 1
    with pytest.raises(ValueError):
        compute_psi(np.array([1.0, 2.0, 3.0]), [0.0, 1.0, 2.0], [0.5])  # inconsistent dims must fail, not uniform-fill

    db_path = tmp_path / "mon.sqlite3"
    rec = MonitoringRecorder(db_path, max_rows=500)
    try:
        syn = run_synthetic_monitoring_scenario(recorder=rec, baselines=baselines, n_samples=36)
        assert syn["evaluated_count"] == 36
        assert syn["performance"]["rain_ap"] is None
        assert syn["performance"]["rain_roc_auc"] is None
        assert "single_class" in syn["performance"]["undefined_reasons"]["rain_ap"]
        assert abs(syn["performance"]["temp_rmse"] - 3.5) < 1e-5

        alerts = list_alerts(rec.connection, status="ACTIVE")["items"]
        keys = {a["alert_key"] for a in alerts}
        assert "drift.psi.temperature_2m" in keys
        assert "quality.missing.cloud_cover" in keys
        assert "performance.temp_rmse" in keys

        # Deduplication check: running again increments occurrence_count rather than duplicating ACTIVE rows
        run_synthetic_monitoring_scenario(recorder=rec, baselines=baselines, n_samples=36)
        alerts2 = list_alerts(rec.connection, status="ACTIVE")["items"]
        psi_alerts = [a for a in alerts2 if a["alert_key"] == "drift.psi.temperature_2m"]
        assert len(psi_alerts) == 1
        assert psi_alerts[0]["occurrence_count"] == 2
    finally:
        rec.close()


def test_input_fingerprint_insufficient_support_and_source_isolation(tmp_path: Path) -> None:
    baselines = load_training_baselines(Path("artifacts/monitoring/training_baselines_v1.json"))
    rows_a = [{"timestamp_utc": "2024-01-15T12:00:00+00:00", "temperature_2m": 15.0}]
    rows_b = [{"timestamp_utc": "2024-01-15T12:00:00+00:00", "temperature_2m": 16.0}]
    tensor_a = np.zeros((12, 11, 9, 9), dtype=np.float32)
    tensor_non_center = tensor_a.copy()
    tensor_non_center[0, 0, 0, 0] = 3.25  # non-center grid cell modified
    fp1 = compute_causal_input_fingerprint(
        forecast_origin_utc="2024-01-15T12:00:00+00:00",
        legacy_rows=rows_a,
        regional_timestamps_utc=["2024-01-15T12:00:00+00:00"],
        regional_tensor=tensor_a,
        channel_order=("temperature_2m",),
        preprocessing_sha256="prep1",
    )
    fp2 = compute_causal_input_fingerprint(
        forecast_origin_utc="2024-01-15T12:00:00+00:00",
        legacy_rows=rows_a,
        regional_timestamps_utc=["2024-01-15T12:00:00+00:00"],
        regional_tensor=tensor_a,
        channel_order=("temperature_2m",),
        preprocessing_sha256="prep1",
    )
    fp3 = compute_causal_input_fingerprint(
        forecast_origin_utc="2024-01-15T12:00:00+00:00",
        legacy_rows=rows_b,
        regional_timestamps_utc=["2024-01-15T12:00:00+00:00"],
        regional_tensor=tensor_a,
        channel_order=("temperature_2m",),
        preprocessing_sha256="prep1",
    )
    fp_non_center = compute_causal_input_fingerprint(
        forecast_origin_utc="2024-01-15T12:00:00+00:00",
        legacy_rows=rows_a,
        regional_timestamps_utc=["2024-01-15T12:00:00+00:00"],
        regional_tensor=tensor_non_center,
        channel_order=("temperature_2m",),
        preprocessing_sha256="prep1",
    )
    assert len(fp1) == 64
    assert fp1 == fp2
    assert fp1 != fp3
    assert fp1 != fp_non_center

    db_path = tmp_path / "iso.sqlite3"
    rec = MonitoringRecorder(db_path)
    prov = HistoricalReplayProvider()
    try:
        # 1) User-supplied unverified record must NEVER receive historical ERA5 labels
        rec.record_prediction(
            PredictionRecordInput(
                request_id="req-sup-1",
                model_release="earthcast-v1.0.0",
                temp_model_id="reg_t12_flat_140f_mlp",
                precip_model_id="cls_st_equal_probability_ensemble",
                forecast_origin_utc="2024-01-15T12:00:00+00:00",
                target_valid_at_utc="2024-01-16T12:00:00+00:00",
                execution_mode="supplied_observations",
                source_provenance="user_supplied_unverified_source",
                input_fingerprint=fp1,
                temp_pred_c=99.0,
                rain_prob=0.9,
                rain_decision=True,
                threshold=0.4,
                feature_prep_ms=1.0,
                temp_infer_ms=1.0,
                precip_infer_ms=1.0,
                total_request_ms=3.0,
                input_summary={"temperature_2m": 55.0},
            )
        )
        # 2) Duplicate historical_replay records with identical (origin, release, fingerprint)
        for req_i in ("dup-1", "dup-2"):
            rec.record_prediction(
                PredictionRecordInput(
                    request_id=req_i,
                    model_release="earthcast-v1.0.0",
                    temp_model_id="reg_t12_flat_140f_mlp",
                    precip_model_id="cls_st_equal_probability_ensemble",
                    forecast_origin_utc="2024-01-15T12:00:00+00:00",
                    target_valid_at_utc="2024-01-16T12:00:00+00:00",
                    execution_mode="historical_replay",
                    source_provenance="verified_historical_replay",
                    input_fingerprint=fp2,
                    temp_pred_c=15.0,
                    rain_prob=0.2,
                    rain_decision=False,
                    threshold=0.4,
                    feature_prep_ms=1.0,
                    temp_infer_ms=1.0,
                    precip_infer_ms=1.0,
                    total_request_ms=3.0,
                    input_summary={"temperature_2m": 15.0},
                )
            )

        counts = resolve_delayed_labels(rec.connection, simulated_clock_utc="2024-01-20T00:00:00Z", replay_provider=prov)
        assert counts["unavailable"] == 1
        assert counts["evaluated"] == 2
        # Idempotent second pass
        counts_idem = resolve_delayed_labels(rec.connection, simulated_clock_utc="2024-01-20T00:00:00Z", replay_provider=prov)
        assert counts_idem == {"evaluated": 0, "pending": 0, "unavailable": 0, "invalid": 0}

        # Deduplication prevents duplicate replay requests from inflating evaluated_count in performance_results
        with rec.connection:
            cur = rec.connection.execute(
                "INSERT INTO monitoring_windows(run_id, window_hours, window_start_utc, window_end_utc, execution_mode, baseline_scope, prediction_count, evaluated_count, pending_count, unavailable_count, created_at_utc) "
                "VALUES (NULL, 24, '2024-01-15T00:00:00Z', '2024-01-16T00:00:00Z', 'historical_replay', 'global', 2, 2, 0, 0, '2024-01-20T00:00:00Z')"
            )
            wid = int(cur.lastrowid)
        eval_rows = rec.connection.execute(
            "SELECT p.*, o.actual_temp_c, o.actual_precip_sum_mm, o.actual_rain "
            "FROM prediction_records p JOIN observation_outcomes o ON o.prediction_id = p.id "
            "WHERE p.execution_mode = 'historical_replay' AND p.label_status = 'EVALUATED'"
        ).fetchall()
        perf = compute_window_performance(rec.connection, window_id=wid, evaluated_rows=eval_rows)
        assert perf["evaluated_count"] == 1  # deduplicated from 2 identical requests

        # Drift with only 2 observations must return INSUFFICIENT_DATA on populated features and never trigger PSI drift alert
        pred_rows = rec.connection.execute("SELECT * FROM prediction_records WHERE execution_mode = 'historical_replay'").fetchall()
        drift_res = evaluate_window_drift(rec.connection, window_id=wid, prediction_rows=pred_rows, baselines=baselines)
        by_feat = {d["feature_name"]: d for d in drift_res}
        assert by_feat["temperature_2m"]["status"] == "INSUFFICIENT_DATA"
        assert by_feat["pred_temp_c"]["status"] == "INSUFFICIENT_DATA"
        assert by_feat["pred_rain_prob"]["status"] == "INSUFFICIENT_DATA"
        from earthcast.monitoring.alerts import evaluate_window_alerts
        events = evaluate_window_alerts(rec.connection, window_id=wid, run_id=None, execution_mode="historical_replay", drift_results=drift_res, perf_result=perf)
        assert not any(e["alert_key"].startswith("drift.psi.") for e in events)

        summary = get_monitoring_summary(rec.connection, db_path=db_path, baselines_id=baselines["baseline_id"])
        assert summary["total_predictions"] == 3
        assert summary["unique_forecast_origins"] == 1
        assert summary["unique_evaluated_origins"] == 1
    finally:
        rec.close()


def test_delayed_labels_and_historical_monitoring_replay(tmp_path: Path) -> None:
    baselines = load_training_baselines(Path("artifacts/monitoring/training_baselines_v1.json"))
    db_path = tmp_path / "replay_mon.sqlite3"
    cfg = ServingConfig(replay_enabled=True, monitoring_db_path=db_path)
    svc = ForecastService(cfg)
    svc.startup()
    rec = MonitoringRecorder(db_path)
    prov = HistoricalReplayProvider(cfg.replay_data_root)
    try:
        res = run_historical_monitoring_replay(
            service=svc,
            replay_provider=prov,
            recorder=rec,
            baselines=baselines,
            end_origin_utc="2024-01-15T18:00:00Z",
            window_hours=24,
            step_hours=6,
            simulated_clock_offset_hours=12,
        )
        assert res["total_predictions"] == 4
        assert res["label_counts"]["evaluated"] >= 2
        assert res["label_counts"]["pending"] >= 1

        counts2 = resolve_delayed_labels(
            rec.connection,
            simulated_clock_utc="2024-01-16T18:00:00Z",
            replay_provider=prov,
            run_id=res["run_id"],
        )
        assert counts2["pending"] == 0
        assert counts2["evaluated"] >= 1

        # End-of-2024 prediction must resolve to LABEL_UNAVAILABLE (never 2025)
        rec.record_prediction(
            PredictionRecordInput(
                request_id="eoy-test",
                model_release="earthcast-v1.0.0",
                temp_model_id="reg_t12_flat_140f_mlp",
                precip_model_id="cls_st_equal_probability_ensemble",
                forecast_origin_utc="2024-12-31T12:00:00+00:00",
                target_valid_at_utc="2025-01-01T12:00:00+00:00",
                execution_mode="historical_replay",
                source_provenance="verified_historical_replay",
                input_fingerprint="e" * 64,
                temp_pred_c=15.0,
                rain_prob=0.2,
                rain_decision=False,
                threshold=0.4,
                feature_prep_ms=1.0,
                temp_infer_ms=1.0,
                precip_infer_ms=1.0,
                total_request_ms=3.0,
                input_summary={"temperature_2m": 15.0},
                components=[ComponentOutputRecord("cls_t15_cnngru", 0.25, 0.2, 0.5)],
            )
        )
        counts3 = resolve_delayed_labels(
            rec.connection,
            simulated_clock_utc="2025-01-02T00:00:00Z",
            replay_provider=prov,
        )
        assert counts3["unavailable"] >= 1
    finally:
        rec.close()
        svc.shutdown()


def test_task18_monitoring_research_regional_api_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "api_mon.sqlite3"
    cfg = ServingConfig(
        replay_enabled=True,
        monitoring_enabled=True,
        monitoring_db_path=db_path,
        monitoring_baselines_path=Path("artifacts/monitoring/training_baselines_v1.json"),
    )
    app = create_app(cfg)
    with TestClient(app) as client:
        r_rep = client.post("/api/v1/replay/forecast", json={"forecast_origin_utc": "2024-03-15T12:00:00Z", "include_actuals": True})
        assert r_rep.status_code == 200
        assert r_rep.json()["monitoring_status"] == "recorded"

        r_bad = client.post("/api/v1/replay/forecast", json={"forecast_origin_utc": "2025-03-15T12:00:00Z"})
        assert r_bad.status_code == 422

        r_sum = client.get("/api/v1/monitoring/summary")
        assert r_sum.status_code == 200
        assert r_sum.json()["total_predictions"] == 1
        assert r_sum.json()["unique_forecast_origins"] == 1

        r_preds = client.get("/api/v1/monitoring/predictions")
        assert r_preds.status_code == 200
        assert r_preds.json()["total"] == 1

        r_mrep = client.post(
            "/api/v1/monitoring/replay",
            json={"end_origin_utc": "2024-02-10T12:00:00Z", "window_hours": 24, "step_hours": 6},
        )
        assert r_mrep.status_code == 200
        run_id = r_mrep.json()["run_id"]
        assert client.get(f"/api/v1/monitoring/replay/{run_id}").status_code == 200
        assert client.get("/api/v1/monitoring/drift").status_code == 200
        assert client.get("/api/v1/monitoring/performance").status_code == 200
        assert client.get("/api/v1/monitoring/alerts").status_code == 200
        assert client.get("/api/v1/monitoring/system").status_code == 200

        r_res_sum = client.get("/api/v1/research/summary")
        assert r_res_sum.status_code == 200
        assert r_res_sum.json()["dataset"]["dev_origins_2023"] == 8736
        assert client.get("/api/v1/research/benchmark").status_code == 200
        r_figs = client.get("/api/v1/research/figures")
        assert r_figs.status_code == 200
        assert r_figs.json()["count"] > 0
        first_fig_url = r_figs.json()["items"][0]["url"]
        assert client.get(first_fig_url).status_code == 200
        assert client.get("/api/v1/research/figures/..__..__pyproject.toml").status_code == 404

        r_ch = client.get("/api/v1/regional/channels")
        assert r_ch.status_code == 200
        assert r_ch.json()["grid_shape"] == [9, 9]
        r_snap = client.get("/api/v1/regional/snapshot", params={"timestamp_utc": "2024-03-15T12:00:00Z", "channel": "wind_direction_deg"})
        assert r_snap.status_code == 200
        assert len(r_snap.json()["grid"]) == 9
        r_hist = client.get("/api/v1/regional/history", params={"end_timestamp_utc": "2024-03-15T12:00:00Z", "channel": "temperature_2m", "hours": 6})
        assert r_hist.status_code == 200
        assert len(r_hist.json()["frames"]) == 6
        assert client.get("/api/v1/regional/snapshot", params={"timestamp_utc": "2025-01-15T12:00:00Z"}).status_code == 422
