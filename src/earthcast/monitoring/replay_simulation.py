"""Bounded historical 2023/2024 monitoring replay simulation and deterministic synthetic fixture."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from earthcast.monitoring.alerts import evaluate_window_alerts
from earthcast.monitoring.contracts import (
    ComponentOutputRecord,
    MONITORED_INPUT_FEATURES,
    PredictionRecordInput,
    compute_causal_input_fingerprint,
    month_to_season,
)
from earthcast.monitoring.delayed_labels import resolve_delayed_labels
from earthcast.monitoring.drift import evaluate_window_drift
from earthcast.monitoring.performance import compute_window_performance
from earthcast.monitoring.recorder import MonitoringRecorder
from earthcast.serving.contracts import CANONICAL_REGIONAL_CHANNELS
from earthcast.serving.errors import ReplayRangeError
from earthcast.serving.predictor import ForecastService
from earthcast.serving.replay import HistoricalReplayProvider, PERMITTED_REPLAY_END, PERMITTED_REPLAY_START


def _extract_origin_summary(legacy_rows: list[dict[str, Any]]) -> dict[str, float | None]:
    last = legacy_rows[-1]
    return {
        feat: (float(last[feat]) if last.get(feat) is not None else None)
        for feat in MONITORED_INPUT_FEATURES
    }


def _evaluate_and_store_window(
    conn: sqlite3.Connection,
    *,
    run_id: str | None,
    window_hours: int,
    window_start_utc: str,
    window_end_utc: str,
    execution_mode: str,
    baseline_scope: str,
    baselines: dict[str, Any],
) -> dict[str, Any]:
    pred_rows = conn.execute(
        """
        SELECT * FROM prediction_records
        WHERE (? IS NULL OR run_id = ?)
          AND execution_mode = ?
          AND forecast_origin_utc >= ?
          AND forecast_origin_utc <= ?
        ORDER BY forecast_origin_utc ASC
        """,
        (run_id, run_id, execution_mode, window_start_utc, window_end_utc),
    ).fetchall()

    eval_rows = conn.execute(
        """
        SELECT p.*, o.actual_temp_c, o.actual_precip_sum_mm, o.actual_rain
        FROM prediction_records p
        JOIN observation_outcomes o ON o.prediction_id = p.id
        WHERE (? IS NULL OR p.run_id = ?)
          AND p.execution_mode = ?
          AND p.forecast_origin_utc >= ?
          AND p.forecast_origin_utc <= ?
          AND p.label_status = 'EVALUATED'
        ORDER BY p.forecast_origin_utc ASC
        """,
        (run_id, run_id, execution_mode, window_start_utc, window_end_utc),
    ).fetchall()

    pending_n = sum(1 for r in pred_rows if r["label_status"] == "PENDING")
    unavail_n = sum(1 for r in pred_rows if r["label_status"] == "LABEL_UNAVAILABLE")
    now_iso = datetime.now(timezone.utc).isoformat()

    with conn:
        cur = conn.execute(
            """
            INSERT INTO monitoring_windows(
                run_id, window_hours, window_start_utc, window_end_utc, execution_mode,
                baseline_scope, prediction_count, evaluated_count, pending_count, unavailable_count, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                int(window_hours),
                window_start_utc,
                window_end_utc,
                execution_mode,
                baseline_scope,
                len(pred_rows),
                len(eval_rows),
                pending_n,
                unavail_n,
                now_iso,
            ),
        )
        window_id = int(cur.lastrowid)

    drift_res = evaluate_window_drift(
        conn,
        window_id=window_id,
        prediction_rows=pred_rows,
        baselines=baselines,
        baseline_scope=baseline_scope,
    )
    perf_res = compute_window_performance(
        conn,
        window_id=window_id,
        evaluated_rows=eval_rows,
    )
    alert_events = evaluate_window_alerts(
        conn,
        window_id=window_id,
        run_id=run_id,
        execution_mode=execution_mode,
        drift_results=drift_res,
        perf_result=perf_res,
    )
    return {
        "window_id": window_id,
        "prediction_count": len(pred_rows),
        "evaluated_count": len(eval_rows),
        "pending_count": pending_n,
        "unavailable_count": unavail_n,
        "drift_summary": drift_res,
        "performance": perf_res,
        "alert_events": alert_events,
    }


def run_historical_monitoring_replay(
    *,
    service: ForecastService,
    replay_provider: HistoricalReplayProvider,
    recorder: MonitoringRecorder,
    baselines: dict[str, Any],
    end_origin_utc: str = "2024-01-31T18:00:00Z",
    window_hours: int = 720,
    step_hours: int = 6,
    simulated_clock_offset_hours: int = 12,
    baseline_scope: str | None = None,
) -> dict[str, Any]:
    """
    Run a bounded historical monitoring replay strictly within 2023/2024.
    Simulated clock s = end_origin + simulated_clock_offset_hours (default +12h so recent 12h remain PENDING).
    """
    if window_hours not in (24, 168, 720):
        raise ValueError("window_hours must be one of 24, 168, 720.")
    if step_hours < 1 or step_hours > 24:
        raise ValueError("step_hours must be between 1 and 24.")

    t0 = time.perf_counter()
    end_ts = pd.Timestamp(end_origin_utc)
    end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")
    start_ts = end_ts - pd.Timedelta(hours=window_hours - step_hours)
    if start_ts < PERMITTED_REPLAY_START or end_ts > PERMITTED_REPLAY_END:
        raise ReplayRangeError(
            f"Monitoring replay range [{start_ts.isoformat()} .. {end_ts.isoformat()}] "
            "must stay strictly within permitted 2023-2024 bounds."
        )

    sim_clock = end_ts + pd.Timedelta(hours=simulated_clock_offset_hours)
    scope = baseline_scope or month_to_season(int(end_ts.month))
    run_id = f"replay-{uuid.uuid4().hex[:12]}"
    origins = pd.date_range(start=start_ts, end=end_ts, freq=f"{step_hours}h", tz="UTC")

    records: list[PredictionRecordInput] = []
    for org in origins:
        org_iso = org.isoformat()
        inp = replay_provider.get_causal_inputs(org_iso)
        outs = service.predict_from_observations(
            legacy_rows=inp["legacy_rows"],
            regional_timestamps_utc=inp["regional_timestamps_utc"],
            regional_tensor=inp["regional_tensor"],
            forecast_origins_utc=[org_iso],
            mode="historical_replay",
        )
        out = outs[0]
        assert service.temperature_bundle is not None and service.precipitation_bundle is not None
        reg_center = [float(v) for v in np.asarray(inp["regional_tensor"])[-1, :, 4, 4]]
        fp = compute_causal_input_fingerprint(
            forecast_origin_utc=org_iso,
            legacy_rows=inp["legacy_rows"],
            regional_timestamps_utc=inp["regional_timestamps_utc"],
            regional_center_summary=reg_center,
            channel_order=CANONICAL_REGIONAL_CHANNELS,
            preprocessing_sha256=service.temperature_bundle.checksums_sha256,
        )
        weights = dict(service.precipitation_bundle.bundle_manifest.get("ensemble_weights") or {})
        comps = [
            ComponentOutputRecord(
                component_model_id=str(cid),
                weight=float(weights.get(cid, 0.25)),
                probability=float(prob),
                infer_ms=float(out.component_latencies_ms[cid]) if cid in out.component_latencies_ms else None,
            )
            for cid, prob in out.component_probabilities.items()
        ]
        records.append(
            PredictionRecordInput(
                request_id=f"{run_id}-{len(records)}",
                run_id=run_id,
                model_release=service.config.model_release,
                temp_model_id=str(service.temperature_bundle.bundle_manifest["model_id"]),
                precip_model_id=str(service.precipitation_bundle.bundle_manifest["model_id"]),
                forecast_origin_utc=out.forecast_origin_utc,
                target_valid_at_utc=out.temperature_valid_at_utc,
                execution_mode="monitoring_replay",
                source_provenance="verified_historical_replay",
                input_fingerprint=fp,
                temp_pred_c=out.temperature_celsius,
                rain_prob=out.precipitation_probability,
                rain_decision=out.predicted_rain,
                threshold=out.precipitation_threshold,
                feature_prep_ms=out.feature_prep_ms,
                temp_infer_ms=out.temperature_latency_ms,
                precip_infer_ms=out.precipitation_latency_ms,
                total_request_ms=out.feature_prep_ms + out.temperature_latency_ms + out.precipitation_latency_ms,
                input_summary=_extract_origin_summary(inp["legacy_rows"]),
                components=comps,
                created_at_utc=org_iso,
            )
        )

    recorder.record_predictions_batch(records)
    label_counts = resolve_delayed_labels(
        recorder.connection,
        simulated_clock_utc=sim_clock.isoformat(),
        replay_provider=replay_provider,
        run_id=run_id,
    )
    win_res = _evaluate_and_store_window(
        recorder.connection,
        run_id=run_id,
        window_hours=window_hours,
        window_start_utc=start_ts.isoformat(),
        window_end_utc=end_ts.isoformat(),
        execution_mode="monitoring_replay",
        baseline_scope=scope,
        baselines=baselines,
    )
    dur_ms = (time.perf_counter() - t0) * 1000.0
    now_iso = datetime.now(timezone.utc).isoformat()
    summary = {
        "run_id": run_id,
        "scenario_type": "historical_2023_2024_replay",
        "start_origin_utc": start_ts.isoformat(),
        "end_origin_utc": end_ts.isoformat(),
        "step_hours": step_hours,
        "window_hours": window_hours,
        "baseline_scope": scope,
        "simulated_clock_utc": sim_clock.isoformat(),
        "total_predictions": len(records),
        "label_counts": label_counts,
        "window_id": win_res["window_id"],
        "performance": win_res["performance"],
        "alert_events": win_res["alert_events"],
        "duration_ms": round(dur_ms, 2),
    }

    with recorder.connection:
        recorder.connection.execute(
            """
            INSERT INTO replay_runs(
                run_id, scenario_type, start_origin_utc, end_origin_utc, step_hours,
                window_hours, simulated_clock_utc, total_predictions, evaluated_count,
                pending_count, unavailable_count, duration_ms, status, summary_json, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'COMPLETED', ?, ?)
            """,
            (
                run_id,
                "historical_2023_2024_replay",
                start_ts.isoformat(),
                end_ts.isoformat(),
                step_hours,
                window_hours,
                sim_clock.isoformat(),
                len(records),
                label_counts["evaluated"],
                label_counts["pending"],
                label_counts["unavailable"],
                round(dur_ms, 2),
                json.dumps(summary),
                now_iso,
            ),
        )
    return summary


def run_synthetic_monitoring_scenario(
    *,
    recorder: MonitoringRecorder,
    baselines: dict[str, Any],
    n_samples: int = 36,
) -> dict[str, Any]:
    """
    Deterministic synthetic monitoring test fixture (never touches real 2025 data):
    - +8.0 C temperature input shift (triggers PSI drift alert)
    - 10% missing cloud_cover (triggers missingness alert)
    - +3.5 C prediction error (triggers temp RMSE alert)
    - Single-class rain=0 (verifies rain_ap=None, rain_roc_auc=None with explicit reason)
    """
    run_id = f"synthetic-{uuid.uuid4().hex[:10]}"
    base_ts = pd.Timestamp("2024-06-01T00:00:00Z")
    rng = np.random.default_rng(42)

    recs: list[PredictionRecordInput] = []
    for i in range(n_samples):
        org = base_ts + pd.Timedelta(hours=i)
        valid = org + pd.Timedelta(hours=24)
        temp_val = 28.0 + float(rng.normal(0.0, 1.0))  # shifted vs global mean ~18.7 C
        cloud_val: float | None = None if (i % 10 == 0) else 25.0
        recs.append(
            PredictionRecordInput(
                request_id=f"{run_id}-{i}",
                run_id=run_id,
                model_release="earthcast-v1.0.0",
                temp_model_id="reg_t12_flat_140f_mlp",
                precip_model_id="cls_st_equal_probability_ensemble",
                forecast_origin_utc=org.isoformat(),
                target_valid_at_utc=valid.isoformat(),
                execution_mode="synthetic_monitoring",
                source_provenance="synthetic_monitoring_fixture",
                input_fingerprint=f"syn-{i}",
                temp_pred_c=temp_val + 3.5,
                rain_prob=0.1,
                rain_decision=False,
                threshold=0.4,
                feature_prep_ms=1.0,
                temp_infer_ms=2.0,
                precip_infer_ms=10.0,
                total_request_ms=13.0,
                input_summary={
                    "temperature_2m": temp_val,
                    "dew_point_2m": 12.0,
                    "relative_humidity_2m": 50.0,
                    "precipitation": 0.0,
                    "surface_pressure": 995.0,
                    "pressure_msl": 1012.0,
                    "wind_speed_10m": 3.0,
                    "cloud_cover": cloud_val,
                    "shortwave_radiation": 300.0,
                },
                created_at_utc=org.isoformat(),
            )
        )

    pred_ids = recorder.record_predictions_batch(recs)
    now_iso = datetime.now(timezone.utc).isoformat()
    sim_clock = (base_ts + pd.Timedelta(hours=n_samples + 24)).isoformat()
    with recorder.connection:
        for i, pid in enumerate(pred_ids):
            actual_t = recs[i].temp_pred_c - 3.5
            recorder.connection.execute("UPDATE prediction_records SET label_status = 'EVALUATED' WHERE id = ?", (pid,))
            recorder.connection.execute(
                """
                INSERT INTO observation_outcomes(
                    prediction_id, actual_temp_c, actual_precip_sum_mm, actual_rain,
                    observation_source, label_status, unavailable_reason, simulated_clock_utc, resolved_at_utc
                ) VALUES (?, ?, 0.0, 0, 'synthetic_monitoring_fixture', 'EVALUATED', NULL, ?, ?)
                """,
                (pid, float(actual_t), sim_clock, now_iso),
            )

    win_res = _evaluate_and_store_window(
        recorder.connection,
        run_id=run_id,
        window_hours=n_samples,
        window_start_utc=base_ts.isoformat(),
        window_end_utc=(base_ts + pd.Timedelta(hours=n_samples - 1)).isoformat(),
        execution_mode="synthetic_monitoring",
        baseline_scope="global",
        baselines=baselines,
    )
    return {"run_id": run_id, **win_res}
