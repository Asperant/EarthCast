"""Prediction and model-release persistence recorder for EarthCast ML monitoring."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from earthcast.monitoring.contracts import (
    EXECUTION_MODES,
    PredictionRecordInput,
)
from earthcast.monitoring.storage import enforce_retention, init_monitoring_db


class MonitoringRecorder:
    """Persists validated forecast predictions and component outputs into SQLite."""

    def __init__(self, db_path: Path, *, max_rows: int = 50000) -> None:
        self.db_path = db_path
        self.max_rows = max_rows
        self._conn: sqlite3.Connection = init_monitoring_db(db_path)

    def close(self) -> None:
        self._conn.close()

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def register_model_release(
        self,
        *,
        model_release: str,
        temp_model_id: str,
        precip_model_id: str,
        frozen_manifest_sha256: str,
        temp_bundle_sha256: str,
        precip_bundle_sha256: str,
        threshold: float,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO model_release_records(
                    model_release, temp_model_id, precip_model_id,
                    frozen_manifest_sha256, temp_bundle_sha256, precip_bundle_sha256,
                    threshold, registered_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_release) DO UPDATE SET
                    temp_model_id=excluded.temp_model_id,
                    precip_model_id=excluded.precip_model_id,
                    frozen_manifest_sha256=excluded.frozen_manifest_sha256,
                    temp_bundle_sha256=excluded.temp_bundle_sha256,
                    precip_bundle_sha256=excluded.precip_bundle_sha256,
                    threshold=excluded.threshold,
                    registered_at_utc=excluded.registered_at_utc
                """,
                (
                    model_release,
                    temp_model_id,
                    precip_model_id,
                    frozen_manifest_sha256,
                    temp_bundle_sha256,
                    precip_bundle_sha256,
                    float(threshold),
                    now_iso,
                ),
            )

    def record_prediction(self, rec: PredictionRecordInput) -> int:
        if rec.execution_mode not in EXECUTION_MODES:
            raise ValueError(f"Unsupported execution_mode: {rec.execution_mode!r}")
        created_at = rec.created_at_utc or datetime.now(timezone.utc).isoformat()
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO prediction_records(
                    request_id, run_id, model_release, temp_model_id, precip_model_id,
                    forecast_origin_utc, target_valid_at_utc, execution_mode,
                    source_provenance, input_fingerprint, temp_pred_c, rain_prob,
                    rain_decision, threshold, feature_prep_ms, temp_infer_ms,
                    precip_infer_ms, total_request_ms, input_summary_json,
                    label_status, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                """,
                (
                    rec.request_id,
                    rec.run_id,
                    rec.model_release,
                    rec.temp_model_id,
                    rec.precip_model_id,
                    rec.forecast_origin_utc,
                    rec.target_valid_at_utc,
                    rec.execution_mode,
                    rec.source_provenance,
                    rec.input_fingerprint,
                    float(rec.temp_pred_c),
                    float(rec.rain_prob),
                    1 if rec.rain_decision else 0,
                    float(rec.threshold),
                    rec.feature_prep_ms,
                    rec.temp_infer_ms,
                    rec.precip_infer_ms,
                    rec.total_request_ms,
                    json.dumps(rec.input_summary, sort_keys=True),
                    created_at,
                ),
            )
            pred_id = int(cur.lastrowid)
            for comp in rec.components:
                self._conn.execute(
                    """
                    INSERT INTO prediction_component_outputs(
                        prediction_id, component_model_id, weight, probability, infer_ms
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (pred_id, comp.component_model_id, float(comp.weight), float(comp.probability), comp.infer_ms),
                )
        enforce_retention(self._conn, max_rows=self.max_rows)
        return pred_id

    def record_predictions_batch(self, recs: list[PredictionRecordInput]) -> list[int]:
        ids: list[int] = []
        created_fallback = datetime.now(timezone.utc).isoformat()
        with self._conn:
            for rec in recs:
                if rec.execution_mode not in EXECUTION_MODES:
                    raise ValueError(f"Unsupported execution_mode: {rec.execution_mode!r}")
                created_at = rec.created_at_utc or created_fallback
                cur = self._conn.execute(
                    """
                    INSERT INTO prediction_records(
                        request_id, run_id, model_release, temp_model_id, precip_model_id,
                        forecast_origin_utc, target_valid_at_utc, execution_mode,
                        source_provenance, input_fingerprint, temp_pred_c, rain_prob,
                        rain_decision, threshold, feature_prep_ms, temp_infer_ms,
                        precip_infer_ms, total_request_ms, input_summary_json,
                        label_status, created_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                    """,
                    (
                        rec.request_id,
                        rec.run_id,
                        rec.model_release,
                        rec.temp_model_id,
                        rec.precip_model_id,
                        rec.forecast_origin_utc,
                        rec.target_valid_at_utc,
                        rec.execution_mode,
                        rec.source_provenance,
                        rec.input_fingerprint,
                        float(rec.temp_pred_c),
                        float(rec.rain_prob),
                        1 if rec.rain_decision else 0,
                        float(rec.threshold),
                        rec.feature_prep_ms,
                        rec.temp_infer_ms,
                        rec.precip_infer_ms,
                        rec.total_request_ms,
                        json.dumps(rec.input_summary, sort_keys=True),
                        created_at,
                    ),
                )
                pred_id = int(cur.lastrowid)
                ids.append(pred_id)
                for comp in rec.components:
                    self._conn.execute(
                        """
                        INSERT INTO prediction_component_outputs(
                            prediction_id, component_model_id, weight, probability, infer_ms
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (pred_id, comp.component_model_id, float(comp.weight), float(comp.probability), comp.infer_ms),
                    )
        enforce_retention(self._conn, max_rows=self.max_rows)
        return ids
