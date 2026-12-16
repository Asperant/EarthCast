"""SQLite persistent storage for EarthCast ML monitoring."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from earthcast.monitoring.contracts import SCHEMA_VERSION

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY,
    applied_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_release_records (
    model_release TEXT PRIMARY KEY,
    temp_model_id TEXT NOT NULL,
    precip_model_id TEXT NOT NULL,
    frozen_manifest_sha256 TEXT NOT NULL,
    temp_bundle_sha256 TEXT NOT NULL,
    precip_bundle_sha256 TEXT NOT NULL,
    threshold REAL NOT NULL,
    registered_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS prediction_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    run_id TEXT,
    model_release TEXT NOT NULL,
    temp_model_id TEXT NOT NULL,
    precip_model_id TEXT NOT NULL,
    forecast_origin_utc TEXT NOT NULL,
    target_valid_at_utc TEXT NOT NULL,
    execution_mode TEXT NOT NULL,
    source_provenance TEXT NOT NULL,
    input_fingerprint TEXT NOT NULL,
    temp_pred_c REAL NOT NULL,
    rain_prob REAL NOT NULL,
    rain_decision INTEGER NOT NULL,
    threshold REAL NOT NULL,
    feature_prep_ms REAL,
    temp_infer_ms REAL,
    precip_infer_ms REAL,
    total_request_ms REAL,
    input_summary_json TEXT NOT NULL,
    label_status TEXT NOT NULL DEFAULT 'PENDING',
    created_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pred_origin ON prediction_records(forecast_origin_utc);
CREATE INDEX IF NOT EXISTS idx_pred_valid ON prediction_records(target_valid_at_utc);
CREATE INDEX IF NOT EXISTS idx_pred_mode ON prediction_records(execution_mode);
CREATE INDEX IF NOT EXISTS idx_pred_label ON prediction_records(label_status);
CREATE INDEX IF NOT EXISTS idx_pred_created ON prediction_records(created_at_utc);
CREATE INDEX IF NOT EXISTS idx_pred_run ON prediction_records(run_id);

CREATE TABLE IF NOT EXISTS prediction_component_outputs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER NOT NULL,
    component_model_id TEXT NOT NULL,
    weight REAL NOT NULL,
    probability REAL NOT NULL,
    infer_ms REAL,
    FOREIGN KEY (prediction_id) REFERENCES prediction_records(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_comp_pred ON prediction_component_outputs(prediction_id);

CREATE TABLE IF NOT EXISTS observation_outcomes (
    prediction_id INTEGER PRIMARY KEY,
    actual_temp_c REAL,
    actual_precip_sum_mm REAL,
    actual_rain INTEGER,
    observation_source TEXT NOT NULL,
    label_status TEXT NOT NULL,
    unavailable_reason TEXT,
    simulated_clock_utc TEXT,
    resolved_at_utc TEXT NOT NULL,
    FOREIGN KEY (prediction_id) REFERENCES prediction_records(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_outcome_status ON observation_outcomes(label_status);

CREATE TABLE IF NOT EXISTS monitoring_windows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    window_hours INTEGER NOT NULL,
    window_start_utc TEXT NOT NULL,
    window_end_utc TEXT NOT NULL,
    execution_mode TEXT NOT NULL,
    baseline_scope TEXT NOT NULL,
    prediction_count INTEGER NOT NULL,
    evaluated_count INTEGER NOT NULL,
    pending_count INTEGER NOT NULL,
    unavailable_count INTEGER NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_win_run ON monitoring_windows(run_id);
CREATE INDEX IF NOT EXISTS idx_win_created ON monitoring_windows(created_at_utc);

CREATE TABLE IF NOT EXISTS drift_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    window_id INTEGER NOT NULL,
    feature_name TEXT NOT NULL,
    feature_kind TEXT NOT NULL,
    baseline_scope TEXT NOT NULL,
    sample_count INTEGER NOT NULL,
    psi REAL,
    ks_stat REAL,
    ks_pvalue REAL,
    wasserstein REAL,
    oor_rate REAL,
    missing_rate REAL,
    current_mean REAL,
    current_std REAL,
    baseline_mean REAL,
    baseline_std REAL,
    status TEXT NOT NULL,
    detail_reason TEXT,
    FOREIGN KEY (window_id) REFERENCES monitoring_windows(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_drift_win ON drift_results(window_id);

CREATE TABLE IF NOT EXISTS performance_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    window_id INTEGER NOT NULL,
    evaluated_count INTEGER NOT NULL,
    positive_count INTEGER NOT NULL,
    negative_count INTEGER NOT NULL,
    temp_mae REAL,
    temp_rmse REAL,
    temp_mbe REAL,
    temp_r2 REAL,
    rain_ap REAL,
    rain_roc_auc REAL,
    rain_f1 REAL,
    rain_precision REAL,
    rain_recall REAL,
    rain_fpr REAL,
    rain_brier REAL,
    undefined_reasons_json TEXT NOT NULL,
    FOREIGN KEY (window_id) REFERENCES monitoring_windows(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_perf_win ON performance_results(window_id);

CREATE TABLE IF NOT EXISTS monitoring_alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_key TEXT NOT NULL,
    execution_mode TEXT NOT NULL DEFAULT 'monitoring_replay',
    severity TEXT NOT NULL,
    category TEXT NOT NULL,
    status TEXT NOT NULL,
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    metric_name TEXT,
    metric_value REAL,
    threshold_value REAL,
    window_id INTEGER,
    run_id TEXT,
    first_seen_utc TEXT NOT NULL,
    last_seen_utc TEXT NOT NULL,
    resolved_at_utc TEXT,
    occurrence_count INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_alert_key_status ON monitoring_alerts(alert_key, execution_mode, status);
CREATE INDEX IF NOT EXISTS idx_alert_last_seen ON monitoring_alerts(last_seen_utc);

CREATE TABLE IF NOT EXISTS replay_runs (
    run_id TEXT PRIMARY KEY,
    scenario_type TEXT NOT NULL,
    start_origin_utc TEXT NOT NULL,
    end_origin_utc TEXT NOT NULL,
    step_hours INTEGER NOT NULL,
    window_hours INTEGER NOT NULL,
    simulated_clock_utc TEXT NOT NULL,
    total_predictions INTEGER NOT NULL,
    evaluated_count INTEGER NOT NULL,
    pending_count INTEGER NOT NULL,
    unavailable_count INTEGER NOT NULL,
    duration_ms REAL NOT NULL,
    status TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);
"""


def connect_monitoring_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    return conn


def init_monitoring_db(db_path: Path) -> sqlite3.Connection:
    conn = connect_monitoring_db(db_path)
    with conn:
        conn.executescript(SCHEMA_SQL)
        cur = conn.execute("SELECT version FROM schema_version WHERE version = ?", (SCHEMA_VERSION,))
        if cur.fetchone() is None:
            from datetime import datetime, timezone

            conn.execute(
                "INSERT INTO schema_version(version, applied_at_utc) VALUES (?, ?)",
                (SCHEMA_VERSION, datetime.now(timezone.utc).isoformat()),
            )
    return conn


@contextmanager
def monitoring_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    conn = init_monitoring_db(db_path)
    try:
        yield conn
    finally:
        conn.close()


def enforce_retention(conn: sqlite3.Connection, max_rows: int = 50000) -> int:
    """Keep at most max_rows most recent prediction_records (cascading components/outcomes)."""
    cur = conn.execute("SELECT COUNT(*) FROM prediction_records")
    total = int(cur.fetchone()[0])
    if total <= max_rows:
        return 0
    excess = total - max_rows
    with conn:
        conn.execute(
            """
            DELETE FROM prediction_records
            WHERE id IN (
                SELECT id FROM prediction_records
                ORDER BY created_at_utc ASC, id ASC
                LIMIT ?
            )
            """,
            (excess,),
        )
    return excess
