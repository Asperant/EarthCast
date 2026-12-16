"""Read/query helpers for monitoring API routes and reporting."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def get_monitoring_summary(conn: sqlite3.Connection, *, db_path: Path, baselines_id: str | None) -> dict[str, Any]:
    counts_row = conn.execute(
        """
        SELECT
            COUNT(*) AS total_predictions,
            COUNT(DISTINCT forecast_origin_utc) AS unique_forecast_origins,
            COUNT(DISTINCT input_fingerprint) AS unique_input_fingerprints,
            SUM(CASE WHEN label_status = 'EVALUATED' THEN 1 ELSE 0 END) AS evaluated_count,
            COUNT(DISTINCT CASE WHEN label_status = 'EVALUATED' THEN forecast_origin_utc || '|' || input_fingerprint END) AS unique_evaluated_origins,
            SUM(CASE WHEN label_status = 'PENDING' THEN 1 ELSE 0 END) AS pending_count,
            SUM(CASE WHEN label_status = 'LABEL_UNAVAILABLE' THEN 1 ELSE 0 END) AS unavailable_count,
            SUM(CASE WHEN label_status = 'INVALID' THEN 1 ELSE 0 END) AS invalid_count
        FROM prediction_records
        """
    ).fetchone()

    active_alerts = conn.execute(
        """
        SELECT severity, COUNT(*) AS cnt
        FROM monitoring_alerts
        WHERE status = 'ACTIVE'
        GROUP BY severity
        """
    ).fetchall()
    sev_counts = {str(r["severity"]): int(r["cnt"]) for r in active_alerts}

    latest_win = conn.execute(
        "SELECT * FROM monitoring_windows ORDER BY id DESC LIMIT 1"
    ).fetchone()
    latest_perf = None
    if latest_win is not None:
        pr = conn.execute(
            "SELECT * FROM performance_results WHERE window_id = ? LIMIT 1",
            (int(latest_win["id"]),),
        ).fetchone()
        if pr is not None:
            latest_perf = {
                "window_id": int(pr["window_id"]),
                "evaluated_count": int(pr["evaluated_count"]),
                "positive_count": int(pr["positive_count"]),
                "negative_count": int(pr["negative_count"]),
                "temp_mae": pr["temp_mae"],
                "temp_rmse": pr["temp_rmse"],
                "temp_mbe": pr["temp_mbe"],
                "temp_r2": pr["temp_r2"],
                "rain_ap": pr["rain_ap"],
                "rain_roc_auc": pr["rain_roc_auc"],
                "rain_f1": pr["rain_f1"],
                "rain_brier": pr["rain_brier"],
                "undefined_reasons": json.loads(pr["undefined_reasons_json"]),
            }

    latest_run = conn.execute(
        "SELECT run_id, scenario_type, start_origin_utc, end_origin_utc, window_hours, simulated_clock_utc, total_predictions, evaluated_count, pending_count, duration_ms, status, created_at_utc FROM replay_runs ORDER BY created_at_utc DESC LIMIT 1"
    ).fetchone()

    db_size_bytes = db_path.stat().st_size if db_path.exists() else 0

    return {
        "monitoring_enabled": True,
        "db_path": str(db_path),
        "db_size_bytes": int(db_size_bytes),
        "baselines_id": baselines_id,
        "total_predictions": int(counts_row["total_predictions"] or 0),
        "unique_forecast_origins": int(counts_row["unique_forecast_origins"] or 0),
        "unique_input_fingerprints": int(counts_row["unique_input_fingerprints"] or 0),
        "evaluated_count": int(counts_row["evaluated_count"] or 0),
        "unique_evaluated_origins": int(counts_row["unique_evaluated_origins"] or 0),
        "pending_count": int(counts_row["pending_count"] or 0),
        "unavailable_count": int(counts_row["unavailable_count"] or 0),
        "invalid_count": int(counts_row["invalid_count"] or 0),
        "active_alerts": {
            "CRITICAL": sev_counts.get("CRITICAL", 0),
            "WARNING": sev_counts.get("WARNING", 0),
            "INFO": sev_counts.get("INFO", 0),
            "total": sum(sev_counts.values()),
        },
        "latest_window": dict(latest_win) if latest_win is not None else None,
        "latest_performance": latest_perf,
        "latest_replay_run": dict(latest_run) if latest_run is not None else None,
    }


def list_predictions(
    conn: sqlite3.Connection,
    *,
    limit: int = 50,
    offset: int = 0,
    execution_mode: str | None = None,
    label_status: str | None = None,
) -> dict[str, Any]:
    where: list[str] = []
    params: list[Any] = []
    if execution_mode:
        where.append("p.execution_mode = ?")
        params.append(execution_mode)
    if label_status:
        where.append("p.label_status = ?")
        params.append(label_status)
    where_sql = ("WHERE " + " AND ".join(where)) if where else ""

    total = int(conn.execute(f"SELECT COUNT(*) FROM prediction_records p {where_sql}", params).fetchone()[0])
    rows = conn.execute(
        f"""
        SELECT p.*, o.actual_temp_c, o.actual_precip_sum_mm, o.actual_rain, o.unavailable_reason
        FROM prediction_records p
        LEFT JOIN observation_outcomes o ON o.prediction_id = p.id
        {where_sql}
        ORDER BY p.forecast_origin_utc DESC, p.id DESC
        LIMIT ? OFFSET ?
        """,
        [*params, int(limit), int(offset)],
    ).fetchall()

    items = []
    for r in rows:
        d = dict(r)
        d["rain_decision"] = bool(d["rain_decision"])
        d["input_summary"] = json.loads(d.pop("input_summary_json"))
        items.append(d)
    return {"total": total, "limit": limit, "offset": offset, "items": items}


def list_drift_history(conn: sqlite3.Connection, *, limit: int = 10) -> dict[str, Any]:
    wins = conn.execute(
        "SELECT * FROM monitoring_windows ORDER BY id DESC LIMIT ?",
        (int(limit),),
    ).fetchall()
    out = []
    for w in wins:
        wid = int(w["id"])
        feats = conn.execute(
            "SELECT * FROM drift_results WHERE window_id = ? ORDER BY feature_kind ASC, feature_name ASC",
            (wid,),
        ).fetchall()
        out.append({"window": dict(w), "features": [dict(f) for f in feats]})
    return {"count": len(out), "windows": out}


def list_performance_history(conn: sqlite3.Connection, *, limit: int = 20) -> dict[str, Any]:
    rows = conn.execute(
        """
        SELECT w.*, p.evaluated_count AS perf_evaluated_count, p.positive_count, p.negative_count,
               p.temp_mae, p.temp_rmse, p.temp_mbe, p.temp_r2,
               p.rain_ap, p.rain_roc_auc, p.rain_f1, p.rain_precision, p.rain_recall, p.rain_fpr, p.rain_brier,
               p.undefined_reasons_json
        FROM monitoring_windows w
        JOIN performance_results p ON p.window_id = w.id
        ORDER BY w.id DESC
        LIMIT ?
        """,
        (int(limit),),
    ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["undefined_reasons"] = json.loads(d.pop("undefined_reasons_json"))
        items.append(d)
    return {"count": len(items), "items": items}


def list_alerts(conn: sqlite3.Connection, *, status: str | None = None, limit: int = 100) -> dict[str, Any]:
    if status:
        rows = conn.execute(
            "SELECT * FROM monitoring_alerts WHERE status = ? ORDER BY last_seen_utc DESC, id DESC LIMIT ?",
            (status, int(limit)),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM monitoring_alerts ORDER BY CASE WHEN status='ACTIVE' THEN 0 ELSE 1 END, last_seen_utc DESC, id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
    return {"count": len(rows), "items": [dict(r) for r in rows]}
