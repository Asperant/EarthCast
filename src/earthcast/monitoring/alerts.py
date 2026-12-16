"""Alert rule evaluation, deduplication, and resolution for EarthCast ML monitoring."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any

from earthcast.monitoring.contracts import DriftThresholds, PerformanceThresholds


def _upsert_alert(
    conn: sqlite3.Connection,
    *,
    alert_key: str,
    severity: str,
    category: str,
    title: str,
    message: str,
    metric_name: str,
    metric_value: float | None,
    threshold_value: float | None,
    window_id: int | None,
    run_id: str | None,
    now_iso: str,
) -> dict[str, Any]:
    existing = conn.execute(
        "SELECT id, occurrence_count FROM monitoring_alerts WHERE alert_key = ? AND status = 'ACTIVE' ORDER BY id DESC LIMIT 1",
        (alert_key,),
    ).fetchone()
    if existing is not None:
        new_count = int(existing["occurrence_count"]) + 1
        conn.execute(
            """
            UPDATE monitoring_alerts
            SET severity = ?, message = ?, metric_value = ?, threshold_value = ?,
                window_id = ?, run_id = ?, last_seen_utc = ?, occurrence_count = ?
            WHERE id = ?
            """,
            (severity, message, metric_value, threshold_value, window_id, run_id, now_iso, new_count, int(existing["id"])),
        )
        return {"alert_key": alert_key, "action": "deduplicated", "severity": severity, "occurrence_count": new_count}
    conn.execute(
        """
        INSERT INTO monitoring_alerts(
            alert_key, severity, category, status, title, message,
            metric_name, metric_value, threshold_value, window_id, run_id,
            first_seen_utc, last_seen_utc, resolved_at_utc, occurrence_count
        ) VALUES (?, ?, ?, 'ACTIVE', ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 1)
        """,
        (
            alert_key,
            severity,
            category,
            title,
            message,
            metric_name,
            metric_value,
            threshold_value,
            window_id,
            run_id,
            now_iso,
            now_iso,
        ),
    )
    return {"alert_key": alert_key, "action": "created", "severity": severity, "occurrence_count": 1}


def _resolve_alert_if_active(conn: sqlite3.Connection, *, alert_key: str, now_iso: str) -> None:
    conn.execute(
        """
        UPDATE monitoring_alerts
        SET status = 'RESOLVED', resolved_at_utc = ?
        WHERE alert_key = ? AND status = 'ACTIVE'
        """,
        (now_iso, alert_key),
    )


def evaluate_window_alerts(
    conn: sqlite3.Connection,
    *,
    window_id: int,
    run_id: str | None,
    drift_results: list[dict[str, Any]],
    perf_result: dict[str, Any],
    drift_thresholds: DriftThresholds | None = None,
    perf_thresholds: PerformanceThresholds | None = None,
) -> list[dict[str, Any]]:
    """Evaluate drift and performance alerts with deduplication and auto-resolution."""
    d_thr = drift_thresholds or DriftThresholds()
    p_thr = perf_thresholds or PerformanceThresholds()
    now_iso = datetime.now(timezone.utc).isoformat()
    events: list[dict[str, Any]] = []

    with conn:
        for d in drift_results:
            feat = d["feature_name"]
            psi_key = f"drift.psi.{feat}"
            psi = d.get("psi")
            if psi is not None and psi >= d_thr.psi_warning:
                sev = "CRITICAL" if psi >= d_thr.psi_critical else "WARNING"
                thr = d_thr.psi_critical if sev == "CRITICAL" else d_thr.psi_warning
                events.append(
                    _upsert_alert(
                        conn,
                        alert_key=psi_key,
                        severity=sev,
                        category="drift",
                        title=f"Distribution shift on {feat} (PSI={psi:.3f})",
                        message=f"PSI for {feat} reached {psi:.4f} (threshold {thr:.2f}) in window {window_id}.",
                        metric_name="psi",
                        metric_value=float(psi),
                        threshold_value=float(thr),
                        window_id=window_id,
                        run_id=run_id,
                        now_iso=now_iso,
                    )
                )
            else:
                _resolve_alert_if_active(conn, alert_key=psi_key, now_iso=now_iso)

            miss_key = f"quality.missing.{feat}"
            miss = d.get("missing_rate")
            if miss is not None and miss >= d_thr.missing_warning:
                sev = "CRITICAL" if miss >= d_thr.missing_critical else "WARNING"
                thr = d_thr.missing_critical if sev == "CRITICAL" else d_thr.missing_warning
                events.append(
                    _upsert_alert(
                        conn,
                        alert_key=miss_key,
                        severity=sev,
                        category="data_quality",
                        title=f"Missingness spike on {feat} ({miss*100:.1f}%)",
                        message=f"Missing/non-finite rate for {feat} is {miss*100:.2f}% in window {window_id}.",
                        metric_name="missing_rate",
                        metric_value=float(miss),
                        threshold_value=float(thr),
                        window_id=window_id,
                        run_id=run_id,
                        now_iso=now_iso,
                    )
                )
            else:
                _resolve_alert_if_active(conn, alert_key=miss_key, now_iso=now_iso)

        ev_n = int(perf_result.get("evaluated_count") or 0)
        rmse_key = "performance.temp_rmse"
        brier_key = "performance.rain_brier"
        if ev_n >= p_thr.min_evaluated_for_perf_alert:
            rmse = perf_result.get("temp_rmse")
            if rmse is not None and rmse >= p_thr.temp_rmse_warning_c:
                sev = "CRITICAL" if rmse >= p_thr.temp_rmse_critical_c else "WARNING"
                thr = p_thr.temp_rmse_critical_c if sev == "CRITICAL" else p_thr.temp_rmse_warning_c
                events.append(
                    _upsert_alert(
                        conn,
                        alert_key=rmse_key,
                        severity=sev,
                        category="performance",
                        title=f"Temperature RMSE elevated ({rmse:.3f} C)",
                        message=f"Rolling temperature RMSE reached {rmse:.4f} C over {ev_n} evaluated origins.",
                        metric_name="temp_rmse",
                        metric_value=float(rmse),
                        threshold_value=float(thr),
                        window_id=window_id,
                        run_id=run_id,
                        now_iso=now_iso,
                    )
                )
            else:
                _resolve_alert_if_active(conn, alert_key=rmse_key, now_iso=now_iso)

            brier = perf_result.get("rain_brier")
            if brier is not None and brier >= p_thr.rain_brier_warning:
                sev = "CRITICAL" if brier >= p_thr.rain_brier_critical else "WARNING"
                thr = p_thr.rain_brier_critical if sev == "CRITICAL" else p_thr.rain_brier_warning
                events.append(
                    _upsert_alert(
                        conn,
                        alert_key=brier_key,
                        severity=sev,
                        category="performance",
                        title=f"Precipitation Brier score elevated ({brier:.4f})",
                        message=f"Rolling precipitation Brier score reached {brier:.4f} over {ev_n} evaluated origins.",
                        metric_name="rain_brier",
                        metric_value=float(brier),
                        threshold_value=float(thr),
                        window_id=window_id,
                        run_id=run_id,
                        now_iso=now_iso,
                    )
                )
            else:
                _resolve_alert_if_active(conn, alert_key=brier_key, now_iso=now_iso)

    return events
