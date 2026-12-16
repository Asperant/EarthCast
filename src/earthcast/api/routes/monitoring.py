"""ML monitoring endpoints: summary, predictions, drift, performance, alerts, system, and replay simulation."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Literal

import anyio
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from earthcast.api.dependencies import get_config, get_replay_provider, get_service
from earthcast.monitoring.delayed_labels import resolve_delayed_labels
from earthcast.monitoring.recorder import MonitoringRecorder
from earthcast.monitoring.replay_simulation import run_historical_monitoring_replay
from earthcast.monitoring.reporting import (
    get_monitoring_summary,
    list_alerts,
    list_drift_history,
    list_performance_history,
    list_predictions,
)
from earthcast.serving.config import ServingConfig
from earthcast.serving.predictor import ForecastService
from earthcast.serving.replay import HistoricalReplayProvider

router = APIRouter(prefix="/api/v1/monitoring", tags=["monitoring"])


class MonitoringReplayRequest(BaseModel):
    end_origin_utc: str = Field(default="2024-01-31T18:00:00Z")
    window_hours: Literal[24, 168, 720] = Field(default=168)
    step_hours: int = Field(default=6, ge=1, le=24)
    simulated_clock_offset_hours: int = Field(default=12, ge=0, le=168)
    baseline_scope: Literal["global", "DJF", "MAM", "JJA", "SON"] | None = None


def _get_recorder(request: Request) -> MonitoringRecorder:
    rec: MonitoringRecorder | None = getattr(request.app.state, "recorder", None)
    if rec is None:
        raise HTTPException(status_code=503, detail="Monitoring storage is disabled or unavailable.")
    return rec


def _get_baselines(request: Request) -> dict[str, Any]:
    b: dict[str, Any] | None = getattr(request.app.state, "monitoring_baselines", None)
    if b is None:
        raise HTTPException(status_code=503, detail="Monitoring training baselines are unavailable.")
    return b


@router.get("/summary")
async def get_summary(
    request: Request,
    config: ServingConfig = Depends(get_config),
) -> dict[str, Any]:
    rec = _get_recorder(request)
    baselines = getattr(request.app.state, "monitoring_baselines", None)
    bid = baselines.get("baseline_id") if baselines else None
    return get_monitoring_summary(rec.connection, db_path=config.monitoring_db_path, baselines_id=bid)


@router.get("/predictions")
async def get_predictions(
    request: Request,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    execution_mode: str | None = Query(default=None),
    label_status: str | None = Query(default=None),
) -> dict[str, Any]:
    rec = _get_recorder(request)
    return list_predictions(
        rec.connection,
        limit=limit,
        offset=offset,
        execution_mode=execution_mode,
        label_status=label_status,
    )


@router.get("/drift")
async def get_drift(
    request: Request,
    limit: int = Query(default=10, ge=1, le=50),
) -> dict[str, Any]:
    rec = _get_recorder(request)
    return list_drift_history(rec.connection, limit=limit)


@router.get("/performance")
async def get_performance(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
) -> dict[str, Any]:
    rec = _get_recorder(request)
    return list_performance_history(rec.connection, limit=limit)


@router.get("/alerts")
async def get_alerts(
    request: Request,
    status: Literal["ACTIVE", "RESOLVED"] | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=200),
) -> dict[str, Any]:
    rec = _get_recorder(request)
    return list_alerts(rec.connection, status=status, limit=limit)


@router.get("/system")
async def get_system_status(
    request: Request,
    config: ServingConfig = Depends(get_config),
    service: ForecastService = Depends(get_service),
) -> dict[str, Any]:
    rec = _get_recorder(request)
    baselines = getattr(request.app.state, "monitoring_baselines", None)
    summary = get_monitoring_summary(
        rec.connection,
        db_path=config.monitoring_db_path,
        baselines_id=baselines.get("baseline_id") if baselines else None,
    )
    return {
        "api_ready": bool(service.ready),
        "model_release": config.model_release,
        "replay_enabled": config.replay_enabled,
        "cpu_threads": config.cpu_threads,
        "max_concurrent_inferences": config.max_concurrent_inferences,
        "max_batch_size": config.max_batch_size,
        "max_request_bytes": config.max_request_bytes,
        "retention_max_rows": config.monitoring_retention_max_rows,
        "monitoring_summary": summary,
    }


@router.post("/replay")
async def post_monitoring_replay(
    body: MonitoringReplayRequest,
    request: Request,
    service: ForecastService = Depends(get_service),
    replay: HistoricalReplayProvider = Depends(get_replay_provider),
) -> dict[str, Any]:
    rec = _get_recorder(request)
    baselines = _get_baselines(request)
    lock: anyio.Lock = request.app.state.monitoring_replay_lock
    async with lock:
        res = await anyio.to_thread.run_sync(
            lambda: run_historical_monitoring_replay(
                service=service,
                replay_provider=replay,
                recorder=rec,
                baselines=baselines,
                end_origin_utc=body.end_origin_utc,
                window_hours=body.window_hours,
                step_hours=body.step_hours,
                simulated_clock_offset_hours=body.simulated_clock_offset_hours,
                baseline_scope=body.baseline_scope,
            )
        )
    return res


@router.get("/replay/{run_id}")
async def get_monitoring_replay_run(run_id: str, request: Request) -> dict[str, Any]:
    rec = _get_recorder(request)
    row = rec.connection.execute("SELECT summary_json FROM replay_runs WHERE run_id = ?", (run_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail=f"Monitoring replay run {run_id!r} not found.")
    return json.loads(row["summary_json"])
