"""Historical replay endpoint strictly restricted to permitted 2023/2024 data."""

from __future__ import annotations

import time

import anyio
from fastapi import APIRouter, Depends, Request

from earthcast.api.dependencies import get_config, get_recorder, get_replay_provider, get_semaphore, get_service
from earthcast.api.routes.forecast import build_forecast_response, record_forecast_output
from earthcast.api.schemas import ForecastResponse, ReplayForecastRequest
from earthcast.monitoring.recorder import MonitoringRecorder
from earthcast.serving.config import ServingConfig
from earthcast.serving.errors import ModelNotReadyError
from earthcast.serving.predictor import ForecastService
from earthcast.serving.replay import HistoricalReplayProvider

router = APIRouter(prefix="/api/v1/replay", tags=["replay"])


@router.post("/forecast", response_model=ForecastResponse)
async def post_replay_forecast(
    body: ReplayForecastRequest,
    request: Request,
    config: ServingConfig = Depends(get_config),
    service: ForecastService = Depends(get_service),
    replay: HistoricalReplayProvider = Depends(get_replay_provider),
    sem: anyio.Semaphore = Depends(get_semaphore),
    recorder: MonitoringRecorder | None = Depends(get_recorder),
) -> ForecastResponse:
    t0 = time.perf_counter()
    req_id = getattr(request.state, "request_id", "unknown")
    request.state.mode = "historical_replay"
    request.state.forecast_origin = body.forecast_origin_utc

    if not config.replay_enabled:
        raise ModelNotReadyError("Historical replay mode is disabled by server configuration.")

    async with sem:
        with anyio.fail_after(config.request_timeout_sec):
            inp = await anyio.to_thread.run_sync(lambda: replay.get_causal_inputs(body.forecast_origin_utc))
            outs = await anyio.to_thread.run_sync(
                lambda: service.predict_from_observations(
                    legacy_rows=inp["legacy_rows"],
                    regional_timestamps_utc=inp["regional_timestamps_utc"],
                    regional_tensor=inp["regional_tensor"],
                    forecast_origins_utc=[inp["forecast_origin_utc"]],
                    mode="historical_replay",
                )
            )
            actuals = (
                await anyio.to_thread.run_sync(lambda: replay.get_optional_actual_observation(inp["forecast_origin_utc"]))
                if body.include_actuals
                else None
            )

    proc_ms = (time.perf_counter() - t0) * 1000.0
    mon_status = record_forecast_output(
        recorder=recorder,
        config=config,
        service=service,
        request_id=req_id,
        out=outs[0],
        legacy_rows=inp["legacy_rows"],
        regional_timestamps_utc=inp["regional_timestamps_utc"],
        regional_tensor=inp["regional_tensor"],
        mode="historical_replay",
        processing_ms=proc_ms,
    )
    return build_forecast_response(
        request_id=req_id,
        config=config,
        service=service,
        out=outs[0],
        provider="open_meteo_era5_local_replay",
        dataset_type="retrospective_era5_2023_2024",
        mode="historical_replay",
        processing_ms=proc_ms,
        monitoring_status=mon_status,
        actual_observation=actuals,
    )
