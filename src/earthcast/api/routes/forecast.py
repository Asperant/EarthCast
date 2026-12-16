"""Forecast endpoints for single and bounded batch inference."""

from __future__ import annotations

import time

import anyio
from fastapi import APIRouter, Depends, Request

from earthcast.api.dependencies import get_config, get_semaphore, get_service
from earthcast.api.schemas import (
    BatchForecastRequest,
    BatchForecastResponse,
    DataSourceResponse,
    ForecastRequest,
    ForecastResponse,
    LocationResponse,
    PrecipitationForecastResponse,
    TemperatureForecastResponse,
)
from earthcast.serving.config import ServingConfig
from earthcast.serving.contracts import (
    ANTALYA_LAT,
    ANTALYA_LON,
    ANTALYA_NAME,
    FORECAST_HORIZON_HOURS,
    ForecastPayloadOutput,
    RAIN_ACCUMULATION_THRESHOLD_MM,
)
from earthcast.serving.errors import InputValidationError, RequestTooLargeError
from earthcast.serving.predictor import ForecastService

router = APIRouter(prefix="/api/v1", tags=["forecast"])


def build_forecast_response(
    *,
    request_id: str,
    config: ServingConfig,
    service: ForecastService,
    out: ForecastPayloadOutput,
    provider: str,
    dataset_type: str,
    mode: str,
    processing_ms: float,
    actual_observation: dict | None = None,
) -> ForecastResponse:
    assert service.temperature_bundle is not None and service.precipitation_bundle is not None
    src_prov = "verified_historical_replay" if mode == "historical_replay" else "user_supplied_unverified_source"
    return ForecastResponse(
        request_id=request_id,
        model_release=config.model_release,
        forecast_origin_utc=out.forecast_origin_utc,
        temperature_valid_at_utc=out.temperature_valid_at_utc,
        forecast_horizon_hours=FORECAST_HORIZON_HOURS,
        location=LocationResponse(name=ANTALYA_NAME, latitude=ANTALYA_LAT, longitude=ANTALYA_LON),
        temperature=TemperatureForecastResponse(
            model_id=str(service.temperature_bundle.bundle_manifest["model_id"]),
            prediction_celsius=out.temperature_celsius,
        ),
        precipitation=PrecipitationForecastResponse(
            model_id=str(service.precipitation_bundle.bundle_manifest["model_id"]),
            probability=out.precipitation_probability,
            threshold=out.precipitation_threshold,
            predicted_rain=out.predicted_rain,
            accumulation_threshold_mm=RAIN_ACCUMULATION_THRESHOLD_MM,
            interval_start_utc=out.interval_start_utc,
            interval_end_utc=out.interval_end_utc,
        ),
        data_source=DataSourceResponse(
            provider=provider,
            dataset_type=dataset_type,
            source_provenance=src_prov,  # type: ignore[arg-type]
            latest_observation_utc=out.latest_observation_utc,
        ),
        mode=mode,  # type: ignore[arg-type]
        operational_status="retrospective_model",
        warnings=[],
        processing_ms=processing_ms,
        actual_observation=actual_observation,
    )


@router.post("/forecast", response_model=ForecastResponse)
async def post_forecast(
    body: ForecastRequest,
    request: Request,
    config: ServingConfig = Depends(get_config),
    service: ForecastService = Depends(get_service),
    sem: anyio.Semaphore = Depends(get_semaphore),
) -> ForecastResponse:
    t0 = time.perf_counter()
    req_id = getattr(request.state, "request_id", "unknown")
    request.state.mode = "supplied_observations"
    request.state.forecast_origin = body.forecast_origin_utc

    legacy_dicts = [r.model_dump() for r in body.legacy_observations]
    async with sem:
        with anyio.fail_after(config.request_timeout_sec):
            outs = await anyio.to_thread.run_sync(
                lambda: service.predict_from_observations(
                    legacy_rows=legacy_dicts,
                    regional_timestamps_utc=body.regional_timestamps_utc,
                    regional_tensor=body.regional_weather,
                    forecast_origins_utc=[body.forecast_origin_utc],
                    latitude=body.location.latitude,
                    longitude=body.location.longitude,
                    latitudes=body.location.latitudes,
                    longitudes=body.location.longitudes,
                    mode="supplied_observations",
                )
            )
    proc_ms = (time.perf_counter() - t0) * 1000.0
    return build_forecast_response(
        request_id=req_id,
        config=config,
        service=service,
        out=outs[0],
        provider=body.provider,
        dataset_type=body.dataset_type,
        mode="supplied_observations",
        processing_ms=proc_ms,
    )


@router.post("/forecast/batch", response_model=BatchForecastResponse)
async def post_forecast_batch(
    body: BatchForecastRequest,
    request: Request,
    config: ServingConfig = Depends(get_config),
    service: ForecastService = Depends(get_service),
    sem: anyio.Semaphore = Depends(get_semaphore),
) -> BatchForecastResponse:
    t0 = time.perf_counter()
    req_id = getattr(request.state, "request_id", "unknown")
    request.state.mode = "supplied_observations"
    if not body.forecast_origins_utc:
        raise InputValidationError("forecast_origins_utc cannot be empty.")
    if len(body.forecast_origins_utc) > config.max_batch_size:
        raise RequestTooLargeError(
            f"Batch size {len(body.forecast_origins_utc)} exceeds configured max_batch_size {config.max_batch_size}."
        )
    request.state.forecast_origin = body.forecast_origins_utc[0]

    legacy_dicts = [r.model_dump() for r in body.legacy_observations]
    async with sem:
        with anyio.fail_after(config.request_timeout_sec):
            outs = await anyio.to_thread.run_sync(
                lambda: service.predict_from_observations(
                    legacy_rows=legacy_dicts,
                    regional_timestamps_utc=body.regional_timestamps_utc,
                    regional_tensor=body.regional_weather,
                    forecast_origins_utc=body.forecast_origins_utc,
                    latitude=body.location.latitude,
                    longitude=body.location.longitude,
                    latitudes=body.location.latitudes,
                    longitudes=body.location.longitudes,
                    mode="supplied_observations",
                )
            )
    proc_ms = (time.perf_counter() - t0) * 1000.0
    items = [
        build_forecast_response(
            request_id=req_id,
            config=config,
            service=service,
            out=o,
            provider=body.provider,
            dataset_type=body.dataset_type,
            mode="supplied_observations",
            processing_ms=proc_ms,
        )
        for o in outs
    ]
    return BatchForecastResponse(
        request_id=req_id,
        model_release=config.model_release,
        count=len(items),
        forecasts=items,
        processing_ms=proc_ms,
    )
