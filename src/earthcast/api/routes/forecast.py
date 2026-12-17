"""Forecast endpoints for single and bounded batch inference."""

from __future__ import annotations

import time

import anyio
from fastapi import APIRouter, Depends, Request

from earthcast.api.dependencies import get_config, get_recorder, get_semaphore, get_service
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
from earthcast.monitoring.contracts import (
    MONITORED_INPUT_FEATURES,
    ComponentOutputRecord,
    PredictionRecordInput,
    compute_causal_input_fingerprint,
)
from earthcast.monitoring.recorder import MonitoringRecorder
from earthcast.serving.config import ServingConfig
from earthcast.serving.contracts import (
    ANTALYA_LAT,
    ANTALYA_LON,
    ANTALYA_NAME,
    CANONICAL_REGIONAL_CHANNELS,
    FORECAST_HORIZON_HOURS,
    RAIN_ACCUMULATION_THRESHOLD_MM,
    ForecastPayloadOutput,
)
from earthcast.serving.errors import InputValidationError, RequestTooLargeError
from earthcast.serving.predictor import ForecastService

router = APIRouter(prefix="/api/v1", tags=["forecast"])


def record_forecast_output(
    *,
    recorder: MonitoringRecorder | None,
    config: ServingConfig,
    service: ForecastService,
    request_id: str,
    out: ForecastPayloadOutput,
    legacy_rows: list[dict],
    regional_timestamps_utc: list[str] | None = None,
    regional_tensor: object = None,
    mode: str,
    processing_ms: float,
) -> str:
    if recorder is None:
        return "not_recorded"
    try:
        assert service.temperature_bundle is not None and service.precipitation_bundle is not None
        src_prov = "verified_historical_replay" if mode == "historical_replay" else "user_supplied_unverified_source"
        origin_row = next((r for r in reversed(legacy_rows) if r.get("timestamp_utc") == out.forecast_origin_utc), legacy_rows[-1])
        summary = {
            feat: (float(origin_row[feat]) if origin_row.get(feat) is not None else None)
            for feat in MONITORED_INPUT_FEATURES
        }
        fp = compute_causal_input_fingerprint(
            forecast_origin_utc=out.forecast_origin_utc,
            legacy_rows=legacy_rows,
            regional_timestamps_utc=regional_timestamps_utc or [],
            regional_tensor=regional_tensor,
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
        recorder.record_prediction(
            PredictionRecordInput(
                request_id=request_id,
                model_release=config.model_release,
                temp_model_id=str(service.temperature_bundle.bundle_manifest["model_id"]),
                precip_model_id=str(service.precipitation_bundle.bundle_manifest["model_id"]),
                forecast_origin_utc=out.forecast_origin_utc,
                target_valid_at_utc=out.temperature_valid_at_utc,
                execution_mode=mode,
                source_provenance=src_prov,
                input_fingerprint=fp,
                temp_pred_c=out.temperature_celsius,
                rain_prob=out.precipitation_probability,
                rain_decision=out.predicted_rain,
                threshold=out.precipitation_threshold,
                feature_prep_ms=out.feature_prep_ms,
                temp_infer_ms=out.temperature_latency_ms,
                precip_infer_ms=out.precipitation_latency_ms,
                total_request_ms=processing_ms,
                input_summary=summary,
                components=comps,
            )
        )
        return "recorded"
    except Exception:
        return "degraded"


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
    monitoring_status: str = "not_recorded",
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
        monitoring_status=monitoring_status,  # type: ignore[arg-type]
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
    recorder: MonitoringRecorder | None = Depends(get_recorder),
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
    mon_status = record_forecast_output(
        recorder=recorder,
        config=config,
        service=service,
        request_id=req_id,
        out=outs[0],
        legacy_rows=legacy_dicts,
        regional_timestamps_utc=body.regional_timestamps_utc,
        regional_tensor=body.regional_weather,
        mode="supplied_observations",
        processing_ms=proc_ms,
    )
    return build_forecast_response(
        request_id=req_id,
        config=config,
        service=service,
        out=outs[0],
        provider=body.provider,
        dataset_type=body.dataset_type,
        mode="supplied_observations",
        processing_ms=proc_ms,
        monitoring_status=mon_status,
    )


@router.post("/forecast/batch", response_model=BatchForecastResponse)
async def post_forecast_batch(
    body: BatchForecastRequest,
    request: Request,
    config: ServingConfig = Depends(get_config),
    service: ForecastService = Depends(get_service),
    sem: anyio.Semaphore = Depends(get_semaphore),
    recorder: MonitoringRecorder | None = Depends(get_recorder),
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
    items = []
    for o in outs:
        mon_status = record_forecast_output(
            recorder=recorder,
            config=config,
            service=service,
            request_id=req_id,
            out=o,
            legacy_rows=legacy_dicts,
            regional_timestamps_utc=body.regional_timestamps_utc,
            regional_tensor=body.regional_weather,
            mode="supplied_observations",
            processing_ms=proc_ms,
        )
        items.append(
            build_forecast_response(
                request_id=req_id,
                config=config,
                service=service,
                out=o,
                provider=body.provider,
                dataset_type=body.dataset_type,
                mode="supplied_observations",
                processing_ms=proc_ms,
                monitoring_status=mon_status,
            )
        )
    return BatchForecastResponse(
        request_id=req_id,
        model_release=config.model_release,
        count=len(items),
        forecasts=items,
        processing_ms=proc_ms,
    )
