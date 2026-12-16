"""Health liveness, readiness, and Prometheus metrics endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response
from fastapi.responses import JSONResponse

from earthcast.api.dependencies import get_config, get_replay_provider, get_service
from earthcast.serving.config import ServingConfig
from earthcast.serving.metrics import render_metrics
from earthcast.serving.predictor import ForecastService
from earthcast.serving.replay import HistoricalReplayProvider

router = APIRouter(tags=["health"])


@router.get("/health/live")
async def health_live(config: ServingConfig = Depends(get_config)) -> dict[str, str]:
    return {"status": "alive", "app_version": config.app_version, "model_release": config.model_release}


@router.get("/health/ready")
async def health_ready(
    config: ServingConfig = Depends(get_config),
    service: ForecastService = Depends(get_service),
    replay: HistoricalReplayProvider = Depends(get_replay_provider),
) -> JSONResponse:
    replay_ok = (not config.replay_enabled) or replay.is_available()
    all_ok = bool(service.ready and service.temperature_bundle and service.precipitation_bundle and service.preprocessor and replay_ok)
    payload = {
        "ready": all_ok,
        "temperature_bundle_loaded": service.temperature_bundle is not None,
        "precipitation_bundle_loaded": service.precipitation_bundle is not None,
        "preprocessing_loaded": service.preprocessor is not None,
        "replay_enabled": config.replay_enabled,
        "replay_data_available": replay.is_available() if config.replay_enabled else None,
        "model_release": config.model_release,
    }
    return JSONResponse(status_code=200 if all_ok else 503, content=payload)


@router.get("/metrics")
async def metrics() -> Response:
    body, content_type = render_metrics()
    return Response(content=body, media_type=content_type)
