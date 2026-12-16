"""FastAPI application factory, lifespan verification, middleware, and CLI entrypoint."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

import anyio
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from earthcast.api.exception_handlers import register_exception_handlers
from earthcast.api.routes.forecast import router as forecast_router
from earthcast.api.routes.health import router as health_router
from earthcast.api.routes.metadata import router as metadata_router
from earthcast.api.routes.models import router as models_router
from earthcast.api.routes.monitoring import router as monitoring_router
from earthcast.api.routes.regional import router as regional_router
from earthcast.api.routes.replay import router as replay_router
from earthcast.api.routes.research import router as research_router
from earthcast.monitoring.baselines import load_training_baselines
from earthcast.monitoring.recorder import MonitoringRecorder
from earthcast.serving.config import ServingConfig
from earthcast.serving.contracts import TRUSTED_RELEASE_SPEC
from earthcast.serving.logging import get_serving_logger
from earthcast.serving.metrics import REQUESTS_TOTAL, REQUEST_DURATION_SECONDS
from earthcast.serving.predictor import ForecastService
from earthcast.serving.replay import HistoricalReplayProvider


def create_app(config: ServingConfig | None = None) -> FastAPI:
    cfg = config or ServingConfig.from_env()
    logger = get_serving_logger(cfg.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.config = cfg
        app.state.logger = logger
        app.state.semaphore = anyio.Semaphore(cfg.max_concurrent_inferences)
        app.state.monitoring_replay_lock = anyio.Lock()
        app.state.replay_provider = HistoricalReplayProvider(cfg.replay_data_root)
        svc = ForecastService(cfg)
        app.state.service = svc
        svc.startup()

        recorder: MonitoringRecorder | None = None
        if cfg.monitoring_enabled:
            try:
                recorder = MonitoringRecorder(cfg.monitoring_db_path, max_rows=cfg.monitoring_retention_max_rows)
                assert svc.temperature_bundle is not None and svc.precipitation_bundle is not None
                recorder.register_model_release(
                    model_release=cfg.model_release,
                    temp_model_id=str(svc.temperature_bundle.bundle_manifest["model_id"]),
                    precip_model_id=str(svc.precipitation_bundle.bundle_manifest["model_id"]),
                    frozen_manifest_sha256=str(TRUSTED_RELEASE_SPEC["frozen_manifest_sha256"]),
                    temp_bundle_sha256=svc.temperature_bundle.checksums_sha256,
                    precip_bundle_sha256=svc.precipitation_bundle.checksums_sha256,
                    threshold=float(svc.precipitation_bundle.bundle_manifest["threshold_2023"]),
                )
            except Exception as exc:
                logger.warning(f"Monitoring recorder initialization degraded: {exc}")
                recorder = None
        app.state.recorder = recorder

        try:
            app.state.monitoring_baselines = load_training_baselines(cfg.monitoring_baselines_path)
        except Exception:
            app.state.monitoring_baselines = None

        logger.info(
            "EarthCast API startup complete",
            extra={"structured": {"event": "startup", "model_release": cfg.model_release, "cold_init_ms": round(svc.cold_init_ms, 2)}},
        )
        try:
            yield
        finally:
            if recorder is not None:
                recorder.close()
            svc.shutdown()
            logger.info("EarthCast API shutdown complete", extra={"structured": {"event": "shutdown"}})

    app = FastAPI(
        title="EarthCast Forecasting API",
        version=cfg.app_version,
        description="Retrospective ERA5 Antalya 24-hour temperature and precipitation probability serving API.",
        lifespan=lifespan,
    )

    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cfg.cors_origins),
            allow_credentials=False,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "Accept"],
        )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = str(uuid.uuid4())
        request.state.request_id = req_id
        request.state.mode = "none"
        request.state.forecast_origin = None
        t0 = time.perf_counter()

        cl_hdr = request.headers.get("content-length")
        if cl_hdr is not None and cl_hdr.isdigit() and int(cl_hdr) > cfg.max_request_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "request_id": req_id,
                    "error_category": "request_too_large",
                    "message": f"Request payload exceeds max_request_bytes ({cfg.max_request_bytes}).",
                    "status_code": 413,
                },
            )
        if request.method in {"POST", "PUT", "PATCH"}:
            raw_body = await request.body()
            if len(raw_body) > cfg.max_request_bytes:
                return JSONResponse(
                    status_code=413,
                    content={
                        "request_id": req_id,
                        "error_category": "request_too_large",
                        "message": f"Request payload exceeds max_request_bytes ({cfg.max_request_bytes}).",
                        "status_code": 413,
                    },
                )

        response = await call_next(request)
        dur_s = time.perf_counter() - t0
        route_obj = request.scope.get("route")
        ep = getattr(route_obj, "path", None) or "unmatched"
        mode = getattr(request.state, "mode", "none")
        REQUESTS_TOTAL.labels(endpoint=ep, status_code=str(response.status_code), mode=mode).inc()
        REQUEST_DURATION_SECONDS.labels(endpoint=ep, mode=mode).observe(dur_s)
        response.headers["X-Request-ID"] = req_id

        logger.info(
            "http_request",
            extra={
                "structured": {
                    "request_id": req_id,
                    "endpoint": ep,
                    "http_status": response.status_code,
                    "mode": mode,
                    "model_release": cfg.model_release,
                    "forecast_origin": getattr(request.state, "forecast_origin", None),
                    "total_duration_ms": round(dur_s * 1000.0, 3),
                }
            },
        )
        return response

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(forecast_router)
    app.include_router(replay_router)
    app.include_router(models_router)
    app.include_router(metadata_router)
    app.include_router(monitoring_router)
    app.include_router(regional_router)
    app.include_router(research_router)
    return app


def main() -> None:
    cfg = ServingConfig.from_env()
    uvicorn.run(
        "earthcast.api.app:create_app",
        factory=True,
        host="127.0.0.1",
        port=8000,
        workers=1,
        log_level=cfg.log_level.lower(),
    )
