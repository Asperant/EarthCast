"""Structured exception handlers that never leak stack traces or internal filesystem paths."""

from __future__ import annotations

import re

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from earthcast.serving.errors import EarthCastServingError
from earthcast.serving.metrics import INFERENCE_ERRORS_TOTAL

_PATH_RE = re.compile(r"(/[\w./-]+)+")


def _sanitize_message(msg: str) -> str:
    return _PATH_RE.sub("<path>", msg)


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(EarthCastServingError)
    async def handle_serving_error(request: Request, exc: EarthCastServingError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", "unknown")
        INFERENCE_ERRORS_TOTAL.labels(category=exc.category).inc()
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "request_id": req_id,
                "error_category": exc.category,
                "message": _sanitize_message(str(exc)),
                "status_code": exc.status_code,
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_pydantic_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        req_id = getattr(request.state, "request_id", "unknown")
        INFERENCE_ERRORS_TOTAL.labels(category="schema_validation_error").inc()
        return JSONResponse(
            status_code=422,
            content={
                "request_id": req_id,
                "error_category": "schema_validation_error",
                "message": "Invalid request payload schema.",
                "status_code": 422,
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        req_id = getattr(request.state, "request_id", "unknown")
        INFERENCE_ERRORS_TOTAL.labels(category="internal_error").inc()
        return JSONResponse(
            status_code=500,
            content={
                "request_id": req_id,
                "error_category": "internal_error",
                "message": "Internal inference service error.",
                "status_code": 500,
            },
        )
