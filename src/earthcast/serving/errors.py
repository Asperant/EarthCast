"""Structured domain exceptions for EarthCast production serving."""

from __future__ import annotations


class EarthCastServingError(Exception):
    """Base error with safe HTTP status and sanitized error category."""

    status_code: int = 500
    category: str = "internal_error"

    def __init__(self, message: str, *, status_code: int | None = None, category: str | None = None) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = int(status_code)
        if category is not None:
            self.category = str(category)


class InputValidationError(EarthCastServingError):
    status_code = 422
    category = "validation_error"


class UnsupportedRegionError(EarthCastServingError):
    status_code = 422
    category = "unsupported_region"


class MissingHistoryError(EarthCastServingError):
    status_code = 422
    category = "missing_history"


class BundleIntegrityError(EarthCastServingError):
    status_code = 503
    category = "bundle_integrity_error"


class ModelNotReadyError(EarthCastServingError):
    status_code = 503
    category = "model_not_ready"


class ReplayRangeError(EarthCastServingError):
    status_code = 422
    category = "replay_range_error"


class InferenceExecutionError(EarthCastServingError):
    status_code = 500
    category = "inference_error"


class RequestTooLargeError(EarthCastServingError):
    status_code = 413
    category = "request_too_large"
