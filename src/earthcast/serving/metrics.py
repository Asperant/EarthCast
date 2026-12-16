"""Prometheus-compatible metrics for EarthCast production serving."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

REGISTRY = CollectorRegistry(auto_describe=True)

REQUESTS_TOTAL = Counter(
    "earthcast_requests_total",
    "Total HTTP requests handled by EarthCast API",
    labelnames=("endpoint", "status_code", "mode"),
    registry=REGISTRY,
)

REQUEST_DURATION_SECONDS = Histogram(
    "earthcast_request_duration_seconds",
    "End-to-end HTTP request latency in seconds",
    labelnames=("endpoint", "mode"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    registry=REGISTRY,
)

INFERENCE_DURATION_SECONDS = Histogram(
    "earthcast_inference_duration_seconds",
    "Model inference latency in seconds",
    labelnames=("target", "mode"),
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
    registry=REGISTRY,
)

INFERENCE_ERRORS_TOTAL = Counter(
    "earthcast_inference_errors_total",
    "Total inference or validation errors by category",
    labelnames=("category",),
    registry=REGISTRY,
)

MODEL_READY = Gauge(
    "earthcast_model_ready",
    "1 when temperature and precipitation bundles are verified and loaded, else 0",
    registry=REGISTRY,
)

ACTIVE_INFERENCES = Gauge(
    "earthcast_active_inferences",
    "Number of currently executing inference requests",
    registry=REGISTRY,
)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
