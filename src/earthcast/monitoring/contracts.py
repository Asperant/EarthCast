"""Persistent ML monitoring contracts, schemas, and constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = 1

EXECUTION_MODES = frozenset({
    "historical_replay",
    "supplied_observations",
    "monitoring_replay",
    "synthetic_monitoring",
})

LABEL_STATES = frozenset({
    "PENDING",
    "EVALUATED",
    "LABEL_UNAVAILABLE",
    "INVALID",
})

ALERT_SEVERITIES = frozenset({"INFO", "WARNING", "CRITICAL"})
ALERT_STATUSES = frozenset({"ACTIVE", "RESOLVED"})

WINDOW_HOURS = (24, 168, 720)

MONITORED_INPUT_FEATURES = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "pressure_msl",
    "wind_speed_10m",
    "cloud_cover",
    "shortwave_radiation",
)

MONITORED_OUTPUT_FEATURES = (
    "pred_temp_c",
    "pred_rain_prob",
)

SEASONS = ("DJF", "MAM", "JJA", "SON")


def month_to_season(month: int) -> str:
    if month in (12, 1, 2):
        return "DJF"
    if month in (3, 4, 5):
        return "MAM"
    if month in (6, 7, 8):
        return "JJA"
    return "SON"


@dataclass(frozen=True)
class ComponentOutputRecord:
    component_model_id: str
    weight: float
    probability: float
    infer_ms: float | None = None


@dataclass(frozen=True)
class PredictionRecordInput:
    request_id: str
    model_release: str
    temp_model_id: str
    precip_model_id: str
    forecast_origin_utc: str
    target_valid_at_utc: str
    execution_mode: str
    source_provenance: str
    input_fingerprint: str
    temp_pred_c: float
    rain_prob: float
    rain_decision: bool
    threshold: float
    feature_prep_ms: float | None
    temp_infer_ms: float | None
    precip_infer_ms: float | None
    total_request_ms: float | None
    input_summary: dict[str, float | None]
    components: list[ComponentOutputRecord] = field(default_factory=list)
    run_id: str | None = None
    created_at_utc: str | None = None


@dataclass(frozen=True)
class DriftThresholds:
    psi_warning: float = 0.15
    psi_critical: float = 0.25
    ks_warning: float = 0.15
    ks_critical: float = 0.25
    oor_warning: float = 0.02
    oor_critical: float = 0.05
    missing_warning: float = 0.01
    missing_critical: float = 0.05


@dataclass(frozen=True)
class PerformanceThresholds:
    temp_rmse_warning_c: float = 2.2
    temp_rmse_critical_c: float = 3.0
    temp_mae_warning_c: float = 1.7
    temp_mae_critical_c: float = 2.4
    rain_brier_warning: float = 0.15
    rain_brier_critical: float = 0.22
    min_evaluated_for_perf_alert: int = 24
