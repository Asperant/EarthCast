"""Persistent ML monitoring contracts, schemas, canonical input fingerprinting, and constants."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

SCHEMA_VERSION = 2

EXECUTION_MODES = frozenset({
    "historical_replay",
    "supplied_observations",
    "monitoring_replay",
    "synthetic_monitoring",
})

HISTORICAL_REPLAY_MODES = frozenset({"historical_replay", "monitoring_replay"})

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


def compute_causal_input_fingerprint(
    *,
    forecast_origin_utc: str,
    legacy_rows: list[dict[str, Any]],
    regional_timestamps_utc: list[str],
    regional_tensor: Any = None,
    channel_order: tuple[str, ...] | list[str] = (),
    preprocessing_sha256: str = "",
) -> str:
    """
    Compute full 64-char SHA-256 over canonical causal meteorological inputs,
    full regional tensor, timestamps, channel ordering, and preprocessing identity
    (never model predictions).
    """
    import numpy as np

    if regional_tensor is not None:
        arr = np.ascontiguousarray(np.asarray(regional_tensor, dtype=np.float32))
        regional_tensor_sha256 = hashlib.sha256(arr.tobytes()).hexdigest()
        regional_shape = list(arr.shape)
    else:
        regional_tensor_sha256 = ""
        regional_shape = []

    canonical = {
        "forecast_origin_utc": forecast_origin_utc,
        "legacy_rows": [
            {
                "timestamp_utc": str(r.get("timestamp_utc")),
                **{k: (round(float(r[k]), 6) if r.get(k) is not None else None) for k in sorted(r.keys()) if k != "timestamp_utc"},
            }
            for r in legacy_rows
        ],
        "regional_timestamps_utc": [str(t) for t in regional_timestamps_utc],
        "regional_tensor_shape": regional_shape,
        "regional_tensor_sha256": regional_tensor_sha256,
        "channel_order": list(channel_order),
        "preprocessing_sha256": str(preprocessing_sha256),
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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
    min_samples_for_drift: int = 24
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
