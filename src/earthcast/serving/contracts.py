"""Canonical meteorological input/output contracts and geographical bounds for Antalya."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

REQUIRED_HISTORY_HOURS: Final[int] = 169  # t-168 .. t inclusive
REQUIRED_REGIONAL_LOOKBACK_HOURS: Final[int] = 12
FORECAST_HORIZON_HOURS: Final[int] = 24
RAIN_ACCUMULATION_THRESHOLD_MM: Final[float] = 1.0
PRECIPITATION_FROZEN_THRESHOLD: Final[float] = 0.4

ANTALYA_NAME: Final[str] = "Antalya"
ANTALYA_LAT: Final[float] = 37.00
ANTALYA_LON: Final[float] = 30.75
GRID_HEIGHT: Final[int] = 9
GRID_WIDTH: Final[int] = 9
GRID_SPACING_DEG: Final[float] = 0.25
EXPECTED_LATITUDES_N_TO_S: Final[tuple[float, ...]] = tuple(round(38.00 - 0.25 * i, 4) for i in range(9))
EXPECTED_LONGITUDES_W_TO_E: Final[tuple[float, ...]] = tuple(round(29.75 + 0.25 * j, 4) for j in range(9))

CANONICAL_LEGACY_RAW_COLUMNS: Final[tuple[str, ...]] = (
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "pressure_msl",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
    "shortwave_radiation",
)

CANONICAL_REGIONAL_CHANNELS: Final[tuple[str, ...]] = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "pressure_msl",
    "wind_speed_10m",
    "wind_direction_sin",
    "wind_direction_cos",
    "cloud_cover",
    "shortwave_radiation",
)

CHANNEL_PHYSICAL_BOUNDS: Final[dict[str, tuple[float, float]]] = {
    "temperature_2m": (-60.0, 60.0),
    "dew_point_2m": (-70.0, 50.0),
    "relative_humidity_2m": (0.0, 105.0),
    "precipitation": (0.0, 500.0),
    "surface_pressure": (400.0, 1100.0),
    "pressure_msl": (850.0, 1100.0),
    "wind_speed_10m": (0.0, 250.0),
    "wind_direction_10m": (0.0, 360.0),
    "wind_direction_sin": (-1.01, 1.01),
    "wind_direction_cos": (-1.01, 1.01),
    "cloud_cover": (0.0, 100.0),
    "shortwave_radiation": (0.0, 1500.0),
}


@dataclass(frozen=True)
class ForecastPayloadOutput:
    forecast_origin_utc: str
    temperature_valid_at_utc: str
    temperature_celsius: float
    precipitation_probability: float
    precipitation_threshold: float
    predicted_rain: bool
    interval_start_utc: str
    interval_end_utc: str
    component_probabilities: dict[str, float]
    temperature_latency_ms: float
    precipitation_latency_ms: float
    feature_prep_ms: float
    aggregation_ms: float
    component_latencies_ms: dict[str, float]
    latest_observation_utc: str
