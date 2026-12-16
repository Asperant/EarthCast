"""Typed Pydantic v2 request and response schemas for EarthCast REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class LegacyObservationRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    timestamp_utc: str
    temperature_2m: float
    relative_humidity_2m: float
    dew_point_2m: float
    precipitation: float
    surface_pressure: float
    pressure_msl: float
    wind_speed_10m: float
    wind_direction_10m: float
    cloud_cover: float
    shortwave_radiation: float


class RegionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "Antalya"
    latitude: float = 37.00
    longitude: float = 30.75
    latitudes: list[float] | None = None
    longitudes: list[float] | None = None


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecast_origin_utc: str
    location: RegionSpec = Field(default_factory=RegionSpec)
    legacy_observations: list[LegacyObservationRow]
    regional_timestamps_utc: list[str]
    regional_weather: list[list[list[list[float]]]]  # (T, 11, 9, 9)
    provider: str = "supplied"
    dataset_type: str = "era5_compatible_observations"


class BatchForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecast_origins_utc: list[str]
    location: RegionSpec = Field(default_factory=RegionSpec)
    legacy_observations: list[LegacyObservationRow]
    regional_timestamps_utc: list[str]
    regional_weather: list[list[list[list[float]]]]  # (T, 11, 9, 9)
    provider: str = "supplied"
    dataset_type: str = "era5_compatible_observations"


class ReplayForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    forecast_origin_utc: str
    include_actuals: bool = False


class LocationResponse(BaseModel):
    name: str
    latitude: float
    longitude: float


class TemperatureForecastResponse(BaseModel):
    model_id: str
    prediction_celsius: float


class PrecipitationForecastResponse(BaseModel):
    model_id: str
    probability: float
    threshold: float
    predicted_rain: bool
    accumulation_threshold_mm: float
    interval_start_utc: str
    interval_end_utc: str


class DataSourceResponse(BaseModel):
    provider: str
    dataset_type: str
    source_provenance: Literal["verified_historical_replay", "user_supplied_unverified_source"]
    latest_observation_utc: str


class ForecastResponse(BaseModel):
    request_id: str
    model_release: str
    forecast_origin_utc: str
    temperature_valid_at_utc: str
    forecast_horizon_hours: int
    location: LocationResponse
    temperature: TemperatureForecastResponse
    precipitation: PrecipitationForecastResponse
    data_source: DataSourceResponse
    mode: Literal["historical_replay", "supplied_observations"]
    operational_status: Literal["retrospective_model"] = "retrospective_model"
    monitoring_status: Literal["recorded", "degraded", "not_recorded"] = "not_recorded"
    warnings: list[str] = Field(default_factory=list)
    processing_ms: float
    actual_observation: dict[str, Any] | None = None


class BatchForecastResponse(BaseModel):
    request_id: str
    model_release: str
    count: int
    forecasts: list[ForecastResponse]
    processing_ms: float


class ErrorResponse(BaseModel):
    request_id: str
    error_category: str
    message: str
    status_code: int
