"""System metadata, geographical contract, and scientific limitations endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from earthcast.api.dependencies import get_config
from earthcast.serving.config import ServingConfig
from earthcast.serving.contracts import (
    ANTALYA_LAT,
    ANTALYA_LON,
    ANTALYA_NAME,
    CANONICAL_LEGACY_RAW_COLUMNS,
    CANONICAL_REGIONAL_CHANNELS,
    EXPECTED_LATITUDES_N_TO_S,
    EXPECTED_LONGITUDES_W_TO_E,
    FORECAST_HORIZON_HOURS,
    PRECIPITATION_FROZEN_THRESHOLD,
    RAIN_ACCUMULATION_THRESHOLD_MM,
    REQUIRED_HISTORY_HOURS,
    REQUIRED_REGIONAL_LOOKBACK_HOURS,
)

router = APIRouter(prefix="/api/v1", tags=["metadata"])


@router.get("/metadata")
async def get_metadata(config: ServingConfig = Depends(get_config)) -> dict[str, Any]:
    return {
        "app_version": config.app_version,
        "model_release": config.model_release,
        "api_schema_version": config.api_schema_version,
        "operational_status": "retrospective_model",
        "region": {
            "name": ANTALYA_NAME,
            "center_latitude": ANTALYA_LAT,
            "center_longitude": ANTALYA_LON,
            "grid_shape": [9, 9],
            "latitudes_north_to_south": list(EXPECTED_LATITUDES_N_TO_S),
            "longitudes_west_to_east": list(EXPECTED_LONGITUDES_W_TO_E),
        },
        "forecast_horizon_hours": FORECAST_HORIZON_HOURS,
        "input_requirements": {
            "required_legacy_history_hours": REQUIRED_HISTORY_HOURS,
            "required_regional_lookback_hours": REQUIRED_REGIONAL_LOOKBACK_HOURS,
            "legacy_channels": list(CANONICAL_LEGACY_RAW_COLUMNS),
            "regional_channels": list(CANONICAL_REGIONAL_CHANNELS),
        },
        "target_definitions": {
            "temperature": "Antalya DEM-adjusted 2m temperature at forecast_origin + 24h (Celsius)",
            "precipitation": f"Probability that accumulated precipitation over (t+1h .. t+24h) >= {RAIN_ACCUMULATION_THRESHOLD_MM} mm (frozen threshold {PRECIPITATION_FROZEN_THRESHOLD})",
        },
        "scientific_limitations": [
            "Trained on retrospective ERA5 reanalysis; timestamp causality does not establish real-time operational feed availability.",
            "Covers only the Antalya 9x9 regional domain; arbitrary coordinates are rejected.",
            "Precipitation output is binary exceedance probability, not millimeter rainfall regression.",
            "Does not compete with or replace operational NWP forecasting or emergency warning systems.",
        ],
    }
