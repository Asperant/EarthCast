"""Regional 9x9 ERA5 2023/2024 observation field visualization endpoints (never 2025 holdout)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query

from earthcast.api.dependencies import get_replay_provider
from earthcast.serving.contracts import (
    ANTALYA_LAT,
    ANTALYA_LON,
    EXPECTED_LATITUDES_N_TO_S,
    EXPECTED_LONGITUDES_W_TO_E,
    CANONICAL_REGIONAL_CHANNELS,
)
from earthcast.serving.replay import HistoricalReplayProvider, PERMITTED_REPLAY_END, PERMITTED_REPLAY_START

router = APIRouter(prefix="/api/v1/regional", tags=["regional"])

CHANNEL_METADATA: list[dict[str, Any]] = [
    {"id": "temperature_2m", "label": "2m Temperature", "unit": "C", "derived": False},
    {"id": "dew_point_2m", "label": "2m Dew Point", "unit": "C", "derived": False},
    {"id": "relative_humidity_2m", "label": "2m Relative Humidity", "unit": "%", "derived": False},
    {"id": "precipitation", "label": "Hourly Precipitation", "unit": "mm", "derived": False},
    {"id": "surface_pressure", "label": "Surface Pressure", "unit": "hPa", "derived": False},
    {"id": "pressure_msl", "label": "Mean Sea-Level Pressure", "unit": "hPa", "derived": False},
    {"id": "wind_speed_10m", "label": "10m Wind Speed", "unit": "km/h", "derived": False},
    {"id": "wind_direction_deg", "label": "10m Wind Direction (Derived)", "unit": "deg", "derived": True},
    {"id": "cloud_cover", "label": "Cloud Cover", "unit": "%", "derived": False},
    {"id": "shortwave_radiation", "label": "Shortwave Radiation", "unit": "W/m2", "derived": False},
]
_CHANNEL_MAP = {c["id"]: c for c in CHANNEL_METADATA}


def _extract_channel_grid(tensor_frame: np.ndarray, channel: str) -> np.ndarray:
    if channel == "wind_direction_deg":
        sin_idx = CANONICAL_REGIONAL_CHANNELS.index("wind_direction_sin")
        cos_idx = CANONICAL_REGIONAL_CHANNELS.index("wind_direction_cos")
        rad = np.arctan2(tensor_frame[sin_idx], tensor_frame[cos_idx])
        return (np.degrees(rad) + 360.0) % 360.0
    idx = CANONICAL_REGIONAL_CHANNELS.index(channel)
    return tensor_frame[idx]


@router.get("/channels")
async def get_regional_channels() -> dict[str, Any]:
    return {
        "grid_shape": [9, 9],
        "center": {"name": "Antalya", "latitude": ANTALYA_LAT, "longitude": ANTALYA_LON, "row": 4, "col": 4},
        "latitudes_n_to_s": list(EXPECTED_LATITUDES_N_TO_S),
        "longitudes_w_to_e": list(EXPECTED_LONGITUDES_W_TO_E),
        "permitted_range_utc": {
            "start": PERMITTED_REPLAY_START.isoformat(),
            "end": PERMITTED_REPLAY_END.isoformat(),
        },
        "field_notice": "ERA5 9x9 reanalysis observation field (not a spatial forecast map).",
        "channels": CHANNEL_METADATA,
    }


@router.get("/snapshot")
async def get_regional_snapshot(
    timestamp_utc: str = Query(default="2024-01-15T12:00:00Z"),
    channel: str = Query(default="temperature_2m"),
    replay: HistoricalReplayProvider = Depends(get_replay_provider),
) -> dict[str, Any]:
    if channel not in _CHANNEL_MAP:
        raise HTTPException(status_code=422, detail=f"Unsupported regional channel: {channel!r}")
    inp = replay.get_causal_inputs(timestamp_utc)
    frame = inp["regional_tensor"][-1]  # shape (11, 9, 9) at exact timestamp_utc
    grid = _extract_channel_grid(frame, channel)
    meta = _CHANNEL_MAP[channel]
    return {
        "timestamp_utc": inp["forecast_origin_utc"],
        "channel": meta,
        "latitudes_n_to_s": list(EXPECTED_LATITUDES_N_TO_S),
        "longitudes_w_to_e": list(EXPECTED_LONGITUDES_W_TO_E),
        "center_cell": {"row": 4, "col": 4, "latitude": ANTALYA_LAT, "longitude": ANTALYA_LON, "value": float(grid[4, 4])},
        "min_value": float(np.min(grid)),
        "max_value": float(np.max(grid)),
        "grid": [[round(float(v), 4) for v in row] for row in grid],
        "field_notice": "ERA5 9x9 reanalysis observation field (not a spatial forecast map).",
    }


@router.get("/history")
async def get_regional_history(
    end_timestamp_utc: str = Query(default="2024-01-15T12:00:00Z"),
    channel: str = Query(default="temperature_2m"),
    hours: int = Query(default=12, ge=1, le=12),
    replay: HistoricalReplayProvider = Depends(get_replay_provider),
) -> dict[str, Any]:
    if channel not in _CHANNEL_MAP:
        raise HTTPException(status_code=422, detail=f"Unsupported regional channel: {channel!r}")
    inp = replay.get_causal_inputs(end_timestamp_utc)
    ts_list = inp["regional_timestamps_utc"][-hours:]
    tensor = inp["regional_tensor"][-hours:]
    meta = _CHANNEL_MAP[channel]
    frames = []
    all_mins: list[float] = []
    all_maxs: list[float] = []
    for ts_iso, frame in zip(ts_list, tensor):
        grid = _extract_channel_grid(frame, channel)
        all_mins.append(float(np.min(grid)))
        all_maxs.append(float(np.max(grid)))
        frames.append(
            {
                "timestamp_utc": ts_iso,
                "center_value": float(grid[4, 4]),
                "grid": [[round(float(v), 4) for v in row] for row in grid],
            }
        )
    return {
        "end_timestamp_utc": inp["forecast_origin_utc"],
        "hours": len(frames),
        "channel": meta,
        "latitudes_n_to_s": list(EXPECTED_LATITUDES_N_TO_S),
        "longitudes_w_to_e": list(EXPECTED_LONGITUDES_W_TO_E),
        "center_cell": {"row": 4, "col": 4, "latitude": ANTALYA_LAT, "longitude": ANTALYA_LON},
        "global_min": min(all_mins),
        "global_max": max(all_maxs),
        "frames": frames,
        "field_notice": "ERA5 9x9 reanalysis observation field (not a spatial forecast map).",
    }
