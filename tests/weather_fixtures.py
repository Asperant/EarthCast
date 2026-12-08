"""Small deterministic ERA5-shaped hourly frames for local tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from earthcast.config import HOURLY_VARIABLES


def weather_frame(
    periods: int,
    start: str = "2020-01-01T00:00:00Z",
) -> pd.DataFrame:
    timestamps = pd.date_range(start, periods=periods, freq="h", tz="UTC")
    step = np.arange(periods, dtype=float)
    data = {
        "timestamp": timestamps,
        "temperature_2m": 12.0 + np.sin(step / 24.0) + step / 1000.0,
        "relative_humidity_2m": 60.0 + 5.0 * np.sin(step / 18.0),
        "dew_point_2m": 8.0 + np.sin(step / 20.0),
        "precipitation": np.where(step % 24 == 0, 0.5, 0.0),
        "surface_pressure": 1000.0 + np.sin(step / 30.0),
        "pressure_msl": 1013.0 + np.cos(step / 30.0),
        "wind_speed_10m": 3.0 + np.abs(np.sin(step / 12.0)),
        "wind_direction_10m": (step * 15.0) % 360.0,
        "cloud_cover": 50.0 + 20.0 * np.sin(step / 15.0),
        "shortwave_radiation": np.maximum(0.0, 250.0 + 100.0 * np.sin(step / 24.0)),
    }
    return pd.DataFrame(data, columns=["timestamp", *(spec.api_name for spec in HOURLY_VARIABLES)])
