"""Configuration and variable definitions for historical weather downloads."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class VariableSpec:
    api_name: str
    label: str
    unit: str
    time_meaning: str
    minimum: float
    maximum: float


HOURLY_VARIABLES = (
    VariableSpec("temperature_2m", "Temperature at 2 m", "°C", "instant", -90, 60),
    VariableSpec("relative_humidity_2m", "Relative humidity at 2 m", "%", "instant", 0, 100),
    VariableSpec("dew_point_2m", "Dew point at 2 m", "°C", "instant", -100, 60),
    VariableSpec("precipitation", "Total precipitation", "mm", "preceding-hour sum", 0, 500),
    VariableSpec("surface_pressure", "Surface pressure", "hPa", "instant", 0, 1200),
    VariableSpec("pressure_msl", "Mean sea level pressure", "hPa", "instant", 0, 1200),
    VariableSpec("wind_speed_10m", "Wind speed at 10 m", "km/h", "instant", 0, 500),
    VariableSpec("wind_direction_10m", "Wind direction at 10 m", "°", "instant", 0, 360),
    VariableSpec("cloud_cover", "Total cloud cover", "%", "instant", 0, 100),
    VariableSpec(
        "shortwave_radiation",
        "Shortwave radiation",
        "W/m²",
        "preceding-hour mean",
        0,
        2000,
    ),
)


@dataclass(frozen=True)
class WeatherRequest:
    location: str
    latitude: float
    longitude: float
    start_date: date
    end_date: date
    model: str = "era5"
    timeout_seconds: float = 60.0
    max_retries: int = 3
    retry_backoff_seconds: float = 0.5

    def __post_init__(self) -> None:
        if not self.location.strip():
            raise ValueError("Location must not be empty.")
        if not -90 <= self.latitude <= 90:
            raise ValueError("Latitude must be between -90 and 90 degrees.")
        if not -180 <= self.longitude <= 180:
            raise ValueError("Longitude must be between -180 and 180 degrees.")
        if self.start_date > self.end_date:
            raise ValueError("Start date must be on or before end date.")
        if self.timeout_seconds <= 0:
            raise ValueError("Timeout must be greater than zero.")
        if self.max_retries < 0:
            raise ValueError("Maximum retries must not be negative.")
        if self.retry_backoff_seconds < 0:
            raise ValueError("Retry backoff must not be negative.")
        if self.model != "era5":
            raise ValueError("This project currently supports the consistent ERA5 model only.")


def iter_year_chunks(start: date, end: date):
    """Yield inclusive date ranges split at calendar-year boundaries."""
    if start > end:
        raise ValueError("Start date must be on or before end date.")

    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(end, date(chunk_start.year, 12, 31))
        yield chunk_start, chunk_end
        chunk_start = date(chunk_end.year + 1, 1, 1)


def expected_hour_count(start: date, end: date) -> int:
    """Return the number of UTC hourly timestamps in inclusive whole days."""
    return ((end - start).days + 1) * 24
