"""Canonical configuration, variable definitions, and temporal guardrails for regional datasets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

MIN_ACQUISITION_DATE: date = date(2015, 1, 1)
MAX_ACQUISITION_DATE: date = date(2024, 12, 31)
HOLDOUT_START_DATE: date = date(2025, 1, 1)

DEFAULT_REGIONAL_RAW_DIR: Path = Path("data/regional/raw")
DEFAULT_REGIONAL_STORE_PATH: Path = Path("data/regional/era5_9x9_2015_2024.zarr")
DEFAULT_TASK11_REPORTS_DIR: Path = Path("reports/data/task11")

SUPPORTED_LOOKBACK_HOURS: tuple[int, ...] = (1, 6, 12, 24, 48, 72, 168)
PRIMARY_FORECAST_HORIZON_HOURS: int = 24


@dataclass(frozen=True)
class RegionalChannelSpec:
    """Metadata specification for one canonical dynamic meteorological tensor channel."""

    name: str
    units: str
    description: str
    source_open_meteo_var: str
    source_cds_short_name: str
    conversion_formula: str


CANONICAL_CHANNEL_SPECS: tuple[RegionalChannelSpec, ...] = (
    RegionalChannelSpec(
        name="temperature_2m",
        units="degC",
        description="Air temperature at 2 meters above ground",
        source_open_meteo_var="temperature_2m",
        source_cds_short_name="t2m",
        conversion_formula="Open-Meteo: degC direct; CDS: t2m_K - 273.15",
    ),
    RegionalChannelSpec(
        name="dew_point_2m",
        units="degC",
        description="Dew point temperature at 2 meters above ground",
        source_open_meteo_var="dew_point_2m",
        source_cds_short_name="d2m",
        conversion_formula="Open-Meteo: degC direct; CDS: d2m_K - 273.15",
    ),
    RegionalChannelSpec(
        name="relative_humidity_2m",
        units="percent",
        description="Relative humidity at 2 meters above ground",
        source_open_meteo_var="relative_humidity_2m",
        source_cds_short_name="derived_from_t2m_d2m",
        conversion_formula=(
            "Open-Meteo: percent direct; CDS derived (Alduchov-Eskridge Magnus): "
            "100 * exp(17.625*Td/(243.04+Td)) / exp(17.625*T/(243.04+T)), clipped to [0, 100]"
        ),
    ),
    RegionalChannelSpec(
        name="precipitation",
        units="mm/h",
        description="Hourly total precipitation (liquid water equivalent)",
        source_open_meteo_var="precipitation",
        source_cds_short_name="tp",
        conversion_formula="Open-Meteo: mm/h over preceding hour direct; CDS hourly ERA5: tp_m * 1000.0",
    ),
    RegionalChannelSpec(
        name="surface_pressure",
        units="hPa",
        description="Atmospheric pressure at surface level",
        source_open_meteo_var="surface_pressure",
        source_cds_short_name="sp",
        conversion_formula="Open-Meteo: hPa direct; CDS: sp_Pa / 100.0",
    ),
    RegionalChannelSpec(
        name="pressure_msl",
        units="hPa",
        description="Mean sea level atmospheric pressure",
        source_open_meteo_var="pressure_msl",
        source_cds_short_name="msl",
        conversion_formula="Open-Meteo: hPa direct; CDS: msl_Pa / 100.0",
    ),
    RegionalChannelSpec(
        name="wind_speed_10m",
        units="km/h",
        description="Horizontal wind speed at 10 meters above ground",
        source_open_meteo_var="wind_speed_10m",
        source_cds_short_name="u10,v10",
        conversion_formula="Open-Meteo: km/h direct; CDS: sqrt(u10^2 + v10^2) * 3.6",
    ),
    RegionalChannelSpec(
        name="wind_direction_sin",
        units="1",
        description="Sine of meteorological wind direction (coming from, radians)",
        source_open_meteo_var="wind_direction_10m",
        source_cds_short_name="u10,v10",
        conversion_formula=(
            "Open-Meteo: sin(deg2rad(wind_direction_10m)) with 0 on calm/missing; "
            "CDS calm-wind policy: 0.0 when hypot(u10, v10) < 1e-6 else sin(atan2(-u10, -v10))"
        ),
    ),
    RegionalChannelSpec(
        name="wind_direction_cos",
        units="1",
        description="Cosine of meteorological wind direction (coming from, radians)",
        source_open_meteo_var="wind_direction_10m",
        source_cds_short_name="u10,v10",
        conversion_formula=(
            "Open-Meteo: cos(deg2rad(wind_direction_10m)) with 1 on calm/0 deg; "
            "CDS calm-wind policy: 1.0 when hypot(u10, v10) < 1e-6 else cos(atan2(-u10, -v10))"
        ),
    ),
    RegionalChannelSpec(
        name="cloud_cover",
        units="percent",
        description="Total cloud cover fraction",
        source_open_meteo_var="cloud_cover",
        source_cds_short_name="tcc",
        conversion_formula="Open-Meteo: percent [0,100] direct; CDS: tcc_0_1 * 100.0",
    ),
    RegionalChannelSpec(
        name="shortwave_radiation",
        units="W/m2",
        description="Mean surface downward shortwave solar radiation flux",
        source_open_meteo_var="shortwave_radiation",
        source_cds_short_name="ssrd",
        conversion_formula=(
            "Open-Meteo: W/m2 preceding hourly average direct; "
            "CDS 1h accumulation interval (3600 s): ssrd_J_per_m2 / 3600.0"
        ),
    ),
)

CANONICAL_DYNAMIC_CHANNELS: tuple[str, ...] = tuple(spec.name for spec in CANONICAL_CHANNEL_SPECS)

OPEN_METEO_HOURLY_VARIABLES: tuple[str, ...] = (
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "precipitation",
    "surface_pressure",
    "pressure_msl",
    "wind_speed_10m",
    "wind_direction_10m",
    "cloud_cover",
    "shortwave_radiation",
)

CHANNEL_UNITS: dict[str, str] = {spec.name: spec.units for spec in CANONICAL_CHANNEL_SPECS}

PARTITION_RANGES_UTC: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {
    "train": (
        pd.Timestamp("2015-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2022-12-31 23:00:00", tz="UTC"),
    ),
    "dev": (
        pd.Timestamp("2023-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2023-12-31 23:00:00", tz="UTC"),
    ),
    "eval": (
        pd.Timestamp("2024-01-01 00:00:00", tz="UTC"),
        pd.Timestamp("2024-12-31 23:00:00", tz="UTC"),
    ),
}


def validate_permitted_date_range(start_date: date, end_date: date) -> None:
    """Validate that a regional acquisition range stays strictly inside 2015-01-01..2024-12-31.

    Raises PermissionError if any date enters the untouched 2025+ holdout period, before
    any provider connection or network request occurs.
    """
    if isinstance(start_date, datetime):
        start_date = start_date.date()
    if isinstance(end_date, datetime):
        end_date = end_date.date()
    if end_date < start_date:
        raise ValueError(f"end_date ({end_date}) must be >= start_date ({start_date})")
    if end_date >= HOLDOUT_START_DATE or start_date >= HOLDOUT_START_DATE:
        raise PermissionError(
            f"Forbidden acquisition range {start_date}..{end_date}: 2025+ regional holdout data must NEVER be requested."
        )
    if start_date < MIN_ACQUISITION_DATE:
        raise ValueError(
            f"start_date ({start_date}) precedes canonical acquisition start {MIN_ACQUISITION_DATE}"
        )


def validate_permitted_timestamps(timestamps: pd.DatetimeIndex) -> None:
    """Reject any timestamp outside [2015-01-01 00:00 UTC, 2024-12-31 23:00 UTC]."""
    if timestamps.tz is None:
        raise ValueError("Regional timestamps must be timezone-aware UTC")
    ts_utc = timestamps.tz_convert("UTC")
    if len(ts_utc) == 0:
        raise ValueError("Timestamp index cannot be empty")
    holdout_cutoff = pd.Timestamp("2025-01-01 00:00:00", tz="UTC")
    min_cutoff = pd.Timestamp("2015-01-01 00:00:00", tz="UTC")
    if bool((ts_utc >= holdout_cutoff).any()):
        raise PermissionError("Forbidden 2025+ timestamps detected in regional dataset")
    if bool((ts_utc < min_cutoff).any()):
        raise ValueError("Timestamps earlier than 2015-01-01 UTC detected")


def expected_hourly_steps(start_date: date, end_date: date) -> int:
    """Return exact expected UTC hourly observation count for inclusive date boundaries."""
    validate_permitted_date_range(start_date, end_date)
    start_ts = datetime(start_date.year, start_date.month, start_date.day, 0, 0, tzinfo=timezone.utc)
    end_ts = datetime(end_date.year, end_date.month, end_date.day, 23, 0, tzinfo=timezone.utc)
    return int((end_ts - start_ts).total_seconds() // 3600) + 1


def channel_spec_table() -> list[dict[str, Any]]:
    """Return serializable metadata list for all 11 canonical channels."""
    return [
        {
            "index": idx,
            "name": spec.name,
            "units": spec.units,
            "description": spec.description,
            "source_open_meteo_var": spec.source_open_meteo_var,
            "source_cds_short_name": spec.source_cds_short_name,
            "conversion_formula": spec.conversion_formula,
        }
        for idx, spec in enumerate(CANONICAL_CHANNEL_SPECS)
    ]
