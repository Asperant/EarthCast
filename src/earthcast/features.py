"""Leakage-safe hourly feature construction for ERA5 weather data."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from earthcast.config import HOURLY_VARIABLES

TEMPERATURE = "temperature_2m"
TARGET_PREFIX = "target_temperature_"
METADATA_COLUMNS = ("forecast_origin", "target_timestamp")


@dataclass(frozen=True)
class FeatureConfig:
    """Feature windows; every window is trailing and includes the origin hour."""

    horizon_hours: int = 24
    temperature_lags: tuple[int, ...] = (1, 3, 6, 12, 24, 48, 72, 168)
    weather_lags: tuple[int, ...] = (1, 6, 24, 72, 168)
    wind_direction_lags: tuple[int, ...] = (1, 6, 24)
    temperature_rolling_windows: tuple[int, ...] = (3, 6, 12, 24, 72, 168)
    precipitation_rolling_windows: tuple[int, ...] = (3, 6, 12, 24, 72, 168)
    trend_intervals: tuple[int, ...] = (3, 6, 24)

    def __post_init__(self) -> None:
        if self.horizon_hours < 1:
            raise ValueError("Forecast horizon must be at least one hour.")
        for name, values in asdict(self).items():
            if name == "horizon_hours":
                continue
            if not values or any(value < 1 for value in values):
                raise ValueError(f"{name} must contain positive hour values.")
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must not contain duplicate values.")

    @property
    def max_history_hours(self) -> int:
        values = (
            *self.temperature_lags,
            *self.weather_lags,
            *self.wind_direction_lags,
            *self.temperature_rolling_windows,
            *self.precipitation_rolling_windows,
            *self.trend_intervals,
        )
        # Pressure, humidity, wind, and cloud rolling summaries use a fixed 168 h window.
        return max(168, *values)

    @property
    def target_name(self) -> str:
        return f"{TARGET_PREFIX}{self.horizon_hours}h"


def validate_weather_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a UTC-normalized copy or fail on incomplete/irregular source data."""
    expected = ["timestamp", *(spec.api_name for spec in HOURLY_VARIABLES)]
    missing = [column for column in expected if column not in frame.columns]
    if missing:
        raise ValueError("Weather data is missing required columns: " + ", ".join(missing))

    data = frame.loc[:, expected].copy()
    original_timestamps = pd.to_datetime(data["timestamp"], errors="coerce")
    if not isinstance(original_timestamps.dtype, pd.DatetimeTZDtype):
        raise ValueError("Weather timestamps must include an explicit UTC timezone.")
    timestamps = original_timestamps.dt.tz_convert("UTC")
    if timestamps.isna().any():
        raise ValueError("Weather data contains invalid or missing timestamps.")
    index = pd.DatetimeIndex(timestamps, name="timestamp")
    if index.has_duplicates:
        raise ValueError("Weather data contains duplicate timestamps.")
    if not index.is_monotonic_increasing:
        raise ValueError("Weather timestamps must already be sorted in ascending order.")
    if len(index) > 1 and not (index[1:] - index[:-1] == pd.Timedelta(hours=1)).all():
        raise ValueError("Weather timestamps must form a continuous hourly UTC series.")

    data["timestamp"] = index
    for spec in HOURLY_VARIABLES:
        numeric = pd.to_numeric(data[spec.api_name], errors="coerce")
        values = numeric.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(
                f"{spec.api_name} contains missing, non-numeric, or infinite values; "
                "feature generation does not impute source data."
            )
        data[spec.api_name] = numeric.to_numpy()
    return data


def _season(month: int) -> str:
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    return "autumn"


def _build_features(
    frame: pd.DataFrame,
    config: FeatureConfig,
    *,
    include_targets: bool = True,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    data = validate_weather_frame(frame)
    timestamps = pd.DatetimeIndex(data["timestamp"], name="timestamp")
    series = {
        column: pd.Series(data[column].to_numpy(dtype=float), index=timestamps)
        for column in data.columns
        if column != "timestamp"
    }
    values: dict[str, pd.Series] = {}
    definitions: list[dict[str, Any]] = []

    unit_by_name = {spec.api_name: spec.unit for spec in HOURLY_VARIABLES}

    def add(
        name: str,
        value: pd.Series,
        source: str,
        transformation: str,
        units: str | None,
        history_hours: int = 0,
    ) -> None:
        values[name] = value.astype(float)
        definitions.append(
            {
                "feature_name": name,
                "source_variable": source,
                "transformation": transformation,
                "units": units,
                "historical_context_hours": int(history_hours),
                "forecast_time_availability": "At or before forecast origin t.",
            }
        )

    passthrough = (
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "precipitation",
        "surface_pressure",
        "pressure_msl",
        "wind_speed_10m",
        "cloud_cover",
        "shortwave_radiation",
    )
    for column in passthrough:
        temporal_note = (
            "Current value; preceding-hour accumulation/mean ending at t."
            if column in ("precipitation", "shortwave_radiation")
            else "Current ERA5 value at t."
        )
        add(column, series[column], column, temporal_note, unit_by_name[column])

    degrees = np.deg2rad(series["wind_direction_10m"] % 360.0)
    moving = series["wind_speed_10m"] > 0.0
    direction_sin = pd.Series(np.where(moving, np.sin(degrees), 0.0), index=timestamps)
    direction_cos = pd.Series(np.where(moving, np.cos(degrees), 0.0), index=timestamps)
    add(
        "wind_direction_sin",
        direction_sin,
        "wind_direction_10m",
        "Sine of direction in radians; set to zero for calm hours (wind speed = 0).",
        "1",
    )
    add(
        "wind_direction_cos",
        direction_cos,
        "wind_direction_10m",
        "Cosine of direction in radians; set to zero for calm hours (wind speed = 0).",
        "1",
    )

    for lag in config.temperature_lags:
        add(
            f"temperature_2m_lag_{lag}h",
            series[TEMPERATURE].shift(lag),
            TEMPERATURE,
            f"Value at exactly t-{lag} hours.",
            "°C",
            lag,
        )

    lagged_weather = (
        "relative_humidity_2m",
        "dew_point_2m",
        "surface_pressure",
        "pressure_msl",
        "wind_speed_10m",
        "precipitation",
        "cloud_cover",
    )
    for column in lagged_weather:
        for lag in config.weather_lags:
            add(
                f"{column}_lag_{lag}h",
                series[column].shift(lag),
                column,
                f"Value at exactly t-{lag} hours.",
                unit_by_name[column],
                lag,
            )

    for name, direction_series in (
        ("wind_direction_sin", direction_sin),
        ("wind_direction_cos", direction_cos),
    ):
        for lag in config.wind_direction_lags:
            add(
                f"{name}_lag_{lag}h",
                direction_series.shift(lag),
                "wind_direction_10m",
                f"Wind direction vector component at exactly t-{lag} hours.",
                "1",
                lag,
            )

    for window in config.temperature_rolling_windows:
        rolling = series[TEMPERATURE].rolling(window=window, min_periods=window, center=False)
        for statistic, values_for_stat in (
            ("mean", rolling.mean()),
            ("std", rolling.std(ddof=0)),
            ("min", rolling.min()),
            ("max", rolling.max()),
        ):
            add(
                f"temperature_2m_rolling_{statistic}_{window}h",
                values_for_stat,
                TEMPERATURE,
                f"Right-aligned trailing {window} observations through t; {statistic}.",
                "°C",
                window - 1,
            )

    for column in ("relative_humidity_2m", "dew_point_2m", "surface_pressure", "pressure_msl"):
        for window in (24, 168):
            rolling = series[column].rolling(window=window, min_periods=window, center=False)
            for statistic, values_for_stat in (("mean", rolling.mean()), ("std", rolling.std(ddof=0))):
                add(
                    f"{column}_rolling_{statistic}_{window}h",
                    values_for_stat,
                    column,
                    f"Right-aligned trailing {window} observations through t; {statistic}.",
                    unit_by_name[column],
                    window - 1,
                )

    for window in (24, 168):
        rolling = series["wind_speed_10m"].rolling(window=window, min_periods=window, center=False)
        for statistic, values_for_stat in (
            ("mean", rolling.mean()),
            ("std", rolling.std(ddof=0)),
            ("max", rolling.max()),
        ):
            add(
                f"wind_speed_10m_rolling_{statistic}_{window}h",
                values_for_stat,
                "wind_speed_10m",
                f"Right-aligned trailing {window} observations through t; {statistic}.",
                "km/h",
                window - 1,
            )

    for window in config.precipitation_rolling_windows:
        rolling_sum = series["precipitation"].rolling(
            window=window, min_periods=window, center=False
        ).sum()
        add(
            f"precipitation_rolling_sum_{window}h",
            rolling_sum,
            "precipitation",
            f"Sum of preceding-hour totals at timestamps t-{window - 1} through t.",
            "mm",
            window - 1,
        )

    for column in ("cloud_cover", "shortwave_radiation"):
        for window in ((24, 168) if column == "cloud_cover" else (24,)):
            rolling_mean = series[column].rolling(
                window=window, min_periods=window, center=False
            ).mean()
            add(
                f"{column}_rolling_mean_{window}h",
                rolling_mean,
                column,
                f"Right-aligned trailing {window} observations through t; mean.",
                unit_by_name[column],
                window - 1,
            )

    for interval in config.trend_intervals:
        add(
            f"temperature_change_{interval}h",
            series[TEMPERATURE] - series[TEMPERATURE].shift(interval),
            TEMPERATURE,
            f"Temperature at t minus temperature at t-{interval} hours.",
            "°C",
            interval,
        )
        for pressure in ("surface_pressure", "pressure_msl"):
            add(
                f"{pressure}_change_{interval}h",
                series[pressure] - series[pressure].shift(interval),
                pressure,
                f"Pressure at t minus pressure at t-{interval} hours.",
                "hPa",
                interval,
            )

    hour = timestamps.hour
    weekday = timestamps.dayofweek
    day_of_year = timestamps.dayofyear
    days_in_year = np.where(timestamps.is_leap_year, 366.0, 365.0)
    month = timestamps.month
    for name, raw, units in (
        ("hour_of_day", hour, "hour (UTC)"),
        ("day_of_week", weekday, "day (Monday=0)"),
        ("day_of_year", day_of_year, "day"),
        ("month", month, "month"),
    ):
        add(
            name,
            pd.Series(raw, index=timestamps),
            "forecast_origin",
            "Calendar value derived from UTC forecast origin.",
            units,
        )

    for name, raw, period in (
        ("hour_of_day", hour, 24.0),
        ("day_of_week", weekday, 7.0),
        ("month", month - 1, 12.0),
    ):
        angle = 2.0 * np.pi * raw / period
        add(
            f"{name}_sin",
            pd.Series(np.sin(angle), index=timestamps),
            "forecast_origin",
            f"Sine cyclic encoding with period {int(period)}.",
            "1",
        )
        add(
            f"{name}_cos",
            pd.Series(np.cos(angle), index=timestamps),
            "forecast_origin",
            f"Cosine cyclic encoding with period {int(period)}.",
            "1",
        )

    year_angle = 2.0 * np.pi * (day_of_year - 1) / days_in_year
    add(
        "day_of_year_sin",
        pd.Series(np.sin(year_angle), index=timestamps),
        "forecast_origin",
        "Sine annual cycle using 365 or 366 days for each UTC calendar year.",
        "1",
    )
    add(
        "day_of_year_cos",
        pd.Series(np.cos(year_angle), index=timestamps),
        "forecast_origin",
        "Cosine annual cycle using 365 or 366 days for each UTC calendar year.",
        "1",
    )

    seasons = np.array([_season(value) for value in month])
    for season_name in ("winter", "spring", "summer", "autumn"):
        add(
            f"season_{season_name}",
            pd.Series((seasons == season_name).astype(float), index=timestamps),
            "forecast_origin",
            f"One-hot indicator for meteorological {season_name}.",
            "0/1",
        )

    features = pd.DataFrame(values, index=timestamps)
    target_timestamps = timestamps + pd.Timedelta(hours=config.horizon_hours)
    if include_targets:
        temperature_lookup = pd.Series(
            series[TEMPERATURE].to_numpy(), index=timestamps, name=config.target_name
        )
        targets = temperature_lookup.reindex(target_timestamps)
        complete = features.notna().all(axis=1) & targets.notna().to_numpy()
        if not complete.any():
            raise ValueError("No rows have complete feature history and an exact future target.")
        selected = features.loc[complete].copy()
        selected.insert(0, "forecast_origin", selected.index)
        selected.insert(1, "target_timestamp", target_timestamps[complete])
        selected[config.target_name] = targets.to_numpy()[complete]
    else:
        complete = features.notna().all(axis=1)
        if not complete.any():
            raise ValueError("No rows have complete causal feature history.")
        selected = features.loc[complete].copy()
        selected.insert(0, "forecast_origin", selected.index)
        selected.insert(1, "target_timestamp", target_timestamps[complete])
    selected.reset_index(drop=True, inplace=True)
    return selected, definitions


def build_feature_frame(
    frame: pd.DataFrame,
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Build complete model rows and their exact future temperature targets."""
    return _build_features(frame, config or FeatureConfig(), include_targets=True)[0]


def build_inference_feature_frame(
    frame: pd.DataFrame,
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Build causal inference feature rows up to the latest observation without requiring future targets."""
    return _build_features(frame, config or FeatureConfig(), include_targets=False)[0]


def build_feature_manifest(config: FeatureConfig | None = None) -> dict[str, Any]:
    """Describe the deterministic feature definitions without fitting parameters."""
    config = config or FeatureConfig()
    sample = _manifest_sample(config)
    return {
        "target": {
            "name": config.target_name,
            "source_variable": TEMPERATURE,
            "units": "°C",
            "forecast_horizon_hours": config.horizon_hours,
            "alignment": "Exact UTC timestamp lookup at forecast_origin + horizon.",
        },
        "configuration": asdict(config),
        "maximum_historical_context_hours": config.max_history_hours,
        "feature_count": len(sample),
        "features": sample,
        "fitting_policy": "No scaling, imputation, or other dataset-fitted transform is applied.",
    }


def _manifest_sample(config: FeatureConfig) -> list[dict[str, Any]]:
    """Use a compact synthetic hourly frame to keep the manifest in sync with builders."""
    periods = config.max_history_hours + config.horizon_hours + 1
    timestamps = pd.date_range("2020-01-01", periods=periods, freq="h", tz="UTC")
    data: dict[str, Any] = {"timestamp": timestamps}
    for position, spec in enumerate(HOURLY_VARIABLES):
        if spec.api_name == "wind_direction_10m":
            data[spec.api_name] = np.full(len(timestamps), 180.0)
        elif spec.api_name == "relative_humidity_2m" or spec.api_name == "cloud_cover":
            data[spec.api_name] = np.full(len(timestamps), 50.0)
        elif spec.api_name == "precipitation" or spec.api_name == "shortwave_radiation":
            data[spec.api_name] = np.zeros(len(timestamps))
        elif spec.api_name == "wind_speed_10m":
            data[spec.api_name] = np.full(len(timestamps), 5.0)
        elif "pressure" in spec.api_name:
            data[spec.api_name] = np.full(len(timestamps), 1000.0)
        else:
            data[spec.api_name] = np.arange(len(timestamps), dtype=float) + position
    _, definitions = _build_features(pd.DataFrame(data), config)
    return definitions
