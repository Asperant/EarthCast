"""Causal runtime validation and feature preparation for EarthCast production serving."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from earthcast.features import build_inference_feature_frame
from earthcast.nn import compute_cyclic_calendar_encoding
from earthcast.serving.contracts import (
    ANTALYA_LAT,
    ANTALYA_LON,
    CANONICAL_LEGACY_RAW_COLUMNS,
    CANONICAL_REGIONAL_CHANNELS,
    CHANNEL_PHYSICAL_BOUNDS,
    EXPECTED_LATITUDES_N_TO_S,
    EXPECTED_LONGITUDES_W_TO_E,
    GRID_HEIGHT,
    GRID_WIDTH,
    REQUIRED_HISTORY_HOURS,
    REQUIRED_REGIONAL_LOOKBACK_HOURS,
)
from earthcast.serving.errors import (
    InputValidationError,
    MissingHistoryError,
    RequestTooLargeError,
    UnsupportedRegionError,
)
from earthcast.serving.preprocessing import FrozenBundlePreprocessor

MAX_SUPPLIED_HOURLY_STEPS = 720


@dataclass(frozen=True)
class PreparedInferenceInputs:
    forecast_origins_utc: pd.DatetimeIndex
    d140_std: np.ndarray  # (N, 140) float32
    regional_weather_std: np.ndarray  # (T_reg, 11, 9, 9) float32
    static_scaled: np.ndarray  # (3, 9, 9) float32
    cal_hourly: np.ndarray  # (T_reg, 4) float32
    origin_pos: np.ndarray  # (N,) int64 indexing regional_weather_std


def _parse_strict_utc_timestamps(raw_list: list[str], *, label: str, require_on_hour: bool = True) -> pd.DatetimeIndex:
    if not raw_list:
        raise InputValidationError(f"{label} cannot be empty.")
    parsed: list[pd.Timestamp] = []
    for item in raw_list:
        try:
            ts = pd.Timestamp(item)
        except Exception as exc:
            raise InputValidationError(f"Invalid timestamp in {label}: {item!r}") from exc
        if pd.isna(ts) or ts.tzinfo is None:
            raise InputValidationError(f"Timestamps in {label} must be explicit timezone-aware UTC/ISO8601 (got {item!r}).")
        ts_utc = ts.tz_convert("UTC")
        if require_on_hour and (ts_utc.minute != 0 or ts_utc.second != 0 or ts_utc.microsecond != 0):
            raise InputValidationError(f"Sub-hourly timestamps are not supported in {label}: {ts_utc.isoformat()}")
        parsed.append(ts_utc)
    return pd.DatetimeIndex(parsed)


def validate_antalya_region(
    *,
    latitude: float | None,
    longitude: float | None,
    latitudes: list[float] | None = None,
    longitudes: list[float] | None = None,
) -> None:
    for val, name in ((latitude, "latitude"), (longitude, "longitude")):
        if val is not None and not np.isfinite(float(val)):
            raise UnsupportedRegionError(f"Non-finite {name}: {val!r}")
    if latitude is not None and abs(float(latitude) - ANTALYA_LAT) > 1e-3:
        raise UnsupportedRegionError(f"Unsupported center latitude {latitude}; expected Antalya {ANTALYA_LAT}.")
    if longitude is not None and abs(float(longitude) - ANTALYA_LON) > 1e-3:
        raise UnsupportedRegionError(f"Unsupported center longitude {longitude}; expected Antalya {ANTALYA_LON}.")
    if latitudes is not None:
        if len(latitudes) != GRID_HEIGHT or any((not np.isfinite(float(a))) or abs(float(a) - b) > 1e-3 for a, b in zip(latitudes, EXPECTED_LATITUDES_N_TO_S)):
            raise UnsupportedRegionError(f"Regional latitudes must match 9-point N->S Antalya grid {EXPECTED_LATITUDES_N_TO_S}.")
    if longitudes is not None:
        if len(longitudes) != GRID_WIDTH or any((not np.isfinite(float(a))) or abs(float(a) - b) > 1e-3 for a, b in zip(longitudes, EXPECTED_LONGITUDES_W_TO_E)):
            raise UnsupportedRegionError(f"Regional longitudes must match 9-point W->E Antalya grid {EXPECTED_LONGITUDES_W_TO_E}.")


def _validate_legacy_records(legacy_rows: list[dict[str, Any]], max_origin: pd.Timestamp) -> pd.DataFrame:
    if not legacy_rows:
        raise MissingHistoryError("Legacy single-cell meteorological history cannot be empty.")
    if len(legacy_rows) > MAX_SUPPLIED_HOURLY_STEPS:
        raise RequestTooLargeError(f"Legacy observation count {len(legacy_rows)} exceeds limit {MAX_SUPPLIED_HOURLY_STEPS}.")
    df = pd.DataFrame(legacy_rows)
    if "timestamp_utc" not in df.columns and "timestamp" in df.columns:
        df = df.rename(columns={"timestamp": "timestamp_utc"})
    if "timestamp_utc" not in df.columns:
        raise InputValidationError("Legacy observations must include 'timestamp_utc'.")
    for col in CANONICAL_LEGACY_RAW_COLUMNS:
        if col not in df.columns:
            raise InputValidationError(f"Missing required legacy observation channel: {col}")

    ts = _parse_strict_utc_timestamps([str(v) for v in df["timestamp_utc"].tolist()], label="legacy_observations")
    if ts.has_duplicates:
        raise InputValidationError("Duplicate timestamps detected in legacy observations.")
    df = df.assign(timestamp=ts).sort_values("timestamp").reset_index(drop=True)
    ts_sorted = pd.DatetimeIndex(df["timestamp"])
    if ts_sorted[-1] > max_origin:
        raise InputValidationError("Legacy observations contain timestamps after latest forecast_origin_utc (future leakage).")
    if ts_sorted[-1] < max_origin:
        raise MissingHistoryError(f"Legacy observations end at {ts_sorted[-1]}, before forecast_origin_utc {max_origin}.")
    if len(df) < REQUIRED_HISTORY_HOURS:
        raise MissingHistoryError(
            f"Insufficient legacy history: got {len(df)} hours, require >= {REQUIRED_HISTORY_HOURS} hours (t-168..t)."
        )

    for col in CANONICAL_LEGACY_RAW_COLUMNS:
        arr = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise InputValidationError(f"Non-finite values detected in legacy channel {col}.")
        lo, hi = CHANNEL_PHYSICAL_BOUNDS[col]
        if float(np.min(arr)) < lo or float(np.max(arr)) > hi:
            raise InputValidationError(f"Legacy channel {col} out of physical bounds [{lo}, {hi}].")
        df[col] = arr
    return df[["timestamp", *CANONICAL_LEGACY_RAW_COLUMNS]]


def _validate_regional_tensor(
    regional_timestamps_utc: list[str],
    regional_tensor: Any,
    max_origin: pd.Timestamp,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    if not regional_timestamps_utc:
        raise MissingHistoryError("Regional ERA5 timestamps cannot be empty.")
    if len(regional_timestamps_utc) > MAX_SUPPLIED_HOURLY_STEPS:
        raise RequestTooLargeError(f"Regional timestamp count {len(regional_timestamps_utc)} exceeds limit {MAX_SUPPLIED_HOURLY_STEPS}.")
    ts = _parse_strict_utc_timestamps([str(v) for v in regional_timestamps_utc], label="regional_timestamps_utc")
    if ts.has_duplicates:
        raise InputValidationError("Duplicate timestamps detected in regional observations.")

    arr = np.asarray(regional_tensor, dtype=np.float64)
    if arr.ndim != 4 or arr.shape[0] != len(ts) or arr.shape[1:] != (len(CANONICAL_REGIONAL_CHANNELS), GRID_HEIGHT, GRID_WIDTH):
        raise InputValidationError(
            f"Regional tensor must have shape (T, 11, 9, 9); got {arr.shape} for {len(ts)} timestamps."
        )
    if not ts.is_monotonic_increasing:
        order = np.argsort(ts.asi8)
        ts = ts[order]
        arr = arr[order]

    if not np.all(np.isfinite(arr)):
        raise InputValidationError("Non-finite values detected in regional weather tensor.")
    if ts[-1] > max_origin:
        raise InputValidationError("Regional observations contain timestamps after latest forecast_origin_utc (future leakage).")
    if ts[-1] < max_origin:
        raise MissingHistoryError(f"Regional observations end at {ts[-1]}, before forecast_origin_utc {max_origin}.")
    if len(ts) < REQUIRED_REGIONAL_LOOKBACK_HOURS:
        raise MissingHistoryError(
            f"Insufficient regional history: got {len(ts)} hours, require >= {REQUIRED_REGIONAL_LOOKBACK_HOURS}."
        )

    for ch_idx, ch_name in enumerate(CANONICAL_REGIONAL_CHANNELS):
        lo, hi = CHANNEL_PHYSICAL_BOUNDS[ch_name]
        ch_vals = arr[:, ch_idx, :, :]
        if float(np.min(ch_vals)) < lo or float(np.max(ch_vals)) > hi:
            raise InputValidationError(f"Regional channel {ch_name} out of physical bounds [{lo}, {hi}].")
    return ts, arr.astype(np.float32)


def prepare_causal_features_for_origins(
    *,
    preprocessor: FrozenBundlePreprocessor,
    legacy_rows: list[dict[str, Any]],
    regional_timestamps_utc: list[str],
    regional_tensor: Any,
    forecast_origins_utc: list[str],
) -> PreparedInferenceInputs:
    """Validate every batch origin independently and build causal features with zero future leakage."""
    req_origins = _parse_strict_utc_timestamps(forecast_origins_utc, label="forecast_origins_utc")
    if req_origins.has_duplicates:
        raise InputValidationError("Duplicate forecast_origins_utc are not permitted in a batch request.")

    max_origin = req_origins.max()
    legacy_df = _validate_legacy_records(legacy_rows, max_origin)
    reg_ts, reg_raw = _validate_regional_tensor(regional_timestamps_utc, regional_tensor, max_origin)

    leg_ts_idx = pd.DatetimeIndex(legacy_df["timestamp"])
    leg_pos_map = {t: i for i, t in enumerate(leg_ts_idx)}
    reg_pos_map = {t: i for i, t in enumerate(reg_ts)}

    # Independently validate complete contiguous t-168..t legacy & t-11..t regional history for EVERY origin
    sel_reg_idx: list[int] = []
    d140_rows: list[np.ndarray] = []
    for org in req_origins:
        if org not in leg_pos_map:
            raise MissingHistoryError(f"Missing legacy observation at origin {org.isoformat()}.")
        l_pos = leg_pos_map[org]
        if l_pos < REQUIRED_HISTORY_HOURS - 1:
            raise MissingHistoryError(f"Insufficient legacy history before {org.isoformat()} (need 169h).")
        leg_win = legacy_df.iloc[l_pos - REQUIRED_HISTORY_HOURS + 1 : l_pos + 1]
        exp_leg = pd.date_range(org - pd.Timedelta(hours=REQUIRED_HISTORY_HOURS - 1), org, freq="h", tz="UTC")
        if not bool((pd.DatetimeIndex(leg_win["timestamp"]) == exp_leg).all()):
            raise MissingHistoryError(f"Legacy history has timestamp gaps inside [t-168h, t] for origin {org.isoformat()}.")

        if org not in reg_pos_map:
            raise MissingHistoryError(f"Missing regional observation at origin {org.isoformat()}.")
        r_pos = reg_pos_map[org]
        if r_pos < REQUIRED_REGIONAL_LOOKBACK_HOURS - 1:
            raise MissingHistoryError(f"Insufficient regional history before {org.isoformat()} (need 12h).")
        exp_reg = pd.date_range(org - pd.Timedelta(hours=REQUIRED_REGIONAL_LOOKBACK_HOURS - 1), org, freq="h", tz="UTC")
        if not bool((reg_ts[r_pos - REQUIRED_REGIONAL_LOOKBACK_HOURS + 1 : r_pos + 1] == exp_reg).all()):
            raise MissingHistoryError(f"Regional history has timestamp gaps inside [t-11h, t] for origin {org.isoformat()}.")

        # Compute causal 140F strictly from <= org window so later origins never affect earlier features
        feat_one = build_inference_feature_frame(leg_win)
        if len(feat_one) != 1 or pd.Timestamp(feat_one["forecast_origin"].iloc[0]) != org:
            raise MissingHistoryError(f"Failed causal 140F construction for origin {org.isoformat()}.")
        d140_rows.append(feat_one[list(preprocessor.d140_cols)].to_numpy(dtype=np.float64)[0])
        sel_reg_idx.append(r_pos)

    d140_std = preprocessor.transform_tabular_140(np.stack(d140_rows, axis=0))
    w_std = preprocessor.transform_regional(reg_raw)
    cal_hourly = compute_cyclic_calendar_encoding(reg_ts)

    return PreparedInferenceInputs(
        forecast_origins_utc=req_origins,
        d140_std=d140_std,
        regional_weather_std=w_std,
        static_scaled=preprocessor.static_scaled,
        cal_hourly=cal_hourly,
        origin_pos=np.asarray(sel_reg_idx, dtype=np.int64),
    )
