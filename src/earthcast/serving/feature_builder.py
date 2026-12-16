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
from earthcast.serving.errors import InputValidationError, MissingHistoryError, UnsupportedRegionError
from earthcast.serving.preprocessing import FrozenBundlePreprocessor


@dataclass(frozen=True)
class PreparedInferenceInputs:
    forecast_origins_utc: pd.DatetimeIndex
    latest_observation_utc: pd.Timestamp
    d140_std: np.ndarray  # (N, 140) float32
    regional_weather_std: np.ndarray  # (T_reg, 11, 9, 9) float32
    static_scaled: np.ndarray  # (3, 9, 9) float32
    cal_hourly: np.ndarray  # (T_reg, 4) float32
    origin_pos: np.ndarray  # (N,) int64 indexing regional_weather_std


def validate_antalya_region(
    *,
    latitude: float | None,
    longitude: float | None,
    latitudes: list[float] | None = None,
    longitudes: list[float] | None = None,
) -> None:
    if latitude is not None and abs(float(latitude) - ANTALYA_LAT) > 1e-3:
        raise UnsupportedRegionError(f"Unsupported center latitude {latitude}; expected Antalya {ANTALYA_LAT}.")
    if longitude is not None and abs(float(longitude) - ANTALYA_LON) > 1e-3:
        raise UnsupportedRegionError(f"Unsupported center longitude {longitude}; expected Antalya {ANTALYA_LON}.")
    if latitudes is not None:
        if len(latitudes) != GRID_HEIGHT or any(abs(float(a) - b) > 1e-3 for a, b in zip(latitudes, EXPECTED_LATITUDES_N_TO_S)):
            raise UnsupportedRegionError(f"Regional latitudes must match 9-point N->S Antalya grid {EXPECTED_LATITUDES_N_TO_S}.")
    if longitudes is not None:
        if len(longitudes) != GRID_WIDTH or any(abs(float(a) - b) > 1e-3 for a, b in zip(longitudes, EXPECTED_LONGITUDES_W_TO_E)):
            raise UnsupportedRegionError(f"Regional longitudes must match 9-point W->E Antalya grid {EXPECTED_LONGITUDES_W_TO_E}.")


def _validate_legacy_records(legacy_rows: list[dict[str, Any]], origin_ts: pd.Timestamp) -> pd.DataFrame:
    if not legacy_rows:
        raise MissingHistoryError("Legacy single-cell meteorological history cannot be empty.")
    df = pd.DataFrame(legacy_rows)
    if "timestamp_utc" not in df.columns and "timestamp" in df.columns:
        df = df.rename(columns={"timestamp": "timestamp_utc"})
    if "timestamp_utc" not in df.columns:
        raise InputValidationError("Legacy observations must include 'timestamp_utc'.")
    for col in CANONICAL_LEGACY_RAW_COLUMNS:
        if col not in df.columns:
            raise InputValidationError(f"Missing required legacy observation channel: {col}")

    try:
        ts = pd.DatetimeIndex(pd.to_datetime(df["timestamp_utc"], utc=True))
    except Exception as exc:
        raise InputValidationError(f"Invalid legacy timestamp format: {exc}") from exc

    if ts.has_duplicates:
        raise InputValidationError("Duplicate timestamps detected in legacy observations.")
    df = df.assign(timestamp=ts).sort_values("timestamp").reset_index(drop=True)
    ts_sorted = pd.DatetimeIndex(df["timestamp"])
    if ts_sorted[-1] > origin_ts:
        raise InputValidationError("Legacy observations contain timestamps after forecast_origin_utc (future leakage).")
    if ts_sorted[-1] < origin_ts:
        raise MissingHistoryError(f"Legacy observations end at {ts_sorted[-1]}, before forecast_origin_utc {origin_ts}.")

    # Slice strictly <= origin_ts and verify >= 169 continuous hourly steps
    df = df.loc[ts_sorted <= origin_ts].reset_index(drop=True)
    if len(df) < REQUIRED_HISTORY_HOURS:
        raise MissingHistoryError(
            f"Insufficient legacy history: got {len(df)} hours, require >= {REQUIRED_HISTORY_HOURS} hours (t-168..t)."
        )
    tail_ts = pd.DatetimeIndex(df["timestamp"].iloc[-REQUIRED_HISTORY_HOURS:])
    if not bool((tail_ts[1:] - tail_ts[:-1] == pd.Timedelta(hours=1)).all()):
        raise MissingHistoryError("Legacy observation history must be continuous hourly UTC without gaps.")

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
    origin_ts: pd.Timestamp,
) -> tuple[pd.DatetimeIndex, np.ndarray]:
    if not regional_timestamps_utc:
        raise MissingHistoryError("Regional ERA5 timestamps cannot be empty.")
    try:
        ts = pd.DatetimeIndex(pd.to_datetime(regional_timestamps_utc, utc=True))
    except Exception as exc:
        raise InputValidationError(f"Invalid regional timestamp format: {exc}") from exc
    if ts.has_duplicates:
        raise InputValidationError("Duplicate timestamps detected in regional observations.")
    if not ts.is_monotonic_increasing:
        order = np.argsort(ts.asi8)
        ts = ts[order]
        arr = np.asarray(regional_tensor, dtype=np.float64)[order]
    else:
        arr = np.asarray(regional_tensor, dtype=np.float64)

    if arr.ndim != 4 or arr.shape[0] != len(ts) or arr.shape[1:] != (len(CANONICAL_REGIONAL_CHANNELS), GRID_HEIGHT, GRID_WIDTH):
        raise InputValidationError(
            f"Regional tensor must have shape (T, 11, 9, 9); got {arr.shape} for {len(ts)} timestamps."
        )
    if not np.all(np.isfinite(arr)):
        raise InputValidationError("Non-finite values detected in regional weather tensor.")
    if ts[-1] > origin_ts:
        raise InputValidationError("Regional observations contain timestamps after forecast_origin_utc (future leakage).")
    if ts[-1] < origin_ts:
        raise MissingHistoryError(f"Regional observations end at {ts[-1]}, before forecast_origin_utc {origin_ts}.")
    if len(ts) < REQUIRED_REGIONAL_LOOKBACK_HOURS:
        raise MissingHistoryError(
            f"Insufficient regional history: got {len(ts)} hours, require >= {REQUIRED_REGIONAL_LOOKBACK_HOURS}."
        )
    tail_ts = ts[-REQUIRED_REGIONAL_LOOKBACK_HOURS:]
    if not bool((tail_ts[1:] - tail_ts[:-1] == pd.Timedelta(hours=1)).all()):
        raise MissingHistoryError("Regional observation history must be continuous hourly UTC without gaps.")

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
    """Validate inputs and construct causal production features with zero fitting and zero future observations."""
    if not forecast_origins_utc:
        raise InputValidationError("At least one forecast_origin_utc is required.")
    try:
        req_origins = pd.DatetimeIndex(pd.to_datetime(forecast_origins_utc, utc=True))
    except Exception as exc:
        raise InputValidationError(f"Invalid forecast_origin_utc: {exc}") from exc

    max_origin = req_origins.max()
    legacy_df = _validate_legacy_records(legacy_rows, max_origin)
    reg_ts, reg_raw = _validate_regional_tensor(regional_timestamps_utc, regional_tensor, max_origin)

    # Causal 140F extraction WITHOUT future target columns
    feat_df = build_inference_feature_frame(legacy_df)
    feat_origins = pd.DatetimeIndex(feat_df["forecast_origin"])
    feat_map = {t: i for i, t in enumerate(feat_origins)}
    reg_map = {t: i for i, t in enumerate(reg_ts)}

    sel_feat_idx: list[int] = []
    sel_reg_idx: list[int] = []
    for org in req_origins:
        if org not in feat_map:
            raise MissingHistoryError(f"Missing 169h causal legacy history ending at {org.isoformat()}.")
        if org not in reg_map:
            raise MissingHistoryError(f"Missing regional observation at {org.isoformat()}.")
        pos_r = reg_map[org]
        if pos_r < REQUIRED_REGIONAL_LOOKBACK_HOURS - 1:
            raise MissingHistoryError(f"Missing 12h regional lookback ending at {org.isoformat()}.")
        sel_feat_idx.append(feat_map[org])
        sel_reg_idx.append(pos_r)

    raw_140 = feat_df.iloc[sel_feat_idx][list(preprocessor.d140_cols)].to_numpy(dtype=np.float64)
    d140_std = preprocessor.transform_tabular_140(raw_140)
    w_std = preprocessor.transform_regional(reg_raw)
    cal_hourly = compute_cyclic_calendar_encoding(reg_ts)

    return PreparedInferenceInputs(
        forecast_origins_utc=req_origins,
        latest_observation_utc=max_origin,
        d140_std=d140_std,
        regional_weather_std=w_std,
        static_scaled=preprocessor.static_scaled,
        cal_hourly=cal_hourly,
        origin_pos=np.asarray(sel_reg_idx, dtype=np.int64),
    )
