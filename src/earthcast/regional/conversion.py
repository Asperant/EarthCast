"""Meteorological unit conversions, tensor mapping, and precision diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from earthcast.regional.config import (
    CANONICAL_DYNAMIC_CHANNELS,
    OPEN_METEO_HOURLY_VARIABLES,
    validate_permitted_timestamps,
)
from earthcast.regional.grid import RegionalGridConfig


def kelvin_to_celsius(temp_k: np.ndarray | float) -> np.ndarray | float:
    """Convert Kelvin to degrees Celsius."""
    return temp_k - 273.15


def pascal_to_hpa(pressure_pa: np.ndarray | float) -> np.ndarray | float:
    """Convert Pascals to hectopascals (hPa)."""
    return pressure_pa / 100.0


def magnus_relative_humidity(temp_c: np.ndarray, dewpoint_c: np.ndarray) -> np.ndarray:
    """Derive 2m relative humidity (%) from T and Td (°C) via Alduchov-Eskridge (1996).

    Explicitly clips output to [0.0, 100.0] percent and assumes inputs are in degC.
    """
    t = np.asarray(temp_c, dtype=np.float64)
    td = np.asarray(dewpoint_c, dtype=np.float64)
    if np.any(t <= -243.0) or np.any(td <= -243.0):
        raise ValueError("Temperature out of valid Magnus formula domain (> -243 degC)")
    es = np.exp((17.625 * t) / (243.04 + t))
    e = np.exp((17.625 * td) / (243.04 + td))
    rh = 100.0 * (e / es)
    return np.clip(rh, 0.0, 100.0)


def uv_to_wind_speed_kmh(u10_ms: np.ndarray, v10_ms: np.ndarray) -> np.ndarray:
    """Compute 10m wind speed (km/h) from zonal u10 and meridional v10 (m/s)."""
    u = np.asarray(u10_ms, dtype=np.float64)
    v = np.asarray(v10_ms, dtype=np.float64)
    return np.hypot(u, v) * 3.6


def uv_to_wind_direction_deg(
    u10_ms: np.ndarray,
    v10_ms: np.ndarray,
    calm_threshold_ms: float = 1e-6,
) -> np.ndarray:
    """Compute meteorological wind direction in degrees [0, 360) from u10, v10 (m/s).

    Deterministic calm-wind policy: whenever hypot(u10, v10) < calm_threshold_ms,
    direction defaults to 0.0 degrees (North, sin=0.0, cos=1.0).
    """
    u = np.asarray(u10_ms, dtype=np.float64)
    v = np.asarray(v10_ms, dtype=np.float64)
    speed = np.hypot(u, v)
    deg = (np.rad2deg(np.arctan2(-u, -v)) + 360.0) % 360.0
    return np.where(speed < calm_threshold_ms, 0.0, deg)


def wind_direction_deg_to_sin_cos(
    wind_dir_deg: np.ndarray,
    wind_speed: np.ndarray | None = None,
    calm_threshold: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode wind direction (degrees) into dimensionless (sin, cos) components.

    Deterministic calm-wind policy: when speed is below calm_threshold or direction
    is NaN during calm conditions, outputs (sin=0.0, cos=1.0).
    """
    deg = np.asarray(wind_dir_deg, dtype=np.float64)
    rad = np.deg2rad(np.nan_to_num(deg, nan=0.0))
    sin_v = np.sin(rad)
    cos_v = np.cos(rad)
    if wind_speed is not None:
        spd = np.asarray(wind_speed, dtype=np.float64)
        calm = spd < calm_threshold
        sin_v = np.where(calm, 0.0, sin_v)
        cos_v = np.where(calm, 1.0, cos_v)
    return sin_v, cos_v


def accumulated_precip_m_to_mmh(tp_m: np.ndarray, accumulation_hours: float = 1.0) -> np.ndarray:
    """Convert accumulated precipitation depth (m) over explicit interval into mm/h."""
    if accumulation_hours <= 0.0:
        raise ValueError(f"accumulation_hours must be positive, got {accumulation_hours}")
    return (np.asarray(tp_m, dtype=np.float64) * 1000.0) / float(accumulation_hours)


def accumulated_radiation_j_to_wm2(ssrd_j_m2: np.ndarray, accumulation_hours: float) -> np.ndarray:
    """Convert accumulated downward shortwave radiation (J/m2) into mean flux (W/m2)."""
    if accumulation_hours <= 0.0:
        raise ValueError(f"Explicit positive accumulation_hours is required, got {accumulation_hours}")
    return np.asarray(ssrd_j_m2, dtype=np.float64) / (3600.0 * float(accumulation_hours))


def compute_quantization_metrics(tensor_f64: np.ndarray, channel_names: tuple[str, ...] = CANONICAL_DYNAMIC_CHANNELS) -> dict[str, Any]:
    """Measure quantization error introduced by casting float64 meteorological channels to float32."""
    arr64 = np.asarray(tensor_f64, dtype=np.float64)
    arr32 = arr64.astype(np.float32)
    diff = np.abs(arr64 - arr32.astype(np.float64))
    per_channel: dict[str, dict[str, float]] = {}
    for idx, ch in enumerate(channel_names):
        ch_diff = diff[:, idx, :, :]
        ch_rmse = float(np.sqrt(np.mean(ch_diff ** 2)))
        per_channel[ch] = {
            "max_abs_error": float(np.max(ch_diff)),
            "mean_abs_error": float(np.mean(ch_diff)),
            "rmse_error": ch_rmse,
        }
    return {
        "overall_max_abs_error": float(np.max(diff)),
        "overall_mean_abs_error": float(np.mean(diff)),
        "per_channel": per_channel,
    }


def open_meteo_payload_to_tensor(
    payload: list[dict[str, Any]] | dict[str, Any],
    grid: RegionalGridConfig,
    *,
    expected_steps: int | None = None,
    expected_start_date: Any = None,
    expected_end_date: Any = None,
) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray, dict[str, Any]]:
    """Convert an Open-Meteo multi-point ERA5 archive payload into canonical float64 tensor.

    Returns:
        tensor_f64: shape (T, 11, H, W)
        timestamps_utc: DatetimeIndex (UTC, length T)
        elevation_hw: shape (H, W) elevation in meters returned by Open-Meteo
        metadata: coordinate verification and source provenance dictionary
    """
    items = [payload] if isinstance(payload, dict) else list(payload)
    if len(items) != grid.n_cells:
        raise ValueError(f"Expected {grid.n_cells} spatial point responses, got {len(items)}")

    expected_pts = list(grid.iter_points_row_major())
    first_hourly = items[0].get("hourly")
    if not isinstance(first_hourly, dict) or "time" not in first_hourly:
        raise ValueError("Missing hourly.time in Open-Meteo response")

    raw_times = first_hourly["time"]
    timestamps_utc = pd.DatetimeIndex(pd.to_datetime(raw_times, utc=True, format="ISO8601"))
    validate_permitted_timestamps(timestamps_utc)

    n_times = len(timestamps_utc)
    if expected_steps is not None and n_times != expected_steps:
        raise ValueError(f"Expected {expected_steps} timestamps, got {n_times}")
    if expected_start_date is not None:
        exp_start_ts = pd.Timestamp(f"{expected_start_date} 00:00:00", tz="UTC")
        if timestamps_utc[0] != exp_start_ts:
            raise ValueError(
                f"Partition start timestamp {timestamps_utc[0].isoformat()} != expected {exp_start_ts.isoformat()}"
            )
    if expected_end_date is not None:
        exp_end_ts = pd.Timestamp(f"{expected_end_date} 23:00:00", tz="UTC")
        if timestamps_utc[-1] != exp_end_ts:
            raise ValueError(
                f"Partition end timestamp {timestamps_utc[-1].isoformat()} != expected {exp_end_ts.isoformat()}"
            )
    if not timestamps_utc.is_monotonic_increasing or timestamps_utc.has_duplicates:
        raise ValueError("Returned Open-Meteo timestamps must be strictly increasing with no duplicates")
    if n_times > 1:
        diffs = np.diff(timestamps_utc.asi8) // 1_000_000_000
        if not bool(np.all(diffs == 3600)):
            raise ValueError("Open-Meteo timestamps contain non-hourly gaps")

    obs_lats = np.empty((grid.grid_height, grid.grid_width), dtype=np.float64)
    obs_lons = np.empty((grid.grid_height, grid.grid_width), dtype=np.float64)
    elev_hw = np.empty((grid.grid_height, grid.grid_width), dtype=np.float64)
    tensor_f64 = np.empty((n_times, len(CANONICAL_DYNAMIC_CHANNELS), grid.grid_height, grid.grid_width), dtype=np.float64)

    for idx, (pt_resp, (r, c, req_lat, req_lon)) in enumerate(zip(items, expected_pts)):
        if "error" in pt_resp and pt_resp.get("error"):
            raise ValueError(f"Open-Meteo point error at ({req_lat}, {req_lon}): {pt_resp}")
        hourly = pt_resp.get("hourly", {})
        pt_times = hourly.get("time")
        if pt_times != raw_times:
            raise ValueError(f"Timestamp mismatch across spatial cells at index {idx} ({req_lat}, {req_lon})")

        obs_lats[r, c] = float(pt_resp["latitude"])
        obs_lons[r, c] = float(pt_resp["longitude"])
        elev_hw[r, c] = float(pt_resp.get("elevation", np.nan))

        for var in OPEN_METEO_HOURLY_VARIABLES:
            if var not in hourly:
                raise ValueError(f"Missing variable {var!r} at cell index {idx}")

        temp = np.asarray(hourly["temperature_2m"], dtype=np.float64)
        dew = np.asarray(hourly["dew_point_2m"], dtype=np.float64)
        rh = np.asarray(hourly["relative_humidity_2m"], dtype=np.float64)
        precip = np.asarray(hourly["precipitation"], dtype=np.float64)
        sp = np.asarray(hourly["surface_pressure"], dtype=np.float64)
        msl = np.asarray(hourly["pressure_msl"], dtype=np.float64)
        wspd = np.asarray(hourly["wind_speed_10m"], dtype=np.float64)
        wdir = np.asarray(hourly["wind_direction_10m"], dtype=np.float64)
        wsin, wcos = wind_direction_deg_to_sin_cos(wdir, wspd)
        cloud = np.asarray(hourly["cloud_cover"], dtype=np.float64)
        rad = np.asarray(hourly["shortwave_radiation"], dtype=np.float64)

        channels_stacked = np.stack([temp, dew, rh, precip, sp, msl, wspd, wsin, wcos, cloud, rad], axis=1)
        if not np.all(np.isfinite(channels_stacked)):
            raise ValueError(f"Non-finite values found in Open-Meteo response at ({req_lat}, {req_lon})")
        tensor_f64[:, :, r, c] = channels_stacked

    # Check row/col coordinate consistency across columns and rows
    lat_1d = np.mean(obs_lats, axis=1)
    lon_1d = np.mean(obs_lons, axis=0)
    if float(np.max(np.abs(obs_lats - lat_1d[:, None]))) > 1e-4:
        raise ValueError("Returned latitudes vary along columns instead of forming a rectilinear grid")
    if float(np.max(np.abs(obs_lons - lon_1d[None, :]))) > 1e-4:
        raise ValueError("Returned longitudes vary along rows instead of forming a rectilinear grid")

    coord_meta = grid.verify_coordinates(lat_1d, lon_1d, atol=0.15)
    quant_meta = compute_quantization_metrics(tensor_f64)

    metadata = {
        "provider": "open_meteo_era5",
        "coordinate_verification": coord_meta,
        "observed_lat_2d": obs_lats.tolist(),
        "observed_lon_2d": obs_lons.tolist(),
        "elevation_m_2d": elev_hw.tolist(),
        "hourly_units": items[0].get("hourly_units", {}),
        "utc_offset_seconds": items[0].get("utc_offset_seconds", 0),
        "quantization_f64_to_f32": quant_meta,
        "derived_channels": ["wind_direction_sin", "wind_direction_cos"],
    }
    return tensor_f64, timestamps_utc, elev_hw, metadata


def cds_dataset_to_tensor(
    ds: Any,
    grid: RegionalGridConfig,
    *,
    accumulation_hours: float = 1.0,
) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray | None, dict[str, Any]]:
    """Convert an ERA5 single-level xarray.Dataset from CDS into canonical float64 tensor.

    Performs explicit unit conversions (K -> degC, Pa -> hPa, m -> mm/h, J/m2 -> W/m2,
    u10/v10 -> wind speed + calm-safe sin/cos, derived Magnus RH) and enforces N->S, W->E order.
    """
    time_dim = "valid_time" if "valid_time" in ds.coords else ("time" if "time" in ds.coords else None)
    if time_dim is None:
        raise ValueError("CDS dataset must include 'valid_time' or 'time' coordinate")
    lat_dim = "latitude" if "latitude" in ds.coords else "lat"
    lon_dim = "longitude" if "longitude" in ds.coords else "lon"

    # Sort latitude descending (N->S) and longitude ascending (W->E) explicitly
    ds_sorted = ds.sortby(lat_dim, ascending=False).sortby(lon_dim, ascending=True)
    obs_lats = np.asarray(ds_sorted[lat_dim].values, dtype=np.float64)
    obs_lons = np.asarray(ds_sorted[lon_dim].values, dtype=np.float64)
    coord_meta = grid.verify_coordinates(obs_lats, obs_lons, atol=0.05)

    timestamps_utc = pd.DatetimeIndex(pd.to_datetime(ds_sorted[time_dim].values, utc=True))
    validate_permitted_timestamps(timestamps_utc)

    required_vars = ("t2m", "d2m", "tp", "sp", "msl", "u10", "v10", "tcc", "ssrd")
    for v in required_vars:
        if v not in ds_sorted.data_vars:
            raise ValueError(f"Missing required ERA5 variable {v!r} in CDS dataset")

    t_c = kelvin_to_celsius(np.asarray(ds_sorted["t2m"].transpose(time_dim, lat_dim, lon_dim).values, dtype=np.float64))
    td_c = kelvin_to_celsius(np.asarray(ds_sorted["d2m"].transpose(time_dim, lat_dim, lon_dim).values, dtype=np.float64))
    rh = magnus_relative_humidity(t_c, td_c)
    precip = accumulated_precip_m_to_mmh(
        np.asarray(ds_sorted["tp"].transpose(time_dim, lat_dim, lon_dim).values, dtype=np.float64),
        accumulation_hours=accumulation_hours,
    )
    sp = pascal_to_hpa(np.asarray(ds_sorted["sp"].transpose(time_dim, lat_dim, lon_dim).values, dtype=np.float64))
    msl = pascal_to_hpa(np.asarray(ds_sorted["msl"].transpose(time_dim, lat_dim, lon_dim).values, dtype=np.float64))
    u10 = np.asarray(ds_sorted["u10"].transpose(time_dim, lat_dim, lon_dim).values, dtype=np.float64)
    v10 = np.asarray(ds_sorted["v10"].transpose(time_dim, lat_dim, lon_dim).values, dtype=np.float64)
    wspd = uv_to_wind_speed_kmh(u10, v10)
    wdir = uv_to_wind_direction_deg(u10, v10)
    wsin, wcos = wind_direction_deg_to_sin_cos(wdir, wspd)
    tcc = np.clip(np.asarray(ds_sorted["tcc"].transpose(time_dim, lat_dim, lon_dim).values, dtype=np.float64) * 100.0, 0.0, 100.0)
    rad = accumulated_radiation_j_to_wm2(
        np.asarray(ds_sorted["ssrd"].transpose(time_dim, lat_dim, lon_dim).values, dtype=np.float64),
        accumulation_hours=accumulation_hours,
    )

    tensor_f64 = np.stack([t_c, td_c, rh, precip, sp, msl, wspd, wsin, wcos, tcc, rad], axis=1)
    if not np.all(np.isfinite(tensor_f64)):
        raise ValueError("Non-finite values generated during CDS unit conversion")

    elev_hw: np.ndarray | None = None
    if "z" in ds_sorted.data_vars:
        # Geopotential m^2 s^-2 -> surface geometric elevation m (~ z / 9.80665)
        z_vals = np.asarray(ds_sorted["z"].values, dtype=np.float64)
        if z_vals.ndim == 3:
            z_vals = z_vals[0]
        elev_hw = z_vals / 9.80665

    metadata = {
        "provider": "cds_era5",
        "coordinate_verification": coord_meta,
        "quantization_f64_to_f32": compute_quantization_metrics(tensor_f64),
        "derived_channels": ["relative_humidity_2m", "wind_speed_10m", "wind_direction_sin", "wind_direction_cos"],
        "accumulation_hours": accumulation_hours,
    }
    return tensor_f64, timestamps_utc, elev_hw, metadata
