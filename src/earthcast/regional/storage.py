"""Chunked Xarray-compatible Zarr storage, streaming full-content fingerprinting, and atomic publication."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from datetime import date
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import xarray as xr
import zarr
from numcodecs import Blosc

from earthcast.regional.config import (
    CANONICAL_DYNAMIC_CHANNELS,
    CHANNEL_UNITS,
    expected_hourly_steps,
    validate_permitted_date_range,
    validate_permitted_timestamps,
)
from earthcast.regional.conversion import compute_quantization_metrics, open_meteo_payload_to_tensor
from earthcast.regional.download import (
    _verify_raw_partition_before_reuse,
    build_partition_plan,
    read_raw_partition,
)
from earthcast.regional.grid import RegionalGridConfig

STATIC_FEATURE_CHANNELS: tuple[str, ...] = ("latitude", "longitude", "elevation_m")
FINGERPRINT_VERSION = "full_content_v2"
LEGACY_TASK11_1_FINGERPRINT_V1 = "6b4a7ea668f57bb68aec0ea0a64339d28019b22bdc36817cf6a7540ab84082fd"
FINGERPRINT_UPGRADE_REASON = (
    "full_content_v2 hashes actual stored Zarr latitude/longitude coordinate arrays rather than "
    "reconstructing them from grid metadata, ensuring stored coordinate corruption alters the digest."
)


def _compute_dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += int((Path(root) / fname).stat().st_size)
    return total


def _canonical_fingerprint_header(
    *,
    shape: tuple[int, ...],
    static_shape: tuple[int, ...],
    channel_names: tuple[str, ...],
    static_channel_names: tuple[str, ...],
    provider_name: str,
    grid: RegionalGridConfig,
) -> bytes:
    header = {
        "fingerprint_version": FINGERPRINT_VERSION,
        "dtype": "float32",
        "byte_order": "little_endian",
        "weather_shape": [int(x) for x in shape],
        "static_shape": [int(x) for x in static_shape],
        "channels": list(channel_names),
        "static_channels": list(static_channel_names),
        "provider": str(provider_name),
        "grid": {
            "center_lat": float(grid.center_lat),
            "center_lon": float(grid.center_lon),
            "grid_height": int(grid.grid_height),
            "grid_width": int(grid.grid_width),
            "lat_spacing": float(grid.lat_spacing),
            "lon_spacing": float(grid.lon_spacing),
        },
    }
    return (json.dumps(header, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")


def compute_full_content_fingerprint(
    *,
    weather_source: Any,
    static_array: np.ndarray,
    timestamps_utc: pd.DatetimeIndex,
    grid: RegionalGridConfig,
    latitudes: np.ndarray | None = None,
    longitudes: np.ndarray | None = None,
    provider_name: str = "open_meteo_era5",
    channel_names: tuple[str, ...] = CANONICAL_DYNAMIC_CHANNELS,
    static_channel_names: tuple[str, ...] = STATIC_FEATURE_CHANNELS,
    chunk_hours: int = 168,
) -> str:
    """Compute a deterministic streaming SHA-256 fingerprint across 100% of dataset bytes.

    Hashes canonical metadata, actual stored coordinate axes, all timestamps, all static
    features, and every dynamic observation streamed slice-by-slice without full copies.
    """
    n_time = int(weather_source.shape[0])
    static_f32 = np.ascontiguousarray(static_array, dtype="<f4")
    time_i64 = np.ascontiguousarray(timestamps_utc.tz_convert("UTC").asi8, dtype="<i8")
    lats_src = grid.latitudes if latitudes is None else latitudes
    lons_src = grid.longitudes if longitudes is None else longitudes
    lats_f64 = np.ascontiguousarray(lats_src, dtype="<f8")
    lons_f64 = np.ascontiguousarray(lons_src, dtype="<f8")

    h = hashlib.sha256()
    h.update(
        _canonical_fingerprint_header(
            shape=tuple(int(d) for d in weather_source.shape),
            static_shape=static_f32.shape,
            channel_names=channel_names,
            static_channel_names=static_channel_names,
            provider_name=provider_name,
            grid=grid,
        )
    )
    h.update(lats_f64.tobytes())
    h.update(lons_f64.tobytes())
    h.update(time_i64.tobytes())
    h.update(static_f32.tobytes())

    step = max(1, int(chunk_hours))
    for start in range(0, n_time, step):
        stop = min(start + step, n_time)
        block = np.ascontiguousarray(weather_source[start:stop], dtype="<f4")
        h.update(block.tobytes())
    return h.hexdigest()


def verify_zarr_stored_coordinates(
    store_path: Path,
    *,
    grid: RegionalGridConfig | None = None,
    atol: float = 1e-5,
    allow_partial: bool = True,
) -> dict[str, Any]:
    """Verify actual Zarr stored latitude/longitude arrays and static coordinate meshes against grid metadata."""
    _, static_arr, _, attrs = open_regional_zarr_arrays(store_path, allow_partial=allow_partial)
    g = grid or RegionalGridConfig.from_dict(json.loads(attrs["grid_config_json"]))
    ds = xr.open_zarr(store_path, consolidated=True)
    try:
        actual_lats = np.asarray(ds["latitude"].values, dtype=np.float64)
        actual_lons = np.asarray(ds["longitude"].values, dtype=np.float64)
    finally:
        ds.close()

    coord_report = g.verify_coordinates(actual_lats, actual_lons, atol=atol)
    if static_arr is not None:
        st_np = np.asarray(static_arr[:], dtype=np.float64)
        exp_lat2d, exp_lon2d = g.coordinate_mesh()
        if st_np.shape[0] < 2 or st_np.shape[1:] != (g.grid_height, g.grid_width):
            raise ValueError(f"Unexpected static_features shape {st_np.shape} for grid {(g.grid_height, g.grid_width)}")
        max_st_lat_err = float(np.max(np.abs(st_np[0] - exp_lat2d)))
        max_st_lon_err = float(np.max(np.abs(st_np[1] - exp_lon2d)))
        if max_st_lat_err > 1e-4 or max_st_lon_err > 1e-4:
            raise ValueError(
                f"Static feature coordinate mesh mismatch: lat_err={max_st_lat_err:.6g}, lon_err={max_st_lon_err:.6g}"
            )
        coord_report["static_coord_max_err_deg"] = float(max(max_st_lat_err, max_st_lon_err))
    return coord_report


def compute_zarr_full_content_fingerprint(store_path: Path, *, chunk_hours: int = 168) -> str:
    """Recompute streaming full-content SHA-256 fingerprint directly from saved Zarr data and coordinate arrays."""
    weather_arr, static_arr, ts_utc, attrs = open_regional_zarr_arrays(store_path, allow_partial=True)
    if static_arr is None:
        raise ValueError(f"Regional Zarr store missing static_features: {store_path}")
    grid = RegionalGridConfig.from_dict(json.loads(attrs["grid_config_json"]))
    ds = xr.open_zarr(store_path, consolidated=True)
    try:
        ch_names = tuple(str(c) for c in ds["channel"].values)
        st_names = tuple(str(c) for c in ds["static_channel"].values)
        actual_lats = np.asarray(ds["latitude"].values, dtype=np.float64)
        actual_lons = np.asarray(ds["longitude"].values, dtype=np.float64)
    finally:
        ds.close()
    return compute_full_content_fingerprint(
        weather_source=weather_arr,
        static_array=np.asarray(static_arr[:], dtype=np.float32),
        timestamps_utc=ts_utc,
        grid=grid,
        latitudes=actual_lats,
        longitudes=actual_lons,
        provider_name=str(attrs.get("provider", "open_meteo_era5")),
        channel_names=ch_names,
        static_channel_names=st_names,
        chunk_hours=chunk_hours,
    )


def _enforce_completeness_policy(attrs: dict[str, Any], *, allow_partial: bool, store_path: Path) -> None:
    is_complete = attrs.get("dataset_complete_for_planned_span", True)
    if isinstance(is_complete, str):
        is_complete = is_complete.lower() == "true"
    if not bool(is_complete) and not allow_partial:
        raise ValueError(
            f"Regional Zarr store '{store_path}' is marked partial (dataset_complete_for_planned_span=False); "
            "pass allow_partial=True explicitly for diagnostics only."
        )


def open_regional_xarray(store_path: Path, *, allow_partial: bool = False) -> xr.Dataset:
    """Open chunked regional Zarr store via Xarray and enforce UTC, <2025, and completeness policy."""
    ds = xr.open_zarr(store_path, consolidated=True)
    try:
        _enforce_completeness_policy(dict(ds.attrs), allow_partial=allow_partial, store_path=store_path)
        ts_utc = pd.DatetimeIndex(pd.to_datetime(ds["time"].values, utc=True))
        validate_permitted_timestamps(ts_utc)
        return ds
    except Exception:
        ds.close()
        raise


def open_regional_zarr_arrays(
    store_path: Path,
    *,
    allow_partial: bool = False,
) -> tuple[zarr.Array, zarr.Array | None, pd.DatetimeIndex, dict[str, Any]]:
    """Open Zarr arrays directly for fast low-overhead window slicing."""
    root = zarr.open_group(str(store_path), mode="r")
    weather_arr = root["weather"]
    static_arr = root["static_features"] if "static_features" in root else None
    time_ns = np.asarray(root["time"][:], dtype="datetime64[ns]")
    time_attrs = dict(root["time"].attrs)
    if np.issubdtype(root["time"].dtype, np.integer) and "units" in time_attrs:
        ds = xr.open_zarr(store_path, consolidated=True)
        ts_utc = pd.DatetimeIndex(pd.to_datetime(ds["time"].values, utc=True))
        attrs = dict(ds.attrs)
        ds.close()
    else:
        ts_utc = pd.DatetimeIndex(pd.to_datetime(time_ns, utc=True))
        attrs = dict(root.attrs)
    _enforce_completeness_policy(attrs, allow_partial=allow_partial, store_path=store_path)
    validate_permitted_timestamps(ts_utc)
    return weather_arr, static_arr, ts_utc, attrs


def build_regional_zarr_store_from_arrays(
    *,
    store_path: Path,
    tensor: np.ndarray,
    timestamps_utc: pd.DatetimeIndex,
    grid: RegionalGridConfig,
    elevation_hw: np.ndarray | None = None,
    time_chunk: int = 168,
    provider_name: str = "open_meteo_era5",
    quantization_report: dict[str, Any] | None = None,
    is_complete: bool = True,
    pre_publish_validator: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Safely write, validate, fingerprint, and atomically publish a chunked Xarray Zarr store."""
    validate_permitted_timestamps(timestamps_utc)
    n_time, n_ch, h, w = tensor.shape
    if n_ch != len(CANONICAL_DYNAMIC_CHANNELS):
        raise ValueError(f"Expected {len(CANONICAL_DYNAMIC_CHANNELS)} channels, got {n_ch}")
    if (h, w) != (grid.grid_height, grid.grid_width):
        raise ValueError(f"Expected spatial shape ({grid.grid_height}, {grid.grid_width}), got {(h, w)}")
    if len(timestamps_utc) != n_time:
        raise ValueError(f"Timestamps length {len(timestamps_utc)} != tensor time length {n_time}")

    quant = quantization_report or compute_quantization_metrics(tensor)
    tensor_f32 = np.asarray(tensor, dtype=np.float32)

    lat_2d, lon_2d = grid.coordinate_mesh()
    elev = np.asarray(elevation_hw, dtype=np.float32) if elevation_hw is not None else np.full((h, w), np.nan, dtype=np.float32)
    static_arr = np.stack([lat_2d.astype(np.float32), lon_2d.astype(np.float32), elev], axis=0)

    expected_fp = compute_full_content_fingerprint(
        weather_source=tensor_f32,
        static_array=static_arr,
        timestamps_utc=timestamps_utc,
        grid=grid,
        provider_name=provider_name,
        chunk_hours=time_chunk,
    )

    # Store naive UTC datetime64[ns] for clean Xarray CF/Zarr compatibility while documenting UTC explicitly
    time_naive = timestamps_utc.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")

    ds = xr.Dataset(
        data_vars={
            "weather": xr.DataArray(
                tensor_f32,
                dims=("time", "channel", "latitude", "longitude"),
                attrs={
                    "long_name": "Regional meteorological channels",
                    "channel_units_json": json.dumps(CHANNEL_UNITS),
                },
            ),
            "static_features": xr.DataArray(
                static_arr,
                dims=("static_channel", "latitude", "longitude"),
                attrs={
                    "long_name": "Static geographical grid metadata",
                    "land_sea_mask_status": "unavailable_without_cds_auth",
                },
            ),
        },
        coords={
            "time": xr.DataArray(time_naive, dims=("time",), attrs={"timezone": "UTC", "standard_name": "time"}),
            "channel": list(CANONICAL_DYNAMIC_CHANNELS),
            "static_channel": list(STATIC_FEATURE_CHANNELS),
            "latitude": xr.DataArray(grid.latitudes, dims=("latitude",), attrs={"units": "degrees_north", "orientation": "descending_north_to_south"}),
            "longitude": xr.DataArray(grid.longitudes, dims=("longitude",), attrs={"units": "degrees_east", "orientation": "ascending_west_to_east"}),
        },
        attrs={
            "provider": provider_name,
            "grid_config_json": json.dumps(grid.to_dict()),
            "holdout_2025_accessed": False,
            "dtype": "float32",
            "dataset_complete_for_planned_span": bool(is_complete),
            "fingerprint_type": "full_content_streaming_sha256",
            "fingerprint_version": FINGERPRINT_VERSION,
            "full_content_fingerprint_sha256": expected_fp,
            "previous_v1_fingerprint_provenance": LEGACY_TASK11_1_FINGERPRINT_V1,
        },
    )

    compressor = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    eff_t_chunk = min(int(time_chunk), int(n_time))
    encoding = {
        "weather": {"chunks": (eff_t_chunk, n_ch, h, w), "compressor": compressor},
        "static_features": {"chunks": (len(STATIC_FEATURE_CHANNELS), h, w), "compressor": compressor},
    }

    store_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_store = store_path.with_name(f"{store_path.name}.tmp.{os.getpid()}")
    backup_store = store_path.with_name(f"{store_path.name}.bak.{os.getpid()}")
    if tmp_store.exists():
        shutil.rmtree(tmp_store)
    if backup_store.exists():
        shutil.rmtree(backup_store)

    t0 = time.perf_counter()
    try:
        # 1. Build replacement store in temporary path
        ds.to_zarr(tmp_store, mode="w", consolidated=True, encoding=encoding, zarr_format=2)
        write_sec = time.perf_counter() - t0

        # 2. Validate stored coordinates & full-content fingerprint directly from disk BEFORE publishing
        verify_zarr_stored_coordinates(tmp_store, grid=grid, atol=1e-5, allow_partial=True)
        recomputed_fp = compute_zarr_full_content_fingerprint(tmp_store, chunk_hours=time_chunk)
        if recomputed_fp != expected_fp:
            raise ValueError(
                f"Zarr full-content fingerprint mismatch after write: {recomputed_fp} != {expected_fp}"
            )
        if pre_publish_validator is not None:
            pre_publish_validator(tmp_store)

        # 3. Publish atomically with explicit backup preservation & rollback on failure
        had_existing = store_path.exists()
        if had_existing:
            os.replace(store_path, backup_store)
        try:
            os.replace(tmp_store, store_path)
            ds_check = open_regional_xarray(store_path, allow_partial=not is_complete)
            ds_check.close()
        except Exception:
            if store_path.exists():
                shutil.rmtree(store_path, ignore_errors=True)
            if had_existing and backup_store.exists():
                os.replace(backup_store, store_path)
            raise
        if backup_store.exists():
            shutil.rmtree(backup_store)
    finally:
        if tmp_store.exists():
            shutil.rmtree(tmp_store, ignore_errors=True)

    disk_bytes = _compute_dir_size_bytes(store_path)
    uncompressed_bytes = int(tensor_f32.nbytes + static_arr.nbytes)

    return {
        "store_path": str(store_path),
        "format": "zarr_v2_xarray",
        "dims": {"time": int(n_time), "channel": int(n_ch), "latitude": int(h), "longitude": int(w)},
        "static_dims": {"static_channel": int(len(STATIC_FEATURE_CHANNELS)), "latitude": int(h), "longitude": int(w)},
        "static_channels": list(STATIC_FEATURE_CHANNELS),
        "land_sea_mask_available": False,
        "land_sea_mask_note": "Land-sea mask requires authenticated Copernicus CDS ERA5 invariant fields; not fabricated.",
        "chunks": {"weather": [eff_t_chunk, n_ch, h, w], "static_features": [len(STATIC_FEATURE_CHANNELS), h, w]},
        "compressor": "blosc_zstd_level5_bitshuffle",
        "dtype": "float32",
        "uncompressed_bytes": uncompressed_bytes,
        "compressed_disk_bytes": disk_bytes,
        "compression_ratio": float(uncompressed_bytes / max(1, disk_bytes)),
        "write_seconds": float(write_sec),
        "fingerprint_type": "full_content_streaming_sha256",
        "fingerprint_version": FINGERPRINT_VERSION,
        "full_content_fingerprint_sha256": expected_fp,
        "previous_v1_fingerprint_provenance": LEGACY_TASK11_1_FINGERPRINT_V1,
        "fingerprint_upgrade_reason": FINGERPRINT_UPGRADE_REASON,
        "dataset_complete_for_planned_span": bool(is_complete),
        "quantization_f64_to_f32": quant,
        "first_timestamp_utc": timestamps_utc[0].isoformat(),
        "last_timestamp_utc": timestamps_utc[-1].isoformat(),
    }


def build_regional_zarr_from_manifest(
    *,
    raw_manifest_path: Path,
    store_path: Path,
    reports_dir: Path | None = None,
    time_chunk: int = 168,
    allow_partial: bool = False,
    pre_publish_validator: Callable[[Path], None] | None = None,
) -> dict[str, Any]:
    """Revalidate raw partitions, verify full continuity, and safely publish a regional Zarr store."""
    manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("holdout_2025_accessed", False):
        raise PermissionError("Manifest unexpectedly indicates 2025 holdout access")

    grid = RegionalGridConfig.from_dict(manifest["grid_config"])
    start_d = date.fromisoformat(manifest["start_date"])
    end_d = date.fromisoformat(manifest["end_date"])
    granularity = str(manifest.get("granularity", "semi_annual"))
    validate_permitted_date_range(start_d, end_d)
    expected_full_steps = expected_hourly_steps(start_d, end_d)

    raw_dir = raw_manifest_path.parent
    planned = build_partition_plan(start_d, end_d, granularity=granularity)
    planned_by_id = {p.partition_id: p for p in planned}
    manifest_parts = manifest.get("partitions", {})
    if not manifest_parts:
        raise ValueError(f"No partitions found in {raw_manifest_path}")

    unexpected = set(manifest_parts.keys()) - set(planned_by_id.keys())
    if unexpected:
        raise ValueError(f"Unexpected partition IDs in manifest: {sorted(unexpected)}")

    completed_parts: list[tuple[Any, dict[str, Any]]] = []
    missing_ids: list[str] = []
    for spec in planned:
        part = manifest_parts.get(spec.partition_id)
        if part is None or part.get("status") != "completed":
            missing_ids.append(spec.partition_id)
            continue
        if missing_ids:
            # Disallow interior gaps even with allow_partial=True
            raise ValueError(
                f"Non-contiguous partition sequence: {spec.partition_id} completed after missing {missing_ids}"
            )
        part_file = Path(part["file_path"])
        _verify_raw_partition_before_reuse(
            raw_dir=raw_dir,
            part_file=part_file,
            prev=part,
            spec=spec,
            grid=grid,
            verify_payload_contents=False,
        )
        completed_parts.append((spec, part))

    if not completed_parts:
        raise RuntimeError(f"Zero completed partitions found in {raw_manifest_path}")
    if not allow_partial and missing_ids:
        raise RuntimeError(f"Incomplete or missing partitions present: {missing_ids}")

    total_steps = sum(int(spec.expected_steps) for spec, _ in completed_parts)
    if not allow_partial and total_steps != expected_full_steps:
        raise ValueError(f"Completed steps {total_steps} != expected full steps {expected_full_steps}")

    n_ch = len(CANONICAL_DYNAMIC_CHANNELS)
    tensor_f32 = np.empty((total_steps, n_ch, grid.grid_height, grid.grid_width), dtype=np.float32)
    all_times: list[pd.DatetimeIndex] = []
    static_elev: np.ndarray | None = None

    q_max = np.zeros(n_ch, dtype=np.float64)
    q_sum_abs = np.zeros(n_ch, dtype=np.float64)
    q_sum_sq = np.zeros(n_ch, dtype=np.float64)
    q_count = 0

    cursor = 0
    for spec, part in completed_parts:
        payload = read_raw_partition(Path(part["file_path"]))
        arr64, ts_utc, elev_hw, _ = open_meteo_payload_to_tensor(
            payload,
            grid,
            expected_steps=spec.expected_steps,
            expected_start_date=spec.start_date,
            expected_end_date=spec.end_date,
        )
        if static_elev is None:
            static_elev = elev_hw
        elif float(np.max(np.abs(static_elev - elev_hw))) > 1e-4:
            raise ValueError(f"Elevation mismatch across partitions in {spec.partition_id}")

        arr32 = arr64.astype(np.float32)
        diff = np.abs(arr64 - arr32.astype(np.float64))
        q_max = np.maximum(q_max, np.max(diff, axis=(0, 2, 3)))
        q_sum_abs += np.sum(diff, axis=(0, 2, 3))
        q_sum_sq += np.sum(diff ** 2, axis=(0, 2, 3))
        q_count += arr64.shape[0] * arr64.shape[2] * arr64.shape[3]

        steps_p = arr32.shape[0]
        tensor_f32[cursor : cursor + steps_p] = arr32
        cursor += steps_p
        all_times.append(ts_utc)
        del arr64, arr32

    if cursor != total_steps:
        raise ValueError(f"Assembled {cursor} steps != expected {total_steps}")

    full_ts = pd.DatetimeIndex(np.concatenate([t.asi8 for t in all_times]).astype("datetime64[ns]"), tz="UTC")
    validate_permitted_timestamps(full_ts)
    if len(full_ts) > 1:
        diffs = np.diff(full_ts.asi8) // 1_000_000_000
        if not bool(np.all(diffs == 3600)):
            raise ValueError("Assembled Zarr timestamps have missing hours or discontinuities across partitions")
    if not allow_partial:
        exp_first = pd.Timestamp(f"{start_d.isoformat()} 00:00:00", tz="UTC")
        exp_last = pd.Timestamp(f"{end_d.isoformat()} 23:00:00", tz="UTC")
        if full_ts[0] != exp_first or full_ts[-1] != exp_last:
            raise ValueError(f"Zarr coverage {full_ts[0]}..{full_ts[-1]} != planned {exp_first}..{exp_last}")

    per_ch_quant: dict[str, dict[str, float]] = {}
    for idx, ch in enumerate(CANONICAL_DYNAMIC_CHANNELS):
        per_ch_quant[ch] = {
            "max_abs_error": float(q_max[idx]),
            "mean_abs_error": float(q_sum_abs[idx] / max(1, q_count)),
            "rmse_error": float(np.sqrt(q_sum_sq[idx] / max(1, q_count))),
        }
    quant_report = {
        "overall_max_abs_error": float(np.max(q_max)),
        "overall_mean_abs_error": float(np.sum(q_sum_abs) / max(1, q_count * n_ch)),
        "per_channel": per_ch_quant,
    }

    is_complete = bool(total_steps == expected_full_steps and not missing_ids)
    report = build_regional_zarr_store_from_arrays(
        store_path=store_path,
        tensor=tensor_f32,
        timestamps_utc=full_ts,
        grid=grid,
        elevation_hw=static_elev,
        time_chunk=time_chunk,
        provider_name=str(manifest.get("provider", "open_meteo_era5")),
        quantization_report=quant_report,
        is_complete=is_complete,
        pre_publish_validator=pre_publish_validator,
    )
    report["expected_full_steps"] = int(expected_full_steps)
    report["completed_partition_ids"] = [spec.partition_id for spec, _ in completed_parts]
    report["missing_partition_ids"] = missing_ids

    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "storage-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        static_manifest = {
            "static_channels": list(STATIC_FEATURE_CHANNELS),
            "shape": [len(STATIC_FEATURE_CHANNELS), grid.grid_height, grid.grid_width],
            "elevation_source": "Open-Meteo ERA5 cell elevation with elevation=nan (native grid elevation)",
            "center_elevation_m": float(static_elev[grid.center_row, grid.center_col]) if static_elev is not None else None,
            "elevation_min_m": float(np.min(static_elev)) if static_elev is not None else None,
            "elevation_max_m": float(np.max(static_elev)) if static_elev is not None else None,
            "land_sea_mask": "unavailable_without_cds_auth",
        }
        (reports_dir / "static-feature-manifest.json").write_text(json.dumps(static_manifest, indent=2), encoding="utf-8")
    return report
