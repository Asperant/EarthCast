"""Chunked Xarray-compatible Zarr storage and static feature management for regional weather."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from datetime import date
from pathlib import Path
from typing import Any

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
from earthcast.regional.download import read_raw_partition
from earthcast.regional.grid import RegionalGridConfig

STATIC_FEATURE_CHANNELS: tuple[str, ...] = ("latitude", "longitude", "elevation_m")


def _compute_dir_size_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            total += int((Path(root) / fname).stat().st_size)
    return total


def open_regional_xarray(store_path: Path) -> xr.Dataset:
    """Open chunked regional Zarr store via Xarray and enforce UTC / <2025 safety."""
    ds = xr.open_zarr(store_path, consolidated=True)
    ts_utc = pd.DatetimeIndex(pd.to_datetime(ds["time"].values, utc=True))
    validate_permitted_timestamps(ts_utc)
    return ds


def open_regional_zarr_arrays(store_path: Path) -> tuple[zarr.Array, zarr.Array | None, pd.DatetimeIndex, dict[str, Any]]:
    """Open Zarr arrays directly for fast low-overhead window slicing."""
    root = zarr.open_group(str(store_path), mode="r")
    weather_arr = root["weather"]
    static_arr = root["static_features"] if "static_features" in root else None
    time_ns = np.asarray(root["time"][:], dtype="datetime64[ns]")
    # Validate Xarray/CF time units if stored as integer offsets
    time_attrs = dict(root["time"].attrs)
    if np.issubdtype(root["time"].dtype, np.integer) and "units" in time_attrs:
        ds = xr.open_zarr(store_path, consolidated=True)
        ts_utc = pd.DatetimeIndex(pd.to_datetime(ds["time"].values, utc=True))
        attrs = dict(ds.attrs)
        ds.close()
    else:
        ts_utc = pd.DatetimeIndex(pd.to_datetime(time_ns, utc=True))
        attrs = dict(root.attrs)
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
) -> dict[str, Any]:
    """Write validated regional weather tensor and static features into a chunked Xarray Zarr store."""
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
        },
    )

    compressor = Blosc(cname="zstd", clevel=5, shuffle=Blosc.BITSHUFFLE)
    eff_t_chunk = min(int(time_chunk), int(n_time))
    encoding = {
        "weather": {"chunks": (eff_t_chunk, n_ch, h, w), "compressor": compressor},
        "static_features": {"chunks": (len(STATIC_FEATURE_CHANNELS), h, w), "compressor": compressor},
    }

    tmp_store = store_path.with_name(f"{store_path.name}.tmp.{os.getpid()}")
    if tmp_store.exists():
        shutil.rmtree(tmp_store)
    t0 = time.perf_counter()
    ds.to_zarr(tmp_store, mode="w", consolidated=True, encoding=encoding, zarr_format=2)
    write_sec = time.perf_counter() - t0

    if store_path.exists():
        shutil.rmtree(store_path)
    store_path.parent.mkdir(parents=True, exist_ok=True)
    os.replace(tmp_store, store_path)

    disk_bytes = _compute_dir_size_bytes(store_path)
    uncompressed_bytes = int(tensor_f32.nbytes + static_arr.nbytes)
    # Deterministic fingerprint based on coordinate grid, timestamps, and sample digest
    h_digest = hashlib.sha256()
    h_digest.update(time_naive.tobytes())
    h_digest.update(tensor_f32[: min(24, n_time)].tobytes())
    h_digest.update(tensor_f32[-min(24, n_time) :].tobytes())
    h_digest.update(static_arr.tobytes())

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
        "store_fingerprint_sha256": h_digest.hexdigest(),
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
) -> dict[str, Any]:
    """Assemble verified downloaded raw partitions sequentially into a single Zarr store."""
    manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    grid = RegionalGridConfig.from_dict(manifest["grid_config"])
    start_d = date.fromisoformat(manifest["start_date"])
    end_d = date.fromisoformat(manifest["end_date"])
    validate_permitted_date_range(start_d, end_d)
    expected_full_steps = expected_hourly_steps(start_d, end_d)

    all_parts = sorted(
        manifest["partitions"].values(),
        key=lambda p: p["start_date"],
    )
    if not all_parts:
        raise ValueError(f"No partitions found in {raw_manifest_path}")

    completed_parts = [p for p in all_parts if p.get("status") == "completed"]
    if not completed_parts:
        raise RuntimeError(f"Zero completed partitions found in {raw_manifest_path}")
    if not allow_partial and len(completed_parts) != len(all_parts):
        incomplete_ids = [p.get("partition_id") for p in all_parts if p.get("status") != "completed"]
        raise RuntimeError(f"Incomplete partitions present: {incomplete_ids}")

    # Verify contiguous chronological prefix across completed_parts
    total_steps = sum(int(p["expected_steps"]) for p in completed_parts)
    if not allow_partial and total_steps != expected_full_steps:
        raise ValueError(f"Completed steps {total_steps} != expected full steps {expected_full_steps}")

    n_ch = len(CANONICAL_DYNAMIC_CHANNELS)
    tensor_f32 = np.empty((total_steps, n_ch, grid.grid_height, grid.grid_width), dtype=np.float32)
    all_times: list[pd.DatetimeIndex] = []
    static_elev: np.ndarray | None = None

    # Accumulate exact float64->float32 quantization statistics across partitions without holding all float64 at once
    q_max = np.zeros(n_ch, dtype=np.float64)
    q_sum_abs = np.zeros(n_ch, dtype=np.float64)
    q_sum_sq = np.zeros(n_ch, dtype=np.float64)
    q_count = 0

    cursor = 0
    for part in completed_parts:
        payload = read_raw_partition(Path(part["file_path"]))
        arr64, ts_utc, elev_hw, _ = open_meteo_payload_to_tensor(
            payload,
            grid,
            expected_steps=int(part["expected_steps"]),
        )
        if static_elev is None:
            static_elev = elev_hw
        else:
            if float(np.max(np.abs(static_elev - elev_hw))) > 1e-4:
                raise ValueError(f"Elevation mismatch across partitions in {part['partition_id']}")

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

    report = build_regional_zarr_store_from_arrays(
        store_path=store_path,
        tensor=tensor_f32,
        timestamps_utc=full_ts,
        grid=grid,
        elevation_hw=static_elev,
        time_chunk=time_chunk,
        provider_name=str(manifest.get("provider", "open_meteo_era5")),
        quantization_report=quant_report,
    )
    report["dataset_complete_for_planned_span"] = bool(total_steps == expected_full_steps)
    report["expected_full_steps"] = int(expected_full_steps)
    report["completed_partition_ids"] = [p["partition_id"] for p in completed_parts]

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
