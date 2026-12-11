"""Lazy vectorized spatiotemporal window slicing `(B, T, C, H, W)` and verified hourly cache for Task 15."""

from __future__ import annotations

import hashlib
import json
import os
import time
import tracemalloc
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from earthcast.models.spatial_cnn import (
    StaticFeatureScaler,
    extract_spatial_crop,
)
from earthcast.regional.config import CANONICAL_DYNAMIC_CHANNELS, validate_permitted_timestamps
from earthcast.regional.grid import RegionalGridConfig
from earthcast.regional.normalization import RegionalChannelNormalizer
from earthcast.regional.storage import open_regional_zarr_arrays, verify_zarr_stored_coordinates
from earthcast.regional.temporal import _timestamps_sha256, validate_hourly_continuity_and_holdout

STATIC_FEATURE_NAMES: tuple[str, ...] = ("relative_latitude", "relative_longitude", "scaled_elevation")
SUPPORTED_SPATIOTEMPORAL_LOOKBACKS: tuple[int, ...] = (1, 6, 12, 24, 48)
SUPPORTED_SPATIAL_CROPS: tuple[int, ...] = (1, 3, 5, 9)


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(c.shape).encode("utf-8"))
    h.update(str(c.dtype).encode("utf-8"))
    h.update(c.tobytes())
    return h.hexdigest()


def _centered_crop_slices(height: int, width: int, crop_size: int) -> tuple[slice, slice]:
    if crop_size not in SUPPORTED_SPATIAL_CROPS and (crop_size < 1 or crop_size > min(height, width) or crop_size % 2 == 0):
        raise ValueError(f"Unsupported centered odd crop_size={crop_size} for grid ({height}, {width}).")
    if crop_size > min(height, width):
        raise ValueError(f"crop_size={crop_size} exceeds grid dimensions ({height}, {width}).")
    cy, cx = height // 2, width // 2
    half = crop_size // 2
    return slice(cy - half, cy + half + 1), slice(cx - half, cx + half + 1)


def append_static_to_spatiotemporal_batch(
    x_dyn: np.ndarray,
    static_scaled: np.ndarray | None,
    *,
    crop_size: int | None = None,
) -> np.ndarray:
    """Append pre-scaled static fields `(3, H, W)` to a `(B, T, C, H_c, W_c)` dynamic batch without refitting."""
    if static_scaled is None:
        return np.ascontiguousarray(x_dyn)
    if x_dyn.ndim != 5:
        raise ValueError(f"Expected 5D dynamic batch (B, T, C, H, W); got {x_dyn.shape}")
    b, t, _, h_c, w_c = x_dyn.shape
    c_sz = int(crop_size) if crop_size is not None else int(h_c)
    if c_sz != h_c or c_sz != w_c:
        raise ValueError(f"Dynamic spatial crop ({h_c}, {w_c}) != crop_size={c_sz}")
    st_crop = extract_spatial_crop(static_scaled[None, ...], c_sz)[0].astype(x_dyn.dtype, copy=False)
    st_broad = np.broadcast_to(st_crop[None, None, ...], (b, t, st_crop.shape[0], h_c, w_c))
    return np.ascontiguousarray(np.concatenate([x_dyn, st_broad], axis=2))


def slice_spatiotemporal_windows(
    hourly_weather: np.ndarray,
    origin_indices: np.ndarray,
    lookback_hours: int,
    *,
    crop_size: int = 9,
    static_scaled: np.ndarray | None = None,
    dtype: np.dtype[Any] | type = np.float32,
) -> np.ndarray:
    """Lazily slice causal `(B, T, C, H_c, W_c)` windows `X[t - T + 1 : t + 1]` without duplication."""
    if hourly_weather.ndim != 4:
        raise ValueError(f"Expected hourly_weather shape (N_hours, C, H, W); got {hourly_weather.shape}")
    t_len = int(lookback_hours)
    if t_len < 1:
        raise ValueError(f"lookback_hours must be >= 1; got {lookback_hours}")
    idx = np.asarray(origin_indices, dtype=np.int64)
    if len(idx) == 0:
        c_out = hourly_weather.shape[1] + (static_scaled.shape[0] if static_scaled is not None else 0)
        return np.empty((0, t_len, c_out, int(crop_size), int(crop_size)), dtype=dtype)
    if np.any(idx < (t_len - 1)) or np.any(idx >= len(hourly_weather)):
        raise ValueError(
            f"Origin indices out of causal bounds for T={t_len} and timeline len={len(hourly_weather)}."
        )

    n_h, _, h_full, w_full = hourly_weather.shape
    y_sl, x_sl = _centered_crop_slices(h_full, w_full, int(crop_size))
    offsets = np.arange(-t_len + 1, 1, dtype=np.int64)[None, :]
    win_idx = idx[:, None] + offsets  # (B, T)
    # Crop first along spatial axes when contiguous slice narrows memory bandwidth
    cropped_src = hourly_weather[:, :, y_sl, x_sl]
    dyn_batch = np.asarray(cropped_src[win_idx], dtype=dtype)
    if static_scaled is not None:
        return append_static_to_spatiotemporal_batch(dyn_batch, static_scaled, crop_size=int(crop_size))
    return np.ascontiguousarray(dyn_batch, dtype=dtype)


def save_spatiotemporal_hourly_cache(
    cache_dir: Path,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Atomically write verified normalized hourly weather & static cache to disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    w_std = np.ascontiguousarray(payload["weather_std"], dtype=np.float32)
    s_std = np.ascontiguousarray(payload["static_scaled"], dtype=np.float32)
    ts_ns = pd.DatetimeIndex(payload["timestamps"]).tz_convert("UTC").asi8
    if not np.isfinite(w_std).all() or not np.isfinite(s_std).all():
        raise ValueError("Cannot cache non-finite spatiotemporal arrays.")

    pid = os.getpid()
    w_tmp = cache_dir / f".weather_std.npy.tmp.{pid}.npy"
    s_tmp = cache_dir / f".static_scaled.npy.tmp.{pid}.npy"
    t_tmp = cache_dir / f".timestamps_ns.npy.tmp.{pid}.npy"
    m_tmp = cache_dir / f".metadata.json.tmp.{pid}"

    np.save(w_tmp, w_std, allow_pickle=False)
    np.save(s_tmp, s_std, allow_pickle=False)
    np.save(t_tmp, ts_ns, allow_pickle=False)

    w_dst = cache_dir / "weather_std.npy"
    s_dst = cache_dir / "static_scaled.npy"
    t_dst = cache_dir / "timestamps_ns.npy"
    os.replace(w_tmp, w_dst)
    os.replace(s_tmp, s_dst)
    os.replace(t_tmp, t_dst)

    meta = {
        "cache_version": "spatiotemporal_hourly_v1",
        "dataset_fingerprint": str(payload["dataset_fingerprint"]),
        "normalizer_config_fingerprint": str(payload["normalizer_config_fingerprint"]),
        "static_scaler_fingerprint": str(payload["static_scaler_fingerprint"]),
        "timestamps_sha256": str(payload["timestamps_sha256"]),
        "channel_names": list(payload["channel_names"]),
        "static_channel_names": list(payload["static_channel_names"]),
        "coordinate_orientation": dict(payload["coordinate_orientation"]),
        "weather_shape": [int(d) for d in w_std.shape],
        "weather_dtype": str(w_std.dtype),
        "static_shape": [int(d) for d in s_std.shape],
        "static_dtype": str(s_std.dtype),
        "weather_sha256": _sha256_file_stream(w_dst),
        "static_sha256": _sha256_file_stream(s_dst),
        "timestamps_file_sha256": _sha256_file_stream(t_dst),
        "holdout_2025_accessed": False,
    }
    m_tmp.write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(m_tmp, cache_dir / "metadata.json")
    return meta


def load_spatiotemporal_hourly_cache(
    cache_dir: Path,
    *,
    expected_dataset_fingerprint: str,
    expected_normalizer_fingerprint: str,
    expected_static_fingerprint: str | None = None,
    expected_timestamps_sha256: str,
    expected_channel_names: Sequence[str] = CANONICAL_DYNAMIC_CHANNELS,
) -> dict[str, Any]:
    """Load and cryptographically verify normalized hourly spatiotemporal cache."""
    meta_p = cache_dir / "metadata.json"
    w_p = cache_dir / "weather_std.npy"
    s_p = cache_dir / "static_scaled.npy"
    t_p = cache_dir / "timestamps_ns.npy"
    for p in (meta_p, w_p, s_p, t_p):
        if not p.exists():
            raise FileNotFoundError(f"Incomplete spatiotemporal cache: missing {p}")

    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    if meta.get("cache_version") != "spatiotemporal_hourly_v1":
        raise ValueError(f"Unsupported spatiotemporal cache version: {meta.get('cache_version')!r}")
    if meta.get("dataset_fingerprint") != expected_dataset_fingerprint:
        raise ValueError("Spatiotemporal cache dataset_fingerprint mismatch.")
    if meta.get("normalizer_config_fingerprint") != expected_normalizer_fingerprint:
        raise ValueError("Spatiotemporal cache normalizer_config_fingerprint mismatch.")
    if expected_static_fingerprint is not None and meta.get("static_scaler_fingerprint") != expected_static_fingerprint:
        raise ValueError("Spatiotemporal cache static_scaler_fingerprint mismatch.")
    if meta.get("timestamps_sha256") != expected_timestamps_sha256:
        raise ValueError("Spatiotemporal cache timestamps_sha256 mismatch.")
    if list(meta.get("channel_names", [])) != list(expected_channel_names):
        raise ValueError("Spatiotemporal cache dynamic channel ordering mismatch.")

    if _sha256_file_stream(w_p) != meta.get("weather_sha256"):
        raise ValueError("Spatiotemporal cache weather_std.npy checksum mismatch (corrupted cache).")
    if _sha256_file_stream(s_p) != meta.get("static_sha256"):
        raise ValueError("Spatiotemporal cache static_scaled.npy checksum mismatch (corrupted cache).")
    if _sha256_file_stream(t_p) != meta.get("timestamps_file_sha256"):
        raise ValueError("Spatiotemporal cache timestamps_ns.npy checksum mismatch (corrupted cache).")

    w_std = np.load(w_p, allow_pickle=False)
    s_std = np.load(s_p, allow_pickle=False)
    ts_ns = np.load(t_p, allow_pickle=False)
    if list(w_std.shape) != list(meta["weather_shape"]) or str(w_std.dtype) != str(meta["weather_dtype"]):
        raise ValueError("Spatiotemporal cache weather array shape/dtype mismatch.")
    if list(s_std.shape) != list(meta["static_shape"]) or str(s_std.dtype) != str(meta["static_dtype"]):
        raise ValueError("Spatiotemporal cache static array shape/dtype mismatch.")
    if not np.isfinite(w_std).all() or not np.isfinite(s_std).all():
        raise ValueError("Corrupted non-finite values found inside spatiotemporal cache.")

    ts_idx = pd.DatetimeIndex(pd.to_datetime(ts_ns, unit="ns", utc=True))
    validate_hourly_continuity_and_holdout(ts_idx)
    meta_sha = _sha256_file_stream(meta_p)
    return {
        "weather_std": np.ascontiguousarray(w_std, dtype=np.float32),
        "static_scaled": np.ascontiguousarray(s_std, dtype=np.float32),
        "timestamps": ts_idx,
        "timestamps_sha256": str(meta["timestamps_sha256"]),
        "dataset_fingerprint": str(meta["dataset_fingerprint"]),
        "normalizer_config_fingerprint": str(meta["normalizer_config_fingerprint"]),
        "static_scaler_fingerprint": str(meta["static_scaler_fingerprint"]),
        "channel_names": list(meta["channel_names"]),
        "static_channel_names": list(meta["static_channel_names"]),
        "coordinate_orientation": dict(meta["coordinate_orientation"]),
        "cache_metadata_sha256": meta_sha,
        "cache_weather_sha256": str(meta["weather_sha256"]),
    }


def build_or_load_spatiotemporal_hourly_cache(
    *,
    zarr_path: Path,
    normalizer: RegionalChannelNormalizer,
    cache_dir: Path,
    eval_only: bool = False,
    expected_static_scaler_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load verified hourly normalized `(N, 11, 9, 9)` & static `(3, 9, 9)` arrays, forbidding rebuilds when eval_only=True."""
    if eval_only and not (cache_dir / "metadata.json").exists():
        raise RuntimeError(f"eval_only=True requires a pre-built spatiotemporal cache at {cache_dir}; rebuilding during evaluation is forbidden.")
    w_zarr, s_zarr, ts_zarr, attrs = open_regional_zarr_arrays(zarr_path, allow_partial=False)
    store_fp = str(attrs["full_content_fingerprint_sha256"])
    grid = RegionalGridConfig.from_dict(json.loads(attrs["grid_config_json"]))
    verify_zarr_stored_coordinates(zarr_path, grid=grid, atol=1e-5, allow_partial=False)
    ts_idx = validate_hourly_continuity_and_holdout(ts_zarr)
    ts_sha = _timestamps_sha256(ts_idx)
    normalizer.validate_against_store(store_fingerprint=store_fp, grid_n_cells=81, require_canonical_train_period=True)
    norm_fp = hashlib.sha256(json.dumps(normalizer.to_dict(), sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()

    static_fp_expected: str | None = None
    if expected_static_scaler_state is not None:
        static_fp_expected = hashlib.sha256(
            json.dumps(expected_static_scaler_state, sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest()

    if eval_only:
        return load_spatiotemporal_hourly_cache(
            cache_dir,
            expected_dataset_fingerprint=store_fp,
            expected_normalizer_fingerprint=norm_fp,
            expected_static_fingerprint=static_fp_expected,
            expected_timestamps_sha256=ts_sha,
            expected_channel_names=CANONICAL_DYNAMIC_CHANNELS,
        )

    if (cache_dir / "metadata.json").exists():
        try:
            loaded = load_spatiotemporal_hourly_cache(
                cache_dir,
                expected_dataset_fingerprint=store_fp,
                expected_normalizer_fingerprint=norm_fp,
                expected_static_fingerprint=static_fp_expected,
                expected_timestamps_sha256=ts_sha,
                expected_channel_names=CANONICAL_DYNAMIC_CHANNELS,
            )
            return loaded
        except Exception:
            pass

    raw_full = np.asarray(w_zarr[:], dtype=np.float32)
    w_std = np.ascontiguousarray(normalizer.transform(raw_full, channel_axis=1, dtype=np.float32))
    static_raw = np.asarray(s_zarr[:], dtype=np.float32)
    scaler_s = StaticFeatureScaler().fit(static_raw, grid)
    static_scaled = np.ascontiguousarray(scaler_s.transform(static_raw), dtype=np.float32)
    st_state = scaler_s.to_state()
    static_fp = hashlib.sha256(json.dumps(st_state, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()

    orientation = {
        "row_0_to_end": "north_to_south",
        "col_0_to_end": "west_to_east",
        "center_row": int(grid.center_row),
        "center_col": int(grid.center_col),
        "center_lat": float(grid.center_lat),
        "center_lon": float(grid.center_lon),
    }
    payload = {
        "weather_std": w_std,
        "static_scaled": static_scaled,
        "timestamps": ts_idx,
        "timestamps_sha256": ts_sha,
        "dataset_fingerprint": store_fp,
        "normalizer_config_fingerprint": norm_fp,
        "static_scaler_fingerprint": static_fp,
        "static_scaler_state": st_state,
        "channel_names": list(CANONICAL_DYNAMIC_CHANNELS),
        "static_channel_names": list(STATIC_FEATURE_NAMES),
        "coordinate_orientation": orientation,
    }
    meta = save_spatiotemporal_hourly_cache(cache_dir, payload)
    payload["cache_metadata_sha256"] = _sha256_file_stream(cache_dir / "metadata.json")
    payload["cache_weather_sha256"] = meta["weather_sha256"]
    return payload


class TorchSpatiotemporalDataset(Dataset):
    """Lightweight PyTorch Dataset slicing causal `(T, C, H_c, W_c)` windows from a shared hourly tensor."""

    def __init__(
        self,
        hourly_weather: np.ndarray,
        origin_indices: np.ndarray,
        targets: np.ndarray,
        *,
        lookback_hours: int,
        crop_size: int = 9,
        static_scaled: np.ndarray | None = None,
        x_tab: np.ndarray | None = None,
        x_cal: np.ndarray | None = None,
        task: str = "regression",
        split: str = "train",
        dtype: np.dtype[Any] | type = np.float32,
    ) -> None:
        self.hourly_weather = hourly_weather
        self.origin_indices = np.asarray(origin_indices, dtype=np.int64)
        self.targets = np.asarray(targets, dtype=np.float32)
        self.lookback_hours = int(lookback_hours)
        self.crop_size = int(crop_size)
        self.static_scaled = static_scaled
        self.x_tab = None if x_tab is None else np.ascontiguousarray(x_tab, dtype=np.float32)
        self.x_cal = None if x_cal is None else np.ascontiguousarray(x_cal, dtype=np.float32)
        self.task = str(task)
        self.split = str(split)
        self.dtype = dtype

        if len(self.origin_indices) != len(self.targets):
            raise ValueError("origin_indices length must match targets length.")
        if np.any(self.origin_indices < (self.lookback_hours - 1)) or np.any(self.origin_indices >= len(hourly_weather)):
            raise ValueError("Origin indices violate causal lookback bounds.")
        self._y_sl, self._x_sl = _centered_crop_slices(hourly_weather.shape[2], hourly_weather.shape[3], self.crop_size)
        self._static_crop = (
            extract_spatial_crop(static_scaled[None, ...], self.crop_size)[0].astype(dtype, copy=False)
            if static_scaled is not None
            else None
        )

    def __len__(self) -> int:
        return int(len(self.origin_indices))

    def __getitem__(self, idx: int) -> tuple[Any, ...]:
        t_pos = int(self.origin_indices[idx])
        win = np.asarray(
            self.hourly_weather[t_pos - self.lookback_hours + 1 : t_pos + 1, :, self._y_sl, self._x_sl],
            dtype=self.dtype,
        )
        if self._static_crop is not None:
            st_b = np.broadcast_to(self._static_crop[None, ...], (self.lookback_hours, *self._static_crop.shape))
            win = np.ascontiguousarray(np.concatenate([win, st_b], axis=1))
        x_t = torch.from_numpy(np.ascontiguousarray(win))
        y_t = torch.tensor(float(self.targets[idx]), dtype=torch.float32)
        extras: list[torch.Tensor] = [x_t]
        if self.x_tab is not None:
            extras.append(torch.from_numpy(self.x_tab[idx]))
        if self.x_cal is not None:
            extras.append(torch.from_numpy(self.x_cal[idx]))
        extras.append(y_t)
        return tuple(extras)


def iter_spatiotemporal_batches(
    hourly_weather: np.ndarray,
    origin_indices: np.ndarray,
    *,
    lookback_hours: int,
    crop_size: int = 9,
    static_scaled: np.ndarray | None = None,
    x_tab: np.ndarray | None = None,
    x_cal: np.ndarray | None = None,
    targets: np.ndarray | None = None,
    batch_size: int = 128,
    shuffle: bool = False,
    seed: int = 42,
    split: str = "train",
    dtype: np.dtype[Any] | type = np.float32,
) -> Iterator[dict[str, np.ndarray]]:
    """Fast vectorized lazy batch iterator returning contiguous `(B, T, C, H_c, W_c)` batches."""
    if split in ("dev", "eval") and shuffle:
        raise ValueError(f"Chronological order required for split={split!r}; shuffle=True is forbidden.")
    n = len(origin_indices)
    order = np.arange(n, dtype=np.int64)
    if shuffle:
        rng = np.random.default_rng(seed)
        rng.shuffle(order)
    for i0 in range(0, n, int(batch_size)):
        sel = order[i0 : i0 + int(batch_size)]
        x_seq = slice_spatiotemporal_windows(
            hourly_weather,
            origin_indices[sel],
            lookback_hours,
            crop_size=crop_size,
            static_scaled=static_scaled,
            dtype=dtype,
        )
        batch: dict[str, np.ndarray] = {"x_seq": x_seq, "sample_indices": sel}
        if x_tab is not None:
            batch["x_tab"] = np.ascontiguousarray(x_tab[sel], dtype=dtype)
        if x_cal is not None:
            batch["x_cal"] = np.ascontiguousarray(x_cal[sel], dtype=dtype)
        if targets is not None:
            batch["y"] = np.asarray(targets[sel])
        yield batch


def benchmark_spatiotemporal_loader(
    hourly_weather: np.ndarray,
    origin_indices: np.ndarray,
    *,
    lookback_hours: int = 24,
    crop_size: int = 9,
    batch_size: int = 128,
    max_batches: int = 8,
    static_scaled: np.ndarray | None = None,
) -> dict[str, Any]:
    """Profile vectorized lazy `(B, T, C, H, W)` batch retrieval throughput and Python tracemalloc peak."""
    n_use = min(len(origin_indices), int(batch_size) * int(max_batches))
    sub_pos = origin_indices[:n_use]
    # Warm-up 1 batch
    _ = slice_spatiotemporal_windows(
        hourly_weather, sub_pos[: min(batch_size, n_use)], lookback_hours, crop_size=crop_size, static_scaled=static_scaled
    )
    tracemalloc.start()
    t0 = time.perf_counter()
    samples_seen = 0
    for b in iter_spatiotemporal_batches(
        hourly_weather,
        sub_pos,
        lookback_hours=lookback_hours,
        crop_size=crop_size,
        static_scaled=static_scaled,
        batch_size=batch_size,
        shuffle=False,
        split="eval",
    ):
        samples_seen += int(b["x_seq"].shape[0])
    elapsed = max(1e-9, time.perf_counter() - t0)
    _, tm_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    c_eff = int(hourly_weather.shape[1]) + (int(static_scaled.shape[0]) if static_scaled is not None else 0)
    full_materialized_gib = (
        69936 * int(lookback_hours) * c_eff * int(crop_size) * int(crop_size) * 4
    ) / (1024.0**3)
    hourly_storage_mib = hourly_weather.nbytes / (1024.0**2)
    return {
        "lookback_hours": int(lookback_hours),
        "crop_size": int(crop_size),
        "channels": c_eff,
        "batch_size": int(batch_size),
        "samples_measured": int(samples_seen),
        "elapsed_sec": float(elapsed),
        "samples_per_sec": float(samples_seen / elapsed),
        "tracemalloc_peak_mib": float(tm_peak / (1024.0**2)),
        "shared_hourly_array_mib": float(hourly_storage_mib),
        "theoretical_full_train_materialized_gib": float(full_materialized_gib),
    }


def benchmark_spatiotemporal_loader_profiles(
    hourly_weather: np.ndarray,
    origin_indices: np.ndarray,
    *,
    lookbacks: Sequence[int] = (6, 12, 24, 48),
    crop_size: int = 9,
    batch_size: int = 256,
    max_batches: int = 4,
    repeats: int = 3,
    static_scaled: np.ndarray | None = None,
) -> dict[str, Any]:
    """Measure actual lazy `(B, T, C, H, W)` slicing throughput independently for each lookback."""
    pos_arr = np.asarray(origin_indices, dtype=np.int64)
    min_lb = max(int(t) for t in lookbacks)
    valid_pos = pos_arr[pos_arr >= (min_lb - 1)]
    if len(valid_pos) == 0:
        valid_pos = pos_arr

    profiles: list[dict[str, Any]] = []
    measured_12h: dict[str, Any] | None = None
    for lb in lookbacks:
        t_val = int(lb)
        lb_pos = pos_arr[pos_arr >= (t_val - 1)]
        if len(lb_pos) == 0:
            continue
        runs: list[dict[str, Any]] = []
        for _ in range(max(1, int(repeats))):
            runs.append(
                benchmark_spatiotemporal_loader(
                    hourly_weather,
                    lb_pos,
                    lookback_hours=t_val,
                    crop_size=crop_size,
                    batch_size=batch_size,
                    max_batches=max_batches,
                    static_scaled=static_scaled,
                )
            )
        sps_vals = [float(r["samples_per_sec"]) for r in runs]
        tm_vals = [float(r["tracemalloc_peak_mib"]) for r in runs]
        el_vals = [float(r["elapsed_sec"]) for r in runs]
        entry = {
            "lookback": t_val,
            "lookback_hours": t_val,
            "crop_size": int(crop_size),
            "channels": int(runs[0]["channels"]),
            "batch_size": int(batch_size),
            "repeats": len(runs),
            "samples_measured": int(runs[0]["samples_measured"]),
            "elapsed_sec": float(np.median(el_vals)),
            "samples_per_sec": float(np.median(sps_vals)),
            "samples_per_sec_min": float(np.min(sps_vals)),
            "samples_per_sec_max": float(np.max(sps_vals)),
            "tracemalloc_peak_mib": float(np.median(tm_vals)),
            "measured_directly": True,
        }
        profiles.append(entry)
        if t_val == 12:
            measured_12h = runs[0]

    if measured_12h is None:
        measured_12h = benchmark_spatiotemporal_loader(
            hourly_weather,
            valid_pos,
            lookback_hours=12,
            crop_size=crop_size,
            batch_size=batch_size,
            max_batches=max_batches,
            static_scaled=static_scaled,
        )
    shared_gib = float(hourly_weather.nbytes / (1024.0**3))
    c_eff = int(measured_12h["channels"])
    theoretical_24h_gib = (69936 * 24 * c_eff * int(crop_size) * int(crop_size) * 4) / (1024.0**3)
    return {
        "profiles": profiles,
        "shared_hourly_gib": shared_gib,
        "theoretical_24h_materialized_gib": float(theoretical_24h_gib),
        "measured_12h": measured_12h,
        "extrapolated": False,
    }
