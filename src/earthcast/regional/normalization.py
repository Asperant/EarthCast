"""Train-only streaming channel-wise normalization for regional meteorological tensors."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.regional.config import (
    CANONICAL_DYNAMIC_CHANNELS,
    PARTITION_RANGES_UTC,
    validate_permitted_timestamps,
)
from earthcast.regional.storage import open_regional_zarr_arrays

BOUNDED_DIRECTIONAL_CHANNELS: tuple[str, ...] = ("wind_direction_sin", "wind_direction_cos")


@dataclass
class RegionalChannelNormalizer:
    """Streaming train-only channel normalizer for regional `(..., C, H, W)` or `(..., C)` tensors."""

    channel_names: tuple[str, ...] = CANONICAL_DYNAMIC_CHANNELS
    spatial_mode: str = "global"
    precip_log1p: bool = False
    normalize_directional_channels: bool = False
    min_std_threshold: float = 1e-8
    mean_: np.ndarray | None = None
    std_: np.ndarray | None = None
    constant_channels_: tuple[str, ...] = ()
    effective_sample_count_: int = 0
    train_start_utc_: str | None = None
    train_end_utc_: str | None = None
    dataset_fingerprint_: str | None = None

    def __post_init__(self) -> None:
        if self.spatial_mode not in ("global", "per_cell"):
            raise ValueError(f"Unsupported spatial_mode: {self.spatial_mode!r}")

    def _precip_index(self) -> int | None:
        try:
            return self.channel_names.index("precipitation")
        except ValueError:
            return None

    def _directional_indices(self) -> set[int]:
        return {i for i, ch in enumerate(self.channel_names) if ch in BOUNDED_DIRECTIONAL_CHANNELS}

    def _preprocess_raw_block(self, block_f64: np.ndarray) -> np.ndarray:
        """Apply pre-scaling transformations (e.g. optional log1p on precipitation) in canonical order."""
        out = block_f64
        if self.precip_log1p:
            p_idx = self._precip_index()
            if p_idx is not None:
                out = out.copy()
                # Order: clip tiny float32 rounding negatives to 0 before log1p
                out[:, p_idx] = np.log1p(np.maximum(out[:, p_idx], 0.0))
        return out

    def fit_from_array(
        self,
        tensor: np.ndarray,
        timestamps_utc: pd.DatetimeIndex,
        *,
        train_end_exclusive_utc: pd.Timestamp | None = None,
        dataset_fingerprint: str | None = None,
        chunk_size: int = 1000,
    ) -> "RegionalChannelNormalizer":
        """Fit normalization statistics exclusively on 2015-2022 training observations."""
        validate_permitted_timestamps(timestamps_utc)
        cutoff = train_end_exclusive_utc or pd.Timestamp("2023-01-01 00:00:00", tz="UTC")
        if cutoff > pd.Timestamp("2023-01-01 00:00:00", tz="UTC"):
            raise PermissionError(f"Normalization fit cutoff {cutoff} cannot include dev/eval years >= 2023")

        ts_utc = timestamps_utc.tz_convert("UTC")
        train_mask = ts_utc < cutoff
        train_indices = np.flatnonzero(train_mask)
        if len(train_indices) == 0:
            raise ValueError("No training observations available prior to 2023-01-01 UTC")

        arr = np.asarray(tensor)
        if arr.ndim != 4 or arr.shape[1] != len(self.channel_names):
            raise ValueError(f"Expected shape (T, {len(self.channel_names)}, H, W), got {arr.shape}")

        _, n_ch, h, w = arr.shape
        stat_shape = (n_ch,) if self.spatial_mode == "global" else (n_ch, h, w)
        sum_x = np.zeros(stat_shape, dtype=np.float64)
        sum_x2 = np.zeros(stat_shape, dtype=np.float64)
        total_count = 0

        for start_i in range(0, len(train_indices), chunk_size):
            batch_idx = train_indices[start_i : start_i + chunk_size]
            blk = np.asarray(arr[batch_idx], dtype=np.float64)
            blk = self._preprocess_raw_block(blk)
            if self.spatial_mode == "global":
                sum_x += np.sum(blk, axis=(0, 2, 3))
                sum_x2 += np.sum(blk ** 2, axis=(0, 2, 3))
                total_count += int(blk.shape[0] * h * w)
            else:
                sum_x += np.sum(blk, axis=0)
                sum_x2 += np.sum(blk ** 2, axis=0)
                total_count += int(blk.shape[0])

        return self._finalize_stats(
            sum_x=sum_x,
            sum_x2=sum_x2,
            sample_count=total_count,
            train_start_utc=ts_utc[train_indices[0]].isoformat(),
            train_end_utc=ts_utc[train_indices[-1]].isoformat(),
            dataset_fingerprint=dataset_fingerprint,
        )

    def fit_from_zarr(
        self,
        store_path: Path,
        *,
        train_end_exclusive_utc: pd.Timestamp | None = None,
        chunk_size: int = 1000,
    ) -> "RegionalChannelNormalizer":
        """Stream train-only (2015-2022) statistics directly from a regional Zarr store."""
        weather_arr, _, ts_utc, _ = open_regional_zarr_arrays(store_path)
        cutoff = train_end_exclusive_utc or pd.Timestamp("2023-01-01 00:00:00", tz="UTC")
        if cutoff > pd.Timestamp("2023-01-01 00:00:00", tz="UTC"):
            raise PermissionError(f"Normalization fit cutoff {cutoff} cannot include dev/eval years >= 2023")

        ts_u = ts_utc.tz_convert("UTC")
        train_mask = ts_u < cutoff
        train_indices = np.flatnonzero(train_mask)
        if len(train_indices) == 0:
            raise ValueError("No training observations prior to 2023-01-01 UTC in Zarr store")

        # Verify contiguous prefix or slice cleanly block-by-block
        _, n_ch, h, w = weather_arr.shape
        if n_ch != len(self.channel_names):
            raise ValueError(f"Zarr channel count {n_ch} != {len(self.channel_names)}")

        stat_shape = (n_ch,) if self.spatial_mode == "global" else (n_ch, h, w)
        sum_x = np.zeros(stat_shape, dtype=np.float64)
        sum_x2 = np.zeros(stat_shape, dtype=np.float64)
        total_count = 0

        t_min, t_max = int(train_indices[0]), int(train_indices[-1]) + 1
        contiguous = bool(np.array_equal(train_indices, np.arange(t_min, t_max)))
        if contiguous:
            for start in range(t_min, t_max, chunk_size):
                stop = min(start + chunk_size, t_max)
                blk = np.asarray(weather_arr[start:stop], dtype=np.float64)
                blk = self._preprocess_raw_block(blk)
                if self.spatial_mode == "global":
                    sum_x += np.sum(blk, axis=(0, 2, 3))
                    sum_x2 += np.sum(blk ** 2, axis=(0, 2, 3))
                    total_count += int(blk.shape[0] * h * w)
                else:
                    sum_x += np.sum(blk, axis=0)
                    sum_x2 += np.sum(blk ** 2, axis=0)
                    total_count += int(blk.shape[0])
        else:
            for start_i in range(0, len(train_indices), chunk_size):
                idx_slice = train_indices[start_i : start_i + chunk_size]
                blk = np.asarray(weather_arr.get_orthogonal_selection((idx_slice, slice(None), slice(None), slice(None))), dtype=np.float64)
                blk = self._preprocess_raw_block(blk)
                if self.spatial_mode == "global":
                    sum_x += np.sum(blk, axis=(0, 2, 3))
                    sum_x2 += np.sum(blk ** 2, axis=(0, 2, 3))
                    total_count += int(blk.shape[0] * h * w)
                else:
                    sum_x += np.sum(blk, axis=0)
                    sum_x2 += np.sum(blk ** 2, axis=0)
                    total_count += int(blk.shape[0])

        storage_fp = None
        sr_candidate = Path("reports/data/task11/storage-report.json")
        if sr_candidate.exists():
            try:
                storage_fp = json.loads(sr_candidate.read_text(encoding="utf-8")).get("store_fingerprint_sha256")
            except Exception:
                storage_fp = None

        return self._finalize_stats(
            sum_x=sum_x,
            sum_x2=sum_x2,
            sample_count=total_count,
            train_start_utc=ts_u[train_indices[0]].isoformat(),
            train_end_utc=ts_u[train_indices[-1]].isoformat(),
            dataset_fingerprint=storage_fp,
        )

    def _finalize_stats(
        self,
        *,
        sum_x: np.ndarray,
        sum_x2: np.ndarray,
        sample_count: int,
        train_start_utc: str,
        train_end_utc: str,
        dataset_fingerprint: str | None,
    ) -> "RegionalChannelNormalizer":
        mean = sum_x / float(sample_count)
        # Centered variance with non-negative clamp for numerical safety
        var = np.maximum(0.0, (sum_x2 / float(sample_count)) - (mean ** 2))
        std = np.sqrt(var)

        constant_list: list[str] = []
        if self.spatial_mode == "global":
            for i, ch in enumerate(self.channel_names):
                if std[i] < self.min_std_threshold:
                    std[i] = 1.0
                    constant_list.append(ch)
        else:
            small_mask = std < self.min_std_threshold
            for i, ch in enumerate(self.channel_names):
                if bool(np.any(small_mask[i])):
                    constant_list.append(ch)
            std = np.where(small_mask, 1.0, std)

        if not self.normalize_directional_channels:
            for d_idx in self._directional_indices():
                mean[d_idx] = 0.0
                std[d_idx] = 1.0

        self.mean_ = mean
        self.std_ = std
        self.constant_channels_ = tuple(constant_list)
        self.effective_sample_count_ = int(sample_count)
        self.train_start_utc_ = train_start_utc
        self.train_end_utc_ = train_end_utc
        self.dataset_fingerprint_ = dataset_fingerprint
        return self

    def _reshape_stats_for(self, arr: np.ndarray, channel_axis: int) -> tuple[np.ndarray, np.ndarray]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Normalizer must be fitted before transform/inverse_transform")
        ax = channel_axis % arr.ndim
        if self.spatial_mode == "global":
            shape = [1] * arr.ndim
            shape[ax] = len(self.channel_names)
            return self.mean_.reshape(shape), self.std_.reshape(shape)
        # per_cell: assumes channel_axis is followed immediately by (H, W)
        if arr.ndim < 3 or ax != arr.ndim - 3:
            raise ValueError(
                f"per_cell normalization requires trailing (C, H, W) dimensions, got shape {arr.shape} and channel_axis={channel_axis}"
            )
        shape = [1] * (arr.ndim - 3) + list(self.mean_.shape)
        return self.mean_.reshape(shape), self.std_.reshape(shape)

    def transform(self, array: np.ndarray, *, channel_axis: int = 1, dtype: np.dtype[Any] | type = np.float32) -> np.ndarray:
        """Transform tensor in canonical order: optional precip log1p -> z-score standardization."""
        arr = np.asarray(array, dtype=np.float64)
        ax = channel_axis % arr.ndim
        if arr.shape[ax] != len(self.channel_names):
            raise ValueError(f"Expected {len(self.channel_names)} channels along axis {ax}, got {arr.shape[ax]}")
        work = arr.copy()
        if self.precip_log1p:
            p_idx = self._precip_index()
            if p_idx is not None:
                sl = [slice(None)] * work.ndim
                sl[ax] = p_idx
                work[tuple(sl)] = np.log1p(np.maximum(work[tuple(sl)], 0.0))

        mean_b, std_b = self._reshape_stats_for(work, ax)
        z = (work - mean_b) / std_b
        return z.astype(dtype, copy=False)

    def inverse_transform(self, z_array: np.ndarray, *, channel_axis: int = 1) -> np.ndarray:
        """Invert standardization (and expm1 on precipitation when precip_log1p=True)."""
        z = np.asarray(z_array, dtype=np.float64)
        ax = channel_axis % z.ndim
        mean_b, std_b = self._reshape_stats_for(z, ax)
        out = z * std_b + mean_b
        if self.precip_log1p:
            p_idx = self._precip_index()
            if p_idx is not None:
                sl = [slice(None)] * out.ndim
                sl[ax] = p_idx
                out[tuple(sl)] = np.expm1(out[tuple(sl)])
        return out

    def to_dict(self) -> dict[str, Any]:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Cannot serialize unfitted normalizer")
        return {
            "channel_names": list(self.channel_names),
            "spatial_mode": self.spatial_mode,
            "precip_log1p": self.precip_log1p,
            "normalize_directional_channels": self.normalize_directional_channels,
            "directional_policy": (
                "identity (mean=0, std=1; already bounded on unit circle [-1, 1])"
                if not self.normalize_directional_channels
                else "z-score standardized"
            ),
            "min_std_threshold": self.min_std_threshold,
            "constant_channels": list(self.constant_channels_),
            "effective_sample_count": int(self.effective_sample_count_),
            "train_range_utc": {"start": self.train_start_utc_, "end": self.train_end_utc_},
            "expected_train_partition": {
                "start": PARTITION_RANGES_UTC["train"][0].isoformat(),
                "end": PARTITION_RANGES_UTC["train"][1].isoformat(),
            },
            "dataset_fingerprint": self.dataset_fingerprint_,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RegionalChannelNormalizer":
        norm = cls(
            channel_names=tuple(data["channel_names"]),
            spatial_mode=str(data["spatial_mode"]),
            precip_log1p=bool(data["precip_log1p"]),
            normalize_directional_channels=bool(data["normalize_directional_channels"]),
            min_std_threshold=float(data["min_std_threshold"]),
            mean_=np.asarray(data["mean"], dtype=np.float64),
            std_=np.asarray(data["std"], dtype=np.float64),
            constant_channels_=tuple(data.get("constant_channels", [])),
            effective_sample_count_=int(data["effective_sample_count"]),
            train_start_utc_=data.get("train_range_utc", {}).get("start"),
            train_end_utc_=data.get("train_range_utc", {}).get("end"),
            dataset_fingerprint_=data.get("dataset_fingerprint"),
        )
        return norm

    @classmethod
    def load(cls, path: Path) -> "RegionalChannelNormalizer":
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
