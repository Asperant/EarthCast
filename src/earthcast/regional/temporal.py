"""Causal temporal meteorological sequence representations, lazy window slicing, and train-only scaling."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from earthcast.regional.config import (
    CANONICAL_DYNAMIC_CHANNELS,
    HOLDOUT_START_DATE,
    SUPPORTED_LOOKBACK_HOURS,
)
from earthcast.regional.normalization import RegionalChannelNormalizer

REGIONAL_SUMMARY_FEATURES: tuple[str, ...] = (
    "temp_mean",
    "temp_std",
    "temp_min",
    "temp_max",
    "temp_center_minus_mean",
    "temp_ns_grad",
    "temp_ew_grad",
    "dew_mean",
    "dew_center_minus_mean",
    "rh_mean",
    "rh_std",
    "precip_mean",
    "precip_max",
    "precip_wet_frac_0p1mm",
    "spressure_mean",
    "spressure_ns_grad",
    "spressure_ew_grad",
    "mslp_mean",
    "mslp_ns_grad",
    "mslp_ew_grad",
    "wind_speed_mean",
    "wind_speed_max",
    "wind_circ_mean_sin",
    "wind_circ_mean_cos",
    "cloud_cover_mean",
    "shortwave_radiation_mean",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _timestamps_sha256(timestamps: pd.DatetimeIndex) -> str:
    ns = timestamps.asi8
    return _sha256_bytes(np.ascontiguousarray(ns, dtype="<i8").tobytes())


def validate_hourly_continuity_and_holdout(timestamps: pd.DatetimeIndex | Sequence[Any]) -> pd.DatetimeIndex:
    """Validate strictly ascending 1-hour UTC continuity with zero 2025+ holdout timestamps."""
    idx = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    if len(idx) == 0:
        raise ValueError("Hourly timestamp sequence cannot be empty.")
    if idx.has_duplicates or not idx.is_monotonic_increasing:
        raise ValueError("Timestamps must be strictly increasing without duplicates.")
    if len(idx) > 1:
        diffs = np.diff(idx.asi8)
        one_hour_ns = np.int64(3_600_000_000_000)
        if not np.all(diffs == one_hour_ns):
            raise ValueError("Missing or irregular hourly intervals detected in temporal sequence.")
    holdout_cut = pd.Timestamp(f"{HOLDOUT_START_DATE}T00:00:00Z")
    if bool((idx >= holdout_cut).any()):
        raise PermissionError(f"2025+ holdout timestamps forbidden in regional temporal store: max={idx.max()}.")
    return idx


def compute_hourly_regional_summary(
    raw_weather: np.ndarray,
    *,
    channel_names: Sequence[str] = CANONICAL_DYNAMIC_CHANNELS,
    wet_threshold_mm: float = 0.1,
) -> np.ndarray:
    """Compute predeclared physical regional summary vector (T, 26) from raw unstandardized (T, C, H, W).

    Every row s depends strictly on spatial grid observations at timestamp s (zero future lookahead).
    Circular wind direction statistics use sine and cosine means rather than raw angular averages.
    """
    arr = np.asarray(raw_weather, dtype=np.float64)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D regional array (T, C, H, W); got {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Regional input contains non-finite values.")
    ch_map = {str(name): idx for idx, name in enumerate(channel_names)}
    required = (
        "temperature_2m",
        "dew_point_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "pressure_msl",
        "wind_speed_10m",
        "wind_direction_sin",
        "wind_direction_cos",
        "cloud_cover",
        "shortwave_radiation",
    )
    missing = [c for c in required if c not in ch_map]
    if missing:
        raise ValueError(f"Missing required dynamic channels for regional summary: {missing}")

    _, _, h, w = arr.shape
    cy, cx = h // 2, w // 2
    lat_span = max(1.0, float(h - 1))
    lon_span = max(1.0, float(w - 1))

    temp = arr[:, ch_map["temperature_2m"]]
    dew = arr[:, ch_map["dew_point_2m"]]
    rh = arr[:, ch_map["relative_humidity_2m"]]
    prec = arr[:, ch_map["precipitation"]]
    sp = arr[:, ch_map["surface_pressure"]]
    mslp = arr[:, ch_map["pressure_msl"]]
    wspd = arr[:, ch_map["wind_speed_10m"]]
    wsin = arr[:, ch_map["wind_direction_sin"]]
    wcos = arr[:, ch_map["wind_direction_cos"]]
    cld = arr[:, ch_map["cloud_cover"]]
    rad = arr[:, ch_map["shortwave_radiation"]]

    t_mean = np.mean(temp, axis=(1, 2))
    d_mean = np.mean(dew, axis=(1, 2))
    out = np.column_stack(
        [
            t_mean,
            np.std(temp, axis=(1, 2), ddof=0),
            np.min(temp, axis=(1, 2)),
            np.max(temp, axis=(1, 2)),
            temp[:, cy, cx] - t_mean,
            (temp[:, 0, cx] - temp[:, -1, cx]) / lat_span,
            (temp[:, cy, -1] - temp[:, cy, 0]) / lon_span,
            d_mean,
            dew[:, cy, cx] - d_mean,
            np.mean(rh, axis=(1, 2)),
            np.std(rh, axis=(1, 2), ddof=0),
            np.mean(prec, axis=(1, 2)),
            np.max(prec, axis=(1, 2)),
            np.mean(prec >= float(wet_threshold_mm), axis=(1, 2)),
            np.mean(sp, axis=(1, 2)),
            (sp[:, 0, cx] - sp[:, -1, cx]) / lat_span,
            (sp[:, cy, -1] - sp[:, cy, 0]) / lon_span,
            np.mean(mslp, axis=(1, 2)),
            (mslp[:, 0, cx] - mslp[:, -1, cx]) / lat_span,
            (mslp[:, cy, -1] - mslp[:, cy, 0]) / lon_span,
            np.mean(wspd, axis=(1, 2)),
            np.max(wspd, axis=(1, 2)),
            np.mean(wsin, axis=(1, 2)),
            np.mean(wcos, axis=(1, 2)),
            np.mean(cld, axis=(1, 2)),
            np.mean(rad, axis=(1, 2)),
        ]
    )
    return out.astype(np.float32)


@dataclass
class SequenceFeatureScaler:
    """Channel-wise scaler fit strictly on unique non-overlapping 2015–2022 training hours."""

    feature_names: tuple[str, ...]
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    train_hour_count: int = 0
    dataset_fingerprint: str = ""
    fitted_: bool = False

    def fit_hourly(
        self,
        hourly_features: np.ndarray,
        train_hour_mask: np.ndarray,
        *,
        dataset_fingerprint: str = "",
        log1p_indices: Sequence[int] = (),
    ) -> SequenceFeatureScaler:
        arr = np.asarray(hourly_features, dtype=np.float64)
        mask = np.asarray(train_hour_mask, dtype=bool).reshape(-1)
        if arr.ndim != 2 or arr.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected hourly_features (*, {len(self.feature_names)}); got {arr.shape}.")
        if len(mask) != len(arr) or not np.any(mask):
            raise ValueError("train_hour_mask must match hourly length and select >= 1 training hour.")
        tr = arr[mask].copy()
        for idx in log1p_indices:
            tr[:, idx] = np.log1p(np.maximum(0.0, tr[:, idx]))
        if not np.isfinite(tr).all():
            raise ValueError("Non-finite values in training hourly features.")
        m = np.mean(tr, axis=0, dtype=np.float64)
        s = np.std(tr, axis=0, ddof=0, dtype=np.float64)
        s = np.where(s > 1e-8, s, 1.0)
        self.mean = m
        self.std = s
        self.log1p_indices = tuple(int(i) for i in log1p_indices)
        self.train_hour_count = int(np.sum(mask))
        self.dataset_fingerprint = str(dataset_fingerprint)
        self.fitted_ = True
        return self

    def transform(self, hourly_features: np.ndarray, *, dtype: np.dtype[Any] | type = np.float32) -> np.ndarray:
        if not self.fitted_ or self.mean is None or self.std is None:
            raise RuntimeError("SequenceFeatureScaler must be fitted before transform.")
        arr = np.asarray(hourly_features, dtype=np.float64).copy()
        for idx in getattr(self, "log1p_indices", ()):
            arr[..., idx] = np.log1p(np.maximum(0.0, arr[..., idx]))
        return ((arr - self.mean) / self.std).astype(dtype, copy=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names),
            "mean": [float(v) for v in self.mean] if self.mean is not None else [],
            "std": [float(v) for v in self.std] if self.std is not None else [],
            "log1p_indices": list(getattr(self, "log1p_indices", ())),
            "train_hour_count": int(self.train_hour_count),
            "dataset_fingerprint": self.dataset_fingerprint,
            "fitted": self.fitted_,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SequenceFeatureScaler:
        obj = cls(
            feature_names=tuple(payload["feature_names"]),
            mean=np.asarray(payload["mean"], dtype=np.float64),
            std=np.asarray(payload["std"], dtype=np.float64),
            train_hour_count=int(payload["train_hour_count"]),
            dataset_fingerprint=str(payload["dataset_fingerprint"]),
            fitted_=bool(payload["fitted"]),
        )
        obj.log1p_indices = tuple(int(i) for i in payload.get("log1p_indices", ()))
        return obj


class TrainHourlySpatialPCA:
    """Train-only PCA projection for compact 3×3 spatial patch sequences (fits unique hours < 2023)."""

    def __init__(self, n_components: int = 16) -> None:
        self.n_components = int(n_components)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.out_mean_: np.ndarray | None = None
        self.out_std_: np.ndarray | None = None

    def fit_transform_hourly(
        self,
        std_weather_3x3: np.ndarray,
        train_hour_mask: np.ndarray,
    ) -> np.ndarray:
        arr = np.asarray(std_weather_3x3, dtype=np.float64)
        flat = arr.reshape(arr.shape[0], -1)
        tr = flat[np.asarray(train_hour_mask, dtype=bool)]
        self.mean_ = np.mean(tr, axis=0)
        centered = tr - self.mean_
        cov = (centered.T @ centered) / max(1, len(tr) - 1)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1][: self.n_components]
        self.components_ = evecs[:, order]
        tr_proj = centered @ self.components_
        self.out_mean_ = np.mean(tr_proj, axis=0)
        out_std = np.std(tr_proj, axis=0, ddof=0)
        self.out_std_ = np.where(out_std > 1e-8, out_std, 1.0)
        return self.transform_hourly(arr)

    def transform_hourly(self, std_weather_3x3: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None or self.out_mean_ is None or self.out_std_ is None:
            raise RuntimeError("TrainHourlySpatialPCA must be fitted or restored before transform_hourly.")
        arr = np.asarray(std_weather_3x3, dtype=np.float64)
        flat = arr.reshape(arr.shape[0], -1)
        full_proj = (flat - self.mean_) @ self.components_
        return ((full_proj - self.out_mean_) / self.out_std_).astype(np.float32)

    def to_state(self) -> dict[str, Any]:
        if self.mean_ is None or self.components_ is None or self.out_mean_ is None or self.out_std_ is None:
            raise RuntimeError("TrainHourlySpatialPCA must be fitted before serialization.")
        return {
            "n_components": int(self.n_components),
            "mean": [float(v) for v in self.mean_.reshape(-1)],
            "components": [[float(x) for x in row] for row in self.components_],
            "out_mean": [float(v) for v in self.out_mean_.reshape(-1)],
            "out_std": [float(v) for v in self.out_std_.reshape(-1)],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> TrainHourlySpatialPCA:
        obj = cls(n_components=int(state["n_components"]))
        obj.mean_ = np.asarray(state["mean"], dtype=np.float64)
        obj.components_ = np.asarray(state["components"], dtype=np.float64)
        obj.out_mean_ = np.asarray(state["out_mean"], dtype=np.float64)
        obj.out_std_ = np.asarray(state["out_std"], dtype=np.float64)
        return obj

    def state_fingerprint(self) -> str:
        """Deterministic SHA-256 fingerprint of fitted PCA mean, eigenvectors, and output scales."""
        if self.mean_ is None or self.components_ is None or self.out_mean_ is None or self.out_std_ is None:
            raise RuntimeError("TrainHourlySpatialPCA must be fitted before computing state_fingerprint.")
        h = hashlib.sha256()
        for arr in (self.mean_, self.components_, self.out_mean_, self.out_std_):
            c = np.ascontiguousarray(arr, dtype="<f8")
            h.update(str(c.shape).encode("utf-8"))
            h.update(c.tobytes())
        return h.hexdigest()

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(f"spatial_3x3_pca_{i:02d}" for i in range(self.n_components))


def map_origins_to_hourly_indices(
    hourly_timestamps: pd.DatetimeIndex,
    origin_timestamps: pd.DatetimeIndex,
    *,
    max_lookback_hours: int,
) -> np.ndarray:
    """Resolve exact integer positions of forecast origins and verify full causal lookback coverage."""
    ts_norm = validate_hourly_continuity_and_holdout(hourly_timestamps)
    orig_idx = pd.DatetimeIndex(pd.to_datetime(origin_timestamps, utc=True))
    lookup = {ts: i for i, ts in enumerate(ts_norm)}
    positions = np.empty(len(orig_idx), dtype=np.int64)
    min_req = int(max_lookback_hours) - 1
    for out_i, ts in enumerate(orig_idx):
        if ts not in lookup:
            raise KeyError(f"Forecast origin {ts} missing from verified hourly sequence timeline.")
        pos = lookup[ts]
        if pos < min_req:
            raise ValueError(
                f"Forecast origin {ts} at index {pos} lacks required {max_lookback_hours}h history."
            )
        positions[out_i] = pos
    return positions


def slice_causal_sequences(
    hourly_features: np.ndarray,
    origin_indices: np.ndarray,
    lookback_hours: int,
    *,
    dtype: np.dtype[Any] | type = np.float32,
) -> np.ndarray:
    """Slice ``X[t - L + 1 : t + 1]`` lazily for a batch of origin indices without duplication."""
    if int(lookback_hours) < 1:
        raise ValueError(f"lookback_hours must be >= 1; got {lookback_hours}.")
    idx = np.asarray(origin_indices, dtype=np.int64)
    L = int(lookback_hours)
    if np.any(idx < (L - 1)) or np.any(idx >= len(hourly_features)):
        raise ValueError(f"Origin indices out of causal bounds for L={L} and timeline len={len(hourly_features)}.")
    # Vectorized 2D gather: offsets (-L+1 .. 0) added to each origin index
    offsets = np.arange(-L + 1, 1, dtype=np.int64)[None, :]
    win_idx = idx[:, None] + offsets
    return np.asarray(hourly_features[win_idx], dtype=dtype)


class TorchSequenceDataset(Dataset):
    """Lightweight lazy PyTorch Dataset indexing into non-duplicated per-hour feature tables."""

    def __init__(
        self,
        hourly_features: np.ndarray,
        origin_indices: np.ndarray,
        targets: np.ndarray,
        *,
        lookback_hours: int,
        tabular_features: np.ndarray | None = None,
        sample_weights: np.ndarray | None = None,
    ) -> None:
        self.hourly_features = np.asarray(hourly_features, dtype=np.float32)
        self.origin_indices = np.asarray(origin_indices, dtype=np.int64)
        self.targets = np.asarray(targets, dtype=np.float32).reshape(-1)
        self.lookback_hours = int(lookback_hours)
        self.tabular_features = (
            np.asarray(tabular_features, dtype=np.float32) if tabular_features is not None else None
        )
        self.sample_weights = (
            np.asarray(sample_weights, dtype=np.float32).reshape(-1) if sample_weights is not None else None
        )
        if len(self.origin_indices) != len(self.targets):
            raise ValueError("origin_indices and targets must have matching lengths.")
        if self.tabular_features is not None and len(self.tabular_features) != len(self.origin_indices):
            raise ValueError("tabular_features must match origin_indices length.")
        if np.any(self.origin_indices < self.lookback_hours - 1):
            raise ValueError(f"Insufficient causal history for lookback={self.lookback_hours}.")

    def __len__(self) -> int:
        return int(len(self.origin_indices))

    def __getitem__(self, idx: int) -> tuple[Any, ...]:
        end_pos = int(self.origin_indices[idx])
        start_pos = end_pos - self.lookback_hours + 1
        seq = torch.from_numpy(np.ascontiguousarray(self.hourly_features[start_pos : end_pos + 1], dtype=np.float32))
        y = torch.tensor(self.targets[idx], dtype=torch.float32)
        if self.tabular_features is not None and self.sample_weights is not None:
            return seq, torch.from_numpy(self.tabular_features[idx]), y, torch.tensor(self.sample_weights[idx], dtype=torch.float32)
        if self.tabular_features is not None:
            return seq, torch.from_numpy(self.tabular_features[idx]), y
        if self.sample_weights is not None:
            return seq, y, torch.tensor(self.sample_weights[idx], dtype=torch.float32)
        return seq, y


def iter_lazy_sequence_batches(
    hourly_features: np.ndarray,
    origin_indices: np.ndarray,
    targets: np.ndarray | None = None,
    *,
    lookback_hours: int,
    batch_size: int = 256,
    shuffle: bool = False,
    rng: np.random.Generator | None = None,
    tabular_features: np.ndarray | None = None,
    dtype: np.dtype[Any] | type = np.float64,
) -> Iterator[dict[str, Any]]:
    """Yield causal ``(B, L, F)`` NumPy batches lazily without materializing all overlapping windows."""
    n = len(origin_indices)
    order = np.arange(n, dtype=np.int64)
    if shuffle:
        gen = rng if rng is not None else np.random.default_rng(42)
        gen.shuffle(order)
    for start in range(0, n, int(batch_size)):
        sl = order[start : start + int(batch_size)]
        orig_b = origin_indices[sl]
        seq_b = slice_causal_sequences(hourly_features, orig_b, lookback_hours, dtype=dtype)
        batch: dict[str, Any] = {"sequence": seq_b, "indices": sl}
        if tabular_features is not None:
            batch["tabular"] = np.asarray(tabular_features[sl], dtype=dtype)
        if targets is not None:
            batch["target"] = np.asarray(targets[sl], dtype=dtype)
        yield batch


def build_regional_temporal_representations(
    raw_weather: np.ndarray,
    timestamps: pd.DatetimeIndex,
    channel_normalizer: RegionalChannelNormalizer,
    *,
    dataset_fingerprint: str,
    channel_names: Sequence[str] = CANONICAL_DYNAMIC_CHANNELS,
) -> dict[str, Any]:
    """Construct verified per-hour temporal tables (train-only scaled, zero overlap duplication)."""
    ts_idx = validate_hourly_continuity_and_holdout(timestamps)
    if len(ts_idx) != len(raw_weather):
        raise ValueError("Timestamp length must match regional hourly observation count.")

    train_cut = pd.Timestamp("2023-01-01T00:00:00Z")
    train_hour_mask = np.asarray(ts_idx < train_cut, dtype=bool)
    if not np.any(train_hour_mask):
        raise ValueError("Hourly dataset contains zero training hours prior to 2023-01-01 UTC.")

    # 1. Center cell (T, 11) standardized using verified Train-Only RegionalChannelNormalizer
    _, _, h, w = raw_weather.shape
    cy, cx = h // 2, w // 2
    std_full = channel_normalizer.transform(raw_weather).astype(np.float32)
    center_11 = np.ascontiguousarray(std_full[:, :, cy, cx], dtype=np.float32)

    # 2. Causal Regional Summary (T, 26), scaled strictly on unique 2015-2022 training hours
    raw_summary_26 = compute_hourly_regional_summary(raw_weather, channel_names=channel_names)
    summary_scaler = SequenceFeatureScaler(feature_names=REGIONAL_SUMMARY_FEATURES).fit_hourly(
        raw_summary_26,
        train_hour_mask,
        dataset_fingerprint=dataset_fingerprint,
        log1p_indices=(11, 12),  # precip_mean, precip_max
    )
    summary_26 = summary_scaler.transform(raw_summary_26, dtype=np.float32)

    # 3. Combined Center + Regional Summary (T, 37)
    center_plus_summary_37 = np.ascontiguousarray(
        np.concatenate([center_11, summary_26], axis=1), dtype=np.float32
    )

    # 4. Bounded 3x3 center crop train-only PCA (T, 16)
    c_sl_y = slice(max(0, cy - 1), min(h, cy + 2))
    c_sl_x = slice(max(0, cx - 1), min(w, cx + 2))
    pca_proj = TrainHourlySpatialPCA(n_components=16)
    spatial_pca_16 = pca_proj.fit_transform_hourly(std_full[:, :, c_sl_y, c_sl_x], train_hour_mask)

    chan_norm_dict = channel_normalizer.to_dict()
    chan_norm_fp = _sha256_bytes(json.dumps(chan_norm_dict, sort_keys=True, allow_nan=False).encode("utf-8"))
    summary_def_fp = _sha256_bytes(
        json.dumps(
            {"features": list(REGIONAL_SUMMARY_FEATURES), "wet_threshold_mm": 0.1},
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
    )
    pca_fp = pca_proj.state_fingerprint()

    return {
        "timestamps": ts_idx,
        "timestamps_sha256": _timestamps_sha256(ts_idx),
        "dataset_fingerprint": str(dataset_fingerprint),
        "channel_normalizer_fingerprint": chan_norm_fp,
        "summary_definition_fingerprint": summary_def_fp,
        "pca_state_fingerprint": pca_fp,
        "train_hour_count": int(np.sum(train_hour_mask)),
        "supported_lookbacks": list(SUPPORTED_LOOKBACK_HOURS),
        "center_11": center_11,
        "center_11_names": list(channel_names),
        "regional_summary_26": summary_26,
        "regional_summary_names": list(REGIONAL_SUMMARY_FEATURES),
        "center_plus_summary_37": center_plus_summary_37,
        "center_plus_summary_names": list(channel_names) + list(REGIONAL_SUMMARY_FEATURES),
        "spatial_pca_16": spatial_pca_16,
        "spatial_pca_names": list(pca_proj.feature_names),
        "summary_scaler_state": summary_scaler.to_dict(),
        "pca_proj_state": pca_proj.to_state(),
    }


def transform_regional_temporal_representations_frozen(
    raw_weather: np.ndarray,
    timestamps: pd.DatetimeIndex,
    channel_normalizer: RegionalChannelNormalizer,
    summary_scaler: SequenceFeatureScaler,
    pca_proj: TrainHourlySpatialPCA,
    *,
    dataset_fingerprint: str,
    channel_names: Sequence[str] = CANONICAL_DYNAMIC_CHANNELS,
) -> dict[str, Any]:
    """Deterministic zero-fit transform using pre-fitted normalizer, summary scaler, and PCA."""
    ts_idx = validate_hourly_continuity_and_holdout(timestamps)
    if len(ts_idx) != len(raw_weather):
        raise ValueError("Timestamp length must match regional hourly observation count.")
    train_cut = pd.Timestamp("2023-01-01T00:00:00Z")
    train_hour_mask = np.asarray(ts_idx < train_cut, dtype=bool)
    _, _, h, w = raw_weather.shape
    cy, cx = h // 2, w // 2
    std_full = channel_normalizer.transform(raw_weather).astype(np.float32)
    center_11 = np.ascontiguousarray(std_full[:, :, cy, cx], dtype=np.float32)
    raw_summary_26 = compute_hourly_regional_summary(raw_weather, channel_names=channel_names)
    summary_26 = summary_scaler.transform(raw_summary_26, dtype=np.float32)
    center_plus_summary_37 = np.ascontiguousarray(np.concatenate([center_11, summary_26], axis=1), dtype=np.float32)
    c_sl_y = slice(max(0, cy - 1), min(h, cy + 2))
    c_sl_x = slice(max(0, cx - 1), min(w, cx + 2))
    spatial_pca_16 = pca_proj.transform_hourly(std_full[:, :, c_sl_y, c_sl_x])
    chan_norm_fp = _sha256_bytes(json.dumps(channel_normalizer.to_dict(), sort_keys=True, allow_nan=False).encode("utf-8"))
    summary_def_fp = _sha256_bytes(
        json.dumps({"features": list(REGIONAL_SUMMARY_FEATURES), "wet_threshold_mm": 0.1}, sort_keys=True, allow_nan=False).encode("utf-8")
    )
    return {
        "timestamps": ts_idx,
        "timestamps_sha256": _timestamps_sha256(ts_idx),
        "dataset_fingerprint": str(dataset_fingerprint),
        "channel_normalizer_fingerprint": chan_norm_fp,
        "summary_definition_fingerprint": summary_def_fp,
        "pca_state_fingerprint": pca_proj.state_fingerprint(),
        "train_hour_count": int(np.sum(train_hour_mask)),
        "supported_lookbacks": list(SUPPORTED_LOOKBACK_HOURS),
        "center_11": center_11,
        "center_11_names": list(channel_names),
        "regional_summary_26": summary_26,
        "regional_summary_names": list(REGIONAL_SUMMARY_FEATURES),
        "center_plus_summary_37": center_plus_summary_37,
        "center_plus_summary_names": list(channel_names) + list(REGIONAL_SUMMARY_FEATURES),
        "spatial_pca_16": spatial_pca_16,
        "spatial_pca_names": list(pca_proj.feature_names),
        "summary_scaler_state": summary_scaler.to_dict(),
        "pca_proj_state": pca_proj.to_state(),
    }


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def save_temporal_feature_cache(cache_dir: Path, payload: dict[str, Any]) -> Path:
    """Atomically persist per-hour sequence feature tables with full NPZ & metadata SHA-256 verification."""
    import os

    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / "hourly_temporal_features.npz"
    meta_path = cache_dir / "metadata.json"
    meta_sha_path = cache_dir / "metadata.sha256"

    tmp_npz = cache_dir / f".hourly_temporal_features.{os.getpid()}.tmp.npz"
    tmp_meta = cache_dir / f".metadata.{os.getpid()}.tmp.json"
    tmp_meta_sha = cache_dir / f".metadata.{os.getpid()}.tmp.sha256"

    arrays = {
        "center_11": np.ascontiguousarray(payload["center_11"], dtype=np.float32),
        "regional_summary_26": np.ascontiguousarray(payload["regional_summary_26"], dtype=np.float32),
        "center_plus_summary_37": np.ascontiguousarray(payload["center_plus_summary_37"], dtype=np.float32),
        "spatial_pca_16": np.ascontiguousarray(payload["spatial_pca_16"], dtype=np.float32),
        "timestamps_ns": np.ascontiguousarray(payload["timestamps"].asi8, dtype=np.int64),
    }
    for name, arr in arrays.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values detected in '{name}' before caching.")

    with tmp_npz.open("wb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    npz_sha = _sha256_file_stream(tmp_npz)

    chan_norm_fp = payload.get("channel_normalizer_fingerprint")
    if not chan_norm_fp:
        chan_norm_fp = _sha256_bytes(
            json.dumps(payload["summary_scaler_state"], sort_keys=True, allow_nan=False).encode("utf-8")
        )
    summary_def_fp = payload.get("summary_definition_fingerprint") or _sha256_bytes(
        json.dumps({"features": list(REGIONAL_SUMMARY_FEATURES), "wet_threshold_mm": 0.1}, sort_keys=True).encode("utf-8")
    )

    meta = {
        "cache_version": "temporal_cache_v2",
        "source_dataset_fingerprint": payload["dataset_fingerprint"],
        "timestamps_sha256": payload["timestamps_sha256"],
        "timestamp_start": str(payload["timestamps"][0]),
        "timestamp_end": str(payload["timestamps"][-1]),
        "train_hour_count": int(payload["train_hour_count"]),
        "npz_sha256": npz_sha,
        "channel_normalizer_fingerprint": chan_norm_fp,
        "summary_definition_fingerprint": summary_def_fp,
        "pca_state_fingerprint": payload.get("pca_state_fingerprint"),
        "array_shapes": {k: [int(d) for d in v.shape] for k, v in arrays.items()},
        "array_dtypes": {k: str(v.dtype) for k, v in arrays.items()},
        "feature_ordering": {
            "center_11": list(payload["center_11_names"]),
            "regional_summary_26": list(payload["regional_summary_names"]),
            "center_plus_summary_37": list(payload["center_plus_summary_names"]),
            "spatial_pca_16": list(payload["spatial_pca_names"]),
        },
        "normalization_identity": payload["summary_scaler_state"],
        "supported_lookbacks": list(payload["supported_lookbacks"]),
    }
    meta_bytes = (json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    tmp_meta.write_bytes(meta_bytes)
    meta_sha = _sha256_bytes(meta_bytes)
    tmp_meta_sha.write_text(meta_sha + "\n", encoding="utf-8")

    os.replace(tmp_npz, npz_path)
    os.replace(tmp_meta, meta_path)
    os.replace(tmp_meta_sha, meta_sha_path)
    return npz_path


def load_temporal_feature_cache(
    cache_dir: Path,
    *,
    expected_dataset_fingerprint: str | None = None,
    expected_timestamps_sha256: str | None = None,
    expected_normalizer_fingerprint: str | None = None,
    expected_summary_definition_fingerprint: str | None = None,
    expected_pca_fingerprint: str | None = None,
    expected_feature_ordering: dict[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Load and fail-closed verify cached per-hour temporal tables (NPZ/metadata SHA-256, dtypes, shapes, finiteness)."""
    meta_path = cache_dir / "metadata.json"
    npz_path = cache_dir / "hourly_temporal_features.npz"
    meta_sha_path = cache_dir / "metadata.sha256"
    if not meta_path.exists() or not npz_path.exists() or not meta_sha_path.exists():
        raise FileNotFoundError(f"Incomplete temporal cache at {cache_dir} (requires npz, metadata.json, metadata.sha256)")

    expected_meta_sha = meta_sha_path.read_text(encoding="utf-8").strip()
    actual_meta_sha = _sha256_file_stream(meta_path)
    if actual_meta_sha != expected_meta_sha:
        raise ValueError(f"Temporal cache metadata SHA-256 mismatch: {actual_meta_sha} != {expected_meta_sha}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("cache_version") != "temporal_cache_v2":
        raise ValueError(f"Incompatible or stale temporal cache version: {meta.get('cache_version')!r}")

    recorded_npz_sha = meta.get("npz_sha256")
    actual_npz_sha = _sha256_file_stream(npz_path)
    if not recorded_npz_sha or actual_npz_sha != recorded_npz_sha:
        raise ValueError(f"Temporal cache NPZ content corrupted: {actual_npz_sha} != {recorded_npz_sha}")

    if expected_dataset_fingerprint is not None and meta.get("source_dataset_fingerprint") != expected_dataset_fingerprint:
        raise ValueError(
            f"Temporal cache dataset fingerprint mismatch: {meta.get('source_dataset_fingerprint')} != {expected_dataset_fingerprint}"
        )
    if expected_timestamps_sha256 is not None and meta.get("timestamps_sha256") != expected_timestamps_sha256:
        raise ValueError("Temporal cache timestamps SHA-256 mismatch.")
    if expected_normalizer_fingerprint is not None and meta.get("channel_normalizer_fingerprint") != expected_normalizer_fingerprint:
        raise ValueError("Temporal cache normalizer configuration fingerprint mismatch.")
    if expected_summary_definition_fingerprint is not None and meta.get("summary_definition_fingerprint") != expected_summary_definition_fingerprint:
        raise ValueError("Temporal cache regional summary definition fingerprint mismatch.")
    if expected_pca_fingerprint is not None and meta.get("pca_state_fingerprint") != expected_pca_fingerprint:
        raise ValueError("Temporal cache PCA state fingerprint mismatch.")

    expected_order = expected_feature_ordering or {
        "center_11": list(CANONICAL_DYNAMIC_CHANNELS),
        "regional_summary_26": list(REGIONAL_SUMMARY_FEATURES),
        "center_plus_summary_37": list(CANONICAL_DYNAMIC_CHANNELS) + list(REGIONAL_SUMMARY_FEATURES),
    }
    feat_meta = meta.get("feature_ordering", {})
    for key_o, exp_cols in expected_order.items():
        if list(feat_meta.get(key_o, [])) != list(exp_cols):
            raise ValueError(f"Temporal cache feature ordering mismatch for {key_o!r}.")

    expected_shapes = meta.get("array_shapes", {})
    expected_dtypes = meta.get("array_dtypes", {})
    with np.load(npz_path, allow_pickle=False) as arc:
        loaded: dict[str, np.ndarray] = {}
        for k in ("center_11", "regional_summary_26", "center_plus_summary_37", "spatial_pca_16", "timestamps_ns"):
            if k not in arc.files:
                raise ValueError(f"Temporal cache missing required array {k!r}.")
            arr = np.asarray(arc[k])
            exp_dt = "int64" if k == "timestamps_ns" else "float32"
            if str(arr.dtype) != exp_dt or (k in expected_dtypes and str(arr.dtype) != expected_dtypes[k]):
                raise ValueError(f"Temporal cache dtype mismatch for {k!r}: {arr.dtype} != {exp_dt}")
            if k in expected_shapes and list(arr.shape) != list(expected_shapes[k]):
                raise ValueError(f"Temporal cache shape mismatch for {k!r}: {list(arr.shape)} != {expected_shapes[k]}")
            if not np.isfinite(arr).all():
                raise ValueError(f"Temporal cache array {k!r} contains non-finite values.")
            loaded[k] = arr.copy()

        ts = validate_hourly_continuity_and_holdout(pd.DatetimeIndex(pd.to_datetime(loaded["timestamps_ns"], unit="ns", utc=True)))
        if _timestamps_sha256(ts) != meta.get("timestamps_sha256"):
            raise ValueError("Temporal cache timestamps corrupted vs metadata.")

        return {
            "timestamps": ts,
            "timestamps_sha256": meta["timestamps_sha256"],
            "dataset_fingerprint": meta["source_dataset_fingerprint"],
            "channel_normalizer_fingerprint": meta["channel_normalizer_fingerprint"],
            "summary_definition_fingerprint": meta["summary_definition_fingerprint"],
            "pca_state_fingerprint": meta.get("pca_state_fingerprint"),
            "npz_sha256": recorded_npz_sha,
            "metadata_sha256": expected_meta_sha,
            "train_hour_count": meta["train_hour_count"],
            "supported_lookbacks": meta["supported_lookbacks"],
            "center_11": loaded["center_11"],
            "center_11_names": feat_meta["center_11"],
            "regional_summary_26": loaded["regional_summary_26"],
            "regional_summary_names": feat_meta["regional_summary_26"],
            "center_plus_summary_37": loaded["center_plus_summary_37"],
            "center_plus_summary_names": feat_meta["center_plus_summary_37"],
            "spatial_pca_16": loaded["spatial_pca_16"],
            "spatial_pca_names": feat_meta["spatial_pca_16"],
            "summary_scaler_state": meta["normalization_identity"],
        }
