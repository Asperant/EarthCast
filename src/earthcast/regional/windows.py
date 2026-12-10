"""Leakage-safe lazy spatiotemporal window indexing and benchmark target alignment."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.classification_data import (
    DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    DEFAULT_CLASSIFICATION_TRAIN_PATH,
    DEFAULT_CLASSIFICATION_VAL_PATH,
    validate_classification_paths_before_read,
)
from earthcast.experiments import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SPLIT_MANIFEST_PATH,
    DEFAULT_TRAIN_PATH,
    DEFAULT_VAL_PATH,
    TRUSTED_REGRESSION_FINGERPRINTS,
    load_feature_manifest,
    load_split_manifest,
    validate_input_paths_before_read,
)
from earthcast.regional.config import (
    CANONICAL_DYNAMIC_CHANNELS,
    PARTITION_RANGES_UTC,
    PRIMARY_FORECAST_HORIZON_HOURS,
    validate_permitted_timestamps,
)
from earthcast.regional.grid import RegionalGridConfig
from earthcast.regional.normalization import RegionalChannelNormalizer

VALID_WINDOW_MODES: tuple[str, ...] = ("spatial", "temporal", "spatiotemporal", "hybrid")
VALID_TARGET_MODES: tuple[str, ...] = ("regression", "classification", "multitask")

TRUSTED_CLASSIFICATION_FINGERPRINTS: dict[str, str] = {
    "train": "f813873401c420ed2a9d7b458f38120c5d38744ced3f4467042bfbdfa6c186c7",
    "validation": "62ef13e317fcb8990053b1c752fd0feaf1113d40db2f8b0090e79367112449dc",
}
EXPECTED_CANONICAL_SPLIT_ORIGINS: dict[str, int] = {
    "train": 69936,
    "dev": 8736,
    "eval": 8760,
}
FORBIDDEN_TARGET_AND_TIMESTAMP_COLUMNS: frozenset[str] = frozenset(
    {
        "forecast_origin",
        "target_timestamp",
        "target_temperature_24h",
        "target_rain_24h",
        "target_precipitation_sum_24h",
    }
)


def _extract_partition_split_bounds(split: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    if split not in PARTITION_RANGES_UTC:
        raise ValueError(f"Unsupported partition split {split!r}; expected one of {tuple(PARTITION_RANGES_UTC)}")
    return PARTITION_RANGES_UTC[split]


def load_trusted_aligned_targets(
    *,
    split: str,
    reg_train_path: Path = DEFAULT_TRAIN_PATH,
    reg_val_path: Path = DEFAULT_VAL_PATH,
    cls_train_path: Path = DEFAULT_CLASSIFICATION_TRAIN_PATH,
    cls_val_path: Path = DEFAULT_CLASSIFICATION_VAL_PATH,
    reg_split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
    cls_split_manifest_path: Path = DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    feature_manifest_path: Path = DEFAULT_MANIFEST_PATH,
    expected_reg_train_sha256: str | None = None,
    expected_reg_val_sha256: str | None = None,
    expected_cls_train_sha256: str | None = None,
    expected_cls_val_sha256: str | None = None,
    include_tabular: bool = False,
    require_canonical_paths: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Load guarded regression and classification benchmark targets joined on exact forecast_origin.

    Validates canonical paths, split manifests, and SHA-256 fingerprints before reading any parquet,
    enforces 2025 holdout exclusion on both forecast_origin and target_timestamp, verifies exact
    24h target_timestamp horizon alignment, and ensures target columns never enter model features.
    """
    split_start, split_end = _extract_partition_split_bounds(split)

    reg_manifest: dict[str, Any] | None = None
    cls_manifest: dict[str, Any] | None = None
    if require_canonical_paths:
        if not Path(reg_split_manifest_path).exists():
            raise FileNotFoundError(f"Canonical regression split manifest not found: {reg_split_manifest_path}")
        if not Path(cls_split_manifest_path).exists():
            raise FileNotFoundError(f"Canonical classification split manifest not found: {cls_split_manifest_path}")
        reg_manifest = load_split_manifest(reg_split_manifest_path)
        cls_manifest = json.loads(Path(cls_split_manifest_path).read_text(encoding="utf-8"))
        exp_reg_train_sha = expected_reg_train_sha256 or TRUSTED_REGRESSION_FINGERPRINTS["train"]
        exp_reg_val_sha = expected_reg_val_sha256 or TRUSTED_REGRESSION_FINGERPRINTS["validation"]
        exp_cls_train_sha = expected_cls_train_sha256 or TRUSTED_CLASSIFICATION_FINGERPRINTS["train"]
        exp_cls_val_sha = expected_cls_val_sha256 or TRUSTED_CLASSIFICATION_FINGERPRINTS["validation"]
    else:
        if Path(reg_split_manifest_path).exists():
            reg_manifest = load_split_manifest(reg_split_manifest_path)
        if Path(cls_split_manifest_path).exists():
            cls_manifest = json.loads(Path(cls_split_manifest_path).read_text(encoding="utf-8"))
        exp_reg_train_sha = expected_reg_train_sha256
        exp_reg_val_sha = expected_reg_val_sha256
        exp_cls_train_sha = expected_cls_train_sha256
        exp_cls_val_sha = expected_cls_val_sha256

    validate_input_paths_before_read(
        reg_train_path,
        reg_val_path,
        split_manifest=reg_manifest,
        expected_train_sha256=exp_reg_train_sha,
        expected_val_sha256=exp_reg_val_sha,
        require_canonical_paths=require_canonical_paths,
    )
    validate_classification_paths_before_read(
        cls_train_path,
        cls_val_path,
        split_manifest=cls_manifest,
        expected_train_sha256=exp_cls_train_sha,
        expected_val_sha256=exp_cls_val_sha,
        require_canonical_paths=require_canonical_paths,
    )

    feature_cols: list[str] = []
    if include_tabular:
        manifest = load_feature_manifest(feature_manifest_path)
        feature_cols = [item["feature_name"] for item in manifest["features"]]
        forbidden = sorted(set(feature_cols) & FORBIDDEN_TARGET_AND_TIMESTAMP_COLUMNS)
        if forbidden:
            raise ValueError(f"Target/timestamp columns leaked into tabular feature list: {forbidden}")

    reg_path = reg_train_path if split == "train" else reg_val_path
    cls_path = cls_train_path if split == "train" else cls_val_path

    reg_cols = ["forecast_origin", "target_timestamp", "target_temperature_24h", *feature_cols]
    cls_cols = ["forecast_origin", "target_timestamp", "target_rain_24h", "target_precipitation_sum_24h"]

    reg_df = pd.read_parquet(reg_path, columns=reg_cols)
    cls_df = pd.read_parquet(cls_path, columns=cls_cols)

    reg_df["forecast_origin"] = pd.to_datetime(reg_df["forecast_origin"], utc=True)
    reg_df["target_timestamp"] = pd.to_datetime(reg_df["target_timestamp"], utc=True)
    cls_df["forecast_origin"] = pd.to_datetime(cls_df["forecast_origin"], utc=True)
    cls_df["target_timestamp"] = pd.to_datetime(cls_df["target_timestamp"], utc=True)

    # Strict holdout rejection across both origin and target timestamps
    for col_name, series_ts in (
        ("reg.forecast_origin", reg_df["forecast_origin"]),
        ("reg.target_timestamp", reg_df["target_timestamp"]),
        ("cls.forecast_origin", cls_df["forecast_origin"]),
        ("cls.target_timestamp", cls_df["target_timestamp"]),
    ):
        if bool((series_ts.dt.year >= 2025).any()):
            raise PermissionError(f"Forbidden 2025+ timestamp detected in target parquet column {col_name}")

    # Enforce unique forecast origins before filtering and joining
    if reg_df["forecast_origin"].duplicated().any():
        raise ValueError("Duplicate forecast_origin detected in regression target parquet")
    if cls_df["forecast_origin"].duplicated().any():
        raise ValueError("Duplicate forecast_origin detected in classification target parquet")

    # Verify explicit target_timestamp equals forecast_origin + 24h in both datasets
    horizon_delta = pd.Timedelta(hours=PRIMARY_FORECAST_HORIZON_HOURS)
    if not bool((reg_df["target_timestamp"] == reg_df["forecast_origin"] + horizon_delta).all()):
        raise ValueError("Regression target_timestamp does not match forecast_origin + 24h")
    if not bool((cls_df["target_timestamp"] == cls_df["forecast_origin"] + horizon_delta).all()):
        raise ValueError("Classification target_timestamp does not match forecast_origin + 24h")

    # Filter partition strictly by both origin AND actual target_timestamp bounds
    reg_mask = (
        (reg_df["forecast_origin"] >= split_start)
        & (reg_df["forecast_origin"] <= split_end)
        & (reg_df["target_timestamp"] <= split_end)
    )
    cls_mask = (
        (cls_df["forecast_origin"] >= split_start)
        & (cls_df["forecast_origin"] <= split_end)
        & (cls_df["target_timestamp"] <= split_end)
    )
    reg_df = reg_df.loc[reg_mask].sort_values("forecast_origin").reset_index(drop=True)
    cls_df = cls_df.loc[cls_mask].sort_values("forecast_origin").reset_index(drop=True)

    merged = reg_df.merge(
        cls_df,
        on="forecast_origin",
        how="inner",
        validate="one_to_one",
        suffixes=("_reg", "_cls"),
    )
    if len(merged) != len(reg_df) or len(merged) != len(cls_df):
        raise ValueError(
            f"Regression/classification origin alignment mismatch for {split}: "
            f"reg={len(reg_df)}, cls={len(cls_df)}, joined={len(merged)}"
        )
    if merged.empty:
        raise ValueError(f"Empty target dataset after alignment for split={split!r}")
    if not bool((merged["target_timestamp_reg"] == merged["target_timestamp_cls"]).all()):
        raise ValueError(f"Joined target_timestamp mismatch between regression and classification for split={split!r}")
    merged = merged.drop(columns=["target_timestamp_cls"]).rename(columns={"target_timestamp_reg": "target_timestamp"})

    temp_vals = merged["target_temperature_24h"].to_numpy(dtype=np.float64)
    precip_vals = merged["target_precipitation_sum_24h"].to_numpy(dtype=np.float64)
    rain_vals = merged["target_rain_24h"].to_numpy(dtype=np.int64)
    if not (np.all(np.isfinite(temp_vals)) and np.all(np.isfinite(precip_vals))):
        raise ValueError(f"Non-finite target values detected in split={split!r}")
    if bool(np.any(precip_vals < -1e-12)):
        raise ValueError(f"Negative precipitation target totals detected in split={split!r}")
    if not set(np.unique(rain_vals).tolist()).issubset({0, 1}):
        raise ValueError(f"Non-binary target_rain_24h values detected in split={split!r}")
    if not np.array_equal(rain_vals, (precip_vals >= 1.0).astype(np.int64)):
        raise ValueError(f"Binary precipitation label inconsistency detected in split={split!r}")

    return merged, feature_cols


def build_target_alignment_summary(
    store_timestamps_utc: pd.DatetimeIndex,
    *,
    reg_train_path: Path = DEFAULT_TRAIN_PATH,
    reg_val_path: Path = DEFAULT_VAL_PATH,
    cls_train_path: Path = DEFAULT_CLASSIFICATION_TRAIN_PATH,
    cls_val_path: Path = DEFAULT_CLASSIFICATION_VAL_PATH,
    reports_dir: Path | None = None,
    require_canonical_paths: bool = True,
    require_full_coverage: bool = True,
) -> dict[str, Any]:
    """Verify exact timestamp alignment between regional tensor timestamps and existing benchmark targets."""
    validate_permitted_timestamps(store_timestamps_utc)
    ts_set = set(store_timestamps_utc.tz_convert("UTC"))

    splits_report: dict[str, Any] = {}
    for split in ("train", "dev", "eval"):
        df, _ = load_trusted_aligned_targets(
            split=split,
            reg_train_path=reg_train_path,
            reg_val_path=reg_val_path,
            cls_train_path=cls_train_path,
            cls_val_path=cls_val_path,
            include_tabular=False,
            require_canonical_paths=require_canonical_paths,
        )
        origins = pd.DatetimeIndex(df["forecast_origin"]).tz_convert("UTC")
        targets_ts = pd.DatetimeIndex(df["target_timestamp"]).tz_convert("UTC")
        horizon_exact = bool((targets_ts == origins + pd.Timedelta(hours=PRIMARY_FORECAST_HORIZON_HOURS)).all())
        if not horizon_exact:
            raise ValueError(f"Target timestamp horizon mismatch in split={split!r}")
        if require_canonical_paths and len(origins) != EXPECTED_CANONICAL_SPLIT_ORIGINS[split]:
            raise ValueError(
                f"Expected {EXPECTED_CANONICAL_SPLIT_ORIGINS[split]} canonical origins for split={split!r}, got {len(origins)}"
            )

        matched_mask = np.array([t in ts_set for t in origins], dtype=bool)
        matched_count = int(np.sum(matched_mask))
        if require_full_coverage and matched_count != len(origins):
            raise ValueError(
                f"Regional store missing {len(origins) - matched_count} forecast origins for split={split!r}"
            )
        y_rain = df["target_rain_24h"].to_numpy(dtype=np.int64)
        y_sum = df["target_precipitation_sum_24h"].to_numpy(dtype=np.float64)
        binary_consistent = bool(np.array_equal(y_rain, (y_sum >= 1.0).astype(np.int64)))
        if not binary_consistent:
            raise ValueError(f"Binary precipitation label inconsistency detected in split={split!r}")

        df_m = df.loc[matched_mask]
        splits_report[split] = {
            "n_origins": int(len(df)),
            "first_origin_utc": origins[0].isoformat(),
            "last_origin_utc": origins[-1].isoformat(),
            "first_target_utc": targets_ts[0].isoformat(),
            "last_target_utc": targets_ts[-1].isoformat(),
            "target_timestamp_horizon_exact": horizon_exact,
            "matched_in_regional_store": matched_count,
            "missing_from_regional_store": int(len(origins) - matched_count),
            "temp_mean_degC": float(df_m["target_temperature_24h"].mean()) if matched_count else None,
            "temp_std_degC": float(df_m["target_temperature_24h"].std(ddof=0)) if matched_count else None,
            "rain_positive_count": int(df_m["target_rain_24h"].sum()) if matched_count else 0,
            "rain_positive_rate": float(df_m["target_rain_24h"].mean()) if matched_count else None,
            "binary_label_exact_consistency": binary_consistent,
        }

    report = {
        "target_source": "Canonical EarthCast Task 02/05 single-cell benchmark parquets (untouched)",
        "canonical_paths_and_sha256_verified": bool(require_canonical_paths),
        "holdout_2025_accessed": False,
        "horizon_hours": PRIMARY_FORECAST_HORIZON_HOURS,
        "full_coverage_verified": all(v["missing_from_regional_store"] == 0 for v in splits_report.values()),
        "splits": splits_report,
        "target_columns_excluded_from_inputs": True,
    }
    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "target-alignment-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


@dataclass
class SpatiotemporalWindowIndex:
    """Memory-lightweight index mapping sample positions to causal Zarr/array slices."""

    split: str
    origin_indices: np.ndarray
    origin_timestamps_utc: pd.DatetimeIndex
    lookback_hours: int
    horizon_hours: int
    grid: RegionalGridConfig
    mode: str
    target_mode: str
    y_reg: np.ndarray
    y_cls: np.ndarray
    y_precip_sum: np.ndarray
    tabular_features: np.ndarray | None = None
    tabular_feature_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in VALID_WINDOW_MODES:
            raise ValueError(f"Unsupported mode {self.mode!r}; expected one of {VALID_WINDOW_MODES}")
        if self.target_mode not in VALID_TARGET_MODES:
            raise ValueError(f"Unsupported target_mode {self.target_mode!r}; expected one of {VALID_TARGET_MODES}")
        if self.lookback_hours < 1:
            raise ValueError(f"lookback_hours must be >= 1, got {self.lookback_hours}")
        if self.mode == "spatial" and self.lookback_hours != 1:
            raise ValueError("Spatial snapshot mode requires lookback_hours=1")
        if self.mode == "hybrid" and self.tabular_features is None:
            raise ValueError("Hybrid mode requires tabular_features")
        if self.tabular_features is not None and len(self.tabular_features) != len(self.origin_indices):
            raise ValueError("tabular_features row count mismatch with origin_indices")

    def __len__(self) -> int:
        return int(len(self.origin_indices))

    @classmethod
    def build(
        cls,
        *,
        store_timestamps_utc: pd.DatetimeIndex,
        targets_df: pd.DataFrame,
        split: str,
        lookback_hours: int = 24,
        horizon_hours: int = PRIMARY_FORECAST_HORIZON_HOURS,
        grid: RegionalGridConfig | None = None,
        mode: str = "spatiotemporal",
        target_mode: str = "regression",
        tabular_cols: list[str] | None = None,
    ) -> "SpatiotemporalWindowIndex":
        """Build causal sample index guaranteeing X[t-L+1 : t+1] continuity and zero future leak."""
        validate_permitted_timestamps(store_timestamps_utc)
        g = grid or RegionalGridConfig()
        ts_store = store_timestamps_utc.tz_convert("UTC")
        if not ts_store.is_monotonic_increasing or ts_store.has_duplicates:
            raise ValueError("Store timestamps must be strictly monotonic hourly UTC without duplicates")

        # Verify hourly grid continuity across the store
        if len(ts_store) > 1:
            diffs = np.diff(ts_store.asi8) // 1_000_000_000
            if not bool(np.all(diffs == 3600)):
                raise ValueError("Missing hours detected in regional store timestamps")

        split_start, split_end = _extract_partition_split_bounds(split)
        origins = pd.DatetimeIndex(pd.to_datetime(targets_df["forecast_origin"], utc=True))
        if bool((origins < split_start).any()) or bool((origins > split_end).any()):
            raise ValueError(f"Target origins fall outside partition {split!r}: [{split_start}, {split_end}]")
        target_times = origins + pd.Timedelta(hours=horizon_hours)
        if bool((target_times > split_end).any()):
            raise PermissionError(
                f"Target interval crosses partition boundary {split_end} for split={split!r}"
            )

        ts_to_pos = {t: idx for idx, t in enumerate(ts_store)}
        origin_pos = np.empty(len(origins), dtype=np.int64)
        for i, t in enumerate(origins):
            pos = ts_to_pos.get(t)
            if pos is None:
                raise KeyError(f"Forecast origin {t.isoformat()} missing from regional store")
            start_pos = pos - lookback_hours + 1
            if start_pos < 0:
                raise ValueError(
                    f"Insufficient lookback history ({lookback_hours}h) for origin {t.isoformat()} at index {pos}"
                )
            # Confirm exact causal timestamp bounds
            expected_start_t = t - pd.Timedelta(hours=lookback_hours - 1)
            if ts_store[start_pos] != expected_start_t or ts_store[pos] != t:
                raise ValueError(f"Non-contiguous window around origin {t.isoformat()}")
            origin_pos[i] = pos

        tab_arr: np.ndarray | None = None
        tab_names: tuple[str, ...] = ()
        if tabular_cols:
            forbidden = {"forecast_origin", "target_temperature_24h", "target_rain_24h", "target_precipitation_sum_24h"}
            bad = forbidden.intersection(tabular_cols)
            if bad:
                raise ValueError(f"Forbidden target/metadata columns in tabular_cols: {sorted(bad)}")
            tab_arr = targets_df[tabular_cols].to_numpy(dtype=np.float32)
            tab_names = tuple(tabular_cols)

        return cls(
            split=split,
            origin_indices=origin_pos,
            origin_timestamps_utc=origins,
            lookback_hours=lookback_hours,
            horizon_hours=horizon_hours,
            grid=g,
            mode=mode,
            target_mode=target_mode,
            y_reg=targets_df["target_temperature_24h"].to_numpy(dtype=np.float32),
            y_cls=targets_df["target_rain_24h"].to_numpy(dtype=np.int64),
            y_precip_sum=targets_df["target_precipitation_sum_24h"].to_numpy(dtype=np.float32),
            tabular_features=tab_arr,
            tabular_feature_names=tab_names,
        )

    def get_target(self, idx: int) -> Any:
        if self.target_mode == "regression":
            return np.float32(self.y_reg[idx])
        if self.target_mode == "classification":
            return np.int64(self.y_cls[idx])
        return {"temperature": np.float32(self.y_reg[idx]), "rain": np.int64(self.y_cls[idx])}

    def slice_window(
        self,
        weather_source: Any,
        idx: int,
        *,
        normalizer: RegionalChannelNormalizer | None = None,
        static_features: np.ndarray | None = None,
    ) -> Any:
        """Lazily retrieve one sample input strictly bounded at [t-L+1 : t+1]."""
        end_exclusive = int(self.origin_indices[idx]) + 1
        start_inclusive = end_exclusive - self.lookback_hours
        if start_inclusive < 0:
            raise IndexError("Window start index became negative")

        # Raw slice: (L, C, H, W)
        if self.mode == "temporal":
            raw_seq = np.asarray(
                weather_source[
                    start_inclusive:end_exclusive,
                    :,
                    self.grid.center_row,
                    self.grid.center_col,
                ],
                dtype=np.float32,
            )  # (L, C)
            if normalizer is not None:
                raw_seq = normalizer.transform(raw_seq, channel_axis=1, dtype=np.float32)
            return raw_seq

        raw_win = np.asarray(weather_source[start_inclusive:end_exclusive], dtype=np.float32)  # (L, C, H, W)
        if normalizer is not None:
            raw_win = normalizer.transform(raw_win, channel_axis=1, dtype=np.float32)

        if self.mode == "spatial":
            out = raw_win[-1]  # (C, H, W)
            if static_features is not None:
                out = np.concatenate([out, static_features.astype(np.float32, copy=False)], axis=0)
            return out

        if self.mode == "spatiotemporal":
            if static_features is not None:
                st_b = np.broadcast_to(
                    static_features.astype(np.float32, copy=False)[None, ...],
                    (raw_win.shape[0], *static_features.shape),
                )
                raw_win = np.concatenate([raw_win, st_b], axis=1)
            return raw_win

        # Hybrid mode
        reg_tensor = raw_win[-1] if self.lookback_hours == 1 else raw_win
        if static_features is not None:
            if reg_tensor.ndim == 3:
                reg_tensor = np.concatenate([reg_tensor, static_features.astype(np.float32, copy=False)], axis=0)
            else:
                st_b = np.broadcast_to(
                    static_features.astype(np.float32, copy=False)[None, ...],
                    (reg_tensor.shape[0], *static_features.shape),
                )
                reg_tensor = np.concatenate([reg_tensor, st_b], axis=1)
        assert self.tabular_features is not None
        return {"regional": reg_tensor, "tabular": self.tabular_features[idx]}
