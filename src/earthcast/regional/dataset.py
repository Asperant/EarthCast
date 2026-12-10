"""Provider-independent PyTorch Dataset adapter and NumPy batch iterator for regional data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from earthcast.regional.config import PRIMARY_FORECAST_HORIZON_HOURS
from earthcast.regional.grid import RegionalGridConfig
from earthcast.regional.normalization import RegionalChannelNormalizer
from earthcast.regional.storage import open_regional_zarr_arrays, verify_zarr_stored_coordinates
from earthcast.regional.windows import SpatiotemporalWindowIndex, load_trusted_aligned_targets


class RegionalWeatherDataset:
    """Lazy, process-safe NumPy regional dataset backed by Zarr or an in-memory array."""

    def __init__(
        self,
        *,
        window_index: SpatiotemporalWindowIndex,
        store_path: Path | None = None,
        weather_array: np.ndarray | None = None,
        static_array: np.ndarray | None = None,
        normalizer: RegionalChannelNormalizer | None = None,
        include_static: bool = False,
        allow_partial: bool = False,
        allow_synthetic_normalizer_mismatch: bool = False,
    ) -> None:
        if store_path is None and weather_array is None:
            raise ValueError("Provide either store_path or weather_array")
        self.window_index = window_index
        self.store_path = Path(store_path) if store_path is not None else None
        self.normalizer = normalizer
        self.include_static = bool(include_static)
        self.allow_partial = bool(allow_partial)
        self.allow_synthetic_normalizer_mismatch = bool(allow_synthetic_normalizer_mismatch)

        self._in_memory_weather = weather_array
        self._in_memory_static = static_array
        # Process-local lazy handles for Zarr multiprocessing safety (never serialized across forks/spawns)
        self._zarr_weather: Any = None
        self._zarr_static: Any = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_zarr_weather"] = None
        state["_zarr_static"] = None
        return state

    def _ensure_open(self) -> tuple[Any, np.ndarray | None]:
        if self._in_memory_weather is not None:
            st = self._in_memory_static if self.include_static else None
            return self._in_memory_weather, st
        if self._zarr_weather is None:
            assert self.store_path is not None
            w_arr, s_arr, _, attrs = open_regional_zarr_arrays(
                self.store_path,
                allow_partial=self.allow_partial,
            )
            if self.normalizer is not None:
                grid = RegionalGridConfig.from_dict(json.loads(attrs["grid_config_json"]))
                self.normalizer.validate_against_store(
                    store_fingerprint=attrs.get("full_content_fingerprint_sha256"),
                    grid_n_cells=grid.n_cells,
                    allow_fingerprint_mismatch=self.allow_synthetic_normalizer_mismatch,
                    require_canonical_train_period=False,
                )
            self._zarr_weather = w_arr
            self._zarr_static = np.asarray(s_arr[:], dtype=np.float32) if s_arr is not None else None
        st = self._zarr_static if self.include_static else None
        return self._zarr_weather, st

    def __len__(self) -> int:
        return len(self.window_index)

    def __getitem__(self, idx: int) -> tuple[Any, Any]:
        weather_src, static_arr = self._ensure_open()
        x = self.window_index.slice_window(
            weather_src,
            idx,
            normalizer=self.normalizer,
            static_features=static_arr,
        )
        y = self.window_index.get_target(idx)
        return x, y

    @property
    def split(self) -> str:
        return self.window_index.split


class NumPyBatchIterator:
    """Deterministic NumPy batch iterator enforcing chronological eval ordering."""

    def __init__(
        self,
        dataset: RegionalWeatherDataset,
        *,
        batch_size: int = 32,
        shuffle: bool = False,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if dataset.split in ("dev", "eval") and shuffle:
            raise ValueError(f"Chronological ordering required for split={dataset.split!r}; shuffle=True is forbidden")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self) -> Iterator[tuple[Any, Any]]:
        n = len(self.dataset)
        indices = np.arange(n, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed)
            rng.shuffle(indices)
        for start in range(0, n, self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            if self.drop_last and len(batch_idx) < self.batch_size:
                break
            samples = [self.dataset[int(i)] for i in batch_idx]
            xs = [s[0] for s in samples]
            ys = [s[1] for s in samples]
            if isinstance(xs[0], dict):
                x_batch: Any = {
                    k: np.stack([item[k] for item in xs], axis=0)
                    for k in xs[0]
                }
            else:
                x_batch = np.stack(xs, axis=0)
            if isinstance(ys[0], dict):
                y_batch: Any = {
                    k: np.asarray([item[k] for item in ys])
                    for k in ys[0]
                }
            else:
                y_batch = np.asarray(ys)
            yield x_batch, y_batch


class TorchRegionalDataset(Dataset):
    """PyTorch Dataset adapter wrapping RegionalWeatherDataset."""

    def __init__(self, base_dataset: RegionalWeatherDataset) -> None:
        self.base_dataset = base_dataset

    def __len__(self) -> int:
        return len(self.base_dataset)

    @property
    def split(self) -> str:
        return self.base_dataset.split

    def __getitem__(self, idx: int) -> tuple[Any, Any]:
        x_np, y_np = self.base_dataset[idx]
        if isinstance(x_np, dict):
            x_t: Any = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in x_np.items()}
        else:
            x_t = torch.from_numpy(np.ascontiguousarray(x_np))
        if isinstance(y_np, dict):
            y_t: Any = {
                "temperature": torch.tensor(float(y_np["temperature"]), dtype=torch.float32),
                "rain": torch.tensor(int(y_np["rain"]), dtype=torch.int64),
            }
        elif self.base_dataset.window_index.target_mode == "classification":
            y_t = torch.tensor(int(y_np), dtype=torch.int64)
        else:
            y_t = torch.tensor(float(y_np), dtype=torch.float32)
        return x_t, y_t


def create_pytorch_dataloader(
    dataset: TorchRegionalDataset,
    *,
    batch_size: int = 32,
    shuffle: bool | None = None,
    num_workers: int = 0,
    seed: int = 42,
    drop_last: bool = False,
) -> DataLoader:
    """Create deterministic PyTorch DataLoader preserving dev/eval chronological order."""
    eff_shuffle = (dataset.split == "train") if shuffle is None else bool(shuffle)
    if dataset.split in ("dev", "eval") and eff_shuffle:
        raise ValueError(f"Chronological ordering required for split={dataset.split!r}; shuffle=True is forbidden")
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=eff_shuffle,
        num_workers=int(num_workers),
        drop_last=bool(drop_last),
        generator=gen if eff_shuffle else None,
        persistent_workers=bool(num_workers > 0),
    )


def build_regional_dataset(
    *,
    store_path: Path,
    split: str,
    lookback_hours: int = 24,
    mode: str = "spatiotemporal",
    target_mode: str = "regression",
    normalizer: RegionalChannelNormalizer | None = None,
    include_static: bool = False,
    include_tabular: bool = False,
    require_canonical_paths: bool = True,
    allow_partial: bool = False,
    allow_synthetic_normalizer_mismatch: bool = False,
    require_canonical_normalizer_period: bool | None = None,
    target_paths: dict[str, Path] | None = None,
) -> RegionalWeatherDataset:
    """Construct an aligned, lazy RegionalWeatherDataset directly from a regional Zarr store."""
    _, _, ts_utc, attrs = open_regional_zarr_arrays(store_path, allow_partial=allow_partial)
    grid = RegionalGridConfig.from_dict(json.loads(attrs["grid_config_json"]))
    verify_zarr_stored_coordinates(store_path, grid=grid, atol=1e-5, allow_partial=allow_partial)

    if normalizer is not None:
        req_canon_norm = (
            bool(require_canonical_paths)
            if require_canonical_normalizer_period is None
            else bool(require_canonical_normalizer_period)
        )
        normalizer.validate_against_store(
            store_fingerprint=attrs.get("full_content_fingerprint_sha256"),
            grid_n_cells=grid.n_cells,
            allow_fingerprint_mismatch=allow_synthetic_normalizer_mismatch,
            require_canonical_train_period=req_canon_norm,
        )

    tp = dict(target_paths or {})
    targets_df, tab_cols = load_trusted_aligned_targets(
        split=split,
        include_tabular=include_tabular or (mode == "hybrid"),
        require_canonical_paths=require_canonical_paths,
        **tp,
    )
    win_idx = SpatiotemporalWindowIndex.build(
        store_timestamps_utc=ts_utc,
        targets_df=targets_df,
        split=split,
        lookback_hours=lookback_hours,
        horizon_hours=PRIMARY_FORECAST_HORIZON_HOURS,
        grid=grid,
        mode=mode,
        target_mode=target_mode,
        tabular_cols=tab_cols if (include_tabular or mode == "hybrid") else None,
    )
    return RegionalWeatherDataset(
        window_index=win_idx,
        store_path=store_path,
        normalizer=normalizer,
        include_static=include_static,
        allow_partial=allow_partial,
        allow_synthetic_normalizer_mismatch=allow_synthetic_normalizer_mismatch,
    )
