"""Frozen preprocessing restoration from verified production bundles (zero fit)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from earthcast.preprocessing import Standardizer
from earthcast.regional.normalization import RegionalChannelNormalizer
from earthcast.serving.bundles import LoadedProductionBundle


@dataclass(frozen=True)
class FrozenBundlePreprocessor:
    regional_normalizer: RegionalChannelNormalizer
    sc140: Standardizer
    static_scaled: np.ndarray
    d140_cols: tuple[str, ...]
    dynamic_channels: tuple[str, ...]

    @classmethod
    def from_bundle(cls, bundle: LoadedProductionBundle) -> FrozenBundlePreprocessor:
        prep = bundle.preprocessing_state
        reg_norm = RegionalChannelNormalizer.from_dict(prep["regional_normalizer"])
        sc140 = Standardizer.from_state(prep["tabular"]["sc140"])
        d140_cols = tuple(str(c) for c in bundle.feature_ordering["tabular_D_140"])
        dyn_cols = tuple(str(c) for c in bundle.feature_ordering["dynamic_channels_11"])
        if tuple(sc140.feature_names_in_ or ()) != d140_cols:
            raise ValueError("Frozen sc140 feature_names_in_ mismatch against bundle feature_ordering.json.")
        return cls(
            regional_normalizer=reg_norm,
            sc140=sc140,
            static_scaled=np.ascontiguousarray(bundle.static_scaled, dtype=np.float32),
            d140_cols=d140_cols,
            dynamic_channels=dyn_cols,
        )

    def transform_regional(self, weather_raw: np.ndarray) -> np.ndarray:
        """Transform (T, 11, 9, 9) raw regional weather using frozen training statistics."""
        return np.ascontiguousarray(
            self.regional_normalizer.transform(weather_raw, channel_axis=1, dtype=np.float32),
            dtype=np.float32,
        )

    def transform_tabular_140(self, x_raw_140: np.ndarray) -> np.ndarray:
        """Standardize (N, 140) causal tabular features using frozen sc140."""
        return np.ascontiguousarray(
            self.sc140.transform(np.asarray(x_raw_140, dtype=np.float64)),
            dtype=np.float32,
        )
