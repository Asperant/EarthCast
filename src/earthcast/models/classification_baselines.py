"""Baseline models for 24-hour cumulative precipitation binary classification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.classification_metrics import _validate_binary_targets
from earthcast.models.baselines import _validate_utc_timestamps
from earthcast.preprocessing import NotFittedError


class MajorityClassBaseline:
    """Deterministic majority-class classifier learned exclusively from training labels.

    Produces deterministic class predictions only; does not expose fabricated
    probabilistic outputs.
    """

    def __init__(self) -> None:
        self.majority_class_: int | None = None
        self.positive_prevalence_: float | None = None
        self.n_samples_seen_: int | None = None

    @property
    def is_fitted_(self) -> bool:
        return self.majority_class_ is not None

    def fit(self, X: Any, y: ArrayLike) -> MajorityClassBaseline:
        del X
        y_arr = _validate_binary_targets(y)
        pos_rate = float(np.mean(y_arr == 1))
        self.positive_prevalence_ = pos_rate
        # Tie breaks deterministically to class 0
        self.majority_class_ = 1 if pos_rate > 0.5 else 0
        self.n_samples_seen_ = int(len(y_arr))
        return self

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        if not self.is_fitted_:
            raise NotFittedError("MajorityClassBaseline must be fitted before predict.")
        assert self.majority_class_ is not None
        n_rows = len(X)
        if n_rows < 1:
            raise ValueError("Input X must not be empty.")
        return np.full(n_rows, self.majority_class_, dtype=np.int64)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("MajorityClassBaseline must be fitted before serialization.")
        return {
            "type": "MajorityClassBaseline",
            "majority_class": self.majority_class_,
            "positive_prevalence": self.positive_prevalence_,
            "n_samples_seen": self.n_samples_seen_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> MajorityClassBaseline:
        if state.get("type") != "MajorityClassBaseline":
            raise ValueError("Invalid MajorityClassBaseline state payload.")
        model = cls()
        model.majority_class_ = int(state["majority_class"])
        model.positive_prevalence_ = float(state["positive_prevalence"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> MajorityClassBaseline:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))


class HistoricalPrevalenceBaseline:
    """Constant probabilistic baseline predicting training-period event prevalence."""

    def __init__(self, *, threshold: float = 0.5) -> None:
        if not np.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must lie in [0, 1].")
        self.threshold = float(threshold)
        self.prevalence_: float | None = None
        self.n_samples_seen_: int | None = None

    @property
    def is_fitted_(self) -> bool:
        return self.prevalence_ is not None

    def fit(self, X: Any, y: ArrayLike) -> HistoricalPrevalenceBaseline:
        del X
        y_arr = _validate_binary_targets(y)
        self.prevalence_ = float(np.mean(y_arr == 1))
        self.n_samples_seen_ = int(len(y_arr))
        return self

    def predict_proba(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        if not self.is_fitted_:
            raise NotFittedError("HistoricalPrevalenceBaseline must be fitted before predict_proba.")
        assert self.prevalence_ is not None
        n_rows = len(X)
        if n_rows < 1:
            raise ValueError("Input X must not be empty.")
        return np.full(n_rows, self.prevalence_, dtype=np.float64)

    def predict(
        self, X: pd.DataFrame | ArrayLike, *, threshold: float | None = None
    ) -> np.ndarray:
        thr = self.threshold if threshold is None else float(threshold)
        return (self.predict_proba(X) >= thr).astype(np.int64)


class CalendarProbabilityBaseline:
    """Smoothed monthly-hourly rain event probability baseline fitted on training data.

    Uses Beta-binomial empirical Bayes smoothing toward the global training prevalence:
        p(month, hour) = (pos_count + smoothing * p_global) / (total_count + smoothing)

    Fallback order for unseen calendar groups:
    1. Exact ``(month, hour_utc)`` smoothed probability.
    2. Smoothed ``month`` probability.
    3. Smoothed ``hour_utc`` probability.
    4. Global training prevalence ``p_global``.
    """

    def __init__(
        self,
        *,
        smoothing: float = 1.0,
        threshold: float = 0.5,
        timestamp_column: str = "forecast_origin",
    ) -> None:
        if not np.isfinite(smoothing) or smoothing < 0.0:
            raise ValueError("smoothing must be finite and non-negative.")
        if not np.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must lie in [0, 1].")
        self.smoothing = float(smoothing)
        self.threshold = float(threshold)
        self.timestamp_column = timestamp_column
        self.group_probs_: dict[tuple[int, int], float] = {}
        self.month_probs_: dict[int, float] = {}
        self.hour_probs_: dict[int, float] = {}
        self.global_prevalence_: float | None = None
        self.n_samples_seen_: int | None = None

    @property
    def is_fitted_(self) -> bool:
        return self.global_prevalence_ is not None and len(self.group_probs_) > 0

    def _extract_timestamps(self, timestamps_or_frame: pd.DataFrame | pd.Series | pd.DatetimeIndex | ArrayLike) -> pd.DatetimeIndex:
        if isinstance(timestamps_or_frame, pd.DataFrame):
            if timestamps_or_frame.empty:
                raise ValueError("Input DataFrame must not be empty.")
            if self.timestamp_column not in timestamps_or_frame.columns:
                raise ValueError(f"DataFrame must contain '{self.timestamp_column}'.")
            return _validate_utc_timestamps(timestamps_or_frame[self.timestamp_column])
        return _validate_utc_timestamps(timestamps_or_frame)

    def fit(
        self,
        timestamps_or_frame: pd.DataFrame | pd.Series | pd.DatetimeIndex | ArrayLike,
        y: ArrayLike,
    ) -> CalendarProbabilityBaseline:
        ts = self._extract_timestamps(timestamps_or_frame)
        y_arr = _validate_binary_targets(y)
        if len(ts) != len(y_arr):
            raise ValueError("Timestamps length does not match target labels length.")

        p_global = float(np.mean(y_arr == 1))
        self.global_prevalence_ = p_global
        self.n_samples_seen_ = int(len(y_arr))
        s = self.smoothing

        df = pd.DataFrame(
            {"month": ts.month.astype(int), "hour": ts.hour.astype(int), "y": y_arr}
        )
        mh = df.groupby(["month", "hour"], sort=True)["y"].agg(["sum", "count"])
        self.group_probs_ = {
            (int(m), int(h)): float((row["sum"] + s * p_global) / (row["count"] + s))
            for (m, h), row in mh.iterrows()
        }
        mo = df.groupby("month", sort=True)["y"].agg(["sum", "count"])
        self.month_probs_ = {
            int(m): float((row["sum"] + s * p_global) / (row["count"] + s))
            for m, row in mo.iterrows()
        }
        hr = df.groupby("hour", sort=True)["y"].agg(["sum", "count"])
        self.hour_probs_ = {
            int(h): float((row["sum"] + s * p_global) / (row["count"] + s))
            for h, row in hr.iterrows()
        }
        return self

    def predict_proba(
        self, timestamps_or_frame: pd.DataFrame | pd.Series | pd.DatetimeIndex | ArrayLike
    ) -> np.ndarray:
        if not self.is_fitted_:
            raise NotFittedError("CalendarProbabilityBaseline must be fitted before predict_proba.")
        assert self.global_prevalence_ is not None
        ts = self._extract_timestamps(timestamps_or_frame)
        months = ts.month.to_numpy(dtype=int)
        hours = ts.hour.to_numpy(dtype=int)
        probs = np.empty(len(ts), dtype=np.float64)
        for idx, (m, h) in enumerate(zip(months, hours)):
            key = (int(m), int(h))
            if key in self.group_probs_:
                probs[idx] = self.group_probs_[key]
            elif int(m) in self.month_probs_:
                probs[idx] = self.month_probs_[int(m)]
            elif int(h) in self.hour_probs_:
                probs[idx] = self.hour_probs_[int(h)]
            else:
                probs[idx] = self.global_prevalence_
        return probs

    def predict(
        self,
        timestamps_or_frame: pd.DataFrame | pd.Series | pd.DatetimeIndex | ArrayLike,
        *,
        threshold: float | None = None,
    ) -> np.ndarray:
        thr = self.threshold if threshold is None else float(threshold)
        return (self.predict_proba(timestamps_or_frame) >= thr).astype(np.int64)


class PrecipitationPersistenceBaseline:
    """Deterministic persistence baseline using preceding 24 h cumulative rainfall at origin t.

    Predicts 1 if ``precipitation_rolling_sum_24h(t) >= rain_threshold_mm``, else 0.
    Produces deterministic binary predictions only (no fabricated probabilities).
    """

    def __init__(
        self,
        *,
        rain_threshold_mm: float = 1.0,
        feature_column: str = "precipitation_rolling_sum_24h",
        feature_index: int = 0,
    ) -> None:
        if not np.isfinite(rain_threshold_mm) or rain_threshold_mm < 0.0:
            raise ValueError("rain_threshold_mm must be finite and non-negative.")
        self.rain_threshold_mm = float(rain_threshold_mm)
        self.feature_column = feature_column
        self.feature_index = int(feature_index)
        self.is_fitted_: bool = False
        self.n_features_in_: int | None = None

    def _extract_precip_sum(self, X: pd.DataFrame | ArrayLike) -> tuple[np.ndarray, int]:
        if isinstance(X, pd.DataFrame):
            if X.empty:
                raise ValueError("Input DataFrame must not be empty.")
            if self.feature_column not in X.columns:
                raise ValueError(f"DataFrame must contain '{self.feature_column}'.")
            vals = pd.to_numeric(X[self.feature_column], errors="coerce").to_numpy(
                dtype=np.float64, copy=True
            )
            if not np.isfinite(vals).all():
                raise ValueError(f"Column '{self.feature_column}' contains NaN or infinite values.")
            return vals, int(X.shape[1])

        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            if arr.size == 0:
                raise ValueError("Input array must not be empty.")
            if not np.isfinite(arr).all():
                raise ValueError("Input values contain NaN or infinite entries.")
            return arr, 1
        if arr.ndim == 2:
            if arr.shape[0] == 0 or arr.shape[1] == 0:
                raise ValueError("Input 2D array must be non-empty.")
            if self.feature_index >= arr.shape[1]:
                raise ValueError("feature_index out of range.")
            vals = arr[:, self.feature_index]
            if not np.isfinite(vals).all():
                raise ValueError("Input values contain NaN or infinite entries.")
            return vals, int(arr.shape[1])
        raise ValueError(f"Expected 1D or 2D input; got {arr.ndim}D.")

    def fit(self, X: pd.DataFrame | ArrayLike, y: ArrayLike | None = None) -> PrecipitationPersistenceBaseline:
        del y
        _, n_feat = self._extract_precip_sum(X)
        self.n_features_in_ = n_feat
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        if not self.is_fitted_:
            raise NotFittedError("PrecipitationPersistenceBaseline must be fitted before predict.")
        vals, _ = self._extract_precip_sum(X)
        return (vals >= self.rain_threshold_mm).astype(np.int64)
