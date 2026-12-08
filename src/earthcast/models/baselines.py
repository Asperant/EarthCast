"""Baseline weather forecasting models: Persistence and Historical Climatology."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.preprocessing import NotFittedError


def _validate_utc_timestamps(values: pd.Series | pd.DatetimeIndex | ArrayLike) -> pd.DatetimeIndex:
    """Parse timestamps and require explicit timezone awareness normalized to UTC."""
    if isinstance(values, pd.DatetimeIndex):
        parsed = values
    elif isinstance(values, pd.Series):
        parsed = pd.to_datetime(values, errors="coerce")
        if not isinstance(parsed.dtype, pd.DatetimeTZDtype):
            raise ValueError("Timestamps must include an explicit UTC timezone.")
        parsed = pd.DatetimeIndex(parsed)
    else:
        arr = list(values) if not isinstance(values, (list, tuple, np.ndarray)) else values
        if len(arr) == 0:
            raise ValueError("Timestamps must not be empty.")
        parsed = pd.to_datetime(arr, errors="coerce")
        if not isinstance(parsed, pd.DatetimeIndex):
            raise ValueError("Timestamps could not be converted to a DatetimeIndex.")

    if len(parsed) == 0:
        raise ValueError("Timestamps must not be empty.")
    if parsed.isna().any():
        raise ValueError("Timestamps contain invalid or missing values.")
    if parsed.tz is None:
        raise ValueError("Timestamps must include an explicit UTC timezone.")
    return parsed.tz_convert("UTC")


def _validate_horizon_columns(frame: pd.DataFrame, horizon_hours: int) -> None:
    """Validate horizon alignment when both forecast_origin and target_timestamp exist."""
    if "forecast_origin" in frame.columns and "target_timestamp" in frame.columns:
        origins = _validate_utc_timestamps(frame["forecast_origin"])
        targets = _validate_utc_timestamps(frame["target_timestamp"])
        expected_delta = pd.Timedelta(hours=horizon_hours)
        if not ((targets - origins) == expected_delta).all():
            raise ValueError(
                f"Input timestamps do not match configured horizon of {horizon_hours} hours."
            )


class PersistenceModel:
    """Naive persistence baseline: y_hat(t + h) = temperature(t).

    Assumptions:
    - The current 2 m temperature at forecast origin ``t`` is available without delay.
    - No parameter optimization is performed; ``fit`` validates the input schema
      and marks the model ready for deterministic prediction.
    - Compatible with any positive forecast horizon ``horizon_hours``.
    """

    def __init__(
        self,
        *,
        horizon_hours: int = 24,
        temperature_column: str = "temperature_2m",
        temperature_index: int = 0,
    ) -> None:
        if horizon_hours < 1:
            raise ValueError("horizon_hours must be at least 1.")
        if temperature_index < 0:
            raise ValueError("temperature_index must be non-negative.")
        self.horizon_hours = int(horizon_hours)
        self.temperature_column = temperature_column
        self.temperature_index = int(temperature_index)
        self.is_fitted_: bool = False
        self.n_features_in_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None

    def _extract_temperature(
        self,
        X: pd.DataFrame | ArrayLike,
        *,
        check_fitted_shape: bool,
    ) -> tuple[np.ndarray, int, tuple[str, ...] | None]:
        if isinstance(X, pd.DataFrame):
            if X.empty:
                raise ValueError("Input DataFrame must not be empty.")
            if self.temperature_column not in X.columns:
                raise ValueError(
                    f"Input DataFrame must contain '{self.temperature_column}'."
                )
            _validate_horizon_columns(X, self.horizon_hours)
            values = pd.to_numeric(X[self.temperature_column], errors="coerce").to_numpy(
                dtype=np.float64, copy=True
            )
            if not np.isfinite(values).all():
                raise ValueError(
                    f"Column '{self.temperature_column}' contains NaN or infinite values."
                )
            return values, 1 if check_fitted_shape and self.n_features_in_ == 1 else int(X.shape[1]), tuple(str(c) for c in X.columns)

        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            if arr.size == 0:
                raise ValueError("Input array must not be empty.")
            if self.temperature_index != 0:
                raise ValueError(
                    f"temperature_index={self.temperature_index} is invalid for 1D input."
                )
            if check_fitted_shape and self.n_features_in_ not in (None, 1):
                raise ValueError(f"Expected {self.n_features_in_} features, got 1.")
            values = arr.copy()
            n_features = 1
        elif arr.ndim == 2:
            if arr.shape[0] == 0 or arr.shape[1] == 0:
                raise ValueError(f"Input array must be non-empty; got shape {arr.shape}.")
            if self.temperature_index >= arr.shape[1]:
                raise ValueError(
                    f"temperature_index={self.temperature_index} out of range for {arr.shape[1]} features."
                )
            if check_fitted_shape and self.n_features_in_ is not None and arr.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"Expected {self.n_features_in_} features, got {arr.shape[1]}."
                )
            values = arr[:, self.temperature_index].copy()
            n_features = int(arr.shape[1])
        else:
            raise ValueError(f"Expected 1D or 2D input; got {arr.ndim}D array.")

        if not np.isfinite(values).all():
            raise ValueError("Input temperature values contain NaN or infinite entries.")
        return values, n_features, None

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike | None = None,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> PersistenceModel:
        """Validate schema and mark persistence baseline as fitted (no optimization)."""
        del y  # Persistence uses no target parameters.
        _, n_features, inferred_names = self._extract_temperature(X, check_fitted_shape=False)
        self.n_features_in_ = n_features
        self.feature_names_in_ = (
            tuple(feature_names) if feature_names is not None else inferred_names
        )
        self.is_fitted_ = True
        return self

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Predict t + h temperature as the observed temperature at forecast origin t."""
        if not self.is_fitted_:
            raise NotFittedError("PersistenceModel must be fitted before calling predict.")
        values, _, _ = self._extract_temperature(X, check_fitted_shape=True)
        return values

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("PersistenceModel must be fitted before serialization.")
        return {
            "type": "PersistenceModel",
            "horizon_hours": self.horizon_hours,
            "temperature_column": self.temperature_column,
            "temperature_index": self.temperature_index,
            "n_features_in": self.n_features_in_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> PersistenceModel:
        if state.get("type") != "PersistenceModel":
            raise ValueError("Invalid PersistenceModel state payload.")
        model = cls(
            horizon_hours=int(state["horizon_hours"]),
            temperature_column=str(state["temperature_column"]),
            temperature_index=int(state["temperature_index"]),
        )
        model.n_features_in_ = (
            int(state["n_features_in"]) if state.get("n_features_in") is not None else None
        )
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.is_fitted_ = True
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> PersistenceModel:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))


class ClimatologyModel:
    """Historical monthly-hourly climatology baseline.

    Estimates ``expected_temperature[month, hour_utc]`` exclusively from training
    observations and predicts for the target timestamp's UTC calendar month and hour.

    Fallback Policy
    ---------------
    If an exact ``(month, hour_utc)`` pair was absent during training, prediction
    falls back deterministically in strict order:
    1. Exact ``(month, hour_utc)`` training mean.
    2. Training mean for the target ``month`` across available UTC hours.
    3. Training mean for the target ``hour_utc`` across available months.
    4. Overall training-set mean temperature.

    Leap-Year Handling
    ------------------
    Grouping uses calendar ``(month, hour_utc)`` rather than ``day_of_year``, so
    February 29 in leap years (e.g., 2016, 2020, 2024) maps directly to
    ``(month=2, hour_utc)`` without special-case missing-key errors.
    """

    def __init__(
        self,
        *,
        horizon_hours: int = 24,
        target_timestamp_column: str = "target_timestamp",
        target_value_column: str | None = None,
    ) -> None:
        if horizon_hours < 1:
            raise ValueError("horizon_hours must be at least 1.")
        self.horizon_hours = int(horizon_hours)
        self.target_timestamp_column = target_timestamp_column
        self.target_value_column = target_value_column or f"target_temperature_{horizon_hours}h"
        self.group_means_: dict[tuple[int, int], float] = {}
        self.group_stds_: dict[tuple[int, int], float] = {}
        self.group_counts_: dict[tuple[int, int], int] = {}
        self.month_means_: dict[int, float] = {}
        self.hour_means_: dict[int, float] = {}
        self.global_mean_: float | None = None
        self.n_samples_seen_: int | None = None
        self.train_start_utc_: str | None = None
        self.train_end_utc_: str | None = None
        self.last_prediction_fallback_counts_: dict[str, int] | None = None

    @property
    def is_fitted_(self) -> bool:
        return self.global_mean_ is not None and len(self.group_means_) > 0

    def _check_is_fitted(self) -> None:
        if not self.is_fitted_:
            raise NotFittedError("ClimatologyModel must be fitted before calling predict.")

    def _resolve_timestamps_and_targets(
        self,
        target_timestamps: pd.DataFrame | pd.Series | pd.DatetimeIndex | ArrayLike,
        temperatures: ArrayLike | None,
    ) -> tuple[pd.DatetimeIndex, np.ndarray]:
        if isinstance(target_timestamps, pd.DataFrame):
            if target_timestamps.empty:
                raise ValueError("Training DataFrame must not be empty.")
            if self.target_timestamp_column not in target_timestamps.columns:
                raise ValueError(
                    f"DataFrame must contain '{self.target_timestamp_column}'."
                )
            _validate_horizon_columns(target_timestamps, self.horizon_hours)
            timestamps = _validate_utc_timestamps(target_timestamps[self.target_timestamp_column])
            if temperatures is None:
                if self.target_value_column not in target_timestamps.columns:
                    raise ValueError(
                        f"DataFrame must contain '{self.target_value_column}' when y is omitted."
                    )
                temp_arr = pd.to_numeric(
                    target_timestamps[self.target_value_column], errors="coerce"
                ).to_numpy(dtype=np.float64, copy=True)
            else:
                temp_arr = np.asarray(temperatures, dtype=np.float64)
        else:
            if temperatures is None:
                raise ValueError("temperatures must be provided when fitting from timestamps.")
            timestamps = _validate_utc_timestamps(target_timestamps)
            temp_arr = np.asarray(temperatures, dtype=np.float64)

        if temp_arr.ndim != 1 or temp_arr.size != len(timestamps):
            raise ValueError(
                f"temperatures must be a 1D array matching timestamps length ({len(timestamps)}); "
                f"got shape {temp_arr.shape}."
            )
        if not np.isfinite(temp_arr).all():
            raise ValueError("Training temperatures contain NaN or infinite values.")
        return timestamps, temp_arr

    def fit(
        self,
        target_timestamps: pd.DataFrame | pd.Series | pd.DatetimeIndex | ArrayLike,
        temperatures: ArrayLike | None = None,
    ) -> ClimatologyModel:
        """Fit monthly-hourly temperature expectations strictly on training data."""
        timestamps, temp_arr = self._resolve_timestamps_and_targets(target_timestamps, temperatures)
        frame = pd.DataFrame(
            {
                "month": timestamps.month.astype(int),
                "hour_utc": timestamps.hour.astype(int),
                "temperature": temp_arr,
            }
        )

        grouped = frame.groupby(["month", "hour_utc"], sort=True)["temperature"].agg(
            mean="mean",
            std=lambda s: float(np.std(s.to_numpy(dtype=np.float64), ddof=0)),
            count="count",
        )
        self.group_means_ = {
            (int(month), int(hour)): float(row["mean"])
            for (month, hour), row in grouped.iterrows()
        }
        self.group_stds_ = {
            (int(month), int(hour)): float(row["std"])
            for (month, hour), row in grouped.iterrows()
        }
        self.group_counts_ = {
            (int(month), int(hour)): int(row["count"])
            for (month, hour), row in grouped.iterrows()
        }
        self.month_means_ = {
            int(month): float(val)
            for month, val in frame.groupby("month", sort=True)["temperature"].mean().items()
        }
        self.hour_means_ = {
            int(hour): float(val)
            for hour, val in frame.groupby("hour_utc", sort=True)["temperature"].mean().items()
        }
        self.global_mean_ = float(np.mean(temp_arr))
        self.n_samples_seen_ = int(len(temp_arr))
        self.train_start_utc_ = timestamps.min().isoformat()
        self.train_end_utc_ = timestamps.max().isoformat()
        return self

    def predict(
        self,
        target_timestamps: pd.DataFrame | pd.Series | pd.DatetimeIndex | ArrayLike,
    ) -> np.ndarray:
        """Predict expected temperature from target UTC calendar month and hour."""
        self._check_is_fitted()
        assert self.global_mean_ is not None

        if isinstance(target_timestamps, pd.DataFrame):
            if target_timestamps.empty:
                raise ValueError("Prediction DataFrame must not be empty.")
            if self.target_timestamp_column not in target_timestamps.columns:
                raise ValueError(
                    f"DataFrame must contain '{self.target_timestamp_column}'."
                )
            _validate_horizon_columns(target_timestamps, self.horizon_hours)
            timestamps = _validate_utc_timestamps(target_timestamps[self.target_timestamp_column])
        else:
            timestamps = _validate_utc_timestamps(target_timestamps)

        months = timestamps.month.to_numpy(dtype=int)
        hours = timestamps.hour.to_numpy(dtype=int)
        preds = np.empty(len(timestamps), dtype=np.float64)
        fallbacks = {"exact": 0, "month_fallback": 0, "hour_fallback": 0, "global_fallback": 0}

        for idx, (month, hour) in enumerate(zip(months, hours)):
            key = (int(month), int(hour))
            if key in self.group_means_:
                preds[idx] = self.group_means_[key]
                fallbacks["exact"] += 1
            elif int(month) in self.month_means_:
                preds[idx] = self.month_means_[int(month)]
                fallbacks["month_fallback"] += 1
            elif int(hour) in self.hour_means_:
                preds[idx] = self.hour_means_[int(hour)]
                fallbacks["hour_fallback"] += 1
            else:
                preds[idx] = self.global_mean_
                fallbacks["global_fallback"] += 1

        self.last_prediction_fallback_counts_ = fallbacks
        return preds

    def climatology_table(self) -> pd.DataFrame:
        """Return a sorted table of learned (month, hour_utc) climatology statistics."""
        self._check_is_fitted()
        rows = [
            {
                "month": month,
                "hour_utc": hour,
                "mean_temperature_c": self.group_means_[(month, hour)],
                "std_temperature_c": self.group_stds_[(month, hour)],
                "count": self.group_counts_[(month, hour)],
            }
            for (month, hour) in sorted(self.group_means_)
        ]
        return pd.DataFrame(rows)

    def to_state(self) -> dict[str, Any]:
        self._check_is_fitted()
        return {
            "type": "ClimatologyModel",
            "horizon_hours": self.horizon_hours,
            "target_timestamp_column": self.target_timestamp_column,
            "target_value_column": self.target_value_column,
            "global_mean": self.global_mean_,
            "n_samples_seen": self.n_samples_seen_,
            "train_start_utc": self.train_start_utc_,
            "train_end_utc": self.train_end_utc_,
            "month_means": {str(k): v for k, v in self.month_means_.items()},
            "hour_means": {str(k): v for k, v in self.hour_means_.items()},
            "groups": [
                {
                    "month": month,
                    "hour_utc": hour,
                    "mean": self.group_means_[(month, hour)],
                    "std": self.group_stds_[(month, hour)],
                    "count": self.group_counts_[(month, hour)],
                }
                for (month, hour) in sorted(self.group_means_)
            ],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> ClimatologyModel:
        if state.get("type") != "ClimatologyModel":
            raise ValueError("Invalid ClimatologyModel state payload.")
        model = cls(
            horizon_hours=int(state["horizon_hours"]),
            target_timestamp_column=str(state["target_timestamp_column"]),
            target_value_column=str(state["target_value_column"]),
        )
        model.global_mean_ = float(state["global_mean"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        model.train_start_utc_ = state.get("train_start_utc")
        model.train_end_utc_ = state.get("train_end_utc")
        model.month_means_ = {int(k): float(v) for k, v in state["month_means"].items()}
        model.hour_means_ = {int(k): float(v) for k, v in state["hour_means"].items()}
        for entry in state["groups"]:
            key = (int(entry["month"]), int(entry["hour_utc"]))
            model.group_means_[key] = float(entry["mean"])
            model.group_stds_[key] = float(entry["std"])
            model.group_counts_[key] = int(entry["count"])
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> ClimatologyModel:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
