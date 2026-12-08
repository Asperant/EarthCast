"""Train-only feature preprocessing implemented from scratch in NumPy.

Terminology and Leakage Policy
------------------------------
- **Standardization**: Affine rescaling of each feature using training-set mean
  and population standard deviation: ``z = (x - mean_train) / std_train``.
- **Normalization**: Rescaling samples or features into a bounded range (such as
  ``[0, 1]`` min-max scaling) or unit norm; not used here.
- **Model fitting**: Learning model parameters (for example, climatology means or
  regression weights) exclusively on training data.
- **Data leakage**: Allowing validation or test observations to influence
  preprocessing statistics, feature selection, or model parameters. All scalers
  must be fitted on training rows only and applied unchanged to validation rows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike


class NotFittedError(RuntimeError):
    """Raised when transform or predict is called on an unfitted component."""


def _coerce_feature_matrix(
    X: pd.DataFrame | ArrayLike,
    *,
    expected_feature_names: tuple[str, ...] | None = None,
    expected_n_features: int | None = None,
) -> tuple[np.ndarray, tuple[str, ...] | None]:
    """Validate and convert input features into a finite 2D float64 NumPy array."""
    feature_names: tuple[str, ...] | None = None
    if isinstance(X, pd.DataFrame):
        if X.empty:
            raise ValueError("Feature DataFrame must not be empty.")
        if expected_feature_names is not None:
            missing = [col for col in expected_feature_names if col not in X.columns]
            if missing:
                raise ValueError(
                    "Input DataFrame is missing expected features: " + ", ".join(missing)
                )
            if list(X.columns) != list(expected_feature_names):
                # Enforce exact column subset and fitted order when DataFrame has extra columns
                # only if they are a superset; otherwise reject mismatched feature ordering/set.
                if set(expected_feature_names).issubset(X.columns) and len(X.columns) == len(
                    expected_feature_names
                ):
                    raise ValueError(
                        "Input DataFrame feature column order does not match fitted order."
                    )
                ordered = X.loc[:, list(expected_feature_names)]
            else:
                ordered = X
            feature_names = expected_feature_names
        else:
            ordered = X
            feature_names = tuple(str(col) for col in X.columns)
        try:
            arr = ordered.to_numpy(dtype=np.float64, copy=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("All feature columns must be numeric.") from exc
    else:
        try:
            arr = np.asarray(X, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("Feature matrix must be convertible to float64.") from exc

    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D feature matrix; got shape {arr.shape}.")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Feature matrix must be non-empty; got shape {arr.shape}.")
    if expected_n_features is not None and arr.shape[1] != expected_n_features:
        raise ValueError(
            f"Expected {expected_n_features} features, got {arr.shape[1]}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Feature matrix contains NaN or infinite values.")
    return arr, feature_names


class Standardizer:
    """Zero-mean, unit-variance feature scaler implemented in float64 NumPy.

    Zero-variance (constant) training features are centered to zero and assigned
    a safe scale divisor of ``1.0`` so transformation remains finite.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.constant_mask_: np.ndarray | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None

    @property
    def is_fitted_(self) -> bool:
        return self.mean_ is not None and self.scale_ is not None

    def _check_is_fitted(self) -> None:
        if not self.is_fitted_:
            raise NotFittedError("Standardizer must be fitted before calling transform.")

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> Standardizer:
        """Estimate training means and population standard deviations."""
        explicit_names = tuple(feature_names) if feature_names is not None else None
        arr, inferred_names = _coerce_feature_matrix(X)
        if explicit_names is not None:
            if len(explicit_names) != arr.shape[1]:
                raise ValueError(
                    f"feature_names length ({len(explicit_names)}) does not match "
                    f"column count ({arr.shape[1]})."
                )
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        mean = np.mean(arr, axis=0, dtype=np.float64)
        std = np.std(arr, axis=0, ddof=0, dtype=np.float64)
        tol = 10.0 * np.finfo(np.float64).eps * np.maximum(1.0, np.abs(mean))
        constant_mask = std <= tol
        scale = np.where(constant_mask, 1.0, std).astype(np.float64)

        self.mean_ = mean
        self.std_ = std
        self.scale_ = scale
        self.constant_mask_ = constant_mask
        self.n_features_in_ = int(arr.shape[1])
        self.n_samples_seen_ = int(arr.shape[0])
        self.feature_names_in_ = resolved_names
        return self

    def transform(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Apply previously fitted training standardization to ``X``."""
        self._check_is_fitted()
        assert self.mean_ is not None and self.scale_ is not None
        arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        return ((arr - self.mean_) / self.scale_).astype(np.float64)

    def fit_transform(
        self,
        X: pd.DataFrame | ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> np.ndarray:
        """Fit on ``X`` and return the standardized float64 array."""
        return self.fit(X, feature_names=feature_names).transform(X)

    def inverse_transform(self, Z: ArrayLike) -> np.ndarray:
        """Map standardized features back to the original scale."""
        self._check_is_fitted()
        assert self.mean_ is not None and self.scale_ is not None
        arr, _ = _coerce_feature_matrix(Z, expected_n_features=self.n_features_in_)
        return (arr * self.scale_ + self.mean_).astype(np.float64)

    def to_state(self) -> dict[str, Any]:
        """Serialize fitted scaler statistics to a JSON-safe dictionary."""
        self._check_is_fitted()
        assert (
            self.mean_ is not None
            and self.std_ is not None
            and self.scale_ is not None
            and self.constant_mask_ is not None
        )
        return {
            "type": "Standardizer",
            "dtype": "float64",
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
            "scale": self.scale_.tolist(),
            "constant_mask": self.constant_mask_.tolist(),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> Standardizer:
        """Reconstruct a fitted ``Standardizer`` from a serialized dictionary."""
        if state.get("type") != "Standardizer":
            raise ValueError("Invalid Standardizer state payload.")
        instance = cls()
        instance.mean_ = np.asarray(state["mean"], dtype=np.float64)
        instance.std_ = np.asarray(state["std"], dtype=np.float64)
        instance.scale_ = np.asarray(state["scale"], dtype=np.float64)
        instance.constant_mask_ = np.asarray(state["constant_mask"], dtype=bool)
        instance.n_features_in_ = int(state["n_features_in"])
        instance.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        instance.feature_names_in_ = tuple(names) if names is not None else None
        return instance

    def save(self, path: Path | str) -> Path:
        """Persist scaler state safely as UTF-8 JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> Standardizer:
        """Load scaler state safely from UTF-8 JSON."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_state(payload)
