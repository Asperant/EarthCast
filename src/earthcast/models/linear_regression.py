"""Analytical Ordinary Least Squares Linear Regression from scratch using NumPy.

Numerical Method and Conditioning
---------------------------------
Instead of solving the normal equations ``w = (X^T X)^(-1) X^T y``, this module
computes the minimum-norm least-squares solution via SVD-based
``numpy.linalg.lstsq``. Forming ``X^T X`` squares the condition number
``kappa(X^T X) = kappa(X)^2``, magnifying floating-point roundoff errors, and
becomes strictly singular (non-invertible) when features are collinear or
rank-deficient.

Rank Threshold
--------------
When ``rcond=None``, ``numpy.linalg.lstsq`` treats singular values
``s <= rcond_eff * s_max`` as zero, where ``rcond_eff = max(M, N) * eps``
(with ``M = n_samples``, ``N = n_features``, and ``eps = np.finfo(np.float64).eps``).
This matches the LAPACK ``gelsd`` cutoff used by standard numerical solvers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


def _coerce_target_vector(y: ArrayLike, expected_len: int) -> np.ndarray:
    """Validate 1D finite float64 target vector matching sample count."""
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D target vector; got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("Target vector must not be empty.")
    if arr.shape[0] != expected_len:
        raise ValueError(
            f"Target vector length ({arr.shape[0]}) does not match X row count ({expected_len})."
        )
    if not np.isfinite(arr).all():
        raise ValueError("Target vector contains NaN or infinite values.")
    return arr


def inspect_design_matrix_conditioning(
    X: pd.DataFrame | ArrayLike,
    *,
    fit_intercept: bool = True,
    rcond: float | None = None,
) -> dict[str, Any]:
    """Compute singular values, rank, threshold, and condition numbers for a design matrix."""
    arr, _ = _coerce_feature_matrix(X)
    n_samples, n_features = arr.shape
    work = arr - np.mean(arr, axis=0, dtype=np.float64) if fit_intercept else arr.copy()
    _, singular_values, _ = np.linalg.svd(work, full_matrices=False)
    rcond_eff = (
        float(max(work.shape) * np.finfo(np.float64).eps)
        if rcond is None
        else float(rcond)
    )
    s_max = float(singular_values[0]) if singular_values.size else 0.0
    threshold = float(rcond_eff * s_max)
    rank = int(np.sum(singular_values > threshold)) if s_max > 0.0 else 0
    s_min = float(singular_values[-1]) if singular_values.size else 0.0
    s_eff_min = float(singular_values[rank - 1]) if rank > 0 else 0.0
    effective_cond = float(s_max / s_eff_min) if rank > 0 and s_eff_min > 0.0 else float("inf")
    full_cond = float(s_max / s_min) if s_min > 0.0 else float("inf")

    augmented = np.column_stack([arr, np.ones(n_samples, dtype=np.float64)])
    _, aug_s, _ = np.linalg.svd(augmented, full_matrices=False)
    aug_rcond = (
        float(max(augmented.shape) * np.finfo(np.float64).eps)
        if rcond is None
        else float(rcond)
    )
    aug_s_max = float(aug_s[0])
    aug_threshold = float(aug_rcond * aug_s_max)
    aug_rank = int(np.sum(aug_s > aug_threshold)) if aug_s_max > 0.0 else 0
    aug_s_eff_min = float(aug_s[aug_rank - 1]) if aug_rank > 0 else 0.0
    aug_effective_cond = (
        float(aug_s_max / aug_s_eff_min) if aug_rank > 0 and aug_s_eff_min > 0.0 else float("inf")
    )
    aug_full_cond = float(aug_s_max / aug_s[-1]) if aug_s[-1] > 0.0 else float("inf")

    return {
        "n_samples": int(n_samples),
        "n_features": int(n_features),
        "fit_intercept": bool(fit_intercept),
        "rcond_used": rcond_eff,
        "singular_value_threshold": threshold,
        "rank": rank,
        "rank_deficiency": int(n_features - rank),
        "singular_values": singular_values.tolist(),
        "max_singular_value": s_max,
        "min_singular_value": s_min,
        "min_nonzero_singular_value": s_eff_min,
        "effective_condition_number": effective_cond,
        "full_condition_number": full_cond,
        "augmented_design_rank": aug_rank,
        "augmented_effective_condition_number": aug_effective_cond,
        "augmented_full_condition_number": aug_full_cond,
    }


class NumPyLinearRegression:
    """Analytical OLS Linear Regression solved via SVD-based ``numpy.linalg.lstsq``.

    Supports simple (1 feature) and multiple (>1 features) linear regression,
    optional intercept fitting via mean-centering, constant features, and
    rank-deficient design matrices (returning the minimum L2-norm solution).
    """

    def __init__(
        self,
        *,
        fit_intercept: bool = True,
        rcond: float | None = None,
    ) -> None:
        if rcond is not None and rcond < 0.0:
            raise ValueError("rcond must be non-negative or None.")
        self.fit_intercept = bool(fit_intercept)
        self.rcond = rcond
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.rank_: int | None = None
        self.singular_values_: np.ndarray | None = None
        self.rcond_used_: float | None = None
        self.singular_value_threshold_: float | None = None
        self.condition_number_: float | None = None
        self.full_condition_number_: float | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None

    @property
    def is_fitted_(self) -> bool:
        return self.coef_ is not None and self.intercept_ is not None

    def _check_is_fitted(self) -> None:
        if not self.is_fitted_:
            raise NotFittedError("NumPyLinearRegression must be fitted before calling predict.")

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> NumPyLinearRegression:
        """Fit OLS coefficients and intercept using ``numpy.linalg.lstsq``."""
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        y_arr = _coerce_target_vector(y, X_arr.shape[0])

        if explicit_names is not None:
            if len(explicit_names) != X_arr.shape[1]:
                raise ValueError(
                    f"feature_names length ({len(explicit_names)}) does not match "
                    f"column count ({X_arr.shape[1]})."
                )
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        if self.fit_intercept:
            X_offset = np.mean(X_arr, axis=0, dtype=np.float64)
            y_offset = float(np.mean(y_arr, dtype=np.float64))
            X_work = X_arr - X_offset
            y_work = y_arr - y_offset
        else:
            X_offset = np.zeros(X_arr.shape[1], dtype=np.float64)
            y_offset = 0.0
            X_work = X_arr
            y_work = y_arr

        rcond_eff = (
            float(max(X_work.shape) * np.finfo(np.float64).eps)
            if self.rcond is None
            else float(self.rcond)
        )
        coef, _, rank, singular_values = np.linalg.lstsq(X_work, y_work, rcond=rcond_eff)
        coef = np.asarray(coef, dtype=np.float64)
        singular_values = np.asarray(singular_values, dtype=np.float64)

        if self.fit_intercept:
            intercept = float(y_offset - np.dot(X_offset, coef))
        else:
            intercept = 0.0

        s_max = float(singular_values[0]) if singular_values.size else 0.0
        threshold = float(rcond_eff * s_max)
        rank_int = int(rank)
        s_min = float(singular_values[-1]) if singular_values.size else 0.0
        s_eff_min = float(singular_values[rank_int - 1]) if rank_int > 0 else 0.0

        self.coef_ = coef
        self.intercept_ = intercept
        self.rank_ = rank_int
        self.singular_values_ = singular_values
        self.rcond_used_ = rcond_eff
        self.singular_value_threshold_ = threshold
        self.condition_number_ = (
            float(s_max / s_eff_min) if rank_int > 0 and s_eff_min > 0.0 else float("inf")
        )
        self.full_condition_number_ = (
            float(s_max / s_min) if s_min > 0.0 else float("inf")
        )
        self.n_features_in_ = int(X_arr.shape[1])
        self.n_samples_seen_ = int(X_arr.shape[0])
        self.feature_names_in_ = resolved_names
        return self

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Predict target values using ``y_hat = X @ coef_ + intercept_``."""
        self._check_is_fitted()
        assert self.coef_ is not None and self.intercept_ is not None
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        return (X_arr @ self.coef_ + self.intercept_).astype(np.float64)

    def diagnostics(self) -> dict[str, Any]:
        """Return numerical rank, singular value, and conditioning diagnostics."""
        self._check_is_fitted()
        assert (
            self.singular_values_ is not None
            and self.rank_ is not None
            and self.n_features_in_ is not None
            and self.coef_ is not None
        )
        return {
            "n_samples_seen": self.n_samples_seen_,
            "n_features_in": self.n_features_in_,
            "fit_intercept": self.fit_intercept,
            "rank": self.rank_,
            "rank_deficiency": int(self.n_features_in_ - self.rank_),
            "rcond_used": self.rcond_used_,
            "singular_value_threshold": self.singular_value_threshold_,
            "condition_number": self.condition_number_,
            "full_condition_number": self.full_condition_number_,
            "max_singular_value": float(self.singular_values_[0]) if self.singular_values_.size else 0.0,
            "min_nonzero_singular_value": (
                float(self.singular_values_[self.rank_ - 1]) if self.rank_ > 0 else 0.0
            ),
            "min_singular_value": float(self.singular_values_[-1]) if self.singular_values_.size else 0.0,
            "singular_values": self.singular_values_.tolist(),
            "coef_l2_norm": float(np.linalg.norm(self.coef_)),
            "intercept": float(self.intercept_),
        }

    def to_state(self) -> dict[str, Any]:
        self._check_is_fitted()
        assert self.coef_ is not None and self.singular_values_ is not None
        return {
            "type": "NumPyLinearRegression",
            "dtype": "float64",
            "fit_intercept": self.fit_intercept,
            "rcond": self.rcond,
            "rcond_used": self.rcond_used_,
            "singular_value_threshold": self.singular_value_threshold_,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "coef": self.coef_.tolist(),
            "intercept": float(self.intercept_),
            "rank": self.rank_,
            "singular_values": self.singular_values_.tolist(),
            "condition_number": self.condition_number_,
            "full_condition_number": self.full_condition_number_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> NumPyLinearRegression:
        if state.get("type") != "NumPyLinearRegression":
            raise ValueError("Invalid NumPyLinearRegression state payload.")
        model = cls(
            fit_intercept=bool(state["fit_intercept"]),
            rcond=state.get("rcond"),
        )
        model.coef_ = np.asarray(state["coef"], dtype=np.float64)
        model.intercept_ = float(state["intercept"])
        model.rank_ = int(state["rank"])
        model.singular_values_ = np.asarray(state["singular_values"], dtype=np.float64)
        model.rcond_used_ = float(state["rcond_used"])
        model.singular_value_threshold_ = float(state["singular_value_threshold"])
        model.condition_number_ = float(state["condition_number"])
        model.full_condition_number_ = float(state["full_condition_number"])
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> NumPyLinearRegression:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
