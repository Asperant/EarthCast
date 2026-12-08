"""Principal Component Analysis implemented from scratch in NumPy via SVD."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


def _svd_sign_flip(U: np.ndarray, Vt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic component sign convention matching scikit-learn (largest |loading| positive)."""
    max_abs_cols = np.argmax(np.abs(Vt), axis=1)
    signs = np.sign(Vt[np.arange(Vt.shape[0]), max_abs_cols])
    signs = np.where(signs == 0.0, 1.0, signs)
    return U * signs[None, :], Vt * signs[:, None]


def covariance_eigendecomposition_pca(
    X: pd.DataFrame | ArrayLike,
    *,
    n_components: int | None = None,
) -> dict[str, np.ndarray]:
    """Educational reference PCA via sample covariance eigendecomposition (n - 1 denominator)."""
    X_arr, _ = _coerce_feature_matrix(X)
    n_samples, n_features = X_arr.shape
    if n_samples < 2:
        raise ValueError("PCA requires at least 2 samples to define sample covariance (n - 1).")
    mean = np.mean(X_arr, axis=0, dtype=np.float64)
    X_centered = X_arr - mean
    cov = (X_centered.T @ X_centered) / float(n_samples - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # Sort descending
    order = np.argsort(-eigvals)
    eigvals = np.maximum(0.0, eigvals[order])
    Vt = eigvecs[:, order].T
    # Deterministic sign convention on eigenvectors
    _, Vt = _svd_sign_flip(np.ones((1, Vt.shape[0])), Vt)

    max_k = min(n_samples, n_features)
    k = max_k if n_components is None else int(n_components)
    if k < 1 or k > max_k:
        raise ValueError(f"n_components must lie in [1, {max_k}]; got {k}.")

    total_var = float(np.sum(eigvals))
    ev = eigvals[:k]
    ev_ratio = ev / total_var if total_var > 0.0 else np.zeros_like(ev)
    return {
        "mean": mean,
        "components": Vt[:k],
        "explained_variance": ev,
        "explained_variance_ratio": ev_ratio,
    }


class NumPyPCA:
    """Principal Component Analysis fitted exclusively on training observations via SVD.

    Follows exact ``n - 1`` sample covariance convention:
        X_centered = X - mean_
        X_centered = U @ diag(S) @ Vt
        explained_variance_ = S^2 / (n_samples - 1)
    """

    def __init__(self, n_components: int | float | None = None) -> None:
        if n_components is not None:
            if isinstance(n_components, float) and not isinstance(n_components, bool):
                if not np.isfinite(n_components) or not (0.0 < n_components <= 1.0):
                    raise ValueError(
                        f"Float n_components variance target must lie in (0, 1]; got {n_components}."
                    )
            elif isinstance(n_components, (int, np.integer)) and not isinstance(n_components, bool):
                if int(n_components) < 1:
                    raise ValueError(f"Integer n_components must be >= 1; got {n_components}.")
            else:
                raise ValueError(f"Unsupported n_components type: {type(n_components).__name__}.")

        self.n_components = n_components
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.explained_variance_: np.ndarray | None = None
        self.explained_variance_ratio_: np.ndarray | None = None
        self.cumulative_explained_variance_ratio_: np.ndarray | None = None
        self.singular_values_: np.ndarray | None = None
        self.total_variance_: float | None = None
        self.n_components_: int | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.fit_duration_sec_: float = 0.0
        self.metadata_: dict[str, Any] = {}

    @property
    def is_fitted_(self) -> bool:
        return self.components_ is not None and self.mean_ is not None

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> NumPyPCA:
        """Fit PCA basis using SVD strictly on training observations."""
        t0 = time.perf_counter()
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        n_samples, n_features = X_arr.shape
        if n_samples < 2:
            raise ValueError("NumPyPCA requires at least 2 training samples (n - 1 convention).")

        if explicit_names is not None:
            if len(explicit_names) != n_features:
                raise ValueError("feature_names length does not match X columns.")
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        max_k = min(n_samples, n_features)
        mean = np.mean(X_arr, axis=0, dtype=np.float64)
        X_centered = X_arr - mean

        U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
        _, Vt = _svd_sign_flip(U, Vt)

        explained_var_all = (S * S) / float(n_samples - 1)
        total_var = float(np.sum(explained_var_all))
        if total_var > 0.0:
            ev_ratio_all = explained_var_all / total_var
        else:
            ev_ratio_all = np.zeros_like(explained_var_all)
        cum_ratio_all = np.cumsum(ev_ratio_all)

        if self.n_components is None:
            k = max_k
        elif isinstance(self.n_components, float):
            if total_var == 0.0:
                k = 1
            else:
                hits = np.where(cum_ratio_all >= float(self.n_components) - 1e-12)[0]
                k = int(hits[0] + 1) if len(hits) > 0 else max_k
        else:
            k = int(self.n_components)
            if k > max_k:
                raise ValueError(
                    f"n_components={k} exceeds min(n_samples, n_features)={max_k}."
                )

        self.mean_ = mean
        self.components_ = Vt[:k].copy()
        self.explained_variance_ = explained_var_all[:k].copy()
        self.explained_variance_ratio_ = ev_ratio_all[:k].copy()
        self.cumulative_explained_variance_ratio_ = cum_ratio_all[:k].copy()
        self.singular_values_ = S[:k].copy()
        self.total_variance_ = total_var
        self.n_components_ = int(k)
        self.n_features_in_ = int(n_features)
        self.n_samples_seen_ = int(n_samples)
        self.feature_names_in_ = resolved_names
        self.fit_duration_sec_ = time.perf_counter() - t0
        self.metadata_ = dict(metadata) if metadata is not None else {}
        return self

    def transform(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Project observations onto fitted principal components: Z = (X - mean_) @ components_.T."""
        if not self.is_fitted_:
            raise NotFittedError("NumPyPCA must be fitted before transform.")
        assert self.mean_ is not None and self.components_ is not None
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        return ((X_arr - self.mean_) @ self.components_.T).astype(np.float64)

    def fit_transform(
        self,
        X: pd.DataFrame | ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> np.ndarray:
        return self.fit(X, feature_names=feature_names).transform(X)

    def inverse_transform(self, Z: ArrayLike) -> np.ndarray:
        """Reconstruct original feature space from principal component scores."""
        if not self.is_fitted_:
            raise NotFittedError("NumPyPCA must be fitted before inverse_transform.")
        assert self.mean_ is not None and self.components_ is not None
        Z_arr, _ = _coerce_feature_matrix(Z, expected_n_features=self.n_components_)
        return (Z_arr @ self.components_ + self.mean_).astype(np.float64)

    def reconstruction_mse(self, X: pd.DataFrame | ArrayLike) -> float:
        """Compute mean squared reconstruction error ||X - X_hat||^2 / (n * d)."""
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        X_hat = self.inverse_transform(self.transform(X_arr))
        diff = X_arr - X_hat
        return float(np.mean(diff * diff))

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("NumPyPCA must be fitted before serialization.")
        assert (
            self.mean_ is not None
            and self.components_ is not None
            and self.explained_variance_ is not None
            and self.explained_variance_ratio_ is not None
            and self.cumulative_explained_variance_ratio_ is not None
            and self.singular_values_ is not None
        )
        return {
            "type": "NumPyPCA",
            "n_components": self.n_components,
            "n_components_fitted": self.n_components_,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "total_variance": self.total_variance_,
            "mean": self.mean_.tolist(),
            "components": self.components_.tolist(),
            "explained_variance": self.explained_variance_.tolist(),
            "explained_variance_ratio": self.explained_variance_ratio_.tolist(),
            "cumulative_explained_variance_ratio": self.cumulative_explained_variance_ratio_.tolist(),
            "singular_values": self.singular_values_.tolist(),
            "metadata": self.metadata_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> NumPyPCA:
        if state.get("type") != "NumPyPCA":
            raise ValueError("Invalid NumPyPCA state payload.")
        model = cls(n_components=state.get("n_components"))
        model.n_components_ = int(state["n_components_fitted"])
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.total_variance_ = float(state["total_variance"])
        model.mean_ = np.asarray(state["mean"], dtype=np.float64)
        model.components_ = np.asarray(state["components"], dtype=np.float64)
        model.explained_variance_ = np.asarray(state["explained_variance"], dtype=np.float64)
        model.explained_variance_ratio_ = np.asarray(
            state["explained_variance_ratio"], dtype=np.float64
        )
        model.cumulative_explained_variance_ratio_ = np.asarray(
            state["cumulative_explained_variance_ratio"], dtype=np.float64
        )
        model.singular_values_ = np.asarray(state["singular_values"], dtype=np.float64)
        model.metadata_ = dict(state.get("metadata", {}))
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> NumPyPCA:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
