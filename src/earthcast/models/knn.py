"""Chunked memory-bounded K-Nearest Neighbors binary classifier in NumPy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.classification_metrics import _validate_binary_targets
from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


class KNNClassifier:
    """Memory-bounded K-Nearest Neighbors classifier in float64 NumPy.

    Supports Euclidean and Manhattan distances, uniform and inverse-distance
    voting (handling zero-distance exact matches), deterministic tie-breaking,
    and chunked distance evaluation without materializing full 3D tensors.
    """

    def __init__(
        self,
        *,
        n_neighbors: int = 5,
        metric: str = "euclidean",
        weights: str = "uniform",
        chunk_size: int = 256,
        train_chunk_size: int = 2048,
        threshold: float = 0.5,
    ) -> None:
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1.")
        if metric not in ("euclidean", "manhattan"):
            raise ValueError(f"metric must be 'euclidean' or 'manhattan'; got {metric!r}.")
        if weights not in ("uniform", "distance"):
            raise ValueError(f"weights must be 'uniform' or 'distance'; got {weights!r}.")
        if chunk_size < 1 or train_chunk_size < 1:
            raise ValueError("chunk_size and train_chunk_size must be at least 1.")
        if not np.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must lie in [0, 1].")

        self.n_neighbors = int(n_neighbors)
        self.metric = metric
        self.weights = weights
        self.chunk_size = int(chunk_size)
        self.train_chunk_size = int(train_chunk_size)
        self.threshold = float(threshold)

        self.X_train_: np.ndarray | None = None
        self.X_train_sq_norm_: np.ndarray | None = None
        self.y_train_: np.ndarray | None = None
        self.majority_class_: int | None = None
        self.n_features_in_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None

    @property
    def is_fitted_(self) -> bool:
        return self.X_train_ is not None and self.y_train_ is not None

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> KNNClassifier:
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        y_arr = _validate_binary_targets(y)
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError("y length does not match X row count.")
        if self.n_neighbors > X_arr.shape[0]:
            raise ValueError(
                f"n_neighbors ({self.n_neighbors}) exceeds training sample count ({X_arr.shape[0]})."
            )
        if explicit_names is not None:
            if len(explicit_names) != X_arr.shape[1]:
                raise ValueError("feature_names length does not match X columns.")
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        self.X_train_ = X_arr.copy()
        self.X_train_sq_norm_ = (
            np.sum(self.X_train_ * self.X_train_, axis=1, dtype=np.float64)
            if self.metric == "euclidean"
            else None
        )
        self.y_train_ = y_arr.copy()
        self.majority_class_ = 1 if float(np.mean(y_arr == 1)) > 0.5 else 0
        self.n_features_in_ = int(X_arr.shape[1])
        self.feature_names_in_ = resolved_names
        return self

    def _chunk_pairwise_distances(self, X_query_chunk: np.ndarray, X_train_chunk: np.ndarray, train_sq_chunk: np.ndarray | None) -> np.ndarray:
        if self.metric == "euclidean":
            assert train_sq_chunk is not None
            q_sq = np.sum(X_query_chunk * X_query_chunk, axis=1, dtype=np.float64)[:, None]
            sq_dists = q_sq + train_sq_chunk[None, :] - 2.0 * (X_query_chunk @ X_train_chunk.T)
            return np.sqrt(np.maximum(0.0, sq_dists))
        # Cache-friendly L1 distance over (query_chunk, train_chunk) avoiding 3D allocations
        out = np.zeros((X_query_chunk.shape[0], X_train_chunk.shape[0]), dtype=np.float64)
        for j in range(X_query_chunk.shape[1]):
            out += np.abs(X_query_chunk[:, j : j + 1] - X_train_chunk[:, j : j + 1].T)
        return out

    def _k_nearest_for_chunk(self, X_query_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (top_k_distances, top_k_indices) using deterministic index tie-breaking."""
        assert self.X_train_ is not None
        n_q = X_query_chunk.shape[0]
        n_tr = self.X_train_.shape[0]
        k = self.n_neighbors

        best_dists = np.full((n_q, k), np.inf, dtype=np.float64)
        best_indices = np.full((n_q, k), n_tr, dtype=np.int64)

        for tr_start in range(0, n_tr, self.train_chunk_size):
            tr_end = min(n_tr, tr_start + self.train_chunk_size)
            X_tr_c = self.X_train_[tr_start:tr_end]
            sq_c = self.X_train_sq_norm_[tr_start:tr_end] if self.X_train_sq_norm_ is not None else None
            dists_c = self._chunk_pairwise_distances(X_query_chunk, X_tr_c, sq_c)
            idx_c = np.broadcast_to(
                np.arange(tr_start, tr_end, dtype=np.int64)[None, :], (n_q, tr_end - tr_start)
            )

            merged_d = np.hstack([best_dists, dists_c])
            merged_i = np.hstack([best_indices, idx_c])
            # Stable sort by distance then original index for deterministic ties
            order = np.argsort(merged_d, axis=1, kind="mergesort")
            row_idx = np.arange(n_q)[:, None]
            best_dists = merged_d[row_idx, order[:, :k]]
            best_indices = merged_i[row_idx, order[:, :k]]

        return best_dists, best_indices

    def kneighbors(self, X: pd.DataFrame | ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """Return exact (distances, train_indices) for the K nearest training samples."""
        if not self.is_fitted_:
            raise NotFittedError("KNNClassifier must be fitted before kneighbors.")
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        n_q = X_arr.shape[0]
        all_dists = np.empty((n_q, self.n_neighbors), dtype=np.float64)
        all_indices = np.empty((n_q, self.n_neighbors), dtype=np.int64)
        for start in range(0, n_q, self.chunk_size):
            end = min(n_q, start + self.chunk_size)
            d_c, i_c = self._k_nearest_for_chunk(X_arr[start:end])
            all_dists[start:end] = d_c
            all_indices[start:end] = i_c
        return all_dists, all_indices

    def predict_proba_from_neighbors(
        self,
        dists: np.ndarray,
        indices: np.ndarray,
        *,
        n_neighbors: int | None = None,
        weights: str | None = None,
    ) -> np.ndarray:
        """Predict positive-class probabilities from precomputed sorted neighbor slices."""
        if not self.is_fitted_:
            raise NotFittedError("KNNClassifier must be fitted before prediction.")
        assert self.y_train_ is not None
        k_use = self.n_neighbors if n_neighbors is None else int(n_neighbors)
        w_use = self.weights if weights is None else str(weights)
        if k_use < 1 or k_use > indices.shape[1]:
            raise ValueError(f"n_neighbors ({k_use}) must lie in [1, {indices.shape[1]}].")
        if w_use not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'.")

        d_sub = dists[:, :k_use]
        neighbor_labels = self.y_train_[indices[:, :k_use]].astype(np.float64)
        if w_use == "uniform":
            return np.mean(neighbor_labels, axis=1)

        probs = np.empty(len(d_sub), dtype=np.float64)
        for row in range(len(d_sub)):
            d_row = d_sub[row]
            y_row = neighbor_labels[row]
            zero_mask = d_row == 0.0
            if zero_mask.any():
                probs[row] = float(np.mean(y_row[zero_mask]))
            else:
                inv_d = 1.0 / d_row
                probs[row] = float(np.sum(inv_d * y_row) / np.sum(inv_d))
        return probs

    def predict_proba(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Predict positive-class probabilities using uniform or distance-weighted KNN voting."""
        dists, indices = self.kneighbors(X)
        return self.predict_proba_from_neighbors(dists, indices)

    def predict(
        self, X: pd.DataFrame | ArrayLike, *, threshold: float | None = None
    ) -> np.ndarray:
        """Predict binary labels with deterministic tie handling."""
        thr = self.threshold if threshold is None else float(threshold)
        if not np.isfinite(thr) or not (0.0 <= thr <= 1.0):
            raise ValueError("threshold must lie in [0, 1].")
        probs = self.predict_proba(X)
        assert self.majority_class_ is not None
        if thr == 0.5:
            tie_mask = probs == 0.5
            preds = (probs > 0.5).astype(np.int64)
            preds[tie_mask] = self.majority_class_
            return preds
        return (probs >= thr).astype(np.int64)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("KNNClassifier must be fitted before serialization.")
        assert self.X_train_ is not None and self.y_train_ is not None
        return {
            "type": "KNNClassifier",
            "n_neighbors": self.n_neighbors,
            "metric": self.metric,
            "weights": self.weights,
            "chunk_size": self.chunk_size,
            "train_chunk_size": self.train_chunk_size,
            "threshold": self.threshold,
            "n_features_in": self.n_features_in_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "majority_class": self.majority_class_,
            "X_train": self.X_train_.tolist(),
            "y_train": self.y_train_.tolist(),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> KNNClassifier:
        if state.get("type") != "KNNClassifier":
            raise ValueError("Invalid KNNClassifier state payload.")
        model = cls(
            n_neighbors=int(state["n_neighbors"]),
            metric=str(state["metric"]),
            weights=str(state["weights"]),
            chunk_size=int(state["chunk_size"]),
            train_chunk_size=int(state["train_chunk_size"]),
            threshold=float(state["threshold"]),
        )
        model.X_train_ = np.asarray(state["X_train"], dtype=np.float64)
        model.X_train_sq_norm_ = (
            np.sum(model.X_train_ * model.X_train_, axis=1, dtype=np.float64)
            if model.metric == "euclidean"
            else None
        )
        model.y_train_ = np.asarray(state["y_train"], dtype=np.int64)
        model.majority_class_ = int(state["majority_class"])
        model.n_features_in_ = int(state["n_features_in"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state()), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> KNNClassifier:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
