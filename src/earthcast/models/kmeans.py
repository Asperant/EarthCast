"""NumPy K-Means clustering with K-Means++ initialization and memory-bounded assignment."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


class KMeans:
    """Lloyd's K-Means clustering implemented from scratch in float64 NumPy.

    Supports ``k-means++`` squared-distance weighted initialization, ``random``
    initialization, or explicit deterministic centroid arrays for verification.
    """

    def __init__(
        self,
        n_clusters: int = 5,
        *,
        init: str | ArrayLike = "k-means++",
        n_init: int = 5,
        max_iter: int = 300,
        tol: float = 1e-4,
        random_state: int = 42,
        chunk_size: int = 4096,
    ) -> None:
        if int(n_clusters) < 1:
            raise ValueError(f"n_clusters must be at least 1; got {n_clusters}.")
        if int(max_iter) < 1:
            raise ValueError(f"max_iter must be at least 1; got {max_iter}.")
        if not np.isfinite(tol) or float(tol) < 0.0:
            raise ValueError(f"tol must be finite and non-negative; got {tol}.")
        if int(chunk_size) < 1:
            raise ValueError(f"chunk_size must be at least 1; got {chunk_size}.")

        self.n_clusters = int(n_clusters)
        if isinstance(init, str):
            if init not in ("k-means++", "random"):
                raise ValueError("init string must be 'k-means++' or 'random'.")
            self.init: str | np.ndarray = init
            if int(n_init) < 1:
                raise ValueError(f"n_init must be at least 1; got {n_init}.")
            self.n_init = int(n_init)
        else:
            init_arr = np.asarray(init, dtype=np.float64)
            if init_arr.ndim != 2 or init_arr.shape[0] != self.n_clusters:
                raise ValueError(
                    f"Explicit init centroids must have shape ({self.n_clusters}, n_features)."
                )
            if not np.isfinite(init_arr).all():
                raise ValueError("Explicit init centroids must be finite.")
            self.init = init_arr.copy()
            self.n_init = 1

        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = int(random_state)
        self.chunk_size = int(chunk_size)

        self.cluster_centers_: np.ndarray | None = None
        self.labels_: np.ndarray | None = None
        self.inertia_: float | None = None
        self.n_iter_: int = 0
        self.converged_: bool = False
        self.inertia_history_: list[float] = []
        self.reseeded_empty_clusters_: int = 0
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.fit_duration_sec_: float = 0.0
        self.metadata_: dict[str, Any] = {}

    @property
    def is_fitted_(self) -> bool:
        return self.cluster_centers_ is not None

    def _init_random(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        idx = rng.choice(X.shape[0], size=self.n_clusters, replace=False)
        return X[idx].copy()

    def _init_kmeans_plus_plus(
        self, X: np.ndarray, x_sq: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Select K initial centroids proportional to squared distance to nearest chosen center."""
        n_samples, n_features = X.shape
        centers = np.empty((self.n_clusters, n_features), dtype=np.float64)
        first_idx = int(rng.integers(0, n_samples))
        centers[0] = X[first_idx]

        # Maintain minimum squared distance from every sample to closest center chosen so far
        c0_sq = float(np.dot(centers[0], centers[0]))
        min_sq_dists = np.maximum(0.0, x_sq + c0_sq - 2.0 * (X @ centers[0]))

        for c in range(1, self.n_clusters):
            total_d = float(np.sum(min_sq_dists))
            if not np.isfinite(total_d) or total_d <= 0.0:
                # All remaining points coincide with already-selected centers
                next_idx = int(rng.integers(0, n_samples))
            else:
                probs = min_sq_dists / total_d
                # Guard floating sum rounding before multinomial/choice
                probs = probs / float(np.sum(probs))
                next_idx = int(rng.choice(n_samples, p=probs))
            centers[c] = X[next_idx]
            cn_sq = float(np.dot(centers[c], centers[c]))
            new_sq_dists = np.maximum(0.0, x_sq + cn_sq - 2.0 * (X @ centers[c]))
            min_sq_dists = np.minimum(min_sq_dists, new_sq_dists)

        return centers

    def _assign_chunks(
        self, X: np.ndarray, x_sq: np.ndarray, centers: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
        """Assign points to nearest centroid and accumulate cluster sums/counts in bounded chunks."""
        n_samples, n_features = X.shape
        n_clusters = self.n_clusters
        labels = np.empty(n_samples, dtype=np.int64)
        min_sq_dists = np.empty(n_samples, dtype=np.float64)
        c_sq = np.sum(centers * centers, axis=1, dtype=np.float64)[None, :]
        cluster_sums = np.zeros((n_clusters, n_features), dtype=np.float64)
        cluster_counts = np.zeros(n_clusters, dtype=np.int64)
        ks = np.arange(n_clusters)[None, :]

        for start in range(0, n_samples, self.chunk_size):
            end = min(n_samples, start + self.chunk_size)
            X_chunk = X[start:end]
            partial = c_sq - 2.0 * (X_chunk @ centers.T)
            best_c = np.argmin(partial, axis=1)
            labels[start:end] = best_c
            min_sq = np.maximum(0.0, x_sq[start:end] + partial[np.arange(end - start), best_c])
            min_sq_dists[start:end] = min_sq
            cluster_counts += np.bincount(best_c, minlength=n_clusters)
            one_hot = (best_c[:, None] == ks).astype(np.float64, copy=False)
            cluster_sums += one_hot.T @ X_chunk

        return labels, min_sq_dists, float(np.sum(min_sq_dists)), cluster_sums, cluster_counts

    def _run_single_init(
        self, X: np.ndarray, x_sq: np.ndarray, initial_centers: np.ndarray, scale_ref: float
    ) -> tuple[np.ndarray, np.ndarray, float, int, bool, list[float], int]:
        centers = initial_centers.copy()
        n_samples, _ = X.shape
        inertia_hist: list[float] = []
        converged = False
        reseeded = 0
        labels = np.zeros(n_samples, dtype=np.int64)
        inertia = float("inf")
        n_iter = 0

        for it in range(1, self.max_iter + 1):
            labels, min_sq_dists, inertia, cluster_sums, cluster_counts = self._assign_chunks(
                X, x_sq, centers
            )
            inertia_hist.append(inertia)
            n_iter = it

            new_centers = np.empty_like(centers)
            unused_mask = np.ones(n_samples, dtype=bool)
            empty_ids: list[int] = []

            for k in range(self.n_clusters):
                cnt = int(cluster_counts[k])
                if cnt > 0:
                    new_centers[k] = cluster_sums[k] / float(cnt)
                else:
                    empty_ids.append(k)

            # Deterministic empty-cluster re-seeding to highest residual squared error points
            if empty_ids:
                err_order = np.argsort(-min_sq_dists, kind="mergesort")
                ptr = 0
                for k in empty_ids:
                    while ptr < n_samples and not unused_mask[err_order[ptr]]:
                        ptr += 1
                    chosen = int(err_order[ptr]) if ptr < n_samples else 0
                    unused_mask[chosen] = False
                    new_centers[k] = X[chosen]
                    reseeded += 1

            shift_sq = float(np.sum((new_centers - centers) ** 2))
            centers = new_centers
            if shift_sq <= (self.tol * self.tol * scale_ref) and not empty_ids:
                labels, _, inertia, _, _ = self._assign_chunks(X, x_sq, centers)
                inertia_hist[-1] = inertia
                converged = True
                break

        if not converged:
            labels, _, inertia, _, _ = self._assign_chunks(X, x_sq, centers)
            if inertia_hist:
                inertia_hist[-1] = inertia

        return labels, centers, inertia, n_iter, converged, inertia_hist, reseeded

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> KMeans:
        """Fit K-Means centroids on training observations."""
        t0 = time.perf_counter()
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        if X_arr.shape[0] < self.n_clusters:
            raise ValueError(
                f"n_samples ({X_arr.shape[0]}) must be at least n_clusters ({self.n_clusters})."
            )
        if explicit_names is not None:
            if len(explicit_names) != X_arr.shape[1]:
                raise ValueError("feature_names length does not match X columns.")
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        if isinstance(self.init, np.ndarray) and self.init.shape[1] != X_arr.shape[1]:
            raise ValueError(
                f"Explicit init feature count ({self.init.shape[1]}) != X ({X_arr.shape[1]})."
            )

        rng = np.random.default_rng(self.random_state)
        x_sq = np.sum(X_arr * X_arr, axis=1, dtype=np.float64)
        scale_ref = max(1.0, float(np.mean(np.var(X_arr, axis=0))))

        best_inertia = float("inf")
        best_res: tuple[np.ndarray, np.ndarray, float, int, bool, list[float], int] | None = None

        for _ in range(self.n_init):
            if isinstance(self.init, np.ndarray):
                init_c = self.init
            elif self.init == "k-means++":
                init_c = self._init_kmeans_plus_plus(X_arr, x_sq, rng)
            else:
                init_c = self._init_random(X_arr, rng)

            res = self._run_single_init(X_arr, x_sq, init_c, scale_ref)
            if res[2] < best_inertia:
                best_inertia = res[2]
                best_res = res

        assert best_res is not None
        (
            self.labels_,
            self.cluster_centers_,
            self.inertia_,
            self.n_iter_,
            self.converged_,
            self.inertia_history_,
            self.reseeded_empty_clusters_,
        ) = best_res
        self.n_features_in_ = int(X_arr.shape[1])
        self.n_samples_seen_ = int(X_arr.shape[0])
        self.feature_names_in_ = resolved_names
        self.fit_duration_sec_ = time.perf_counter() - t0
        self.metadata_ = dict(metadata) if metadata is not None else {}
        return self

    def transform(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Compute Euclidean distances from each observation in X to every cluster centroid."""
        if not self.is_fitted_:
            raise NotFittedError("KMeans must be fitted before transform.")
        assert self.cluster_centers_ is not None
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        n_samples = X_arr.shape[0]
        out = np.empty((n_samples, self.n_clusters), dtype=np.float64)
        c_sq = np.sum(self.cluster_centers_ * self.cluster_centers_, axis=1, dtype=np.float64)[None, :]
        for start in range(0, n_samples, self.chunk_size):
            end = min(n_samples, start + self.chunk_size)
            X_c = X_arr[start:end]
            q_sq = np.sum(X_c * X_c, axis=1, dtype=np.float64)[:, None]
            sq_mat = np.maximum(0.0, q_sq + c_sq - 2.0 * (X_c @ self.cluster_centers_.T))
            out[start:end] = np.sqrt(sq_mat)
        return out

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Assign each observation in X to the closest fitted cluster centroid."""
        if not self.is_fitted_:
            raise NotFittedError("KMeans must be fitted before predict.")
        assert self.cluster_centers_ is not None
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        x_sq = np.sum(X_arr * X_arr, axis=1, dtype=np.float64)
        labels, _, _, _, _ = self._assign_chunks(X_arr, x_sq, self.cluster_centers_)
        return labels

    def fit_predict(
        self,
        X: pd.DataFrame | ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> np.ndarray:
        """Fit K-Means and return cluster labels on X."""
        self.fit(X, feature_names=feature_names)
        assert self.labels_ is not None
        return self.labels_.copy()

    def to_state(self) -> dict[str, Any]:
        """Serialize fitted centroids and full model identity/feature metadata."""
        if not self.is_fitted_:
            raise NotFittedError("KMeans must be fitted before serialization.")
        assert self.cluster_centers_ is not None
        return {
            "type": "KMeans",
            "n_clusters": self.n_clusters,
            "init": "custom" if isinstance(self.init, np.ndarray) else self.init,
            "n_init": self.n_init,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "random_state": self.random_state,
            "chunk_size": self.chunk_size,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "cluster_centers": self.cluster_centers_.tolist(),
            "inertia": self.inertia_,
            "n_iter": self.n_iter_,
            "converged": self.converged_,
            "reseeded_empty_clusters": self.reseeded_empty_clusters_,
            "metadata": self.metadata_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> KMeans:
        """Reconstruct a fitted KMeans model from a serialized state dictionary."""
        if state.get("type") != "KMeans":
            raise ValueError("Invalid KMeans state payload.")
        init_val = state.get("init", "k-means++")
        centers = np.asarray(state["cluster_centers"], dtype=np.float64)
        model = cls(
            n_clusters=int(state["n_clusters"]),
            init=centers if init_val == "custom" else str(init_val),
            n_init=int(state["n_init"]),
            max_iter=int(state["max_iter"]),
            tol=float(state["tol"]),
            random_state=int(state["random_state"]),
            chunk_size=int(state["chunk_size"]),
        )
        model.cluster_centers_ = centers
        model.inertia_ = float(state["inertia"])
        model.n_iter_ = int(state["n_iter"])
        model.converged_ = bool(state["converged"])
        model.reseeded_empty_clusters_ = int(state.get("reseeded_empty_clusters", 0))
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.metadata_ = dict(state.get("metadata", {}))
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> KMeans:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
