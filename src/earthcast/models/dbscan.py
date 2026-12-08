"""Density-Based Spatial Clustering of Applications with Noise (DBSCAN)."""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.spatial import cKDTree

from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


def compute_k_distances(
    X: pd.DataFrame | ArrayLike,
    *,
    k: int = 5,
    leaf_size: int = 40,
) -> np.ndarray:
    """Compute sorted ascending distance to the k-th nearest neighbor (self included/1-indexed)."""
    X_arr, _ = _coerce_feature_matrix(X)
    k_val = int(k)
    if k_val < 1 or k_val > X_arr.shape[0]:
        raise ValueError(f"k must lie in [1, n_samples={X_arr.shape[0]}]; got {k}.")
    tree = cKDTree(X_arr, leafsize=leaf_size)
    dists, _ = tree.query(X_arr, k=k_val)
    kth = dists[:, -1] if k_val > 1 else dists
    return np.sort(np.asarray(kth, dtype=np.float64))


class DBSCAN:
    """Custom density-based clustering with explicit BFS connectivity expansion.

    Uses ``scipy.spatial.cKDTree`` solely for spatial radius-neighborhood lookups;
    core-point identification, density-reachable expansion, and deterministic
    cluster traversal are implemented explicitly.

    Note: DBSCAN is transductive and does not define an inductive ``predict()``.
    Use :meth:`assign_to_core_neighbors` if a separate out-of-sample nearest-core
    assignment heuristic is explicitly requested.
    """

    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
        *,
        leaf_size: int = 40,
    ) -> None:
        if not np.isfinite(eps) or float(eps) <= 0.0:
            raise ValueError(f"eps must be finite and positive; got {eps}.")
        if int(min_samples) < 1:
            raise ValueError(f"min_samples must be at least 1; got {min_samples}.")
        if int(leaf_size) < 1:
            raise ValueError(f"leaf_size must be at least 1; got {leaf_size}.")

        self.eps = float(eps)
        self.min_samples = int(min_samples)
        self.leaf_size = int(leaf_size)

        self.labels_: np.ndarray | None = None
        self.core_sample_indices_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.n_clusters_: int = 0
        self.noise_count_: int = 0
        self.noise_fraction_: float = 0.0
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.fit_duration_sec_: float = 0.0

    @property
    def is_fitted_(self) -> bool:
        return self.labels_ is not None

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> DBSCAN:
        """Identify core samples and expand density-connected clusters in deterministic order."""
        t0 = time.perf_counter()
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        if explicit_names is not None:
            if len(explicit_names) != X_arr.shape[1]:
                raise ValueError("feature_names length does not match X columns.")
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        n_samples = X_arr.shape[0]
        tree = cKDTree(X_arr, leafsize=self.leaf_size)
        # Spatial index provides exact Euclidean eps-neighborhoods; clustering logic below is explicit.
        neighborhoods = tree.query_ball_tree(tree, r=self.eps)

        # Deterministic sorted neighbor lists and core-point identification
        sorted_neighbors = [sorted(int(j) for j in nbrs) for nbrs in neighborhoods]
        is_core = np.array([len(nbrs) >= self.min_samples for nbrs in sorted_neighbors], dtype=bool)

        # States: -2 = unvisited, -1 = noise, >= 0 = cluster id
        labels = np.full(n_samples, -2, dtype=np.int64)
        cluster_id = 0

        for idx in range(n_samples):
            if labels[idx] != -2:
                continue
            if not is_core[idx]:
                labels[idx] = -1
                continue

            # Start new cluster and expand via deterministic BFS over density-reachable points
            labels[idx] = cluster_id
            queue: deque[int] = deque(j for j in sorted_neighbors[idx] if j != idx)
            in_queue_or_visited = {idx}
            for j in queue:
                in_queue_or_visited.add(j)

            while queue:
                curr = queue.popleft()
                if labels[curr] == -1:
                    # Border observation absorbed into current cluster
                    labels[curr] = cluster_id
                if labels[curr] != -2:
                    continue
                labels[curr] = cluster_id
                if is_core[curr]:
                    for nxt in sorted_neighbors[curr]:
                        if nxt not in in_queue_or_visited:
                            in_queue_or_visited.add(nxt)
                            queue.append(nxt)

            cluster_id += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.where(is_core)[0].astype(np.int64)
        self.components_ = X_arr[self.core_sample_indices_].copy()
        self.n_clusters_ = int(cluster_id)
        self.noise_count_ = int(np.sum(labels == -1))
        self.noise_fraction_ = float(self.noise_count_ / n_samples)
        self.n_features_in_ = int(X_arr.shape[1])
        self.n_samples_seen_ = int(n_samples)
        self.feature_names_in_ = resolved_names
        self.fit_duration_sec_ = time.perf_counter() - t0
        return self

    def fit_predict(
        self,
        X: pd.DataFrame | ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> np.ndarray:
        """Fit DBSCAN on X and return cluster labels (-1 denotes noise)."""
        self.fit(X, feature_names=feature_names)
        assert self.labels_ is not None
        return self.labels_.copy()

    def assign_to_core_neighbors(self, X_new: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Separate out-of-sample heuristic: assign to nearest fitted core sample within eps, else -1.

        Note: Not equivalent to KMeans.predict(); provided solely as an explicit core-neighbor
        nearest-distance heuristic.
        """
        if not self.is_fitted_:
            raise NotFittedError("DBSCAN must be fitted before out-of-sample core assignment.")
        assert self.components_ is not None and self.core_sample_indices_ is not None and self.labels_ is not None
        X_arr, _ = _coerce_feature_matrix(
            X_new,
            expected_feature_names=self.feature_names_in_ if isinstance(X_new, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        if len(self.components_) == 0:
            return np.full(X_arr.shape[0], -1, dtype=np.int64)

        core_tree = cKDTree(self.components_, leafsize=self.leaf_size)
        dists, nearest_pos = core_tree.query(X_arr, k=1)
        core_labels = self.labels_[self.core_sample_indices_]
        out = np.where(dists <= self.eps, core_labels[nearest_pos], -1)
        return out.astype(np.int64)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("DBSCAN must be fitted before serialization.")
        assert self.labels_ is not None and self.core_sample_indices_ is not None and self.components_ is not None
        return {
            "type": "DBSCAN",
            "eps": self.eps,
            "min_samples": self.min_samples,
            "leaf_size": self.leaf_size,
            "n_clusters": self.n_clusters_,
            "noise_count": self.noise_count_,
            "noise_fraction": self.noise_fraction_,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "core_sample_indices": self.core_sample_indices_.tolist(),
            "labels": self.labels_.tolist(),
            "components": self.components_.tolist(),
        }

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target
