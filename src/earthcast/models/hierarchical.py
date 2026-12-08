"""Agglomerative hierarchical clustering implemented from scratch in NumPy."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


def _pairwise_euclidean(X: np.ndarray) -> np.ndarray:
    sq = np.sum(X * X, axis=1, dtype=np.float64)
    sq_mat = np.maximum(0.0, sq[:, None] + sq[None, :] - 2.0 * (X @ X.T))
    dists = np.sqrt(sq_mat)
    np.fill_diagonal(dists, np.inf)
    return dists


class AgglomerativeClustering:
    """Bottom-up agglomerative clustering supporting single, complete, average, and ward linkage.

    Builds the complete merge tree on bounded subsets and stores a SciPy-compatible
    ``linkage_matrix_`` so partitions for any K can be extracted cleanly.
    """

    VALID_LINKAGES = ("single", "complete", "average", "ward")

    def __init__(
        self,
        n_clusters: int = 5,
        *,
        linkage: str = "average",
        max_samples: int = 4000,
    ) -> None:
        if int(n_clusters) < 1:
            raise ValueError(f"n_clusters must be at least 1; got {n_clusters}.")
        if linkage not in self.VALID_LINKAGES:
            raise ValueError(f"linkage must be one of {self.VALID_LINKAGES}; got '{linkage}'.")
        if int(max_samples) < 2:
            raise ValueError("max_samples must be at least 2.")

        self.n_clusters = int(n_clusters)
        self.linkage = linkage
        self.max_samples = int(max_samples)

        self.labels_: np.ndarray | None = None
        self.children_: np.ndarray | None = None
        self.distances_: np.ndarray | None = None
        self.linkage_matrix_: np.ndarray | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.fit_duration_sec_: float = 0.0

    @property
    def is_fitted_(self) -> bool:
        return self.linkage_matrix_ is not None

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> AgglomerativeClustering:
        """Execute Lance-Williams / Ward agglomerative merges from scratch."""
        t0 = time.perf_counter()
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        n = X_arr.shape[0]
        if n > self.max_samples:
            raise ValueError(
                f"AgglomerativeClustering received {n} samples > max_samples={self.max_samples}; "
                "use a bounded deterministic subset to avoid O(N^2) memory/runtime explosion."
            )
        if self.n_clusters > n:
            raise ValueError(f"n_clusters ({self.n_clusters}) cannot exceed n_samples ({n}).")

        if explicit_names is not None:
            if len(explicit_names) != X_arr.shape[1]:
                raise ValueError("feature_names length does not match X columns.")
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        if n == 1:
            self.children_ = np.empty((0, 2), dtype=np.int64)
            self.distances_ = np.empty((0,), dtype=np.float64)
            self.linkage_matrix_ = np.empty((0, 4), dtype=np.float64)
            self.labels_ = np.zeros(1, dtype=np.int64)
            self.n_features_in_ = int(X_arr.shape[1])
            self.n_samples_seen_ = 1
            self.feature_names_in_ = resolved_names
            self.fit_duration_sec_ = time.perf_counter() - t0
            return self

        # Dissimilarity matrix over original n slots (slots get overwritten with merged node ids)
        D = _pairwise_euclidean(X_arr)
        active = np.ones(n, dtype=bool)
        node_ids = np.arange(n, dtype=np.int64)
        sizes = np.ones(n, dtype=np.int64)

        children = np.empty((n - 1, 2), dtype=np.int64)
        distances = np.empty(n - 1, dtype=np.float64)
        linkage_mat = np.empty((n - 1, 4), dtype=np.float64)

        for step in range(n - 1):
            # Find closest pair (i < j) among active clusters
            flat_idx = int(np.argmin(D))
            i, j = divmod(flat_idx, n)
            if i > j:
                i, j = j, i
            d_ij = float(D[i, j])

            id_i, id_j = int(node_ids[i]), int(node_ids[j])
            n_i, n_j = int(sizes[i]), int(sizes[j])
            n_new = n_i + n_j

            children[step] = (min(id_i, id_j), max(id_i, id_j))
            distances[step] = d_ij
            linkage_mat[step] = (float(min(id_i, id_j)), float(max(id_i, id_j)), d_ij, float(n_new))

            # Update distance from merged slot i to every other active slot k via Lance-Williams
            d_ik = D[i]
            d_jk = D[j]
            if self.linkage == "single":
                d_new = np.minimum(d_ik, d_jk)
            elif self.linkage == "complete":
                d_new = np.maximum(d_ik, d_jk)
            elif self.linkage == "average":
                d_new = (n_i * d_ik + n_j * d_jk) / float(n_new)
            else:
                # Ward linkage Lance-Williams recurrence
                n_k = sizes.astype(np.float64)
                denom = n_new + n_k
                val = ((n_i + n_k) * (d_ik * d_ik) + (n_j + n_k) * (d_jk * d_jk) - n_k * (d_ij * d_ij)) / denom
                d_new = np.sqrt(np.maximum(0.0, val))

            d_new[~active] = np.inf
            d_new[i] = np.inf
            d_new[j] = np.inf
            D[i, :] = d_new
            D[:, i] = d_new

            # Deactivate slot j
            active[j] = False
            D[j, :] = np.inf
            D[:, j] = np.inf

            # Store new merged node id & size in slot i
            node_ids[i] = n + step
            sizes[i] = n_new

        self.children_ = children
        self.distances_ = distances
        self.linkage_matrix_ = linkage_mat
        self.n_features_in_ = int(X_arr.shape[1])
        self.n_samples_seen_ = int(n)
        self.feature_names_in_ = resolved_names
        self.labels_ = self.extract_partition(self.n_clusters)
        self.fit_duration_sec_ = time.perf_counter() - t0
        return self

    def extract_partition(self, n_clusters: int) -> np.ndarray:
        """Cut the fitted merge tree cleanly into ``n_clusters`` deterministic partitions."""
        if not self.is_fitted_:
            raise NotFittedError("AgglomerativeClustering must be fitted before extracting partitions.")
        assert self.children_ is not None and self.n_samples_seen_ is not None
        n = self.n_samples_seen_
        k = int(n_clusters)
        if k < 1 or k > n:
            raise ValueError(f"n_clusters must lie in [1, {n}]; got {k}.")
        if k == n:
            return np.arange(n, dtype=np.int64)

        # Replay first (n - k) merges using disjoint-set tracking
        parent = list(range(n + (n - 1)))
        n_merges = n - k

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for step in range(n_merges):
            left, right = int(self.children_[step, 0]), int(self.children_[step, 1])
            merged_node = n + step
            parent[find(left)] = merged_node
            parent[find(right)] = merged_node

        roots = [find(i) for i in range(n)]
        # Map roots cleanly to 0..k-1 in order of first appearance
        mapping: dict[int, int] = {}
        labels = np.empty(n, dtype=np.int64)
        for idx, r in enumerate(roots):
            if r not in mapping:
                mapping[r] = len(mapping)
            labels[idx] = mapping[r]
        return labels

    def fit_predict(
        self,
        X: pd.DataFrame | ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> np.ndarray:
        self.fit(X, feature_names=feature_names)
        assert self.labels_ is not None
        return self.labels_.copy()
