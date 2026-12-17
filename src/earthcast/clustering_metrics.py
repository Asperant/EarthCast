"""Unsupervised clustering evaluation metrics implemented from scratch in NumPy."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import adjusted_rand_score as _sk_ari
from sklearn.metrics import normalized_mutual_info_score as _sk_nmi


def _validate_clustering_inputs(
    X: ArrayLike,
    labels: ArrayLike,
    *,
    ignore_noise: bool = True,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Validate 2D finite feature matrix and 1D integer labels, filtering noise if configured."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D numeric array.")
    if not np.isfinite(X_arr).all():
        raise ValueError("X must contain only finite values.")

    lbl = np.asarray(labels)
    if lbl.ndim != 1 or lbl.shape[0] != X_arr.shape[0]:
        raise ValueError("labels must be a 1D array matching X row count.")
    if not np.issubdtype(lbl.dtype, np.integer):
        if np.isfinite(lbl).all() and np.array_equal(lbl, lbl.astype(np.int64)):
            lbl = lbl.astype(np.int64)
        else:
            raise ValueError("labels must contain integer cluster assignments.")
    else:
        lbl = lbl.astype(np.int64)

    noise_mask = lbl == -1
    noise_count = int(np.sum(noise_mask))
    if ignore_noise and noise_count > 0:
        keep = ~noise_mask
        X_valid = X_arr[keep]
        lbl_valid = lbl[keep]
    else:
        X_valid = X_arr
        lbl_valid = lbl

    return X_valid, lbl_valid, noise_count, int(X_arr.shape[0])


def within_cluster_sum_of_squares(
    X: ArrayLike,
    labels: ArrayLike,
    *,
    centroids: ArrayLike | None = None,
    ignore_noise: bool = True,
) -> float:
    """Compute within-cluster sum of squared Euclidean distances (WCSS / inertia)."""
    X_v, lbl_v, _, _ = _validate_clustering_inputs(X, labels, ignore_noise=ignore_noise)
    if len(lbl_v) == 0:
        return float("nan")

    unique_labels = np.unique(lbl_v)
    if centroids is not None:
        cents = np.asarray(centroids, dtype=np.float64)
        if cents.ndim != 2 or cents.shape[1] != X_v.shape[1]:
            raise ValueError("centroids shape does not match X feature count.")
        if np.any(lbl_v < 0) or np.any(lbl_v >= cents.shape[0]):
            raise ValueError("labels contain cluster indices outside centroids range.")
        diff = X_v - cents[lbl_v]
        return float(np.sum(diff * diff))

    wcss = 0.0
    for c in unique_labels:
        pts = X_v[lbl_v == c]
        mu = np.mean(pts, axis=0)
        diff = pts - mu
        wcss += float(np.sum(diff * diff))
    return float(wcss)


def silhouette_score(
    X: ArrayLike,
    labels: ArrayLike,
    *,
    sample_size: int | None = None,
    seed: int = 42,
    chunk_size: int = 512,
    ignore_noise: bool = True,
) -> float:
    """Compute memory-bounded mean Silhouette coefficient in NumPy.

    Returns NaN when fewer than 2 clusters or zero non-singleton degrees of freedom exist.
    """
    X_v, lbl_v, _, _ = _validate_clustering_inputs(X, labels, ignore_noise=ignore_noise)
    n_valid = len(lbl_v)
    if n_valid < 3:
        return float("nan")

    if sample_size is not None and n_valid > int(sample_size):
        if int(sample_size) < 3:
            raise ValueError("sample_size must be at least 3.")
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n_valid, size=int(sample_size), replace=False))
        X_v = X_v[idx]
        lbl_v = lbl_v[idx]
        n_valid = len(lbl_v)

    unique_labels, inverse = np.unique(lbl_v, return_inverse=True)
    n_clusters = len(unique_labels)
    if n_clusters < 2 or n_clusters >= n_valid:
        return float("nan")

    counts = np.bincount(inverse, minlength=n_clusters).astype(np.float64)
    x_sq = np.sum(X_v * X_v, axis=1, dtype=np.float64)
    s_vals = np.zeros(n_valid, dtype=np.float64)

    for start in range(0, n_valid, chunk_size):
        end = min(n_valid, start + chunk_size)
        X_q = X_v[start:end]
        q_sq = x_sq[start:end, None]
        sq_d = q_sq + x_sq[None, :] - 2.0 * (X_q @ X_v.T)
        dists = np.sqrt(np.maximum(0.0, sq_d))

        # Sum distances from each query in chunk to every cluster
        cluster_sums = np.zeros((end - start, n_clusters), dtype=np.float64)
        for c_idx in range(n_clusters):
            cluster_sums[:, c_idx] = np.sum(dists[:, inverse == c_idx], axis=1)

        row_c = inverse[start:end]
        for row in range(end - start):
            c = row_c[row]
            c_count = counts[c]
            if c_count <= 1.0:
                s_vals[start + row] = 0.0
                continue
            a_i = cluster_sums[row, c] / (c_count - 1.0)
            other_means = [
                cluster_sums[row, oc] / counts[oc]
                for oc in range(n_clusters)
                if oc != c and counts[oc] > 0
            ]
            b_i = min(other_means)
            denom = max(a_i, b_i)
            s_vals[start + row] = 0.0 if denom == 0.0 else (b_i - a_i) / denom

    return float(np.mean(s_vals))


def davies_bouldin_score(
    X: ArrayLike,
    labels: ArrayLike,
    *,
    ignore_noise: bool = True,
) -> float:
    """Compute exact Davies-Bouldin Index (lower is better; NaN if undefined)."""
    X_v, lbl_v, _, _ = _validate_clustering_inputs(X, labels, ignore_noise=ignore_noise)
    n_valid = len(lbl_v)
    unique_labels, inverse = np.unique(lbl_v, return_inverse=True)
    n_clusters = len(unique_labels)
    if n_valid < 2 or n_clusters < 2 or n_clusters >= n_valid:
        return float("nan")

    centroids = np.empty((n_clusters, X_v.shape[1]), dtype=np.float64)
    intra_disp = np.empty(n_clusters, dtype=np.float64)
    for c_idx in range(n_clusters):
        pts = X_v[inverse == c_idx]
        mu = np.mean(pts, axis=0)
        centroids[c_idx] = mu
        intra_disp[c_idx] = float(np.mean(np.linalg.norm(pts - mu, axis=1)))

    # Pairwise centroid distances
    diff = centroids[:, None, :] - centroids[None, :, :]
    cent_dists = np.linalg.norm(diff, axis=2)

    if np.any((cent_dists == 0.0) & (~np.eye(n_clusters, dtype=bool))):
        return float("nan")

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (intra_disp[:, None] + intra_disp[None, :]) / cent_dists
    np.fill_diagonal(ratio, -np.inf)
    if not np.isfinite(np.max(ratio, axis=1)).all():
        return float("nan")
    return float(np.mean(np.max(ratio, axis=1)))


def calinski_harabasz_score(
    X: ArrayLike,
    labels: ArrayLike,
    *,
    ignore_noise: bool = True,
) -> float:
    """Compute exact Calinski-Harabasz Variance Ratio Criterion (higher is better)."""
    X_v, lbl_v, _, _ = _validate_clustering_inputs(X, labels, ignore_noise=ignore_noise)
    n_valid = len(lbl_v)
    unique_labels, inverse = np.unique(lbl_v, return_inverse=True)
    n_clusters = len(unique_labels)
    if n_valid < 3 or n_clusters < 2 or n_clusters >= n_valid:
        return float("nan")

    overall_mean = np.mean(X_v, axis=0)
    extra_disp = 0.0
    intra_disp = 0.0
    for c_idx in range(n_clusters):
        pts = X_v[inverse == c_idx]
        mu = np.mean(pts, axis=0)
        d_mean = mu - overall_mean
        extra_disp += float(len(pts) * np.dot(d_mean, d_mean))
        d_pts = pts - mu
        intra_disp += float(np.sum(d_pts * d_pts))

    if intra_disp == 0.0:
        return float("nan")
    return float((extra_disp / (n_clusters - 1)) / (intra_disp / (n_valid - n_clusters)))


def adjusted_rand_index(labels_true: ArrayLike, labels_pred: ArrayLike) -> float:
    """Label-invariant partition agreement using Adjusted Rand Index (reference)."""
    return float(_sk_ari(np.asarray(labels_true), np.asarray(labels_pred)))


def normalized_mutual_info(labels_true: ArrayLike, labels_pred: ArrayLike) -> float:
    """Label-invariant partition agreement using Normalized Mutual Information (reference)."""
    return float(_sk_nmi(np.asarray(labels_true), np.asarray(labels_pred), average_method="arithmetic"))


def evaluate_clustering(
    X: ArrayLike,
    labels: ArrayLike,
    *,
    centroids: ArrayLike | None = None,
    ignore_noise: bool = True,
    silhouette_sample_size: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute complete clustering quality metrics and noise coverage metadata."""
    X_v, lbl_v, noise_count, total_count = _validate_clustering_inputs(
        X, labels, ignore_noise=ignore_noise
    )
    unique_clusters = np.unique(lbl_v) if len(lbl_v) > 0 else np.array([], dtype=np.int64)
    n_clusters = int(len(unique_clusters))

    return {
        "total_samples": total_count,
        "evaluated_samples": int(len(lbl_v)),
        "noise_count": noise_count,
        "noise_fraction": float(noise_count / total_count) if total_count > 0 else 0.0,
        "n_clusters": n_clusters,
        "cluster_sizes": {int(c): int(np.sum(lbl_v == c)) for c in unique_clusters},
        "wcss": within_cluster_sum_of_squares(
            X_v, lbl_v, centroids=centroids, ignore_noise=False
        )
        if len(lbl_v) > 0
        else float("nan"),
        "silhouette": silhouette_score(
            X_v,
            lbl_v,
            sample_size=silhouette_sample_size,
            seed=seed,
            ignore_noise=False,
        )
        if n_clusters >= 2
        else float("nan"),
        "davies_bouldin": davies_bouldin_score(X_v, lbl_v, ignore_noise=False)
        if n_clusters >= 2
        else float("nan"),
        "calinski_harabasz": calinski_harabasz_score(X_v, lbl_v, ignore_noise=False)
        if n_clusters >= 2
        else float("nan"),
    }
