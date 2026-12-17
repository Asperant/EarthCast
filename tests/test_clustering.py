from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.cluster.hierarchy import linkage as scipy_linkage
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from sklearn.cluster import AgglomerativeClustering as SklearnAgglomerative
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import calinski_harabasz_score as sk_calinski_harabasz
from sklearn.metrics import davies_bouldin_score as sk_davies_bouldin
from sklearn.metrics import silhouette_score as sk_silhouette

from earthcast.clustering_metrics import (
    adjusted_rand_index,
    calinski_harabasz_score,
    davies_bouldin_score,
    evaluate_clustering,
    normalized_mutual_info,
    silhouette_score,
    within_cluster_sum_of_squares,
)
from earthcast.models.dbscan import DBSCAN, compute_k_distances
from earthcast.models.hierarchical import AgglomerativeClustering
from earthcast.models.kmeans import KMeans


def test_kmeans_recovers_well_separated_clusters_and_centroids() -> None:
    centers_true = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]], dtype=np.float64)
    X, y_true = make_blobs(
        n_samples=150,
        centers=centers_true,
        cluster_std=0.35,
        random_state=42,
    )
    model = KMeans(n_clusters=3, init="k-means++", n_init=3, random_state=42).fit(
        X, feature_names=["f0", "f1"], metadata={"tag": "synthetic"}
    )
    assert model.n_clusters == 3
    assert model.labels_.shape == (150,)
    assert adjusted_rand_index(y_true, model.labels_) == pytest.approx(1.0)

    # Verify centroid equals exact cluster mean and inertia matches WCSS & transform
    for cid in range(3):
        expected_center = X[model.labels_ == cid].mean(axis=0)
        np.testing.assert_allclose(model.cluster_centers_[cid], expected_center, atol=1e-12)

    wcss = within_cluster_sum_of_squares(X, model.labels_, centroids=model.cluster_centers_)
    assert model.inertia_ == pytest.approx(wcss, rel=1e-12)
    dists = model.transform(X)
    assert dists.shape == (150, 3)
    assert float(np.sum(np.min(dists**2, axis=1))) == pytest.approx(model.inertia_, rel=1e-12)


def test_kmeans_controlled_explicit_init_matches_sklearn() -> None:
    X, _ = make_blobs(n_samples=180, centers=4, n_features=6, cluster_std=1.2, random_state=7)
    init_centers = X[:4].copy()

    ours = KMeans(n_clusters=4, init=init_centers, n_init=1, max_iter=100, tol=1e-8).fit(X)
    theirs = SklearnKMeans(
        n_clusters=4, init=init_centers, n_init=1, max_iter=100, tol=1e-8, algorithm="lloyd"
    ).fit(X)

    assert adjusted_rand_index(ours.labels_, theirs.labels_) == pytest.approx(1.0)
    assert ours.inertia_ == pytest.approx(float(theirs.inertia_), rel=1e-10)
    np.testing.assert_allclose(ours.predict(X), theirs.predict(X))


def test_kmeans_empty_cluster_reseed_duplicate_rows_and_serialization(tmp_path: Path) -> None:
    X = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [0.1, 0.0],
            [10.0, 10.0],
            [10.0, 10.0],
            [10.1, 10.0],
        ],
        dtype=np.float64,
    )
    # Place 3rd initial center far away so initial assignment leaves cluster 2 empty
    bad_init = np.array([[0.0, 0.0], [10.0, 10.0], [500.0, 500.0]], dtype=np.float64)
    km = KMeans(n_clusters=3, init=bad_init, n_init=1, max_iter=50, random_state=123).fit(
        X, feature_names=["a", "b"], metadata={"case": "empty_reseed"}
    )
    assert km.reseeded_empty_clusters_ >= 1
    assert np.all(np.isfinite(km.cluster_centers_))
    assert len(np.unique(km.labels_)) == 3

    # Tiny dataset where n_samples == n_clusters
    tiny = KMeans(n_clusters=3, init="k-means++", n_init=2, random_state=42).fit(X[:3])
    assert np.all(np.isfinite(tiny.cluster_centers_))

    # Deterministic seeds
    km_a = KMeans(n_clusters=2, init="k-means++", n_init=3, random_state=99).fit(X)
    km_b = KMeans(n_clusters=2, init="k-means++", n_init=3, random_state=99).fit(X)
    np.testing.assert_array_equal(km_a.labels_, km_b.labels_)
    np.testing.assert_allclose(km_a.cluster_centers_, km_b.cluster_centers_)

    # Serialization round-trip
    out = tmp_path / "kmeans.json"
    km.save(out)
    reloaded = KMeans.load(out)
    np.testing.assert_allclose(reloaded.cluster_centers_, km.cluster_centers_)
    np.testing.assert_array_equal(reloaded.predict(X), km.predict(X))
    np.testing.assert_allclose(reloaded.transform(X), km.transform(X))
    assert reloaded.metadata_["case"] == "empty_reseed"


def test_kmeans_max_iter_consistency_and_multi_init_selection() -> None:
    X, _ = make_blobs(n_samples=160, centers=4, n_features=5, cluster_std=2.0, random_state=21)
    km = KMeans(n_clusters=4, init="random", n_init=1, max_iter=1, tol=1e-12, random_state=7).fit(X)
    assert km.n_iter_ == 1
    assert km.converged_ is False
    np.testing.assert_array_equal(km.labels_, km.predict(X))
    expected_inertia = float(np.sum((X - km.cluster_centers_[km.labels_]) ** 2))
    assert km.inertia_ == pytest.approx(expected_inertia, rel=1e-12)
    assert km.inertia_ == pytest.approx(
        within_cluster_sum_of_squares(X, km.labels_, centroids=km.cluster_centers_),
        rel=1e-12,
    )

    # Multi-initialization with max_iter=1 must compare final recalculated inertias
    km_multi = KMeans(n_clusters=4, init="random", n_init=5, max_iter=1, tol=1e-12, random_state=7).fit(X)
    assert km_multi.converged_ is False
    np.testing.assert_array_equal(km_multi.labels_, km_multi.predict(X))
    assert km_multi.inertia_ == pytest.approx(
        float(np.sum((X - km_multi.cluster_centers_[km_multi.labels_]) ** 2)),
        rel=1e-12,
    )
    assert km_multi.inertia_ <= km.inertia_ + 1e-12


def test_dbscan_core_border_noise_non_spherical_and_sklearn_parity() -> None:
    # Hand-crafted core/border/noise test
    X_geom = np.array(
        [
            [0.0, 0.0],
            [0.3, 0.0],
            [0.0, 0.3],
            [0.3, 0.3],  # dense core
            [1.0, 0.3],  # border point within eps=0.75 of [0.3, 0.3], only 2 neighbors
            [5.0, 5.0],  # noise
        ],
        dtype=np.float64,
    )
    db_geom = DBSCAN(eps=0.75, min_samples=3).fit(X_geom)
    assert set(db_geom.core_sample_indices_.tolist()) == {0, 1, 2, 3}
    assert db_geom.labels_[4] == db_geom.labels_[3]
    assert db_geom.labels_[5] == -1
    assert db_geom.noise_count_ == 1
    assert db_geom.n_clusters_ == 1

    # Out-of-sample nearest-core heuristic
    new_pts = np.array([[0.1, 0.1], [8.0, 8.0]], dtype=np.float64)
    assigned = db_geom.assign_to_core_neighbors(new_pts)
    assert assigned[0] == db_geom.labels_[0]
    assert assigned[1] == -1

    # Non-spherical density connectivity (two moons)
    X_moons, y_moons = make_moons(n_samples=200, noise=0.05, random_state=42)
    ours_m = DBSCAN(eps=0.2, min_samples=5).fit(X_moons)
    sk_m = SklearnDBSCAN(eps=0.2, min_samples=5).fit(X_moons)
    assert ours_m.n_clusters_ == 2
    assert adjusted_rand_index(y_moons, ours_m.labels_) > 0.99
    assert adjusted_rand_index(ours_m.labels_, sk_m.labels_) == pytest.approx(1.0)
    np.testing.assert_array_equal(ours_m.labels_ == -1, sk_m.labels_ == -1)

    # All-noise case
    db_noise = DBSCAN(eps=0.01, min_samples=10).fit(X_geom)
    assert db_noise.n_clusters_ == 0
    assert np.all(db_noise.labels_ == -1)
    assert db_noise.noise_fraction_ == pytest.approx(1.0)

    # k-distance helper check
    kd = compute_k_distances(X_geom, k=2)
    assert kd.shape == (len(X_geom),)
    assert np.all(np.diff(kd) >= -1e-12)


def test_agglomerative_clustering_linkages_and_scipy_sklearn_parity() -> None:
    X, _ = make_blobs(n_samples=48, centers=3, n_features=4, cluster_std=0.8, random_state=11)

    for link in ("single", "complete", "average", "ward"):
        ours = AgglomerativeClustering(n_clusters=3, linkage=link, max_samples=200).fit(X)
        Z_scipy = scipy_linkage(X, method=link)
        np.testing.assert_allclose(ours.distances_, Z_scipy[:, 2], atol=1e-10)

        sk = SklearnAgglomerative(n_clusters=3, linkage=link).fit(X)
        assert adjusted_rand_index(ours.labels_, sk.labels_) == pytest.approx(1.0)

        # extract_partition without refitting
        lbl_4 = ours.extract_partition(4)
        sk_4 = SklearnAgglomerative(n_clusters=4, linkage=link).fit(X)
        assert adjusted_rand_index(lbl_4, sk_4.labels_) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="max_samples"):
        AgglomerativeClustering(n_clusters=2, max_samples=10).fit(X)


def test_clustering_metrics_parity_and_edge_cases() -> None:
    X, y = make_blobs(n_samples=120, centers=4, n_features=5, cluster_std=0.9, random_state=5)
    km = KMeans(n_clusters=4, n_init=3, random_state=5).fit(X)

    ev = evaluate_clustering(X, km.labels_, centroids=km.cluster_centers_)
    assert ev["silhouette"] == pytest.approx(float(sk_silhouette(X, km.labels_)), abs=1e-10)
    assert ev["davies_bouldin"] == pytest.approx(float(sk_davies_bouldin(X, km.labels_)), abs=1e-10)
    assert ev["calinski_harabasz"] == pytest.approx(float(sk_calinski_harabasz(X, km.labels_)), rel=1e-10)
    assert adjusted_rand_index(y, y) == pytest.approx(1.0)
    assert normalized_mutual_info(y, y) == pytest.approx(1.0)

    # Edge cases: single cluster, all noise, singleton clusters, zero scatter
    single_lbl = np.zeros(len(X), dtype=np.int64)
    assert np.isnan(silhouette_score(X, single_lbl))
    assert np.isnan(davies_bouldin_score(X, single_lbl))
    assert np.isnan(calinski_harabasz_score(X, single_lbl))

    all_noise = np.full(len(X), -1, dtype=np.int64)
    assert np.isnan(within_cluster_sum_of_squares(X, all_noise))
    assert np.isnan(silhouette_score(X, all_noise))

    singleton_lbl = np.arange(len(X), dtype=np.int64)
    assert np.isnan(calinski_harabasz_score(X, singleton_lbl))

    coincident = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    co_lbl = np.array([0, 0, 1, 1], dtype=np.int64)
    assert davies_bouldin_score(coincident, co_lbl) == pytest.approx(0.0)
