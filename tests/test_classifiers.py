from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.naive_bayes import GaussianNB as SklearnGaussianNB
from sklearn.neighbors import KNeighborsClassifier as SklearnKNN

from earthcast.classification_data import (
    ClassificationTargetConfig,
    prepare_classification_datasets,
)
from earthcast.classification_experiments import run_classification_experiments
from earthcast.features import FeatureConfig, build_feature_manifest
from earthcast.models import (
    CalendarProbabilityBaseline,
    GaussianNaiveBayes,
    HistoricalPrevalenceBaseline,
    KNNClassifier,
    LinearSVM,
    LogisticRegression,
    MajorityClassBaseline,
    PrecipitationPersistenceBaseline,
    compute_hinge_objective_and_subgrads,
    compute_logistic_objective_and_grads,
    compute_sample_weights,
    stable_sigmoid,
)
from earthcast.optimization.adam import Adam
from earthcast.optimization.base import finite_difference_gradient_check
from earthcast.preparation import SplitBoundary
from earthcast.preprocessing import NotFittedError, Standardizer


def test_classification_baselines() -> None:
    X = np.array([[0.2], [2.5], [0.0], [1.0]], dtype=np.float64)
    y = np.array([0, 1, 0, 0], dtype=np.int64)

    maj = MajorityClassBaseline().fit(X, y)
    assert maj.majority_class_ == 0
    np.testing.assert_array_equal(maj.predict(X), np.zeros(4, dtype=np.int64))

    prev = HistoricalPrevalenceBaseline(threshold=0.20).fit(X, y)
    np.testing.assert_allclose(prev.predict_proba(X), 0.25)
    np.testing.assert_array_equal(prev.predict(X), np.ones(4, dtype=np.int64))

    pers = PrecipitationPersistenceBaseline(rain_threshold_mm=1.0, feature_index=0).fit(X, y)
    np.testing.assert_array_equal(pers.predict(X), np.array([0, 1, 0, 1]))

    df_cal = pd.DataFrame(
        {
            "forecast_origin": pd.to_datetime(
                [
                    "2020-01-01T00:00:00Z",
                    "2020-01-01T00:00:00Z",
                    "2020-07-01T12:00:00Z",
                ],
                utc=True,
            )
        }
    )
    cal = CalendarProbabilityBaseline(smoothing=1.0).fit(df_cal, np.array([1, 1, 0]))
    probs = cal.predict_proba(df_cal)
    assert probs[0] > probs[2]

    with pytest.raises(NotFittedError):
        MajorityClassBaseline().predict(X)


def test_logistic_regression_gradient_check_sklearn_equivalence_and_serialization(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    n_samples, n_features = 200, 6
    X = rng.normal(size=(n_samples, n_features))
    true_w = np.array([1.2, -0.9, 0.4, 0.0, -0.5, 0.7])
    logits = X @ true_w - 0.8
    y = (logits + rng.normal(0.0, 0.4, size=n_samples) > 0.0).astype(np.int64)

    assert stable_sigmoid(1000.0) == pytest.approx(1.0)
    assert stable_sigmoid(-1000.0) == pytest.approx(0.0)

    # Gradient checks (unweighted & balanced)
    w0 = rng.normal(0.0, 0.1, size=n_features)
    b0 = np.array([0.05], dtype=np.float64)
    for cw in (None, "balanced"):
        sw = compute_sample_weights(y, cw)
        if cw == "balanced":
            assert float(np.mean(sw)) == pytest.approx(1.0, abs=1e-12)
        _, gw, gb = compute_logistic_objective_and_grads(X, y, w0, float(b0[0]), l2_lambda=0.05, sample_weights=sw)
        chk = finite_difference_gradient_check(
            lambda p, _sw=sw: compute_logistic_objective_and_grads(
                X, y, p[0], float(p[1][0]), l2_lambda=0.05, sample_weights=_sw
            )[0],
            [w0, b0],
            [gw, np.array([gb], dtype=np.float64)],
            epsilon=1e-6,
        )
        assert chk["max_rel_error"] < 1e-7

    # Compare converged LogisticRegression against sklearn with exact C_sklearn = 1 / (n * lambda)
    sc = Standardizer().fit(X)
    X_std = sc.transform(X)
    lam = 1e-2
    c_sk = 1.0 / (n_samples * lam)

    for cw in (None, "balanced"):
        lr = LogisticRegression(
            l2_lambda=lam,
            optimizer=Adam(learning_rate=0.05),
            batch_size=n_samples,
            max_epochs=600,
            tol=1e-10,
            class_weight=cw,
            shuffle=False,
        ).fit(X_std, y)
        sk_lr = SklearnLogisticRegression(C=c_sk, class_weight=cw, max_iter=2000, tol=1e-10).fit(
            X_std, y
        )
        np.testing.assert_allclose(lr.coef_, sk_lr.coef_.ravel(), atol=5e-3)
        np.testing.assert_allclose(lr.predict_proba(X_std), sk_lr.predict_proba(X_std)[:, 1], atol=1e-3)

    # JSON round-trip
    out_json = tmp_path / "logreg.json"
    lr.save(out_json)
    reloaded = LogisticRegression.load(out_json)
    np.testing.assert_allclose(reloaded.predict_proba(X_std), lr.predict_proba(X_std), atol=1e-12)


def test_knn_classifier_distances_zero_distance_and_sklearn_parity() -> None:
    rng = np.random.default_rng(11)
    X_tr = rng.normal(size=(120, 5))
    y_tr = (X_tr[:, 0] + 0.5 * X_tr[:, 1] > 0.2).astype(np.int64)
    X_te = rng.normal(size=(40, 5))

    for metric in ("euclidean", "manhattan"):
        for weights in ("uniform", "distance"):
            knn = KNNClassifier(
                n_neighbors=5, metric=metric, weights=weights, chunk_size=13, train_chunk_size=37
            ).fit(X_tr, y_tr)
            sk_knn = SklearnKNN(n_neighbors=5, metric=metric, weights=weights).fit(X_tr, y_tr)
            np.testing.assert_allclose(knn.predict_proba(X_te), sk_knn.predict_proba(X_te)[:, 1], atol=1e-12)

    # Zero-distance exact match test
    X_exact = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
    y_exact = np.array([1, 0, 0], dtype=np.int64)
    knn_d = KNNClassifier(n_neighbors=3, weights="distance").fit(X_exact, y_exact)
    assert knn_d.predict_proba(np.array([[0.0, 0.0]]))[0] == pytest.approx(1.0)


def test_gaussian_nb_constant_feature_and_sklearn_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    X = rng.normal(size=(150, 4))
    X[:, 2] = 5.0  # Constant feature must not fail
    y = (X[:, 0] - 0.7 * X[:, 1] > 0.3).astype(np.int64)

    gnb = GaussianNaiveBayes(var_smoothing=1e-9).fit(X, y)
    sk_gnb = SklearnGaussianNB(var_smoothing=1e-9).fit(X, y)
    np.testing.assert_allclose(gnb.predict_proba(X), sk_gnb.predict_proba(X)[:, 1], atol=1e-11)

    gnb_path = tmp_path / "gnb.json"
    gnb.save(gnb_path)
    reloaded = GaussianNaiveBayes.load(gnb_path)
    np.testing.assert_allclose(reloaded.predict_proba(X), gnb.predict_proba(X), atol=1e-12)


def test_linear_svm_hinge_subgrad_and_separable_margin(tmp_path: Path) -> None:
    rng = np.random.default_rng(23)
    X = rng.normal(size=(80, 4))
    y = (X[:, 0] > 0.0).astype(np.int64)
    # Remove points too close to boundary so data is cleanly separable
    keep = np.abs(X[:, 0]) > 0.4
    X = X[keep]
    y = y[keep]
    y_signed = np.where(y == 1, 1.0, -1.0)

    w0 = np.full(4, 0.03)
    b0 = np.array([0.11], dtype=np.float64)
    margins = y_signed * (X @ w0 + float(b0[0]))
    assert np.min(np.abs(1.0 - margins)) > 1e-3

    _, gw, gb = compute_hinge_objective_and_subgrads(X, y_signed, w0, float(b0[0]), l2_lambda=0.01)
    chk = finite_difference_gradient_check(
        lambda p: compute_hinge_objective_and_subgrads(
            X, y_signed, p[0], float(p[1][0]), l2_lambda=0.01
        )[0],
        [w0, b0],
        [gw, np.array([gb], dtype=np.float64)],
        epsilon=1e-6,
    )
    assert chk["max_rel_error"] < 1e-7

    svm = LinearSVM(
        l2_lambda=1e-3,
        optimizer=Adam(learning_rate=0.05),
        batch_size=len(y),
        max_epochs=250,
        tol=1e-8,
        shuffle=False,
    ).fit(X, y)
    assert float(np.mean(svm.predict(X) == y)) == pytest.approx(1.0)

    svm_path = tmp_path / "svm.json"
    svm.save(svm_path)
    reloaded = LinearSVM.load(svm_path)
    np.testing.assert_allclose(reloaded.decision_function(X), svm.decision_function(X), atol=1e-12)


def test_classification_pipeline_quick_synthetic_end_to_end(tmp_path: Path) -> None:
    # Build synthetic continuous hourly weather spanning 2022-01-01 to 2024-12-31 (no 2025!)
    start = pd.Timestamp("2022-01-01T00:00:00Z")
    end = pd.Timestamp("2025-01-01T00:00:00Z")
    timestamps = pd.date_range(start, end - pd.Timedelta(hours=1), freq="h", tz="UTC")
    n = len(timestamps)
    step = np.arange(n, dtype=np.float64)
    rng = np.random.default_rng(123)

    # Strong realistic signal in humidity + low pressure + cloud cover -> future rain
    seasonal_signal = np.cos(2.0 * np.pi * (timestamps.dayofyear.to_numpy() / 365.25))
    rh = np.clip(62.0 + 18.0 * seasonal_signal + 12.0 * np.sin(step / 19.0) + rng.normal(0, 3, n), 15.0, 99.0)
    pressure = 1013.0 - 4.0 * seasonal_signal - 5.0 * np.sin(step / 19.0) + rng.normal(0, 1.5, n)
    cloud = np.clip(45.0 + 25.0 * seasonal_signal + 25.0 * np.sin(step / 19.0) + rng.normal(0, 5, n), 0.0, 100.0)
    precip = np.where((rh > 78.0) & (cloud > 65.0), 0.35 + rng.exponential(0.4, n), 0.0)

    source = pd.DataFrame(
        {
            "timestamp": timestamps,
            "temperature_2m": 18.0 - 7.0 * seasonal_signal + 4.0 * np.sin(step / 24.0),
            "relative_humidity_2m": rh,
            "dew_point_2m": 10.0 + rng.normal(0, 1.0, n),
            "precipitation": precip,
            "surface_pressure": pressure,
            "pressure_msl": pressure + 3.0,
            "wind_speed_10m": 3.0 + np.abs(np.sin(step / 12.0)),
            "wind_direction_10m": (step * 15.0) % 360.0,
            "cloud_cover": cloud,
            "shortwave_radiation": np.maximum(0.0, 300.0 * np.sin(step / 24.0)),
        }
    )

    splits = (
        SplitBoundary("train", "2022-01-01T00:00:00Z", "2023-01-01T00:00:00Z"),
        SplitBoundary("validation", "2023-01-01T00:00:00Z", "2025-01-01T00:00:00Z"),
    )
    parts, _, split_manifest = prepare_classification_datasets(
        source,
        feature_config=FeatureConfig(horizon_hours=24),
        target_config=ClassificationTargetConfig(horizon_hours=24, rain_threshold_mm=1.0),
        splits=splits,
    )
    train_path = tmp_path / "cls_train.parquet"
    val_path = tmp_path / "cls_val.parquet"
    split_manifest_path = tmp_path / "cls-split-manifest.json"
    feature_manifest_path = tmp_path / "feature-manifest.json"
    parts["train"].to_parquet(train_path, index=False)
    parts["validation"].to_parquet(val_path, index=False)
    split_manifest_path.write_text(json.dumps(split_manifest), encoding="utf-8")
    feature_manifest_path.write_text(
        json.dumps(build_feature_manifest(FeatureConfig(horizon_hours=24))), encoding="utf-8"
    )

    reports_dir = tmp_path / "reports"
    artifacts_dir = tmp_path / "artifacts"
    result = run_classification_experiments(
        train_path=train_path,
        val_path=val_path,
        split_manifest_path=split_manifest_path,
        feature_manifest_path=feature_manifest_path,
        reports_dir=reports_dir,
        artifacts_dir=artifacts_dir,
        quick=True,
        require_canonical_paths=False,
    )

    assert result["figure_count"] == 18
    assert (reports_dir / "summary.md").exists()
    assert (reports_dir / "leaderboard.csv").exists()
    assert (reports_dir / "threshold-analysis.csv").exists()
    assert (reports_dir / "calibration-results.csv").exists()

    # Ensure strict JSON validity (no NaN/Infinity literals)
    for json_name in (
        "metrics.json",
        "experiment-config.json",
        "class-distribution.json",
        "feature-groups.json",
        "reference-comparison.json",
        "gradient-check-results.json",
        "error-analysis.json",
    ):
        text = (reports_dir / json_name).read_text(encoding="utf-8")
        assert "NaN" not in text
        assert "Infinity" not in text
        json.loads(text)

    exp_cfg = json.loads((reports_dir / "experiment-config.json").read_text(encoding="utf-8"))
    assert exp_cfg["serialization_verification"]["logreg_group_d_max_prob_abs_diff"] < 1e-12
    assert exp_cfg["serialization_verification"]["linear_svm_group_d_max_score_abs_diff"] < 1e-12
