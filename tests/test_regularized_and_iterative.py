from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Lasso as SklearnLasso
from sklearn.linear_model import Ridge as SklearnRidge

from earthcast.features import FeatureConfig, build_feature_manifest
from earthcast.models import (
    IterativeLinearRegression,
    LassoRegression,
    NumPyLinearRegression,
    RidgeRegression,
    compute_gradient_lipschitz_constant,
)
from earthcast.optimization import Adam, GradientDescent
from earthcast.optimization_experiments import run_optimization_experiments
from earthcast.preparation import SplitBoundary, prepare_datasets
from tests.weather_fixtures import weather_frame


def test_iterative_regression_converges_and_detects_divergence(tmp_path) -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(300, 3))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2] + 4.0

    ols = NumPyLinearRegression().fit(X, y)
    L = compute_gradient_lipschitz_constant(X)

    it = IterativeLinearRegression(
        optimizer=GradientDescent(learning_rate=1.0 / L),
        batch_size=None,
        max_epochs=400,
        tol=1e-10,
    ).fit(X, y)
    assert it.converged_
    assert not it.diverged_
    assert it.coef_ == pytest.approx(ols.coef_, abs=1e-6)
    assert it.intercept_ == pytest.approx(ols.intercept_, abs=1e-6)

    # Save / load consistency
    loaded = IterativeLinearRegression.load(it.save(tmp_path / "iter.json"))
    assert np.allclose(loaded.predict(X), it.predict(X))

    # Controlled divergence above 2 / L
    div = IterativeLinearRegression(
        optimizer=GradientDescent(learning_rate=3.0 / L),
        batch_size=None,
        max_epochs=100,
    ).fit(X, y)
    assert div.diverged_
    assert not div.converged_
    with pytest.raises(RuntimeError, match="diverged"):
        div.predict(X)


def test_iterative_regression_handles_constant_and_rank_deficient_features() -> None:
    rng = np.random.default_rng(22)
    x0 = rng.normal(size=120)
    x1 = 2.0 * x0  # rank-deficient collinear column
    x_const = np.full(120, 7.0)
    X = np.column_stack([x0, x1, x_const])
    y = 3.0 * x0 + 5.0

    it = IterativeLinearRegression(
        optimizer=Adam(learning_rate=0.05),
        batch_size=32,
        max_epochs=150,
        seed=42,
    ).fit(X, y)
    assert not it.diverged_
    assert np.allclose(it.predict(X), y, atol=1e-2)


def test_ridge_matches_sklearn_with_exact_alpha_scaling(tmp_path) -> None:
    rng = np.random.default_rng(33)
    X = rng.normal(size=(150, 5))
    X[:, 4] = X[:, 0] + X[:, 1]  # rank-deficient
    X = np.column_stack([X, np.full(150, 3.0)])  # constant column
    y = 1.5 * X[:, 0] - 2.0 * X[:, 2] + 10.0 + rng.normal(scale=0.2, size=150)

    lam = 0.05
    ridge = RidgeRegression(alpha=lam, solver="analytical").fit(X, y)
    sk = SklearnRidge(alpha=len(y) * lam, solver="svd").fit(X, y)
    assert ridge.coef_ == pytest.approx(sk.coef_, abs=1e-11)
    assert ridge.intercept_ == pytest.approx(float(sk.intercept_), abs=1e-11)
    assert ridge.predict(X) == pytest.approx(sk.predict(X), abs=1e-11)
    assert ridge.coef_[-1] == pytest.approx(0.0, abs=1e-12)

    loaded = RidgeRegression.load(ridge.save(tmp_path / "ridge.json"))
    assert np.array_equal(loaded.predict(X), ridge.predict(X))


def test_lasso_matches_sklearn_and_recovers_sparsity(tmp_path) -> None:
    rng = np.random.default_rng(44)
    X = rng.normal(size=(200, 6))
    X[:, 5] = 4.0  # constant feature
    y = 3.0 * X[:, 0] - 2.0 * X[:, 3] + 8.0 + rng.normal(scale=0.1, size=200)

    lam = 0.2
    lasso = LassoRegression(alpha=lam, max_iter=3000, tol=1e-8).fit(X, y)
    sk = SklearnLasso(alpha=lam, max_iter=10000, tol=1e-8).fit(X, y)

    assert lasso.converged_
    assert lasso.coef_[5] == 0.0
    assert np.sum(lasso.coef_ != 0.0) <= 3
    assert lasso.predict(X) == pytest.approx(sk.predict(X), abs=1e-4)
    sk_obj = 0.5 * np.mean((sk.predict(X) - y) ** 2) + lam * np.sum(np.abs(sk.coef_))
    assert lasso.objective_value(X, y) == pytest.approx(sk_obj, abs=1e-6)

    loaded = LassoRegression.load(lasso.save(tmp_path / "lasso.json"))
    assert np.array_equal(loaded.predict(X), lasso.predict(X))


def test_task04_pipeline_quick_mode_and_holdout_guard(tmp_path, monkeypatch) -> None:
    source = weather_frame(35 * 24)
    splits = (
        SplitBoundary("train", "2020-01-01T00:00:00Z", "2020-01-24T00:00:00Z"),
        SplitBoundary("validation", "2020-01-24T00:00:00Z", "2020-02-05T00:00:00Z"),
    )
    partitions, _, _ = prepare_datasets(source, config=FeatureConfig(horizon_hours=24), splits=splits)
    train_path = tmp_path / "train_24h.parquet"
    val_path = tmp_path / "validation_24h.parquet"
    manifest_path = tmp_path / "feature-manifest.json"
    partitions["train"].to_parquet(train_path, index=False)
    partitions["validation"].to_parquet(val_path, index=False)
    manifest_path.write_text(json.dumps(build_feature_manifest(FeatureConfig(horizon_hours=24))), encoding="utf-8")

    out_dir = tmp_path / "t4_out"
    art_dir = tmp_path / "t4_art"
    res = run_optimization_experiments(
        train_path=train_path,
        val_path=val_path,
        manifest_path=manifest_path,
        output_dir=out_dir,
        artifacts_dir=art_dir,
        quick=True,
        generate_figures=False,
    )
    assert res["gradient_checks"]["all_passed"] is True
    for fname in (
        "summary.md",
        "leaderboard.csv",
        "metrics.json",
        "experiment-config.json",
        "optimizer-comparison.csv",
        "learning-rate-results.csv",
        "batch-size-results.csv",
        "regularization-results.csv",
        "gradient-check-results.json",
        "convergence-diagnostics.json",
    ):
        assert (out_dir / fname).exists()

    # Holdout path must be rejected before pd.read_parquet
    fake_test = tmp_path / "test_24h.parquet"
    fake_test.write_bytes(val_path.read_bytes())
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: (_ for _ in ()).throw(AssertionError("read called")))
    with pytest.raises(ValueError, match="Held-out test dataset"):
        run_optimization_experiments(
            train_path=train_path,
            val_path=fake_test,
            manifest_path=manifest_path,
            output_dir=tmp_path / "bad_out",
            artifacts_dir=tmp_path / "bad_art",
            quick=True,
            generate_figures=False,
        )
