from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA as SklearnPCA

from earthcast.experiments import load_feature_manifest
from earthcast.models.pca import NumPyPCA, covariance_eigendecomposition_pca
from earthcast.unsupervised_experiments import (
    _compute_regime_transitions,
    classify_regime_transitions,
    run_unsupervised_experiments,
)
from earthcast.unsupervised_visualization import TASK06_FIGURE_FILES

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURE_MANIFEST = REPO_ROOT / "reports" / "features" / "feature-manifest.json"


def _subspace_residual(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(A.T @ A - B.T @ B, ord="fro"))


def test_numpy_pca_orthogonality_covariance_parity_and_sklearn_equivalence(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    Z_latent = rng.normal(size=(160, 3))
    mixing = rng.normal(size=(3, 8))
    X = Z_latent @ mixing + 0.05 * rng.normal(size=(160, 8)) + 3.0
    # Add one constant feature and one exact collinear duplicate to test rank deficiency
    X_aug = np.column_stack([X, np.full(160, 7.5), X[:, 0] * 2.0 - 1.0])

    pca_full = NumPyPCA(n_components=None).fit(
        X_aug, feature_names=[f"f{i}" for i in range(10)], metadata={"case": "pca_test"}
    )
    assert pca_full.mean_.shape == (10,)
    np.testing.assert_allclose(pca_full.mean_, X_aug.mean(axis=0), atol=1e-12)

    # Components orthonormal: C @ C.T = I
    C = pca_full.components_
    np.testing.assert_allclose(C @ C.T, np.eye(10), atol=1e-11)
    assert np.all(np.diff(pca_full.explained_variance_) <= 1e-12)
    assert np.all(np.isfinite(pca_full.explained_variance_ratio_))
    assert float(pca_full.cumulative_explained_variance_ratio_[-1]) == pytest.approx(1.0, abs=1e-12)

    # n - 1 sample covariance eigenvalues parity
    cov_eig = covariance_eigendecomposition_pca(X_aug, n_components=5)
    np.testing.assert_allclose(cov_eig["explained_variance"], pca_full.explained_variance_[:5], atol=1e-10)
    assert _subspace_residual(cov_eig["components"][:4], C[:4]) < 1e-9

    # sklearn parity on top 5 non-degenerate components
    sk_pca = SklearnPCA(n_components=5).fit(X_aug)
    ours_5 = NumPyPCA(n_components=5).fit(X_aug)
    np.testing.assert_allclose(ours_5.explained_variance_ratio_, sk_pca.explained_variance_ratio_, atol=1e-10)
    assert _subspace_residual(ours_5.components_, sk_pca.components_) < 1e-9

    X_test = X_aug[:20] + 0.2
    mean_before = ours_5.mean_.copy()
    comp_before = ours_5.components_.copy()
    Z_test = ours_5.transform(X_test)
    # Out-of-sample transform does not mutate fitted parameters
    np.testing.assert_array_equal(ours_5.mean_, mean_before)
    np.testing.assert_array_equal(ours_5.components_, comp_before)

    sk_mse = float(np.mean((X_test - sk_pca.inverse_transform(sk_pca.transform(X_test))) ** 2))
    assert ours_5.reconstruction_mse(X_test) == pytest.approx(sk_mse, abs=1e-10)
    assert pca_full.reconstruction_mse(X_test) == pytest.approx(0.0, abs=1e-10)

    # Float threshold selection
    pca_90 = NumPyPCA(n_components=0.90).fit(X_aug)
    expected_k = int(np.searchsorted(pca_full.cumulative_explained_variance_ratio_, 0.90) + 1)
    assert pca_90.n_components_ == expected_k
    assert float(pca_90.cumulative_explained_variance_ratio_[-1]) >= 0.90

    # Serialization round-trip
    out = tmp_path / "pca.json"
    ours_5.save(out)
    reloaded = NumPyPCA.load(out)
    np.testing.assert_allclose(reloaded.transform(X_test), Z_test, atol=1e-12)
    np.testing.assert_allclose(reloaded.inverse_transform(Z_test), ours_5.inverse_transform(Z_test), atol=1e-12)


def test_regime_transitions_respect_timestamp_gaps() -> None:
    origins = pd.DatetimeIndex(
        [
            "2022-01-01T00:00:00Z",
            "2022-01-01T01:00:00Z",
            "2022-01-01T02:00:00Z",
            # 3-hour gap here -> transition (2->3) must be excluded
            "2022-01-01T05:00:00Z",
            "2022-01-01T06:00:00Z",
        ]
    )
    labels = np.array([0, 0, 1, 2, 2], dtype=np.int64)
    df, mat, meta = _compute_regime_transitions(origins, labels, k=3)
    assert meta["adjacent_1h_pairs"] == 3
    assert meta["skipped_gap_boundaries"] == 1
    assert mat[1, 2] == pytest.approx(0.0)
    assert int(df["count"].sum()) == 3

    trans_m, pers_m, unk_m = classify_regime_transitions(origins, labels)
    np.testing.assert_array_equal(trans_m, np.array([False, False, True, False, False]))
    np.testing.assert_array_equal(pers_m, np.array([False, True, False, False, True]))
    np.testing.assert_array_equal(unk_m, np.array([True, False, False, True, False]))


def _make_synthetic_frames(
    feature_cols: list[str],
    origins: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(origins)
    hours = origins.hour.to_numpy(dtype=np.float64)
    doy = origins.dayofyear.to_numpy(dtype=np.float64)

    latent = rng.normal(size=(n, 5))
    temp_base = 18.0 + 7.0 * np.sin(2.0 * np.pi * doy / 365.0) + 4.0 * np.sin(2.0 * np.pi * hours / 24.0) + latent[:, 0]
    rh_base = np.clip(62.0 - 1.5 * latent[:, 0] + 12.0 * latent[:, 1], 15.0, 99.0)
    cloud_base = np.clip(35.0 + 25.0 * latent[:, 1] + 10.0 * rng.normal(size=n), 0.0, 100.0)
    precip_base = np.where((latent[:, 1] > 0.6) & (cloud_base > 40.0), np.abs(latent[:, 2]) * 1.2 + 0.2, 0.0)

    data: dict[str, np.ndarray] = {}
    for j, col in enumerate(feature_cols):
        if col == "temperature_2m":
            data[col] = temp_base
        elif col == "relative_humidity_2m":
            data[col] = rh_base
        elif col == "dew_point_2m":
            data[col] = temp_base - (100.0 - rh_base) / 5.0
        elif col == "surface_pressure":
            data[col] = 1010.0 + 3.0 * latent[:, 2] + 0.1 * rng.normal(size=n)
        elif col == "pressure_msl":
            data[col] = 1015.0 + 3.0 * latent[:, 2] + 0.1 * rng.normal(size=n)
        elif col == "precipitation":
            data[col] = precip_base
        elif col == "wind_speed_10m":
            data[col] = np.clip(8.0 + 3.0 * np.abs(latent[:, 3]), 0.2, 30.0)
        elif col == "wind_direction_sin":
            data[col] = np.sin(latent[:, 3])
        elif col == "wind_direction_cos":
            data[col] = np.cos(latent[:, 3])
        elif col == "cloud_cover":
            data[col] = cloud_base
        elif col == "shortwave_radiation":
            data[col] = np.maximum(0.0, 600.0 * np.sin(np.pi * np.clip(hours - 6.0, 0.0, 12.0) / 12.0))
        elif col in {"hour_of_day"}:
            data[col] = hours
        elif col in {"month"}:
            data[col] = origins.month.to_numpy(dtype=np.float64)
        elif col in {"day_of_week"}:
            data[col] = origins.dayofweek.to_numpy(dtype=np.float64)
        elif col in {"day_of_year"}:
            data[col] = doy
        elif col == "season_winter":
            data[col] = origins.month.isin([12, 1, 2]).astype(np.float64)
        elif col == "season_spring":
            data[col] = origins.month.isin([3, 4, 5]).astype(np.float64)
        elif col == "season_summer":
            data[col] = origins.month.isin([6, 7, 8]).astype(np.float64)
        elif col == "season_autumn":
            data[col] = origins.month.isin([9, 10, 11]).astype(np.float64)
        else:
            w = (j % 5) + 1
            data[col] = (0.5 * temp_base if "temp" in col else 0.0) + latent[:, j % 5] * (0.3 * w) + 0.1 * rng.normal(size=n)

    reg_df = pd.DataFrame(data)
    reg_df.insert(0, "forecast_origin", origins)
    reg_df.insert(1, "target_timestamp", origins + pd.Timedelta(hours=24))
    reg_df.insert(2, "horizon_hours", np.full(n, 24, dtype=np.int64))
    reg_df["target_temperature_24h"] = temp_base + 0.8 * latent[:, 0] - 0.4 * latent[:, 1] + 0.2 * rng.normal(size=n)

    cls_df = pd.DataFrame(data)
    cls_df.insert(0, "forecast_origin", origins)
    cls_df.insert(1, "target_timestamp", origins + pd.Timedelta(hours=24))
    cls_df.insert(2, "horizon_hours", np.full(n, 24, dtype=np.int64))
    p_sum = np.where((latent[:, 1] + 0.2 * rng.normal(size=n)) > 0.35, np.abs(latent[:, 1]) * 3.0 + 1.5, 0.02)
    cls_df["target_precipitation_sum_24h"] = p_sum
    cls_df["target_rain_24h"] = (p_sum >= 1.0).astype(np.int64)
    return reg_df, cls_df


def test_unsupervised_pipeline_quick_and_holdout_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = load_feature_manifest(FEATURE_MANIFEST)
    feature_cols = [item["feature_name"] for item in manifest["features"]]
    rng = np.random.default_rng(1234)

    # 240 training hours across 2022 with an explicit 3-hour gap
    tr_part1 = pd.date_range("2022-01-01T00:00:00Z", periods=120, freq="1h", tz="UTC")
    tr_part2 = pd.date_range("2022-06-15T03:00:00Z", periods=120, freq="1h", tz="UTC")
    tr_origins = tr_part1.append(tr_part2)

    # Dev (2023) + boundary row + Eval (2024 summer)
    va_2023 = pd.date_range("2023-06-01T00:00:00Z", periods=160, freq="1h", tz="UTC")
    va_bound = pd.DatetimeIndex(["2023-12-31T12:00:00Z"])
    va_2024 = pd.date_range("2024-06-01T00:00:00Z", periods=160, freq="1h", tz="UTC")
    va_origins = va_2023.append(va_bound).append(va_2024)

    reg_tr_df, cls_tr_df = _make_synthetic_frames(feature_cols, tr_origins, rng)
    reg_va_df, cls_va_df = _make_synthetic_frames(feature_cols, va_origins, rng)

    reg_tr_path = tmp_path / "reg_train.parquet"
    reg_va_path = tmp_path / "reg_val.parquet"
    cls_tr_path = tmp_path / "cls_train.parquet"
    cls_va_path = tmp_path / "cls_val.parquet"
    reg_tr_df.to_parquet(reg_tr_path, index=False)
    reg_va_df.to_parquet(reg_va_path, index=False)
    cls_tr_df.to_parquet(cls_tr_path, index=False)
    cls_va_df.to_parquet(cls_va_path, index=False)

    # Verify holdout path rejection BEFORE any pd.read_parquet call
    forbidden_test = tmp_path / "test_24h.parquet"
    forbidden_test.write_bytes(b"do_not_open")
    read_calls = 0
    orig_read_parquet = pd.read_parquet

    def _counting_read_parquet(*args, **kwargs):
        nonlocal read_calls
        read_calls += 1
        return orig_read_parquet(*args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", _counting_read_parquet)

    with pytest.raises(ValueError, match="Held-out"):
        run_unsupervised_experiments(
            reg_train_path=reg_tr_path,
            reg_val_path=forbidden_test,
            reg_split_manifest_path=tmp_path / "missing_reg_manifest.json",
            cls_train_path=cls_tr_path,
            cls_val_path=cls_va_path,
            cls_split_manifest_path=tmp_path / "missing_cls_manifest.json",
            feature_manifest_path=FEATURE_MANIFEST,
            reports_dir=tmp_path / "blocked_reports",
            artifacts_dir=tmp_path / "blocked_artifacts",
            quick=True,
            require_canonical_paths=False,
        )
    assert read_calls == 0

    with pytest.raises(ValueError, match="holdout"):
        run_unsupervised_experiments(
            reg_train_path=reg_tr_path,
            reg_val_path=reg_va_path,
            reg_split_manifest_path=tmp_path / "missing_reg_manifest.json",
            cls_train_path=cls_tr_path,
            cls_val_path=forbidden_test,
            cls_split_manifest_path=tmp_path / "missing_cls_manifest.json",
            feature_manifest_path=FEATURE_MANIFEST,
            reports_dir=tmp_path / "blocked_reports2",
            artifacts_dir=tmp_path / "blocked_artifacts2",
            quick=True,
            require_canonical_paths=False,
        )
    assert read_calls == 0

    # End-to-end quick pipeline run
    monkeypatch.undo()
    reports_dir = tmp_path / "reports_task06"
    artifacts_dir = tmp_path / "artifacts_task06"
    res = run_unsupervised_experiments(
        reg_train_path=reg_tr_path,
        reg_val_path=reg_va_path,
        reg_split_manifest_path=tmp_path / "missing_reg_manifest.json",
        cls_train_path=cls_tr_path,
        cls_val_path=cls_va_path,
        cls_split_manifest_path=tmp_path / "missing_cls_manifest.json",
        feature_manifest_path=FEATURE_MANIFEST,
        reports_dir=reports_dir,
        artifacts_dir=artifacts_dir,
        quick=True,
        require_canonical_paths=False,
        seed=42,
    )

    assert res["figure_count"] == len(TASK06_FIGURE_FILES) == 22
    for fig_name in TASK06_FIGURE_FILES:
        fig_path = reports_dir / "figures" / fig_name
        assert fig_path.exists() and fig_path.stat().st_size > 0

    expected_reports = [
        "summary.md",
        "experiment-config.json",
        "feature-groups.json",
        "kmeans-results.csv",
        "dbscan-results.csv",
        "hierarchical-results.csv",
        "cluster-stability.json",
        "weather-regime-profiles.csv",
        "weather-regime-transitions.csv",
        "pca-results.csv",
        "pca-loadings.csv",
        "pca-regression-results.csv",
        "pca-classification-results.csv",
        "cluster-augmentation-results.csv",
        "regime-error-analysis.json",
        "reference-comparison.json",
        "clustering-leaderboard.csv",
    ]
    for fname in expected_reports:
        fpath = reports_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 0
        if fname.endswith(".json"):
            # Ensure strict JSON without NaN or Infinity literals
            json.loads(fpath.read_text(encoding="utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

    exp_cfg = json.loads((reports_dir / "experiment-config.json").read_text(encoding="utf-8"))
    assert exp_cfg["computational_budget"]["transition_accounting"]["skipped_gap_boundaries"] >= 1
    assert exp_cfg["serialization_verification"]["kmeans_transform_max_abs_diff"] < 1e-12
    assert exp_cfg["serialization_verification"]["pca_transform_max_abs_diff"] < 1e-12
    assert (artifacts_dir / "kmeans_weather_regimes.json").exists()
    assert (artifacts_dir / "pca_u3_full.json").exists()
    reg_err = json.loads((reports_dir / "regime-error-analysis.json").read_text(encoding="utf-8"))
    trans_block = reg_err["regime_transition_vs_persistent_2024"]
    assert trans_block["unknown_previous_hours_count"] == 1
    assert (
        trans_block["transition_hours_count"]
        + trans_block["persistent_hours_count"]
        + trans_block["unknown_previous_hours_count"]
    ) == 160
