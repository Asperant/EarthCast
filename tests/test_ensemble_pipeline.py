from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from earthcast.ensemble_analysis import (
    compute_grouped_permutation_importance,
    compute_permutation_importance,
    extract_walk_forward_fold_indices,
    paired_block_bootstrap,
)
from earthcast.ensemble_experiments import run_ensemble_experiments, verify_selected_model_serialization
from earthcast.ensemble_visualization import TASK07_FIGURE_FILES
from earthcast.experiments import load_feature_manifest
from tests.test_pca_and_unsupervised_pipeline import _make_synthetic_frames

REPO_ROOT = Path(__file__).resolve().parents[1]
FEATURE_MANIFEST = REPO_ROOT / "reports" / "features" / "feature-manifest.json"


def test_walk_forward_fold_boundary_excludes_target_crossing() -> None:
    origins = pd.DatetimeIndex(
        [
            "2018-12-30T12:00:00Z",  # target 2018-12-31T12:00Z -> strictly < 2019 (ALLOWED in train)
            "2018-12-31T12:00:00Z",  # target 2019-01-01T12:00Z -> crosses into 2019 (MUST BE EXCLUDED)
            "2019-01-01T00:00:00Z",  # target 2019-01-02T00:00:00Z -> strictly 2019 (eval)
            "2019-12-31T12:00:00Z",  # target 2020-01-01T12:00:00Z -> crosses out of 2019 (excluded from 2019 eval)
        ]
    )
    targets = origins + pd.Timedelta(hours=24)
    tr_idx, ev_idx = extract_walk_forward_fold_indices(origins, targets, eval_year=2019)
    np.testing.assert_array_equal(tr_idx, np.array([0]))
    np.testing.assert_array_equal(ev_idx, np.array([2]))


def test_permutation_grouped_importance_and_block_bootstrap() -> None:
    rng = np.random.default_rng(7)
    n = 120
    X = rng.normal(size=(n, 4))
    y = 3.0 * X[:, 0] + 0.1 * rng.normal(size=n)
    names = ["temperature_2m", "relative_humidity_2m", "cloud_cover", "month"]

    pred_fn = lambda arr: 3.0 * arr[:, 0]
    perm_row = compute_permutation_importance(pred_fn, X, y, names, task="regression", mode="row", n_repeats=3, seed=42)
    perm_blk = compute_permutation_importance(pred_fn, X, y, names, task="regression", mode="block", block_size=12, n_repeats=3, seed=42)
    assert perm_row.iloc[0]["feature_name"] == "temperature_2m"
    assert perm_blk.iloc[0]["feature_name"] == "temperature_2m"
    assert float(perm_blk.iloc[0]["importance_mean"]) > 1.0

    grp = compute_grouped_permutation_importance(pred_fn, X, y, names, task="regression", mode="block", block_size=12, n_repeats=3, seed=42)
    assert grp.iloc[0]["physical_group"] == "Current temperature"

    # Paired bootstrap compares identical predictions -> exact 0 diff & 0 CI width
    boot_zero = paired_block_bootstrap(y, pred_fn(X), pred_fn(X), metric="rmse", block_length=24, n_replicates=40, seed=42)
    assert boot_zero["point_diff_a_minus_b"] == pytest.approx(0.0)
    assert boot_zero["ci_95_low"] == pytest.approx(0.0)
    assert boot_zero["ci_95_high"] == pytest.approx(0.0)


def test_task07_pipeline_quick_and_holdout_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = load_feature_manifest(FEATURE_MANIFEST)
    feature_cols = [item["feature_name"] for item in manifest["features"]]
    rng = np.random.default_rng(2025)

    # Expanding train 2018-2022 (240 rows) so walk-forward folds 2021 & 2022 have valid data
    tr_2018 = pd.date_range("2018-06-01T00:00:00Z", periods=60, freq="1h", tz="UTC")
    tr_2020 = pd.date_range("2020-06-01T00:00:00Z", periods=60, freq="1h", tz="UTC")
    tr_2021 = pd.date_range("2021-06-01T00:00:00Z", periods=60, freq="1h", tz="UTC")
    tr_2022 = pd.date_range("2022-06-01T00:00:00Z", periods=60, freq="1h", tz="UTC")
    tr_origins = tr_2018.append(tr_2020).append(tr_2021).append(tr_2022)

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

    # Pre-read 2025 holdout guard test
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
        run_ensemble_experiments(
            reg_train_path=reg_tr_path,
            reg_val_path=forbidden_test,
            reg_split_manifest_path=tmp_path / "missing_reg_manifest.json",
            cls_train_path=cls_tr_path,
            cls_val_path=cls_va_path,
            cls_split_manifest_path=tmp_path / "missing_cls_manifest.json",
            feature_manifest_path=FEATURE_MANIFEST,
            reports_dir=tmp_path / "blocked_r",
            artifacts_dir=tmp_path / "blocked_a",
            quick=True,
            require_canonical_paths=False,
        )
    assert read_calls == 0

    with pytest.raises(ValueError, match="holdout"):
        run_ensemble_experiments(
            reg_train_path=reg_tr_path,
            reg_val_path=reg_va_path,
            reg_split_manifest_path=tmp_path / "missing_reg_manifest.json",
            cls_train_path=cls_tr_path,
            cls_val_path=forbidden_test,
            cls_split_manifest_path=tmp_path / "missing_cls_manifest.json",
            feature_manifest_path=FEATURE_MANIFEST,
            reports_dir=tmp_path / "blocked_r2",
            artifacts_dir=tmp_path / "blocked_a2",
            quick=True,
            require_canonical_paths=False,
        )
    assert read_calls == 0

    monkeypatch.undo()
    reports_dir = tmp_path / "reports_task07"
    artifacts_dir = tmp_path / "artifacts_task07"
    res = run_ensemble_experiments(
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
        n_jobs=1,
    )

    assert res["figure_count"] == len(TASK07_FIGURE_FILES) == 26
    for fname in TASK07_FIGURE_FILES:
        fp = reports_dir / "figures" / fname
        assert fp.exists() and fp.stat().st_size > 0

    expected_reports = [
        "summary.md",
        "experiment-config.json",
        "frozen-selection-manifest.json",
        "feature-groups.json",
        "regression-leaderboard.csv",
        "classification-leaderboard.csv",
        "hyperparameter-search-results.csv",
        "custom-reference-comparison.json",
        "tree-complexity-results.csv",
        "ensemble-learning-curves.csv",
        "walk-forward-results.csv",
        "weather-regime-errors.json",
        "calibration-results.csv",
        "feature-importance.csv",
        "grouped-feature-importance.csv",
        "uncertainty-analysis.json",
        "runtime-benchmark.csv",
    ]
    for rname in expected_reports:
        rp = reports_dir / rname
        assert rp.exists() and rp.stat().st_size > 0
        if rname.endswith(".json"):
            json.loads(rp.read_text(encoding="utf-8"), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))

    frozen = json.loads((reports_dir / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    assert frozen["frozen_before_2024_eval"] is True
    assert len(frozen["feature_ordering"]) == 140

    reg_err = json.loads((reports_dir / "weather-regime-errors.json").read_text(encoding="utf-8"))
    rt = reg_err["regime_transitions_2024"]
    assert rt["unknown_previous_count"] == 1
    assert rt["transition_count"] + rt["persistent_count"] + rt["unknown_previous_count"] == 160

    rt_df = pd.read_csv(reports_dir / "runtime-benchmark.csv")
    assert {"fit_sample_count", "eval_sample_count", "preprocess_duration_sec", "timing_provenance"}.issubset(rt_df.columns)
    assert (rt_df["timing_provenance"] == "measured_perf_counter").all()
    assert (rt_df["eval_sample_count"] == 160).all()
    assert (rt_df["fit_duration_sec"] > 0.0).all()
    assert (rt_df["infer_duration_sec"] > 0.0).all()

    reg_lb_labels = set(pd.read_csv(reports_dir / "regression-leaderboard.csv")["model_label"].tolist())
    cls_lb_labels = set(pd.read_csv(reports_dir / "classification-leaderboard.csv")["model_label"].tolist())
    eval_cands = frozen["evaluated_candidates"]
    cand_reg_labels = {c["model_label"] for c in eval_cands if c["task"] == "regression"}
    cand_cls_labels = {c["model_label"] for c in eval_cands if c["task"] == "classification"}
    assert reg_lb_labels == cand_reg_labels
    assert cls_lb_labels == cand_cls_labels
    required_keys = {
        "model_label",
        "task",
        "model_family",
        "representation",
        "feature_ordering",
        "preprocessing",
        "hyperparameters",
        "random_state",
        "training_sample_scope",
        "selected_boosting_iteration",
        "classification_threshold",
        "calibration_configuration",
    }
    for cand in eval_cands:
        assert required_keys.issubset(cand.keys())

    # Anti-2024-leakage check: corrupting 2024 labels must leave frozen-selection-manifest identical
    reg_va_corrupt = reg_va_df.copy()
    cls_va_corrupt = cls_va_df.copy()
    mask_2024_r = pd.to_datetime(reg_va_corrupt["forecast_origin"], utc=True).dt.year == 2024
    mask_2024_c = pd.to_datetime(cls_va_corrupt["forecast_origin"], utc=True).dt.year == 2024
    reg_va_corrupt.loc[mask_2024_r, "target_temperature_24h"] = -999.0
    flipped_cls = 1 - cls_va_corrupt.loc[mask_2024_c, "target_rain_24h"]
    cls_va_corrupt.loc[mask_2024_c, "target_rain_24h"] = flipped_cls
    cls_va_corrupt.loc[mask_2024_c, "target_precipitation_sum_24h"] = np.where(flipped_cls == 1, 5.0, 0.0)
    reg_va_corrupt_path = tmp_path / "reg_val_corrupt.parquet"
    cls_va_corrupt_path = tmp_path / "cls_val_corrupt.parquet"
    reg_va_corrupt.to_parquet(reg_va_corrupt_path, index=False)
    cls_va_corrupt.to_parquet(cls_va_corrupt_path, index=False)

    reports_alt = tmp_path / "reports_task07_alt"
    run_ensemble_experiments(
        reg_train_path=reg_tr_path,
        reg_val_path=reg_va_corrupt_path,
        reg_split_manifest_path=tmp_path / "missing_reg_manifest.json",
        cls_train_path=cls_tr_path,
        cls_val_path=cls_va_corrupt_path,
        cls_split_manifest_path=tmp_path / "missing_cls_manifest.json",
        feature_manifest_path=FEATURE_MANIFEST,
        reports_dir=reports_alt,
        artifacts_dir=tmp_path / "artifacts_task07_alt",
        quick=True,
        require_canonical_paths=False,
        seed=42,
        n_jobs=1,
    )
    frozen_alt = json.loads((reports_alt / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    assert frozen_alt == frozen


def test_selected_catboost_and_lightgbm_native_reload_consistency(tmp_path: Path) -> None:
    catboost = pytest.importorskip("catboost")
    lgb = pytest.importorskip("lightgbm")

    rng = np.random.default_rng(123)
    X_syn = rng.normal(size=(160, 6))
    y_reg_syn = 2.0 * X_syn[:, 0] - 0.7 * X_syn[:, 1] + 0.1 * rng.normal(size=160)
    y_cls_syn = (X_syn[:, 0] + 0.8 * X_syn[:, 2] > 0.3).astype(np.int64)
    feat_names = [f"f_{i}" for i in range(6)]

    cb = catboost.CatBoostRegressor(iterations=25, depth=3, learning_rate=0.1, thread_count=1, random_seed=42, allow_writing_files=False, verbose=0)
    cb.fit(pd.DataFrame(X_syn, columns=feat_names), y_reg_syn)
    cb_path = tmp_path / "model.cbm"
    cb.save_model(str(cb_path))
    cb_reloaded = catboost.CatBoostRegressor()
    cb_reloaded.load_model(str(cb_path))
    assert list(cb_reloaded.feature_names_ or []) == feat_names
    pred_before = np.asarray(cb.predict(X_syn), dtype=np.float64)
    pred_after = np.asarray(cb_reloaded.predict(X_syn), dtype=np.float64)
    assert np.max(np.abs(pred_before - pred_after)) <= 1e-12

    clf = lgb.LGBMClassifier(n_estimators=25, num_leaves=7, learning_rate=0.1, n_jobs=1, random_state=42, verbose=-1)
    X_syn_df = pd.DataFrame(X_syn, columns=feat_names)
    clf.fit(X_syn_df, y_cls_syn)
    lgb_path = tmp_path / "model.txt"
    clf.booster_.save_model(str(lgb_path))
    booster = lgb.Booster(model_file=str(lgb_path))
    assert booster.feature_name() == feat_names
    prob_before = np.asarray(clf.predict_proba(X_syn_df)[:, 1], dtype=np.float64)
    prob_after = np.asarray(booster.predict(X_syn), dtype=np.float64)
    assert np.max(np.abs(prob_before - prob_after)) <= 1e-12
    assert np.array_equal((prob_before >= 0.3).astype(int), (prob_after >= 0.3).astype(int))
    assert not np.array_equal(prob_after, (prob_after >= 0.3).astype(float))

    # Guarded local Task 07 artifact verification strictly on 2023 dev origins (zero 2025 access)
    cbm_real = REPO_ROOT / "artifacts" / "modeling" / "task07" / "selected_temperature_model.cbm"
    txt_real = REPO_ROOT / "artifacts" / "modeling" / "task07" / "selected_precipitation_model.txt"
    val_real = REPO_ROOT / "data" / "prepared" / "validation_24h.parquet"
    if cbm_real.exists() and txt_real.exists() and val_real.exists():
        summary = verify_selected_model_serialization(
            reg_val_path=val_real,
            reg_train_path=REPO_ROOT / "data" / "prepared" / "train_24h.parquet",
            reg_split_manifest_path=REPO_ROOT / "reports" / "data" / "split-manifest.json",
            cls_val_path=REPO_ROOT / "data" / "prepared" / "classification_validation_24h.parquet",
            cls_train_path=REPO_ROOT / "data" / "prepared" / "classification_train_24h.parquet",
            cls_split_manifest_path=REPO_ROOT / "reports" / "modeling" / "task05" / "classification-split-manifest.json",
            feature_manifest_path=FEATURE_MANIFEST,
            frozen_manifest_path=REPO_ROOT / "reports" / "modeling" / "task07" / "frozen-selection-manifest.json",
            reg_artifact_path=cbm_real,
            cls_artifact_path=txt_real,
            require_canonical_paths=True,
        )
        assert summary["verified_on_split"] == "dev_2023_only"
        assert summary["holdout_2025_accessed"] is False
        assert summary["reg_samples_2023"] == 8736
        assert summary["cls_samples_2023"] == 8736
        assert summary["temperature_model"]["abs_rmse_diff"] < 1e-10
        assert summary["precipitation_model"]["abs_ap_diff"] < 1e-10
        assert summary["precipitation_model"]["decision_threshold_2023"] == pytest.approx(0.3)
        assert summary["precipitation_model"]["calibration_platt_2023"]["method"] == "platt_sigmoid"
