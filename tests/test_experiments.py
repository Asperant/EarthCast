from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from earthcast.experiments import (
    build_feature_groups,
    load_feature_manifest,
    run_experiments,
)
from earthcast.features import FeatureConfig, build_feature_manifest
from earthcast.preparation import SplitBoundary, prepare_datasets
from tests.weather_fixtures import weather_frame


def _write_synthetic_splits(tmp_path: Path) -> tuple[Path, Path, Path]:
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
    return train_path, val_path, manifest_path


def test_feature_groups_enforce_allowlist_and_exclude_metadata_and_targets() -> None:
    manifest = build_feature_manifest(FeatureConfig(horizon_hours=24))
    groups = build_feature_groups(manifest)
    allowlist = {item["feature_name"] for item in manifest["features"]}
    assert len(allowlist) == 140
    for group in groups:
        assert set(group.features).issubset(allowlist)
        assert "forecast_origin" not in group.features
        assert "target_timestamp" not in group.features
        assert "target_temperature_24h" not in group.features
    assert [len(g.features) for g in groups] == [1, 11, 19, 27, 35, 140]


def test_experiment_pipeline_reproducibility_alignment_and_test_guard(tmp_path) -> None:
    train_path, val_path, manifest_path = _write_synthetic_splits(tmp_path)

    # Guard against test dataset access
    fake_test_path = tmp_path / "test_24h.parquet"
    fake_test_path.write_bytes(val_path.read_bytes())
    with pytest.raises(ValueError, match="test dataset"):
        run_experiments(
            train_path=train_path,
            val_path=fake_test_path,
            manifest_path=manifest_path,
            output_dir=tmp_path / "bad_out",
            artifacts_dir=tmp_path / "bad_art",
            generate_figures=False,
        )

    out1 = tmp_path / "out1"
    art1 = tmp_path / "art1"
    out2 = tmp_path / "out2"
    art2 = tmp_path / "art2"

    res1 = run_experiments(
        train_path=train_path,
        val_path=val_path,
        manifest_path=manifest_path,
        output_dir=out1,
        artifacts_dir=art1,
        generate_figures=False,
    )
    res2 = run_experiments(
        train_path=train_path,
        val_path=val_path,
        manifest_path=manifest_path,
        output_dir=out2,
        artifacts_dir=art2,
        generate_figures=False,
    )

    # Identical validation sample counts across all models
    lb1 = res1["leaderboard"]
    lb2 = res2["leaderboard"]
    assert lb1["val_samples"].nunique() == 1
    assert lb1["train_samples"].nunique() == 1

    # Deterministic reproducibility of predictions & metrics across repeated runs
    metric_cols = ["train_rmse", "rmse", "mae", "r2", "mbe", "skill_persistence", "skill_climatology"]
    assert np.allclose(lb1[metric_cols].to_numpy(), lb2[metric_cols].to_numpy(), atol=1e-12)

    preds1 = pd.read_parquet(art1 / "validation_predictions.parquet")
    preds2 = pd.read_parquet(art2 / "validation_predictions.parquet")
    pd.testing.assert_frame_equal(preds1, preds2)

    # Save/load verification diffs are near zero
    for model_key, diff in res1["metrics"]["reload_verification_max_abs_diff"].items():
        assert diff < 1e-12, f"Reload diff too large for {model_key}: {diff}"

    # Verify expected report artifacts exist
    for filename in (
        "leaderboard.csv",
        "metrics.json",
        "feature-groups.json",
        "coefficients.csv",
        "diagnostics.json",
        "experiment-config.json",
        "summary.md",
    ):
        assert (out1 / filename).exists()


def test_load_feature_manifest_rejects_target_leakage(tmp_path) -> None:
    manifest = build_feature_manifest(FeatureConfig(horizon_hours=24))
    manifest["features"].append({"feature_name": "target_temperature_24h"})
    bad_path = tmp_path / "bad_manifest.json"
    bad_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="forbidden columns"):
        load_feature_manifest(bad_path)


def test_holdout_guard_rejects_before_pd_read_parquet(tmp_path, monkeypatch) -> None:
    train_path, val_path, manifest_path = _write_synthetic_splits(tmp_path)
    fake_test = tmp_path / "test_24h.parquet"
    fake_test.write_bytes(val_path.read_bytes())
    symlink_test = tmp_path / "benign_alias.parquet"
    symlink_test.symlink_to(fake_test)

    read_calls: list[Path] = []

    def fail_if_read(path, *args, **kwargs):
        read_calls.append(Path(path))
        raise AssertionError(f"pd.read_parquet must not be called for rejected path: {path}")

    monkeypatch.setattr(pd, "read_parquet", fail_if_read)

    # 1. Direct test filename
    with pytest.raises(ValueError, match="Held-out test dataset"):
        run_experiments(
            train_path=train_path,
            val_path=fake_test,
            manifest_path=manifest_path,
            output_dir=tmp_path / "out",
            artifacts_dir=tmp_path / "art",
            generate_figures=False,
        )

    # 2. Symlink pointing to test file
    with pytest.raises(ValueError, match="Held-out test dataset"):
        run_experiments(
            train_path=train_path,
            val_path=symlink_test,
            manifest_path=manifest_path,
            output_dir=tmp_path / "out",
            artifacts_dir=tmp_path / "art",
            generate_figures=False,
        )

    # 3. Identical train and validation paths
    with pytest.raises(ValueError, match="distinct datasets"):
        run_experiments(
            train_path=train_path,
            val_path=train_path,
            manifest_path=manifest_path,
            output_dir=tmp_path / "out",
            artifacts_dir=tmp_path / "art",
            generate_figures=False,
        )

    assert read_calls == []


def test_holdout_guard_rejects_2025_rows_and_manifest_mismatch(tmp_path) -> None:
    train_path, val_path, manifest_path = _write_synthetic_splits(tmp_path)

    # Inject 2025 timestamps into a benignly named validation file
    val_df = pd.read_parquet(val_path)
    shift = pd.Timestamp("2025-01-01T00:00:00Z") - pd.to_datetime(val_df["forecast_origin"].iloc[0], utc=True)
    val_df["forecast_origin"] = pd.to_datetime(val_df["forecast_origin"], utc=True) + shift
    val_df["target_timestamp"] = pd.to_datetime(val_df["target_timestamp"], utc=True) + shift
    sneaky_val = tmp_path / "validation_custom.parquet"
    val_df.to_parquet(sneaky_val, index=False)

    with pytest.raises(ValueError, match="forbidden holdout year"):
        run_experiments(
            train_path=train_path,
            val_path=sneaky_val,
            manifest_path=manifest_path,
            output_dir=tmp_path / "out",
            artifacts_dir=tmp_path / "art",
            generate_figures=False,
        )

    # SHA-256 fingerprint mismatch is rejected before reading
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        run_experiments(
            train_path=train_path,
            val_path=val_path,
            manifest_path=manifest_path,
            output_dir=tmp_path / "out",
            artifacts_dir=tmp_path / "art",
            generate_figures=False,
            expected_train_sha256="0" * 64,
        )

    # Canonical path check rejects impostor files with matching filenames
    from earthcast.experiments import validate_input_paths_before_read

    fake_manifest = {
        "output_files": {
            "train": "data/prepared/train_24h.parquet",
            "validation": "data/prepared/validation_24h.parquet",
            "test": "data/prepared/test_24h.parquet",
        }
    }
    with pytest.raises(ValueError, match="canonical split manifest path"):
        validate_input_paths_before_read(
            train_path,
            val_path,
            split_manifest=fake_manifest,
            require_canonical_paths=True,
        )
