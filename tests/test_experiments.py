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
