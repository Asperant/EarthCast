from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from earthcast.classification_data import (
    ClassificationTargetConfig,
    build_classification_frame,
    load_historical_raw_weather,
    prepare_classification_datasets,
    validate_classification_paths_before_read,
)
from earthcast.features import FeatureConfig
from earthcast.preparation import SplitBoundary
from tests.weather_fixtures import weather_frame


def test_target_rain_uses_strict_future_24h_sum_excluding_origin() -> None:
    # Build enough hourly history for max 168h rolling features + 24h future horizon.
    n_hours = 240
    source = weather_frame(n_hours, start="2020-01-01T00:00:00Z")
    source["precipitation"] = 0.0

    # Choose origin index 180 (timestamp 2020-01-08T12:00:00Z).
    # Put huge precipitation at origin t=180 -> must NOT enter t+1..t+24 target.
    source.loc[180, "precipitation"] = 50.0
    # Put 0.99 mm at t+1..t+24 -> binary label must be 0.
    source.loc[181, "precipitation"] = 0.99

    # Choose origin index 182: set precipitation at t+24 (index 206) so t+1..t+24 == 1.00 mm -> label 1.
    source.loc[206, "precipitation"] = 1.00

    frame = build_classification_frame(
        source,
        feature_config=FeatureConfig(horizon_hours=24),
        target_config=ClassificationTargetConfig(horizon_hours=24, rain_threshold_mm=1.0),
    )
    origin_180 = pd.Timestamp(source.loc[180, "timestamp"])
    row_180 = frame.loc[frame["forecast_origin"] == origin_180].iloc[0]
    assert row_180["precipitation"] == pytest.approx(50.0)
    assert row_180["target_precipitation_sum_24h"] == pytest.approx(0.99, abs=1e-12)
    assert int(row_180["target_rain_24h"]) == 0

    origin_182 = pd.Timestamp(source.loc[182, "timestamp"])
    row_182 = frame.loc[frame["forecast_origin"] == origin_182].iloc[0]
    assert row_182["target_precipitation_sum_24h"] == pytest.approx(1.00, abs=1e-12)
    assert int(row_182["target_rain_24h"]) == 1


def test_prepare_classification_datasets_chronological_and_rejects_2025() -> None:
    source = weather_frame(35 * 24, start="2020-01-01T00:00:00Z")
    splits = (
        SplitBoundary("train", "2020-01-01T00:00:00Z", "2020-01-24T00:00:00Z"),
        SplitBoundary("validation", "2020-01-24T00:00:00Z", "2020-02-05T00:00:00Z"),
    )
    parts_1, t_manifest, s_manifest = prepare_classification_datasets(
        source,
        feature_config=FeatureConfig(horizon_hours=24),
        target_config=ClassificationTargetConfig(horizon_hours=24, rain_threshold_mm=1.0),
        splits=splits,
    )
    parts_2, _, _ = prepare_classification_datasets(
        source,
        feature_config=FeatureConfig(horizon_hours=24),
        target_config=ClassificationTargetConfig(horizon_hours=24, rain_threshold_mm=1.0),
        splits=splits,
    )
    pd.testing.assert_frame_equal(parts_1["train"], parts_2["train"])
    pd.testing.assert_frame_equal(parts_1["validation"], parts_2["validation"])

    assert t_manifest["target"]["name"] == "target_rain_24h"
    assert s_manifest["splits"]["train"]["target_interval_within_split"] is True
    assert parts_1["train"]["target_timestamp"].max() < parts_1["validation"]["forecast_origin"].min()

    # Forbidden 2025 source rejected
    source_2025 = weather_frame(35 * 24, start="2024-12-10T00:00:00Z")
    with pytest.raises(ValueError, match="forbidden holdout years"):
        prepare_classification_datasets(source_2025, splits=splits)

    # Forbidden test split rejected
    with pytest.raises(ValueError, match="Holdout/test split generation is forbidden"):
        prepare_classification_datasets(
            source,
            splits=(SplitBoundary("test", "2020-01-24T00:00:00Z", "2020-02-05T00:00:00Z"),),
        )


def test_pre_read_guard_blocks_2025_and_test_paths_before_parquet_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good_train = tmp_path / "cls_train.parquet"
    good_val = tmp_path / "cls_val.parquet"
    bad_2025 = tmp_path / "classification_2025.parquet"
    bad_test = tmp_path / "test_data.parquet"
    good_train.write_bytes(b"train")
    good_val.write_bytes(b"val")
    bad_2025.write_bytes(b"holdout")
    bad_test.write_bytes(b"test")

    symlink_to_2025 = tmp_path / "innocent_link.parquet"
    symlink_to_2025.symlink_to(bad_2025)

    def _forbid_read(*args: object, **kwargs: object) -> None:
        raise AssertionError("pd.read_parquet must not be called when path guard fails")

    monkeypatch.setattr(pd, "read_parquet", _forbid_read)

    with pytest.raises(ValueError, match="Forbidden holdout"):
        validate_classification_paths_before_read(good_train, bad_2025)
    with pytest.raises(ValueError, match="Forbidden holdout"):
        validate_classification_paths_before_read(good_train, bad_test)
    with pytest.raises(ValueError, match="Forbidden holdout"):
        validate_classification_paths_before_read(good_train, symlink_to_2025)
    with pytest.raises(ValueError, match="distinct"):
        validate_classification_paths_before_read(good_train, good_train)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_classification_paths_before_read(
            good_train, good_val, expected_train_sha256="0" * 64
        )


def test_load_historical_raw_weather_rejects_2025_year(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Holdout year 2025"):
        load_historical_raw_weather(tmp_path, years=(2024, 2025))


def test_validate_classification_frames_rejects_corruptions_without_sorting() -> None:
    from earthcast.classification_experiments import _validate_classification_frames

    start = pd.Timestamp("2022-01-01T00:00:00Z")
    end = pd.Timestamp("2025-01-01T00:00:00Z")
    # Minimal 2022-01-01..2024-12-31 hourly source (fast slice around boundaries)
    source = weather_frame(3 * 365 * 24 + 24, start=start.isoformat())
    source = source.loc[source["timestamp"] < end].reset_index(drop=True)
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
    train_ok = parts["train"]
    val_ok = parts["validation"]
    feat_cols = [
        c
        for c in train_ok.columns
        if c not in ("forecast_origin", "target_timestamp", "target_rain_24h", "target_precipitation_sum_24h")
    ]

    # 1. Unsorted timestamps must raise rather than silently sorting
    bad_unsorted = train_ok.copy()
    bad_unsorted.iloc[[0, 1]] = bad_unsorted.iloc[[1, 0]].values
    with pytest.raises(ValueError, match="strictly increasing"):
        _validate_classification_frames(bad_unsorted, val_ok, feat_cols)

    # 2. Duplicate origins
    bad_dup = train_ok.copy()
    bad_dup.loc[1, "forecast_origin"] = bad_dup.loc[0, "forecast_origin"]
    with pytest.raises(ValueError, match="duplicate"):
        _validate_classification_frames(bad_dup, val_ok, feat_cols)

    # 3. Wrong horizon
    bad_horizon = train_ok.copy()
    bad_horizon.loc[0, "target_timestamp"] = bad_horizon.loc[0, "target_timestamp"] + pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="24h horizon"):
        _validate_classification_frames(bad_horizon, val_ok, feat_cols)

    # 4. Missing timestamp
    bad_nat = train_ok.copy()
    bad_nat.loc[0, "forecast_origin"] = pd.NaT
    with pytest.raises(ValueError, match="invalid or missing"):
        _validate_classification_frames(bad_nat, val_ok, feat_cols)

    # 5. Naive timezone
    bad_tz = train_ok.copy()
    bad_tz["forecast_origin"] = bad_tz["forecast_origin"].dt.tz_localize(None)
    with pytest.raises(ValueError, match="UTC timezone"):
        _validate_classification_frames(bad_tz, val_ok, feat_cols)

    # 6. Non-finite feature
    bad_nan = train_ok.copy()
    bad_nan.loc[0, feat_cols[0]] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite feature"):
        _validate_classification_frames(bad_nan, val_ok, feat_cols)

    # 7. Negative precipitation total
    bad_neg = train_ok.copy()
    bad_neg.loc[0, "target_precipitation_sum_24h"] = -0.1
    with pytest.raises(ValueError, match="non-negative"):
        _validate_classification_frames(bad_neg, val_ok, feat_cols)

    # 8. Inconsistent label vs threshold
    bad_lbl = train_ok.copy()
    bad_lbl.loc[0, "target_rain_24h"] = 1 - int(bad_lbl.loc[0, "target_rain_24h"])
    with pytest.raises(ValueError, match="inconsistent"):
        _validate_classification_frames(bad_lbl, val_ok, feat_cols)

    # 9. Manifest count mismatch
    bad_manifest = json.loads(json.dumps(split_manifest))
    bad_manifest["splits"]["train"]["usable_sample_count"] += 1
    with pytest.raises(ValueError, match="does not match manifest"):
        _validate_classification_frames(train_ok, val_ok, feat_cols, split_manifest=bad_manifest)


def test_build_classification_artifacts_guards_regression_alignment_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import earthcast.classification_data as cdata

    raw_src = weather_frame(3 * 365 * 24 + 24, start="2022-01-01T00:00:00Z")
    raw_src = raw_src.loc[raw_src["timestamp"] < pd.Timestamp("2025-01-01T00:00:00Z")].reset_index(
        drop=True
    )
    monkeypatch.setattr(
        cdata,
        "load_historical_raw_weather",
        lambda *a, **k: (raw_src, [{"year": 2022, "path": "synthetic", "sha256": "x", "record_count": len(raw_src)}]),
    )
    monkeypatch.setattr(
        cdata,
        "CLASSIFICATION_SPLITS",
        (
            SplitBoundary("train", "2022-01-01T00:00:00Z", "2023-01-01T00:00:00Z"),
            SplitBoundary("validation", "2023-01-01T00:00:00Z", "2025-01-01T00:00:00Z"),
        ),
    )

    good_reg_train = tmp_path / "train_24h.parquet"
    bad_reg_test = tmp_path / "test_24h.parquet"
    good_reg_train.write_bytes(b"reg_train")
    bad_reg_test.write_bytes(b"reg_test")

    def _forbid_parquet(*args: object, **kwargs: object) -> None:
        raise AssertionError("pd.read_parquet must not be called on rejected regression alignment path")

    monkeypatch.setattr(pd, "read_parquet", _forbid_parquet)

    with pytest.raises(ValueError, match="Held-out test dataset"):
        cdata.build_classification_artifacts(
            train_output=tmp_path / "cls_tr.parquet",
            val_output=tmp_path / "cls_va.parquet",
            target_manifest_path=tmp_path / "t.json",
            split_manifest_path=tmp_path / "s.json",
            overwrite=True,
            reg_train_path=good_reg_train,
            reg_val_path=bad_reg_test,
            require_reg_canonical_paths=False,
        )
