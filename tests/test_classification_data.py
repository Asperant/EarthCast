from __future__ import annotations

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
