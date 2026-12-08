from __future__ import annotations

import pandas as pd
import pytest

from earthcast.features import FeatureConfig
from earthcast.preparation import (
    SplitBoundary,
    prepare_datasets,
    validate_prepared_frame,
)
from tests.weather_fixtures import weather_frame

SHORT_SPLITS = (
    SplitBoundary("train", "2020-01-01T00:00:00Z", "2020-01-10T00:00:00Z"),
    SplitBoundary("validation", "2020-01-10T00:00:00Z", "2020-01-15T00:00:00Z"),
    SplitBoundary("test", "2020-01-15T00:00:00Z", "2020-01-22T00:00:00Z"),
)


def _prepared():
    source = weather_frame(21 * 24)
    return prepare_datasets(
        source,
        config=FeatureConfig(horizon_hours=24),
        splits=SHORT_SPLITS,
        source_metadata={
            "source": {"provider": "Open-Meteo", "model": "ERA5", "is_reanalysis": True},
            "location": {"api_grid_coordinates": {"latitude": 37.0, "longitude": 30.75}},
            "period": {"timezone": "UTC"},
            "variables": [],
        },
    )


def test_splits_are_chronological_disjoint_and_target_bounded() -> None:
    partitions, manifest, quality = _prepared()
    assert {name: len(frame) for name, frame in partitions.items()} == {
        "train": 24,
        "validation": 96,
        "test": 144,
    }
    origins = [set(frame["forecast_origin"]) for frame in partitions.values()]
    assert origins[0].isdisjoint(origins[1])
    assert origins[0].isdisjoint(origins[2])
    assert origins[1].isdisjoint(origins[2])
    for name, frame in partitions.items():
        detail = manifest["splits"][name]
        start = pd.Timestamp(detail["origin_start_inclusive_utc"])
        end = pd.Timestamp(detail["origin_end_exclusive_utc"])
        assert (frame["forecast_origin"] >= start).all()
        assert (frame["forecast_origin"] < end).all()
        assert (frame["target_timestamp"] >= start).all()
        assert (frame["target_timestamp"] < end).all()
        assert ((frame["target_timestamp"] - frame["forecast_origin"]) == pd.Timedelta(hours=24)).all()
    assert quality["status"] == "passed"
    assert quality["all_targets_inside_assigned_split"] is True
    assert manifest["excluded_source_origins"] == {
        "history_warmup": 168,
        "train_target_crosses_validation": 24,
        "validation_target_crosses_test": 24,
        "target_unavailable_after_dataset_end": 24,
        "outside_configured_splits": 0,
        "total": 240,
    }
    assert sum(map(len, partitions.values())) + manifest["excluded_source_origins"]["total"] == 21 * 24


def test_context_from_previous_split_is_available_at_validation_boundary() -> None:
    partitions, _, _ = _prepared()
    validation_origin = pd.Timestamp("2020-01-10T00:00:00Z")
    first = partitions["validation"].loc[
        partitions["validation"]["forecast_origin"].eq(validation_origin)
    ].iloc[0]
    expected_context = pd.Timestamp("2020-01-03T00:00:00Z")
    source_step = int((expected_context - pd.Timestamp("2020-01-01T00:00:00Z")).total_seconds() / 3600)
    expected_temperature = 12.0 + __import__("math").sin(source_step / 24.0) + source_step / 1000.0
    assert first["temperature_2m_lag_168h"] == pytest.approx(expected_temperature)
    assert expected_context < validation_origin


def test_target_and_metadata_columns_are_not_model_features() -> None:
    partitions, manifest, _ = _prepared()
    feature_names = set(manifest["feature_columns"])
    assert "forecast_origin" not in feature_names
    assert "target_timestamp" not in feature_names
    assert not any("target" in name.lower() for name in feature_names)
    for frame in partitions.values():
        assert "target_temperature_24h" in frame
        assert set(frame.columns) == feature_names | {
            "forecast_origin", "target_timestamp", "target_temperature_24h"
        }
    assert "No imputation, scaling, or global fitting." in manifest["preprocessing_policy"]


def test_validation_detects_bad_horizon_and_out_of_split_target() -> None:
    partitions, _, _ = _prepared()
    train = partitions["train"].copy()
    report = validate_prepared_frame(train, splits=SHORT_SPLITS, split_name="train")
    assert report["status"] == "passed"
    assert report["record_count"] == 24

    train.loc[0, "target_timestamp"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="configured forecast horizon"):
        validate_prepared_frame(train, splits=SHORT_SPLITS, split_name="train")


def test_missing_or_irregular_source_timestamps_are_not_silently_repaired() -> None:
    source = weather_frame(21 * 24)
    source = source.drop(index=30).reset_index(drop=True)
    with pytest.raises(ValueError, match="continuous hourly"):
        prepare_datasets(source, config=FeatureConfig(), splits=SHORT_SPLITS)


def test_source_frame_is_not_modified() -> None:
    source = weather_frame(21 * 24)
    before = source.copy(deep=True)
    prepare_datasets(source, config=FeatureConfig(), splits=SHORT_SPLITS)
    pd.testing.assert_frame_equal(source, before)
