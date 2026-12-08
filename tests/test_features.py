from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from earthcast.features import (
    FeatureConfig,
    build_feature_frame,
    build_feature_manifest,
    validate_weather_frame,
)
from tests.weather_fixtures import weather_frame


def _row_at(data: pd.DataFrame, timestamp: pd.Timestamp) -> pd.Series:
    return data.loc[data["forecast_origin"].eq(timestamp)].iloc[0]


def test_lags_rolling_and_target_use_exact_utc_timestamps() -> None:
    source = weather_frame(280)
    result = build_feature_frame(source, FeatureConfig(horizon_hours=6))
    origin = pd.Timestamp(source.loc[200, "timestamp"])
    row = _row_at(result, origin)
    assert row["temperature_2m_lag_3h"] == pytest.approx(source.loc[197, "temperature_2m"])
    assert row["temperature_change_3h"] == pytest.approx(
        source.loc[200, "temperature_2m"] - source.loc[197, "temperature_2m"]
    )
    assert row["temperature_2m_rolling_mean_3h"] == pytest.approx(
        source.loc[198:200, "temperature_2m"].mean()
    )
    assert row["target_timestamp"] == pd.Timestamp(source.loc[206, "timestamp"])
    assert row["target_temperature_6h"] == pytest.approx(source.loc[206, "temperature_2m"])
    assert row["forecast_origin"].tzinfo is not None


def test_future_observations_do_not_change_features_at_earlier_origins() -> None:
    source = weather_frame(320)
    changed = source.copy()
    future = changed.index > 200
    changed.loc[future, "temperature_2m"] += 100.0
    changed.loc[future, "relative_humidity_2m"] = 5.0
    changed.loc[future, "precipitation"] = 20.0

    original_features = build_feature_frame(source)
    changed_features = build_feature_frame(changed)
    origin = pd.Timestamp(source.loc[200, "timestamp"])
    original_row = _row_at(original_features, origin)
    changed_row = _row_at(changed_features, origin)
    feature_columns = [
        column for column in original_features
        if column not in ("forecast_origin", "target_timestamp", "target_temperature_24h")
    ]
    pd.testing.assert_series_equal(
        original_row[feature_columns],
        changed_row[feature_columns],
        check_names=False,
    )
    assert original_row["target_temperature_24h"] != changed_row["target_temperature_24h"]


def test_rolling_window_is_right_aligned_and_excludes_future_values() -> None:
    source = weather_frame(280)
    changed = source.copy()
    changed.loc[201:, "temperature_2m"] += 500.0
    origin = pd.Timestamp(source.loc[200, "timestamp"])
    first = _row_at(build_feature_frame(source), origin)
    second = _row_at(build_feature_frame(changed), origin)
    expected = source.loc[198:200, "temperature_2m"].mean()
    assert first["temperature_2m_rolling_mean_3h"] == pytest.approx(expected)
    assert second["temperature_2m_rolling_mean_3h"] == pytest.approx(expected)


def test_model_features_exclude_timestamps_and_future_target() -> None:
    result = build_feature_frame(weather_frame(280))
    manifest = build_feature_manifest()
    feature_columns = set(manifest["features"][i]["feature_name"] for i in range(manifest["feature_count"]))
    assert feature_columns == set(result.columns) - {
        "forecast_origin", "target_timestamp", "target_temperature_24h"
    }
    assert not any("target" in column.lower() for column in feature_columns)
    assert manifest["maximum_historical_context_hours"] == 168
    assert manifest["feature_count"] == 140
    assert result["forecast_origin"].is_monotonic_increasing
    assert result.notna().all().all()
    assert np.isfinite(result[manifest["features"][0]["feature_name"]]).all()


def test_wind_direction_uses_circular_components_and_calm_zero_vector() -> None:
    source = weather_frame(280)
    source.loc[200, "wind_direction_10m"] = 90.0
    source.loc[200, "wind_speed_10m"] = 5.0
    source.loc[201, "wind_direction_10m"] = 180.0
    source.loc[201, "wind_speed_10m"] = 0.0
    result = build_feature_frame(source)
    east = _row_at(result, pd.Timestamp(source.loc[200, "timestamp"]))
    calm = _row_at(result, pd.Timestamp(source.loc[201, "timestamp"]))
    assert east["wind_direction_sin"] == pytest.approx(1.0)
    assert east["wind_direction_cos"] == pytest.approx(0.0, abs=1e-12)
    assert calm["wind_direction_sin"] == 0.0
    assert calm["wind_direction_cos"] == 0.0


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("gap", "continuous hourly"),
        ("duplicate", "duplicate timestamps"),
        ("unsorted", "sorted in ascending"),
        ("missing", "missing, non-numeric, or infinite"),
        ("naive", "explicit UTC timezone"),
    ],
)
def test_invalid_source_timestamps_or_values_fail_without_repair(mutation: str, message: str) -> None:
    source = weather_frame(280)
    if mutation == "gap":
        source = source.drop(index=20).reset_index(drop=True)
    elif mutation == "duplicate":
        source.loc[20, "timestamp"] = source.loc[19, "timestamp"]
    elif mutation == "unsorted":
        source.loc[[20, 21], "timestamp"] = source.loc[[21, 20], "timestamp"].to_numpy()
    elif mutation == "naive":
        source["timestamp"] = source["timestamp"].dt.tz_localize(None)
    else:
        source.loc[20, "temperature_2m"] = np.nan
    with pytest.raises(ValueError, match=message):
        validate_weather_frame(source)


def test_feature_generation_does_not_mutate_source_frame() -> None:
    source = weather_frame(280)
    original = source.copy(deep=True)
    build_feature_frame(source)
    pd.testing.assert_frame_equal(source, original)
