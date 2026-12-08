from datetime import date

import pandas as pd

from earthcast.config import HOURLY_VARIABLES, WeatherRequest
from earthcast.validation import validate_dataset


def make_frame():
    timestamps = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    data = {"timestamp": timestamps}
    for spec in HOURLY_VARIABLES:
        data[spec.api_name] = [0.0] * 4
    return pd.DataFrame(data)


def request():
    return WeatherRequest("Test", 36, 30, date(2024, 1, 1), date(2024, 1, 1))


def test_validation_reports_clean_hourly_day_as_incomplete_without_mutation():
    frame = make_frame()
    original = frame.copy(deep=True)
    report = validate_dataset(frame, request())

    assert report["status"] == "issues_found"
    assert report["missing_expected_timestamps"] == 20
    assert report["duplicate_records"] == 0
    assert report["values_modified"] is False
    pd.testing.assert_frame_equal(frame, original)


def test_validation_detects_missing_values_duplicates_order_gaps_and_ranges():
    frame = make_frame().iloc[:4].copy()
    frame.loc[1, "relative_humidity_2m"] = 120
    frame.loc[2, "precipitation"] = None
    frame.loc[3, "wind_direction_10m"] = 360
    frame = pd.concat([frame.iloc[[2]], frame.iloc[[0]], frame.iloc[[1]], frame.iloc[[1]]], ignore_index=True)
    report = validate_dataset(frame, request())

    assert report["missing_values"]["total"] == 1
    assert report["duplicate_records"] == 1
    assert report["duplicate_timestamps"] == 1
    assert report["timestamps_sorted"] is False
    assert report["physical_range_violations"]["relative_humidity_2m"]["count"] == 2
    assert report["missing_expected_timestamps"] == 21
    assert report["status"] == "issues_found"


def test_validation_reports_internal_hourly_gap():
    frame = make_frame().drop(index=1).reset_index(drop=True)
    report = validate_dataset(frame, request())

    assert report["hourly_gaps"]["count"] == 1
    assert report["hourly_gaps"]["examples"][0]["hours_apart"] == 2
    assert report["missing_expected_timestamps"] == 21


def test_validation_detects_missing_schema_columns():
    report = validate_dataset(pd.DataFrame({"timestamp": pd.to_datetime([], utc=True)}), request())
    assert "temperature_2m" in report["schema"]["missing_columns"]
    assert report["status"] == "issues_found"
