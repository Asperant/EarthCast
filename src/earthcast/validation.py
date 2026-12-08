"""Non-destructive quality checks for hourly weather datasets."""

from __future__ import annotations

from datetime import datetime, time, timezone
from typing import Any

import pandas as pd

from earthcast.config import HOURLY_VARIABLES, WeatherRequest, expected_hour_count


def _utc_midnight(day) -> pd.Timestamp:
    return pd.Timestamp(datetime.combine(day, time.min, tzinfo=timezone.utc))


def validate_dataset(frame: pd.DataFrame, request: WeatherRequest) -> dict[str, Any]:
    """Report schema, completeness, ordering, continuity, and broad range issues."""
    expected_columns = ["timestamp", *(spec.api_name for spec in HOURLY_VARIABLES)]
    missing_columns = [column for column in expected_columns if column not in frame.columns]
    extra_columns = [column for column in frame.columns if column not in expected_columns]
    value_columns = [column for column in expected_columns if column != "timestamp" and column in frame.columns]
    missing_values = {
        column: int(frame[column].isna().sum())
        for column in value_columns
    }
    missing_value_count = sum(missing_values.values())

    duplicate_records = int(frame.duplicated().sum()) if len(frame.columns) else 0
    if "timestamp" in frame:
        timestamps = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
        invalid_timestamp_count = int(timestamps.isna().sum())
        duplicate_timestamps = int(timestamps.duplicated().sum())
        timestamps_sorted = bool(timestamps.is_monotonic_increasing)
        unique_timestamps = pd.DatetimeIndex(timestamps.dropna().drop_duplicates())
    else:
        timestamps = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        invalid_timestamp_count = len(frame)
        duplicate_timestamps = 0
        timestamps_sorted = False
        unique_timestamps = pd.DatetimeIndex([], tz="UTC")

    expected_start = _utc_midnight(request.start_date)
    expected_end = _utc_midnight(request.end_date) + pd.Timedelta(hours=23)
    expected_index = pd.date_range(expected_start, expected_end, freq="h")
    missing_index = expected_index.difference(unique_timestamps)
    unexpected_index = unique_timestamps.difference(expected_index)

    range_violations: dict[str, dict[str, Any]] = {}
    non_numeric_values: dict[str, int] = {}
    for spec in HOURLY_VARIABLES:
        if spec.api_name not in frame:
            continue
        numeric = pd.to_numeric(frame[spec.api_name], errors="coerce")
        non_numeric_values[spec.api_name] = int(
            (frame[spec.api_name].notna() & numeric.isna()).sum()
        )
        outside = numeric.notna() & ~numeric.between(spec.minimum, spec.maximum)
        count = int(outside.sum())
        if count:
            examples = []
            for position in outside.to_numpy().nonzero()[0][:5]:
                timestamp = timestamps.iloc[position]
                examples.append(
                    {
                        "timestamp": None if pd.isna(timestamp) else timestamp.isoformat(),
                        "value": float(numeric.iloc[position]),
                    }
                )
            range_violations[spec.api_name] = {
                "count": count,
                "minimum_allowed": spec.minimum,
                "maximum_allowed": spec.maximum,
                "examples": examples,
            }

    hourly_gaps = []
    sorted_unique = unique_timestamps.sort_values()
    for previous, current in zip(sorted_unique[:-1], sorted_unique[1:]):
        if current - previous != pd.Timedelta(hours=1):
            hourly_gaps.append(
                {
                    "after": previous.isoformat(),
                    "before": current.isoformat(),
                    "hours_apart": (current - previous).total_seconds() / 3600,
                }
            )

    failures = (
        bool(missing_columns)
        or bool(extra_columns)
        or missing_value_count > 0
        or invalid_timestamp_count > 0
        or duplicate_records > 0
        or duplicate_timestamps > 0
        or not timestamps_sorted
        or len(missing_index) > 0
        or len(unexpected_index) > 0
        or bool(range_violations)
        or any(non_numeric_values.values())
    )

    return {
        "status": "issues_found" if failures else "passed",
        "dataset": request.location,
        "period": {
            "start_utc": expected_start.isoformat(),
            "end_utc": expected_end.isoformat(),
        },
        "record_count": int(len(frame)),
        "expected_record_count": expected_hour_count(request.start_date, request.end_date),
        "shape": [int(frame.shape[0]), int(frame.shape[1])],
        "schema": {
            "missing_columns": missing_columns,
            "extra_columns": extra_columns,
        },
        "missing_values": {
            "by_column": missing_values,
            "total": missing_value_count,
        },
        "duplicate_records": duplicate_records,
        "duplicate_timestamps": duplicate_timestamps,
        "invalid_timestamps": invalid_timestamp_count,
        "timestamps_sorted": timestamps_sorted,
        "missing_expected_timestamps": int(len(missing_index)),
        "unexpected_timestamps": int(len(unexpected_index)),
        "hourly_gaps": {
            "count": len(hourly_gaps),
            "examples": hourly_gaps[:10],
        },
        "non_numeric_values": non_numeric_values,
        "physical_range_violations": range_violations,
        "values_modified": False,
    }
