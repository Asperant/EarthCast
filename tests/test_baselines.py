from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from earthcast.models.baselines import ClimatologyModel, PersistenceModel
from earthcast.preprocessing import NotFittedError


def test_persistence_baseline_correctness_and_validation(tmp_path) -> None:
    model = PersistenceModel(horizon_hours=24, temperature_column="temperature_2m")
    with pytest.raises(NotFittedError):
        model.predict(np.array([[10.0], [12.0]]))

    train = pd.DataFrame(
        {
            "forecast_origin": pd.date_range("2022-01-01", periods=4, freq="h", tz="UTC"),
            "target_timestamp": pd.date_range("2022-01-02", periods=4, freq="h", tz="UTC"),
            "temperature_2m": [10.0, 11.5, 13.0, 12.0],
            "wind_speed_10m": [5.0, 6.0, 7.0, 8.0],
        }
    )
    val = pd.DataFrame(
        {
            "forecast_origin": pd.date_range("2023-01-01", periods=3, freq="h", tz="UTC"),
            "target_timestamp": pd.date_range("2023-01-02", periods=3, freq="h", tz="UTC"),
            "temperature_2m": [9.0, 14.5, 18.0],
            "wind_speed_10m": [3.0, 4.0, 5.0],
        }
    )
    model.fit(train)
    preds = model.predict(val)
    assert np.array_equal(preds, np.array([9.0, 14.5, 18.0]))

    # Horizon mismatch raises ValueError
    bad_val = val.copy()
    bad_val.loc[0, "target_timestamp"] += pd.Timedelta(hours=1)
    with pytest.raises(ValueError, match="configured horizon"):
        model.predict(bad_val)

    # Save / load consistency
    loaded = PersistenceModel.load(model.save(tmp_path / "persistence.json"))
    assert np.array_equal(loaded.predict(val), preds)


def test_climatology_calendar_alignment_leap_year_and_train_only(tmp_path) -> None:
    # Two months (Jan and Feb including Feb 29 leap day) across selected hours
    ts_train = pd.DatetimeIndex(
        [
            "2020-01-15T00:00:00Z",
            "2020-01-16T00:00:00Z",
            "2020-01-15T12:00:00Z",
            "2020-02-29T00:00:00Z",
            "2020-02-28T00:00:00Z",
        ]
    )
    y_train = np.array([10.0, 14.0, 20.0, 12.0, 16.0])

    model = ClimatologyModel(horizon_hours=24)
    with pytest.raises(NotFittedError):
        model.predict(ts_train)

    model.fit(ts_train, y_train)
    learned_before = model.to_state()

    # Predict on validation timestamps including leap day 2024-02-29 and unseen hours/months
    ts_val = pd.DatetimeIndex(
        [
            "2023-01-10T00:00:00Z",  # exact (1, 0) -> (10+14)/2 = 12.0
            "2023-01-10T12:00:00Z",  # exact (1, 12) -> 20.0
            "2024-02-29T00:00:00Z",  # exact (2, 0) -> (12+16)/2 = 14.0
            "2023-01-10T06:00:00Z",  # missing (1, 6) -> month=1 fallback -> (10+14+20)/3
            "2023-07-10T12:00:00Z",  # missing month=7, hour=12 exists -> hour=12 fallback -> 20.0
            "2023-07-10T18:00:00Z",  # missing month=7 and hour=18 -> global fallback -> 14.4
        ]
    )
    preds = model.predict(ts_val)
    expected = np.array([12.0, 20.0, 14.0, (10.0 + 14.0 + 20.0) / 3.0, 20.0, np.mean(y_train)])
    assert np.allclose(preds, expected)
    assert model.last_prediction_fallback_counts_ == {
        "exact": 3,
        "month_fallback": 1,
        "hour_fallback": 1,
        "global_fallback": 1,
    }
    # Prediction must never mutate learned training climatology
    assert model.to_state() == learned_before

    # Verify save / load consistency
    loaded = ClimatologyModel.load(model.save(tmp_path / "clim.json"))
    assert np.array_equal(loaded.predict(ts_val), preds)


def test_climatology_rejects_naive_timestamps() -> None:
    naive = pd.date_range("2022-01-01", periods=3, freq="h")
    with pytest.raises(ValueError, match="UTC timezone"):
        ClimatologyModel().fit(naive, np.array([10.0, 11.0, 12.0]))
