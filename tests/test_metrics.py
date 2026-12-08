from __future__ import annotations

import math

import numpy as np
import pytest
from sklearn import metrics as sk_metrics

from earthcast.metrics import (
    evaluate_predictions,
    mean_absolute_error,
    mean_bias_error,
    mean_squared_error,
    mse_skill_score,
    r2_score,
    root_mean_squared_error,
    skill_score_from_mse,
)


def test_known_mathematical_results_and_sklearn_agreement() -> None:
    y_true = np.array([10.0, 12.0, 15.0, 20.0])
    y_pred = np.array([11.0, 10.0, 15.0, 22.0])
    # Errors (y_pred - y_true): +1, -2, 0, +2 -> abs: 1, 2, 0, 2 -> sq: 1, 4, 0, 4
    assert mean_absolute_error(y_true, y_pred) == pytest.approx(1.25)
    assert mean_squared_error(y_true, y_pred) == pytest.approx(2.25)
    assert root_mean_squared_error(y_true, y_pred) == pytest.approx(1.5)
    assert mean_bias_error(y_true, y_pred) == pytest.approx(0.25)

    ss_res = 9.0
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    assert r2_score(y_true, y_pred) == pytest.approx(1.0 - ss_res / ss_tot)

    assert mean_absolute_error(y_true, y_pred) == pytest.approx(
        sk_metrics.mean_absolute_error(y_true, y_pred)
    )
    assert mean_squared_error(y_true, y_pred) == pytest.approx(
        sk_metrics.mean_squared_error(y_true, y_pred)
    )
    assert root_mean_squared_error(y_true, y_pred) == pytest.approx(
        sk_metrics.root_mean_squared_error(y_true, y_pred)
    )
    assert r2_score(y_true, y_pred) == pytest.approx(sk_metrics.r2_score(y_true, y_pred))


def test_perfect_predictions_negative_r2_and_bias_direction() -> None:
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    assert mean_absolute_error(y_true, y_true) == 0.0
    assert mean_squared_error(y_true, y_true) == 0.0
    assert root_mean_squared_error(y_true, y_true) == 0.0
    assert mean_bias_error(y_true, y_true) == 0.0
    assert r2_score(y_true, y_true) == 1.0

    over = y_true + 2.5
    under = y_true - 1.5
    assert mean_bias_error(y_true, over) == pytest.approx(2.5)
    assert mean_bias_error(y_true, under) == pytest.approx(-1.5)

    bad_pred = np.array([10.0, 10.0, 10.0, 10.0])
    assert r2_score(y_true, bad_pred) < 0.0


def test_constant_targets_and_zero_baseline_error_return_nan() -> None:
    y_const = np.array([15.0, 15.0, 15.0])
    assert math.isnan(r2_score(y_const, y_const))
    assert math.isnan(r2_score(y_const, np.array([15.0, 16.0, 14.0])))
    assert math.isnan(mse_skill_score(y_const, np.array([15.0, 16.0, 14.0]), y_const))
    assert math.isnan(skill_score_from_mse(1.0, 0.0))


def test_skill_score_and_evaluate_predictions() -> None:
    y_true = np.array([10.0, 14.0, 18.0, 22.0])
    y_ref = np.array([12.0, 12.0, 20.0, 20.0])  # MSE = 4.0
    y_model = np.array([11.0, 13.0, 19.0, 21.0])  # MSE = 1.0
    assert mse_skill_score(y_true, y_model, y_ref) == pytest.approx(0.75)

    summary = evaluate_predictions(y_true, y_model, y_persistence=y_ref, y_climatology=y_ref)
    assert summary["n_samples"] == 4
    assert summary["rmse"] == pytest.approx(1.0)
    assert summary["skill_persistence"] == pytest.approx(0.75)
    assert summary["skill_climatology"] == pytest.approx(0.75)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ([], []),
        ([1.0, 2.0], [1.0]),
        ([[1.0], [2.0]], [[1.0], [2.0]]),
        ([1.0, np.nan], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, np.inf]),
    ],
)
def test_metrics_reject_invalid_inputs(a, b) -> None:
    with pytest.raises(ValueError):
        mean_squared_error(a, b)
    with pytest.raises(ValueError):
        r2_score(a, b)
