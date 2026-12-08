from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SklearnLinearRegression

from earthcast.models.linear_regression import (
    NumPyLinearRegression,
    inspect_design_matrix_conditioning,
)
from earthcast.preprocessing import NotFittedError


def test_simple_and_multiple_linear_regression_exact_recovery(tmp_path) -> None:
    rng = np.random.default_rng(123)
    # Simple linear regression: y = 3.5 * x - 2.0
    X_simple = rng.normal(size=(50, 1))
    y_simple = 3.5 * X_simple[:, 0] - 2.0
    reg1 = NumPyLinearRegression().fit(X_simple, y_simple)
    assert reg1.coef_ == pytest.approx([3.5])
    assert reg1.intercept_ == pytest.approx(-2.0)
    assert reg1.rank_ == 1

    # Multiple linear regression: y = 1.2*x0 - 0.8*x1 + 4.0*x2 + 7.25
    X_multi = rng.normal(size=(200, 3))
    y_multi = 1.2 * X_multi[:, 0] - 0.8 * X_multi[:, 1] + 4.0 * X_multi[:, 2] + 7.25
    reg3 = NumPyLinearRegression().fit(X_multi, y_multi)
    sk3 = SklearnLinearRegression().fit(X_multi, y_multi)
    assert reg3.coef_ == pytest.approx([1.2, -0.8, 4.0], abs=1e-12)
    assert reg3.intercept_ == pytest.approx(7.25, abs=1e-12)
    assert reg3.rank_ == 3
    assert reg3.predict(X_multi) == pytest.approx(sk3.predict(X_multi), abs=1e-12)

    # Save / load consistency
    loaded = NumPyLinearRegression.load(reg3.save(tmp_path / "ols.json"))
    assert np.array_equal(loaded.predict(X_multi), reg3.predict(X_multi))


def test_constant_and_rank_deficient_features_match_sklearn() -> None:
    rng = np.random.default_rng(99)
    n = 150
    t_now = rng.normal(loc=20.0, scale=4.0, size=n)
    t_lag3 = t_now - rng.normal(scale=1.5, size=n)
    t_change3 = t_now - t_lag3  # exact linear dependency
    const_col = np.full(n, 5.0)
    seasons = np.eye(4)[rng.integers(0, 4, size=n)]  # sums to 1 -> collinear with intercept

    X = np.column_stack([t_now, t_lag3, t_change3, const_col, seasons])
    y = 0.7 * t_now + 0.2 * t_lag3 + 1.5 * seasons[:, 0] - 0.5 * seasons[:, 2] + 3.0 + rng.normal(scale=0.1, size=n)

    reg = NumPyLinearRegression(fit_intercept=True).fit(X, y)
    sk = SklearnLinearRegression(fit_intercept=True).fit(X, y)

    # Effective rank: 2 (t_now, t_lag3) + 0 (t_change3) + 0 (const) + 3 (seasons) = 5 out of 8
    assert reg.rank_ == 5
    assert sk.rank_ == 5
    assert reg.coef_[3] == pytest.approx(0.0, abs=1e-12)

    X_test = np.column_stack([t_now[:20] + 1.0, t_lag3[:20], (t_now[:20] + 1.0) - t_lag3[:20], const_col[:20], seasons[:20]])
    assert reg.predict(X_test) == pytest.approx(sk.predict(X_test), abs=1e-11)

    diag = inspect_design_matrix_conditioning(X, fit_intercept=True)
    assert diag["rank"] == 5
    assert diag["rank_deficiency"] == 3


def test_linear_regression_input_and_fitted_state_validation() -> None:
    reg = NumPyLinearRegression()
    with pytest.raises(NotFittedError):
        reg.predict(np.array([[1.0, 2.0]]))

    with pytest.raises(ValueError, match="2D"):
        reg.fit(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))

    with pytest.raises(ValueError, match="NaN or infinite"):
        reg.fit(np.array([[1.0], [np.nan]]), np.array([1.0, 2.0]))

    with pytest.raises(ValueError, match="NaN or infinite"):
        reg.fit(np.array([[1.0], [2.0]]), np.array([1.0, np.inf]))

    reg.fit(np.array([[1.0, 2.0], [3.0, 5.0], [5.0, 7.0]]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="Expected 2 features"):
        reg.predict(np.array([[1.0]]))
