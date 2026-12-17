from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.tree import DecisionTreeClassifier as SklearnDTC
from sklearn.tree import DecisionTreeRegressor as SklearnDTR

from earthcast.models import (
    BaggingRegressor,
    BinaryAdaBoostClassifier,
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    compute_negative_gradient,
)
from earthcast.models.decision_tree import entropy_impurity, gini_impurity


def test_impurity_functions_and_cart_exact_splitting_parity() -> None:
    assert gini_impurity(np.array([5.0, 5.0])) == pytest.approx(0.5)
    assert gini_impurity(np.array([10.0, 0.0])) == pytest.approx(0.0)
    assert entropy_impurity(np.array([5.0, 5.0])) == pytest.approx(1.0)
    assert entropy_impurity(np.array([10.0, 0.0])) == pytest.approx(0.0)

    # Pure step function where optimal threshold is deterministic
    X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]], dtype=np.float64)
    y_cls = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
    y_reg = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0], dtype=np.float64)

    dtc = DecisionTreeClassifier(criterion="entropy", max_depth=2).fit(X, y_cls)
    assert dtc.n_leaves_ == 2
    assert dtc.tree_depth_ == 1
    assert dtc.nodes_[0].threshold == pytest.approx(2.5)
    np.testing.assert_array_equal(dtc.predict(X), y_cls)
    probs = dtc.predict_proba(X)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)

    dtr = DecisionTreeRegressor(criterion="variance_reduction", max_depth=2).fit(X, y_reg)
    assert dtr.nodes_[0].threshold == pytest.approx(2.5)
    np.testing.assert_allclose(dtr.predict(X), y_reg, atol=1e-12)

    # Multi-feature parity against sklearn on non-trivial synthetic data
    X_syn, y_syn = make_regression(n_samples=160, n_features=5, noise=2.0, random_state=42)
    ours_r = DecisionTreeRegressor(max_depth=4, min_samples_leaf=5, random_state=42).fit(X_syn, y_syn)
    sk_r = SklearnDTR(max_depth=4, min_samples_leaf=5, random_state=42).fit(X_syn, y_syn)
    np.testing.assert_allclose(ours_r.predict(X_syn), sk_r.predict(X_syn), atol=1e-9)

    X_c, y_c = make_classification(n_samples=160, n_features=6, n_informative=4, random_state=7)
    ours_c = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=5, random_state=7).fit(X_c, y_c)
    sk_c = SklearnDTC(criterion="gini", max_depth=4, min_samples_leaf=5, random_state=7).fit(X_c, y_c)
    np.testing.assert_allclose(ours_c.predict_proba(X_c), sk_c.predict_proba(X_c), atol=1e-9)


def test_decision_tree_weights_constraints_histogram_and_serialization(tmp_path: Path) -> None:
    X = np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0]], dtype=np.float64)
    y = np.array([0, 0, 1, 1], dtype=np.int64)
    weights = np.array([1.0, 1.0, 3.0, 3.0], dtype=np.float64)

    # Duplicating rows by integer weight must produce identical tree probabilities
    X_rep = np.repeat(X, [1, 1, 3, 3], axis=0)
    y_rep = np.repeat(y, [1, 1, 3, 3], axis=0)
    t_w = DecisionTreeClassifier(max_depth=1).fit(X, y, sample_weight=weights)
    t_rep = DecisionTreeClassifier(max_depth=1).fit(X_rep, y_rep)
    np.testing.assert_allclose(t_w.predict_proba(X), t_rep.predict_proba(X), atol=1e-12)
    # Constant column 1 must have zero importance
    assert t_w.feature_importances_[1] == pytest.approx(0.0)

    # max_leaf_nodes & min_samples_leaf constraints
    X_big, y_big = make_regression(n_samples=140, n_features=4, noise=1.0, random_state=11)
    t_lim = DecisionTreeRegressor(max_leaf_nodes=5, min_samples_leaf=10, max_bins=32, random_state=11).fit(X_big, y_big)
    assert t_lim.n_leaves_ <= 5

    # Reject non-finite inputs and negative weights
    with pytest.raises(ValueError):
        DecisionTreeRegressor().fit(np.array([[np.nan, 1.0], [2.0, 3.0]]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        DecisionTreeClassifier().fit(X, y, sample_weight=np.array([1.0, -1.0, 1.0, 1.0]))

    # Serialization round-trip
    out = tmp_path / "tree.json"
    t_lim.save(out)
    reloaded = DecisionTreeRegressor.load(out)
    np.testing.assert_allclose(reloaded.predict(X_big), t_lim.predict(X_big), atol=1e-12)


def test_bagging_and_random_forest_oob_correlation_and_serialization(tmp_path: Path) -> None:
    X, y_reg = make_regression(n_samples=140, n_features=12, n_informative=6, noise=3.0, random_state=42)
    y_cls = (y_reg > np.median(y_reg)).astype(np.int64)

    bag = BaggingRegressor(n_estimators=12, max_depth=6, min_samples_leaf=5, random_state=42).fit(X, y_reg)
    assert 0.0 < bag.mean_unique_bootstrap_fraction_ < 1.0
    assert bag.oob_coverage_ > 0.90
    assert np.isfinite(bag.oob_score_)
    np.testing.assert_allclose(bag.predict(X), np.mean(bag.predict_individual(X), axis=0), atol=1e-12)

    rf_sub = RandomForestRegressor(n_estimators=15, max_depth=6, max_features="sqrt", random_state=99).fit(X, y_reg)
    rf_full = RandomForestRegressor(n_estimators=15, max_depth=6, max_features=1.0, random_state=99).fit(X, y_reg)
    assert rf_sub.compute_tree_prediction_correlation(X) < rf_full.compute_tree_prediction_correlation(X)

    # Reproducibility & serialization
    rf_c1 = RandomForestClassifier(n_estimators=10, max_depth=5, max_features="sqrt", random_state=17).fit(X, y_cls)
    rf_c2 = RandomForestClassifier(n_estimators=10, max_depth=5, max_features="sqrt", random_state=17).fit(X, y_cls)
    np.testing.assert_allclose(rf_c1.predict_proba(X), rf_c2.predict_proba(X), atol=1e-12)

    p_out = tmp_path / "rf_cls.json"
    rf_c1.save(p_out)
    rf_rel = RandomForestClassifier.load(p_out)
    np.testing.assert_allclose(rf_rel.predict_proba(X), rf_c1.predict_proba(X), atol=1e-12)


def test_binary_adaboost_updates_early_stopping_and_invalid_learner(tmp_path: Path) -> None:
    X, y = make_classification(n_samples=120, n_features=6, n_informative=4, random_state=15)
    ada = BinaryAdaBoostClassifier(n_estimators=15, learning_rate=0.5, max_depth=1, random_state=15).fit(X, y)
    assert len(ada.estimators_) >= 1
    # Verify exact alpha formula from weighted error
    e0 = float(ada.estimator_errors_[0])
    expected_a0 = 0.5 * 0.5 * np.log((1.0 - e0) / e0)
    assert ada.estimator_weights_[0] == pytest.approx(expected_a0, rel=1e-10)
    assert len(ada.staged_decision_function(X)) == len(ada.estimators_)

    # Perfect separable dataset triggers early stop on perfect weak learner
    X_perf = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    y_perf = np.array([0, 0, 1, 1], dtype=np.int64)
    ada_perf = BinaryAdaBoostClassifier(n_estimators=10, max_depth=1).fit(X_perf, y_perf)
    assert ada_perf.early_stopped_ is True
    assert ada_perf.stop_reason_ == "perfect_weak_learner"
    np.testing.assert_array_equal(ada_perf.predict(X_perf), y_perf)

    # Invalid weak learner factory rejection
    class _BadLearner:
        def fit(self, X, y, sample_weight=None):
            return self

        def predict(self, X):
            return np.full(len(X), 99)  # non-binary invalid output

    with pytest.raises(ValueError, match="Invalid weak learner"):
        BinaryAdaBoostClassifier(n_estimators=5, weak_learner_factory=lambda _s: _BadLearner()).fit(X, y)

    out = tmp_path / "ada.json"
    ada.save(out)
    ada_rel = BinaryAdaBoostClassifier.load(out)
    np.testing.assert_allclose(ada_rel.decision_function(X), ada.decision_function(X), atol=1e-12)


def test_gradient_boosting_residuals_negative_gradients_early_stopping_and_serialization(tmp_path: Path) -> None:
    # Verify negative gradient exact identity y - p
    yt = np.array([0.0, 1.0, 1.0, 0.0])
    pr = np.array([0.2, 0.7, 0.4, 0.9])
    np.testing.assert_allclose(compute_negative_gradient(yt, pr), yt - pr)

    X, y_reg = make_regression(n_samples=160, n_features=6, n_informative=4, noise=2.0, random_state=25)
    X_tr, X_dv = X[:110], X[110:]
    y_tr, y_dv = y_reg[:110], y_reg[110:]

    gbr = GradientBoostingRegressor(
        n_estimators=30, learning_rate=0.1, max_depth=2, min_samples_leaf=5, early_stopping_rounds=5, random_state=25
    ).fit(X_tr, y_tr, X_dev=X_dv, y_dev=y_dv)
    assert gbr.init_prediction_ == pytest.approx(float(np.mean(y_tr)))
    assert len(gbr.estimators_) == gbr.best_iteration_
    stages = gbr.staged_predict(X_dv)
    assert len(stages) == len(gbr.estimators_)
    np.testing.assert_allclose(stages[-1], gbr.predict(X_dv), atol=1e-12)

    y_c = (y_reg > np.median(y_reg)).astype(np.int64)
    gbc_newton = GradientBoostingClassifier(
        n_estimators=25, learning_rate=0.1, max_depth=2, leaf_update="newton", early_stopping_rounds=5, random_state=25
    ).fit(X_tr, y_c[:110], X_dev=X_dv, y_dev=y_c[110:])
    gbc_fo = GradientBoostingClassifier(
        n_estimators=25, learning_rate=0.1, max_depth=2, leaf_update="first_order", random_state=25
    ).fit(X_tr, y_c[:110])
    probs_n = gbc_newton.predict_proba(X_dv)
    assert np.all((probs_n >= 0.0) & (probs_n <= 1.0))
    assert len(gbc_fo.estimators_) == 25

    out_r = tmp_path / "gbr.json"
    out_c = tmp_path / "gbc.json"
    gbr.save(out_r)
    gbc_newton.save(out_c)
    np.testing.assert_allclose(GradientBoostingRegressor.load(out_r).predict(X_dv), gbr.predict(X_dv), atol=1e-12)
    np.testing.assert_allclose(GradientBoostingClassifier.load(out_c).predict_proba(X_dv), probs_n, atol=1e-12)
