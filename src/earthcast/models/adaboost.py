"""Binary discrete AdaBoost classifier (SAMME.R/SAMME-free signed margin variant) in NumPy."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.models.decision_tree import DecisionTreeClassifier
from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


class BinaryAdaBoostClassifier:
    """Binary AdaBoost classifier using custom weighted CART decision trees/stumps.

    Targets ``{0, 1}`` are mapped internally to signed labels ``{-1, +1}``.
    At stage ``m``, with normalized sample weights ``w`` and weighted error ``e_m``:

        alpha_m = learning_rate * 0.5 * log((1 - e_m) / e_m)
        w_i <- w_i * exp(-alpha_m * y_i * h_m(x_i))

    Note: ``decision_function(X)`` returns raw weighted ensemble margins, not
    calibrated event probabilities.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 50,
        learning_rate: float = 0.5,
        max_depth: int = 1,
        min_samples_leaf: int = 1,
        max_bins: int | None = None,
        random_state: int | None = 42,
        weak_learner_factory: Callable[[int], Any] | None = None,
    ) -> None:
        if int(n_estimators) < 1:
            raise ValueError(f"n_estimators must be >= 1; got {n_estimators}.")
        if not np.isfinite(learning_rate) or float(learning_rate) <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0; got {learning_rate}.")
        if int(max_depth) < 1:
            raise ValueError(f"max_depth must be >= 1; got {max_depth}.")
        if weak_learner_factory is not None and not callable(weak_learner_factory):
            raise ValueError("weak_learner_factory must be callable or None.")

        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_bins = max_bins
        self.random_state = random_state
        self.weak_learner_factory = weak_learner_factory

        self.estimators_: list[DecisionTreeClassifier] = []
        self.estimator_weights_: np.ndarray = np.empty(0, dtype=np.float64)
        self.estimator_errors_: np.ndarray = np.empty(0, dtype=np.float64)
        self.training_error_history_: list[float] = []
        self.early_stopped_: bool = False
        self.stop_reason_: str = "not_fitted"
        self.majority_sign_: float = -1.0
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.feature_importances_: np.ndarray | None = None
        self.fit_duration_sec_: float = 0.0
        self.metadata_: dict[str, Any] = {}

    @property
    def is_fitted_(self) -> bool:
        return self.n_features_in_ is not None and self.stop_reason_ != "not_fitted"

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BinaryAdaBoostClassifier:
        t0 = time.perf_counter()
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        n_samples, n_features = X_arr.shape
        y_raw = np.asarray(y)
        if y_raw.ndim != 1 or y_raw.shape[0] != n_samples:
            raise ValueError(f"y must be 1D of length {n_samples}; got {y_raw.shape}.")
        try:
            y_f = y_raw.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("y must contain numeric binary labels {0, 1}.") from exc
        if not np.isfinite(y_f).all() or not np.isin(y_f, [0.0, 1.0]).all():
            raise ValueError("BinaryAdaBoostClassifier requires binary labels in {0, 1}.")
        y_bin = y_f.astype(np.int64)
        if len(np.unique(y_bin)) < 2:
            raise ValueError("Training y must contain both classes 0 and 1.")

        resolved_names = explicit_names if explicit_names is not None else inferred_names
        if resolved_names is not None and len(resolved_names) != n_features:
            raise ValueError("feature_names length does not match X columns.")

        y_signed = np.where(y_bin == 1, 1.0, -1.0)
        self.majority_sign_ = 1.0 if float(np.mean(y_bin)) >= 0.5 else -1.0

        w = np.full(n_samples, 1.0 / float(n_samples), dtype=np.float64)
        rng = np.random.default_rng(self.random_state)

        self.estimators_ = []
        alphas: list[float] = []
        errors: list[float] = []
        self.training_error_history_ = []
        self.early_stopped_ = False
        self.stop_reason_ = "completed_n_estimators"

        agg_margin = np.zeros(n_samples, dtype=np.float64)

        for _ in range(self.n_estimators):
            seed_m = int(rng.integers(0, 2**31 - 1))
            if self.weak_learner_factory is not None:
                est = self.weak_learner_factory(seed_m)
                if not hasattr(est, "fit") or not hasattr(est, "predict"):
                    raise ValueError("Invalid weak learner: must implement fit and predict.")
                est.fit(X_arr, y_bin, sample_weight=w)
            else:
                est = DecisionTreeClassifier(
                    criterion="gini",
                    max_depth=self.max_depth,
                    min_samples_leaf=self.min_samples_leaf,
                    max_bins=self.max_bins,
                    random_state=seed_m,
                ).fit(X_arr, y_bin, sample_weight=w, feature_names=resolved_names)

            preds = np.asarray(est.predict(X_arr))
            if preds.shape != (n_samples,) or not np.isin(preds, [0, 1]).all():
                raise ValueError("Invalid weak learner: predict must return binary {0, 1} labels.")
            preds_bin = preds.astype(np.int64)
            err_m = float(np.sum(w * (preds_bin != y_bin)))

            if not np.isfinite(err_m):
                raise ValueError("Weak learner produced non-finite weighted error.")

            if err_m >= 0.5 - 1e-12:
                self.early_stopped_ = True
                self.stop_reason_ = (
                    "no_better_than_random_learner"
                    if len(self.estimators_) == 0
                    else "weak_learner_error_ge_0.5"
                )
                break

            clipped_err = float(np.clip(err_m, 1e-12, 0.5 - 1e-12))
            alpha_m = float(self.learning_rate * 0.5 * np.log((1.0 - clipped_err) / clipped_err))

            h_signed = np.where(preds_bin == 1, 1.0, -1.0)
            exponents = np.clip(-alpha_m * y_signed * h_signed, -50.0, 50.0)
            w_new = w * np.exp(exponents)
            w_sum = float(np.sum(w_new))
            if not np.isfinite(w_sum) or w_sum <= 0.0:
                self.early_stopped_ = True
                self.stop_reason_ = "weight_underflow_stop"
                break
            w = w_new / w_sum

            self.estimators_.append(est)
            alphas.append(alpha_m)
            errors.append(err_m)

            agg_margin += alpha_m * h_signed
            train_err = float(np.mean((agg_margin >= 0.0).astype(np.int64) != y_bin))
            self.training_error_history_.append(train_err)

            if err_m <= 1e-12:
                self.early_stopped_ = True
                self.stop_reason_ = "perfect_weak_learner"
                break

        self.estimator_weights_ = np.asarray(alphas, dtype=np.float64)
        self.estimator_errors_ = np.asarray(errors, dtype=np.float64)
        self.n_features_in_ = n_features
        self.n_samples_seen_ = n_samples
        self.feature_names_in_ = resolved_names

        imps = np.zeros(n_features, dtype=np.float64)
        tot_abs_alpha = float(np.sum(np.abs(self.estimator_weights_)))
        if tot_abs_alpha > 0.0:
            for a_m, est in zip(self.estimator_weights_, self.estimators_):
                if getattr(est, "feature_importances_", None) is not None:
                    imps += abs(float(a_m)) * est.feature_importances_
            s = float(np.sum(imps))
            if s > 0.0:
                imps /= s
        self.feature_importances_ = imps
        self.fit_duration_sec_ = time.perf_counter() - t0
        self.metadata_ = dict(metadata) if metadata is not None else {}
        return self

    def staged_decision_function(self, X: pd.DataFrame | ArrayLike) -> list[np.ndarray]:
        """Compute cumulative weighted signed margin after each boosting stage."""
        if not self.is_fitted_:
            raise NotFittedError("BinaryAdaBoostClassifier must be fitted before prediction.")
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        n = X_arr.shape[0]
        if len(self.estimators_) == 0:
            return [np.full(n, 1e-6 * self.majority_sign_, dtype=np.float64)]
        stages: list[np.ndarray] = []
        acc = np.zeros(n, dtype=np.float64)
        for a_m, est in zip(self.estimator_weights_, self.estimators_):
            preds = np.asarray(est.predict(X_arr), dtype=np.int64)
            h_signed = np.where(preds == 1, 1.0, -1.0)
            acc = acc + float(a_m) * h_signed
            stages.append(acc.copy())
        return stages

    def decision_function(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Compute uncalibrated ensemble signed margins (positive => class 1)."""
        return self.staged_decision_function(X)[-1]

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        return (self.decision_function(X) >= 0.0).astype(np.int64)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("BinaryAdaBoostClassifier must be fitted before serialization.")
        for est in self.estimators_:
            if not hasattr(est, "to_state"):
                raise ValueError("Custom weak learners without to_state() cannot be JSON-serialized.")
        return {
            "class_name": "BinaryAdaBoostClassifier",
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_bins": self.max_bins,
            "random_state": self.random_state,
            "estimator_weights": self.estimator_weights_.tolist(),
            "estimator_errors": self.estimator_errors_.tolist(),
            "training_error_history": self.training_error_history_,
            "early_stopped": self.early_stopped_,
            "stop_reason": self.stop_reason_,
            "majority_sign": self.majority_sign_,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "fit_duration_sec": self.fit_duration_sec_,
            "metadata": self.metadata_,
            "estimators": [est.to_state() for est in self.estimators_],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> BinaryAdaBoostClassifier:
        model = cls(
            n_estimators=int(state["n_estimators"]),
            learning_rate=float(state["learning_rate"]),
            max_depth=int(state["max_depth"]),
            min_samples_leaf=int(state["min_samples_leaf"]),
            max_bins=state["max_bins"],
            random_state=state["random_state"],
        )
        model.estimators_ = [DecisionTreeClassifier.from_state(s) for s in state["estimators"]]
        model.estimator_weights_ = np.asarray(state["estimator_weights"], dtype=np.float64)
        model.estimator_errors_ = np.asarray(state["estimator_errors"], dtype=np.float64)
        model.training_error_history_ = [float(v) for v in state["training_error_history"]]
        model.early_stopped_ = bool(state["early_stopped"])
        model.stop_reason_ = str(state["stop_reason"])
        model.majority_sign_ = float(state.get("majority_sign", -1.0))
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.fit_duration_sec_ = float(state.get("fit_duration_sec", 0.0))
        model.metadata_ = dict(state.get("metadata", {}))

        imps = np.zeros(model.n_features_in_, dtype=np.float64)
        tot_abs = float(np.sum(np.abs(model.estimator_weights_)))
        if tot_abs > 0.0:
            for a_m, est in zip(model.estimator_weights_, model.estimators_):
                if est.feature_importances_ is not None:
                    imps += abs(float(a_m)) * est.feature_importances_
            s = float(np.sum(imps))
            if s > 0.0:
                imps /= s
        model.feature_importances_ = imps
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> BinaryAdaBoostClassifier:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
