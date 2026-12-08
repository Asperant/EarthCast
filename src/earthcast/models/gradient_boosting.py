"""Gradient Boosting Regressor and Binary Classifier implemented from scratch in NumPy."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.models.decision_tree import DecisionTreeRegressor
from earthcast.models.logistic_regression import stable_sigmoid
from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


def compute_negative_gradient(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Compute negative gradient ``y - p`` of binary cross-entropy loss w.r.t. log-odds."""
    return np.asarray(y_true, dtype=np.float64) - np.asarray(probs, dtype=np.float64)


def _binary_log_loss(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-15, 1.0 - 1e-15)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


class GradientBoostingRegressor:
    """First-order squared-error gradient boosted regression trees."""

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 5,
        subsample: float = 1.0,
        max_features: int | float | str | None = None,
        max_bins: int | None = None,
        early_stopping_rounds: int | None = None,
        tol: float = 1e-6,
        random_state: int | None = 42,
    ) -> None:
        if int(n_estimators) < 1:
            raise ValueError(f"n_estimators must be >= 1; got {n_estimators}.")
        if not np.isfinite(learning_rate) or float(learning_rate) <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0; got {learning_rate}.")
        if not np.isfinite(subsample) or not (0.0 < float(subsample) <= 1.0):
            raise ValueError(f"subsample must lie in (0, 1]; got {subsample}.")
        if early_stopping_rounds is not None and int(early_stopping_rounds) < 1:
            raise ValueError("early_stopping_rounds must be >= 1 or None.")

        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.max_features = max_features
        self.max_bins = max_bins
        self.early_stopping_rounds = int(early_stopping_rounds) if early_stopping_rounds is not None else None
        self.tol = float(tol)
        self.random_state = random_state

        self.init_prediction_: float = 0.0
        self.estimators_: list[DecisionTreeRegressor] = []
        self.train_loss_history_: list[float] = []
        self.dev_loss_history_: list[float] = []
        self.best_iteration_: int = 0
        self.early_stopped_: bool = False
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.feature_importances_: np.ndarray | None = None
        self.fit_duration_sec_: float = 0.0
        self.metadata_: dict[str, Any] = {}

    @property
    def is_fitted_(self) -> bool:
        return self.n_features_in_ is not None

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        X_dev: pd.DataFrame | ArrayLike | None = None,
        y_dev: ArrayLike | None = None,
        feature_names: tuple[str, ...] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GradientBoostingRegressor:
        t0 = time.perf_counter()
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        y_arr = np.asarray(y, dtype=np.float64)
        n_samples, n_features = X_arr.shape
        if y_arr.ndim != 1 or y_arr.shape[0] != n_samples or not np.isfinite(y_arr).all():
            raise ValueError("y must be a finite 1D array matching X rows.")
        resolved_names = explicit_names if explicit_names is not None else inferred_names
        if resolved_names is not None and len(resolved_names) != n_features:
            raise ValueError("feature_names length does not match X columns.")

        has_dev = X_dev is not None and y_dev is not None
        if (X_dev is None) != (y_dev is None):
            raise ValueError("Both X_dev and y_dev must be supplied together.")
        if has_dev:
            X_dev_arr, _ = _coerce_feature_matrix(
                X_dev,  # type: ignore[arg-type]
                expected_feature_names=resolved_names if isinstance(X_dev, pd.DataFrame) else None,
                expected_n_features=n_features,
            )
            y_dev_arr = np.asarray(y_dev, dtype=np.float64)
            if y_dev_arr.ndim != 1 or y_dev_arr.shape[0] != X_dev_arr.shape[0] or not np.isfinite(y_dev_arr).all():
                raise ValueError("y_dev must be a finite 1D array matching X_dev rows.")
        else:
            X_dev_arr = None
            y_dev_arr = None

        self.init_prediction_ = float(np.mean(y_arr))
        F_tr = np.full(n_samples, self.init_prediction_, dtype=np.float64)
        F_dev = np.full(X_dev_arr.shape[0], self.init_prediction_, dtype=np.float64) if X_dev_arr is not None else None

        rng = np.random.default_rng(self.random_state)
        sub_n = max(1, int(np.round(self.subsample * n_samples)))

        all_estimators: list[DecisionTreeRegressor] = []
        self.train_loss_history_ = []
        self.dev_loss_history_ = []
        self.early_stopped_ = False
        best_dev_loss = float("inf")
        best_iter = 0
        no_improve = 0

        for m in range(1, self.n_estimators + 1):
            residuals = y_arr - F_tr
            seed_m = int(rng.integers(0, 2**31 - 1))
            if self.subsample < 1.0:
                sub_idx = rng.choice(n_samples, size=sub_n, replace=False)
                X_fit, r_fit = X_arr[sub_idx], residuals[sub_idx]
            else:
                X_fit, r_fit = X_arr, residuals

            tree = DecisionTreeRegressor(
                criterion="squared_error",
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                max_bins=self.max_bins,
                random_state=seed_m,
            ).fit(X_fit, r_fit, feature_names=resolved_names)
            all_estimators.append(tree)

            F_tr = F_tr + self.learning_rate * tree.predict(X_arr)
            tr_mse = float(np.mean((y_arr - F_tr) ** 2))
            self.train_loss_history_.append(tr_mse)

            if X_dev_arr is not None and y_dev_arr is not None and F_dev is not None:
                F_dev = F_dev + self.learning_rate * tree.predict(X_dev_arr)
                dev_mse = float(np.mean((y_dev_arr - F_dev) ** 2))
                self.dev_loss_history_.append(dev_mse)
                if dev_mse < best_dev_loss - self.tol:
                    best_dev_loss = dev_mse
                    best_iter = m
                    no_improve = 0
                else:
                    no_improve += 1
                    if self.early_stopping_rounds is not None and no_improve >= self.early_stopping_rounds:
                        self.early_stopped_ = True
                        break

        if has_dev and best_iter > 0 and self.early_stopping_rounds is not None:
            self.best_iteration_ = best_iter
            self.estimators_ = all_estimators[:best_iter]
        else:
            self.best_iteration_ = len(all_estimators)
            self.estimators_ = all_estimators

        imps = np.zeros(n_features, dtype=np.float64)
        for est in self.estimators_:
            if est.feature_importances_ is not None:
                imps += est.feature_importances_
        s = float(np.sum(imps))
        self.feature_importances_ = imps / s if s > 0.0 else imps
        self.n_features_in_ = n_features
        self.n_samples_seen_ = n_samples
        self.feature_names_in_ = resolved_names
        self.fit_duration_sec_ = time.perf_counter() - t0
        self.metadata_ = dict(metadata) if metadata is not None else {}
        return self

    def staged_predict(self, X: pd.DataFrame | ArrayLike) -> list[np.ndarray]:
        if not self.is_fitted_:
            raise NotFittedError("GradientBoostingRegressor must be fitted before predict.")
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        cur = np.full(X_arr.shape[0], self.init_prediction_, dtype=np.float64)
        stages: list[np.ndarray] = []
        for est in self.estimators_:
            cur = cur + self.learning_rate * est.predict(X_arr)
            stages.append(cur.copy())
        return stages if stages else [cur]

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        return self.staged_predict(X)[-1]

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("GradientBoostingRegressor must be fitted before serialization.")
        return {
            "class_name": "GradientBoostingRegressor",
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "subsample": self.subsample,
            "max_features": self.max_features,
            "max_bins": self.max_bins,
            "early_stopping_rounds": self.early_stopping_rounds,
            "tol": self.tol,
            "random_state": self.random_state,
            "init_prediction": self.init_prediction_,
            "best_iteration": self.best_iteration_,
            "early_stopped": self.early_stopped_,
            "train_loss_history": self.train_loss_history_,
            "dev_loss_history": self.dev_loss_history_,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "fit_duration_sec": self.fit_duration_sec_,
            "metadata": self.metadata_,
            "estimators": [est.to_state() for est in self.estimators_],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> GradientBoostingRegressor:
        model = cls(
            n_estimators=int(state["n_estimators"]),
            learning_rate=float(state["learning_rate"]),
            max_depth=int(state["max_depth"]),
            min_samples_split=int(state["min_samples_split"]),
            min_samples_leaf=int(state["min_samples_leaf"]),
            subsample=float(state["subsample"]),
            max_features=state["max_features"],
            max_bins=state["max_bins"],
            early_stopping_rounds=state["early_stopping_rounds"],
            tol=float(state["tol"]),
            random_state=state["random_state"],
        )
        model.init_prediction_ = float(state["init_prediction"])
        model.estimators_ = [DecisionTreeRegressor.from_state(s) for s in state["estimators"]]
        model.best_iteration_ = int(state["best_iteration"])
        model.early_stopped_ = bool(state["early_stopped"])
        model.train_loss_history_ = [float(v) for v in state["train_loss_history"]]
        model.dev_loss_history_ = [float(v) for v in state["dev_loss_history"]]
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.fit_duration_sec_ = float(state.get("fit_duration_sec", 0.0))
        model.metadata_ = dict(state.get("metadata", {}))

        imps = np.zeros(model.n_features_in_, dtype=np.float64)
        for est in model.estimators_:
            if est.feature_importances_ is not None:
                imps += est.feature_importances_
        s = float(np.sum(imps))
        model.feature_importances_ = imps / s if s > 0.0 else imps
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> GradientBoostingRegressor:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))


class GradientBoostingClassifier:
    """Binary cross-entropy gradient boosted trees with first-order or Newton leaf updates.

    Fits regression weak learners to negative gradients ``y - p`` of binary log-loss.
    When ``leaf_update="newton"`` (default), leaf values are refined via one-step
    Newton-Raphson second-order updates ``sum(y - p) / (sum(p * (1 - p)) + 1e-12)``
    clipped to ``[-10, 10]``; when ``leaf_update="first_order"``, raw leaf mean
    negative-gradients are used directly.
    """

    VALID_LEAF_UPDATES = ("newton", "first_order")

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        min_samples_split: int = 2,
        min_samples_leaf: int = 5,
        subsample: float = 1.0,
        max_features: int | float | str | None = None,
        max_bins: int | None = None,
        leaf_update: str = "newton",
        early_stopping_rounds: int | None = None,
        tol: float = 1e-6,
        random_state: int | None = 42,
    ) -> None:
        if int(n_estimators) < 1:
            raise ValueError(f"n_estimators must be >= 1; got {n_estimators}.")
        if not np.isfinite(learning_rate) or float(learning_rate) <= 0.0:
            raise ValueError(f"learning_rate must be finite and > 0; got {learning_rate}.")
        if not np.isfinite(subsample) or not (0.0 < float(subsample) <= 1.0):
            raise ValueError(f"subsample must lie in (0, 1]; got {subsample}.")
        if leaf_update not in self.VALID_LEAF_UPDATES:
            raise ValueError(
                f"leaf_update must be one of {self.VALID_LEAF_UPDATES}; got '{leaf_update}'."
            )
        if early_stopping_rounds is not None and int(early_stopping_rounds) < 1:
            raise ValueError("early_stopping_rounds must be >= 1 or None.")

        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.subsample = float(subsample)
        self.max_features = max_features
        self.max_bins = max_bins
        self.leaf_update = leaf_update
        self.early_stopping_rounds = int(early_stopping_rounds) if early_stopping_rounds is not None else None
        self.tol = float(tol)
        self.random_state = random_state

        self.init_log_odds_: float = 0.0
        self.classes_: np.ndarray = np.array([0, 1], dtype=np.int64)
        self.estimators_: list[DecisionTreeRegressor] = []
        self.train_loss_history_: list[float] = []
        self.dev_loss_history_: list[float] = []
        self.best_iteration_: int = 0
        self.early_stopped_: bool = False
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.feature_importances_: np.ndarray | None = None
        self.fit_duration_sec_: float = 0.0
        self.metadata_: dict[str, Any] = {}

    @property
    def is_fitted_(self) -> bool:
        return self.n_features_in_ is not None

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        X_dev: pd.DataFrame | ArrayLike | None = None,
        y_dev: ArrayLike | None = None,
        feature_names: tuple[str, ...] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> GradientBoostingClassifier:
        t0 = time.perf_counter()
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        y_raw = np.asarray(y)
        n_samples, n_features = X_arr.shape
        if y_raw.ndim != 1 or y_raw.shape[0] != n_samples:
            raise ValueError("y must be a 1D array matching X rows.")
        y_f = y_raw.astype(np.float64)
        if not np.isfinite(y_f).all() or not np.isin(y_f, [0.0, 1.0]).all():
            raise ValueError("GradientBoostingClassifier requires binary targets in {0, 1}.")
        y_bin = y_f.astype(np.float64)

        resolved_names = explicit_names if explicit_names is not None else inferred_names
        if resolved_names is not None and len(resolved_names) != n_features:
            raise ValueError("feature_names length does not match X columns.")

        has_dev = X_dev is not None and y_dev is not None
        if (X_dev is None) != (y_dev is None):
            raise ValueError("Both X_dev and y_dev must be supplied together.")
        if has_dev:
            X_dev_arr, _ = _coerce_feature_matrix(
                X_dev,  # type: ignore[arg-type]
                expected_feature_names=resolved_names if isinstance(X_dev, pd.DataFrame) else None,
                expected_n_features=n_features,
            )
            y_dev_arr = np.asarray(y_dev, dtype=np.float64)
            if (
                y_dev_arr.ndim != 1
                or y_dev_arr.shape[0] != X_dev_arr.shape[0]
                or not np.isfinite(y_dev_arr).all()
                or not np.isin(y_dev_arr, [0.0, 1.0]).all()
            ):
                raise ValueError("y_dev must contain binary {0, 1} labels matching X_dev rows.")
        else:
            X_dev_arr = None
            y_dev_arr = None

        p_bar = float(np.clip(np.mean(y_bin), 1e-7, 1.0 - 1e-7))
        self.init_log_odds_ = float(np.log(p_bar / (1.0 - p_bar)))
        F_tr = np.full(n_samples, self.init_log_odds_, dtype=np.float64)
        F_dev = np.full(X_dev_arr.shape[0], self.init_log_odds_, dtype=np.float64) if X_dev_arr is not None else None

        rng = np.random.default_rng(self.random_state)
        sub_n = max(1, int(np.round(self.subsample * n_samples)))

        all_estimators: list[DecisionTreeRegressor] = []
        self.train_loss_history_ = []
        self.dev_loss_history_ = []
        self.early_stopped_ = False
        best_dev_loss = float("inf")
        best_iter = 0
        no_improve = 0

        for m in range(1, self.n_estimators + 1):
            p_tr = stable_sigmoid(F_tr)
            neg_grad = compute_negative_gradient(y_bin, p_tr)

            seed_m = int(rng.integers(0, 2**31 - 1))
            if self.subsample < 1.0:
                sub_idx = rng.choice(n_samples, size=sub_n, replace=False)
                X_fit, ng_fit, p_fit = X_arr[sub_idx], neg_grad[sub_idx], p_tr[sub_idx]
            else:
                X_fit, ng_fit, p_fit = X_arr, neg_grad, p_tr

            tree = DecisionTreeRegressor(
                criterion="squared_error",
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                max_bins=self.max_bins,
                random_state=seed_m,
            ).fit(X_fit, ng_fit, feature_names=resolved_names)

            if self.leaf_update == "newton":
                leaf_ids = tree.apply(X_fit)
                hess = p_fit * (1.0 - p_fit)
                for nd in tree.nodes_:
                    if nd.is_leaf:
                        mask = leaf_ids == nd.node_id
                        if np.any(mask):
                            num = float(np.sum(ng_fit[mask]))
                            den = float(np.sum(hess[mask]))
                            nd.value[0] = float(np.clip(num / (den + 1e-12), -10.0, 10.0))

            all_estimators.append(tree)
            F_tr = F_tr + self.learning_rate * tree.predict(X_arr)
            tr_loss = _binary_log_loss(y_bin, stable_sigmoid(F_tr))
            self.train_loss_history_.append(tr_loss)

            if X_dev_arr is not None and y_dev_arr is not None and F_dev is not None:
                F_dev = F_dev + self.learning_rate * tree.predict(X_dev_arr)
                dev_loss = _binary_log_loss(y_dev_arr, stable_sigmoid(F_dev))
                self.dev_loss_history_.append(dev_loss)
                if dev_loss < best_dev_loss - self.tol:
                    best_dev_loss = dev_loss
                    best_iter = m
                    no_improve = 0
                else:
                    no_improve += 1
                    if self.early_stopping_rounds is not None and no_improve >= self.early_stopping_rounds:
                        self.early_stopped_ = True
                        break

        if has_dev and best_iter > 0 and self.early_stopping_rounds is not None:
            self.best_iteration_ = best_iter
            self.estimators_ = all_estimators[:best_iter]
        else:
            self.best_iteration_ = len(all_estimators)
            self.estimators_ = all_estimators

        imps = np.zeros(n_features, dtype=np.float64)
        for est in self.estimators_:
            if est.feature_importances_ is not None:
                imps += est.feature_importances_
        s = float(np.sum(imps))
        self.feature_importances_ = imps / s if s > 0.0 else imps
        self.n_features_in_ = n_features
        self.n_samples_seen_ = n_samples
        self.feature_names_in_ = resolved_names
        self.fit_duration_sec_ = time.perf_counter() - t0
        self.metadata_ = dict(metadata) if metadata is not None else {}
        return self

    def staged_predict_proba(self, X: pd.DataFrame | ArrayLike) -> list[np.ndarray]:
        if not self.is_fitted_:
            raise NotFittedError("GradientBoostingClassifier must be fitted before predict_proba.")
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        cur = np.full(X_arr.shape[0], self.init_log_odds_, dtype=np.float64)
        stages: list[np.ndarray] = []
        for est in self.estimators_:
            cur = cur + self.learning_rate * est.predict(X_arr)
            stages.append(stable_sigmoid(cur))
        return stages if stages else [stable_sigmoid(cur)]

    def predict_proba(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Return positive-class probability vector P(y=1 | x) matching LogisticRegression API."""
        return self.staged_predict_proba(X)[-1]

    def predict_proba_matrix(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Return (n_samples, 2) probability matrix [P(y=0), P(y=1)]."""
        p1 = self.predict_proba(X)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame | ArrayLike, *, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= float(threshold)).astype(np.int64)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("GradientBoostingClassifier must be fitted before serialization.")
        return {
            "class_name": "GradientBoostingClassifier",
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "subsample": self.subsample,
            "max_features": self.max_features,
            "max_bins": self.max_bins,
            "leaf_update": self.leaf_update,
            "early_stopping_rounds": self.early_stopping_rounds,
            "tol": self.tol,
            "random_state": self.random_state,
            "init_log_odds": self.init_log_odds_,
            "best_iteration": self.best_iteration_,
            "early_stopped": self.early_stopped_,
            "train_loss_history": self.train_loss_history_,
            "dev_loss_history": self.dev_loss_history_,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "fit_duration_sec": self.fit_duration_sec_,
            "metadata": self.metadata_,
            "estimators": [est.to_state() for est in self.estimators_],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> GradientBoostingClassifier:
        model = cls(
            n_estimators=int(state["n_estimators"]),
            learning_rate=float(state["learning_rate"]),
            max_depth=int(state["max_depth"]),
            min_samples_split=int(state["min_samples_split"]),
            min_samples_leaf=int(state["min_samples_leaf"]),
            subsample=float(state["subsample"]),
            max_features=state["max_features"],
            max_bins=state["max_bins"],
            leaf_update=str(state["leaf_update"]),
            early_stopping_rounds=state["early_stopping_rounds"],
            tol=float(state["tol"]),
            random_state=state["random_state"],
        )
        model.init_log_odds_ = float(state["init_log_odds"])
        model.estimators_ = [DecisionTreeRegressor.from_state(s) for s in state["estimators"]]
        model.best_iteration_ = int(state["best_iteration"])
        model.early_stopped_ = bool(state["early_stopped"])
        model.train_loss_history_ = [float(v) for v in state["train_loss_history"]]
        model.dev_loss_history_ = [float(v) for v in state["dev_loss_history"]]
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.fit_duration_sec_ = float(state.get("fit_duration_sec", 0.0))
        model.metadata_ = dict(state.get("metadata", {}))

        imps = np.zeros(model.n_features_in_, dtype=np.float64)
        for est in model.estimators_:
            if est.feature_importances_ is not None:
                imps += est.feature_importances_
        s = float(np.sum(imps))
        model.feature_importances_ = imps / s if s > 0.0 else imps
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> GradientBoostingClassifier:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
