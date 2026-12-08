"""Bagging Regressor and Classifier using custom CART decision trees in NumPy."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.models.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor
from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


def _resolve_bootstrap_size(max_samples: int | float, n_samples: int) -> int:
    if isinstance(max_samples, bool):
        raise ValueError("max_samples cannot be a boolean.")
    if isinstance(max_samples, (int, np.integer)):
        ms = int(max_samples)
        if ms < 1 or ms > n_samples:
            raise ValueError(f"Integer max_samples must lie in [1, {n_samples}]; got {ms}.")
        return ms
    if isinstance(max_samples, (float, np.floating)):
        frac = float(max_samples)
        if not np.isfinite(frac) or not (0.0 < frac <= 1.0):
            raise ValueError(f"Float max_samples must lie in (0, 1]; got {frac}.")
        return max(1, int(np.round(frac * n_samples)))
    raise ValueError(f"Unsupported max_samples type: {type(max_samples).__name__}.")


class _BaseBaggingEnsemble:
    """Shared bootstrap sampling, OOB accounting, diagnostics, and JSON serialization."""

    def __init__(
        self,
        *,
        n_estimators: int = 25,
        max_samples: int | float = 1.0,
        bootstrap: bool = True,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        criterion: str = "squared_error",
        max_bins: int | None = None,
        oob_score: bool = True,
        random_state: int | None = 42,
    ) -> None:
        if int(n_estimators) < 1:
            raise ValueError(f"n_estimators must be >= 1; got {n_estimators}.")
        self.n_estimators = int(n_estimators)
        self.max_samples = max_samples
        self.bootstrap = bool(bootstrap)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.criterion = criterion
        self.max_bins = max_bins
        self.oob_score = bool(oob_score)
        self.random_state = random_state

        self.estimators_: list[Any] = []
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.feature_importances_: np.ndarray | None = None
        self.oob_coverage_: float = 0.0
        self.mean_unique_bootstrap_fraction_: float = 1.0
        self.oob_score_: float = float("nan")
        self.mean_tree_depth_: float = 0.0
        self.mean_n_leaves_: float = 0.0
        self.mean_n_nodes_: float = 0.0
        self.fit_duration_sec_: float = 0.0
        self.metadata_: dict[str, Any] = {}

    @property
    def is_fitted_(self) -> bool:
        return len(self.estimators_) > 0 and self.n_features_in_ is not None

    def _finalize_tree_stats(self, n_features: int) -> None:
        imps = np.zeros(n_features, dtype=np.float64)
        depths = []
        leaves = []
        nodes = []
        for est in self.estimators_:
            if est.feature_importances_ is not None:
                imps += est.feature_importances_
            depths.append(est.tree_depth_)
            leaves.append(est.n_leaves_)
            nodes.append(est.n_nodes_)
        imps /= float(len(self.estimators_))
        s = float(np.sum(imps))
        self.feature_importances_ = imps / s if s > 0.0 else imps
        self.mean_tree_depth_ = float(np.mean(depths))
        self.mean_n_leaves_ = float(np.mean(leaves))
        self.mean_n_nodes_ = float(np.mean(nodes))

    def save(self, path: Path | str) -> Path:
        if not self.is_fitted_:
            raise NotFittedError(f"{type(self).__name__} must be fitted before saving.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")  # type: ignore[attr-defined]
        return target


class BaggingRegressor(_BaseBaggingEnsemble):
    """Bootstrap aggregating regressor over custom CART regression trees."""

    def __init__(
        self,
        *,
        n_estimators: int = 25,
        max_samples: int | float = 1.0,
        bootstrap: bool = True,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        criterion: str = "squared_error",
        max_bins: int | None = None,
        oob_score: bool = True,
        random_state: int | None = 42,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_samples=max_samples,
            bootstrap=bootstrap,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            criterion=criterion,
            max_bins=max_bins,
            oob_score=oob_score,
            random_state=random_state,
        )
        self.oob_prediction_: np.ndarray | None = None
        self.mean_pairwise_tree_corr_: float = float("nan")

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BaggingRegressor:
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

        n_boot = _resolve_bootstrap_size(self.max_samples, n_samples)
        rng = np.random.default_rng(self.random_state)

        self.estimators_ = []
        oob_sum = np.zeros(n_samples, dtype=np.float64)
        oob_cnt = np.zeros(n_samples, dtype=np.int64)
        uniq_fracs = []
        all_mask = np.ones(n_samples, dtype=bool)

        for _ in range(self.n_estimators):
            tree_seed = int(rng.integers(0, 2**31 - 1))
            if self.bootstrap:
                boot_idx = rng.integers(0, n_samples, size=n_boot, dtype=np.int64)
            else:
                boot_idx = rng.choice(n_samples, size=n_boot, replace=False).astype(np.int64)

            in_bag = np.zeros(n_samples, dtype=bool)
            in_bag[boot_idx] = True
            uniq_fracs.append(float(np.sum(in_bag) / n_samples))

            tree = DecisionTreeRegressor(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                max_bins=self.max_bins,
                random_state=tree_seed,
            ).fit(X_arr[boot_idx], y_arr[boot_idx], feature_names=resolved_names)
            self.estimators_.append(tree)

            if self.oob_score and self.bootstrap:
                oob_mask = all_mask & (~in_bag)
                if np.any(oob_mask):
                    oob_sum[oob_mask] += tree.predict(X_arr[oob_mask])
                    oob_cnt[oob_mask] += 1

        self.n_features_in_ = n_features
        self.n_samples_seen_ = n_samples
        self.feature_names_in_ = resolved_names
        self.mean_unique_bootstrap_fraction_ = float(np.mean(uniq_fracs))
        self._finalize_tree_stats(n_features)

        if self.oob_score and self.bootstrap and np.any(oob_cnt > 0):
            covered = oob_cnt > 0
            oob_pred = np.full(n_samples, np.nan, dtype=np.float64)
            oob_pred[covered] = oob_sum[covered] / oob_cnt[covered]
            self.oob_prediction_ = oob_pred
            self.oob_coverage_ = float(np.mean(covered))
            y_cov = y_arr[covered]
            p_cov = oob_pred[covered]
            denom = float(np.sum((y_cov - np.mean(y_cov)) ** 2))
            self.oob_score_ = (
                float(1.0 - np.sum((y_cov - p_cov) ** 2) / denom) if denom > 0.0 else float("nan")
            )
        else:
            self.oob_prediction_ = None
            self.oob_coverage_ = 0.0
            self.oob_score_ = float("nan")

        self.fit_duration_sec_ = time.perf_counter() - t0
        self.metadata_ = dict(metadata) if metadata is not None else {}
        return self

    def predict_individual(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Return (n_estimators, n_samples) array of individual tree predictions."""
        if not self.is_fitted_:
            raise NotFittedError(f"{type(self).__name__} must be fitted before predict.")
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        return np.vstack([est.predict(X_arr) for est in self.estimators_])

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        return np.mean(self.predict_individual(X), axis=0)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError(f"{type(self).__name__} must be fitted before serialization.")
        return {
            "class_name": type(self).__name__,
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "bootstrap": self.bootstrap,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "criterion": self.criterion,
            "max_bins": self.max_bins,
            "oob_score": self.oob_score,
            "random_state": self.random_state,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "oob_coverage": self.oob_coverage_,
            "oob_score_val": self.oob_score_ if np.isfinite(self.oob_score_) else None,
            "mean_unique_bootstrap_fraction": self.mean_unique_bootstrap_fraction_,
            "fit_duration_sec": self.fit_duration_sec_,
            "metadata": self.metadata_,
            "estimators": [est.to_state() for est in self.estimators_],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> BaggingRegressor:
        model = cls(
            n_estimators=int(state["n_estimators"]),
            max_samples=state["max_samples"],
            bootstrap=bool(state["bootstrap"]),
            max_depth=state["max_depth"],
            min_samples_split=int(state["min_samples_split"]),
            min_samples_leaf=int(state["min_samples_leaf"]),
            max_features=state["max_features"],
            criterion=str(state["criterion"]),
            max_bins=state["max_bins"],
            oob_score=bool(state["oob_score"]),
            random_state=state["random_state"],
        )
        model.estimators_ = [DecisionTreeRegressor.from_state(s) for s in state["estimators"]]
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.oob_coverage_ = float(state.get("oob_coverage", 0.0))
        ov = state.get("oob_score_val")
        model.oob_score_ = float(ov) if ov is not None else float("nan")
        model.mean_unique_bootstrap_fraction_ = float(state.get("mean_unique_bootstrap_fraction", 1.0))
        model.fit_duration_sec_ = float(state.get("fit_duration_sec", 0.0))
        model.metadata_ = dict(state.get("metadata", {}))
        model._finalize_tree_stats(model.n_features_in_)
        return model

    @classmethod
    def load(cls, path: Path | str) -> BaggingRegressor:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))


class BaggingClassifier(_BaseBaggingEnsemble):
    """Bootstrap aggregating binary/multiclass classifier over custom CART trees."""

    def __init__(
        self,
        *,
        n_estimators: int = 25,
        max_samples: int | float = 1.0,
        bootstrap: bool = True,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        criterion: str = "gini",
        max_bins: int | None = None,
        oob_score: bool = True,
        random_state: int | None = 42,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_samples=max_samples,
            bootstrap=bootstrap,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            criterion=criterion,
            max_bins=max_bins,
            oob_score=oob_score,
            random_state=random_state,
        )
        self.classes_: np.ndarray | None = None
        self.n_classes_: int = 0
        self.oob_decision_function_: np.ndarray | None = None

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> BaggingClassifier:
        t0 = time.perf_counter()
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        y_raw = np.asarray(y)
        n_samples, n_features = X_arr.shape
        if y_raw.ndim != 1 or y_raw.shape[0] != n_samples:
            raise ValueError("y must be a 1D array matching X rows.")
        classes, y_enc = np.unique(y_raw, return_inverse=True)
        self.classes_ = classes
        self.n_classes_ = int(len(classes))

        resolved_names = explicit_names if explicit_names is not None else inferred_names
        if resolved_names is not None and len(resolved_names) != n_features:
            raise ValueError("feature_names length does not match X columns.")

        n_boot = _resolve_bootstrap_size(self.max_samples, n_samples)
        rng = np.random.default_rng(self.random_state)

        self.estimators_ = []
        oob_sum = np.zeros((n_samples, self.n_classes_), dtype=np.float64)
        oob_cnt = np.zeros(n_samples, dtype=np.int64)
        uniq_fracs = []
        all_mask = np.ones(n_samples, dtype=bool)

        for _ in range(self.n_estimators):
            tree_seed = int(rng.integers(0, 2**31 - 1))
            if self.bootstrap:
                boot_idx = rng.integers(0, n_samples, size=n_boot, dtype=np.int64)
            else:
                boot_idx = rng.choice(n_samples, size=n_boot, replace=False).astype(np.int64)

            in_bag = np.zeros(n_samples, dtype=bool)
            in_bag[boot_idx] = True
            uniq_fracs.append(float(np.sum(in_bag) / n_samples))

            tree = DecisionTreeClassifier(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                max_bins=self.max_bins,
                random_state=tree_seed,
            ).fit(X_arr[boot_idx], y_enc[boot_idx], feature_names=resolved_names)
            self.estimators_.append(tree)

            if self.oob_score and self.bootstrap:
                oob_mask = all_mask & (~in_bag)
                if np.any(oob_mask):
                    p_oob = tree.predict_proba(X_arr[oob_mask])
                    # Handle rare bootstrap sample missing one class
                    if p_oob.shape[1] == self.n_classes_:
                        oob_sum[oob_mask] += p_oob
                    else:
                        assert tree.classes_ is not None
                        for col_j, cls_val in enumerate(tree.classes_):
                            oob_sum[oob_mask, int(cls_val)] += p_oob[:, col_j]
                    oob_cnt[oob_mask] += 1

        self.n_features_in_ = n_features
        self.n_samples_seen_ = n_samples
        self.feature_names_in_ = resolved_names
        self.mean_unique_bootstrap_fraction_ = float(np.mean(uniq_fracs))
        self._finalize_tree_stats(n_features)

        if self.oob_score and self.bootstrap and np.any(oob_cnt > 0):
            covered = oob_cnt > 0
            oob_probs = np.full((n_samples, self.n_classes_), np.nan, dtype=np.float64)
            oob_probs[covered] = oob_sum[covered] / oob_cnt[covered, None]
            self.oob_decision_function_ = oob_probs
            self.oob_coverage_ = float(np.mean(covered))
            oob_pred_enc = np.argmax(oob_probs[covered], axis=1)
            self.oob_score_ = float(np.mean(oob_pred_enc == y_enc[covered]))
        else:
            self.oob_decision_function_ = None
            self.oob_coverage_ = 0.0
            self.oob_score_ = float("nan")

        self.fit_duration_sec_ = time.perf_counter() - t0
        self.metadata_ = dict(metadata) if metadata is not None else {}
        return self

    def predict_individual_proba(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Return (n_estimators, n_samples, n_classes) array of tree probability estimates."""
        if not self.is_fitted_ or self.classes_ is None:
            raise NotFittedError(f"{type(self).__name__} must be fitted before predict_proba.")
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        n_samples = X_arr.shape[0]
        out = np.zeros((len(self.estimators_), n_samples, self.n_classes_), dtype=np.float64)
        for m, est in enumerate(self.estimators_):
            p = est.predict_proba(X_arr)
            if p.shape[1] == self.n_classes_:
                out[m] = p
            else:
                assert est.classes_ is not None
                for j, cls_idx in enumerate(est.classes_):
                    out[m, :, int(cls_idx)] = p[:, j]
        return out

    def predict_proba(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        return np.mean(self.predict_individual_proba(X), axis=0)

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        probs = self.predict_proba(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(probs, axis=1)]

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_ or self.classes_ is None:
            raise NotFittedError(f"{type(self).__name__} must be fitted before serialization.")
        return {
            "class_name": type(self).__name__,
            "n_estimators": self.n_estimators,
            "max_samples": self.max_samples,
            "bootstrap": self.bootstrap,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "criterion": self.criterion,
            "max_bins": self.max_bins,
            "oob_score": self.oob_score,
            "random_state": self.random_state,
            "classes": [int(c) if isinstance(c, (int, np.integer)) else float(c) for c in self.classes_],
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "oob_coverage": self.oob_coverage_,
            "oob_score_val": self.oob_score_ if np.isfinite(self.oob_score_) else None,
            "mean_unique_bootstrap_fraction": self.mean_unique_bootstrap_fraction_,
            "fit_duration_sec": self.fit_duration_sec_,
            "metadata": self.metadata_,
            "estimators": [est.to_state() for est in self.estimators_],
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> BaggingClassifier:
        model = cls(
            n_estimators=int(state["n_estimators"]),
            max_samples=state["max_samples"],
            bootstrap=bool(state["bootstrap"]),
            max_depth=state["max_depth"],
            min_samples_split=int(state["min_samples_split"]),
            min_samples_leaf=int(state["min_samples_leaf"]),
            max_features=state["max_features"],
            criterion=str(state["criterion"]),
            max_bins=state["max_bins"],
            oob_score=bool(state["oob_score"]),
            random_state=state["random_state"],
        )
        model.classes_ = np.asarray(state["classes"])
        model.n_classes_ = int(len(model.classes_))
        model.estimators_ = [DecisionTreeClassifier.from_state(s) for s in state["estimators"]]
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.oob_coverage_ = float(state.get("oob_coverage", 0.0))
        ov = state.get("oob_score_val")
        model.oob_score_ = float(ov) if ov is not None else float("nan")
        model.mean_unique_bootstrap_fraction_ = float(state.get("mean_unique_bootstrap_fraction", 1.0))
        model.fit_duration_sec_ = float(state.get("fit_duration_sec", 0.0))
        model.metadata_ = dict(state.get("metadata", {}))
        model._finalize_tree_stats(model.n_features_in_)
        return model

    @classmethod
    def load(cls, path: Path | str) -> BaggingClassifier:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
