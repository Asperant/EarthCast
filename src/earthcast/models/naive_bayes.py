"""Gaussian Naive Bayes binary classifier implemented from scratch in NumPy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.classification_metrics import _validate_binary_targets
from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


class GaussianNaiveBayes:
    """Gaussian Naive Bayes with log-space likelihoods and variance smoothing.

    Conditional Independence Note
    -----------------------------
    Assumes features are conditionally independent given the binary class label.
    When engineered meteorological features are strongly correlated (e.g., lags,
    rolling averages, surface vs sea-level pressure), multiplying correlated
    marginal likelihoods double-counts evidence and can yield overconfident
    posterior probabilities near 0 or 1.
    """

    def __init__(self, *, var_smoothing: float = 1e-9, threshold: float = 0.5) -> None:
        if not np.isfinite(var_smoothing) or var_smoothing <= 0.0:
            raise ValueError("var_smoothing must be finite and positive.")
        if not np.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must lie in [0, 1].")
        self.var_smoothing = float(var_smoothing)
        self.threshold = float(threshold)

        self.class_prior_: np.ndarray | None = None
        self.theta_: np.ndarray | None = None
        self.var_: np.ndarray | None = None
        self.epsilon_: float | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None

    @property
    def is_fitted_(self) -> bool:
        return (
            self.class_prior_ is not None
            and self.theta_ is not None
            and self.var_ is not None
        )

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> GaussianNaiveBayes:
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        y_arr = _validate_binary_targets(y)
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError("y length does not match X row count.")
        if len(np.unique(y_arr)) < 2:
            raise ValueError("GaussianNaiveBayes requires both binary classes (0 and 1) in training y.")

        if explicit_names is not None:
            if len(explicit_names) != X_arr.shape[1]:
                raise ValueError("feature_names length does not match X columns.")
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        max_var = float(np.max(np.var(X_arr, axis=0, ddof=0, dtype=np.float64)))
        epsilon = self.var_smoothing * max(max_var, 1e-12)

        priors = np.empty(2, dtype=np.float64)
        thetas = np.empty((2, X_arr.shape[1]), dtype=np.float64)
        variances = np.empty((2, X_arr.shape[1]), dtype=np.float64)

        for c in (0, 1):
            X_c = X_arr[y_arr == c]
            priors[c] = float(len(X_c) / len(y_arr))
            thetas[c] = np.mean(X_c, axis=0, dtype=np.float64)
            variances[c] = np.var(X_c, axis=0, ddof=0, dtype=np.float64) + epsilon

        self.class_prior_ = priors
        self.theta_ = thetas
        self.var_ = variances
        self.epsilon_ = epsilon
        self.n_features_in_ = int(X_arr.shape[1])
        self.n_samples_seen_ = int(X_arr.shape[0])
        self.feature_names_in_ = resolved_names
        return self

    def _joint_log_likelihood(self, X_arr: np.ndarray) -> np.ndarray:
        assert self.class_prior_ is not None and self.theta_ is not None and self.var_ is not None
        jll = np.empty((X_arr.shape[0], 2), dtype=np.float64)
        for c in (0, 1):
            log_prior = float(np.log(self.class_prior_[c]))
            var_c = self.var_[c]
            diff = X_arr - self.theta_[c]
            log_lik = -0.5 * np.sum(np.log(2.0 * np.pi * var_c) + (diff * diff) / var_c, axis=1)
            jll[:, c] = log_prior + log_lik
        return jll

    def predict_proba(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Compute numerically stable posterior probability P(y=1 | x) in log space."""
        if not self.is_fitted_:
            raise NotFittedError("GaussianNaiveBayes must be fitted before predict_proba.")
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        jll = self._joint_log_likelihood(X_arr)
        max_jll = np.max(jll, axis=1, keepdims=True)
        log_norm = max_jll + np.log(np.sum(np.exp(jll - max_jll), axis=1, keepdims=True))
        return np.exp(jll[:, 1] - log_norm[:, 0]).astype(np.float64)

    def predict(
        self, X: pd.DataFrame | ArrayLike, *, threshold: float | None = None
    ) -> np.ndarray:
        thr = self.threshold if threshold is None else float(threshold)
        if not np.isfinite(thr) or not (0.0 <= thr <= 1.0):
            raise ValueError("threshold must lie in [0, 1].")
        return (self.predict_proba(X) >= thr).astype(np.int64)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("GaussianNaiveBayes must be fitted before serialization.")
        assert self.class_prior_ is not None and self.theta_ is not None and self.var_ is not None
        return {
            "type": "GaussianNaiveBayes",
            "var_smoothing": self.var_smoothing,
            "threshold": self.threshold,
            "epsilon": self.epsilon_,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "class_prior": self.class_prior_.tolist(),
            "theta": self.theta_.tolist(),
            "var": self.var_.tolist(),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> GaussianNaiveBayes:
        if state.get("type") != "GaussianNaiveBayes":
            raise ValueError("Invalid GaussianNaiveBayes state payload.")
        model = cls(
            var_smoothing=float(state["var_smoothing"]),
            threshold=float(state["threshold"]),
        )
        model.epsilon_ = float(state["epsilon"])
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.class_prior_ = np.asarray(state["class_prior"], dtype=np.float64)
        model.theta_ = np.asarray(state["theta"], dtype=np.float64)
        model.var_ = np.asarray(state["var"], dtype=np.float64)
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> GaussianNaiveBayes:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
