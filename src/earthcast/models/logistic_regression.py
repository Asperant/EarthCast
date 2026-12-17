"""Binary Logistic Regression implemented from scratch using the reusable optimizer engine."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.classification_metrics import _validate_binary_targets
from earthcast.models.iterative_regression import _optimizer_from_config
from earthcast.optimization.base import Optimizer, iter_batches
from earthcast.optimization.gradient_descent import GradientDescent
from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


def stable_sigmoid(z: ArrayLike) -> np.ndarray:
    """Numerically stable float64 logistic sigmoid without overflow warnings."""
    z_arr = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z_arr, dtype=np.float64)
    pos = z_arr >= 0.0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    exp_neg = np.exp(z_arr[neg])
    out[neg] = exp_neg / (1.0 + exp_neg)
    return out


def compute_sample_weights(
    y: np.ndarray,
    class_weight: str | dict[int, float] | None,
) -> np.ndarray:
    """Compute normalized sample weights (mean == 1.0) strictly from training labels.

    Normalization ensures consistent objective and L2 regularization scaling:
        C_sklearn = 1 / (n_samples * l2_lambda)
    """
    n_samples = len(y)
    if class_weight is None:
        return np.ones(n_samples, dtype=np.float64)
    if class_weight == "balanced":
        n_pos = int(np.sum(y == 1))
        n_neg = int(np.sum(y == 0))
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Balanced class weighting requires both classes in y.")
        w_neg = n_samples / (2.0 * n_neg)
        w_pos = n_samples / (2.0 * n_pos)
        weights = np.where(y == 1, w_pos, w_neg).astype(np.float64)
        # Note: n_neg*(n/(2*n_neg)) + n_pos*(n/(2*n_pos)) = n, so mean(weights) == 1.0
        return weights
    if isinstance(class_weight, dict):
        if 0 not in class_weight or 1 not in class_weight:
            raise ValueError("class_weight dict must specify both keys 0 and 1.")
        w0, w1 = float(class_weight[0]), float(class_weight[1])
        if w0 <= 0.0 or w1 <= 0.0 or not (np.isfinite(w0) and np.isfinite(w1)):
            raise ValueError("Class weights must be finite and positive.")
        raw = np.where(y == 1, w1, w0).astype(np.float64)
        return raw / float(np.mean(raw))
    raise ValueError(f"Unsupported class_weight: {class_weight!r}")


def compute_logistic_objective_and_grads(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    *,
    l2_lambda: float = 0.0,
    sample_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray, float]:
    """Compute stable weighted binary cross-entropy + L2 loss and exact gradients."""
    n = X.shape[0]
    sw = np.ones(n, dtype=np.float64) if sample_weights is None else sample_weights
    z = X @ w + b
    loss_per_sample = np.logaddexp(0.0, z) - y * z
    data_loss = float(np.mean(sw * loss_per_sample))
    reg_loss = 0.5 * float(l2_lambda) * float(np.dot(w, w)) if l2_lambda > 0.0 else 0.0
    objective = data_loss + reg_loss

    probs = stable_sigmoid(z)
    weighted_diff = sw * (probs - y)
    grad_w = (X.T @ weighted_diff) / float(n)
    if l2_lambda > 0.0:
        grad_w = grad_w + float(l2_lambda) * w
    grad_b = float(np.mean(weighted_diff))
    return objective, grad_w.astype(np.float64), grad_b


class LogisticRegression:
    """Binary Logistic Regression trained via the reusable NumPy optimization engine."""

    def __init__(
        self,
        *,
        l2_lambda: float = 0.0,
        optimizer: Optimizer | None = None,
        batch_size: int | None = 512,
        max_epochs: int = 50,
        tol: float = 1e-6,
        threshold: float = 0.5,
        class_weight: str | dict[int, float] | None = None,
        shuffle: bool = True,
        seed: int | None = 42,
        divergence_threshold: float = 1e6,
    ) -> None:
        if l2_lambda < 0.0 or not np.isfinite(l2_lambda):
            raise ValueError("l2_lambda must be finite and non-negative.")
        if batch_size is not None and batch_size < 1:
            raise ValueError("batch_size must be >= 1 or None.")
        if max_epochs < 1:
            raise ValueError("max_epochs must be >= 1.")
        if not np.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must lie in [0, 1].")

        self.l2_lambda = float(l2_lambda)
        self.optimizer = optimizer if optimizer is not None else GradientDescent(learning_rate=0.05)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.tol = float(tol)
        self.threshold = float(threshold)
        self.class_weight = class_weight
        self.shuffle = bool(shuffle)
        self.seed = seed
        self.divergence_threshold = float(divergence_threshold)

        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.objective_history_: list[float] = []
        self.grad_norm_history_: list[float] = []
        self.param_norm_history_: list[float] = []
        self.epoch_history_: list[int] = []
        self.epochs_completed_: int = 0
        self.updates_completed_: int = 0
        self.converged_: bool = False
        self.diverged_: bool = False
        self.convergence_reason_: str = "not_fitted"
        self.fit_duration_sec_: float = 0.0

    @property
    def is_fitted_(self) -> bool:
        return self.n_features_in_ is not None and (
            self.diverged_ or (self.coef_ is not None and self.intercept_ is not None)
        )

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> LogisticRegression:
        """Fit binary logistic regression exclusively on training features and labels."""
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        y_int = _validate_binary_targets(y)
        if len(y_int) != X_arr.shape[0]:
            raise ValueError(f"y length ({len(y_int)}) does not match X rows ({X_arr.shape[0]}).")
        if len(np.unique(y_int)) < 2:
            raise ValueError("LogisticRegression requires both binary classes (0 and 1) in training y.")

        if explicit_names is not None:
            if len(explicit_names) != X_arr.shape[1]:
                raise ValueError("feature_names length does not match X columns.")
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        y_arr = y_int.astype(np.float64)
        sample_w = compute_sample_weights(y_int, self.class_weight)
        n_samples, n_features = X_arr.shape

        self.optimizer.reset()
        w = np.zeros(n_features, dtype=np.float64)
        b_arr = np.zeros(1, dtype=np.float64)

        self.objective_history_ = []
        self.grad_norm_history_ = []
        self.param_norm_history_ = []
        self.epoch_history_ = []
        self.epochs_completed_ = 0
        self.updates_completed_ = 0
        self.converged_ = False
        self.diverged_ = False
        self.convergence_reason_ = "max_epochs_reached"
        self.n_features_in_ = int(n_features)
        self.n_samples_seen_ = int(n_samples)
        self.feature_names_in_ = resolved_names

        rng = np.random.default_rng(self.seed)
        t0 = time.perf_counter()

        init_obj, init_gw, init_gb = compute_logistic_objective_and_grads(
            X_arr, y_arr, w, float(b_arr[0]), l2_lambda=self.l2_lambda, sample_weights=sample_w
        )
        init_gnorm = float(np.sqrt(np.dot(init_gw, init_gw) + init_gb * init_gb))
        self.objective_history_.append(init_obj)
        self.grad_norm_history_.append(init_gnorm)
        self.param_norm_history_.append(0.0)
        self.epoch_history_.append(0)

        is_full_batch = self.batch_size is None or self.batch_size >= n_samples
        div_limit = max(self.divergence_threshold, 1e4 * max(1.0, init_obj))
        prev_obj = init_obj
        cached_gw, cached_gb = init_gw, init_gb

        for epoch in range(1, self.max_epochs + 1):
            batches = (
                (None,)
                if is_full_batch
                else iter_batches(n_samples, self.batch_size, shuffle=self.shuffle, rng=rng)
            )
            for idx in batches:
                if idx is None:
                    grad_w, grad_b = cached_gw, cached_gb
                else:
                    # Normalize mini-batch weights by global mean (already ~1.0)
                    _, grad_w, grad_b = compute_logistic_objective_and_grads(
                        X_arr[idx],
                        y_arr[idx],
                        w,
                        float(b_arr[0]),
                        l2_lambda=self.l2_lambda,
                        sample_weights=sample_w[idx],
                    )
                if not np.isfinite(grad_w).all() or not np.isfinite(grad_b):
                    self.diverged_ = True
                    self.convergence_reason_ = "diverged_nonfinite_gradient"
                    break

                w_next, b_next = self.optimizer.step(
                    [w, b_arr], [grad_w, np.array([grad_b], dtype=np.float64)]
                )
                if not np.isfinite(w_next).all() or not np.isfinite(b_next).all():
                    self.diverged_ = True
                    self.convergence_reason_ = "diverged_parameter_overflow"
                    break
                w = w_next
                b_arr = b_next
                self.updates_completed_ += 1

            if self.diverged_:
                break

            obj, gw, gb = compute_logistic_objective_and_grads(
                X_arr, y_arr, w, float(b_arr[0]), l2_lambda=self.l2_lambda, sample_weights=sample_w
            )
            cached_gw, cached_gb = gw, gb
            gnorm = float(np.sqrt(np.dot(gw, gw) + gb * gb))
            pnorm = float(np.linalg.norm(w))
            if not np.isfinite(obj) or not np.isfinite(gnorm) or obj > div_limit:
                self.diverged_ = True
                self.convergence_reason_ = "diverged_objective_threshold"
                break

            self.epochs_completed_ = epoch
            self.objective_history_.append(obj)
            self.grad_norm_history_.append(gnorm)
            self.param_norm_history_.append(pnorm)
            self.epoch_history_.append(epoch)

            if gnorm <= self.tol:
                self.converged_ = True
                self.convergence_reason_ = "grad_norm_tol"
                break
            if is_full_batch and abs(prev_obj - obj) / max(1.0, abs(prev_obj)) <= self.tol * 1e-2:
                self.converged_ = True
                self.convergence_reason_ = "relative_objective_tol"
                break
            prev_obj = obj

        self.fit_duration_sec_ = time.perf_counter() - t0
        if not self.diverged_:
            self.coef_ = w.astype(np.float64)
            self.intercept_ = float(b_arr[0])
        else:
            self.coef_ = None
            self.intercept_ = None
        return self

    def decision_function(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        if not self.is_fitted_:
            raise NotFittedError("LogisticRegression must be fitted before prediction.")
        if self.diverged_:
            raise RuntimeError(f"Cannot predict with diverged model ({self.convergence_reason_}).")
        assert self.coef_ is not None and self.intercept_ is not None
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        return (X_arr @ self.coef_ + self.intercept_).astype(np.float64)

    def predict_proba(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Predict positive-class probabilities P(y=1 | x)."""
        return stable_sigmoid(self.decision_function(X))

    def predict(
        self, X: pd.DataFrame | ArrayLike, *, threshold: float | None = None
    ) -> np.ndarray:
        thr = self.threshold if threshold is None else float(threshold)
        if not np.isfinite(thr) or not (0.0 <= thr <= 1.0):
            raise ValueError("threshold must lie in [0, 1].")
        return (self.predict_proba(X) >= thr).astype(np.int64)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("LogisticRegression must be fitted before serialization.")
        return {
            "type": "LogisticRegression",
            "l2_lambda": self.l2_lambda,
            "optimizer": self.optimizer.get_state(),
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "tol": self.tol,
            "threshold": self.threshold,
            "class_weight": self.class_weight,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "coef": self.coef_.tolist() if self.coef_ is not None else None,
            "intercept": self.intercept_,
            "epochs_completed": self.epochs_completed_,
            "updates_completed": self.updates_completed_,
            "converged": self.converged_,
            "diverged": self.diverged_,
            "convergence_reason": self.convergence_reason_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> LogisticRegression:
        if state.get("type") != "LogisticRegression":
            raise ValueError("Invalid LogisticRegression state payload.")
        opt_state = state["optimizer"]
        optimizer = _optimizer_from_config(opt_state["config"])
        optimizer.load_state(opt_state)
        model = cls(
            l2_lambda=float(state["l2_lambda"]),
            optimizer=optimizer,
            batch_size=state["batch_size"],
            max_epochs=int(state["max_epochs"]),
            tol=float(state["tol"]),
            threshold=float(state["threshold"]),
            class_weight=state["class_weight"],
            shuffle=bool(state["shuffle"]),
            seed=state["seed"],
        )
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.coef_ = np.asarray(state["coef"], dtype=np.float64) if state["coef"] is not None else None
        model.intercept_ = float(state["intercept"]) if state["intercept"] is not None else None
        model.epochs_completed_ = int(state["epochs_completed"])
        model.updates_completed_ = int(state["updates_completed"])
        model.converged_ = bool(state["converged"])
        model.diverged_ = bool(state["diverged"])
        model.convergence_reason_ = str(state["convergence_reason"])
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> LogisticRegression:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
