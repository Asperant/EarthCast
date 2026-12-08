"""Linear Support Vector Machine implemented from scratch via subgradient optimization."""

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
from earthcast.models.logistic_regression import compute_sample_weights
from earthcast.optimization.base import Optimizer, iter_batches
from earthcast.optimization.gradient_descent import GradientDescent
from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


def compute_hinge_objective_and_subgrads(
    X: np.ndarray,
    y_signed: np.ndarray,
    w: np.ndarray,
    b: float,
    *,
    l2_lambda: float = 0.0,
    sample_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray, float]:
    """Compute weighted L2-regularized hinge loss and subgradients.

    Hinge kink convention:
        At the non-differentiable boundary ``y_signed * (X @ w + b) == 1``,
        the subgradient contribution is explicitly chosen as ``0.0`` (i.e.,
        active indicator ``margin < 1.0``), which is a valid element of ``[0, 1]``.
    """
    n = X.shape[0]
    sw = np.ones(n, dtype=np.float64) if sample_weights is None else sample_weights
    scores = X @ w + b
    margins = y_signed * scores
    losses = np.maximum(0.0, 1.0 - margins)
    data_loss = float(np.mean(sw * losses))
    reg_loss = 0.5 * float(l2_lambda) * float(np.dot(w, w)) if l2_lambda > 0.0 else 0.0
    objective = data_loss + reg_loss

    active = (margins < 1.0).astype(np.float64)
    coeff = -sw * active * y_signed
    grad_w = (X.T @ coeff) / float(n)
    if l2_lambda > 0.0:
        grad_w = grad_w + float(l2_lambda) * w
    grad_b = float(np.mean(coeff))
    return objective, grad_w.astype(np.float64), grad_b


class LinearSVM:
    """Binary Linear SVM minimizing hinge loss + (l2_lambda / 2) * ||w||^2.

    The intercept ``b`` is unpenalized. Produces decision scores and thresholded
    binary predictions rather than raw probabilities.
    """

    def __init__(
        self,
        *,
        l2_lambda: float = 0.01,
        optimizer: Optimizer | None = None,
        batch_size: int | None = 512,
        max_epochs: int = 50,
        tol: float = 1e-6,
        score_threshold: float = 0.0,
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
        if not np.isfinite(score_threshold):
            raise ValueError("score_threshold must be finite.")

        self.l2_lambda = float(l2_lambda)
        self.optimizer = optimizer if optimizer is not None else GradientDescent(learning_rate=0.02)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.tol = float(tol)
        self.score_threshold = float(score_threshold)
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
    ) -> LinearSVM:
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        y_int = _validate_binary_targets(y)
        if len(y_int) != X_arr.shape[0]:
            raise ValueError("y length does not match X row count.")
        if len(np.unique(y_int)) < 2:
            raise ValueError("LinearSVM requires both binary classes (0 and 1) in training y.")

        if explicit_names is not None:
            if len(explicit_names) != X_arr.shape[1]:
                raise ValueError("feature_names length does not match X columns.")
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        y_signed = np.where(y_int == 1, 1.0, -1.0).astype(np.float64)
        sample_w = compute_sample_weights(y_int, self.class_weight)
        n_samples, n_features = X_arr.shape

        self.optimizer.reset()
        w = np.zeros(n_features, dtype=np.float64)
        b_arr = np.zeros(1, dtype=np.float64)

        self.objective_history_ = []
        self.grad_norm_history_ = []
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

        init_obj, init_gw, init_gb = compute_hinge_objective_and_subgrads(
            X_arr, y_signed, w, float(b_arr[0]), l2_lambda=self.l2_lambda, sample_weights=sample_w
        )
        init_gnorm = float(np.sqrt(np.dot(init_gw, init_gw) + init_gb * init_gb))
        self.objective_history_.append(init_obj)
        self.grad_norm_history_.append(init_gnorm)
        self.epoch_history_.append(0)

        is_full_batch = self.batch_size is None or self.batch_size >= n_samples
        div_limit = max(self.divergence_threshold, 1e4 * max(1.0, init_obj))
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
                    _, grad_w, grad_b = compute_hinge_objective_and_subgrads(
                        X_arr[idx],
                        y_signed[idx],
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

            obj, gw, gb = compute_hinge_objective_and_subgrads(
                X_arr, y_signed, w, float(b_arr[0]), l2_lambda=self.l2_lambda, sample_weights=sample_w
            )
            cached_gw, cached_gb = gw, gb
            gnorm = float(np.sqrt(np.dot(gw, gw) + gb * gb))
            if not np.isfinite(obj) or not np.isfinite(gnorm) or obj > div_limit:
                self.diverged_ = True
                self.convergence_reason_ = "diverged_objective_threshold"
                break

            self.epochs_completed_ = epoch
            self.objective_history_.append(obj)
            self.grad_norm_history_.append(gnorm)
            self.epoch_history_.append(epoch)

            if gnorm <= self.tol:
                self.converged_ = True
                self.convergence_reason_ = "subgrad_norm_tol"
                break

        self.fit_duration_sec_ = time.perf_counter() - t0
        if not self.diverged_:
            self.coef_ = w.astype(np.float64)
            self.intercept_ = float(b_arr[0])
        else:
            self.coef_ = None
            self.intercept_ = None
        return self

    def decision_function(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Compute raw signed distance scores w^T x + b (not probabilities)."""
        if not self.is_fitted_:
            raise NotFittedError("LinearSVM must be fitted before decision_function.")
        if self.diverged_:
            raise RuntimeError(f"Cannot predict with diverged LinearSVM ({self.convergence_reason_}).")
        assert self.coef_ is not None and self.intercept_ is not None
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        return (X_arr @ self.coef_ + self.intercept_).astype(np.float64)

    def predict(
        self, X: pd.DataFrame | ArrayLike, *, score_threshold: float | None = None
    ) -> np.ndarray:
        thr = self.score_threshold if score_threshold is None else float(score_threshold)
        return (self.decision_function(X) >= thr).astype(np.int64)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("LinearSVM must be fitted before serialization.")
        return {
            "type": "LinearSVM",
            "l2_lambda": self.l2_lambda,
            "optimizer": self.optimizer.get_state(),
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "tol": self.tol,
            "score_threshold": self.score_threshold,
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
    def from_state(cls, state: dict[str, Any]) -> LinearSVM:
        if state.get("type") != "LinearSVM":
            raise ValueError("Invalid LinearSVM state payload.")
        opt_state = state["optimizer"]
        optimizer = _optimizer_from_config(opt_state["config"])
        optimizer.load_state(opt_state)
        model = cls(
            l2_lambda=float(state["l2_lambda"]),
            optimizer=optimizer,
            batch_size=state["batch_size"],
            max_epochs=int(state["max_epochs"]),
            tol=float(state["tol"]),
            score_threshold=float(state["score_threshold"]),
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
    def load(cls, path: Path | str) -> LinearSVM:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
