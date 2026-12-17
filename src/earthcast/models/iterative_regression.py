"""Iterative NumPy Linear Regression powered by the reusable optimization engine.

Objective Scaling
-----------------
For unregularized (or L2-regularized) linear regression:
    J(w, b) = (1 / (2 * n)) * sum((X @ w + b - y)^2) + (lambda / 2) * sum(w^2)

Multiplying the MSE by 1/2 cancels the factor of 2 from differentiating the
squared residual, yielding clean gradients without altering the unregularized
global minimizer (since positive scalar multiplication is strictly monotone).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.models.linear_regression import _coerce_target_vector
from earthcast.optimization.adam import Adam
from earthcast.optimization.base import Optimizer, iter_batches
from earthcast.optimization.gradient_descent import GradientDescent
from earthcast.optimization.momentum import Momentum
from earthcast.optimization.rmsprop import RMSProp
from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


def compute_linear_objective_and_grads(
    X: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    b: float,
    *,
    l2_lambda: float = 0.0,
) -> tuple[float, np.ndarray, float]:
    """Compute scaled MSE (+ optional L2 penalty) objective and analytical gradients."""
    n = X.shape[0]
    residual = (X @ w + b) - y
    data_loss = float(np.dot(residual, residual) / (2.0 * n))
    reg_loss = 0.5 * float(l2_lambda) * float(np.dot(w, w)) if l2_lambda > 0.0 else 0.0
    objective = data_loss + reg_loss
    grad_w = (X.T @ residual) / float(n)
    if l2_lambda > 0.0:
        grad_w = grad_w + float(l2_lambda) * w
    grad_b = float(np.mean(residual))
    return objective, grad_w.astype(np.float64), grad_b


def compute_gradient_lipschitz_constant(
    X: pd.DataFrame | ArrayLike,
    *,
    l2_lambda: float = 0.0,
    fit_intercept: bool = True,
) -> float:
    """Compute the exact Lipschitz constant L of the full-batch gradient.

    Accounts for the intercept column ``1`` when ``fit_intercept=True`` by
    forming the augmented Hessian ``(1/n) * [X, 1]^T [X, 1] + diag(lambda,...,lambda, 0)``.
    """
    arr, _ = _coerce_feature_matrix(X)
    n_samples = arr.shape[0]
    design = (
        np.column_stack([arr, np.ones(n_samples, dtype=np.float64)])
        if fit_intercept
        else arr
    )
    if l2_lambda == 0.0:
        singular_vals = np.linalg.svd(design, full_matrices=False, compute_uv=False)
        return float((singular_vals[0] ** 2) / n_samples)

    hessian = (design.T @ design) / float(n_samples)
    n_weights = arr.shape[1]
    hessian[np.arange(n_weights), np.arange(n_weights)] += float(l2_lambda)
    eigenvalues = np.linalg.eigvalsh(hessian)
    return float(eigenvalues[-1])


def _optimizer_from_config(config: dict[str, Any]) -> Optimizer:
    name = str(config["name"]).lower()
    lr = float(config["learning_rate"])
    if name == "gradient_descent":
        return GradientDescent(learning_rate=lr)
    if name == "momentum":
        return Momentum(learning_rate=lr, beta=float(config.get("beta", 0.9)))
    if name == "rmsprop":
        return RMSProp(
            learning_rate=lr,
            decay_rate=float(config.get("decay_rate", 0.9)),
            epsilon=float(config.get("epsilon", 1e-8)),
        )
    if name == "adam":
        return Adam(
            learning_rate=lr,
            beta1=float(config.get("beta1", 0.9)),
            beta2=float(config.get("beta2", 0.999)),
            epsilon=float(config.get("epsilon", 1e-8)),
        )
    raise ValueError(f"Unsupported optimizer config name: {config['name']!r}")


class IterativeLinearRegression:
    """NumPy Linear Regression trained via iterative first-order optimization."""

    def __init__(
        self,
        *,
        optimizer: Optimizer | None = None,
        l2_lambda: float = 0.0,
        fit_intercept: bool = True,
        batch_size: int | None = None,
        max_epochs: int = 200,
        max_updates: int | None = None,
        max_examples: int | None = None,
        tol: float = 1e-8,
        shuffle: bool = True,
        seed: int | None = 42,
        init_mode: str = "zeros",
        init_scale: float = 0.01,
        divergence_threshold: float = 1e12,
        checkpoint_every_updates: int | None = None,
    ) -> None:
        if l2_lambda < 0.0 or not np.isfinite(l2_lambda):
            raise ValueError(f"l2_lambda must be non-negative and finite; got {l2_lambda}.")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be >= 1 or None; got {batch_size}.")
        if max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1; got {max_epochs}.")
        if max_updates is not None and max_updates < 1:
            raise ValueError(f"max_updates must be >= 1 or None; got {max_updates}.")
        if max_examples is not None and max_examples < 1:
            raise ValueError(f"max_examples must be >= 1 or None; got {max_examples}.")
        if tol < 0.0 or not np.isfinite(tol):
            raise ValueError(f"tol must be non-negative and finite; got {tol}.")
        if init_mode not in ("zeros", "normal"):
            raise ValueError(f"init_mode must be 'zeros' or 'normal'; got {init_mode!r}.")
        if divergence_threshold <= 0.0 or not np.isfinite(divergence_threshold):
            raise ValueError("divergence_threshold must be finite and positive.")

        self.optimizer = optimizer if optimizer is not None else GradientDescent(learning_rate=0.01)
        self.l2_lambda = float(l2_lambda)
        self.fit_intercept = bool(fit_intercept)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.max_updates = max_updates
        self.max_examples = max_examples
        self.tol = float(tol)
        self.shuffle = bool(shuffle)
        self.seed = seed
        self.init_mode = init_mode
        self.init_scale = float(init_scale)
        self.divergence_threshold = float(divergence_threshold)
        self.checkpoint_every_updates = checkpoint_every_updates

        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None

        self.objective_history_: list[float] = []
        self.grad_norm_history_: list[float] = []
        self.param_norm_history_: list[float] = []
        self.elapsed_time_history_: list[float] = []
        self.epoch_history_: list[int] = []
        self.update_count_history_: list[int] = []
        self.examples_processed_history_: list[int] = []
        self.checkpoint_history_: list[dict[str, Any]] = []

        self.epochs_completed_: int = 0
        self.updates_completed_: int = 0
        self.examples_processed_: int = 0
        self.converged_: bool = False
        self.diverged_: bool = False
        self.convergence_reason_: str = "not_fitted"

    @property
    def is_fitted_(self) -> bool:
        return self.n_features_in_ is not None and (
            self.diverged_ or (self.coef_ is not None and self.intercept_ is not None)
        )

    def _initialize_parameters(self, n_features: int) -> tuple[np.ndarray, float]:
        if self.init_mode == "zeros":
            return np.zeros(n_features, dtype=np.float64), 0.0
        rng = np.random.default_rng(self.seed)
        w = rng.normal(loc=0.0, scale=self.init_scale, size=n_features).astype(np.float64)
        return w, 0.0

    def _record_checkpoint(
        self,
        *,
        epoch: int,
        updates: int,
        examples: int,
        elapsed: float,
        objective: float,
        grad_norm: float,
        param_norm: float,
    ) -> None:
        self.checkpoint_history_.append(
            {
                "epoch": int(epoch),
                "updates": int(updates),
                "examples_processed": int(examples),
                "elapsed_sec": float(elapsed),
                "objective": float(objective) if np.isfinite(objective) else None,
                "grad_norm": float(grad_norm) if np.isfinite(grad_norm) else None,
                "param_norm": float(param_norm) if np.isfinite(param_norm) else None,
            }
        )

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> IterativeLinearRegression:
        """Train linear regression iteratively on training data only."""
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        y_arr = _coerce_target_vector(y, X_arr.shape[0])
        if explicit_names is not None:
            if len(explicit_names) != X_arr.shape[1]:
                raise ValueError("feature_names length does not match X columns.")
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        n_samples, n_features = X_arr.shape
        self.optimizer.reset()
        w, b_scalar = self._initialize_parameters(n_features)
        b_arr = np.array([b_scalar], dtype=np.float64)

        self.objective_history_ = []
        self.grad_norm_history_ = []
        self.param_norm_history_ = []
        self.elapsed_time_history_ = []
        self.epoch_history_ = []
        self.update_count_history_ = []
        self.examples_processed_history_ = []
        self.checkpoint_history_ = []

        self.epochs_completed_ = 0
        self.updates_completed_ = 0
        self.examples_processed_ = 0
        self.converged_ = False
        self.diverged_ = False
        self.convergence_reason_ = "max_epochs_reached"
        self.n_features_in_ = int(n_features)
        self.n_samples_seen_ = int(n_samples)
        self.feature_names_in_ = resolved_names

        rng = np.random.default_rng(self.seed)
        t_start = time.perf_counter()

        # Epoch 0 baseline diagnostics
        init_obj, init_gw, init_gb = compute_linear_objective_and_grads(
            X_arr, y_arr, w, float(b_arr[0]), l2_lambda=self.l2_lambda
        )
        init_gnorm = float(np.sqrt(np.dot(init_gw, init_gw) + init_gb * init_gb))
        init_pnorm = float(np.linalg.norm(w))
        self.objective_history_.append(init_obj)
        self.grad_norm_history_.append(init_gnorm)
        self.param_norm_history_.append(init_pnorm)
        self.elapsed_time_history_.append(0.0)
        self.epoch_history_.append(0)
        self.update_count_history_.append(0)
        self.examples_processed_history_.append(0)
        self._record_checkpoint(
            epoch=0,
            updates=0,
            examples=0,
            elapsed=0.0,
            objective=init_obj,
            grad_norm=init_gnorm,
            param_norm=init_pnorm,
        )

        is_full_batch = self.batch_size is None or self.batch_size >= n_samples
        div_limit = max(self.divergence_threshold, 1e6 * max(1.0, init_obj))

        prev_obj = init_obj
        cached_gw, cached_gb = init_gw, init_gb
        stop_training = False

        for epoch in range(1, self.max_epochs + 1):
            if is_full_batch:
                batches = (None,)
            else:
                batches = iter_batches(
                    n_samples, self.batch_size, shuffle=self.shuffle, rng=rng
                )

            for idx in batches:
                if self.max_updates is not None and self.updates_completed_ >= self.max_updates:
                    self.convergence_reason_ = "max_updates_reached"
                    stop_training = True
                    break
                if self.max_examples is not None and self.examples_processed_ >= self.max_examples:
                    self.convergence_reason_ = "max_examples_reached"
                    stop_training = True
                    break

                if idx is None:
                    grad_w, grad_b = cached_gw, cached_gb
                    batch_len = n_samples
                else:
                    X_b = X_arr[idx]
                    y_b = y_arr[idx]
                    _, grad_w, grad_b = compute_linear_objective_and_grads(
                        X_b, y_b, w, float(b_arr[0]), l2_lambda=self.l2_lambda
                    )
                    batch_len = int(len(idx))

                if not np.isfinite(grad_w).all() or not np.isfinite(grad_b):
                    self.diverged_ = True
                    self.convergence_reason_ = "diverged_nonfinite_gradient"
                    stop_training = True
                    break

                if self.fit_intercept:
                    new_params = self.optimizer.step(
                        [w, b_arr], [grad_w, np.array([grad_b], dtype=np.float64)]
                    )
                    w_next = new_params[0]
                    b_next = new_params[1]
                else:
                    new_params = self.optimizer.step([w], [grad_w])
                    w_next = new_params[0]
                    b_next = b_arr

                if (
                    not np.isfinite(w_next).all()
                    or not np.isfinite(b_next).all()
                    or float(np.linalg.norm(w_next)) > div_limit
                ):
                    self.diverged_ = True
                    self.convergence_reason_ = "diverged_parameter_overflow"
                    stop_training = True
                    break

                w = w_next
                b_arr = b_next
                self.updates_completed_ += 1
                self.examples_processed_ += batch_len

                if (
                    self.checkpoint_every_updates is not None
                    and self.updates_completed_ % self.checkpoint_every_updates == 0
                ):
                    c_obj, c_gw, c_gb = compute_linear_objective_and_grads(
                        X_arr, y_arr, w, float(b_arr[0]), l2_lambda=self.l2_lambda
                    )
                    c_gnorm = float(np.sqrt(np.dot(c_gw, c_gw) + c_gb * c_gb))
                    c_pnorm = float(np.linalg.norm(w))
                    elapsed = time.perf_counter() - t_start
                    if not np.isfinite(c_obj) or c_obj > div_limit:
                        self.diverged_ = True
                        self.convergence_reason_ = "diverged_objective_threshold"
                        self._record_checkpoint(
                            epoch=epoch,
                            updates=self.updates_completed_,
                            examples=self.examples_processed_,
                            elapsed=elapsed,
                            objective=float("nan"),
                            grad_norm=float("nan"),
                            param_norm=c_pnorm,
                        )
                        stop_training = True
                        break
                    self._record_checkpoint(
                        epoch=epoch,
                        updates=self.updates_completed_,
                        examples=self.examples_processed_,
                        elapsed=elapsed,
                        objective=c_obj,
                        grad_norm=c_gnorm,
                        param_norm=c_pnorm,
                    )

            if self.diverged_:
                break

            obj, gw, gb = compute_linear_objective_and_grads(
                X_arr, y_arr, w, float(b_arr[0]), l2_lambda=self.l2_lambda
            )
            cached_gw, cached_gb = gw, gb
            gnorm = float(np.sqrt(np.dot(gw, gw) + (gb * gb if self.fit_intercept else 0.0)))
            pnorm = float(np.linalg.norm(w))
            elapsed = time.perf_counter() - t_start

            if not np.isfinite(obj) or not np.isfinite(gnorm) or obj > div_limit:
                self.diverged_ = True
                self.convergence_reason_ = "diverged_objective_threshold"
                break

            self.epochs_completed_ = epoch
            self.objective_history_.append(obj)
            self.grad_norm_history_.append(gnorm)
            self.param_norm_history_.append(pnorm)
            self.elapsed_time_history_.append(elapsed)
            self.epoch_history_.append(epoch)
            self.update_count_history_.append(self.updates_completed_)
            self.examples_processed_history_.append(self.examples_processed_)
            if (
                not self.checkpoint_history_
                or self.checkpoint_history_[-1]["updates"] != self.updates_completed_
            ):
                self._record_checkpoint(
                    epoch=epoch,
                    updates=self.updates_completed_,
                    examples=self.examples_processed_,
                    elapsed=elapsed,
                    objective=obj,
                    grad_norm=gnorm,
                    param_norm=pnorm,
                )

            if gnorm <= self.tol:
                self.converged_ = True
                self.convergence_reason_ = "grad_norm_tol"
                break
            if is_full_batch and abs(prev_obj - obj) / max(1.0, abs(prev_obj)) <= self.tol * 1e-2:
                self.converged_ = True
                self.convergence_reason_ = "relative_objective_tol"
                break
            prev_obj = obj

            if stop_training:
                break

        if not self.diverged_:
            self.coef_ = w.astype(np.float64)
            self.intercept_ = float(b_arr[0])
        else:
            self.coef_ = None
            self.intercept_ = None
        return self

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Predict target temperatures using fitted weights and intercept."""
        if not self.is_fitted_:
            raise NotFittedError("IterativeLinearRegression must be fitted before predict.")
        if self.diverged_:
            raise RuntimeError(
                f"Cannot predict with a diverged model ({self.convergence_reason_})."
            )
        assert self.coef_ is not None and self.intercept_ is not None
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        return (X_arr @ self.coef_ + self.intercept_).astype(np.float64)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("IterativeLinearRegression must be fitted before serialization.")
        return {
            "type": "IterativeLinearRegression",
            "optimizer": self.optimizer.get_state(),
            "l2_lambda": self.l2_lambda,
            "fit_intercept": self.fit_intercept,
            "batch_size": self.batch_size,
            "max_epochs": self.max_epochs,
            "max_updates": self.max_updates,
            "max_examples": self.max_examples,
            "tol": self.tol,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "init_mode": self.init_mode,
            "init_scale": self.init_scale,
            "divergence_threshold": self.divergence_threshold,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "coef": self.coef_.tolist() if self.coef_ is not None else None,
            "intercept": self.intercept_,
            "epochs_completed": self.epochs_completed_,
            "updates_completed": self.updates_completed_,
            "examples_processed": self.examples_processed_,
            "converged": self.converged_,
            "diverged": self.diverged_,
            "convergence_reason": self.convergence_reason_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> IterativeLinearRegression:
        if state.get("type") != "IterativeLinearRegression":
            raise ValueError("Invalid IterativeLinearRegression state payload.")
        opt_state = state["optimizer"]
        optimizer = _optimizer_from_config(opt_state["config"])
        optimizer.load_state(opt_state)
        model = cls(
            optimizer=optimizer,
            l2_lambda=float(state["l2_lambda"]),
            fit_intercept=bool(state["fit_intercept"]),
            batch_size=state["batch_size"],
            max_epochs=int(state["max_epochs"]),
            max_updates=state["max_updates"],
            max_examples=state["max_examples"],
            tol=float(state["tol"]),
            shuffle=bool(state["shuffle"]),
            seed=state["seed"],
            init_mode=str(state["init_mode"]),
            init_scale=float(state["init_scale"]),
            divergence_threshold=float(state["divergence_threshold"]),
        )
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.coef_ = np.asarray(state["coef"], dtype=np.float64) if state["coef"] is not None else None
        model.intercept_ = float(state["intercept"]) if state["intercept"] is not None else None
        model.epochs_completed_ = int(state["epochs_completed"])
        model.updates_completed_ = int(state["updates_completed"])
        model.examples_processed_ = int(state["examples_processed"])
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
    def load(cls, path: Path | str) -> IterativeLinearRegression:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
