"""L2 (Ridge) and L1 (Lasso) Regularized Linear Regression implemented from scratch."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.models.iterative_regression import (
    IterativeLinearRegression,
    compute_linear_objective_and_grads,
)
from earthcast.models.linear_regression import _coerce_target_vector
from earthcast.optimization.base import Optimizer
from earthcast.optimization.gradient_descent import GradientDescent
from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


def _soft_threshold(value: float, threshold: float) -> float:
    """Soft-thresholding operator S(z, lambda) = sign(z) * max(|z| - lambda, 0)."""
    if value > threshold:
        return float(value - threshold)
    if value < -threshold:
        return float(value + threshold)
    return 0.0


class RidgeRegression:
    """L2-regularized Linear Regression with unpenalized intercept.

    Objective:
        J(w, b) = (1 / (2 * n)) * sum((X @ w + b - y)^2) + (alpha / 2) * sum(w^2)

    Note on scikit-learn equivalence:
        ``sklearn.linear_model.Ridge`` minimizes ``sum((y_hat - y)^2) + sklearn_alpha * sum(w^2)``
        without dividing the squared error by ``2 * n``. Thus ``sklearn_alpha = n_samples * alpha``.
    """

    def __init__(
        self,
        *,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        solver: str = "analytical",
        optimizer: Optimizer | None = None,
        batch_size: int | None = None,
        max_epochs: int = 300,
        tol: float = 1e-8,
        seed: int | None = 42,
    ) -> None:
        alpha_val = float(alpha)
        if not np.isfinite(alpha_val) or alpha_val < 0.0:
            raise ValueError(f"alpha must be finite and non-negative; got {alpha}.")
        if solver not in ("analytical", "iterative"):
            raise ValueError(f"solver must be 'analytical' or 'iterative'; got {solver!r}.")

        self.alpha = alpha_val
        self.fit_intercept = bool(fit_intercept)
        self.solver = solver
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.tol = float(tol)
        self.seed = seed

        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.singular_values_: np.ndarray | None = None
        self.effective_df_: float | None = None
        self.effective_condition_number_: float | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.objective_history_: list[float] = []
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
    ) -> RidgeRegression:
        """Fit Ridge regression analytically via SVD or iteratively via optimization engine."""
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
        self.n_features_in_ = int(n_features)
        self.n_samples_seen_ = int(n_samples)
        self.feature_names_in_ = resolved_names

        t0 = time.perf_counter()
        if self.solver == "analytical":
            if self.fit_intercept:
                X_offset = np.mean(X_arr, axis=0, dtype=np.float64)
                y_offset = float(np.mean(y_arr, dtype=np.float64))
                X_work = X_arr - X_offset
                y_work = y_arr - y_offset
            else:
                X_offset = np.zeros(n_features, dtype=np.float64)
                y_offset = 0.0
                X_work = X_arr
                y_work = y_arr

            U, s, Vt = np.linalg.svd(X_work, full_matrices=False)
            n_alpha = float(n_samples) * self.alpha
            if self.alpha == 0.0:
                tol_svd = max(X_work.shape) * np.finfo(np.float64).eps * (float(s[0]) if s.size else 0.0)
                d = np.where(s > tol_svd, 1.0 / np.where(s > tol_svd, s, 1.0), 0.0)
                df_terms = (s > tol_svd).astype(np.float64)
            else:
                denom = s * s + n_alpha
                d = s / denom
                df_terms = (s * s) / denom

            w = (Vt.T * d) @ (U.T @ y_work)
            intercept = float(y_offset - np.dot(X_offset, w)) if self.fit_intercept else 0.0

            self.coef_ = w.astype(np.float64)
            self.intercept_ = intercept
            self.singular_values_ = s.astype(np.float64)
            self.effective_df_ = float(np.sum(df_terms))
            if s.size > 0:
                reg_s = np.sqrt(s * s + n_alpha)
                self.effective_condition_number_ = (
                    float(reg_s[0] / reg_s[-1]) if reg_s[-1] > 0.0 else float("inf")
                )
            else:
                self.effective_condition_number_ = float("inf")
            obj, _, _ = compute_linear_objective_and_grads(
                X_arr, y_arr, self.coef_, self.intercept_, l2_lambda=self.alpha
            )
            self.objective_history_ = [obj]
            self.converged_ = True
            self.diverged_ = False
            self.convergence_reason_ = "analytical_svd"
        else:
            opt = self.optimizer if self.optimizer is not None else GradientDescent(learning_rate=0.01)
            engine = IterativeLinearRegression(
                optimizer=opt,
                l2_lambda=self.alpha,
                fit_intercept=self.fit_intercept,
                batch_size=self.batch_size,
                max_epochs=self.max_epochs,
                tol=self.tol,
                seed=self.seed,
            )
            engine.fit(X_arr, y_arr, feature_names=resolved_names)
            self.coef_ = engine.coef_
            self.intercept_ = engine.intercept_
            self.objective_history_ = list(engine.objective_history_)
            self.converged_ = engine.converged_
            self.diverged_ = engine.diverged_
            self.convergence_reason_ = engine.convergence_reason_
            self.singular_values_ = None
            self.effective_df_ = None
            self.effective_condition_number_ = None

        self.fit_duration_sec_ = time.perf_counter() - t0
        return self

    def objective_value(self, X: pd.DataFrame | ArrayLike, y: ArrayLike) -> float:
        """Evaluate exact Ridge objective J(w, b) on (X, y)."""
        if not self.is_fitted_ or self.diverged_:
            raise NotFittedError("RidgeRegression must be validly fitted before evaluating objective.")
        assert self.coef_ is not None and self.intercept_ is not None
        X_arr, _ = _coerce_feature_matrix(X, expected_n_features=self.n_features_in_)
        y_arr = _coerce_target_vector(y, X_arr.shape[0])
        obj, _, _ = compute_linear_objective_and_grads(
            X_arr, y_arr, self.coef_, self.intercept_, l2_lambda=self.alpha
        )
        return obj

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Predict target temperatures with fitted Ridge model."""
        if not self.is_fitted_:
            raise NotFittedError("RidgeRegression must be fitted before predict.")
        if self.diverged_:
            raise RuntimeError(f"Cannot predict with diverged Ridge model ({self.convergence_reason_}).")
        assert self.coef_ is not None and self.intercept_ is not None
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        return (X_arr @ self.coef_ + self.intercept_).astype(np.float64)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("RidgeRegression must be fitted before serialization.")
        return {
            "type": "RidgeRegression",
            "alpha": self.alpha,
            "fit_intercept": self.fit_intercept,
            "solver": self.solver,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "coef": self.coef_.tolist() if self.coef_ is not None else None,
            "intercept": self.intercept_,
            "effective_df": self.effective_df_,
            "effective_condition_number": self.effective_condition_number_,
            "converged": self.converged_,
            "diverged": self.diverged_,
            "convergence_reason": self.convergence_reason_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> RidgeRegression:
        if state.get("type") != "RidgeRegression":
            raise ValueError("Invalid RidgeRegression state payload.")
        model = cls(
            alpha=float(state["alpha"]),
            fit_intercept=bool(state["fit_intercept"]),
            solver=str(state["solver"]),
        )
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.coef_ = np.asarray(state["coef"], dtype=np.float64) if state["coef"] is not None else None
        model.intercept_ = float(state["intercept"]) if state["intercept"] is not None else None
        model.effective_df_ = state.get("effective_df")
        model.effective_condition_number_ = state.get("effective_condition_number")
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
    def load(cls, path: Path | str) -> RidgeRegression:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))


class LassoRegression:
    """L1-regularized Linear Regression solved via Coordinate Descent with soft thresholding.

    Objective:
        J(w, b) = (1 / (2 * n)) * sum((X @ w + b - y)^2) + alpha * sum(abs(w))

    The intercept ``b`` is not penalized. Matches ``sklearn.linear_model.Lasso(alpha=alpha)``.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.01,
        fit_intercept: bool = True,
        max_iter: int = 2000,
        tol: float = 1e-6,
    ) -> None:
        alpha_val = float(alpha)
        if not np.isfinite(alpha_val) or alpha_val < 0.0:
            raise ValueError(f"alpha must be finite and non-negative; got {alpha}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1; got {max_iter}.")
        if tol <= 0.0 or not np.isfinite(tol):
            raise ValueError(f"tol must be finite and positive; got {tol}.")

        self.alpha = alpha_val
        self.fit_intercept = bool(fit_intercept)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.n_iter_: int = 0
        self.converged_: bool = False
        self.convergence_reason_: str = "not_fitted"
        self.max_kkt_violation_: float | None = None
        self.objective_history_: list[float] = []
        self.fit_duration_sec_: float = 0.0

    @property
    def is_fitted_(self) -> bool:
        return self.coef_ is not None and self.intercept_ is not None

    def _kkt_violation(
        self,
        X_work: np.ndarray,
        residual_vec: np.ndarray,
        w: np.ndarray,
        active_cols: np.ndarray,
    ) -> float:
        """Compute maximum KKT subdifferential violation on active (non-constant) columns."""
        n_samples = X_work.shape[0]
        # residual_vec = y_work - X_work @ w, so grad_loss = -(X_work.T @ residual_vec) / n
        grad_loss = -(X_work.T @ residual_vec) / float(n_samples)
        max_viol = 0.0
        for j in range(len(w)):
            if not active_cols[j]:
                continue
            if w[j] != 0.0:
                viol = abs(grad_loss[j] + self.alpha * np.sign(w[j]))
            else:
                viol = max(0.0, abs(grad_loss[j]) - self.alpha)
            if viol > max_viol:
                max_viol = float(viol)
        return max_viol

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> LassoRegression:
        """Fit Lasso weights via cyclic coordinate descent with soft thresholding."""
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
        t0 = time.perf_counter()

        if self.fit_intercept:
            X_offset = np.mean(X_arr, axis=0, dtype=np.float64)
            y_offset = float(np.mean(y_arr, dtype=np.float64))
            X_work_arr = X_arr - X_offset
            y_work_arr = y_arr - y_offset
        else:
            X_offset = np.zeros(n_features, dtype=np.float64)
            y_offset = 0.0
            X_work_arr = X_arr.copy()
            y_work_arr = y_arr.copy()

        gram = (X_work_arr.T @ X_work_arr) / float(n_samples)
        corr = (X_work_arr.T @ y_work_arr) / float(n_samples)
        col_sq_norms = np.diag(gram).astype(np.float64)
        active_cols = col_sq_norms > 1e-15
        y_loss_const = float(np.dot(y_work_arr, y_work_arr)) / (2.0 * n_samples)

        w = np.zeros(n_features, dtype=np.float64)
        grad_loss = -corr.copy()  # (1/n) * X_work^T (X_work @ w - y_work) = gram @ w - corr

        self.objective_history_ = []
        self.converged_ = False
        self.convergence_reason_ = "max_iter_reached"
        self.n_iter_ = 0

        for iteration in range(1, self.max_iter + 1):
            max_step = 0.0
            for j in range(n_features):
                if not active_cols[j]:
                    w[j] = 0.0
                    continue
                w_old = float(w[j])
                rho = -float(grad_loss[j]) + col_sq_norms[j] * w_old
                w_new = _soft_threshold(rho, self.alpha) / float(col_sq_norms[j])
                delta = w_new - w_old
                if delta != 0.0:
                    w[j] = w_new
                    grad_loss += delta * gram[:, j]
                    step = abs(delta)
                    if step > max_step:
                        max_step = step

            if iteration % 50 == 0 or max_step <= self.tol:
                grad_loss = gram @ w - corr

            data_loss = max(0.0, y_loss_const - float(np.dot(corr, w)) + 0.5 * float(w @ (gram @ w)))
            obj = data_loss + self.alpha * float(np.sum(np.abs(w)))
            self.objective_history_.append(obj)
            self.n_iter_ = iteration

            if max_step <= self.tol:
                kkt_viol = 0.0
                for j in range(n_features):
                    if not active_cols[j]:
                        continue
                    if w[j] != 0.0:
                        viol = abs(float(grad_loss[j]) + self.alpha * float(np.sign(w[j])))
                    else:
                        viol = max(0.0, abs(float(grad_loss[j])) - self.alpha)
                    if viol > kkt_viol:
                        kkt_viol = viol
                if kkt_viol <= max(self.tol * 10.0, 1e-5):
                    self.converged_ = True
                    self.convergence_reason_ = "kkt_and_step_tol"
                    self.max_kkt_violation_ = kkt_viol
                    break

        residual = y_work_arr - X_work_arr @ w
        self.max_kkt_violation_ = self._kkt_violation(X_work_arr, residual, w, active_cols)
        if not self.converged_ and self.max_kkt_violation_ <= max(self.tol * 10.0, 1e-5):
            self.converged_ = True
            self.convergence_reason_ = "kkt_tol"

        self.coef_ = w.astype(np.float64)
        self.intercept_ = float(y_offset - np.dot(X_offset, w)) if self.fit_intercept else 0.0
        self.n_features_in_ = int(n_features)
        self.n_samples_seen_ = int(n_samples)
        self.feature_names_in_ = resolved_names
        self.fit_duration_sec_ = time.perf_counter() - t0
        return self

    def objective_value(self, X: pd.DataFrame | ArrayLike, y: ArrayLike) -> float:
        """Evaluate exact Lasso objective J(w, b) on (X, y)."""
        if not self.is_fitted_:
            raise NotFittedError("LassoRegression must be fitted before evaluating objective.")
        assert self.coef_ is not None and self.intercept_ is not None
        X_arr, _ = _coerce_feature_matrix(X, expected_n_features=self.n_features_in_)
        y_arr = _coerce_target_vector(y, X_arr.shape[0])
        residual = (X_arr @ self.coef_ + self.intercept_) - y_arr
        return float(np.dot(residual, residual) / (2.0 * len(y_arr)) + self.alpha * np.sum(np.abs(self.coef_)))

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Predict target temperatures with fitted Lasso model."""
        if not self.is_fitted_:
            raise NotFittedError("LassoRegression must be fitted before predict.")
        assert self.coef_ is not None and self.intercept_ is not None
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        return (X_arr @ self.coef_ + self.intercept_).astype(np.float64)

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("LassoRegression must be fitted before serialization.")
        assert self.coef_ is not None
        return {
            "type": "LassoRegression",
            "alpha": self.alpha,
            "fit_intercept": self.fit_intercept,
            "max_iter": self.max_iter,
            "tol": self.tol,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "coef": self.coef_.tolist(),
            "intercept": self.intercept_,
            "n_iter": self.n_iter_,
            "converged": self.converged_,
            "convergence_reason": self.convergence_reason_,
            "max_kkt_violation": self.max_kkt_violation_,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> LassoRegression:
        if state.get("type") != "LassoRegression":
            raise ValueError("Invalid LassoRegression state payload.")
        model = cls(
            alpha=float(state["alpha"]),
            fit_intercept=bool(state["fit_intercept"]),
            max_iter=int(state["max_iter"]),
            tol=float(state["tol"]),
        )
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        model.coef_ = np.asarray(state["coef"], dtype=np.float64)
        model.intercept_ = float(state["intercept"])
        model.n_iter_ = int(state["n_iter"])
        model.converged_ = bool(state["converged"])
        model.convergence_reason_ = str(state["convergence_reason"])
        model.max_kkt_violation_ = state.get("max_kkt_violation")
        return model

    def save(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path | str) -> LassoRegression:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
