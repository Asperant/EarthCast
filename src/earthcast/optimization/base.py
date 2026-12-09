"""Reusable NumPy optimization primitives, batch scheduling, and gradient checks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np


def _validate_positive_float(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be a finite positive float; got {value!r}.")
    return val


def _validate_unit_interval(name: str, value: float, *, allow_zero: bool = True) -> float:
    val = float(value)
    lower_ok = val >= 0.0 if allow_zero else val > 0.0
    if not np.isfinite(val) or not lower_ok or val >= 1.0:
        raise ValueError(f"{name} must be in {'[0, 1)' if allow_zero else '(0, 1)'}; got {value!r}.")
    return val


def _validate_params_and_grads(
    params: Sequence[np.ndarray],
    grads: Sequence[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    if len(params) == 0:
        raise ValueError("params must not be empty.")
    if len(params) != len(grads):
        raise ValueError(
            f"params length ({len(params)}) must match grads length ({len(grads)})."
        )
    param_arrays: list[np.ndarray] = []
    grad_arrays: list[np.ndarray] = []
    for idx, (p, g) in enumerate(zip(params, grads)):
        p_arr = np.asarray(p, dtype=np.float64)
        g_arr = np.asarray(g, dtype=np.float64)
        if p_arr.shape != g_arr.shape:
            raise ValueError(
                f"Shape mismatch at parameter {idx}: param {p_arr.shape} vs grad {g_arr.shape}."
            )
        if not np.isfinite(p_arr).all():
            raise ValueError(f"Parameter tensor {idx} contains NaN or infinite values.")
        if not np.isfinite(g_arr).all():
            raise ValueError(f"Gradient tensor {idx} contains NaN or infinite values.")
        param_arrays.append(p_arr)
        grad_arrays.append(g_arr)
    return param_arrays, grad_arrays


class Optimizer(ABC):
    """Abstract base class for stateful float64 NumPy first-order optimizers."""

    name: str = "optimizer"

    def __init__(self, learning_rate: float) -> None:
        self.learning_rate = _validate_positive_float("learning_rate", learning_rate)
        self.update_count: int = 0
        self.state: dict[str, Any] = {}

    def reset(self) -> None:
        """Reset optimizer internal state and parameter-update counter."""
        self.update_count = 0
        self.state.clear()

    @staticmethod
    def _clone_state_dict(state: dict[str, Any]) -> dict[str, Any]:
        cloned: dict[str, Any] = {}
        for key, value in state.items():
            if isinstance(value, list):
                cloned[key] = [
                    np.asarray(item, dtype=np.float64).copy()
                    if isinstance(item, np.ndarray)
                    else item
                    for item in value
                ]
            elif isinstance(value, np.ndarray):
                cloned[key] = value.copy()
            elif isinstance(value, dict):
                cloned[key] = Optimizer._clone_state_dict(value)
            else:
                cloned[key] = value
        return cloned

    def step(
        self,
        params: Sequence[np.ndarray],
        grads: Sequence[np.ndarray],
    ) -> list[np.ndarray]:
        """Validate inputs, advance optimizer state transactionally, and return new parameters."""
        param_arrays, grad_arrays = _validate_params_and_grads(params, grads)
        prev_count = self.update_count
        prev_state = self._clone_state_dict(self.state)
        try:
            self.update_count += 1
            updated = self._apply_update(param_arrays, grad_arrays)
            if len(updated) != len(param_arrays):
                raise ValueError(
                    f"Optimizer returned {len(updated)} arrays for {len(param_arrays)} parameters."
                )
            clean_updated: list[np.ndarray] = []
            for idx, (orig, new_arr) in enumerate(zip(param_arrays, updated)):
                arr = np.asarray(new_arr, dtype=np.float64)
                if arr.shape != orig.shape:
                    raise ValueError(
                        f"Updated parameter shape {arr.shape} at index {idx} must match {orig.shape}."
                    )
                if not np.isfinite(arr).all():
                    raise ValueError(f"Updated parameter at index {idx} overflowed to non-finite values.")
                clean_updated.append(arr)
        except Exception:
            self.update_count = prev_count
            self.state = prev_state
            raise
        return clean_updated

    @abstractmethod
    def _apply_update(
        self,
        params: list[np.ndarray],
        grads: list[np.ndarray],
    ) -> list[np.ndarray]:
        """Compute updated float64 parameter arrays for one optimizer step."""

    def get_config(self) -> dict[str, Any]:
        """Return JSON-serializable optimizer hyperparameters."""
        return {"name": self.name, "learning_rate": self.learning_rate}

    def get_state(self) -> dict[str, Any]:
        """Return JSON-serializable optimizer state."""
        serialized_state: dict[str, Any] = {}
        for key, value in self.state.items():
            if isinstance(value, list):
                serialized_state[key] = [np.asarray(arr, dtype=np.float64).tolist() for arr in value]
            else:
                serialized_state[key] = value
        return {
            "config": self.get_config(),
            "update_count": int(self.update_count),
            "state": serialized_state,
        }

    def load_state(self, payload: dict[str, Any]) -> None:
        """Validate and atomically restore optimizer state from a serialized dictionary."""
        if not isinstance(payload, dict) or "update_count" not in payload:
            raise ValueError("Optimizer state payload must be a dict containing 'update_count'.")
        update_count = int(payload["update_count"])
        if update_count < 0:
            raise ValueError(f"Optimizer update_count must be >= 0; got {update_count}.")
        raw_state = payload.get("state", {})
        if not isinstance(raw_state, dict):
            raise ValueError("Optimizer state payload 'state' must be a dict.")
        restored: dict[str, Any] = {}
        for key, value in raw_state.items():
            if isinstance(value, list):
                arr_list = [np.asarray(item, dtype=np.float64) for item in value]
                for idx, arr in enumerate(arr_list):
                    if not np.isfinite(arr).all():
                        raise ValueError(f"Optimizer state '{key}[{idx}]' contains non-finite values.")
                restored[key] = arr_list
            else:
                restored[key] = value
        self.update_count = update_count
        self.state = restored


def iter_batches(
    n_samples: int,
    batch_size: int | None = None,
    *,
    shuffle: bool = True,
    rng: np.random.Generator | None = None,
) -> Iterator[np.ndarray]:
    """Yield index arrays for full-batch, mini-batch, or single-sample SGD iteration."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be at least 1; got {n_samples}.")
    if batch_size is not None and batch_size < 1:
        raise ValueError(f"batch_size must be at least 1 or None; got {batch_size}.")

    effective_batch = n_samples if batch_size is None else min(int(batch_size), n_samples)
    if shuffle and effective_batch < n_samples:
        generator = rng if rng is not None else np.random.default_rng()
        indices = generator.permutation(n_samples)
    else:
        indices = np.arange(n_samples, dtype=np.int64)

    for start in range(0, n_samples, effective_batch):
        yield indices[start : start + effective_batch]


def finite_difference_gradient_check(
    objective_fn: Callable[[Sequence[np.ndarray]], float],
    params: Sequence[np.ndarray],
    analytical_grads: Sequence[np.ndarray],
    *,
    epsilon: float = 1e-6,
    non_smooth_mask: Sequence[np.ndarray] | None = None,
) -> dict[str, Any]:
    """Verify analytical gradients against central finite differences.

    Parameters
    ----------
    objective_fn:
        Callable returning scalar float64 objective J(params).
    params:
        Parameter arrays at which to verify gradients.
    analytical_grads:
        Analytical gradients corresponding to ``params``.
    epsilon:
        Central difference step size (default ``1e-6``).
    non_smooth_mask:
        Optional boolean arrays matching ``params`` indicating coordinates where
        the objective is non-differentiable (for example, ``|w_j| <= epsilon``
        under L1 regularization). Those coordinates are excluded from ordinary
        derivative comparison and reported explicitly.
    """
    eps = _validate_positive_float("epsilon", epsilon)
    param_arrays, grad_arrays = _validate_params_and_grads(params, analytical_grads)
    if non_smooth_mask is not None and len(non_smooth_mask) != len(param_arrays):
        raise ValueError("non_smooth_mask must match params length.")

    numerical_grads: list[np.ndarray] = []
    max_abs_error = 0.0
    max_rel_error = 0.0
    checked_count = 0
    excluded_nondiff_count = 0
    per_tensor: list[dict[str, Any]] = []

    for idx, (param, ana_grad) in enumerate(zip(param_arrays, grad_arrays)):
        num_grad = np.full(param.shape, np.nan, dtype=np.float64)
        mask = (
            np.asarray(non_smooth_mask[idx], dtype=bool)
            if non_smooth_mask is not None
            else np.zeros(param.shape, dtype=bool)
        )
        if mask.shape != param.shape:
            raise ValueError(f"non_smooth_mask[{idx}] shape {mask.shape} != param {param.shape}.")

        tensor_abs = 0.0
        tensor_rel = 0.0
        tensor_checked = 0
        tensor_excluded = 0

        for flat_idx in range(param.size):
            if mask.flat[flat_idx]:
                excluded_nondiff_count += 1
                tensor_excluded += 1
                continue

            p_plus = [arr.copy() for arr in param_arrays]
            p_minus = [arr.copy() for arr in param_arrays]
            p_plus[idx].flat[flat_idx] += eps
            p_minus[idx].flat[flat_idx] -= eps

            j_plus = float(objective_fn(p_plus))
            j_minus = float(objective_fn(p_minus))
            num_val = (j_plus - j_minus) / (2.0 * eps)
            ana_val = float(ana_grad.flat[flat_idx])
            num_grad.flat[flat_idx] = num_val

            abs_err = abs(ana_val - num_val)
            denom = max(1e-12, abs(ana_val), abs(num_val))
            rel_err = abs_err / denom

            max_abs_error = max(max_abs_error, abs_err)
            max_rel_error = max(max_rel_error, rel_err)
            tensor_abs = max(tensor_abs, abs_err)
            tensor_rel = max(tensor_rel, rel_err)
            checked_count += 1
            tensor_checked += 1

        numerical_grads.append(num_grad)
        per_tensor.append(
            {
                "tensor_index": idx,
                "shape": list(param.shape),
                "checked_elements": tensor_checked,
                "excluded_nondifferentiable_elements": tensor_excluded,
                "max_abs_error": tensor_abs,
                "max_rel_error": tensor_rel,
            }
        )

    return {
        "epsilon": eps,
        "checked_elements": checked_count,
        "excluded_nondifferentiable_elements": excluded_nondiff_count,
        "max_abs_error": max_abs_error,
        "max_rel_error": max_rel_error,
        "per_tensor": per_tensor,
        "numerical_grads": [arr.tolist() for arr in numerical_grads],
    }
