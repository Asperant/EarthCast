"""Adapter connecting autodiff Tensor parameters to Task 04 NumPy optimizers."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from earthcast.autodiff.tensor import Tensor
from earthcast.optimization.base import Optimizer


def zero_grad(parameters: Sequence[Tensor]) -> None:
    """Clear accumulated gradients on all parameter Tensors."""
    for idx, param in enumerate(parameters):
        if not isinstance(param, Tensor):
            raise TypeError(f"Expected Tensor at index {idx}; got {type(param).__name__}.")
        param.zero_grad()


def collect_gradients(parameters: Sequence[Tensor]) -> list[np.ndarray]:
    """Validate and collect float64 gradient arrays preserving exact parameter ordering."""
    if len(parameters) == 0:
        raise ValueError("parameters must not be empty.")
    grads: list[np.ndarray] = []
    seen_ids: set[int] = set()
    for idx, param in enumerate(parameters):
        if not isinstance(param, Tensor):
            raise TypeError(f"Expected Tensor at index {idx}; got {type(param).__name__}.")
        pid = id(param)
        if pid in seen_ids:
            raise ValueError(
                f"Duplicate Tensor reference at index {idx}; shared parameters must be deduplicated before optimizer updates."
            )
        seen_ids.add(pid)
        if not param.is_leaf:
            raise ValueError(f"Parameter at index {idx} is not a leaf Tensor.")
        if not param.requires_grad:
            raise ValueError(f"Parameter at index {idx} has requires_grad=False.")
        if param.grad is None:
            raise ValueError(
                f"Parameter at index {idx} has grad=None; call loss.backward() before optimizer_step()."
            )
        g = np.asarray(param.grad, dtype=np.float64)
        if not np.isfinite(g).all():
            raise ValueError(f"Gradient for parameter {idx} contains NaN or infinite values.")
        grads.append(g.copy())
    return grads


def optimizer_step(parameters: Sequence[Tensor], optimizer: Optimizer) -> list[Tensor]:
    """Advance trainable Tensor parameters one step using a Task 04 ``Optimizer``.

    Updates parameters in place via ``Tensor._apply_optimizer_update`` so Python
    object identities and optimizer parameter-ordering correspondence are preserved
    without retaining obsolete graph dependencies. Duplicate parameter references
    and invalid updates are rejected atomically before mutating optimizer state or
    any parameter values.
    """
    if not isinstance(optimizer, Optimizer):
        raise TypeError(f"optimizer must be an Optimizer instance; got {type(optimizer).__name__}.")
    grad_arrays = collect_gradients(parameters)
    param_arrays = [p.numpy() for p in parameters]
    prev_opt_state = optimizer.get_state()
    try:
        updated_arrays = optimizer.step(param_arrays, grad_arrays)
        if len(updated_arrays) != len(parameters):
            raise ValueError("Optimizer returned mismatched parameter count.")
        validated_updates: list[np.ndarray] = []
        for idx, (param, new_arr) in enumerate(zip(parameters, updated_arrays)):
            arr = np.asarray(new_arr, dtype=np.float64)
            if arr.shape != param.shape:
                raise ValueError(
                    f"Updated parameter shape {arr.shape} at index {idx} must match {param.shape}."
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"Updated parameter at index {idx} overflowed to non-finite values.")
            validated_updates.append(arr)
    except Exception:
        optimizer.load_state(prev_opt_state)
        raise

    for param, clean_arr in zip(parameters, validated_updates):
        param._apply_optimizer_update(clean_arr)
    return list(parameters)
