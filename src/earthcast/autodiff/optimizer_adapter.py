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
    for idx, param in enumerate(parameters):
        if not isinstance(param, Tensor):
            raise TypeError(f"Expected Tensor at index {idx}; got {type(param).__name__}.")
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
    without retaining obsolete graph dependencies.
    """
    if not isinstance(optimizer, Optimizer):
        raise TypeError(f"optimizer must be an Optimizer instance; got {type(optimizer).__name__}.")
    grad_arrays = collect_gradients(parameters)
    param_arrays = [p.numpy() for p in parameters]
    updated_arrays = optimizer.step(param_arrays, grad_arrays)
    for param, new_arr in zip(parameters, updated_arrays):
        param._apply_optimizer_update(new_arr)
    return list(parameters)
