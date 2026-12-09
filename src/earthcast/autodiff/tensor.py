"""NumPy-backed float64 Tensor primitive with graph-integrity protections."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from earthcast.autodiff.graph import reverse_mode_backward

ArrayLike = Any


def _coerce_tensor_array(data: ArrayLike) -> np.ndarray:
    """Validate and convert input into an immutable float64 NumPy ndarray."""
    if isinstance(data, Tensor):
        arr = data._data.copy()
    else:
        raw = np.asarray(data)
        if raw.dtype == np.bool_ or np.issubdtype(raw.dtype, np.complexfloating) or raw.dtype.kind in {"O", "U", "S", "V"}:
            raise TypeError(f"Tensor requires real numeric data; got dtype {raw.dtype!r}.")
        try:
            arr = np.asarray(raw, dtype=np.float64).copy()
        except (TypeError, ValueError) as exc:
            raise TypeError(f"Could not convert input to float64 Tensor array: {exc}") from exc

    if not np.isfinite(arr).all():
        raise ValueError("Tensor data must contain only finite values (NaN and +/-Inf are rejected).")
    arr.flags.writeable = False
    return arr


class Tensor:
    """Float64 NumPy tensor node participating in a dynamic computational graph.

    Mutation Policy
    ---------------
    ``tensor.data`` returns a read-only ``float64`` NumPy view and direct attribute
    reassignment (``tensor.data = ...``) is disallowed so in-place writes cannot silently
    invalidate recorded backward closures. Optimizer updates must go through
    ``optimizer_step(parameters, optimizer)`` (which uses ``_apply_optimizer_update`` on
    leaf tensors only) or construct a new ``Tensor``.
    """

    __array_priority__ = 1000

    def __init__(
        self,
        data: ArrayLike,
        requires_grad: bool = False,
        *,
        _children: tuple[Tensor, ...] = (),
        _child_versions: tuple[int, ...] | None = None,
        _op: str = "",
        _backward: Callable[[np.ndarray, dict[int, np.ndarray]], None] | None = None,
        label: str | None = None,
    ) -> None:
        self._data: np.ndarray = _coerce_tensor_array(data)
        self.requires_grad: bool = bool(requires_grad)
        self._grad: np.ndarray | None = None
        self._children: tuple[Tensor, ...] = tuple(_children)
        self._child_versions: tuple[int, ...] = (
            tuple(c._version for c in self._children)
            if _child_versions is None
            else tuple(int(v) for v in _child_versions)
        )
        self._op: str = str(_op)
        self._backward: Callable[[np.ndarray, dict[int, np.ndarray]], None] | None = _backward
        self.label: str | None = label
        self._version: int = 0

    @property
    def data(self) -> np.ndarray:
        """Read-only float64 view of the underlying array."""
        view = self._data.view()
        view.flags.writeable = False
        return view

    @data.setter
    def data(self, _value: Any) -> None:
        raise RuntimeError(
            "Direct reassignment of Tensor.data is disabled to preserve computational graph integrity. "
            "Use optimizer_step() on leaf parameters or create a new Tensor."
        )

    @property
    def grad(self) -> np.ndarray | None:
        """Accumulated gradient array (float64) for leaf tensors with requires_grad=True."""
        return self._grad

    @grad.setter
    def grad(self, value: np.ndarray | None) -> None:
        if value is None:
            self._grad = None
            return
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != self.shape:
            raise ValueError(f"Assigned grad shape {arr.shape} does not match Tensor shape {self.shape}.")
        if not np.isfinite(arr).all():
            raise ValueError("Assigned grad contains NaN or infinite values.")
        self._grad = arr.copy()

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._data.shape)

    @property
    def ndim(self) -> int:
        return int(self._data.ndim)

    @property
    def size(self) -> int:
        return int(self._data.size)

    @property
    def dtype(self) -> np.dtype[np.float64]:
        return self._data.dtype

    @property
    def is_leaf(self) -> bool:
        return len(self._children) == 0 and self._backward is None

    def _apply_optimizer_update(self, new_data: np.ndarray) -> None:
        """Explicit internal parameter-update hook reserved strictly for leaf tensors."""
        if not self.is_leaf:
            raise RuntimeError("Optimizer updates may only be applied to leaf parameter Tensors.")
        if not self.requires_grad:
            raise RuntimeError("Cannot apply optimizer update to a Tensor with requires_grad=False.")
        arr = np.asarray(new_data, dtype=np.float64)
        if arr.shape != self.shape:
            raise ValueError(
                f"Updated parameter shape {arr.shape} must match existing shape {self.shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError("Updated parameter tensor contains NaN or infinite values.")
        clean = arr.copy()
        clean.flags.writeable = False
        self._data = clean
        self._version += 1

    def backward(self, gradient: ArrayLike | None = None) -> None:
        """Compute gradients of this Tensor with respect to graph leaves via reverse-mode autodiff."""
        if not self.requires_grad:
            raise RuntimeError("Cannot call backward() on a Tensor with requires_grad=False.")
        reverse_mode_backward(self, gradient=gradient)

    def zero_grad(self) -> None:
        """Reset stored gradient buffer to None."""
        self._grad = None

    def detach(self) -> Tensor:
        """Return a new leaf constant Tensor sharing no computational graph history."""
        return Tensor(self._data.copy(), requires_grad=False, label=self.label)

    def item(self) -> float:
        """Return Python float value for scalar or single-element Tensor."""
        if self._data.size != 1:
            raise ValueError(f"item() requires a single-element Tensor; got shape {self.shape}.")
        return float(self._data.reshape(()))

    def numpy(self) -> np.ndarray:
        """Return a fresh writable detached float64 copy of the tensor values."""
        return self._data.copy()

    def __repr__(self) -> str:
        op_part = f", grad_fn=<{self._op}>" if self._op else (", requires_grad=True" if self.requires_grad else "")
        return f"Tensor(shape={self.shape}, data={self._data!r}{op_part})"

    # Arithmetic operators
    def __add__(self, other: Any) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.add(self, other)

    def __radd__(self, other: Any) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.add(other, self)

    def __sub__(self, other: Any) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.sub(self, other)

    def __rsub__(self, other: Any) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.sub(other, self)

    def __mul__(self, other: Any) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.mul(self, other)

    def __rmul__(self, other: Any) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.mul(other, self)

    def __truediv__(self, other: Any) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.div(self, other)

    def __rtruediv__(self, other: Any) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.div(other, self)

    def __neg__(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.neg(self)

    def __pos__(self) -> Tensor:
        return self

    def __pow__(self, exponent: int | float) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.pow_scalar(self, exponent)

    def __matmul__(self, other: Any) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.matmul(self, other)

    def __rmatmul__(self, other: Any) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.matmul(other, self)

    def __getitem__(self, key: Any) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.getitem(self, key)

    # Reductions, shape operations, and elementwise methods
    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.tensor_sum(self, axis=axis, keepdims=keepdims)

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.tensor_mean(self, axis=axis, keepdims=keepdims)

    def reshape(self, *shape: int) -> Tensor:
        from earthcast.autodiff import operations as ops

        target = shape[0] if (len(shape) == 1 and isinstance(shape[0], (tuple, list))) else shape
        return ops.reshape(self, tuple(int(d) for d in target))

    def transpose(self, *axes: int) -> Tensor:
        from earthcast.autodiff import operations as ops

        if not axes:
            return ops.transpose(self, None)
        ax = axes[0] if (len(axes) == 1 and isinstance(axes[0], (tuple, list))) else axes
        return ops.transpose(self, tuple(int(a) for a in ax))

    @property
    def T(self) -> Tensor:
        return self.transpose()

    def squeeze(self, axis: int | tuple[int, ...] | None = None) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.squeeze(self, axis=axis)

    def unsqueeze(self, axis: int) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.unsqueeze(self, axis=axis)

    def exp(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.exp(self)

    def log(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.log(self)

    def log1p(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.log1p(self)

    def sqrt(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.sqrt(self)

    def abs(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.tensor_abs(self)

    def tanh(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.tanh(self)

    def sigmoid(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.sigmoid(self)

    def relu(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.relu(self)

    def leaky_relu(self, negative_slope: float = 0.01) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.leaky_relu(self, negative_slope=negative_slope)

    def silu(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.silu(self)

    def gelu(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.gelu(self)

    def softplus(self) -> Tensor:
        from earthcast.autodiff import operations as ops

        return ops.softplus(self)
