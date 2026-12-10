"""Differentiable float64 tensor operations and NumPy-compatible broadcasting reductions."""

from __future__ import annotations

from typing import Any

import numpy as np

from earthcast.autodiff.graph import _accumulate_grad, is_grad_enabled
from earthcast.autodiff.tensor import Tensor

SUPPORTED_OPERATIONS_SPEC: dict[str, Any] = {
    "arithmetic": [
        {"name": "add", "operator": "+", "broadcasting": True},
        {"name": "sub", "operator": "-", "broadcasting": True},
        {"name": "mul", "operator": "*", "broadcasting": True},
        {"name": "div", "operator": "/", "broadcasting": True, "domain_policy": "reject exact zero divisor"},
        {"name": "neg", "operator": "-x", "broadcasting": False},
        {"name": "pow_scalar", "operator": "x ** p", "domain_policy": "scalar real exponent p only; rejects negative base for non-integer p and x==0 backward for p<1 (p!=0)"},
    ],
    "elementwise": [
        {"name": "exp", "overflow_policy": "reject non-finite overflow; underflow to 0.0 allowed"},
        {"name": "log", "domain_policy": "reject x <= 0"},
        {"name": "log1p", "domain_policy": "reject x <= -1"},
        {"name": "sqrt", "domain_policy": "reject x < 0; reject x == 0 during backward when requires_grad=True"},
        {"name": "abs", "subgradient_at_zero": 0.0},
        {"name": "tanh", "overflow_policy": "bounded in [-1, 1]; expected saturation at large |x|"},
        {"name": "sigmoid", "stability": "branch-wise exp(-x) / exp(x) avoiding overflow"},
        {"name": "relu", "subgradient_at_zero": 0.0},
        {"name": "leaky_relu", "subgradient_at_zero": "negative_slope (default 0.01)"},
        {"name": "softplus", "stability": "logaddexp(0, x) with sigmoid backward"},
    ],
    "reductions": [
        {"name": "sum", "supports_axis": True, "supports_keepdims": True},
        {"name": "mean", "supports_axis": True, "supports_keepdims": True},
    ],
    "shape": [
        {"name": "reshape"},
        {"name": "transpose"},
        {"name": "squeeze"},
        {"name": "unsqueeze"},
        {"name": "getitem", "supports": "slices, integers, ellipsis, repeated integer index arrays (via np.add.at)"},
    ],
    "linalg": [
        {"name": "matmul", "supports": "1D dot, 2D matrix multiply, matrix-vector, vector-matrix, batched ND matmul"},
    ],
    "unsupported_operations": [
        "Higher-order derivatives (grad of grad / create_graph=True)",
        "Tensor-valued exponents (x ** y where y is a differentiable Tensor)",
        "In-place tensor arithmetic (x += y, x[i] = v) mutating computational graph inputs",
        "Complex-valued tensors, integer/bool gradient tensors, and GPU device execution",
        "Automatic arbitrary neural-network Module/Layer abstractions (deferred to Task 09)",
    ],
}


def ensure_tensor(value: Any) -> Tensor:
    """Convert scalar or array input into a constant Tensor when not already a Tensor."""
    if isinstance(value, Tensor):
        return value
    return Tensor(value, requires_grad=False)


def sum_to_shape(gradient: np.ndarray, target_shape: tuple[int, ...]) -> np.ndarray:
    """Reduce a broadcasted upstream gradient back to ``target_shape``."""
    g = np.asarray(gradient, dtype=np.float64)
    if target_shape == ():
        return np.asarray(np.sum(g, dtype=np.float64), dtype=np.float64).reshape(())

    while g.ndim > len(target_shape):
        g = np.sum(g, axis=0, dtype=np.float64)

    if g.ndim < len(target_shape):
        raise ValueError(
            f"Cannot reduce gradient of shape {gradient.shape} to higher-rank shape {target_shape}."
        )

    squeeze_axes = tuple(
        ax for ax, (g_dim, t_dim) in enumerate(zip(g.shape, target_shape)) if t_dim == 1 and g_dim != 1
    )
    if squeeze_axes:
        g = np.sum(g, axis=squeeze_axes, keepdims=True, dtype=np.float64)

    if g.shape != target_shape:
        raise ValueError(
            f"Broadcast reduction mismatch: reduced shape {g.shape} != target shape {target_shape}."
        )
    return g


def _check_finite_forward(out: np.ndarray, op_name: str) -> np.ndarray:
    arr = np.asarray(out, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"Numerical overflow or non-finite output in Tensor.{op_name}.")
    return arr


def _make_node(
    data: np.ndarray,
    children: tuple[Tensor, ...],
    op: str,
    backward_fn: Any,
) -> Tensor:
    req = is_grad_enabled() and any(c.requires_grad for c in children)
    return Tensor(
        data,
        requires_grad=req,
        _children=children if req else (),
        _child_versions=tuple(c._version for c in children) if req else (),
        _op=op if req else "",
        _backward=backward_fn if req else None,
    )


def add(a: Any, b: Any) -> Tensor:
    ta, tb = ensure_tensor(a), ensure_tensor(b)
    out_data = _check_finite_forward(ta._data + tb._data, "add")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, ta, sum_to_shape(g, ta.shape))
        _accumulate_grad(bufs, tb, sum_to_shape(g, tb.shape))

    return _make_node(out_data, (ta, tb), "add", _backward)


def sub(a: Any, b: Any) -> Tensor:
    ta, tb = ensure_tensor(a), ensure_tensor(b)
    out_data = _check_finite_forward(ta._data - tb._data, "sub")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, ta, sum_to_shape(g, ta.shape))
        _accumulate_grad(bufs, tb, sum_to_shape(-g, tb.shape))

    return _make_node(out_data, (ta, tb), "sub", _backward)


def mul(a: Any, b: Any) -> Tensor:
    ta, tb = ensure_tensor(a), ensure_tensor(b)
    out_data = _check_finite_forward(ta._data * tb._data, "mul")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, ta, sum_to_shape(g * tb._data, ta.shape))
        _accumulate_grad(bufs, tb, sum_to_shape(g * ta._data, tb.shape))

    return _make_node(out_data, (ta, tb), "mul", _backward)


def div(a: Any, b: Any) -> Tensor:
    ta, tb = ensure_tensor(a), ensure_tensor(b)
    if np.any(tb._data == 0.0):
        raise ValueError("Mathematical domain error: division by zero in Tensor division.")
    out_data = _check_finite_forward(ta._data / tb._data, "div")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, ta, sum_to_shape(g / tb._data, ta.shape))
        _accumulate_grad(bufs, tb, sum_to_shape(-g * ta._data / (tb._data ** 2), tb.shape))

    return _make_node(out_data, (ta, tb), "div", _backward)


def neg(a: Tensor) -> Tensor:
    out_data = -a._data

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, -g)

    return _make_node(out_data, (a,), "neg", _backward)


def pow_scalar(a: Tensor, exponent: int | float) -> Tensor:
    if isinstance(exponent, (bool, Tensor)) or not isinstance(exponent, (int, float, np.number)):
        raise TypeError(f"Tensor power supports real scalar exponents only; got {type(exponent).__name__}.")
    p = float(exponent)
    if not np.isfinite(p):
        raise ValueError(f"Power exponent must be finite; got {exponent!r}.")
    if p < 0.0 and np.any(a._data == 0.0):
        raise ValueError("Mathematical domain error: zero raised to a negative power.")
    if not float(p).is_integer() and np.any(a._data < 0.0):
        raise ValueError("Mathematical domain error: negative base raised to a non-integer power.")

    out_data = _check_finite_forward(np.power(a._data, p), "pow")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        if p == 0.0:
            _accumulate_grad(bufs, a, np.zeros_like(a._data))
            return
        if p == 1.0:
            _accumulate_grad(bufs, a, g)
            return
        if p < 1.0 and np.any(a._data == 0.0):
            raise ValueError(
                f"Derivative of x^{p} is undefined at x == 0.0."
            )
        local = p * np.power(a._data, p - 1.0)
        _accumulate_grad(bufs, a, g * local)

    return _make_node(out_data, (a,), f"pow({p:g})", _backward)


def exp(a: Tensor) -> Tensor:
    with np.errstate(over="ignore", under="ignore"):
        raw = np.exp(a._data)
    out_data = _check_finite_forward(raw, "exp")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, g * out_data)

    return _make_node(out_data, (a,), "exp", _backward)


def log(a: Tensor) -> Tensor:
    if np.any(a._data <= 0.0):
        raise ValueError("Mathematical domain error: log requires strictly positive values (> 0).")
    out_data = _check_finite_forward(np.log(a._data), "log")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, g / a._data)

    return _make_node(out_data, (a,), "log", _backward)


def log1p(a: Tensor) -> Tensor:
    if np.any(a._data <= -1.0):
        raise ValueError("Mathematical domain error: log1p requires inputs strictly greater than -1.")
    out_data = _check_finite_forward(np.log1p(a._data), "log1p")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, g / (1.0 + a._data))

    return _make_node(out_data, (a,), "log1p", _backward)


def sqrt(a: Tensor) -> Tensor:
    if np.any(a._data < 0.0):
        raise ValueError("Mathematical domain error: sqrt requires non-negative values (>= 0).")
    out_data = np.sqrt(a._data)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        if np.any(out_data == 0.0):
            raise ValueError("Derivative of sqrt is undefined at 0.0.")
        _accumulate_grad(bufs, a, g / (2.0 * out_data))

    return _make_node(out_data, (a,), "sqrt", _backward)


def tensor_abs(a: Tensor) -> Tensor:
    """Elementwise absolute value with subgradient convention sign(0) = 0.0."""
    out_data = np.abs(a._data)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, g * np.sign(a._data))

    return _make_node(out_data, (a,), "abs", _backward)


def tanh(a: Tensor) -> Tensor:
    out_data = np.tanh(a._data)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, g * (1.0 - out_data ** 2))

    return _make_node(out_data, (a,), "tanh", _backward)


def _stable_sigmoid_array(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0.0
    neg = ~pos
    with np.errstate(over="ignore", under="ignore"):
        out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
        exp_neg = np.exp(z[neg])
        out[neg] = exp_neg / (1.0 + exp_neg)
    return out


def sigmoid(a: Tensor) -> Tensor:
    out_data = _stable_sigmoid_array(a._data)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, g * out_data * (1.0 - out_data))

    return _make_node(out_data, (a,), "sigmoid", _backward)


def relu(a: Tensor) -> Tensor:
    """Rectified linear unit with subgradient convention relu'(0) = 0.0."""
    out_data = np.maximum(0.0, a._data)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        mask = (a._data > 0.0).astype(np.float64)
        _accumulate_grad(bufs, a, g * mask)

    return _make_node(out_data, (a,), "relu", _backward)


def leaky_relu(a: Tensor, negative_slope: float = 0.01) -> Tensor:
    """Leaky ReLU with subgradient negative_slope at x == 0.0."""
    if isinstance(negative_slope, bool):
        raise TypeError("negative_slope must be a real float, not bool.")
    slope = float(negative_slope)
    if not np.isfinite(slope):
        raise ValueError(f"negative_slope must be finite; got {negative_slope!r}.")
    out_data = np.where(a._data > 0.0, a._data, slope * a._data)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        local = np.where(a._data > 0.0, 1.0, slope)
        _accumulate_grad(bufs, a, g * local)

    return _make_node(out_data, (a,), f"leaky_relu({slope:g})", _backward)


def silu(a: Any) -> Tensor:
    """Compositional SiLU / Swish activation: ``x * sigmoid(x)``."""
    ta = ensure_tensor(a)
    return ta * ta.sigmoid()


_GELU_SQRT_2_OVER_PI = float(np.sqrt(2.0 / np.pi))


def gelu(a: Any) -> Tensor:
    """Compositional GELU (tanh approximation): ``0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))``."""
    ta = ensure_tensor(a)
    inner = _GELU_SQRT_2_OVER_PI * (ta + 0.044715 * (ta ** 3))
    return (0.5 * ta) * (1.0 + inner.tanh())


def softplus(a: Tensor) -> Tensor:
    """Numerically stable softplus log(1 + exp(x)) via logaddexp(0, x)."""
    out_data = np.logaddexp(0.0, a._data)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, g * _stable_sigmoid_array(a._data))

    return _make_node(out_data, (a,), "softplus", _backward)


def _expand_reduced_gradient(
    g: np.ndarray,
    in_shape: tuple[int, ...],
    axis: int | tuple[int, ...] | None,
    keepdims: bool,
) -> np.ndarray:
    if axis is None:
        if keepdims:
            return np.broadcast_to(g, in_shape).copy()
        return np.broadcast_to(g.reshape(()), in_shape).copy()
    if keepdims:
        return np.broadcast_to(g, in_shape).copy()
    axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(int(ax) for ax in axis)
    norm_axes = tuple(ax % len(in_shape) for ax in axes)
    expanded = np.expand_dims(g, axis=norm_axes)
    return np.broadcast_to(expanded, in_shape).copy()


def tensor_sum(
    a: Tensor,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    out_raw = np.sum(a._data, axis=axis, keepdims=keepdims, dtype=np.float64)
    out_data = np.asarray(out_raw, dtype=np.float64)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, _expand_reduced_gradient(g, a.shape, axis, keepdims))

    return _make_node(out_data, (a,), "sum", _backward)


def tensor_mean(
    a: Tensor,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Tensor:
    if a.size == 0:
        raise ValueError("Cannot compute mean of an empty Tensor.")
    out_raw = np.mean(a._data, axis=axis, keepdims=keepdims, dtype=np.float64)
    out_data = np.asarray(out_raw, dtype=np.float64)
    scale = float(a.size // max(1, out_data.size))

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, _expand_reduced_gradient(g, a.shape, axis, keepdims) / scale)

    return _make_node(out_data, (a,), "mean", _backward)


def reshape(a: Tensor, new_shape: tuple[int, ...]) -> Tensor:
    out_data = a._data.reshape(new_shape)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, g.reshape(a.shape))

    return _make_node(out_data, (a,), "reshape", _backward)


def transpose(a: Tensor, axes: tuple[int, ...] | None = None) -> Tensor:
    out_data = np.transpose(a._data, axes=axes)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        if axes is None:
            _accumulate_grad(bufs, a, np.transpose(g))
        else:
            norm_axes = [ax % a.ndim for ax in axes]
            inv_axes = tuple(np.argsort(norm_axes).tolist())
            _accumulate_grad(bufs, a, np.transpose(g, axes=inv_axes))

    return _make_node(out_data, (a,), "transpose", _backward)


def squeeze(a: Tensor, axis: int | tuple[int, ...] | None = None) -> Tensor:
    out_data = np.squeeze(a._data, axis=axis)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, g.reshape(a.shape))

    return _make_node(out_data, (a,), "squeeze", _backward)


def unsqueeze(a: Tensor, axis: int) -> Tensor:
    out_data = np.expand_dims(a._data, axis=int(axis))

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        _accumulate_grad(bufs, a, g.reshape(a.shape))

    return _make_node(out_data, (a,), "unsqueeze", _backward)


def matmul(a: Any, b: Any) -> Tensor:
    """Matrix multiplication supporting 1D vectors, 2D matrices, and batched ND tensors."""
    ta, tb = ensure_tensor(a), ensure_tensor(b)
    if ta.ndim == 0 or tb.ndim == 0:
        raise ValueError("matmul does not accept 0-D scalar Tensors; use * for scalar multiplication.")
    out_data = _check_finite_forward(np.matmul(ta._data, tb._data), "matmul")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        if ta.ndim == 1 and tb.ndim == 1:
            _accumulate_grad(bufs, ta, g * tb._data)
            _accumulate_grad(bufs, tb, g * ta._data)
        elif ta.ndim == 2 and tb.ndim == 2:
            _accumulate_grad(bufs, ta, g @ tb._data.T)
            _accumulate_grad(bufs, tb, ta._data.T @ g)
        elif ta.ndim == 2 and tb.ndim == 1:
            _accumulate_grad(bufs, ta, np.outer(g, tb._data))
            _accumulate_grad(bufs, tb, ta._data.T @ g)
        elif ta.ndim == 1 and tb.ndim == 2:
            _accumulate_grad(bufs, ta, tb._data @ g)
            _accumulate_grad(bufs, tb, np.outer(ta._data, g))
        else:
            # General batched ND fallback (promotes 1D operands cleanly then reduces)
            a_arr = ta._data[None, :] if ta.ndim == 1 else ta._data
            b_arr = tb._data[:, None] if tb.ndim == 1 else tb._data
            g_arr = g
            if ta.ndim == 1:
                g_arr = np.expand_dims(g_arr, axis=-2)
            if tb.ndim == 1:
                g_arr = np.expand_dims(g_arr, axis=-1)
            da_full = np.matmul(g_arr, np.swapaxes(b_arr, -1, -2))
            db_full = np.matmul(np.swapaxes(a_arr, -1, -2), g_arr)
            if ta.ndim == 1:
                da_full = np.squeeze(da_full, axis=-2)
            if tb.ndim == 1:
                db_full = np.squeeze(db_full, axis=-1)
            _accumulate_grad(bufs, ta, sum_to_shape(da_full, ta.shape))
            _accumulate_grad(bufs, tb, sum_to_shape(db_full, tb.shape))

    return _make_node(out_data, (ta, tb), "matmul", _backward)


def getitem(a: Tensor, key: Any) -> Tensor:
    """Differentiable indexing and slicing with exact repeated-index accumulation."""
    out_data = np.asarray(a._data[key], dtype=np.float64)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        grad_in = np.zeros(a.shape, dtype=np.float64)
        if key is None:
            grad_in = grad_in + g.reshape(a.shape)
        elif isinstance(key, tuple) and any(k is None for k in key):
            # Track where None axes land in output (only simple non-Ellipsis or basic expansion)
            if Ellipsis in key:
                raise ValueError("Backward through getitem combining Ellipsis and None is unsupported.")
            out_pos = 0
            none_axes: list[int] = []
            cleaned_key: list[Any] = []
            for k in key:
                if k is None:
                    none_axes.append(out_pos)
                    out_pos += 1
                else:
                    cleaned_key.append(k)
                    if not isinstance(k, (int, np.integer)):
                        out_pos += 1
            g_squeezed = np.squeeze(g, axis=tuple(none_axes))
            np.add.at(grad_in, tuple(cleaned_key), g_squeezed)
        else:
            np.add.at(grad_in, key, g)
        _accumulate_grad(bufs, a, grad_in)

    return _make_node(out_data, (a,), "getitem", _backward)


def concatenate(tensors: Any, axis: int = 0) -> Tensor:
    """Differentiable concatenation of a non-empty sequence of Tensors along ``axis``."""
    seq = list(tensors)
    if not seq:
        raise ValueError("concatenate expects a non-empty sequence of Tensors.")
    ts = tuple(ensure_tensor(t) for t in seq)
    ndim = ts[0].ndim
    if ndim == 0:
        raise ValueError("0-D scalar Tensors cannot be concatenated.")
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise TypeError(f"axis must be an integer, got {axis!r}.")
    ax = int(axis)
    if ax < -ndim or ax >= ndim:
        raise ValueError(f"axis {axis} out of bounds for {ndim}-D tensors.")
    ax_norm = ax % ndim

    ref_shape = ts[0].shape
    for idx, t in enumerate(ts[1:], start=1):
        if t.ndim != ndim:
            raise ValueError(
                f"Tensor rank mismatch at index {idx}: {t.ndim} != {ndim}."
            )
        for dim_i, (d0, di) in enumerate(zip(ref_shape, t.shape)):
            if dim_i != ax_norm and d0 != di:
                raise ValueError(
                    f"Tensor shape mismatch at index {idx} dim {dim_i}: {t.shape} vs {ref_shape}."
                )

    out_data = _check_finite_forward(
        np.concatenate([t._data for t in ts], axis=ax_norm),
        "concatenate",
    )
    sizes = [t.shape[ax_norm] for t in ts]

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        g_arr = np.asarray(g, dtype=np.float64)
        offset = 0
        for t, sz in zip(ts, sizes):
            sl = [slice(None)] * ndim
            sl[ax_norm] = slice(offset, offset + sz)
            if t.requires_grad:
                _accumulate_grad(bufs, t, g_arr[tuple(sl)].copy())
            offset += sz

    return _make_node(out_data, ts, "concatenate", _backward)


def _normalize_softmax_axis(axis: int, ndim: int) -> int:
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise TypeError(f"axis must be an integer, got {axis!r}.")
    if ndim == 0:
        raise ValueError("softmax requires a tensor of rank >= 1.")
    ax = int(axis)
    if ax < -ndim or ax >= ndim:
        raise ValueError(f"axis {axis} out of bounds for rank {ndim}.")
    return ax % ndim


def softmax(x: Any, axis: int = -1, mask: np.ndarray | Any | None = None) -> Tensor:
    """Numerically stable differentiable softmax along ``axis``.

    Optional boolean ``mask`` follows ``True = allowed, False = excluded``.
    Excluded entries produce exact 0.0 probability and zero gradient without introducing -inf/NaN.
    Fully masked rows raise ``ValueError`` (fail-closed policy).
    """
    t = ensure_tensor(x)
    ax = _normalize_softmax_axis(axis, t.ndim)
    arr = t._data
    mask_b: np.ndarray | None = None
    if mask is not None:
        m_raw = mask._data if isinstance(mask, Tensor) else mask
        mask_arr = np.asarray(m_raw, dtype=bool)
        mask_b = np.broadcast_to(mask_arr, t.shape).copy()
        if not np.all(np.any(mask_b, axis=ax)):
            raise ValueError(
                "Fully masked row encountered in softmax; each slice along the softmax axis must have >= 1 True entry."
            )
        masked_vals = np.where(mask_b, arr, -np.inf)
        max_v = np.max(masked_vals, axis=ax, keepdims=True)
        safe_diff = np.where(mask_b, arr - max_v, 0.0)
        ex = np.where(mask_b, np.exp(safe_diff), 0.0)
    else:
        max_v = np.max(arr, axis=ax, keepdims=True)
        ex = np.exp(arr - max_v)
    denom = np.sum(ex, axis=ax, keepdims=True, dtype=np.float64)
    probs = _check_finite_forward(ex / denom, "softmax")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        g_arr = np.asarray(g, dtype=np.float64)
        if mask_b is not None:
            g_arr = np.where(mask_b, g_arr, 0.0)
        dot = np.sum(g_arr * probs, axis=ax, keepdims=True, dtype=np.float64)
        gx = probs * (g_arr - dot)
        if mask_b is not None:
            gx = np.where(mask_b, gx, 0.0)
        _accumulate_grad(bufs, t, gx)

    return _make_node(probs, (t,), "softmax", _backward)


def masked_softmax(x: Any, mask: np.ndarray | Any, axis: int = -1) -> Tensor:
    """Boolean-masked softmax alias (``True = allowed, False = excluded``)."""
    return softmax(x, axis=axis, mask=mask)


def log_softmax(x: Any, axis: int = -1) -> Tensor:
    """Numerically stable differentiable log-softmax along ``axis``."""
    t = ensure_tensor(x)
    ax = _normalize_softmax_axis(axis, t.ndim)
    arr = t._data
    max_v = np.max(arr, axis=ax, keepdims=True)
    shifted = arr - max_v
    lse = np.log(np.sum(np.exp(shifted), axis=ax, keepdims=True, dtype=np.float64))
    out_data = _check_finite_forward(shifted - lse, "log_softmax")
    probs = np.exp(out_data)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        g_arr = np.asarray(g, dtype=np.float64)
        gx = g_arr - probs * np.sum(g_arr, axis=ax, keepdims=True, dtype=np.float64)
        _accumulate_grad(bufs, t, gx)

    return _make_node(out_data, (t,), "log_softmax", _backward)
