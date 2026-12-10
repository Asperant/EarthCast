"""Differentiable sequence and batched-tensor operations for the EarthCast autodiff engine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from earthcast.autodiff.graph import _accumulate_grad
from earthcast.autodiff.operations import (
    _make_node,
    ensure_tensor,
    getitem,
    matmul,
    tensor_mean,
    tensor_sum,
    transpose,
)
from earthcast.autodiff.tensor import Tensor


def _normalize_axis(axis: int, ndim: int, *, allow_new_dim: bool = False) -> int:
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise TypeError(f"axis must be an integer, got {axis!r}.")
    limit = ndim + 1 if allow_new_dim else ndim
    ax = int(axis)
    if ax < -limit or ax >= limit:
        raise ValueError(f"axis {axis} out of bounds for rank {ndim}.")
    return ax + limit if ax < 0 else ax


def stack(tensors: Any, axis: int = 0) -> Tensor:
    """Stack a non-empty sequence of equal-shape Tensors along a new ``axis``."""
    seq = list(tensors)
    if not seq:
        raise ValueError("stack expects a non-empty sequence of Tensors.")
    ts = tuple(ensure_tensor(t) for t in seq)
    ref_shape = ts[0].shape
    for idx, t in enumerate(ts[1:], start=1):
        if t.shape != ref_shape:
            raise ValueError(f"All tensors in stack must share shape {ref_shape}; got {t.shape} at index {idx}.")
    ax = _normalize_axis(axis, ts[0].ndim, allow_new_dim=True)
    out_data = np.stack([t._data for t in ts], axis=ax).astype(np.float64)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        g_moved = np.moveaxis(g, ax, 0)
        for idx, t in enumerate(ts):
            if t.requires_grad:
                _accumulate_grad(bufs, t, g_moved[idx])

    return _make_node(out_data, ts, "stack", _backward)


def unbind(x: Tensor | Any, axis: int = 0) -> tuple[Tensor, ...]:
    """Split a Tensor into slices of rank ``ndim - 1`` along ``axis``."""
    t = ensure_tensor(x)
    if t.ndim == 0:
        raise ValueError("Cannot unbind a 0-D scalar Tensor.")
    ax = _normalize_axis(axis, t.ndim)
    size = t.shape[ax]
    prefix = (slice(None),) * ax
    return tuple(getitem(t, (*prefix, idx)) for idx in range(size))


def split(
    x: Tensor | Any,
    split_size_or_sections: int | Sequence[int],
    axis: int = 0,
) -> tuple[Tensor, ...]:
    """Split a Tensor into contiguous chunks along ``axis``."""
    t = ensure_tensor(x)
    if t.ndim == 0:
        raise ValueError("Cannot split a 0-D scalar Tensor.")
    ax = _normalize_axis(axis, t.ndim)
    total = int(t.shape[ax])
    if isinstance(split_size_or_sections, (int, np.integer)) and not isinstance(split_size_or_sections, bool):
        step = int(split_size_or_sections)
        if step < 1:
            raise ValueError(f"split size must be >= 1; got {step}.")
        bounds = [(start, min(start + step, total)) for start in range(0, total, step)]
    else:
        sections = [int(s) for s in split_size_or_sections]
        if any(s < 0 for s in sections) or sum(sections) != total:
            raise ValueError(
                f"Split sections {sections} do not match axis size {total}."
            )
        bounds = []
        cur = 0
        for s in sections:
            bounds.append((cur, cur + s))
            cur += s
    prefix = (slice(None),) * ax
    return tuple(getitem(t, (*prefix, slice(a, b))) for a, b in bounds)


def swapaxes(x: Tensor | Any, axis1: int, axis2: int) -> Tensor:
    """Interchange two axes of a Tensor."""
    t = ensure_tensor(x)
    a1 = _normalize_axis(axis1, t.ndim)
    a2 = _normalize_axis(axis2, t.ndim)
    axes = list(range(t.ndim))
    axes[a1], axes[a2] = axes[a2], axes[a1]
    return transpose(t, tuple(axes))


def bmm(a: Tensor | Any, b: Tensor | Any) -> Tensor:
    """Batched 3D matrix multiplication ``(B, M, K) @ (B, K, N) -> (B, M, N)``."""
    ta = ensure_tensor(a)
    tb = ensure_tensor(b)
    if ta.ndim != 3 or tb.ndim != 3:
        raise ValueError(f"bmm expects two 3D tensors; got shapes {ta.shape} and {tb.shape}.")
    if ta.shape[0] != tb.shape[0] or ta.shape[2] != tb.shape[1]:
        raise ValueError(f"Incompatible shapes for bmm: {ta.shape} and {tb.shape}.")
    return matmul(ta, tb)


def sequence_mean(x: Tensor | Any, axis: int = 1, keepdims: bool = False) -> Tensor:
    """Differentiable mean reduction over the sequence axis (default axis=1)."""
    t = ensure_tensor(x)
    ax = _normalize_axis(axis, t.ndim)
    return tensor_mean(t, axis=ax, keepdims=keepdims)


def sequence_sum(x: Tensor | Any, axis: int = 1, keepdims: bool = False) -> Tensor:
    """Differentiable sum reduction over the sequence axis (default axis=1)."""
    t = ensure_tensor(x)
    ax = _normalize_axis(axis, t.ndim)
    return tensor_sum(t, axis=ax, keepdims=keepdims)
