"""Gradient norm and value clipping utilities with strict non-finite rejection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from earthcast.autodiff.tensor import Tensor


def _collect_active_grads(parameters: Sequence[Tensor]) -> list[tuple[Tensor, np.ndarray]]:
    active: list[tuple[Tensor, np.ndarray]] = []
    for idx, p in enumerate(parameters):
        if p.grad is None:
            continue
        g = np.asarray(p.grad, dtype=np.float64)
        if not np.isfinite(g).all():
            raise ValueError(
                f"Cannot clip non-finite gradient on parameter index {idx} (NaN or Inf encountered)."
            )
        active.append((p, g))
    return active


def compute_stable_global_norm(arrays: Sequence[np.ndarray]) -> float:
    """Compute Euclidean global L2 norm stably using max-magnitude scaling against overflow."""
    if not arrays:
        return 0.0
    max_abs = max(float(np.max(np.abs(a))) if a.size > 0 else 0.0 for a in arrays)
    if max_abs == 0.0:
        return 0.0
    scaled_sq = 0.0
    for a in arrays:
        if a.size == 0:
            continue
        scaled = a / max_abs
        scaled_sq += float(np.sum(scaled * scaled, dtype=np.float64))
    return float(max_abs * np.sqrt(scaled_sq))


def clip_grad_norm(
    parameters: Sequence[Tensor],
    max_norm: float,
) -> dict[str, Any]:
    """Clip global L2 gradient norm across ``parameters`` in place before optimizer step.

    Matches ``torch.nn.utils.clip_grad_norm_`` (``norm_type=2.0``) scaling
    semantics while explicitly rejecting NaN or infinite gradients.
    """
    mn = float(max_norm)
    if not np.isfinite(mn) or mn <= 0.0:
        raise ValueError(f"max_norm must be positive and finite; got {max_norm!r}.")

    active = _collect_active_grads(parameters)
    pre_norm = compute_stable_global_norm([g for _, g in active])
    clip_coef = mn / (pre_norm + 1e-6)
    clipped = clip_coef < 1.0
    if clipped:
        for param, grad in active:
            param.grad = (grad * clip_coef).astype(np.float64)
        post_norm = compute_stable_global_norm([np.asarray(p.grad, dtype=np.float64) for p, _ in active])
    else:
        post_norm = pre_norm

    return {
        "pre_clip_norm": float(pre_norm),
        "post_clip_norm": float(post_norm),
        "clipped": bool(clipped),
        "clip_threshold": float(mn),
    }


def clip_grad_value(
    parameters: Sequence[Tensor],
    clip_value: float,
) -> dict[str, Any]:
    """Clip elementwise gradients to ``[-clip_value, +clip_value]`` after finiteness validation."""
    cv = float(clip_value)
    if not np.isfinite(cv) or cv <= 0.0:
        raise ValueError(f"clip_value must be positive and finite; got {clip_value!r}.")

    active = _collect_active_grads(parameters)
    pre_norm = compute_stable_global_norm([g for _, g in active])
    clipped = False
    for param, grad in active:
        if np.any(np.abs(grad) > cv):
            clipped = True
            param.grad = np.clip(grad, -cv, cv).astype(np.float64)
    post_norm = (
        compute_stable_global_norm([np.asarray(p.grad, dtype=np.float64) for p, _ in active])
        if clipped
        else pre_norm
    )
    return {
        "pre_clip_norm": float(pre_norm),
        "post_clip_norm": float(post_norm),
        "clipped": bool(clipped),
        "clip_value": float(cv),
    }
