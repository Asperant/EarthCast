"""Differentiable numerically stable loss functions and regularizers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from earthcast.autodiff.operations import ensure_tensor
from earthcast.autodiff.tensor import Tensor


def _as_detached_target(prediction: Tensor, target: Any, name: str) -> Tensor:
    pred = ensure_tensor(prediction)
    tgt = ensure_tensor(target).detach()
    if pred.shape != tgt.shape:
        raise ValueError(
            f"{name} requires matching prediction shape {pred.shape} and target shape {tgt.shape}."
        )
    if pred.size == 0:
        raise ValueError(f"{name} does not accept empty tensors.")
    return tgt


def mse_loss(prediction: Tensor, target: Any) -> Tensor:
    """Mean squared error: ``mean((prediction - target) ** 2)``."""
    pred = ensure_tensor(prediction)
    tgt = _as_detached_target(pred, target, "mse_loss")
    diff = pred - tgt
    return (diff ** 2).mean()


def half_mse_loss(prediction: Tensor, target: Any) -> Tensor:
    """Half mean squared error: ``0.5 * mean((prediction - target) ** 2)`` (Task 04 scaling)."""
    pred = ensure_tensor(prediction)
    tgt = _as_detached_target(pred, target, "half_mse_loss")
    diff = pred - tgt
    return 0.5 * (diff ** 2).mean()


def mae_loss(prediction: Tensor, target: Any) -> Tensor:
    """Mean absolute error: ``mean(|prediction - target|)`` with subgradient 0.0 at zero."""
    pred = ensure_tensor(prediction)
    tgt = _as_detached_target(pred, target, "mae_loss")
    return (pred - tgt).abs().mean()


def binary_cross_entropy_with_logits(
    logits: Tensor,
    target: Any,
    *,
    sample_weights: Any | None = None,
) -> Tensor:
    """Numerically stable binary cross-entropy via ``mean(softplus(logits) - y * logits)``.

    Never computes ``log(sigmoid(logits))``, avoiding underflow/log(0) at extreme logits.
    When ``sample_weights`` are supplied, weights are normalized to mean 1.0 matching Task 05.
    """
    z = ensure_tensor(logits)
    tgt = _as_detached_target(z, target, "binary_cross_entropy_with_logits")
    if np.any(tgt._data < 0.0) or np.any(tgt._data > 1.0):
        raise ValueError("binary_cross_entropy_with_logits targets must lie in [0, 1].")

    per_sample = z.softplus() - tgt * z
    if sample_weights is not None:
        sw = ensure_tensor(sample_weights).detach()
        if sw.shape != z.shape:
            raise ValueError(
                f"sample_weights shape {sw.shape} must match logits shape {z.shape}."
            )
        if np.any(sw._data < 0.0):
            raise ValueError("sample_weights must be non-negative.")
        mean_w = float(np.mean(sw._data))
        if mean_w <= 0.0 or not np.isfinite(mean_w):
            raise ValueError("sample_weights must have a finite positive mean.")
        sw_norm = Tensor(sw._data / mean_w, requires_grad=False)
        per_sample = sw_norm * per_sample
    return per_sample.mean()


def l2_regularization(
    weights: Tensor | Sequence[Tensor],
    l2_lambda: float,
) -> Tensor:
    """Half squared L2 penalty: ``(l2_lambda / 2) * sum(w ** 2)``."""
    lam = float(l2_lambda)
    if not np.isfinite(lam) or lam < 0.0:
        raise ValueError(f"l2_lambda must be finite and non-negative; got {l2_lambda!r}.")
    weight_list = [weights] if isinstance(weights, Tensor) else list(weights)
    if not weight_list:
        raise ValueError("l2_regularization requires at least one weight Tensor.")

    total = ensure_tensor(0.0)
    for w in weight_list:
        wt = ensure_tensor(w)
        total = total + (wt ** 2).sum()
    return (0.5 * lam) * total
