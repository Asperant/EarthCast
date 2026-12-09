"""Differentiable inverted Dropout layer with deterministic checkpoint-compatible RNG."""

from __future__ import annotations

from typing import Any

import numpy as np

from earthcast.autodiff.operations import ensure_tensor
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.module import Module


class Dropout(Module):
    """Inverted Dropout regularization module.

    During training (``self.training=True`` and ``p > 0``):
        ``mask ~ Bernoulli(1 - p)``
        ``output = input * mask / (1 - p)``

    During evaluation (``self.training=False`` or ``p == 0``):
        ``output = input``
    """

    def __init__(self, p: float = 0.5, *, seed: int = 42) -> None:
        super().__init__()
        if isinstance(p, bool):
            raise ValueError(f"Dropout probability p must be a float in [0, 1); got {p!r}.")
        prob = float(p)
        if not np.isfinite(prob) or prob < 0.0 or prob >= 1.0:
            raise ValueError(f"Dropout probability p must lie in [0.0, 1.0); got {p!r}.")
        self.p = prob
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

    def get_rng_state(self) -> dict[str, Any]:
        """Return JSON-serializable RNG state for deterministic training checkpointing."""
        return self._rng.bit_generator.state

    def set_rng_state(self, state: dict[str, Any]) -> None:
        """Restore RNG state from a saved dictionary."""
        self._rng.bit_generator.state = state

    def forward(self, x: Tensor, *, mask: np.ndarray | None = None) -> Tensor:
        xt = ensure_tensor(x)
        if not self.training or self.p == 0.0:
            return xt
        scale = 1.0 / (1.0 - self.p)
        if mask is None:
            keep_mask = (self._rng.random(xt.shape) >= self.p).astype(np.float64)
        else:
            raw_m = np.asarray(mask, dtype=np.float64)
            if raw_m.shape != xt.shape or not np.isfinite(raw_m).all():
                raise ValueError(f"Explicit dropout mask must be finite with shape {xt.shape}.")
            keep_mask = raw_m
        scale_t = Tensor(keep_mask * scale, requires_grad=False)
        return xt * scale_t

    def __repr__(self) -> str:
        return f"Dropout(p={self.p}, seed={self.seed})"
