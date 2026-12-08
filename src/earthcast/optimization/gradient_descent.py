"""Vanilla Gradient Descent optimizer."""

from __future__ import annotations

import numpy as np

from earthcast.optimization.base import Optimizer


class GradientDescent(Optimizer):
    """Standard first-order Gradient Descent: theta <- theta - lr * grad."""

    name = "gradient_descent"

    def _apply_update(
        self,
        params: list[np.ndarray],
        grads: list[np.ndarray],
    ) -> list[np.ndarray]:
        return [
            (param - self.learning_rate * grad).astype(np.float64)
            for param, grad in zip(params, grads)
        ]
