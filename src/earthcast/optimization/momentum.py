"""Classical Momentum optimizer."""

from __future__ import annotations

from typing import Any

import numpy as np

from earthcast.optimization.base import Optimizer, _validate_unit_interval


class Momentum(Optimizer):
    """Heavy-ball Momentum optimizer.

    Update rule:
        v_t = beta * v_{t-1} + grad_t
        theta_t = theta_{t-1} - learning_rate * v_t
    """

    name = "momentum"

    def __init__(self, learning_rate: float = 0.01, beta: float = 0.9) -> None:
        super().__init__(learning_rate=learning_rate)
        self.beta = _validate_unit_interval("beta", beta, allow_zero=True)

    def _apply_update(
        self,
        params: list[np.ndarray],
        grads: list[np.ndarray],
    ) -> list[np.ndarray]:
        velocities = self.state.get("velocity")
        if velocities is None:
            velocities = [np.zeros_like(param, dtype=np.float64) for param in params]
            self.state["velocity"] = velocities

        updated: list[np.ndarray] = []
        for idx, (param, grad) in enumerate(zip(params, grads)):
            v_next = self.beta * velocities[idx] + grad
            velocities[idx] = v_next
            updated.append((param - self.learning_rate * v_next).astype(np.float64))
        return updated

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "beta": self.beta}
