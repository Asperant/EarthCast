"""RMSProp adaptive gradient optimizer."""

from __future__ import annotations

from typing import Any

import numpy as np

from earthcast.optimization.base import (
    Optimizer,
    _validate_positive_float,
    _validate_unit_interval,
)


class RMSProp(Optimizer):
    """RMSProp optimizer with exponential moving average of squared gradients.

    Update rule:
        s_t = decay_rate * s_{t-1} + (1 - decay_rate) * grad_t^2
        theta_t = theta_{t-1} - learning_rate * grad_t / (sqrt(s_t) + epsilon)
    """

    name = "rmsprop"

    def __init__(
        self,
        learning_rate: float = 0.001,
        decay_rate: float = 0.9,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(learning_rate=learning_rate)
        self.decay_rate = _validate_unit_interval("decay_rate", decay_rate, allow_zero=True)
        self.epsilon = _validate_positive_float("epsilon", epsilon)

    def _apply_update(
        self,
        params: list[np.ndarray],
        grads: list[np.ndarray],
    ) -> list[np.ndarray]:
        sq_avg = self.state.get("sq_avg")
        if sq_avg is None:
            sq_avg = [np.zeros_like(param, dtype=np.float64) for param in params]
            self.state["sq_avg"] = sq_avg

        updated: list[np.ndarray] = []
        one_minus_decay = 1.0 - self.decay_rate
        for idx, (param, grad) in enumerate(zip(params, grads)):
            s_next = self.decay_rate * sq_avg[idx] + one_minus_decay * (grad * grad)
            sq_avg[idx] = s_next
            step_vec = self.learning_rate * grad / (np.sqrt(s_next) + self.epsilon)
            updated.append((param - step_vec).astype(np.float64))
        return updated

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "decay_rate": self.decay_rate,
            "epsilon": self.epsilon,
        }
