"""Adam adaptive moment estimation optimizer."""

from __future__ import annotations

from typing import Any

import numpy as np

from earthcast.optimization.base import (
    Optimizer,
    _validate_positive_float,
    _validate_unit_interval,
)


class Adam(Optimizer):
    """Adam optimizer with bias-corrected first and second moment estimates.

    Bias correction uses the parameter-update count ``t = self.update_count``:
        m_t = beta1 * m_{t-1} + (1 - beta1) * grad_t
        v_t = beta2 * v_{t-1} + (1 - beta2) * grad_t^2
        m_hat = m_t / (1 - beta1^t)
        v_hat = v_t / (1 - beta2^t)
        theta_t = theta_{t-1} - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
    """

    name = "adam"

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ) -> None:
        super().__init__(learning_rate=learning_rate)
        self.beta1 = _validate_unit_interval("beta1", beta1, allow_zero=True)
        self.beta2 = _validate_unit_interval("beta2", beta2, allow_zero=True)
        self.epsilon = _validate_positive_float("epsilon", epsilon)

    def _apply_update(
        self,
        params: list[np.ndarray],
        grads: list[np.ndarray],
    ) -> list[np.ndarray]:
        m_list = self.state.get("m")
        v_list = self.state.get("v")
        if m_list is None or v_list is None:
            m_list = [np.zeros_like(param, dtype=np.float64) for param in params]
            v_list = [np.zeros_like(param, dtype=np.float64) for param in params]
            self.state["m"] = m_list
            self.state["v"] = v_list

        t = self.update_count
        bias_corr_1 = 1.0 - (self.beta1 ** t)
        bias_corr_2 = 1.0 - (self.beta2 ** t)
        one_minus_b1 = 1.0 - self.beta1
        one_minus_b2 = 1.0 - self.beta2

        updated: list[np.ndarray] = []
        for idx, (param, grad) in enumerate(zip(params, grads)):
            m_next = self.beta1 * m_list[idx] + one_minus_b1 * grad
            v_next = self.beta2 * v_list[idx] + one_minus_b2 * (grad * grad)
            m_list[idx] = m_next
            v_list[idx] = v_next
            m_hat = m_next / bias_corr_1
            v_hat = v_next / bias_corr_2
            step_vec = self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            updated.append((param - step_vec).astype(np.float64))
        return updated

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
        }
