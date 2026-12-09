"""AdamW optimizer with decoupled weight decay and per-parameter decay policies."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from earthcast.optimization.base import (
    Optimizer,
    _validate_positive_float,
    _validate_unit_interval,
)


def _validate_non_negative_float(name: str, value: float) -> float:
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and non-negative; got {value!r}.")
    return val


class AdamW(Optimizer):
    """AdamW optimizer implementing decoupled weight decay (Loshchilov & Hutter, 2019).

    Update rule at step ``t = self.update_count`` for parameter ``i`` with
    effective decay ``wd_i``:
        theta_decayed = theta_{t-1} * (1 - learning_rate * wd_i)
        m_t = beta1 * m_{t-1} + (1 - beta1) * grad_t
        v_t = beta2 * v_{t-1} + (1 - beta2) * grad_t^2
        m_hat = m_t / (1 - beta1^t)
        v_hat = v_t / (1 - beta2^t)
        theta_t = theta_decayed - learning_rate * m_hat / (sqrt(v_hat) + epsilon)

    Unlike L2 regularization added to the loss, weight decay is decoupled from
    gradient scaling and adaptive second-moment normalization, matching
    ``torch.optim.AdamW``.
    """

    name = "adamw"

    def __init__(
        self,
        learning_rate: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.01,
        param_weight_decays: Sequence[float] | None = None,
    ) -> None:
        super().__init__(learning_rate=learning_rate)
        self.beta1 = _validate_unit_interval("beta1", beta1, allow_zero=True)
        self.beta2 = _validate_unit_interval("beta2", beta2, allow_zero=True)
        self.epsilon = _validate_positive_float("epsilon", epsilon)
        self.weight_decay = _validate_non_negative_float("weight_decay", weight_decay)
        self.param_weight_decays: list[float] | None = None
        if param_weight_decays is not None:
            self.set_param_weight_decays(param_weight_decays)

    def set_param_weight_decays(self, decays: Sequence[float]) -> None:
        """Configure explicit per-parameter decoupled weight decay rates."""
        vals = [_validate_non_negative_float(f"param_weight_decays[{i}]", d) for i, d in enumerate(decays)]
        if len(vals) == 0:
            raise ValueError("param_weight_decays must not be empty.")
        self.param_weight_decays = vals

    def _apply_update(
        self,
        params: list[np.ndarray],
        grads: list[np.ndarray],
    ) -> list[np.ndarray]:
        if self.param_weight_decays is not None:
            if len(self.param_weight_decays) != len(params):
                raise ValueError(
                    f"AdamW param_weight_decays length ({len(self.param_weight_decays)}) "
                    f"does not match parameter count ({len(params)})."
                )
            decays = self.param_weight_decays
        else:
            decays = [self.weight_decay] * len(params)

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
        sqrt_bc2 = float(np.sqrt(bias_corr_2))
        step_size = self.learning_rate / bias_corr_1
        one_minus_b1 = 1.0 - self.beta1
        one_minus_b2 = 1.0 - self.beta2

        updated: list[np.ndarray] = []
        for idx, (param, grad, wd) in enumerate(zip(params, grads, decays)):
            decayed_param = param * (1.0 - self.learning_rate * wd) if wd > 0.0 else param
            m_next = self.beta1 * m_list[idx] + one_minus_b1 * grad
            v_next = self.beta2 * v_list[idx] + one_minus_b2 * (grad * grad)
            m_list[idx] = m_next
            v_list[idx] = v_next
            denom = (np.sqrt(v_next) / sqrt_bc2) + self.epsilon
            step_vec = step_size * (m_next / denom)
            updated.append((decayed_param - step_vec).astype(np.float64))
        return updated

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "beta1": self.beta1,
            "beta2": self.beta2,
            "epsilon": self.epsilon,
            "weight_decay": self.weight_decay,
            "param_weight_decays": list(self.param_weight_decays) if self.param_weight_decays is not None else None,
        }
