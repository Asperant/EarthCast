"""Reusable learning rate schedulers with explicit step semantics and checkpoint state."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from earthcast.optimization.base import Optimizer


class LRScheduler(ABC):
    """Base class for epoch-based, update-based, and metric-based LR schedulers."""

    name: str = "base"

    def __init__(self, optimizer: Optimizer, *, step_unit: str = "epoch") -> None:
        if not isinstance(optimizer, Optimizer):
            raise TypeError(f"Expected Optimizer; got {type(optimizer).__name__}.")
        if step_unit not in ("epoch", "update", "metric"):
            raise ValueError(f"step_unit must be 'epoch', 'update', or 'metric'; got {step_unit!r}.")
        self.optimizer = optimizer
        self.step_unit = step_unit
        self.initial_lr = float(optimizer.learning_rate)
        self.current_lr = float(optimizer.learning_rate)
        self.last_step = 0

    def _set_lr(self, new_lr: float) -> float:
        lr = float(new_lr)
        if not np.isfinite(lr) or lr < 0.0:
            raise ValueError(f"Computed learning rate must be finite and >= 0; got {new_lr!r}.")
        self.current_lr = lr
        # Optimizer enforces positive learning_rate (> 0); guard exact 0.0 with 1e-15 floor
        self.optimizer.learning_rate = lr if lr > 0.0 else 1e-15
        return self.current_lr

    @abstractmethod
    def step(self, metric: float | None = None) -> float:
        """Advance scheduler by one step and return updated learning rate."""

    def get_config(self) -> dict[str, Any]:
        return {"name": self.name, "step_unit": self.step_unit, "initial_lr": self.initial_lr}

    def state_dict(self) -> dict[str, Any]:
        return {
            "config": self.get_config(),
            "initial_lr": self.initial_lr,
            "current_lr": self.current_lr,
            "last_step": int(self.last_step),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict) or "last_step" not in state or "current_lr" not in state:
            raise ValueError("Invalid scheduler state_dict payload.")
        self.initial_lr = float(state["initial_lr"])
        self.last_step = int(state["last_step"])
        self._set_lr(float(state["current_lr"]))


class StepLR(LRScheduler):
    """Decay learning rate by ``gamma`` every ``step_size`` steps."""

    name = "step_lr"

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        step_size: int,
        gamma: float = 0.1,
        step_unit: str = "epoch",
    ) -> None:
        super().__init__(optimizer, step_unit=step_unit)
        if isinstance(step_size, bool) or int(step_size) < 1:
            raise ValueError(f"step_size must be >= 1; got {step_size!r}.")
        gamma_f = float(gamma)
        if not np.isfinite(gamma_f) or gamma_f <= 0.0:
            raise ValueError(f"gamma must be positive and finite; got {gamma!r}.")
        self.step_size = int(step_size)
        self.gamma = gamma_f

    def step(self, metric: float | None = None) -> float:
        self.last_step += 1
        new_lr = self.initial_lr * (self.gamma ** (self.last_step // self.step_size))
        return self._set_lr(new_lr)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "step_size": self.step_size, "gamma": self.gamma}


class ExponentialLR(LRScheduler):
    """Decay learning rate exponentially: ``initial_lr * gamma ** last_step``."""

    name = "exponential_lr"

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        gamma: float = 0.95,
        step_unit: str = "epoch",
    ) -> None:
        super().__init__(optimizer, step_unit=step_unit)
        gamma_f = float(gamma)
        if not np.isfinite(gamma_f) or gamma_f <= 0.0:
            raise ValueError(f"gamma must be positive and finite; got {gamma!r}.")
        self.gamma = gamma_f

    def step(self, metric: float | None = None) -> float:
        self.last_step += 1
        return self._set_lr(self.initial_lr * (self.gamma ** self.last_step))

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "gamma": self.gamma}


class CosineAnnealingLR(LRScheduler):
    """Cosine annealing schedule from ``initial_lr`` to ``eta_min`` over ``t_max`` steps."""

    name = "cosine_annealing"

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        t_max: int,
        eta_min: float = 0.0,
        step_unit: str = "epoch",
    ) -> None:
        super().__init__(optimizer, step_unit=step_unit)
        if isinstance(t_max, bool) or int(t_max) < 1:
            raise ValueError(f"t_max must be >= 1; got {t_max!r}.")
        eta_f = float(eta_min)
        if not np.isfinite(eta_f) or eta_f < 0.0:
            raise ValueError(f"eta_min must be >= 0 and finite; got {eta_min!r}.")
        self.t_max = int(t_max)
        self.eta_min = eta_f

    def step(self, metric: float | None = None) -> float:
        self.last_step += 1
        t = min(self.last_step, self.t_max)
        lr = self.eta_min + 0.5 * (self.initial_lr - self.eta_min) * (
            1.0 + math.cos(math.pi * float(t) / float(self.t_max))
        )
        return self._set_lr(lr)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "t_max": self.t_max, "eta_min": self.eta_min}


class ReduceLROnPlateau(LRScheduler):
    """Reduce learning rate when a monitored development metric stops improving."""

    name = "reduce_on_plateau"

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        mode: str = "min",
        factor: float = 0.5,
        patience: int = 3,
        threshold: float = 1e-4,
        threshold_mode: str = "rel",
        cooldown: int = 0,
        min_lr: float = 1e-6,
    ) -> None:
        super().__init__(optimizer, step_unit="metric")
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max'; got {mode!r}.")
        fac = float(factor)
        if not np.isfinite(fac) or fac <= 0.0 or fac >= 1.0:
            raise ValueError(f"factor must lie in (0, 1); got {factor!r}.")
        if isinstance(patience, bool) or int(patience) < 0:
            raise ValueError(f"patience must be >= 0; got {patience!r}.")
        thr = float(threshold)
        if not np.isfinite(thr) or thr < 0.0:
            raise ValueError(f"threshold must be >= 0 and finite; got {threshold!r}.")
        if threshold_mode not in ("rel", "abs"):
            raise ValueError(f"threshold_mode must be 'rel' or 'abs'; got {threshold_mode!r}.")
        if isinstance(cooldown, bool) or int(cooldown) < 0:
            raise ValueError(f"cooldown must be >= 0; got {cooldown!r}.")
        mlr = float(min_lr)
        if not np.isfinite(mlr) or mlr < 0.0:
            raise ValueError(f"min_lr must be >= 0 and finite; got {min_lr!r}.")

        self.mode = mode
        self.factor = fac
        self.patience = int(patience)
        self.threshold = thr
        self.threshold_mode = threshold_mode
        self.cooldown = int(cooldown)
        self.min_lr = mlr

        self.best_metric: float | None = None
        self.num_bad_epochs = 0
        self.cooldown_counter = 0
        self.num_reductions = 0

    def _is_better(self, current: float, best: float) -> bool:
        if self.mode == "min":
            if self.threshold_mode == "rel":
                return current < best * (1.0 - self.threshold)
            return current < best - self.threshold
        if self.threshold_mode == "rel":
            return current > best * (1.0 + self.threshold)
        return current > best + self.threshold

    def step(self, metric: float | None = None) -> float:
        if metric is None:
            raise ValueError("ReduceLROnPlateau.step() requires a finite monitored metric.")
        val = float(metric)
        if not np.isfinite(val):
            raise ValueError(f"Monitored metric must be finite; got {metric!r}.")

        self.last_step += 1
        if self.best_metric is None or self._is_better(val, self.best_metric):
            self.best_metric = val
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.num_bad_epochs = 0

        if self.num_bad_epochs > self.patience:
            new_lr = max(self.current_lr * self.factor, self.min_lr)
            if self.current_lr - new_lr > 1e-12:
                self._set_lr(new_lr)
                self.num_reductions += 1
            self.cooldown_counter = self.cooldown
            self.num_bad_epochs = 0

        return self.current_lr

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "mode": self.mode,
            "factor": self.factor,
            "patience": self.patience,
            "threshold": self.threshold,
            "threshold_mode": self.threshold_mode,
            "cooldown": self.cooldown,
            "min_lr": self.min_lr,
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            **super().state_dict(),
            "best_metric": self.best_metric,
            "num_bad_epochs": int(self.num_bad_epochs),
            "cooldown_counter": int(self.cooldown_counter),
            "num_reductions": int(self.num_reductions),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        super().load_state_dict(state)
        self.best_metric = None if state.get("best_metric") is None else float(state["best_metric"])
        self.num_bad_epochs = int(state.get("num_bad_epochs", 0))
        self.cooldown_counter = int(state.get("cooldown_counter", 0))
        self.num_reductions = int(state.get("num_reductions", 0))


class LinearWarmupLR(LRScheduler):
    """Linear warmup from ``start_factor * initial_lr`` up to ``initial_lr`` over ``warmup_steps``."""

    name = "linear_warmup"

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        warmup_steps: int,
        start_factor: float = 0.1,
        step_unit: str = "update",
    ) -> None:
        super().__init__(optimizer, step_unit=step_unit)
        if isinstance(warmup_steps, bool) or int(warmup_steps) < 1:
            raise ValueError(f"warmup_steps must be >= 1; got {warmup_steps!r}.")
        sf = float(start_factor)
        if not np.isfinite(sf) or sf <= 0.0 or sf > 1.0:
            raise ValueError(f"start_factor must lie in (0, 1]; got {start_factor!r}.")
        self.warmup_steps = int(warmup_steps)
        self.start_factor = sf
        self._set_lr(self.initial_lr * self.start_factor)

    def step(self, metric: float | None = None) -> float:
        self.last_step += 1
        frac = min(1.0, float(self.last_step) / float(self.warmup_steps))
        factor = self.start_factor + (1.0 - self.start_factor) * frac
        return self._set_lr(self.initial_lr * factor)

    def get_config(self) -> dict[str, Any]:
        return {**super().get_config(), "warmup_steps": self.warmup_steps, "start_factor": self.start_factor}


class WarmupCosineLR(LRScheduler):
    """Linear warmup followed by cosine decay down to ``eta_min``."""

    name = "warmup_cosine"

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        warmup_steps: int,
        total_steps: int,
        eta_min: float = 0.0,
        start_factor: float = 0.1,
        step_unit: str = "update",
    ) -> None:
        super().__init__(optimizer, step_unit=step_unit)
        if isinstance(warmup_steps, bool) or int(warmup_steps) < 1:
            raise ValueError(f"warmup_steps must be >= 1; got {warmup_steps!r}.")
        if isinstance(total_steps, bool) or int(total_steps) <= int(warmup_steps):
            raise ValueError(f"total_steps ({total_steps}) must exceed warmup_steps ({warmup_steps}).")
        eta_f = float(eta_min)
        if not np.isfinite(eta_f) or eta_f < 0.0:
            raise ValueError(f"eta_min must be >= 0 and finite; got {eta_min!r}.")
        sf = float(start_factor)
        if not np.isfinite(sf) or sf <= 0.0 or sf > 1.0:
            raise ValueError(f"start_factor must lie in (0, 1]; got {start_factor!r}.")
        self.warmup_steps = int(warmup_steps)
        self.total_steps = int(total_steps)
        self.eta_min = eta_f
        self.start_factor = sf
        self._set_lr(self.initial_lr * self.start_factor)

    def step(self, metric: float | None = None) -> float:
        self.last_step += 1
        if self.last_step <= self.warmup_steps:
            frac = float(self.last_step) / float(self.warmup_steps)
            factor = self.start_factor + (1.0 - self.start_factor) * frac
            return self._set_lr(self.initial_lr * factor)
        t_decay = min(self.last_step - self.warmup_steps, self.total_steps - self.warmup_steps)
        span = float(self.total_steps - self.warmup_steps)
        lr = self.eta_min + 0.5 * (self.initial_lr - self.eta_min) * (
            1.0 + math.cos(math.pi * float(t_decay) / span)
        )
        return self._set_lr(lr)

    def get_config(self) -> dict[str, Any]:
        return {
            **super().get_config(),
            "warmup_steps": self.warmup_steps,
            "total_steps": self.total_steps,
            "eta_min": self.eta_min,
            "start_factor": self.start_factor,
        }


def make_scheduler(optimizer: Optimizer, config: dict[str, Any]) -> LRScheduler:
    """Construct a learning-rate scheduler from a JSON configuration dictionary."""
    if not isinstance(config, dict) or "name" not in config:
        raise ValueError("Scheduler config must be a dict containing 'name'.")
    name = str(config["name"]).lower()
    kwargs = {k: v for k, v in config.items() if k != "name"}
    if name == "step_lr":
        return StepLR(optimizer, **kwargs)
    if name == "exponential_lr":
        return ExponentialLR(optimizer, **kwargs)
    if name == "cosine_annealing":
        return CosineAnnealingLR(optimizer, **kwargs)
    if name == "reduce_on_plateau":
        return ReduceLROnPlateau(optimizer, **kwargs)
    if name == "linear_warmup":
        return LinearWarmupLR(optimizer, **kwargs)
    if name == "warmup_cosine":
        return WarmupCosineLR(optimizer, **kwargs)
    raise ValueError(f"Unsupported scheduler name: {config['name']!r}.")
