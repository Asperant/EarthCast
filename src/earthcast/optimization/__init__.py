"""Reusable NumPy first-order optimization engine."""

from earthcast.optimization.adam import Adam
from earthcast.optimization.adamw import AdamW
from earthcast.optimization.base import (
    Optimizer,
    finite_difference_gradient_check,
    iter_batches,
)
from earthcast.optimization.gradient_descent import GradientDescent
from earthcast.optimization.momentum import Momentum
from earthcast.optimization.rmsprop import RMSProp

__all__ = [
    "Adam",
    "AdamW",
    "GradientDescent",
    "Momentum",
    "Optimizer",
    "RMSProp",
    "finite_difference_gradient_check",
    "iter_batches",
]
