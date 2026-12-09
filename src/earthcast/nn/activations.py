"""Reusable differentiable activation Module wrappers."""

from __future__ import annotations

import numpy as np

from earthcast.autodiff.operations import ensure_tensor
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.module import Module


class ReLU(Module):
    """Elementwise ReLU module with subgradient ``0.0`` at zero."""

    def forward(self, x: Tensor) -> Tensor:
        return ensure_tensor(x).relu()

    def __repr__(self) -> str:
        return "ReLU()"


class LeakyReLU(Module):
    """Elementwise Leaky ReLU module with configurable negative slope."""

    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        slope = float(negative_slope)
        if not np.isfinite(slope):
            raise ValueError(f"negative_slope must be finite; got {negative_slope!r}.")
        self.negative_slope = slope

    def forward(self, x: Tensor) -> Tensor:
        return ensure_tensor(x).leaky_relu(negative_slope=self.negative_slope)

    def __repr__(self) -> str:
        return f"LeakyReLU(negative_slope={self.negative_slope})"


class Tanh(Module):
    """Elementwise hyperbolic tangent activation module."""

    def forward(self, x: Tensor) -> Tensor:
        return ensure_tensor(x).tanh()

    def __repr__(self) -> str:
        return "Tanh()"


class Sigmoid(Module):
    """Numerically stable elementwise sigmoid activation module."""

    def forward(self, x: Tensor) -> Tensor:
        return ensure_tensor(x).sigmoid()

    def __repr__(self) -> str:
        return "Sigmoid()"


class Identity(Module):
    """Identity activation module passing inputs unchanged."""

    def forward(self, x: Tensor) -> Tensor:
        return ensure_tensor(x)

    def __repr__(self) -> str:
        return "Identity()"


class Softplus(Module):
    """Numerically stable softplus activation module."""

    def forward(self, x: Tensor) -> Tensor:
        return ensure_tensor(x).softplus()

    def __repr__(self) -> str:
        return "Softplus()"


class SiLU(Module):
    """Elementwise SiLU / Swish activation module: ``x * sigmoid(x)``."""

    def forward(self, x: Tensor) -> Tensor:
        return ensure_tensor(x).silu()

    def __repr__(self) -> str:
        return "SiLU()"


class GELU(Module):
    """Elementwise GELU module using the explicit Hendrycks & Gimpel tanh approximation."""

    def forward(self, x: Tensor) -> Tensor:
        return ensure_tensor(x).gelu()

    def __repr__(self) -> str:
        return "GELU(approximate='tanh')"


def make_activation(name: str, *, negative_slope: float = 0.01) -> Module:
    """Instantiate an activation Module from canonical lowercase name."""
    key = str(name).lower()
    if key == "relu":
        return ReLU()
    if key == "leaky_relu":
        return LeakyReLU(negative_slope=negative_slope)
    if key == "tanh":
        return Tanh()
    if key == "sigmoid":
        return Sigmoid()
    if key in ("identity", "linear", "none"):
        return Identity()
    if key == "softplus":
        return Softplus()
    if key in ("silu", "swish"):
        return SiLU()
    if key == "gelu":
        return GELU()
    raise ValueError(f"Unsupported activation module name: {name!r}.")
