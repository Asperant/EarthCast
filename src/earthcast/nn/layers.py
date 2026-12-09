"""Differentiable dense neural network layers."""

from __future__ import annotations

import numpy as np

from earthcast.autodiff.operations import ensure_tensor
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.initialization import initialize_weights
from earthcast.nn.module import Module
from earthcast.nn.parameter import Parameter


class Linear(Module):
    """Fully-connected affine layer ``Y = X @ W + b`` in ``float64``.

    Parameter shapes follow the EarthCast batch-first convention:
    ``weight`` has shape ``(in_features, out_features)`` and optional
    ``bias`` has shape ``(out_features,)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        init_method: str = "he_normal",
        init_std: float = 0.01,
        gain: float = 1.0,
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        if isinstance(in_features, bool) or int(in_features) < 1:
            raise ValueError(f"in_features must be an integer >= 1; got {in_features!r}.")
        if isinstance(out_features, bool) or int(out_features) < 1:
            raise ValueError(f"out_features must be an integer >= 1; got {out_features!r}.")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.use_bias = bool(bias)
        self.init_method = str(init_method).lower()

        w_arr = initialize_weights(
            (self.in_features, self.out_features),
            method=self.init_method,
            seed=seed,
            std=init_std,
            gain=gain,
        )
        self.weight = Parameter(w_arr, requires_grad=True, label="weight")
        if self.use_bias:
            self.bias: Parameter | None = Parameter(
                np.zeros((self.out_features,), dtype=np.float64),
                requires_grad=True,
                label="bias",
            )
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        xt = ensure_tensor(x)
        if xt.ndim < 1:
            raise ValueError(f"Linear expects input with ndim >= 1; got shape {xt.shape}.")
        if xt.shape[-1] != self.in_features:
            raise ValueError(
                f"Linear expected last dimension {self.in_features}; got shape {xt.shape}."
            )
        out = xt @ self.weight
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self) -> str:
        return (
            f"Linear(in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.use_bias}, init_method={self.init_method!r})"
        )
