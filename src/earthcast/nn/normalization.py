"""Differentiable BatchNorm1d and LayerNorm modules in float64."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from earthcast.autodiff.operations import ensure_tensor
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.module import Module
from earthcast.nn.parameter import Parameter


class BatchNorm1d(Module):
    """1D Batch Normalization over batched 2D feature matrices ``(N, C)``.

    Exact PyTorch-compatible variance convention
    ------------------------------------------
    - Training normalization uses the biased batch variance
      ``var_B = mean((X - mu_B)^2, axis=0)`` so batch statistics match
      ``torch.nn.BatchNorm1d`` forward outputs and input/affine gradients.
    - Running variance tracking uses Bessel-corrected unbiased batch variance
      ``var_unbiased = var_B * N / (N - 1)``.
    - Small-batch policy: during ``training=True``, ``N < 2`` raises an
      explicit ``ValueError`` because unbiased running variance is undefined and
      within-batch variance collapses to zero. During ``eval()``, single-sample
      inference (``N == 1``) uses stored running statistics normally.
    """

    def __init__(
        self,
        num_features: int,
        *,
        eps: float = 1e-5,
        momentum: float | None = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(num_features, bool) or int(num_features) < 1:
            raise ValueError(f"num_features must be an integer >= 1; got {num_features!r}.")
        eps_f = float(eps)
        if not np.isfinite(eps_f) or eps_f <= 0.0:
            raise ValueError(f"eps must be positive and finite; got {eps!r}.")
        if momentum is not None:
            mom_f = float(momentum)
            if not np.isfinite(mom_f) or mom_f < 0.0 or mom_f > 1.0:
                raise ValueError(f"momentum must lie in [0.0, 1.0] or be None; got {momentum!r}.")
            self.momentum: float | None = mom_f
        else:
            self.momentum = None

        self.num_features = int(num_features)
        self.eps = eps_f
        self.affine = bool(affine)
        self.track_running_stats = bool(track_running_stats)

        if self.affine:
            self.weight: Parameter | None = Parameter(
                np.ones((self.num_features,), dtype=np.float64),
                requires_grad=True,
                label="bn.weight",
            )
            self.bias: Parameter | None = Parameter(
                np.zeros((self.num_features,), dtype=np.float64),
                requires_grad=True,
                label="bn.bias",
            )
        else:
            self.weight = None
            self.bias = None

        if self.track_running_stats:
            self.register_buffer(
                "running_mean", np.zeros((self.num_features,), dtype=np.float64), persistent=True
            )
            self.register_buffer(
                "running_var", np.ones((self.num_features,), dtype=np.float64), persistent=True
            )
            self.register_buffer(
                "num_batches_tracked", np.array([0], dtype=np.int64), persistent=True
            )
        else:
            self.register_buffer("running_mean", None, persistent=False)
            self.register_buffer("running_var", None, persistent=False)
            self.register_buffer("num_batches_tracked", None, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        xt = ensure_tensor(x)
        if xt.ndim != 2 or xt.shape[1] != self.num_features:
            raise ValueError(
                f"BatchNorm1d expected 2D input with shape (N, {self.num_features}); got {xt.shape}."
            )

        if self.training or not self.track_running_stats:
            n_samples = xt.shape[0]
            if n_samples < 2:
                raise ValueError(
                    f"BatchNorm1d requires batch_size >= 2 when computing batch stats; got N={n_samples}."
                )
            mu = xt.mean(axis=0, keepdims=True)
            diff = xt - mu
            var_biased = (diff * diff).mean(axis=0, keepdims=True)
            inv_std = (var_biased + self.eps) ** -0.5
            x_hat = diff * inv_std

            if self.training and self.track_running_stats:
                assert self.running_mean is not None
                assert self.running_var is not None
                assert self.num_batches_tracked is not None
                self.num_batches_tracked[0] += 1
                factor = (
                    1.0 / float(self.num_batches_tracked[0])
                    if self.momentum is None
                    else self.momentum
                )
                mu_np = mu.numpy().reshape(-1)
                var_unbiased = var_biased.numpy().reshape(-1) * (
                    float(n_samples) / float(n_samples - 1)
                )
                self.running_mean[...] = (1.0 - factor) * self.running_mean + factor * mu_np
                self.running_var[...] = (1.0 - factor) * self.running_var + factor * var_unbiased
        else:
            assert self.running_mean is not None and self.running_var is not None
            rm_t = Tensor(self.running_mean.reshape(1, -1), requires_grad=False)
            rv_t = Tensor(self.running_var.reshape(1, -1), requires_grad=False)
            inv_std = (rv_t + self.eps) ** -0.5
            x_hat = (xt - rm_t) * inv_std

        if self.affine:
            assert self.weight is not None and self.bias is not None
            return x_hat * self.weight + self.bias
        return x_hat

    def __repr__(self) -> str:
        return (
            f"BatchNorm1d(num_features={self.num_features}, eps={self.eps}, "
            f"momentum={self.momentum}, affine={self.affine}, "
            f"track_running_stats={self.track_running_stats})"
        )


class LayerNorm(Module):
    """Layer Normalization across the trailing ``normalized_shape`` axes.

    Normalizes each observation independently over its specified trailing axes
    in identical fashion during both ``train()`` and ``eval()`` modes without
    running buffers or cross-sample batch dependence.
    """

    def __init__(
        self,
        normalized_shape: int | Sequence[int],
        *,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(normalized_shape, (int, np.integer)) and not isinstance(normalized_shape, bool):
            shape_tuple = (int(normalized_shape),)
        elif isinstance(normalized_shape, Sequence) and not isinstance(normalized_shape, (str, bytes)):
            shape_tuple = tuple(int(d) for d in normalized_shape)
        else:
            raise TypeError(
                f"normalized_shape must be an int or sequence of ints; got {normalized_shape!r}."
            )
        if len(shape_tuple) == 0 or any(d < 1 for d in shape_tuple):
            raise ValueError(f"normalized_shape dimensions must all be >= 1; got {shape_tuple}.")
        eps_f = float(eps)
        if not np.isfinite(eps_f) or eps_f <= 0.0:
            raise ValueError(f"eps must be positive and finite; got {eps!r}.")

        self.normalized_shape = shape_tuple
        self.eps = eps_f
        self.elementwise_affine = bool(elementwise_affine)

        if self.elementwise_affine:
            self.weight: Parameter | None = Parameter(
                np.ones(self.normalized_shape, dtype=np.float64),
                requires_grad=True,
                label="ln.weight",
            )
            self.bias: Parameter | None = Parameter(
                np.zeros(self.normalized_shape, dtype=np.float64),
                requires_grad=True,
                label="ln.bias",
            )
        else:
            self.weight = None
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        xt = ensure_tensor(x)
        k = len(self.normalized_shape)
        if xt.ndim < k or xt.shape[-k:] != self.normalized_shape:
            raise ValueError(
                f"LayerNorm expected trailing shape {self.normalized_shape}; got input shape {xt.shape}."
            )
        axes = tuple(range(xt.ndim - k, xt.ndim))
        mu = xt.mean(axis=axes, keepdims=True)
        diff = xt - mu
        var = (diff * diff).mean(axis=axes, keepdims=True)
        inv_std = (var + self.eps) ** -0.5
        x_hat = diff * inv_std
        if self.elementwise_affine:
            assert self.weight is not None and self.bias is not None
            return x_hat * self.weight + self.bias
        return x_hat

    def __repr__(self) -> str:
        return (
            f"LayerNorm(normalized_shape={self.normalized_shape}, eps={self.eps}, "
            f"elementwise_affine={self.elementwise_affine})"
        )
