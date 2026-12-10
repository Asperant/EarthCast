"""Spatial normalization (BatchNorm2d, GroupNorm), residual blocks, and spatial readout modules."""

from __future__ import annotations

import numpy as np

from earthcast.autodiff.operations import concatenate, ensure_tensor
from earthcast.autodiff.pooling import global_avg_pool2d
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.activations import Identity, make_activation
from earthcast.nn.convolution import Conv2d
from earthcast.nn.module import Module
from earthcast.nn.parameter import Parameter
from earthcast.nn.pooling import Flatten


class BatchNorm2d(Module):
    """2D Batch Normalization over NCHW feature maps ``(N, C, H, W)``.

    Aggregates batch statistics per channel across ``axes = (0, 2, 3)`` using biased
    variance during forward/backward training normalization and Bessel-corrected
    unbiased variance (``M / (M - 1)`` where ``M = N * H * W``) for ``running_var``,
    matching ``torch.nn.BatchNorm2d``.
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
                label="bn2d.weight",
            )
            self.bias: Parameter | None = Parameter(
                np.zeros((self.num_features,), dtype=np.float64),
                requires_grad=True,
                label="bn2d.bias",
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
        if xt.ndim != 4 or xt.shape[1] != self.num_features:
            raise ValueError(
                f"BatchNorm2d expected 4D NCHW input with {self.num_features} channels; got shape {xt.shape}."
            )

        if self.training or not self.track_running_stats:
            n_elems = int(xt.shape[0] * xt.shape[2] * xt.shape[3])
            if n_elems < 2:
                raise ValueError(
                    f"BatchNorm2d requires N * H * W >= 2 during batch statistics computation; got {n_elems}."
                )
            mu = xt.mean(axis=(0, 2, 3), keepdims=True)
            diff = xt - mu
            var_biased = (diff * diff).mean(axis=(0, 2, 3), keepdims=True)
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
                    float(n_elems) / float(n_elems - 1)
                )
                self.running_mean[...] = (1.0 - factor) * self.running_mean + factor * mu_np
                self.running_var[...] = (1.0 - factor) * self.running_var + factor * var_unbiased
        else:
            assert self.running_mean is not None and self.running_var is not None
            rm_t = Tensor(self.running_mean.reshape(1, -1, 1, 1), requires_grad=False)
            rv_t = Tensor(self.running_var.reshape(1, -1, 1, 1), requires_grad=False)
            inv_std = (rv_t + self.eps) ** -0.5
            x_hat = (xt - rm_t) * inv_std

        if self.affine:
            assert self.weight is not None and self.bias is not None
            return x_hat * self.weight.reshape((1, -1, 1, 1)) + self.bias.reshape((1, -1, 1, 1))
        return x_hat

    def __repr__(self) -> str:
        return (
            f"BatchNorm2d(num_features={self.num_features}, eps={self.eps}, "
            f"momentum={self.momentum}, affine={self.affine}, "
            f"track_running_stats={self.track_running_stats})"
        )


class GroupNorm(Module):
    """Group Normalization over ``(N, num_groups, C // num_groups, H, W)`` matching PyTorch."""

    def __init__(
        self,
        num_groups: int,
        num_channels: int,
        *,
        eps: float = 1e-5,
        affine: bool = True,
    ) -> None:
        super().__init__()
        if int(num_groups) < 1 or int(num_channels) < 1 or int(num_channels) % int(num_groups) != 0:
            raise ValueError(
                f"num_channels ({num_channels}) must be positive and divisible by num_groups ({num_groups})."
            )
        self.num_groups = int(num_groups)
        self.num_channels = int(num_channels)
        self.eps = float(eps)
        self.affine = bool(affine)
        if self.affine:
            self.weight: Parameter | None = Parameter(np.ones((self.num_channels,), dtype=np.float64), requires_grad=True, label="gn.weight")
            self.bias: Parameter | None = Parameter(np.zeros((self.num_channels,), dtype=np.float64), requires_grad=True, label="gn.bias")
        else:
            self.weight = None
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        xt = ensure_tensor(x)
        if xt.ndim != 4 or xt.shape[1] != self.num_channels:
            raise ValueError(f"GroupNorm expected (N, {self.num_channels}, H, W); got {xt.shape}.")
        n_sz, _, h, w = xt.shape
        grouped = xt.reshape((n_sz, self.num_groups, self.num_channels // self.num_groups, h, w))
        mu = grouped.mean(axis=(2, 3, 4), keepdims=True)
        diff = grouped - mu
        var = (diff * diff).mean(axis=(2, 3, 4), keepdims=True)
        normed = (diff * ((var + self.eps) ** -0.5)).reshape((n_sz, self.num_channels, h, w))
        if self.affine:
            assert self.weight is not None and self.bias is not None
            return normed * self.weight.reshape((1, -1, 1, 1)) + self.bias.reshape((1, -1, 1, 1))
        return normed


class SpatialResidualBlock(Module):
    """2D Convolutional residual block: ``act(shortcut(X) + BN(Conv2(act(BN(Conv1(X))))))``."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        *,
        kernel_size: int | tuple[int, int] = 3,
        stride: int = 1,
        activation: str = "relu",
        use_batchnorm: bool = True,
        init_method: str = "he_normal",
        seed: int = 42,
        use_projection: bool | None = None,
    ) -> None:
        super().__init__()
        in_c = int(in_channels)
        out_c = in_c if out_channels is None else int(out_channels)
        s = int(stride)
        if in_c < 1 or out_c < 1 or s < 1:
            raise ValueError("SpatialResidualBlock channels and stride must be >= 1.")

        k_h, k_w = (int(kernel_size), int(kernel_size)) if isinstance(kernel_size, int) else (int(kernel_size[0]), int(kernel_size[1]))
        if k_h % 2 != 1 or k_w % 2 != 1:
            raise ValueError("SpatialResidualBlock requires odd kernel_size to preserve spatial size.")
        pad = (k_h // 2, k_w // 2)

        self.in_channels = in_c
        self.out_channels = out_c
        self.stride = s
        self.use_batchnorm = bool(use_batchnorm)
        use_proj = (in_c != out_c or s != 1) if use_projection is None else bool(use_projection)
        self.use_projection = use_proj

        use_bias = not self.use_batchnorm
        self.conv1 = Conv2d(in_c, out_c, (k_h, k_w), stride=s, padding=pad, bias=use_bias, init_method=init_method, seed=seed)
        self.bn1: Module = BatchNorm2d(out_c) if self.use_batchnorm else Identity()
        self.act1 = make_activation(activation)
        self.conv2 = Conv2d(out_c, out_c, (k_h, k_w), stride=1, padding=pad, bias=use_bias, init_method=init_method, seed=int(seed) + 101)
        self.bn2: Module = BatchNorm2d(out_c) if self.use_batchnorm else Identity()
        self.act_out = make_activation(activation)

        if use_proj:
            self.shortcut: Module = Conv2d(in_c, out_c, 1, stride=s, padding=0, bias=False, init_method=init_method, seed=int(seed) + 211)
            self.shortcut_bn: Module = BatchNorm2d(out_c) if self.use_batchnorm else Identity()
        else:
            self.shortcut = Identity()
            self.shortcut_bn = Identity()

    def forward(self, x: Tensor) -> Tensor:
        xt = ensure_tensor(x)
        h = self.act1(self.bn1(self.conv1(xt)))
        h = self.bn2(self.conv2(h))
        sc = self.shortcut_bn(self.shortcut(xt)) if self.use_projection else self.shortcut(xt)
        return self.act_out(sc + h)


class SpatialAggregator(Module):
    """Aggregate 4D ``(B, C, H, W)`` feature maps to 2D ``(B, D)`` representations."""

    VALID_MODES = ("gap", "center", "flatten", "center_gap")

    def __init__(
        self,
        mode: str = "center",
        *,
        center_row: int | None = None,
        center_col: int | None = None,
    ) -> None:
        super().__init__()
        key = str(mode).lower()
        if key not in self.VALID_MODES:
            raise ValueError(f"Unsupported aggregation mode {mode!r}; expected one of {self.VALID_MODES}.")
        self.mode = key
        self.center_row = center_row
        self.center_col = center_col
        self._flatten = Flatten(start_dim=1)

    def output_dim(self, channels: int, height: int, width: int) -> int:
        if self.mode in ("gap", "center"):
            return int(channels)
        if self.mode == "center_gap":
            return 2 * int(channels)
        return int(channels * height * width)

    def forward(self, x: Tensor) -> Tensor:
        xt = ensure_tensor(x)
        if xt.ndim != 4:
            raise ValueError(f"SpatialAggregator expects 4D (B, C, H, W) tensor; got {xt.shape}.")
        if self.mode == "gap":
            return global_avg_pool2d(xt)
        if self.mode == "flatten":
            return self._flatten(xt)
        r = xt.shape[2] // 2 if self.center_row is None else int(self.center_row)
        c = xt.shape[3] // 2 if self.center_col is None else int(self.center_col)
        center_vec = xt[:, :, r, c]
        if self.mode == "center":
            return center_vec
        gap_vec = global_avg_pool2d(xt)
        return concatenate([center_vec, gap_vec], axis=1)
