"""Shared parameter-tied spatial encoder modules `(B, T, C, H, W) -> (B, T, E)` for EarthCast Task 15."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn as torch_nn

from earthcast.autodiff.operations import ensure_tensor
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.activations import Identity, make_activation
from earthcast.nn.convolution import Conv2d
from earthcast.nn.layers import Linear
from earthcast.nn.module import Module
from earthcast.nn.spatial import BatchNorm2d, GroupNorm, SpatialAggregator, SpatialResidualBlock


class SharedSpatialEncoder(Module):
    """Parameter-shared 2D spatial encoder applied identically across every historical timestep.

    Expects `(B, T, C, H, W)` input, flattens batch/time `(B*T, C, H, W)` so BatchNorm/GroupNorm
    and 2D convolutions share weights identically across all `T` timesteps, aggregates spatial
    features (`center`, `gap`, or `center_gap`), and projects linearly to `(B, T, embed_dim)`.
    """

    def __init__(
        self,
        in_channels: int,
        *,
        hidden_channels: tuple[int, int] = (16, 32),
        embed_dim: int = 32,
        norm_type: str = "groupnorm",
        num_groups: int = 4,
        activation: str = "gelu",
        spatial_agg: str = "center_gap",
        use_residual: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if in_channels < 1 or embed_dim < 1:
            raise ValueError("in_channels and embed_dim must be >= 1.")
        c1, c2 = int(hidden_channels[0]), int(hidden_channels[1])
        nt = str(norm_type).lower()
        if nt not in ("groupnorm", "batchnorm", "none"):
            raise ValueError(f"Unsupported norm_type {norm_type!r}; expected 'groupnorm', 'batchnorm', or 'none'.")
        self.in_channels = int(in_channels)
        self.hidden_channels = (c1, c2)
        self.embed_dim = int(embed_dim)
        self.norm_type = nt
        self.num_groups = int(num_groups)
        self.activation_name = str(activation)
        self.spatial_agg_mode = str(spatial_agg)
        self.use_residual = bool(use_residual)

        use_bn = nt == "batchnorm"
        self.conv1 = Conv2d(
            self.in_channels,
            c1,
            kernel_size=3,
            padding=1,
            bias=not use_bn,
            init_method="he_normal",
            seed=seed,
        )
        if nt == "groupnorm":
            g = self.num_groups if c1 % self.num_groups == 0 else 1
            self.norm1: Module = GroupNorm(g, c1)
        elif nt == "batchnorm":
            self.norm1 = BatchNorm2d(c1)
        else:
            self.norm1 = Identity()
        self.act1 = make_activation(self.activation_name)
        self.conv2 = Conv2d(
            c1,
            c2,
            kernel_size=3,
            padding=1,
            bias=True,
            init_method="he_normal",
            seed=int(seed) + 17,
        )
        self.act2 = make_activation(self.activation_name)
        self.res_block: Module = (
            SpatialResidualBlock(
                c2,
                c2,
                kernel_size=3,
                activation=self.activation_name,
                use_batchnorm=use_bn,
                seed=int(seed) + 53,
            )
            if self.use_residual
            else Identity()
        )
        self.agg = SpatialAggregator(mode=self.spatial_agg_mode)
        if self.spatial_agg_mode == "flatten":
            raise ValueError("SharedSpatialEncoder does not support spatial-size-dependent 'flatten' mode.")
        agg_dim = c2 * 2 if self.spatial_agg_mode == "center_gap" else c2
        self.proj = Linear(agg_dim, self.embed_dim, init_method="xavier_uniform", seed=int(seed) + 97)

    def forward(self, x: Tensor) -> Tensor:
        xt = ensure_tensor(x)
        if xt.ndim != 5 or xt.shape[2] != self.in_channels:
            raise ValueError(
                f"SharedSpatialEncoder expected 5D input (B, T, {self.in_channels}, H, W); got {xt.shape}."
            )
        b, t, c, h, w = xt.shape
        x_bt = xt.reshape((b * t, c, h, w))
        z = self.act1(self.norm1(self.conv1(x_bt)))
        z = self.act2(self.conv2(z))
        z = self.res_block(z)
        pooled = self.agg(z)
        emb = self.proj(pooled)
        return emb.reshape((b, t, self.embed_dim))


class TorchSharedSpatialEncoder(torch_nn.Module):
    """Exact PyTorch counterpart to `SharedSpatialEncoder` for reference parity and large-scale training."""

    def __init__(
        self,
        in_channels: int,
        *,
        hidden_channels: tuple[int, int] = (16, 32),
        embed_dim: int = 32,
        norm_type: str = "groupnorm",
        num_groups: int = 4,
        activation: str = "gelu",
        spatial_agg: str = "center_gap",
        use_residual: bool = False,
    ) -> None:
        super().__init__()
        c1, c2 = int(hidden_channels[0]), int(hidden_channels[1])
        nt = str(norm_type).lower()
        self.in_channels = int(in_channels)
        self.hidden_channels = (c1, c2)
        self.embed_dim = int(embed_dim)
        self.norm_type = nt
        self.num_groups = int(num_groups)
        self.spatial_agg_mode = str(spatial_agg).lower()
        self.use_residual = bool(use_residual)

        use_bn = nt == "batchnorm"
        self.conv1 = torch_nn.Conv2d(self.in_channels, c1, kernel_size=3, padding=1, bias=not use_bn)
        if nt == "groupnorm":
            g = self.num_groups if c1 % self.num_groups == 0 else 1
            self.norm1: torch_nn.Module = torch_nn.GroupNorm(g, c1, eps=1e-5, affine=True)
        elif nt == "batchnorm":
            self.norm1 = torch_nn.BatchNorm2d(c1, eps=1e-5, momentum=0.1, affine=True)
        else:
            self.norm1 = torch_nn.Identity()
        self.act1 = torch_nn.GELU(approximate="tanh") if activation.lower() == "gelu" else torch_nn.ReLU()
        self.conv2 = torch_nn.Conv2d(c1, c2, kernel_size=3, padding=1, bias=True)
        self.act2 = torch_nn.GELU(approximate="tanh") if activation.lower() == "gelu" else torch_nn.ReLU()
        if self.use_residual:
            self.res_conv1 = torch_nn.Conv2d(c2, c2, kernel_size=3, padding=1, bias=not use_bn)
            self.res_bn1: torch_nn.Module = torch_nn.BatchNorm2d(c2) if use_bn else torch_nn.Identity()
            self.res_act1 = torch_nn.GELU(approximate="tanh") if activation.lower() == "gelu" else torch_nn.ReLU()
            self.res_conv2 = torch_nn.Conv2d(c2, c2, kernel_size=3, padding=1, bias=not use_bn)
            self.res_bn2: torch_nn.Module = torch_nn.BatchNorm2d(c2) if use_bn else torch_nn.Identity()
            self.res_act_out = torch_nn.GELU(approximate="tanh") if activation.lower() == "gelu" else torch_nn.ReLU()
        agg_dim = c2 * 2 if self.spatial_agg_mode == "center_gap" else c2
        self.proj = torch_nn.Linear(agg_dim, self.embed_dim)

    def _aggregate(self, z: torch.Tensor) -> torch.Tensor:
        if self.spatial_agg_mode == "gap":
            return z.mean(dim=(2, 3))
        cy, cx = z.shape[2] // 2, z.shape[3] // 2
        ctr = z[:, :, cy, cx]
        if self.spatial_agg_mode == "center":
            return ctr
        if self.spatial_agg_mode == "center_gap":
            return torch.cat([ctr, z.mean(dim=(2, 3))], dim=1)
        raise ValueError(f"Unsupported spatial_agg_mode={self.spatial_agg_mode!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = x.shape
        z = self.act1(self.norm1(self.conv1(x.reshape(b * t, c, h, w))))
        z = self.act2(self.conv2(z))
        if self.use_residual:
            r = self.res_act1(self.res_bn1(self.res_conv1(z)))
            r = self.res_bn2(self.res_conv2(r))
            z = self.res_act_out(z + r)
        return self.proj(self._aggregate(z)).reshape(b, t, self.embed_dim)


def sync_custom_spatial_encoder_to_torch(
    custom: SharedSpatialEncoder,
    pt: TorchSharedSpatialEncoder,
) -> None:
    """Copy exact float64 weights, biases, and BatchNorm buffers from custom SharedSpatialEncoder to PyTorch."""
    dtype = next(pt.parameters()).dtype
    with torch.no_grad():
        pt.conv1.weight.copy_(torch.tensor(custom.conv1.weight.data, dtype=dtype))
        if pt.conv1.bias is not None and custom.conv1.bias is not None:
            pt.conv1.bias.copy_(torch.tensor(custom.conv1.bias.data, dtype=dtype))
        if isinstance(custom.norm1, (GroupNorm, BatchNorm2d)) and custom.norm1.weight is not None:
            pt.norm1.weight.copy_(torch.tensor(custom.norm1.weight.data, dtype=dtype))
            pt.norm1.bias.copy_(torch.tensor(custom.norm1.bias.data, dtype=dtype))
        if isinstance(custom.norm1, BatchNorm2d) and isinstance(pt.norm1, torch_nn.BatchNorm2d):
            if custom.norm1._buffers["running_mean"] is not None:
                pt.norm1.running_mean.copy_(torch.tensor(custom.norm1._buffers["running_mean"], dtype=dtype))
                pt.norm1.running_var.copy_(torch.tensor(custom.norm1._buffers["running_var"], dtype=dtype))
        pt.conv2.weight.copy_(torch.tensor(custom.conv2.weight._data, dtype=dtype))
        if pt.conv2.bias is not None and custom.conv2.bias is not None:
            pt.conv2.bias.copy_(torch.tensor(custom.conv2.bias._data, dtype=dtype))
        if custom.use_residual and pt.use_residual:
            rb = custom.res_block
            assert isinstance(rb, SpatialResidualBlock)
            pt.res_conv1.weight.copy_(torch.tensor(rb.conv1.weight._data, dtype=dtype))
            if pt.res_conv1.bias is not None and rb.conv1.bias is not None:
                pt.res_conv1.bias.copy_(torch.tensor(rb.conv1.bias._data, dtype=dtype))
            pt.res_conv2.weight.copy_(torch.tensor(rb.conv2.weight._data, dtype=dtype))
            if pt.res_conv2.bias is not None and rb.conv2.bias is not None:
                pt.res_conv2.bias.copy_(torch.tensor(rb.conv2.bias._data, dtype=dtype))
            if isinstance(rb.bn1, BatchNorm2d) and isinstance(pt.res_bn1, torch_nn.BatchNorm2d):
                pt.res_bn1.weight.copy_(torch.tensor(rb.bn1.weight._data, dtype=dtype))
                pt.res_bn1.bias.copy_(torch.tensor(rb.bn1.bias._data, dtype=dtype))
                pt.res_bn1.running_mean.copy_(torch.tensor(rb.bn1._buffers["running_mean"], dtype=dtype))
                pt.res_bn1.running_var.copy_(torch.tensor(rb.bn1._buffers["running_var"], dtype=dtype))
                pt.res_bn2.weight.copy_(torch.tensor(rb.bn2.weight._data, dtype=dtype))
                pt.res_bn2.bias.copy_(torch.tensor(rb.bn2.bias._data, dtype=dtype))
                pt.res_bn2.running_mean.copy_(torch.tensor(rb.bn2._buffers["running_mean"], dtype=dtype))
                pt.res_bn2.running_var.copy_(torch.tensor(rb.bn2._buffers["running_var"], dtype=dtype))
        pt.proj.weight.copy_(torch.tensor(custom.proj.weight.data.T, dtype=dtype))
        if pt.proj.bias is not None and custom.proj.bias is not None:
            pt.proj.bias.copy_(torch.tensor(custom.proj.bias.data, dtype=dtype))
