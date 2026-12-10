"""Custom 3D convolution layers and bounded 3D CNN forecasting reference."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn as torch_nn

from earthcast.autodiff.convolution3d import _normalize_triple, conv3d, global_avg_pool3d
from earthcast.autodiff.operations import concatenate, ensure_tensor
from earthcast.autodiff.sequence import swapaxes
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.activations import make_activation
from earthcast.nn.initialization import initialize_weights
from earthcast.nn.layers import Linear
from earthcast.nn.module import Module
from earthcast.nn.parameter import Parameter


class Conv3d(Module):
    """Differentiable 3D convolution module operating on ``(B, C_in, T, H, W)`` tensors."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int, int] = 3,
        *,
        stride: int | tuple[int, int, int] = 1,
        padding: int | tuple[int, int, int] = 0,
        bias: bool = True,
        init_method: str = "he_normal",
        seed: int = 42,
    ) -> None:
        super().__init__()
        if in_channels < 1 or out_channels < 1:
            raise ValueError("in_channels and out_channels must be >= 1.")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _normalize_triple(kernel_size, name="kernel_size", min_val=1)
        self.stride = _normalize_triple(stride, name="stride", min_val=1)
        self.padding = _normalize_triple(padding, name="padding", min_val=0)
        self.use_bias = bool(bias)

        rng = np.random.default_rng(int(seed))
        kt, kh, kw = self.kernel_size
        w_init = initialize_weights((self.out_channels, self.in_channels, kt, kh, kw), method=init_method, rng=rng)
        self.weight = Parameter(w_init, requires_grad=True, label="conv3d.weight")
        if self.use_bias:
            self.bias: Parameter | None = Parameter(
                np.zeros((self.out_channels,), dtype=np.float64),
                requires_grad=True,
                label="conv3d.bias",
            )
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        return conv3d(x, self.weight, self.bias, stride=self.stride, padding=self.padding)


class GlobalAvgPool3d(Module):
    """3D global average pooling ``(B, C, T, H, W) -> (B, C)``."""

    def forward(self, x: Tensor) -> Tensor:
        return global_avg_pool3d(x)


class Small3DCNN(Module):
    """Bounded 3D CNN forecasting reference accepting ``(B, T, C, H, W)`` and converting explicitly to ``(B, C, T, H, W)``."""

    def __init__(
        self,
        in_channels: int,
        *,
        out_features: int = 1,
        channels: tuple[int, int] = (8, 16),
        activation: str = "gelu",
        spatial_agg: str = "center_gap",
        seed: int = 42,
    ) -> None:
        super().__init__()
        c1, c2 = int(channels[0]), int(channels[1])
        self.in_channels = int(in_channels)
        self.channels = (c1, c2)
        self.out_features = int(out_features)
        self.activation_name = str(activation)
        self.spatial_agg = str(spatial_agg).lower()
        if self.spatial_agg not in ("gap", "center_gap"):
            raise ValueError(f"Unsupported Small3DCNN spatial_agg={spatial_agg!r}; expected 'gap' or 'center_gap'.")

        self.conv1 = Conv3d(self.in_channels, c1, kernel_size=(3, 3, 3), padding=(1, 1, 1), seed=seed)
        self.act1 = make_activation(self.activation_name)
        self.conv2 = Conv3d(c1, c2, kernel_size=(3, 3, 3), padding=(1, 1, 1), seed=int(seed) + 19)
        self.act2 = make_activation(self.activation_name)
        self.pool3d = GlobalAvgPool3d()
        head_in = c2 * 2 if self.spatial_agg == "center_gap" else c2
        self.head = Linear(head_in, self.out_features, init_method="xavier_uniform", seed=int(seed) + 41)

    def forward(self, x_btchw: Tensor) -> Tensor:
        xt = ensure_tensor(x_btchw)
        if xt.ndim != 5 or xt.shape[2] != self.in_channels:
            raise ValueError(f"Small3DCNN expected (B, T, {self.in_channels}, H, W); got {xt.shape}.")
        x_bcthw = swapaxes(xt, 1, 2)  # Explicit conversion (B, T, C, H, W) -> (B, C, T, H, W)
        z = self.act1(self.conv1(x_bcthw))
        z = self.act2(self.conv2(z))
        gap = self.pool3d(z)
        if self.spatial_agg == "center_gap":
            cy, cx = z.shape[3] // 2, z.shape[4] // 2
            # Average over time at spatial center cell: (B, C2)
            ctr_t_mean = z[:, :, :, cy, cx].mean(axis=2)
            feat = concatenate([ctr_t_mean, gap], axis=1)
        else:
            feat = gap
        return self.head(feat)


class TorchSmall3DCNN(torch_nn.Module):
    """Exact PyTorch `nn.Conv3d` reference counterpart to `Small3DCNN`."""

    def __init__(
        self,
        in_channels: int,
        *,
        out_features: int = 1,
        channels: tuple[int, int] = (8, 16),
        activation: str = "gelu",
        spatial_agg: str = "center_gap",
    ) -> None:
        super().__init__()
        c1, c2 = int(channels[0]), int(channels[1])
        self.in_channels = int(in_channels)
        self.channels = (c1, c2)
        self.spatial_agg = str(spatial_agg).lower()
        self.conv1 = torch_nn.Conv3d(self.in_channels, c1, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.act1 = torch_nn.GELU(approximate="tanh") if activation.lower() == "gelu" else torch_nn.ReLU()
        self.conv2 = torch_nn.Conv3d(c1, c2, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.act2 = torch_nn.GELU(approximate="tanh") if activation.lower() == "gelu" else torch_nn.ReLU()
        head_in = c2 * 2 if self.spatial_agg == "center_gap" else c2
        self.head = torch_nn.Linear(head_in, int(out_features))

    def forward(self, x_btchw: torch.Tensor) -> torch.Tensor:
        x_bcthw = x_btchw.permute(0, 2, 1, 3, 4).contiguous()
        z = self.act1(self.conv1(x_bcthw))
        z = self.act2(self.conv2(z))
        gap = z.mean(dim=(2, 3, 4))
        if self.spatial_agg == "center_gap":
            cy, cx = z.shape[3] // 2, z.shape[4] // 2
            ctr_t_mean = z[:, :, :, cy, cx].mean(dim=2)
            feat = torch.cat([ctr_t_mean, gap], dim=1)
        else:
            feat = gap
        return self.head(feat)


def sync_custom_3dcnn_to_torch(custom: Small3DCNN, pt: TorchSmall3DCNN) -> None:
    """Copy exact float64 Conv3d and Linear weights from custom Small3DCNN to TorchSmall3DCNN."""
    dtype = next(pt.parameters()).dtype
    with torch.no_grad():
        pt.conv1.weight.copy_(torch.tensor(custom.conv1.weight.data, dtype=dtype))
        if pt.conv1.bias is not None and custom.conv1.bias is not None:
            pt.conv1.bias.copy_(torch.tensor(custom.conv1.bias.data, dtype=dtype))
        pt.conv2.weight.copy_(torch.tensor(custom.conv2.weight.data, dtype=dtype))
        if pt.conv2.bias is not None and custom.conv2.bias is not None:
            pt.conv2.bias.copy_(torch.tensor(custom.conv2.bias.data, dtype=dtype))
        pt.head.weight.copy_(torch.tensor(custom.head.weight.data.T, dtype=dtype))
        if pt.head.bias is not None and custom.head.bias is not None:
            pt.head.bias.copy_(torch.tensor(custom.head.bias.data, dtype=dtype))
