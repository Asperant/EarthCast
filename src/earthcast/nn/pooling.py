"""Differentiable pooling and spatial flattening modules for NCHW tensors."""

from __future__ import annotations

from earthcast.autodiff.convolution import _normalize_pair
from earthcast.autodiff.operations import ensure_tensor
from earthcast.autodiff.pooling import avg_pool2d, global_avg_pool2d, max_pool2d
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.module import Module


class MaxPool2d(Module):
    """2D max pooling module over ``(B, C, H, W)`` float64 Tensors."""

    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        *,
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
    ) -> None:
        super().__init__()
        self.kernel_size = _normalize_pair(kernel_size, "kernel_size", min_value=1)
        self.stride = _normalize_pair(stride, "stride", min_value=1) if stride is not None else self.kernel_size
        self.padding = _normalize_pair(padding, "padding", min_value=0)

    def forward(self, x: Tensor) -> Tensor:
        return max_pool2d(
            ensure_tensor(x),
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
        )

    def __repr__(self) -> str:
        return f"MaxPool2d(kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding})"


class AvgPool2d(Module):
    """2D average pooling module over ``(B, C, H, W)`` float64 Tensors."""

    def __init__(
        self,
        kernel_size: int | tuple[int, int],
        *,
        stride: int | tuple[int, int] | None = None,
        padding: int | tuple[int, int] = 0,
        count_include_pad: bool = True,
    ) -> None:
        super().__init__()
        self.kernel_size = _normalize_pair(kernel_size, "kernel_size", min_value=1)
        self.stride = _normalize_pair(stride, "stride", min_value=1) if stride is not None else self.kernel_size
        self.padding = _normalize_pair(padding, "padding", min_value=0)
        self.count_include_pad = bool(count_include_pad)

    def forward(self, x: Tensor) -> Tensor:
        return avg_pool2d(
            ensure_tensor(x),
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            count_include_pad=self.count_include_pad,
        )

    def __repr__(self) -> str:
        return (
            f"AvgPool2d(kernel_size={self.kernel_size}, stride={self.stride}, "
            f"padding={self.padding}, count_include_pad={self.count_include_pad})"
        )


class GlobalAveragePool2d(Module):
    """Reduce ``(B, C, H, W)`` spatial feature maps to ``(B, C)`` via global mean."""

    def forward(self, x: Tensor) -> Tensor:
        return global_avg_pool2d(ensure_tensor(x))

    def __repr__(self) -> str:
        return "GlobalAveragePool2d()"


class Flatten(Module):
    """Differentiable reshape flattening dimensions ``[start_dim, end_dim]``."""

    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = int(start_dim)
        self.end_dim = int(end_dim)

    def forward(self, x: Tensor) -> Tensor:
        xt = ensure_tensor(x)
        if xt.ndim == 0:
            raise ValueError("Flatten cannot operate on 0-D scalar Tensors.")
        sd = self.start_dim % xt.ndim
        ed = self.end_dim % xt.ndim
        if sd > ed:
            raise ValueError(f"start_dim ({sd}) must be <= end_dim ({ed}) for shape {xt.shape}.")
        flat_size = 1
        for d in xt.shape[sd : ed + 1]:
            flat_size *= int(d)
        new_shape = xt.shape[:sd] + (flat_size,) + xt.shape[ed + 1 :]
        return xt.reshape(new_shape)

    def __repr__(self) -> str:
        return f"Flatten(start_dim={self.start_dim}, end_dim={self.end_dim})"
