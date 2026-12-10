"""Differentiable 2D convolutional neural network layer built on EarthCast autodiff."""

from __future__ import annotations

import numpy as np

from earthcast.autodiff.convolution import _normalize_pair, conv2d
from earthcast.autodiff.operations import ensure_tensor
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.initialization import initialize_weights
from earthcast.nn.module import Module
from earthcast.nn.parameter import Parameter


class Conv2d(Module):
    """2D cross-correlation layer matching ``torch.nn.Conv2d`` in ``float64``.

    Parameters
    ----------
    in_channels, out_channels:
        Number of input and output channels (grouped convolution is not supported).
    kernel_size, stride, padding, dilation:
        Integer or 2-tuple ``(h, w)`` spatial geometry parameters.
    bias:
        Whether to learn an additive ``(out_channels,)`` bias vector.
    padding_mode:
        Only ``'zeros'`` is supported.
    init_method:
        Weight initialization method passed to ``initialize_weights``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        *,
        stride: int | tuple[int, int] = 1,
        padding: int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        bias: bool = True,
        padding_mode: str = "zeros",
        init_method: str = "he_normal",
        init_std: float = 0.01,
        gain: float = 1.0,
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        if isinstance(in_channels, bool) or int(in_channels) < 1:
            raise ValueError(f"in_channels must be an integer >= 1; got {in_channels!r}.")
        if isinstance(out_channels, bool) or int(out_channels) < 1:
            raise ValueError(f"out_channels must be an integer >= 1; got {out_channels!r}.")
        if padding_mode != "zeros":
            raise ValueError(f"Unsupported padding_mode {padding_mode!r}; only 'zeros' is supported.")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = _normalize_pair(kernel_size, "kernel_size", min_value=1)
        self.stride = _normalize_pair(stride, "stride", min_value=1)
        self.padding = _normalize_pair(padding, "padding", min_value=0)
        self.dilation = _normalize_pair(dilation, "dilation", min_value=1)
        self.use_bias = bool(bias)
        self.padding_mode = padding_mode
        self.init_method = str(init_method).lower()

        w_shape = (
            self.out_channels,
            self.in_channels,
            self.kernel_size[0],
            self.kernel_size[1],
        )
        w_arr = initialize_weights(
            w_shape,
            method=self.init_method,
            seed=seed,
            std=init_std,
            gain=gain,
        )
        self.weight = Parameter(w_arr, requires_grad=True, label="conv.weight")
        if self.use_bias:
            self.bias: Parameter | None = Parameter(
                np.zeros((self.out_channels,), dtype=np.float64),
                requires_grad=True,
                label="conv.bias",
            )
        else:
            self.bias = None

    def parameter_count(self) -> int:
        total = int(self.weight.size)
        if self.bias is not None:
            total += int(self.bias.size)
        return total

    def forward(self, x: Tensor) -> Tensor:
        xt = ensure_tensor(x)
        if xt.ndim != 4 or xt.shape[1] != self.in_channels:
            raise ValueError(
                f"Conv2d expected 4D NCHW input with {self.in_channels} channels; got shape {xt.shape}."
            )
        return conv2d(
            xt,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            padding_mode=self.padding_mode,
        )

    def __repr__(self) -> str:
        return (
            f"Conv2d({self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding}, dilation={self.dilation}, bias={self.use_bias})"
        )
