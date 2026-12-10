"""Custom differentiable ConvLSTMCell, ConvLSTM, and PyTorch Conv2d reference modules."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn as torch_nn

from earthcast.autodiff.operations import concatenate, ensure_tensor, sigmoid, tanh
from earthcast.autodiff.sequence import split, stack, unbind
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.convolution import Conv2d
from earthcast.nn.module import Module


class ConvLSTMCell(Module):
    """Single spatial ConvLSTM cell operating on 4D grids ``(B, C, H, W)``.

    Uses PyTorch-style combined gate projection:
        Z_t = Conv2d(concat([X_t, H_prev], dim=1))
        I, F, G, O = split(Z_t, 4, dim=1)
        C_t = sigmoid(F) * C_prev + sigmoid(I) * tanh(G)
        H_t = sigmoid(O) * tanh(C_t)
    """

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        *,
        kernel_size: int | tuple[int, int] = 3,
        bias: bool = True,
        forget_bias: float = 1.0,
        init_method: str = "xavier_uniform",
        seed: int = 42,
    ) -> None:
        super().__init__()
        if input_channels < 1 or hidden_channels < 1:
            raise ValueError("input_channels and hidden_channels must be >= 1.")
        if isinstance(kernel_size, int):
            kh, kw = int(kernel_size), int(kernel_size)
        else:
            kh, kw = int(kernel_size[0]), int(kernel_size[1])
        if kh % 2 == 0 or kw % 2 == 0:
            raise ValueError(f"ConvLSTMCell requires odd kernel_size for same spatial shape; got {(kh, kw)}.")
        self.input_channels = int(input_channels)
        self.hidden_channels = int(hidden_channels)
        self.kernel_size = (kh, kw)
        self.padding = (kh // 2, kw // 2)
        self.use_bias = bool(bias)
        self.forget_bias = float(forget_bias)

        self.conv = Conv2d(
            self.input_channels + self.hidden_channels,
            4 * self.hidden_channels,
            kernel_size=self.kernel_size,
            stride=1,
            padding=self.padding,
            bias=self.use_bias,
            init_method=init_method,
            seed=seed,
        )
        if self.use_bias and self.conv.bias is not None and self.forget_bias != 0.0:
            from earthcast.nn.parameter import Parameter

            b_arr = self.conv.bias._data.copy()
            b_arr[self.hidden_channels : 2 * self.hidden_channels] += self.forget_bias
            self.conv.bias = Parameter(b_arr, requires_grad=True, label="convlstm.bias")

    def forward(
        self,
        x_t: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        xt = ensure_tensor(x_t)
        if xt.ndim != 4 or xt.shape[1] != self.input_channels:
            raise ValueError(
                f"ConvLSTMCell expected 4D input (B, {self.input_channels}, H, W); got {xt.shape}."
            )
        b, _, h, w = xt.shape
        if state is None:
            h_prev = Tensor(np.zeros((b, self.hidden_channels, h, w), dtype=np.float64), requires_grad=False)
            c_prev = Tensor(np.zeros((b, self.hidden_channels, h, w), dtype=np.float64), requires_grad=False)
        else:
            h_prev, c_prev = ensure_tensor(state[0]), ensure_tensor(state[1])
            expected = (b, self.hidden_channels, h, w)
            if h_prev.shape != expected or c_prev.shape != expected:
                raise ValueError(f"ConvLSTM state shape mismatch: expected {expected}, got h={h_prev.shape}, c={c_prev.shape}.")

        combined = concatenate([xt, h_prev], axis=1)
        gates = self.conv(combined)
        hc = self.hidden_channels
        i_raw, f_raw, g_raw, o_raw = split(gates, [hc, hc, hc, hc], axis=1)
        i_gate = sigmoid(i_raw)
        f_gate = sigmoid(f_raw)
        g_cand = tanh(g_raw)
        o_gate = sigmoid(o_raw)

        c_next = f_gate * c_prev + i_gate * g_cand
        h_next = o_gate * tanh(c_next)
        return h_next, c_next


class ConvLSTM(Module):
    """Single-layer spatial sequence ConvLSTM operating on `(B, T, C, H, W)` tensors."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        *,
        kernel_size: int | tuple[int, int] = 3,
        bias: bool = True,
        forget_bias: float = 1.0,
        init_method: str = "xavier_uniform",
        truncated_bptt_steps: int | None = None,
        return_sequences: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if truncated_bptt_steps is not None and int(truncated_bptt_steps) < 1:
            raise ValueError("truncated_bptt_steps must be >= 1 when specified.")
        self.input_channels = int(input_channels)
        self.hidden_channels = int(hidden_channels)
        self.truncated_bptt_steps = int(truncated_bptt_steps) if truncated_bptt_steps is not None else None
        self.return_sequences = bool(return_sequences)
        self.cell = ConvLSTMCell(
            input_channels=self.input_channels,
            hidden_channels=self.hidden_channels,
            kernel_size=kernel_size,
            bias=bias,
            forget_bias=forget_bias,
            init_method=init_method,
            seed=seed,
        )

    def forward(
        self,
        x_seq: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor | None, tuple[Tensor, Tensor]]:
        xs = ensure_tensor(x_seq)
        if xs.ndim != 5 or xs.shape[2] != self.input_channels:
            raise ValueError(
                f"ConvLSTM expected 5D input (B, T, {self.input_channels}, H, W); got {xs.shape}."
            )
        b, t_steps, _, h_sp, w_sp = xs.shape
        if state is None:
            h_cur = Tensor(np.zeros((b, self.hidden_channels, h_sp, w_sp), dtype=np.float64), requires_grad=False)
            c_cur = Tensor(np.zeros((b, self.hidden_channels, h_sp, w_sp), dtype=np.float64), requires_grad=False)
        else:
            h_cur, c_cur = ensure_tensor(state[0]), ensure_tensor(state[1])

        slices = unbind(xs, axis=1)
        h_outs: list[Tensor] = []
        for idx, x_t in enumerate(slices):
            if self.truncated_bptt_steps is not None and idx > 0 and (idx % self.truncated_bptt_steps == 0):
                h_cur = h_cur.detach()
                c_cur = c_cur.detach()
            h_cur, c_cur = self.cell(x_t, (h_cur, c_cur))
            if self.return_sequences:
                h_outs.append(h_cur)

        out_seq = stack(h_outs, axis=1) if self.return_sequences else None
        return out_seq, (h_cur, c_cur)


class TorchConvLSTMCell(torch_nn.Module):
    """Independent PyTorch reference ConvLSTMCell built on `torch.nn.Conv2d`."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        *,
        kernel_size: int | tuple[int, int] = 3,
        bias: bool = True,
        forget_bias: float = 1.0,
    ) -> None:
        super().__init__()
        kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else (kernel_size[0], kernel_size[1])
        self.input_channels = int(input_channels)
        self.hidden_channels = int(hidden_channels)
        self.conv = torch_nn.Conv2d(
            self.input_channels + self.hidden_channels,
            4 * self.hidden_channels,
            kernel_size=(kh, kw),
            padding=(kh // 2, kw // 2),
            bias=bool(bias),
        )
        if bias and self.conv.bias is not None and forget_bias != 0.0:
            with torch.no_grad():
                self.conv.bias[self.hidden_channels : 2 * self.hidden_channels].add_(float(forget_bias))

    def forward(
        self,
        x_t: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = x_t.shape
        if state is None:
            h_prev = torch.zeros((b, self.hidden_channels, h, w), dtype=x_t.dtype, device=x_t.device)
            c_prev = torch.zeros((b, self.hidden_channels, h, w), dtype=x_t.dtype, device=x_t.device)
        else:
            h_prev, c_prev = state
        gates = self.conv(torch.cat([x_t, h_prev], dim=1))
        i_raw, f_raw, g_raw, o_raw = torch.split(gates, self.hidden_channels, dim=1)
        c_next = torch.sigmoid(f_raw) * c_prev + torch.sigmoid(i_raw) * torch.tanh(g_raw)
        h_next = torch.sigmoid(o_raw) * torch.tanh(c_next)
        return h_next, c_next


class TorchConvLSTM(torch_nn.Module):
    """Independent PyTorch reference sequence ConvLSTM built on `TorchConvLSTMCell`."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        *,
        kernel_size: int | tuple[int, int] = 3,
        bias: bool = True,
        forget_bias: float = 1.0,
        return_sequences: bool = True,
    ) -> None:
        super().__init__()
        self.input_channels = int(input_channels)
        self.hidden_channels = int(hidden_channels)
        self.return_sequences = bool(return_sequences)
        self.cell = TorchConvLSTMCell(
            input_channels=self.input_channels,
            hidden_channels=self.hidden_channels,
            kernel_size=kernel_size,
            bias=bias,
            forget_bias=forget_bias,
        )

    def forward(
        self,
        x_seq: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor | None, tuple[torch.Tensor, torch.Tensor]]:
        b, t_steps, _, h, w = x_seq.shape
        if state is None:
            h_cur = torch.zeros((b, self.hidden_channels, h, w), dtype=x_seq.dtype, device=x_seq.device)
            c_cur = torch.zeros((b, self.hidden_channels, h, w), dtype=x_seq.dtype, device=x_seq.device)
        else:
            h_cur, c_cur = state
        outs: list[torch.Tensor] = []
        for idx in range(t_steps):
            h_cur, c_cur = self.cell(x_seq[:, idx], (h_cur, c_cur))
            if self.return_sequences:
                outs.append(h_cur)
        out_seq = torch.stack(outs, dim=1) if self.return_sequences else None
        return out_seq, (h_cur, c_cur)


def sync_custom_convlstm_to_torch(custom: ConvLSTM | ConvLSTMCell, pt: TorchConvLSTM | TorchConvLSTMCell) -> None:
    """Copy exact ConvLSTM parameters from custom module to PyTorch reference."""
    c_cell = custom.cell if isinstance(custom, ConvLSTM) else custom
    p_cell = pt.cell if isinstance(pt, TorchConvLSTM) else pt
    dtype = next(p_cell.parameters()).dtype
    with torch.no_grad():
        p_cell.conv.weight.copy_(torch.tensor(c_cell.conv.weight.data, dtype=dtype))
        if p_cell.conv.bias is not None and c_cell.conv.bias is not None:
            p_cell.conv.bias.copy_(torch.tensor(c_cell.conv.bias.data, dtype=dtype))
