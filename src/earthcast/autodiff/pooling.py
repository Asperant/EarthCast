"""Differentiable 2D pooling operations (MaxPool2d, AvgPool2d, GlobalAveragePool2d) in float64."""

from __future__ import annotations

from typing import Any

import numpy as np

from earthcast.autodiff.convolution import _normalize_pair
from earthcast.autodiff.graph import _accumulate_grad
from earthcast.autodiff.operations import _check_finite_forward, _make_node, ensure_tensor, tensor_mean
from earthcast.autodiff.tensor import Tensor


def _pool_output_shape(
    input_shape: tuple[int, ...],
    *,
    kernel_size: int | tuple[int, int],
    stride: int | tuple[int, int] | None,
    padding: int | tuple[int, int],
    op_name: str,
) -> tuple[tuple[int, int, int, int], tuple[int, int], tuple[int, int], tuple[int, int]]:
    if len(input_shape) != 4:
        raise ValueError(f"{op_name} expects 4D NCHW input tensor; got shape {input_shape}.")
    b_sz, c_ch, h_in, w_in = (int(d) for d in input_shape)
    if b_sz < 1 or c_ch < 1 or h_in < 1 or w_in < 1:
        raise ValueError(f"{op_name} input dimensions must all be >= 1; got {input_shape}.")

    k_h, k_w = _normalize_pair(kernel_size, "kernel_size", min_value=1)
    s_h, s_w = _normalize_pair(stride if stride is not None else (k_h, k_w), "stride", min_value=1)
    p_h, p_w = _normalize_pair(padding, "padding", min_value=0)
    if p_h > k_h // 2 or p_w > k_w // 2:
        raise ValueError(
            f"{op_name} padding {(p_h, p_w)} cannot exceed half of kernel_size {(k_h, k_w)}."
        )

    h_pad = h_in + 2 * p_h
    w_pad = w_in + 2 * p_w
    if k_h > h_pad or k_w > w_pad:
        raise ValueError(
            f"{op_name} kernel_size {(k_h, k_w)} exceeds padded input size {(h_pad, w_pad)}."
        )

    h_out = (h_pad - k_h) // s_h + 1
    w_out = (w_pad - k_w) // s_w + 1
    return (b_sz, c_ch, h_out, w_out), (k_h, k_w), (s_h, s_w), (p_h, p_w)


def max_pool2d(
    x: Any,
    kernel_size: int | tuple[int, int],
    *,
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
) -> Tensor:
    """Differentiable 2D max pooling over ``(B, C, H, W)`` float64 Tensors.

    Tie Policy
    ----------
    When multiple elements in a pooling window share the exact maximum value,
    ``np.argmax`` deterministically selects the earliest row-major ``(kh, kw)``
    element and routes the entire upstream gradient to that single selected position,
    matching ``torch.nn.MaxPool2d``.
    """
    tx = ensure_tensor(x)
    out_shape, (k_h, k_w), (s_h, s_w), (p_h, p_w) = _pool_output_shape(
        tx.shape, kernel_size=kernel_size, stride=stride, padding=padding, op_name="max_pool2d"
    )
    b_sz, c_ch, h_in, w_in = tx.shape
    _, _, h_out, w_out = out_shape

    if p_h > 0 or p_w > 0:
        x_pad = np.pad(tx._data, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)), mode="constant", constant_values=-np.inf)
    else:
        x_pad = tx._data
    x_pad = np.ascontiguousarray(x_pad, dtype=np.float64)
    _, _, h_pad, w_pad = x_pad.shape
    sb, sc, sh, sw = x_pad.strides
    windows = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(b_sz, c_ch, h_out, w_out, k_h, k_w),
        strides=(sb, sc, s_h * sh, s_w * sw, sh, sw),
        writeable=False,
    )
    win_flat = windows.reshape(b_sz, c_ch, h_out, w_out, k_h * k_w)
    argmax_idx = np.argmax(win_flat, axis=-1)
    out_arr = np.take_along_axis(win_flat, argmax_idx[..., None], axis=-1)[..., 0].copy()
    out_arr = _check_finite_forward(out_arr, "max_pool2d")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        g_arr = np.asarray(g, dtype=np.float64)
        grad_pad = np.zeros((b_sz, c_ch, h_pad, w_pad), dtype=np.float64)
        for kh in range(k_h):
            h_start = kh
            h_stop = h_start + s_h * h_out
            for kw in range(k_w):
                w_start = kw
                w_stop = w_start + s_w * w_out
                flat_k = kh * k_w + kw
                mask = argmax_idx == flat_k
                if np.any(mask):
                    grad_pad[:, :, h_start:h_stop:s_h, w_start:w_stop:s_w] += np.where(mask, g_arr, 0.0)
        _accumulate_grad(bufs, tx, grad_pad[:, :, p_h : p_h + h_in, p_w : p_w + w_in].copy())

    return _make_node(out_arr, (tx,), "max_pool2d", _backward)


def avg_pool2d(
    x: Any,
    kernel_size: int | tuple[int, int],
    *,
    stride: int | tuple[int, int] | None = None,
    padding: int | tuple[int, int] = 0,
    count_include_pad: bool = True,
) -> Tensor:
    """Differentiable 2D average pooling over ``(B, C, H, W)`` float64 Tensors.

    By default ``count_include_pad=True``, dividing by ``kernel_size[0] * kernel_size[1]``
    and matching ``torch.nn.AvgPool2d`` default behavior. Setting ``count_include_pad=False``
    divides each window exclusively by its in-bounds unpadded element count.
    """
    tx = ensure_tensor(x)
    out_shape, (k_h, k_w), (s_h, s_w), (p_h, p_w) = _pool_output_shape(
        tx.shape, kernel_size=kernel_size, stride=stride, padding=padding, op_name="avg_pool2d"
    )
    b_sz, c_ch, h_in, w_in = tx.shape
    _, _, h_out, w_out = out_shape

    if p_h > 0 or p_w > 0:
        x_pad = np.pad(tx._data, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)), mode="constant", constant_values=0.0)
    else:
        x_pad = tx._data
    x_pad = np.ascontiguousarray(x_pad, dtype=np.float64)
    _, _, h_pad, w_pad = x_pad.shape
    sb, sc, sh, sw = x_pad.strides
    windows = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(b_sz, c_ch, h_out, w_out, k_h, k_w),
        strides=(sb, sc, s_h * sh, s_w * sw, sh, sw),
        writeable=False,
    )
    win_sum = np.sum(windows, axis=(-2, -1), dtype=np.float64)
    if count_include_pad or (p_h == 0 and p_w == 0):
        divisor: np.ndarray | float = float(k_h * k_w)
    else:
        ho_grid = np.arange(h_out)[:, None]
        wo_grid = np.arange(w_out)[None, :]
        h_valid = np.minimum(p_h + h_in, ho_grid * s_h + k_h) - np.maximum(p_h, ho_grid * s_h)
        w_valid = np.minimum(p_w + w_in, wo_grid * s_w + k_w) - np.maximum(p_w, wo_grid * s_w)
        divisor = np.maximum(1, h_valid * w_valid).astype(np.float64)[None, None, :, :]

    out_arr = _check_finite_forward(win_sum / divisor, "avg_pool2d")

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        g_scaled = np.asarray(g, dtype=np.float64) / divisor
        grad_pad = np.zeros((b_sz, c_ch, h_pad, w_pad), dtype=np.float64)
        for kh in range(k_h):
            h_start = kh
            h_stop = h_start + s_h * h_out
            for kw in range(k_w):
                w_start = kw
                w_stop = w_start + s_w * w_out
                grad_pad[:, :, h_start:h_stop:s_h, w_start:w_stop:s_w] += g_scaled
        _accumulate_grad(bufs, tx, grad_pad[:, :, p_h : p_h + h_in, p_w : p_w + w_in].copy())

    return _make_node(out_arr, (tx,), "avg_pool2d", _backward)


def global_avg_pool2d(x: Any) -> Tensor:
    """Differentiable Global Average Pooling reducing ``(B, C, H, W)`` to ``(B, C)``."""
    tx = ensure_tensor(x)
    if tx.ndim != 4:
        raise ValueError(f"global_avg_pool2d expects 4D NCHW input tensor; got shape {tx.shape}.")
    return tensor_mean(tx, axis=(2, 3), keepdims=False)
