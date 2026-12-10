"""Differentiable 2D cross-correlation (neural network Conv2d) in float64 NumPy.

Conventions
-----------
Mathematical 2D convolution flips the kernel along both spatial axes before sliding,
whereas deep-learning libraries (including ``torch.nn.Conv2d`` and this module)
implement **cross-correlation** without flipping ``weight``:

``Y[b, c_out, h, w] = b[c_out] + sum_{c_in, kh, kw} W[c_out, c_in, kh, kw] * X_pad[b, c_in, h*S_h + kh*D_h, w*S_w + kw*D_w]``
"""

from __future__ import annotations

from typing import Any

import numpy as np

from earthcast.autodiff.graph import _accumulate_grad
from earthcast.autodiff.operations import _check_finite_forward, _make_node, ensure_tensor
from earthcast.autodiff.tensor import Tensor


def _normalize_pair(value: int | tuple[int, int], name: str, *, min_value: int) -> tuple[int, int]:
    """Validate and expand integer or 2-tuple spatial hyperparameter."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer or 2-tuple of integers, not bool.")
    if isinstance(value, (int, np.integer)):
        pair = (int(value), int(value))
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in value):
            raise TypeError(f"{name} elements must be integers (not bool); got {value!r}.")
        pair = (int(value[0]), int(value[1]))
    else:
        raise ValueError(f"{name} must be an integer or (h, w) tuple; got {value!r}.")
    if pair[0] < min_value or pair[1] < min_value:
        raise ValueError(f"{name} values must be >= {min_value}; got {pair}.")
    return pair


def compute_conv2d_output_shape(
    input_shape: tuple[int, int, int, int],
    weight_shape: tuple[int, int, int, int],
    *,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
) -> tuple[int, int, int, int]:
    """Compute canonical NCHW Conv2d output shape and validate geometry constraints."""
    if len(input_shape) != 4:
        raise ValueError(f"Conv2d expects 4D NCHW input tensor; got shape {input_shape}.")
    if len(weight_shape) != 4:
        raise ValueError(f"Conv2d expects 4D (C_out, C_in, K_h, K_w) weight; got shape {weight_shape}.")

    b_sz, c_in, h_in, w_in = (int(d) for d in input_shape)
    c_out, c_in_w, k_h, k_w = (int(d) for d in weight_shape)
    if b_sz < 1 or c_in < 1 or h_in < 1 or w_in < 1:
        raise ValueError(f"Conv2d input dimensions must all be >= 1; got {input_shape}.")
    if c_out < 1 or c_in_w < 1 or k_h < 1 or k_w < 1:
        raise ValueError(f"Conv2d weight dimensions must all be >= 1; got {weight_shape}.")
    if c_in_w != c_in:
        raise ValueError(
            f"Conv2d input channels {c_in} != weight in_channels {c_in_w} "
            "(grouped/depthwise convolution is not supported)."
        )

    s_h, s_w = _normalize_pair(stride, "stride", min_value=1)
    p_h, p_w = _normalize_pair(padding, "padding", min_value=0)
    d_h, d_w = _normalize_pair(dilation, "dilation", min_value=1)

    eff_kh = d_h * (k_h - 1) + 1
    eff_kw = d_w * (k_w - 1) + 1
    h_padded = h_in + 2 * p_h
    w_padded = w_in + 2 * p_w
    if eff_kh > h_padded or eff_kw > w_padded:
        raise ValueError(
            f"Effective kernel size {(eff_kh, eff_kw)} exceeds padded input size {(h_padded, w_padded)}."
        )

    h_out = (h_padded - eff_kh) // s_h + 1
    w_out = (w_padded - eff_kw) // s_w + 1
    return (b_sz, c_out, h_out, w_out)


def _im2col_matrix(
    x_arr: np.ndarray,
    *,
    k_h: int,
    k_w: int,
    s_h: int,
    s_w: int,
    p_h: int,
    p_w: int,
    d_h: int,
    d_w: int,
    h_out: int,
    w_out: int,
) -> tuple[np.ndarray, int, int]:
    """Extract strided image patches as a 2D matrix of shape ``(B * H_out * W_out, C_in * K_h * K_w)``."""
    b_sz, c_in, _, _ = x_arr.shape
    if p_h > 0 or p_w > 0:
        x_pad = np.pad(x_arr, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)), mode="constant", constant_values=0.0)
    else:
        x_pad = x_arr
    x_pad = np.ascontiguousarray(x_pad, dtype=np.float64)
    _, _, h_pad, w_pad = x_pad.shape
    sb, sc, sh, sw = x_pad.strides
    windows = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(b_sz, c_in, h_out, w_out, k_h, k_w),
        strides=(sb, sc, s_h * sh, s_w * sw, d_h * sh, d_w * sw),
        writeable=False,
    )
    # Transpose to (B, H_out, W_out, C_in, K_h, K_w) then flatten patches
    cols = np.transpose(windows, (0, 2, 3, 1, 4, 5)).reshape(b_sz * h_out * w_out, c_in * k_h * k_w)
    return np.ascontiguousarray(cols, dtype=np.float64), h_pad, w_pad


def _col2im_grad_input(
    dcol_mat: np.ndarray,
    *,
    x_shape: tuple[int, int, int, int],
    h_pad: int,
    w_pad: int,
    k_h: int,
    k_w: int,
    s_h: int,
    s_w: int,
    p_h: int,
    p_w: int,
    d_h: int,
    d_w: int,
    h_out: int,
    w_out: int,
) -> np.ndarray:
    """Accumulate patch gradients back into padded input image and unpad cleanly."""
    b_sz, c_in, h_in, w_in = x_shape
    # (B * H_out * W_out, C_in * K_h * K_w) -> (B, C_in, K_h, K_w, H_out, W_out)
    dcol = np.transpose(
        dcol_mat.reshape(b_sz, h_out, w_out, c_in, k_h, k_w),
        (0, 3, 4, 5, 1, 2),
    )
    grad_pad = np.zeros((b_sz, c_in, h_pad, w_pad), dtype=np.float64)
    for kh in range(k_h):
        h_start = kh * d_h
        h_stop = h_start + s_h * h_out
        for kw in range(k_w):
            w_start = kw * d_w
            w_stop = w_start + s_w * w_out
            grad_pad[:, :, h_start:h_stop:s_h, w_start:w_stop:s_w] += dcol[:, :, kh, kw, :, :]
    return grad_pad[:, :, p_h : p_h + h_in, p_w : p_w + w_in].copy()


def conv2d_naive_reference(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    *,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
) -> np.ndarray:
    """Explicit nested-loop cross-correlation reference for small-tensor mathematical verification."""
    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(weight, dtype=np.float64)
    out_shape = compute_conv2d_output_shape(
        x_arr.shape, w_arr.shape, stride=stride, padding=padding, dilation=dilation
    )
    b_sz, c_out, h_out, w_out = out_shape
    _, c_in, k_h, k_w = w_arr.shape
    s_h, s_w = _normalize_pair(stride, "stride", min_value=1)
    p_h, p_w = _normalize_pair(padding, "padding", min_value=0)
    d_h, d_w = _normalize_pair(dilation, "dilation", min_value=1)

    x_pad = (
        np.pad(x_arr, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)), mode="constant", constant_values=0.0)
        if (p_h > 0 or p_w > 0)
        else x_arr
    )
    out = np.zeros(out_shape, dtype=np.float64)
    for b in range(b_sz):
        for co in range(c_out):
            b_val = float(bias[co]) if bias is not None else 0.0
            for ho in range(h_out):
                h_base = ho * s_h
                for wo in range(w_out):
                    w_base = wo * s_w
                    acc = b_val
                    for ci in range(c_in):
                        for kh in range(k_h):
                            ih = h_base + kh * d_h
                            for kw in range(k_w):
                                iw = w_base + kw * d_w
                                acc += float(x_pad[b, ci, ih, iw] * w_arr[co, ci, kh, kw])
                    out[b, co, ho, wo] = acc
    return out


def conv2d_naive_backward_reference(
    grad_out: np.ndarray,
    x: np.ndarray,
    weight: np.ndarray,
    *,
    has_bias: bool = True,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Explicit nested-loop VJP reference for verifying Conv2d input, weight, and bias gradients."""
    g_arr = np.asarray(grad_out, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    w_arr = np.asarray(weight, dtype=np.float64)
    b_sz, c_in, h_in, w_in = x_arr.shape
    c_out, _, k_h, k_w = w_arr.shape
    _, _, h_out, w_out = g_arr.shape
    s_h, s_w = _normalize_pair(stride, "stride", min_value=1)
    p_h, p_w = _normalize_pair(padding, "padding", min_value=0)
    d_h, d_w = _normalize_pair(dilation, "dilation", min_value=1)

    x_pad = (
        np.pad(x_arr, ((0, 0), (0, 0), (p_h, p_h), (p_w, p_w)), mode="constant", constant_values=0.0)
        if (p_h > 0 or p_w > 0)
        else x_arr
    )
    dx_pad = np.zeros_like(x_pad, dtype=np.float64)
    dw = np.zeros_like(w_arr, dtype=np.float64)
    db = np.sum(g_arr, axis=(0, 2, 3), dtype=np.float64) if has_bias else None

    for b in range(b_sz):
        for co in range(c_out):
            for ho in range(h_out):
                h_base = ho * s_h
                for wo in range(w_out):
                    w_base = wo * s_w
                    g_val = float(g_arr[b, co, ho, wo])
                    for ci in range(c_in):
                        for kh in range(k_h):
                            ih = h_base + kh * d_h
                            for kw in range(k_w):
                                iw = w_base + kw * d_w
                                dw[co, ci, kh, kw] += g_val * x_pad[b, ci, ih, iw]
                                dx_pad[b, ci, ih, iw] += g_val * w_arr[co, ci, kh, kw]
    dx = dx_pad[:, :, p_h : p_h + h_in, p_w : p_w + w_in].copy()
    return dx, dw, db


def conv2d(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    *,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 0,
    dilation: int | tuple[int, int] = 1,
    padding_mode: str = "zeros",
) -> Tensor:
    """Differentiable 2D cross-correlation over ``(B, C_in, H, W)`` float64 Tensors."""
    if padding_mode != "zeros":
        raise ValueError(f"Unsupported padding_mode {padding_mode!r}; only 'zeros' is supported.")
    tx = ensure_tensor(x)
    tw = ensure_tensor(weight)
    tb = ensure_tensor(bias) if bias is not None else None

    out_shape = compute_conv2d_output_shape(
        tx.shape, tw.shape, stride=stride, padding=padding, dilation=dilation
    )
    b_sz, c_out, h_out, w_out = out_shape
    _, c_in, k_h, k_w = tw.shape

    if tb is not None and (tb.ndim != 1 or tb.shape[0] != c_out):
        raise ValueError(f"Conv2d bias must have shape ({c_out},); got {tb.shape}.")

    s_h, s_w = _normalize_pair(stride, "stride", min_value=1)
    p_h, p_w = _normalize_pair(padding, "padding", min_value=0)
    d_h, d_w = _normalize_pair(dilation, "dilation", min_value=1)

    cols, h_pad, w_pad = _im2col_matrix(
        tx._data,
        k_h=k_h,
        k_w=k_w,
        s_h=s_h,
        s_w=s_w,
        p_h=p_h,
        p_w=p_w,
        d_h=d_h,
        d_w=d_w,
        h_out=h_out,
        w_out=w_out,
    )
    w_mat = tw._data.reshape(c_out, c_in * k_h * k_w).T
    out_2d = cols @ w_mat  # (B * H_out * W_out, C_out)
    out_arr = np.transpose(out_2d.reshape(b_sz, h_out, w_out, c_out), (0, 3, 1, 2)).copy()
    if tb is not None:
        out_arr += tb._data.reshape(1, c_out, 1, 1)
    out_arr = _check_finite_forward(out_arr, "conv2d")

    children: tuple[Tensor, ...] = (tx, tw, tb) if tb is not None else (tx, tw)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        g_arr = np.asarray(g, dtype=np.float64)
        g_mat = np.ascontiguousarray(
            np.transpose(g_arr, (0, 2, 3, 1)).reshape(b_sz * h_out * w_out, c_out),
            dtype=np.float64,
        )
        if tb is not None and tb.requires_grad:
            _accumulate_grad(bufs, tb, np.sum(g_arr, axis=(0, 2, 3), dtype=np.float64))
        if tw.requires_grad:
            dw_mat = cols.T @ g_mat  # (C_in * K_h * K_w, C_out)
            dw = dw_mat.T.reshape(c_out, c_in, k_h, k_w).copy()
            _accumulate_grad(bufs, tw, dw)
        if tx.requires_grad:
            w_cur_mat = tw._data.reshape(c_out, c_in * k_h * k_w).T
            dcol_mat = g_mat @ w_cur_mat.T
            dx = _col2im_grad_input(
                dcol_mat,
                x_shape=tx.shape,
                h_pad=h_pad,
                w_pad=w_pad,
                k_h=k_h,
                k_w=k_w,
                s_h=s_h,
                s_w=s_w,
                p_h=p_h,
                p_w=p_w,
                d_h=d_h,
                d_w=d_w,
                h_out=h_out,
                w_out=w_out,
            )
            _accumulate_grad(bufs, tx, dx)

    return _make_node(out_arr, children, "conv2d", _backward)
