"""Differentiable vectorized 3D convolution `(B, C, T, H, W)` and 3D global average pooling for EarthCast autodiff."""

from __future__ import annotations

import numpy as np

from earthcast.autodiff.graph import _accumulate_grad
from earthcast.autodiff.operations import _make_node, ensure_tensor
from earthcast.autodiff.tensor import Tensor


def _normalize_triple(value: int | tuple[int, int, int], *, name: str, min_val: int) -> tuple[int, int, int]:
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        v = int(value)
        vals = (v, v, v)
    elif isinstance(value, tuple) and len(value) == 3:
        vals = (int(value[0]), int(value[1]), int(value[2]))
    else:
        raise ValueError(f"{name} must be int or 3-tuple of ints; got {value!r}.")
    if any(x < min_val for x in vals):
        raise ValueError(f"{name} elements must be >= {min_val}; got {vals}.")
    return vals


def compute_conv3d_output_shape(
    input_shape: tuple[int, int, int, int, int],
    kernel_size: int | tuple[int, int, int],
    *,
    stride: int | tuple[int, int, int] = 1,
    padding: int | tuple[int, int, int] = 0,
    out_channels: int | None = None,
) -> tuple[int, int, int, int, int]:
    """Compute canonical output shape `(B, C_out, T_out, H_out, W_out)` for Conv3d."""
    if len(input_shape) != 5:
        raise ValueError(f"Expected 5D input shape (B, C, T, H, W); got {input_shape}.")
    b, c_in, t_in, h_in, w_in = (int(v) for v in input_shape)
    kt, kh, kw = _normalize_triple(kernel_size, name="kernel_size", min_val=1)
    st, sh, sw = _normalize_triple(stride, name="stride", min_val=1)
    pt, ph, pw = _normalize_triple(padding, name="padding", min_val=0)
    t_num = t_in + 2 * pt - kt
    h_num = h_in + 2 * ph - kh
    w_num = w_in + 2 * pw - kw
    if t_num < 0 or h_num < 0 or w_num < 0:
        raise ValueError(
            f"Kernel size {(kt, kh, kw)} exceeds padded 3D input size {(t_in + 2*pt, h_in + 2*ph, w_in + 2*pw)}."
        )
    c_out = c_in if out_channels is None else int(out_channels)
    return (b, c_out, t_num // st + 1, h_num // sh + 1, w_num // sw + 1)


def conv3d_naive_reference(
    x_np: np.ndarray,
    w_np: np.ndarray,
    bias_np: np.ndarray | None = None,
    *,
    stride: int | tuple[int, int, int] = 1,
    padding: int | tuple[int, int, int] = 0,
) -> np.ndarray:
    """Explicit loop-based float64 3D cross-correlation reference for differential correctness tests."""
    x = np.asarray(x_np, dtype=np.float64)
    w = np.asarray(w_np, dtype=np.float64)
    b_val = np.asarray(bias_np, dtype=np.float64) if bias_np is not None else None
    b_sz, c_in, _, _, _ = x.shape
    c_out, c_wk, kt, kh, kw = w.shape
    if c_in != c_wk:
        raise ValueError("Channel mismatch in conv3d_naive_reference.")
    st, sh, sw = _normalize_triple(stride, name="stride", min_val=1)
    pt, ph, pw = _normalize_triple(padding, name="padding", min_val=0)
    _, _, t_out, h_out, w_out = compute_conv3d_output_shape(
        x.shape, (kt, kh, kw), stride=(st, sh, sw), padding=(pt, ph, pw), out_channels=c_out
    )
    x_pad = np.pad(x, ((0, 0), (0, 0), (pt, pt), (ph, ph), (pw, pw)), mode="constant")
    out = np.zeros((b_sz, c_out, t_out, h_out, w_out), dtype=np.float64)
    for bi in range(b_sz):
        for co in range(c_out):
            bias_scalar = float(b_val[co]) if b_val is not None else 0.0
            for to in range(t_out):
                t0 = to * st
                for ho in range(h_out):
                    h0 = ho * sh
                    for wo in range(w_out):
                        w0 = wo * sw
                        patch = x_pad[bi, :, t0 : t0 + kt, h0 : h0 + kh, w0 : w0 + kw]
                        out[bi, co, to, ho, wo] = float(np.sum(patch * w[co])) + bias_scalar
    return out


def conv3d(
    input_tensor: Tensor,
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    stride: int | tuple[int, int, int] = 1,
    padding: int | tuple[int, int, int] = 0,
) -> Tensor:
    """Vectorized differentiable 3D convolution `(B, C_in, T, H, W) -> (B, C_out, T_out, H_out, W_out)`."""
    xt = ensure_tensor(input_tensor)
    wt = ensure_tensor(weight)
    bt = ensure_tensor(bias) if bias is not None else None

    if xt.ndim != 5:
        raise ValueError(f"conv3d expected 5D input (B, C_in, T, H, W); got {xt.shape}.")
    if wt.ndim != 5:
        raise ValueError(f"conv3d expected 5D weight (C_out, C_in, K_t, K_h, K_w); got {wt.shape}.")
    b_sz, c_in, _, _, _ = xt.shape
    c_out, c_wk, kt, kh, kw = wt.shape
    if c_in != c_wk:
        raise ValueError(f"conv3d input channels {c_in} != weight channels {c_wk}.")
    if bt is not None and bt.shape != (c_out,):
        raise ValueError(f"conv3d expected bias shape ({c_out},); got {bt.shape}.")

    st, sh, sw = _normalize_triple(stride, name="stride", min_val=1)
    pt, ph, pw = _normalize_triple(padding, name="padding", min_val=0)
    _, _, t_out, h_out, w_out = compute_conv3d_output_shape(
        xt.shape, (kt, kh, kw), stride=(st, sh, sw), padding=(pt, ph, pw), out_channels=c_out
    )

    x_pad = np.pad(xt._data, ((0, 0), (0, 0), (pt, pt), (ph, ph), (pw, pw)), mode="constant")
    views = np.lib.stride_tricks.sliding_window_view(x_pad, (kt, kh, kw), axis=(2, 3, 4))[
        :, :, ::st, ::sh, ::sw, :, :, :
    ]
    col_2d = np.ascontiguousarray(views.transpose(0, 2, 3, 4, 1, 5, 6, 7), dtype=np.float64).reshape(
        b_sz * t_out * h_out * w_out, c_in * kt * kh * kw
    )
    w_2d = wt._data.reshape(c_out, -1)
    out_2d = col_2d @ w_2d.T
    out_arr = np.ascontiguousarray(out_2d.reshape(b_sz, t_out, h_out, w_out, c_out).transpose(0, 4, 1, 2, 3), dtype=np.float64)
    if bt is not None:
        out_arr = out_arr + bt._data.reshape(1, c_out, 1, 1, 1)

    children: tuple[Tensor, ...] = (xt, wt, bt) if bt is not None else (xt, wt)

    def _backward(g: np.ndarray, bufs: dict[int, np.ndarray]) -> None:
        g_out = np.asarray(g, dtype=np.float64)
        g_2d = np.ascontiguousarray(g_out.transpose(0, 2, 3, 4, 1), dtype=np.float64).reshape(-1, c_out)

        if bt is not None and bt.requires_grad:
            _accumulate_grad(bufs, bt, np.sum(g_out, axis=(0, 2, 3, 4), dtype=np.float64))
        if wt.requires_grad:
            dw = (g_2d.T @ col_2d).reshape(wt.shape).copy()
            _accumulate_grad(bufs, wt, dw)
        if xt.requires_grad:
            g_col = (g_2d @ w_2d).reshape(b_sz, t_out, h_out, w_out, c_in, kt, kh, kw).transpose(0, 4, 1, 2, 3, 5, 6, 7)
            gx_pad = np.zeros_like(x_pad, dtype=np.float64)
            t_lim = st * t_out
            h_lim = sh * h_out
            w_lim = sw * w_out
            for dt in range(kt):
                for dh in range(kh):
                    for dw in range(kw):
                        gx_pad[:, :, dt : dt + t_lim : st, dh : dh + h_lim : sh, dw : dw + w_lim : sw] += g_col[
                            :, :, :, :, :, dt, dh, dw
                        ]
            t_end = gx_pad.shape[2] - pt if pt > 0 else gx_pad.shape[2]
            h_end = gx_pad.shape[3] - ph if ph > 0 else gx_pad.shape[3]
            w_end = gx_pad.shape[4] - pw if pw > 0 else gx_pad.shape[4]
            _accumulate_grad(bufs, xt, np.ascontiguousarray(gx_pad[:, :, pt:t_end, ph:h_end, pw:w_end], dtype=np.float64))

    return _make_node(out_arr, children, "conv3d", _backward)


def global_avg_pool3d(x: Tensor) -> Tensor:
    """Differentiable 3D global average pooling `(B, C, T, H, W) -> (B, C)`."""
    xt = ensure_tensor(x)
    if xt.ndim != 5:
        raise ValueError(f"global_avg_pool3d expected 5D input (B, C, T, H, W); got {xt.shape}.")
    return xt.mean(axis=(2, 3, 4))
