"""Multi-Head Attention, Positional Encodings, Attention Pooling, and Calendar Features."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from earthcast.autodiff.attention import (
    build_causal_mask,
    build_key_padding_mask,
    combine_attention_masks,
    scaled_dot_product_attention,
)
from earthcast.autodiff.operations import ensure_tensor, matmul, softmax
from earthcast.autodiff.sequence import swapaxes
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.initialization import initialize_weights
from earthcast.nn.layers import Linear
from earthcast.nn.module import Module
from earthcast.nn.parameter import Parameter


class MultiHeadAttention(Module):
    """Differentiable Multi-Head Attention for batch-first sequences ``(B, L, d_model)``."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        *,
        dropout: float = 0.0,
        bias: bool = True,
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        if isinstance(d_model, bool) or int(d_model) < 1:
            raise ValueError(f"d_model must be integer >= 1; got {d_model!r}.")
        if isinstance(num_heads, bool) or int(num_heads) < 1:
            raise ValueError(f"num_heads must be integer >= 1; got {num_heads!r}.")
        dm = int(d_model)
        nh = int(num_heads)
        if dm % nh != 0:
            raise ValueError(f"d_model ({dm}) must be divisible by num_heads ({nh}).")
        drop_f = float(dropout)
        if not 0.0 <= drop_f < 1.0:
            raise ValueError(f"dropout must be in [0, 1); got {drop_f}.")

        self.d_model = dm
        self.num_heads = nh
        self.head_dim = dm // nh
        self.dropout_p = drop_f
        self.use_bias = bool(bias)
        self._rng = np.random.default_rng(seed)

        s0 = None if seed is None else int(seed)
        self.q_proj = Linear(dm, dm, bias=bias, init_method="xavier_uniform", seed=s0)
        self.k_proj = Linear(dm, dm, bias=bias, init_method="xavier_uniform", seed=None if s0 is None else s0 + 1)
        self.v_proj = Linear(dm, dm, bias=bias, init_method="xavier_uniform", seed=None if s0 is None else s0 + 2)
        self.out_proj = Linear(dm, dm, bias=bias, init_method="xavier_uniform", seed=None if s0 is None else s0 + 3)

    def forward(
        self,
        query: Tensor | Any,
        key: Tensor | Any | None = None,
        value: Tensor | Any | None = None,
        *,
        attn_mask: np.ndarray | Tensor | None = None,
        key_padding_mask: np.ndarray | None = None,
        is_causal: bool = False,
        return_weights: bool = False,
        explicit_dropout_mask: np.ndarray | None = None,
    ) -> Tensor | tuple[Tensor, Tensor]:
        qt = ensure_tensor(query)
        kt = qt if key is None else ensure_tensor(key)
        vt = kt if value is None else ensure_tensor(value)

        if qt.ndim != 3 or kt.ndim != 3 or vt.ndim != 3:
            raise ValueError(
                f"MultiHeadAttention expects 3D (B, L, d_model) inputs; got {qt.shape}, {kt.shape}, {vt.shape}."
            )
        if qt.shape[0] != kt.shape[0] or qt.shape[0] != vt.shape[0]:
            raise ValueError(f"Batch size mismatch: Q {qt.shape}, K {kt.shape}, V {vt.shape}.")
        if kt.shape[1] != vt.shape[1]:
            raise ValueError(f"Key/Value sequence length mismatch: {kt.shape[1]} != {vt.shape[1]}.")
        if qt.shape[2] != self.d_model or kt.shape[2] != self.d_model or vt.shape[2] != self.d_model:
            raise ValueError(f"Expected feature dim {self.d_model}; got {qt.shape[2]}, {kt.shape[2]}, {vt.shape[2]}.")

        b, l_q, _ = qt.shape
        l_k = kt.shape[1]

        q_h = swapaxes(self.q_proj(qt).reshape((b, l_q, self.num_heads, self.head_dim)), 1, 2)
        k_h = swapaxes(self.k_proj(kt).reshape((b, l_k, self.num_heads, self.head_dim)), 1, 2)
        v_h = swapaxes(self.v_proj(vt).reshape((b, l_k, self.num_heads, self.head_dim)), 1, 2)

        merged_mask: np.ndarray | None = None
        if attn_mask is not None:
            merged_mask = np.asarray(attn_mask._data if isinstance(attn_mask, Tensor) else attn_mask, dtype=bool)
        if key_padding_mask is not None:
            merged_mask = combine_attention_masks(merged_mask, build_key_padding_mask(key_padding_mask))
        if is_causal:
            merged_mask = combine_attention_masks(merged_mask, build_causal_mask(l_q, l_k))

        ctx_h, weights = scaled_dot_product_attention(
            q_h,
            k_h,
            v_h,
            mask=merged_mask,
            dropout_p=self.dropout_p,
            training=self.training,
            rng=self._rng,
            explicit_dropout_mask=explicit_dropout_mask,
            return_weights=True,
        )
        concat = swapaxes(ctx_h, 1, 2).reshape((b, l_q, self.d_model))
        out = self.out_proj(concat)
        if return_weights:
            return out, weights
        return out


class LearnedAttentionPooling(Module):
    """Differentiable learned-query attention pooling ``(B, L, d_model) -> (B, d_model)``."""

    def __init__(self, d_model: int, *, seed: int | None = 42) -> None:
        super().__init__()
        if int(d_model) < 1:
            raise ValueError(f"d_model must be >= 1; got {d_model}.")
        self.d_model = int(d_model)
        rng = np.random.default_rng(seed)
        q_init = rng.normal(0.0, 1.0 / math.sqrt(float(self.d_model)), size=(self.d_model, 1)).astype(np.float64)
        self.query_vec = Parameter(q_init, requires_grad=True, label="attn_pool.query")

    def forward(
        self,
        x: Tensor | Any,
        *,
        key_padding_mask: np.ndarray | None = None,
        return_weights: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        xt = ensure_tensor(x)
        if xt.ndim != 3 or xt.shape[2] != self.d_model:
            raise ValueError(f"Expected (B, L, {self.d_model}); got {xt.shape}.")
        # scores: (B, L, 1)
        scores = matmul(xt, self.query_vec) / math.sqrt(float(self.d_model))
        mask_arr = None
        if key_padding_mask is not None:
            kp = np.asarray(key_padding_mask, dtype=bool)
            if kp.shape != (xt.shape[0], xt.shape[1]):
                raise ValueError(f"Expected key_padding_mask {(xt.shape[0], xt.shape[1])}; got {kp.shape}.")
            mask_arr = kp[:, :, None]
        weights = softmax(scores, axis=1, mask=mask_arr)  # (B, L, 1)
        pooled = (xt * weights).sum(axis=1)  # (B, d_model)
        if return_weights:
            return pooled, weights.squeeze(axis=-1)
        return pooled


def compute_sinusoidal_table(positions: np.ndarray, d_model: int) -> np.ndarray:
    """Compute sinusoidal positional table ``PE(pos, 2i), PE(pos, 2i+1)`` for even or odd ``d_model``."""
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 1)
    dm = int(d_model)
    pe = np.zeros((len(pos), dm), dtype=np.float64)
    even_idx = np.arange(0, dm, 2, dtype=np.float64)
    div_term = np.exp(even_idx * (-math.log(10000.0) / float(dm)))
    angles = pos * div_term[None, :]
    pe[:, 0::2] = np.sin(angles)
    n_odd = dm // 2
    if n_odd > 0:
        pe[:, 1::2] = np.cos(angles[:, :n_odd])
    return pe


class SinusoidalPositionalEncoding(Module):
    """Fixed sinusoidal positional encoding supporting standard ``[0..L-1]`` or forecast-relative ``[-L+1..0]``."""

    def __init__(
        self,
        d_model: int,
        *,
        max_len: int = 1024,
        forecast_relative: bool = False,
    ) -> None:
        super().__init__()
        if int(d_model) < 1 or int(max_len) < 1:
            raise ValueError("d_model and max_len must be >= 1.")
        self.d_model = int(d_model)
        self.max_len = int(max_len)
        self.forecast_relative = bool(forecast_relative)
        positions = np.arange(self.max_len, dtype=np.float64)
        if self.forecast_relative:
            # Index max_len - 1 corresponds to origin position 0; earlier offsets are negative (-max_len+1 .. 0)
            positions = np.arange(-self.max_len + 1, 1, dtype=np.float64)
        self.register_buffer("pe", compute_sinusoidal_table(positions, self.d_model), persistent=True)

    def forward(self, x: Tensor | Any) -> Tensor:
        xt = ensure_tensor(x)
        if xt.ndim != 3 or xt.shape[2] != self.d_model:
            raise ValueError(f"Expected (B, L, {self.d_model}); got {xt.shape}.")
        seq_len = int(xt.shape[1])
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}.")
        pe_buf = self._buffers["pe"]
        assert pe_buf is not None
        if self.forecast_relative:
            sl = pe_buf[self.max_len - seq_len : self.max_len]
        else:
            sl = pe_buf[:seq_len]
        return xt + Tensor(sl[None, :, :], requires_grad=False)


class LearnedPositionalEncoding(Module):
    """Trainable positional embedding table supporting standard or forecast-relative alignment."""

    def __init__(
        self,
        d_model: int,
        *,
        max_len: int = 512,
        forecast_relative: bool = False,
        init_std: float = 0.02,
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        if int(d_model) < 1 or int(max_len) < 1:
            raise ValueError("d_model and max_len must be >= 1.")
        self.d_model = int(d_model)
        self.max_len = int(max_len)
        self.forecast_relative = bool(forecast_relative)
        w_init = initialize_weights((self.max_len, self.d_model), method="normal", std=init_std, seed=seed)
        self.weight = Parameter(w_init, requires_grad=True, label="pos_emb.weight")

    def forward(self, x: Tensor | Any) -> Tensor:
        xt = ensure_tensor(x)
        if xt.ndim != 3 or xt.shape[2] != self.d_model:
            raise ValueError(f"Expected (B, L, {self.d_model}); got {xt.shape}.")
        seq_len = int(xt.shape[1])
        if seq_len > self.max_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_len={self.max_len}.")
        sl = self.weight[self.max_len - seq_len : self.max_len] if self.forecast_relative else self.weight[:seq_len]
        return xt + sl.unsqueeze(0)


def compute_cyclic_calendar_encoding(timestamps: pd.DatetimeIndex | Any) -> np.ndarray:
    """Compute leak-free deterministic cyclic UTC hour-of-day and day-of-year features ``(T, 4)``."""
    idx = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    hour = np.asarray(idx.hour, dtype=np.float64)
    doy = np.asarray(idx.dayofyear, dtype=np.float64) - 1.0
    h_ang = 2.0 * math.pi * hour / 24.0
    d_ang = 2.0 * math.pi * doy / 365.25
    return np.column_stack([np.sin(h_ang), np.cos(h_ang), np.sin(d_ang), np.cos(d_ang)]).astype(np.float32)
