"""Differentiable scaled dot-product attention and boolean mask utilities."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from earthcast.autodiff.operations import div, ensure_tensor, matmul, mul, softmax
from earthcast.autodiff.sequence import swapaxes
from earthcast.autodiff.tensor import Tensor


def build_causal_mask(query_len: int, key_len: int | None = None) -> np.ndarray:
    """Return boolean causal mask of shape ``(1, 1, L_q, L_k)`` (``True = allowed, False = excluded``).

    Position ``i`` may attend to key positions ``j <= i + (L_k - L_q)`` (standard prefix/causal alignment;
    when ``L_q == L_k`` this is strictly lower-triangular ``j <= i``).
    """
    lq = int(query_len)
    lk = int(key_len if key_len is not None else query_len)
    if lq < 1 or lk < 1:
        raise ValueError(f"query_len and key_len must be >= 1; got ({lq}, {lk}).")
    offset = lk - lq
    qi = np.arange(lq)[:, None]
    kj = np.arange(lk)[None, :]
    m = kj <= (qi + offset)
    return m.reshape(1, 1, lq, lk)


def build_key_padding_mask(valid_tokens: np.ndarray | Any) -> np.ndarray:
    """Convert ``(B, L_k)`` boolean mask (``True = valid token, False = padding``) to ``(B, 1, 1, L_k)``."""
    arr = np.asarray(valid_tokens, dtype=bool)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D key mask (B, L_k); got {arr.shape}.")
    if not np.all(np.any(arr, axis=1)):
        raise ValueError("Key padding mask contains an all-padding sequence row (every token False).")
    return arr[:, None, None, :]


def combine_attention_masks(mask_a: np.ndarray | None, mask_b: np.ndarray | None) -> np.ndarray | None:
    """Logical-AND combine two broadcastable boolean attention masks (``True = allowed``)."""
    if mask_a is None:
        return None if mask_b is None else np.asarray(mask_b, dtype=bool)
    if mask_b is None:
        return np.asarray(mask_a, dtype=bool)
    return np.logical_and(np.asarray(mask_a, dtype=bool), np.asarray(mask_b, dtype=bool))


def _broadcast_attention_mask(mask: Any, score_shape: tuple[int, ...]) -> np.ndarray:
    m_raw = mask._data if isinstance(mask, Tensor) else mask
    m_arr = np.asarray(m_raw, dtype=bool)
    try:
        return np.broadcast_to(m_arr, score_shape).copy()
    except ValueError as exc:
        raise ValueError(
            f"Attention mask shape {m_arr.shape} is not broadcastable to score shape {score_shape}."
        ) from exc


def scaled_dot_product_attention(
    query: Tensor | Any,
    key: Tensor | Any,
    value: Tensor | Any,
    *,
    mask: np.ndarray | Tensor | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
    rng: np.random.Generator | None = None,
    explicit_dropout_mask: np.ndarray | None = None,
    return_weights: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Compute differentiable scaled dot-product attention ``softmax(Q K^T / sqrt(d_k)) V``.

    Supports both 4D multi-head tensors:
        ``Q: (B, H, L_q, D_k)``, ``K: (B, H, L_k, D_k)``, ``V: (B, H, L_k, D_v)``
    and 3D single-head tensors:
        ``Q: (B, L_q, D_k)``, ``K: (B, L_k, D_k)``, ``V: (B, L_k, D_v)``.

    Mask convention: boolean ``True = allowed``, ``False = excluded``.
    Excluded entries receive exact zero attention probability and zero gradient contribution.
    """
    q = ensure_tensor(query)
    k = ensure_tensor(key)
    v = ensure_tensor(value)

    if q.ndim not in (3, 4) or k.ndim != q.ndim or v.ndim != q.ndim:
        raise ValueError(
            f"Q, K, V must all be 3D (B, L, D) or 4D (B, H, L, D); got {q.shape}, {k.shape}, {v.shape}."
        )
    if q.ndim == 4:
        if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0] or q.shape[1] != k.shape[1] or q.shape[1] != v.shape[1]:
            raise ValueError(f"Batch/head mismatch among Q {q.shape}, K {k.shape}, V {v.shape}.")
    else:
        if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
            raise ValueError(f"Batch mismatch among Q {q.shape}, K {k.shape}, V {v.shape}.")

    if q.shape[-1] != k.shape[-1]:
        raise ValueError(f"Query and Key feature dims must match: {q.shape[-1]} != {k.shape[-1]}.")
    if k.shape[-2] != v.shape[-2]:
        raise ValueError(f"Key and Value sequence lengths must match: {k.shape[-2]} != {v.shape[-2]}.")

    d_k = int(q.shape[-1])
    if d_k < 1 or q.shape[-2] < 1 or k.shape[-2] < 1:
        raise ValueError(f"Attention dimensions must be positive; got Q {q.shape}, K {k.shape}.")

    scores = div(matmul(q, swapaxes(k, -1, -2)), math.sqrt(float(d_k)))
    mask_b = _broadcast_attention_mask(mask, scores.shape) if mask is not None else None
    attn_probs = softmax(scores, axis=-1, mask=mask_b)

    if training and float(dropout_p) > 0.0:
        p_drop = float(dropout_p)
        if not 0.0 <= p_drop < 1.0:
            raise ValueError(f"dropout_p must be in [0, 1); got {p_drop}.")
        if explicit_dropout_mask is not None:
            keep = np.asarray(explicit_dropout_mask, dtype=np.float64)
            if keep.shape != attn_probs.shape:
                raise ValueError(f"explicit_dropout_mask shape {keep.shape} != {attn_probs.shape}.")
        else:
            gen = rng if rng is not None else np.random.default_rng()
            keep = (gen.random(attn_probs.shape) >= p_drop).astype(np.float64)
        attn_drop = mul(attn_probs, keep / (1.0 - p_drop))
    else:
        attn_drop = attn_probs

    out = matmul(attn_drop, v)
    if return_weights:
        return out, attn_probs
    return out
