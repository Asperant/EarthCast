"""Custom Transformer Encoder and Decoder modules built on EarthCast autodiff."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from earthcast.autodiff.operations import ensure_tensor
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.activations import GELU
from earthcast.nn.attention import MultiHeadAttention
from earthcast.nn.dropout import Dropout
from earthcast.nn.layers import Linear
from earthcast.nn.module import Module
from earthcast.nn.normalization import LayerNorm


class TransformerEncoderLayer(Module):
    """Single Transformer encoder block supporting Pre-Norm and Post-Norm residual layouts."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int = 128,
        *,
        dropout: float = 0.1,
        norm_first: bool = True,
        norm_eps: float = 1e-5,
        bias: bool = True,
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        if int(d_ff) < 1:
            raise ValueError(f"d_ff must be >= 1; got {d_ff}.")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ff = int(d_ff)
        self.dropout_p = float(dropout)
        self.norm_first = bool(norm_first)
        self.norm_eps = float(norm_eps)

        s0 = None if seed is None else int(seed)
        self.self_attn = MultiHeadAttention(self.d_model, self.num_heads, dropout=self.dropout_p, bias=bias, seed=s0)
        self.linear1 = Linear(
            self.d_model, self.d_ff, bias=bias, init_method="xavier_uniform", seed=None if s0 is None else s0 + 10
        )
        self.activation = GELU()
        self.dropout_ff = Dropout(self.dropout_p, seed=None if s0 is None else s0 + 11)
        self.linear2 = Linear(
            self.d_ff, self.d_model, bias=bias, init_method="xavier_uniform", seed=None if s0 is None else s0 + 12
        )
        self.norm1 = LayerNorm(self.d_model, eps=self.norm_eps)
        self.norm2 = LayerNorm(self.d_model, eps=self.norm_eps)
        self.dropout1 = Dropout(self.dropout_p, seed=None if s0 is None else s0 + 13)
        self.dropout2 = Dropout(self.dropout_p, seed=None if s0 is None else s0 + 14)

    def _ff_block(self, x: Tensor) -> Tensor:
        return self.linear2(self.dropout_ff(self.activation(self.linear1(x))))

    def forward(
        self,
        src: Tensor | Any,
        *,
        src_mask: np.ndarray | Tensor | None = None,
        src_key_padding_mask: np.ndarray | None = None,
        is_causal: bool = False,
        return_weights: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        x = ensure_tensor(src)
        if self.norm_first:
            nx = self.norm1(x)
            attn_out, attn_w = self.self_attn(
                nx,
                nx,
                nx,
                attn_mask=src_mask,
                key_padding_mask=src_key_padding_mask,
                is_causal=is_causal,
                return_weights=True,
            )
            x1 = x + self.dropout1(attn_out)
            y = x1 + self.dropout2(self._ff_block(self.norm2(x1)))
        else:
            attn_out, attn_w = self.self_attn(
                x,
                x,
                x,
                attn_mask=src_mask,
                key_padding_mask=src_key_padding_mask,
                is_causal=is_causal,
                return_weights=True,
            )
            x1 = self.norm1(x + self.dropout1(attn_out))
            y = self.norm2(x1 + self.dropout2(self._ff_block(x1)))

        if return_weights:
            return y, attn_w
        return y


class TransformerEncoder(Module):
    """Stack of TransformerEncoderLayer modules with optional final LayerNorm."""

    def __init__(
        self,
        layers: Sequence[TransformerEncoderLayer] | None = None,
        *,
        num_layers: int | None = None,
        d_model: int | None = None,
        num_heads: int | None = None,
        d_ff: int = 128,
        dropout: float = 0.1,
        norm_first: bool = True,
        norm_eps: float = 1e-5,
        final_norm: bool = True,
        norm: LayerNorm | None = None,
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        if layers is not None:
            layer_seq = list(layers)
            if not layer_seq:
                raise ValueError("TransformerEncoder requires at least 1 layer.")
        else:
            if num_layers is None or d_model is None or num_heads is None:
                raise ValueError("Specify either `layers` or (`num_layers`, `d_model`, `num_heads`).")
            nl = int(num_layers)
            if nl < 1:
                raise ValueError(f"num_layers must be >= 1; got {nl}.")
            layer_seq = [
                TransformerEncoderLayer(
                    d_model=int(d_model),
                    num_heads=int(num_heads),
                    d_ff=int(d_ff),
                    dropout=float(dropout),
                    norm_first=bool(norm_first),
                    norm_eps=float(norm_eps),
                    seed=None if seed is None else int(seed) + 100 * i,
                )
                for i in range(nl)
            ]

        self.layers_tuple = tuple(layer_seq)
        for i, lyr in enumerate(self.layers_tuple):
            self.register_module(f"layer_{i}", lyr)

        dm = self.layers_tuple[0].d_model
        if norm is not None:
            self.norm: LayerNorm | None = norm
        elif final_norm:
            self.norm = LayerNorm(dm, eps=self.layers_tuple[0].norm_eps)
        else:
            self.norm = None

    def forward(
        self,
        src: Tensor | Any,
        *,
        mask: np.ndarray | Tensor | None = None,
        src_key_padding_mask: np.ndarray | None = None,
        is_causal: bool = False,
        return_weights: bool = False,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        x = ensure_tensor(src)
        weights_list: list[Tensor] = []
        for lyr in self.layers_tuple:
            if return_weights:
                x, w = lyr(
                    x,
                    src_mask=mask,
                    src_key_padding_mask=src_key_padding_mask,
                    is_causal=is_causal,
                    return_weights=True,
                )
                weights_list.append(w)
            else:
                x = lyr(
                    x,
                    src_mask=mask,
                    src_key_padding_mask=src_key_padding_mask,
                    is_causal=is_causal,
                    return_weights=False,
                )
        if self.norm is not None:
            x = self.norm(x)
        if return_weights:
            return x, weights_list
        return x


class TransformerDecoderLayer(Module):
    """Transformer decoder layer with masked self-attention, encoder-decoder cross-attention, and FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int = 128,
        *,
        dropout: float = 0.1,
        norm_first: bool = True,
        norm_eps: float = 1e-5,
        bias: bool = True,
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        if int(d_ff) < 1:
            raise ValueError(f"d_ff must be >= 1; got {d_ff}.")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ff = int(d_ff)
        self.dropout_p = float(dropout)
        self.norm_first = bool(norm_first)
        self.norm_eps = float(norm_eps)

        s0 = None if seed is None else int(seed)
        self.self_attn = MultiHeadAttention(self.d_model, self.num_heads, dropout=self.dropout_p, bias=bias, seed=s0)
        self.cross_attn = MultiHeadAttention(
            self.d_model, self.num_heads, dropout=self.dropout_p, bias=bias, seed=None if s0 is None else s0 + 20
        )
        self.linear1 = Linear(
            self.d_model, self.d_ff, bias=bias, init_method="xavier_uniform", seed=None if s0 is None else s0 + 30
        )
        self.activation = GELU()
        self.dropout_ff = Dropout(self.dropout_p, seed=None if s0 is None else s0 + 31)
        self.linear2 = Linear(
            self.d_ff, self.d_model, bias=bias, init_method="xavier_uniform", seed=None if s0 is None else s0 + 32
        )
        self.norm1 = LayerNorm(self.d_model, eps=self.norm_eps)
        self.norm2 = LayerNorm(self.d_model, eps=self.norm_eps)
        self.norm3 = LayerNorm(self.d_model, eps=self.norm_eps)
        self.dropout1 = Dropout(self.dropout_p, seed=None if s0 is None else s0 + 33)
        self.dropout2 = Dropout(self.dropout_p, seed=None if s0 is None else s0 + 34)
        self.dropout3 = Dropout(self.dropout_p, seed=None if s0 is None else s0 + 35)

    def _ff_block(self, x: Tensor) -> Tensor:
        return self.linear2(self.dropout_ff(self.activation(self.linear1(x))))

    def forward(
        self,
        tgt: Tensor | Any,
        memory: Tensor | Any,
        *,
        tgt_mask: np.ndarray | Tensor | None = None,
        memory_mask: np.ndarray | Tensor | None = None,
        tgt_key_padding_mask: np.ndarray | None = None,
        memory_key_padding_mask: np.ndarray | None = None,
        tgt_is_causal: bool = True,
        return_weights: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        x = ensure_tensor(tgt)
        mem = ensure_tensor(memory)
        if self.norm_first:
            nx = self.norm1(x)
            sa_out, sa_w = self.self_attn(
                nx,
                nx,
                nx,
                attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask,
                is_causal=tgt_is_causal,
                return_weights=True,
            )
            x1 = x + self.dropout1(sa_out)
            ca_out, ca_w = self.cross_attn(
                self.norm2(x1),
                mem,
                mem,
                attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask,
                is_causal=False,
                return_weights=True,
            )
            x2 = x1 + self.dropout2(ca_out)
            y = x2 + self.dropout3(self._ff_block(self.norm3(x2)))
        else:
            sa_out, sa_w = self.self_attn(
                x,
                x,
                x,
                attn_mask=tgt_mask,
                key_padding_mask=tgt_key_padding_mask,
                is_causal=tgt_is_causal,
                return_weights=True,
            )
            x1 = self.norm1(x + self.dropout1(sa_out))
            ca_out, ca_w = self.cross_attn(
                x1,
                mem,
                mem,
                attn_mask=memory_mask,
                key_padding_mask=memory_key_padding_mask,
                is_causal=False,
                return_weights=True,
            )
            x2 = self.norm2(x1 + self.dropout2(ca_out))
            y = self.norm3(x2 + self.dropout3(self._ff_block(x2)))

        if return_weights:
            return y, {"self_attn": sa_w, "cross_attn": ca_w}
        return y


class TransformerDecoder(Module):
    """Stack of TransformerDecoderLayer modules with optional final LayerNorm."""

    def __init__(
        self,
        layers: Sequence[TransformerDecoderLayer] | None = None,
        *,
        num_layers: int | None = None,
        d_model: int | None = None,
        num_heads: int | None = None,
        d_ff: int = 128,
        dropout: float = 0.1,
        norm_first: bool = True,
        norm_eps: float = 1e-5,
        final_norm: bool = True,
        norm: LayerNorm | None = None,
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        if layers is not None:
            layer_seq = list(layers)
            if not layer_seq:
                raise ValueError("TransformerDecoder requires at least 1 layer.")
        else:
            if num_layers is None or d_model is None or num_heads is None:
                raise ValueError("Specify either `layers` or (`num_layers`, `d_model`, `num_heads`).")
            nl = int(num_layers)
            if nl < 1:
                raise ValueError(f"num_layers must be >= 1; got {nl}.")
            layer_seq = [
                TransformerDecoderLayer(
                    d_model=int(d_model),
                    num_heads=int(num_heads),
                    d_ff=int(d_ff),
                    dropout=float(dropout),
                    norm_first=bool(norm_first),
                    norm_eps=float(norm_eps),
                    seed=None if seed is None else int(seed) + 100 * i,
                )
                for i in range(nl)
            ]

        self.layers_tuple = tuple(layer_seq)
        for i, lyr in enumerate(self.layers_tuple):
            self.register_module(f"layer_{i}", lyr)

        dm = self.layers_tuple[0].d_model
        if norm is not None:
            self.norm: LayerNorm | None = norm
        elif final_norm:
            self.norm = LayerNorm(dm, eps=self.layers_tuple[0].norm_eps)
        else:
            self.norm = None

    def forward(
        self,
        tgt: Tensor | Any,
        memory: Tensor | Any,
        *,
        tgt_mask: np.ndarray | Tensor | None = None,
        memory_mask: np.ndarray | Tensor | None = None,
        tgt_key_padding_mask: np.ndarray | None = None,
        memory_key_padding_mask: np.ndarray | None = None,
        tgt_is_causal: bool = True,
        return_weights: bool = False,
    ) -> Tensor | tuple[Tensor, list[dict[str, Tensor]]]:
        x = ensure_tensor(tgt)
        mem = ensure_tensor(memory)
        weights_list: list[dict[str, Tensor]] = []
        for lyr in self.layers_tuple:
            if return_weights:
                x, w = lyr(
                    x,
                    mem,
                    tgt_mask=tgt_mask,
                    memory_mask=memory_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                    tgt_is_causal=tgt_is_causal,
                    return_weights=True,
                )
                weights_list.append(w)
            else:
                x = lyr(
                    x,
                    mem,
                    tgt_mask=tgt_mask,
                    memory_mask=memory_mask,
                    tgt_key_padding_mask=tgt_key_padding_mask,
                    memory_key_padding_mask=memory_key_padding_mask,
                    tgt_is_causal=tgt_is_causal,
                    return_weights=False,
                )
        if self.norm is not None:
            x = self.norm(x)
        if return_weights:
            return x, weights_list
        return x
