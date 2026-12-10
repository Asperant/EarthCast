"""Temporal Transformer and GRU+Attention forecasting models with exact PyTorch mirrors."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn as torch_nn

from earthcast.autodiff import (
    Tensor,
    binary_cross_entropy_with_logits,
    concatenate,
    ensure_tensor,
    half_mse_loss,
    l2_regularization,
    mse_loss,
    sequence_mean,
)
from earthcast.classification_metrics import average_precision_score
from earthcast.metrics import root_mean_squared_error
from earthcast.models.logistic_regression import compute_sample_weights, stable_sigmoid
from earthcast.models.mlp import TargetScaler
from earthcast.models.recurrent import _build_custom_head
from earthcast.nn import (
    GRU,
    Dropout,
    LayerNorm,
    LearnedAttentionPooling,
    LearnedPositionalEncoding,
    Linear,
    Module,
    SinusoidalPositionalEncoding,
    Trainer,
    TransformerEncoder,
    compute_sinusoidal_table,
    load_inference_checkpoint,
    make_scheduler,
    predict_batched,
    save_inference_checkpoint,
)
from earthcast.optimization import Adam, Optimizer


class TemporalTransformerNet(Module):
    """Custom NumPy sequence-to-one Temporal Transformer encoder forecasting network."""

    def __init__(
        self,
        input_size: int,
        *,
        d_model: int = 32,
        num_heads: int = 4,
        num_layers: int = 1,
        d_ff: int = 64,
        positional_encoding: str = "sinusoidal",
        forecast_relative: bool = True,
        max_len: int = 256,
        aggregation: str = "last_mean",
        head_hidden_dim: int | None = 32,
        out_features: int = 1,
        dropout_p: float = 0.1,
        norm_first: bool = True,
        use_causal_mask: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        pe_mode = str(positional_encoding).lower()
        if pe_mode not in ("none", "sinusoidal", "learned"):
            raise ValueError(f"Unsupported positional_encoding {positional_encoding!r}.")
        ag = str(aggregation).lower()
        if ag not in ("last", "mean", "last_mean", "attn_pool"):
            raise ValueError(f"Unsupported aggregation {aggregation!r}.")

        self.input_size = int(input_size)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.d_ff = int(d_ff)
        self.positional_encoding = pe_mode
        self.forecast_relative = bool(forecast_relative)
        self.max_len = int(max_len)
        self.aggregation = ag
        self.head_hidden_dim = head_hidden_dim
        self.out_features = int(out_features)
        self.dropout_p = float(dropout_p)
        self.norm_first = bool(norm_first)
        self.use_causal_mask = bool(use_causal_mask)
        self.seed = int(seed)

        self.input_proj = Linear(
            self.input_size, self.d_model, bias=True, init_method="xavier_uniform", seed=self.seed
        )
        if pe_mode == "sinusoidal":
            self.pos_enc: Module | None = SinusoidalPositionalEncoding(
                self.d_model, max_len=self.max_len, forecast_relative=self.forecast_relative
            )
        elif pe_mode == "learned":
            self.pos_enc = LearnedPositionalEncoding(
                self.d_model,
                max_len=self.max_len,
                forecast_relative=self.forecast_relative,
                seed=self.seed + 7,
            )
        else:
            self.pos_enc = None

        self.encoder = TransformerEncoder(
            num_layers=self.num_layers,
            d_model=self.d_model,
            num_heads=self.num_heads,
            d_ff=self.d_ff,
            dropout=self.dropout_p,
            norm_first=self.norm_first,
            final_norm=True,
            seed=self.seed + 31,
        )
        self.attn_pool: LearnedAttentionPooling | None = (
            LearnedAttentionPooling(self.d_model, seed=self.seed + 91) if ag == "attn_pool" else None
        )
        agg_dim = self.d_model * (2 if ag == "last_mean" else 1)
        self.agg_norm = LayerNorm(agg_dim)
        self.agg_dropout: Dropout | None = Dropout(self.dropout_p, seed=self.seed + 111) if self.dropout_p > 0.0 else None
        self.head = _build_custom_head(
            agg_dim, self.head_hidden_dim, self.out_features, dropout_p=self.dropout_p, seed=self.seed + 211
        )

    def encode(
        self,
        x: Tensor | Any,
        *,
        src_mask: np.ndarray | Tensor | None = None,
        src_key_padding_mask: np.ndarray | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        h = self.input_proj(ensure_tensor(x))
        if self.pos_enc is not None:
            h = self.pos_enc(h)
        if return_attention:
            seq_out, attn_list = self.encoder(
                h,
                mask=src_mask,
                src_key_padding_mask=src_key_padding_mask,
                is_causal=self.use_causal_mask,
                return_weights=True,
            )
        else:
            seq_out = self.encoder(
                h,
                mask=src_mask,
                src_key_padding_mask=src_key_padding_mask,
                is_causal=self.use_causal_mask,
                return_weights=False,
            )
            attn_list = []

        last_tok = seq_out[:, -1, :]
        if self.aggregation == "last":
            feat = last_tok
        elif self.aggregation == "mean":
            feat = sequence_mean(seq_out, axis=1)
        elif self.aggregation == "last_mean":
            feat = concatenate([last_tok, sequence_mean(seq_out, axis=1)], axis=1)
        else:
            assert self.attn_pool is not None
            feat = self.attn_pool(seq_out, key_padding_mask=src_key_padding_mask, return_weights=False)

        feat = self.agg_norm(feat)
        if self.agg_dropout is not None:
            feat = self.agg_dropout(feat)
        if return_attention:
            return feat, attn_list
        return feat

    def forward(
        self,
        x: Tensor | Any,
        *,
        src_mask: np.ndarray | Tensor | None = None,
        src_key_padding_mask: np.ndarray | None = None,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, list[Tensor]]:
        if return_attention:
            feat, attn_list = self.encode(
                x, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask, return_attention=True
            )
            return self.head(feat), attn_list
        return self.head(self.encode(x, src_mask=src_mask, src_key_padding_mask=src_key_padding_mask))


class _TorchEncoderBlock(torch_nn.Module):
    """Exact PyTorch counterpart to EarthCast ``TransformerEncoderLayer`` (using approximate='tanh' GELU)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout_p: float,
        norm_first: bool,
    ) -> None:
        super().__init__()
        self.norm_first = bool(norm_first)
        self.self_attn = torch_nn.MultiheadAttention(d_model, num_heads, dropout=dropout_p, batch_first=True)
        self.linear1 = torch_nn.Linear(d_model, d_ff)
        self.dropout_ff = torch_nn.Dropout(dropout_p)
        self.linear2 = torch_nn.Linear(d_ff, d_model)
        self.norm1 = torch_nn.LayerNorm(d_model, eps=1e-5)
        self.norm2 = torch_nn.LayerNorm(d_model, eps=1e-5)
        self.dropout1 = torch_nn.Dropout(dropout_p)
        self.dropout2 = torch_nn.Dropout(dropout_p)

    def _ff(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout_ff(torch_nn.functional.gelu(self.linear1(x), approximate="tanh")))

    def forward(
        self,
        x: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
        key_padding_mask: torch.Tensor | None = None,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.norm_first:
            nx = self.norm1(x)
            sa, aw = self.self_attn(
                nx,
                nx,
                nx,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                need_weights=return_weights,
                average_attn_weights=False,
            )
            x1 = x + self.dropout1(sa)
            y = x1 + self.dropout2(self._ff(self.norm2(x1)))
        else:
            sa, aw = self.self_attn(
                x,
                x,
                x,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                need_weights=return_weights,
                average_attn_weights=False,
            )
            x1 = self.norm1(x + self.dropout1(sa))
            y = self.norm2(x1 + self.dropout2(self._ff(x1)))
        return y, aw


class TorchTemporalTransformerNet(torch_nn.Module):
    """Exact PyTorch counterpart to ``TemporalTransformerNet`` for float32 training & float64 parity."""

    def __init__(
        self,
        input_size: int,
        *,
        d_model: int = 32,
        num_heads: int = 4,
        num_layers: int = 1,
        d_ff: int = 64,
        positional_encoding: str = "sinusoidal",
        forecast_relative: bool = True,
        max_len: int = 256,
        aggregation: str = "last_mean",
        head_hidden_dim: int | None = 32,
        out_features: int = 1,
        dropout_p: float = 0.1,
        norm_first: bool = True,
        use_causal_mask: bool = False,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.d_ff = int(d_ff)
        self.positional_encoding = str(positional_encoding).lower()
        self.forecast_relative = bool(forecast_relative)
        self.max_len = int(max_len)
        self.aggregation = str(aggregation).lower()
        self.use_causal_mask = bool(use_causal_mask)

        self.input_proj = torch_nn.Linear(self.input_size, self.d_model)
        if self.positional_encoding == "sinusoidal":
            pos = np.arange(-self.max_len + 1, 1) if self.forecast_relative else np.arange(self.max_len)
            self.register_buffer("pe", torch.tensor(compute_sinusoidal_table(pos, self.d_model), dtype=torch.float32))
            self.pos_emb: torch_nn.Parameter | None = None
        elif self.positional_encoding == "learned":
            self.pe = None
            self.pos_emb = torch_nn.Parameter(torch.randn(self.max_len, self.d_model) * 0.02)
        else:
            self.pe = None
            self.pos_emb = None

        self.layers = torch_nn.ModuleList(
            [_TorchEncoderBlock(self.d_model, self.num_heads, self.d_ff, float(dropout_p), bool(norm_first)) for _ in range(self.num_layers)]
        )
        self.enc_norm = torch_nn.LayerNorm(self.d_model, eps=1e-5)
        self.attn_pool_vec: torch_nn.Parameter | None = (
            torch_nn.Parameter(torch.randn(self.d_model, 1) / math.sqrt(float(self.d_model)))
            if self.aggregation == "attn_pool"
            else None
        )
        agg_dim = self.d_model * (2 if self.aggregation == "last_mean" else 1)
        self.agg_norm = torch_nn.LayerNorm(agg_dim, eps=1e-5)
        self.agg_dropout = torch_nn.Dropout(float(dropout_p)) if float(dropout_p) > 0.0 else None

        head_layers: list[torch_nn.Module] = []
        cur = agg_dim
        if head_hidden_dim is not None:
            head_layers.append(torch_nn.Linear(cur, int(head_hidden_dim)))
            head_layers.append(torch_nn.ReLU())
            if float(dropout_p) > 0.0:
                head_layers.append(torch_nn.Dropout(float(dropout_p)))
            cur = int(head_hidden_dim)
        head_layers.append(torch_nn.Linear(cur, int(out_features)))
        self.head = torch_nn.Sequential(*head_layers)

    def encode(
        self,
        x: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        h = self.input_proj(x)
        L = int(h.shape[1])
        if self.positional_encoding == "sinusoidal" and self.pe is not None:
            sl = self.pe[self.max_len - L : self.max_len] if self.forecast_relative else self.pe[:L]
            h = h + sl.to(dtype=h.dtype, device=h.device).unsqueeze(0)
        elif self.positional_encoding == "learned" and self.pos_emb is not None:
            sl = self.pos_emb[self.max_len - L : self.max_len] if self.forecast_relative else self.pos_emb[:L]
            h = h + sl.unsqueeze(0)

        attn_mask = None
        if self.use_causal_mask:
            # PyTorch MultiheadAttention boolean mask: True = IGNORED
            attn_mask = torch.triu(torch.ones((L, L), dtype=torch.bool, device=h.device), diagonal=1)

        attn_list: list[torch.Tensor] = []
        for lyr in self.layers:
            h, aw = lyr(h, attn_mask=attn_mask, return_weights=return_attention)
            if return_attention and aw is not None:
                attn_list.append(aw)
        h = self.enc_norm(h)

        last_tok = h[:, -1, :]
        if self.aggregation == "last":
            feat = last_tok
        elif self.aggregation == "mean":
            feat = h.mean(dim=1)
        elif self.aggregation == "last_mean":
            feat = torch.cat([last_tok, h.mean(dim=1)], dim=1)
        else:
            assert self.attn_pool_vec is not None
            sc = torch.matmul(h, self.attn_pool_vec) / math.sqrt(float(self.d_model))
            wt = torch.softmax(sc, dim=1)
            feat = (h * wt).sum(dim=1)

        feat = self.agg_norm(feat)
        if self.agg_dropout is not None:
            feat = self.agg_dropout(feat)
        if return_attention:
            return feat, attn_list
        return feat

    def forward(self, x: torch.Tensor, *, return_attention: bool = False) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if return_attention:
            feat, attn_list = self.encode(x, return_attention=True)
            return self.head(feat), attn_list
        return self.head(self.encode(x, return_attention=False))


def sync_custom_transformer_to_torch(
    custom_net: TemporalTransformerNet,
    torch_net: TorchTemporalTransformerNet,
    *,
    dtype: torch.dtype = torch.float64,
) -> None:
    """Copy parameters strictly from ``TemporalTransformerNet`` into ``TorchTemporalTransformerNet``."""
    torch_net.to(dtype=dtype)
    with torch.no_grad():
        torch_net.input_proj.weight.copy_(torch.tensor(custom_net.input_proj.weight._data.T, dtype=dtype))
        if custom_net.input_proj.bias is not None and torch_net.input_proj.bias is not None:
            torch_net.input_proj.bias.copy_(torch.tensor(custom_net.input_proj.bias._data, dtype=dtype))

        if isinstance(custom_net.pos_enc, SinusoidalPositionalEncoding) and torch_net.pe is not None:
            torch_net.pe.copy_(torch.tensor(custom_net.pos_enc._buffers["pe"], dtype=dtype))
        if isinstance(custom_net.pos_enc, LearnedPositionalEncoding) and torch_net.pos_emb is not None:
            torch_net.pos_emb.copy_(torch.tensor(custom_net.pos_enc.weight._data, dtype=dtype))

        for c_lyr, t_lyr in zip(custom_net.encoder.layers_tuple, torch_net.layers):
            in_w = np.concatenate(
                [c_lyr.self_attn.q_proj.weight._data.T, c_lyr.self_attn.k_proj.weight._data.T, c_lyr.self_attn.v_proj.weight._data.T],
                axis=0,
            )
            t_lyr.self_attn.in_proj_weight.copy_(torch.tensor(in_w, dtype=dtype))
            assert c_lyr.self_attn.q_proj.bias is not None and c_lyr.self_attn.k_proj.bias is not None and c_lyr.self_attn.v_proj.bias is not None
            in_b = np.concatenate(
                [c_lyr.self_attn.q_proj.bias._data, c_lyr.self_attn.k_proj.bias._data, c_lyr.self_attn.v_proj.bias._data],
                axis=0,
            )
            t_lyr.self_attn.in_proj_bias.copy_(torch.tensor(in_b, dtype=dtype))
            t_lyr.self_attn.out_proj.weight.copy_(torch.tensor(c_lyr.self_attn.out_proj.weight._data.T, dtype=dtype))
            assert c_lyr.self_attn.out_proj.bias is not None
            t_lyr.self_attn.out_proj.bias.copy_(torch.tensor(c_lyr.self_attn.out_proj.bias._data, dtype=dtype))

            t_lyr.linear1.weight.copy_(torch.tensor(c_lyr.linear1.weight._data.T, dtype=dtype))
            assert c_lyr.linear1.bias is not None
            t_lyr.linear1.bias.copy_(torch.tensor(c_lyr.linear1.bias._data, dtype=dtype))
            t_lyr.linear2.weight.copy_(torch.tensor(c_lyr.linear2.weight._data.T, dtype=dtype))
            assert c_lyr.linear2.bias is not None
            t_lyr.linear2.bias.copy_(torch.tensor(c_lyr.linear2.bias._data, dtype=dtype))

            assert c_lyr.norm1.weight is not None and c_lyr.norm1.bias is not None
            t_lyr.norm1.weight.copy_(torch.tensor(c_lyr.norm1.weight._data, dtype=dtype))
            t_lyr.norm1.bias.copy_(torch.tensor(c_lyr.norm1.bias._data, dtype=dtype))
            assert c_lyr.norm2.weight is not None and c_lyr.norm2.bias is not None
            t_lyr.norm2.weight.copy_(torch.tensor(c_lyr.norm2.weight._data, dtype=dtype))
            t_lyr.norm2.bias.copy_(torch.tensor(c_lyr.norm2.bias._data, dtype=dtype))

        assert custom_net.encoder.norm is not None
        assert custom_net.encoder.norm.weight is not None and custom_net.encoder.norm.bias is not None
        torch_net.enc_norm.weight.copy_(torch.tensor(custom_net.encoder.norm.weight._data, dtype=dtype))
        torch_net.enc_norm.bias.copy_(torch.tensor(custom_net.encoder.norm.bias._data, dtype=dtype))

        if custom_net.attn_pool is not None and torch_net.attn_pool_vec is not None:
            torch_net.attn_pool_vec.copy_(torch.tensor(custom_net.attn_pool.query_vec._data, dtype=dtype))

        assert custom_net.agg_norm.weight is not None and custom_net.agg_norm.bias is not None
        torch_net.agg_norm.weight.copy_(torch.tensor(custom_net.agg_norm.weight._data, dtype=dtype))
        torch_net.agg_norm.bias.copy_(torch.tensor(custom_net.agg_norm.bias._data, dtype=dtype))

        c_linears = [m for m in custom_net.head.modules() if isinstance(m, Linear)]
        t_linears = [m for m in torch_net.head.modules() if isinstance(m, torch_nn.Linear)]
        for cm, tm in zip(c_linears, t_linears):
            tm.weight.copy_(torch.tensor(cm.weight._data.T, dtype=dtype))
            if cm.bias is not None and tm.bias is not None:
                tm.bias.copy_(torch.tensor(cm.bias._data, dtype=dtype))


class GRUAttentionNet(Module):
    """Custom NumPy GRU encoder paired with LearnedAttentionPooling (+ optional final hidden state)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 48,
        out_features: int = 1,
        *,
        num_layers: int = 1,
        aggregation: str = "attn_pool",
        head_hidden_dim: int | None = 32,
        dropout_p: float = 0.0,
        use_layernorm: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        ag = str(aggregation).lower()
        if ag not in ("attn_pool", "last_attn"):
            raise ValueError(f"GRUAttentionNet aggregation must be 'attn_pool' or 'last_attn'; got {aggregation!r}.")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.out_features = int(out_features)
        self.num_layers = int(num_layers)
        self.aggregation = ag
        self.head_hidden_dim = head_hidden_dim
        self.dropout_p = float(dropout_p)
        self.use_layernorm = bool(use_layernorm)
        self.seed = int(seed)

        self.encoder = GRU(
            self.input_size,
            self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout_p,
            seed=self.seed,
        )
        self.attn_pool = LearnedAttentionPooling(self.hidden_size, seed=self.seed + 51)
        agg_dim = self.hidden_size * (2 if ag == "last_attn" else 1)
        self.norm: LayerNorm | None = LayerNorm(agg_dim) if self.use_layernorm else None
        self.agg_dropout: Dropout | None = Dropout(self.dropout_p, seed=self.seed + 71) if self.dropout_p > 0.0 else None
        self.head = _build_custom_head(
            agg_dim, self.head_hidden_dim, self.out_features, dropout_p=self.dropout_p, seed=self.seed + 191
        )

    def encode(self, x: Tensor, *, return_weights: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        seq_out, h_n = self.encoder(x)
        pooled, w = self.attn_pool(seq_out, return_weights=True)
        feat = pooled if self.aggregation == "attn_pool" else concatenate([h_n[-1], pooled], axis=1)
        if self.norm is not None:
            feat = self.norm(feat)
        if self.agg_dropout is not None:
            feat = self.agg_dropout(feat)
        if return_weights:
            return feat, w
        return feat

    def forward(self, x: Tensor, *, return_weights: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        if return_weights:
            feat, w = self.encode(x, return_weights=True)
            return self.head(feat), w
        return self.head(self.encode(x, return_weights=False))


class TorchGRUAttentionNet(torch_nn.Module):
    """Exact PyTorch counterpart to ``GRUAttentionNet``."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 48,
        out_features: int = 1,
        *,
        num_layers: int = 1,
        aggregation: str = "attn_pool",
        head_hidden_dim: int | None = 32,
        dropout_p: float = 0.0,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        ag = str(aggregation).lower()
        if ag not in ("attn_pool", "last_attn"):
            raise ValueError(f"Unsupported aggregation {aggregation!r}.")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.out_features = int(out_features)
        self.num_layers = int(num_layers)
        self.aggregation = ag
        self.use_layernorm = bool(use_layernorm)

        inter_drop = float(dropout_p) if self.num_layers > 1 else 0.0
        self.encoder = torch_nn.GRU(
            self.input_size, self.hidden_size, num_layers=self.num_layers, batch_first=True, dropout=inter_drop
        )
        self.attn_pool_vec = torch_nn.Parameter(torch.randn(self.hidden_size, 1) / math.sqrt(float(self.hidden_size)))
        agg_dim = self.hidden_size * (2 if ag == "last_attn" else 1)
        self.norm: torch_nn.LayerNorm | None = torch_nn.LayerNorm(agg_dim) if self.use_layernorm else None
        self.agg_dropout = torch_nn.Dropout(float(dropout_p)) if float(dropout_p) > 0.0 else None
        head_layers: list[torch_nn.Module] = []
        cur = agg_dim
        if head_hidden_dim is not None:
            head_layers.append(torch_nn.Linear(cur, int(head_hidden_dim)))
            head_layers.append(torch_nn.ReLU())
            if float(dropout_p) > 0.0:
                head_layers.append(torch_nn.Dropout(float(dropout_p)))
            cur = int(head_hidden_dim)
        head_layers.append(torch_nn.Linear(cur, int(out_features)))
        self.head = torch_nn.Sequential(*head_layers)

    def encode(self, x: torch.Tensor, *, return_weights: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        seq_out, h_n = self.encoder(x)
        sc = torch.matmul(seq_out, self.attn_pool_vec) / math.sqrt(float(self.hidden_size))
        w = torch.softmax(sc, dim=1)
        pooled = (seq_out * w).sum(dim=1)
        feat = pooled if self.aggregation == "attn_pool" else torch.cat([h_n[-1], pooled], dim=1)
        if self.norm is not None:
            feat = self.norm(feat)
        if self.agg_dropout is not None:
            feat = self.agg_dropout(feat)
        if return_weights:
            return feat, w.squeeze(-1)
        return feat

    def forward(self, x: torch.Tensor, *, return_weights: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if return_weights:
            feat, w = self.encode(x, return_weights=True)
            return self.head(feat), w
        return self.head(self.encode(x, return_weights=False))


def sync_custom_gru_attn_to_torch(
    custom_net: GRUAttentionNet,
    torch_net: TorchGRUAttentionNet,
    *,
    dtype: torch.dtype = torch.float64,
) -> None:
    """Copy parameters strictly from ``GRUAttentionNet`` into ``TorchGRUAttentionNet``."""
    torch_net.to(dtype=dtype)
    with torch.no_grad():
        for l_idx in range(custom_net.num_layers):
            cell = custom_net.encoder.cells[l_idx]
            getattr(torch_net.encoder, f"weight_ih_l{l_idx}").copy_(torch.tensor(cell.weight_ih._data.T, dtype=dtype))
            getattr(torch_net.encoder, f"weight_hh_l{l_idx}").copy_(torch.tensor(cell.weight_hh._data.T, dtype=dtype))
            if cell.use_bias and cell.bias_ih is not None and cell.bias_hh is not None:
                getattr(torch_net.encoder, f"bias_ih_l{l_idx}").copy_(torch.tensor(cell.bias_ih._data, dtype=dtype))
                getattr(torch_net.encoder, f"bias_hh_l{l_idx}").copy_(torch.tensor(cell.bias_hh._data, dtype=dtype))

        torch_net.attn_pool_vec.copy_(torch.tensor(custom_net.attn_pool.query_vec._data, dtype=dtype))
        if custom_net.norm is not None and torch_net.norm is not None:
            assert custom_net.norm.weight is not None and custom_net.norm.bias is not None
            torch_net.norm.weight.copy_(torch.tensor(custom_net.norm.weight._data, dtype=dtype))
            torch_net.norm.bias.copy_(torch.tensor(custom_net.norm.bias._data, dtype=dtype))
        c_linears = [m for m in custom_net.head.modules() if isinstance(m, Linear)]
        t_linears = [m for m in torch_net.head.modules() if isinstance(m, torch_nn.Linear)]
        for cm, tm in zip(c_linears, t_linears):
            tm.weight.copy_(torch.tensor(cm.weight._data.T, dtype=dtype))
            if cm.bias is not None and tm.bias is not None:
                tm.bias.copy_(torch.tensor(cm.bias._data, dtype=dtype))


class _SequenceEstimatorBase:
    model_kind: str = "transformer"

    def __init__(
        self,
        *,
        d_model: int = 32,
        num_heads: int = 4,
        num_layers: int = 1,
        d_ff: int = 64,
        hidden_size: int = 48,
        positional_encoding: str = "sinusoidal",
        forecast_relative: bool = True,
        max_len: int = 256,
        aggregation: str = "last_mean",
        head_hidden_dim: int | None = 32,
        dropout_p: float = 0.0,
        norm_first: bool = True,
        use_causal_mask: bool = False,
        l2_lambda: float = 0.0,
        loss_type: str = "half_mse",
        optimizer: Optimizer | None = None,
        batch_size: int | None = 64,
        max_epochs: int = 15,
        patience: int | None = 4,
        min_delta: float = 1e-4,
        seed: int = 42,
        scale_target: bool = True,
        residual_mode: bool = False,
        max_grad_norm: float | None = 2.0,
        scheduler_config: dict[str, Any] | None = None,
    ) -> None:
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.d_ff = int(d_ff)
        self.hidden_size = int(hidden_size)
        self.positional_encoding = str(positional_encoding)
        self.forecast_relative = bool(forecast_relative)
        self.max_len = int(max_len)
        self.aggregation = str(aggregation)
        self.head_hidden_dim = head_hidden_dim
        self.dropout_p = float(dropout_p)
        self.norm_first = bool(norm_first)
        self.use_causal_mask = bool(use_causal_mask)
        self.l2_lambda = float(l2_lambda)
        self.loss_type = str(loss_type)
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=0.002)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.patience = patience
        self.min_delta = float(min_delta)
        self.seed = int(seed)
        self.scale_target = bool(scale_target)
        self.residual_mode = bool(residual_mode)
        self.max_grad_norm = max_grad_norm
        self.scheduler_config = dict(scheduler_config) if scheduler_config is not None else None

        self.network_: Module | None = None
        self.target_scaler_: TargetScaler = TargetScaler()
        self.input_size_: int | None = None
        self.feature_names_: tuple[str, ...] = ()
        self.fit_summary_: dict[str, Any] = {}

    def _build_network(self, input_size: int) -> Module:
        if self.model_kind == "gru_attention":
            return GRUAttentionNet(
                input_size=input_size,
                hidden_size=self.hidden_size,
                out_features=1,
                num_layers=self.num_layers,
                aggregation=self.aggregation,
                head_hidden_dim=self.head_hidden_dim,
                dropout_p=self.dropout_p,
                use_layernorm=True,
                seed=self.seed,
            )
        return TemporalTransformerNet(
            input_size=input_size,
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            d_ff=self.d_ff,
            positional_encoding=self.positional_encoding,
            forecast_relative=self.forecast_relative,
            max_len=self.max_len,
            aggregation=self.aggregation,
            head_hidden_dim=self.head_hidden_dim,
            out_features=1,
            dropout_p=self.dropout_p,
            norm_first=self.norm_first,
            use_causal_mask=self.use_causal_mask,
            seed=self.seed,
        )


class _SequenceRegressor(_SequenceEstimatorBase):
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
        baseline_train: np.ndarray | None = None,
        baseline_dev: np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> Any:
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr_arr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        if X_tr.ndim != 3 or len(y_tr_arr) != X_tr.shape[0]:
            raise ValueError("X_train must be 3D (B, L, F) matching y_train sample count.")
        self.input_size_ = int(X_tr.shape[2])
        self.feature_names_ = tuple(feature_names) if feature_names is not None else tuple(f"f{i}" for i in range(self.input_size_))
        self.network_ = self._build_network(self.input_size_)

        if self.residual_mode:
            if baseline_train is None:
                raise ValueError("residual_mode=True requires baseline_train.")
            y_target = y_tr_arr - np.asarray(baseline_train, dtype=np.float64).reshape(-1)
        else:
            y_target = y_tr_arr

        if self.scale_target:
            self.target_scaler_.fit(y_target)
            y_scaled = self.target_scaler_.transform(y_target)
        else:
            self.target_scaler_ = TargetScaler(mean_=0.0, scale_=1.0, fitted_=True)
            y_scaled = y_target

        base_fn = half_mse_loss if self.loss_type == "half_mse" else mse_loss

        def _loss(preds: Tensor, targets: np.ndarray) -> Tensor:
            total = base_fn(preds.reshape(-1), targets)
            if self.l2_lambda > 0.0 and self.network_ is not None:
                weights = [p for p in self.network_.parameters() if p.ndim >= 2]
                if weights:
                    total = total + l2_regularization(weights, self.l2_lambda)
            return total

        X_dv_arr = None
        y_dv_scaled = None
        eval_metric_fn = None
        if X_dev is not None and y_dev is not None:
            X_dv_arr = np.asarray(X_dev, dtype=np.float64)
            y_dv_raw = np.asarray(y_dev, dtype=np.float64).reshape(-1)
            b_dv = np.asarray(baseline_dev, dtype=np.float64).reshape(-1) if (self.residual_mode and baseline_dev is not None) else None
            y_dv_tgt = (y_dv_raw - b_dv) if b_dv is not None else y_dv_raw
            y_dv_scaled = self.target_scaler_.transform(y_dv_tgt)

            def _metric(_ys: np.ndarray, preds_dv: np.ndarray) -> float:
                raw_out = self.target_scaler_.inverse_transform(preds_dv.reshape(-1))
                pred_c = raw_out + b_dv if b_dv is not None else raw_out
                return float(root_mean_squared_error(y_dv_raw, pred_c))

            eval_metric_fn = _metric

        sched = make_scheduler(self.optimizer, self.scheduler_config) if self.scheduler_config is not None else None
        trainer = Trainer(
            self.network_,
            self.optimizer,
            _loss,
            scheduler=sched,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            patience=self.patience,
            min_delta=self.min_delta,
            monitor_mode="min",
            max_grad_norm=self.max_grad_norm,
            seed=self.seed,
        )
        self.fit_summary_ = trainer.fit(X_tr, y_scaled, X_dev=X_dv_arr, y_dev=y_dv_scaled, eval_metric_fn=eval_metric_fn)
        return self

    def predict(self, X: np.ndarray, *, baseline: np.ndarray | None = None, batch_size: int = 256) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("Model must be fitted or loaded before calling predict().")
        preds_s = predict_batched(self.network_, np.asarray(X, dtype=np.float64), batch_size=batch_size).reshape(-1)
        out = self.target_scaler_.inverse_transform(preds_s)
        if self.residual_mode:
            if baseline is None:
                raise ValueError("residual_mode=True requires baseline at prediction time.")
            out = out + np.asarray(baseline, dtype=np.float64).reshape(-1)
        return out

    def save_checkpoint(self, base_path: Path | str, *, git_commit: str | None = None, dataset_identity: dict[str, Any] | None = None) -> tuple[Path, Path]:
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before saving checkpoint.")
        arch = {
            "estimator_class": type(self).__name__,
            "model_kind": self.model_kind,
            "input_size": int(self.input_size_ or 0),
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "d_ff": self.d_ff,
            "hidden_size": self.hidden_size,
            "positional_encoding": self.positional_encoding,
            "forecast_relative": self.forecast_relative,
            "max_len": self.max_len,
            "aggregation": self.aggregation,
            "head_hidden_dim": self.head_hidden_dim,
            "dropout_p": self.dropout_p,
            "norm_first": self.norm_first,
            "use_causal_mask": self.use_causal_mask,
            "residual_mode": self.residual_mode,
        }
        return save_inference_checkpoint(
            base_path,
            model=self.network_,
            architecture=arch,
            feature_ordering=self.feature_names_,
            target_scaler_state=self.target_scaler_.to_state(),
            seed=self.seed,
            git_commit=git_commit,
            dataset_identity=dataset_identity,
        )

    @classmethod
    def load_checkpoint(cls, base_path: Path | str) -> tuple[Any, dict[str, Any]]:
        loaded = load_inference_checkpoint(base_path)
        meta = loaded["metadata"]
        arch = meta["architecture"]
        obj = cls(
            d_model=int(arch["d_model"]),
            num_heads=int(arch["num_heads"]),
            num_layers=int(arch["num_layers"]),
            d_ff=int(arch["d_ff"]),
            hidden_size=int(arch["hidden_size"]),
            positional_encoding=str(arch["positional_encoding"]),
            forecast_relative=bool(arch["forecast_relative"]),
            max_len=int(arch["max_len"]),
            aggregation=str(arch["aggregation"]),
            head_hidden_dim=arch["head_hidden_dim"],
            dropout_p=float(arch["dropout_p"]),
            norm_first=bool(arch["norm_first"]),
            use_causal_mask=bool(arch["use_causal_mask"]),
            residual_mode=bool(arch.get("residual_mode", False)),
            seed=int(meta.get("seed") or 42),
        )
        obj.input_size_ = int(arch["input_size"])
        obj.feature_names_ = tuple(meta["feature_ordering"])
        obj.network_ = obj._build_network(obj.input_size_)
        obj.network_.load_state_dict(loaded["state_dict"], strict=True)
        if meta.get("target_scaler_state"):
            obj.target_scaler_ = TargetScaler.from_state(meta["target_scaler_state"])
        obj.network_.eval()
        return obj, meta


class _SequenceClassifier(_SequenceEstimatorBase):
    def __init__(self, *, class_weight: str | None = None, pos_weight: float | None = None, threshold: float = 0.5, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.class_weight = class_weight
        self.pos_weight = pos_weight
        self.threshold = float(threshold)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> Any:
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr_arr = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if X_tr.ndim != 3 or len(y_tr_arr) != X_tr.shape[0]:
            raise ValueError("X_train must be 3D (B, L, F) matching y_train.")
        self.input_size_ = int(X_tr.shape[2])
        self.feature_names_ = tuple(feature_names) if feature_names is not None else tuple(f"f{i}" for i in range(self.input_size_))
        self.network_ = self._build_network(self.input_size_)

        if self.pos_weight is not None:
            w_arr = np.where(y_tr_arr == 1, float(self.pos_weight), 1.0)
        elif self.class_weight is not None:
            w_arr = compute_sample_weights(y_tr_arr, self.class_weight)
        else:
            w_arr = np.ones(len(y_tr_arr), dtype=np.float64)

        def _loss(logits: Tensor, targets: np.ndarray, *, sample_weights: np.ndarray | None = None) -> Tensor:
            total = binary_cross_entropy_with_logits(logits.reshape(-1), targets, sample_weights=sample_weights)
            if self.l2_lambda > 0.0 and self.network_ is not None:
                ws = [p for p in self.network_.parameters() if p.ndim >= 2]
                if ws:
                    total = total + l2_regularization(ws, self.l2_lambda)
            return total

        X_dv_arr = None
        y_dv_arr = None
        sw_dv = None
        eval_metric_fn = None
        if X_dev is not None and y_dev is not None:
            X_dv_arr = np.asarray(X_dev, dtype=np.float64)
            y_dv_arr = np.asarray(y_dev, dtype=np.int64).reshape(-1)
            if self.pos_weight is not None:
                sw_dv = np.where(y_dv_arr == 1, float(self.pos_weight), 1.0)
            elif self.class_weight is not None:
                sw_dv = compute_sample_weights(y_dv_arr, self.class_weight)
            eval_metric_fn = lambda _ys, lg: float(average_precision_score(y_dv_arr, stable_sigmoid(lg.reshape(-1))))

        sched = make_scheduler(self.optimizer, self.scheduler_config) if self.scheduler_config is not None else None
        trainer = Trainer(
            self.network_,
            self.optimizer,
            _loss,
            scheduler=sched,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            patience=self.patience,
            min_delta=self.min_delta,
            monitor_mode="max",
            max_grad_norm=self.max_grad_norm,
            seed=self.seed,
        )
        self.fit_summary_ = trainer.fit(
            X_tr,
            y_tr_arr.astype(np.float64),
            X_dev=X_dv_arr,
            y_dev=y_dv_arr.astype(np.float64) if y_dv_arr is not None else None,
            sample_weights=w_arr,
            dev_sample_weights=sw_dv,
            eval_metric_fn=eval_metric_fn,
        )
        return self

    def decision_function(self, X: np.ndarray, *, batch_size: int = 256) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before calling decision_function().")
        return predict_batched(self.network_, np.asarray(X, dtype=np.float64), batch_size=batch_size).reshape(-1)

    def predict_proba(self, X: np.ndarray, *, batch_size: int = 256) -> np.ndarray:
        return stable_sigmoid(self.decision_function(X, batch_size=batch_size))

    def predict(self, X: np.ndarray, *, batch_size: int = 256) -> np.ndarray:
        return (self.predict_proba(X, batch_size=batch_size) >= self.threshold).astype(np.int64)


class TransformerRegressor(_SequenceRegressor):
    model_kind = "transformer"


class TransformerClassifier(_SequenceClassifier):
    model_kind = "transformer"


class GRUAttentionRegressor(_SequenceRegressor):
    model_kind = "gru_attention"

    def __init__(self, *, aggregation: str = "attn_pool", **kwargs: Any) -> None:
        super().__init__(aggregation=aggregation, **kwargs)


class GRUAttentionClassifier(_SequenceClassifier):
    model_kind = "gru_attention"

    def __init__(self, *, aggregation: str = "attn_pool", **kwargs: Any) -> None:
        super().__init__(aggregation=aggregation, **kwargs)
