"""Reusable Spatiotemporal Deep Learning models (`CNN-GRU`, `CNN-LSTM`, `CNN-Transformer`,
`ConvLSTM`, `FactorizedSpatiotemporalAttention`, matched baselines) and PyTorch counterparts."""

from __future__ import annotations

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
    reshape,
)
from earthcast.classification_metrics import average_precision_score
from earthcast.metrics import root_mean_squared_error
from earthcast.models.logistic_regression import compute_sample_weights, stable_sigmoid
from earthcast.models.mlp import TargetScaler
from earthcast.models.recurrent import (
    RecurrentEncoderNet,
    TorchRecurrentNet,
    sync_custom_recurrent_to_torch,
)
from earthcast.models.transformer import (
    GRUAttentionNet,
    TemporalTransformerNet,
    TorchGRUAttentionNet,
    TorchTemporalTransformerNet,
    sync_custom_gru_attn_to_torch,
    sync_custom_transformer_to_torch,
)
from earthcast.nn import (
    ConvLSTM,
    LayerNorm,
    Linear,
    Module,
    SharedSpatialEncoder,
    SpatialAggregator,
    TorchConvLSTM,
    TorchSharedSpatialEncoder,
    Trainer,
    TransformerEncoder,
    load_inference_checkpoint,
    make_scheduler,
    save_inference_checkpoint,
    sync_custom_convlstm_to_torch,
    sync_custom_spatial_encoder_to_torch,
)
from earthcast.nn.parameter import Parameter
from earthcast.optimization import Adam, Optimizer


def _append_calendar_to_seq_custom(seq: Tensor, x_cal: Tensor | None) -> Tensor:
    if x_cal is None:
        return seq
    xc = ensure_tensor(x_cal)
    if xc.ndim != 2 or xc.shape[0] != seq.shape[0]:
        raise ValueError(f"Expected calendar tensor shape ({seq.shape[0]}, D_cal); got {xc.shape}.")
    t_len = seq.shape[1]
    # Broadcast static calendar (B, D_cal) -> (B, T, D_cal) along temporal axis
    zero_pad = Tensor(np.zeros((seq.shape[0], t_len, xc.shape[1]), dtype=np.float64), requires_grad=False)
    cal_broad = zero_pad + xc.reshape((seq.shape[0], 1, xc.shape[1]))
    return concatenate([seq, cal_broad], axis=2)


def _append_calendar_to_seq_torch(seq: torch.Tensor, x_cal: torch.Tensor | None) -> torch.Tensor:
    if x_cal is None:
        return seq
    cal_broad = x_cal.unsqueeze(1).expand(seq.shape[0], seq.shape[1], x_cal.shape[1])
    return torch.cat([seq, cal_broad], dim=2)


# ---------------------------------------------------------------------------
# 1. Spatiotemporal CNN-GRU / CNN-LSTM / CNN-GRU+Attn
# ---------------------------------------------------------------------------


class SpatiotemporalCNNRecurrentNet(Module):
    """Shared 2D spatial encoder followed by temporal GRU/LSTM (or GRU+Attention)."""

    def __init__(
        self,
        in_channels: int,
        *,
        spatial_hidden: tuple[int, int] = (16, 32),
        embed_dim: int = 32,
        norm_type: str = "groupnorm",
        spatial_agg: str = "center_gap",
        use_spatial_residual: bool = False,
        cell_type: str = "gru",
        hidden_size: int = 32,
        num_layers: int = 1,
        aggregation: str = "last_mean",
        head_hidden_dim: int | None = 32,
        out_features: int = 1,
        cal_dim: int = 0,
        dropout_p: float = 0.05,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.cal_dim = int(cal_dim)
        self.cell_type = str(cell_type).lower()
        self.aggregation = str(aggregation).lower()

        self.spatial = SharedSpatialEncoder(
            self.in_channels,
            hidden_channels=spatial_hidden,
            embed_dim=self.embed_dim,
            norm_type=norm_type,
            spatial_agg=spatial_agg,
            use_residual=use_spatial_residual,
            seed=seed,
        )
        t_in = self.embed_dim + self.cal_dim
        if self.cell_type == "gru_attention" or self.aggregation == "attn_pool":
            self.temporal: Module = GRUAttentionNet(
                t_in,
                hidden_size=int(hidden_size),
                out_features=int(out_features),
                head_hidden_dim=head_hidden_dim,
                dropout_p=float(dropout_p),
                seed=int(seed) + 101,
            )
            self.temporal_out_dim = int(hidden_size)
        else:
            self.temporal = RecurrentEncoderNet(
                t_in,
                hidden_size=int(hidden_size),
                out_features=int(out_features),
                cell_type=self.cell_type,
                num_layers=int(num_layers),
                aggregation=self.aggregation,
                head_hidden_dim=head_hidden_dim,
                dropout_p=float(dropout_p),
                use_layernorm=True,
                seed=int(seed) + 101,
            )
            self.temporal_out_dim = int(hidden_size) * (2 if self.aggregation == "last_mean" else 1)

    def encode(self, x_seq: Tensor, x_cal: Tensor | None = None) -> Tensor:
        emb_seq = _append_calendar_to_seq_custom(self.spatial(x_seq), x_cal)
        return self.temporal.encode(emb_seq)

    def forward(self, x_seq: Tensor, x_cal: Tensor | None = None) -> Tensor:
        emb_seq = _append_calendar_to_seq_custom(self.spatial(x_seq), x_cal)
        return self.temporal(emb_seq)


class TorchSpatiotemporalCNNRecurrentNet(torch_nn.Module):
    """Exact PyTorch counterpart to `SpatiotemporalCNNRecurrentNet`."""

    def __init__(
        self,
        in_channels: int,
        *,
        spatial_hidden: tuple[int, int] = (16, 32),
        embed_dim: int = 32,
        norm_type: str = "groupnorm",
        spatial_agg: str = "center_gap",
        use_spatial_residual: bool = False,
        cell_type: str = "gru",
        hidden_size: int = 32,
        num_layers: int = 1,
        aggregation: str = "last_mean",
        head_hidden_dim: int | None = 32,
        out_features: int = 1,
        cal_dim: int = 0,
        dropout_p: float = 0.05,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.cal_dim = int(cal_dim)
        self.cell_type = str(cell_type).lower()
        self.aggregation = str(aggregation).lower()

        self.spatial = TorchSharedSpatialEncoder(
            self.in_channels,
            hidden_channels=spatial_hidden,
            embed_dim=self.embed_dim,
            norm_type=norm_type,
            spatial_agg=spatial_agg,
            use_residual=use_spatial_residual,
        )
        t_in = self.embed_dim + self.cal_dim
        if self.cell_type == "gru_attention" or self.aggregation == "attn_pool":
            self.temporal: torch_nn.Module = TorchGRUAttentionNet(
                t_in,
                hidden_size=int(hidden_size),
                out_features=int(out_features),
                head_hidden_dim=head_hidden_dim,
                dropout_p=float(dropout_p),
            )
            self.temporal_out_dim = int(hidden_size)
        else:
            self.temporal = TorchRecurrentNet(
                t_in,
                hidden_size=int(hidden_size),
                out_features=int(out_features),
                cell_type=self.cell_type,
                num_layers=int(num_layers),
                aggregation=self.aggregation,
                head_hidden_dim=head_hidden_dim,
                dropout_p=float(dropout_p),
                use_layernorm=True,
            )
            self.temporal_out_dim = int(hidden_size) * (2 if self.aggregation == "last_mean" else 1)

    def encode(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        emb_seq = _append_calendar_to_seq_torch(self.spatial(x_seq), x_cal)
        return self.temporal.encode(emb_seq)

    def forward(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        emb_seq = _append_calendar_to_seq_torch(self.spatial(x_seq), x_cal)
        return self.temporal(emb_seq)


def sync_custom_cnn_recurrent_to_torch(
    custom: SpatiotemporalCNNRecurrentNet,
    pt: TorchSpatiotemporalCNNRecurrentNet,
    *,
    dtype: torch.dtype = torch.float64,
) -> None:
    pt.to(dtype=dtype)
    sync_custom_spatial_encoder_to_torch(custom.spatial, pt.spatial)
    if isinstance(custom.temporal, GRUAttentionNet) and isinstance(pt.temporal, TorchGRUAttentionNet):
        sync_custom_gru_attn_to_torch(custom.temporal, pt.temporal, dtype=dtype)
    else:
        assert isinstance(custom.temporal, RecurrentEncoderNet) and isinstance(pt.temporal, TorchRecurrentNet)
        sync_custom_recurrent_to_torch(custom.temporal, pt.temporal, dtype=dtype)


class SpatiotemporalCNNGRU(SpatiotemporalCNNRecurrentNet):
    def __init__(self, in_channels: int, **kwargs: Any) -> None:
        kwargs.setdefault("cell_type", "gru")
        super().__init__(in_channels, **kwargs)


class SpatiotemporalCNNLSTM(SpatiotemporalCNNRecurrentNet):
    def __init__(self, in_channels: int, **kwargs: Any) -> None:
        kwargs.setdefault("cell_type", "lstm")
        super().__init__(in_channels, **kwargs)


class TorchSpatiotemporalCNNGRU(TorchSpatiotemporalCNNRecurrentNet):
    def __init__(self, in_channels: int, **kwargs: Any) -> None:
        kwargs.setdefault("cell_type", "gru")
        super().__init__(in_channels, **kwargs)


class TorchSpatiotemporalCNNLSTM(TorchSpatiotemporalCNNRecurrentNet):
    def __init__(self, in_channels: int, **kwargs: Any) -> None:
        kwargs.setdefault("cell_type", "lstm")
        super().__init__(in_channels, **kwargs)


# ---------------------------------------------------------------------------
# 2. Spatiotemporal CNN-Transformer
# ---------------------------------------------------------------------------


class SpatiotemporalCNNTransformerNet(Module):
    """Shared 2D spatial encoder followed by a Temporal Transformer encoder."""

    def __init__(
        self,
        in_channels: int,
        *,
        spatial_hidden: tuple[int, int] = (16, 32),
        embed_dim: int = 32,
        norm_type: str = "groupnorm",
        spatial_agg: str = "center_gap",
        use_spatial_residual: bool = False,
        num_heads: int = 4,
        num_layers: int = 1,
        d_ff: int = 64,
        positional_encoding: str = "sinusoidal",
        forecast_relative: bool = True,
        max_len: int = 128,
        aggregation: str = "last_mean",
        head_hidden_dim: int | None = 32,
        out_features: int = 1,
        cal_dim: int = 0,
        dropout_p: float = 0.05,
        norm_first: bool = True,
        use_causal_mask: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.cal_dim = int(cal_dim)
        self.aggregation = str(aggregation).lower()

        self.spatial = SharedSpatialEncoder(
            self.in_channels,
            hidden_channels=spatial_hidden,
            embed_dim=self.embed_dim,
            norm_type=norm_type,
            spatial_agg=spatial_agg,
            use_residual=use_spatial_residual,
            seed=seed,
        )
        self.temporal = TemporalTransformerNet(
            self.embed_dim + self.cal_dim,
            d_model=self.embed_dim,
            num_heads=int(num_heads),
            num_layers=int(num_layers),
            d_ff=int(d_ff),
            positional_encoding=positional_encoding,
            forecast_relative=forecast_relative,
            max_len=int(max_len),
            aggregation=self.aggregation,
            head_hidden_dim=head_hidden_dim,
            out_features=int(out_features),
            dropout_p=float(dropout_p),
            norm_first=norm_first,
            use_causal_mask=use_causal_mask,
            seed=int(seed) + 101,
        )
        self.temporal_out_dim = self.embed_dim * (2 if self.aggregation == "last_mean" else 1)

    def encode(self, x_seq: Tensor, x_cal: Tensor | None = None) -> Tensor:
        emb_seq = _append_calendar_to_seq_custom(self.spatial(x_seq), x_cal)
        return self.temporal.encode(emb_seq)

    def forward(self, x_seq: Tensor, x_cal: Tensor | None = None) -> Tensor:
        emb_seq = _append_calendar_to_seq_custom(self.spatial(x_seq), x_cal)
        return self.temporal(emb_seq)


class TorchSpatiotemporalCNNTransformerNet(torch_nn.Module):
    """Exact PyTorch counterpart to `SpatiotemporalCNNTransformerNet`."""

    def __init__(
        self,
        in_channels: int,
        *,
        spatial_hidden: tuple[int, int] = (16, 32),
        embed_dim: int = 32,
        norm_type: str = "groupnorm",
        spatial_agg: str = "center_gap",
        use_spatial_residual: bool = False,
        num_heads: int = 4,
        num_layers: int = 1,
        d_ff: int = 64,
        positional_encoding: str = "sinusoidal",
        forecast_relative: bool = True,
        max_len: int = 128,
        aggregation: str = "last_mean",
        head_hidden_dim: int | None = 32,
        out_features: int = 1,
        cal_dim: int = 0,
        dropout_p: float = 0.05,
        norm_first: bool = True,
        use_causal_mask: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.cal_dim = int(cal_dim)
        self.aggregation = str(aggregation).lower()

        self.spatial = TorchSharedSpatialEncoder(
            self.in_channels,
            hidden_channels=spatial_hidden,
            embed_dim=self.embed_dim,
            norm_type=norm_type,
            spatial_agg=spatial_agg,
            use_residual=use_spatial_residual,
        )
        self.temporal = TorchTemporalTransformerNet(
            self.embed_dim + self.cal_dim,
            d_model=self.embed_dim,
            num_heads=int(num_heads),
            num_layers=int(num_layers),
            d_ff=int(d_ff),
            positional_encoding=positional_encoding,
            forecast_relative=forecast_relative,
            max_len=int(max_len),
            aggregation=self.aggregation,
            head_hidden_dim=head_hidden_dim,
            out_features=int(out_features),
            dropout_p=float(dropout_p),
            norm_first=norm_first,
            use_causal_mask=use_causal_mask,
        )
        self.temporal_out_dim = self.embed_dim * (2 if self.aggregation == "last_mean" else 1)

    def encode(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        emb_seq = _append_calendar_to_seq_torch(self.spatial(x_seq), x_cal)
        return self.temporal.encode(emb_seq)

    def forward(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        emb_seq = _append_calendar_to_seq_torch(self.spatial(x_seq), x_cal)
        return self.temporal(emb_seq)


def sync_custom_cnn_transformer_to_torch(
    custom: SpatiotemporalCNNTransformerNet,
    pt: TorchSpatiotemporalCNNTransformerNet,
    *,
    dtype: torch.dtype = torch.float64,
) -> None:
    pt.to(dtype=dtype)
    sync_custom_spatial_encoder_to_torch(custom.spatial, pt.spatial)
    sync_custom_transformer_to_torch(custom.temporal, pt.temporal, dtype=dtype)


SpatiotemporalCNNTransformer = SpatiotemporalCNNTransformerNet
TorchSpatiotemporalCNNTransformer = TorchSpatiotemporalCNNTransformerNet


# ---------------------------------------------------------------------------
# 3. ConvLSTM Forecast Net
# ---------------------------------------------------------------------------


class ConvLSTMForecastNet(Module):
    """Spatiotemporal ConvLSTM ending with spatial center+global readout."""

    def __init__(
        self,
        in_channels: int,
        *,
        hidden_channels: int = 8,
        kernel_size: int = 3,
        out_features: int = 1,
        spatial_agg: str = "center_gap",
        truncated_bptt_steps: int | None = None,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.spatial_agg = str(spatial_agg).lower()
        self.convlstm = ConvLSTM(
            self.in_channels,
            self.hidden_channels,
            kernel_size=kernel_size,
            truncated_bptt_steps=truncated_bptt_steps,
            return_sequences=False,
            seed=seed,
        )
        self.agg = SpatialAggregator(mode=self.spatial_agg)
        head_in = self.hidden_channels * 2 if self.spatial_agg == "center_gap" else self.hidden_channels
        self.head = Linear(head_in, int(out_features), init_method="xavier_uniform", seed=int(seed) + 37)

    def encode(self, x_seq: Tensor) -> Tensor:
        _, (h_n, _) = self.convlstm(x_seq)
        return self.agg(h_n)

    def forward(self, x_seq: Tensor) -> Tensor:
        return self.head(self.encode(x_seq))


class TorchConvLSTMForecastNet(torch_nn.Module):
    """PyTorch reference counterpart to `ConvLSTMForecastNet` built using `torch.nn.Conv2d`."""

    def __init__(
        self,
        in_channels: int,
        *,
        hidden_channels: int = 8,
        kernel_size: int = 3,
        out_features: int = 1,
        spatial_agg: str = "center_gap",
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.hidden_channels = int(hidden_channels)
        self.spatial_agg = str(spatial_agg).lower()
        self.convlstm = TorchConvLSTM(
            self.in_channels,
            self.hidden_channels,
            kernel_size=kernel_size,
            return_sequences=False,
        )
        head_in = self.hidden_channels * 2 if self.spatial_agg == "center_gap" else self.hidden_channels
        self.head = torch_nn.Linear(head_in, int(out_features))

    def encode(self, x_seq: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.convlstm(x_seq)
        if self.spatial_agg == "gap":
            return h_n.mean(dim=(2, 3))
        cy, cx = h_n.shape[2] // 2, h_n.shape[3] // 2
        ctr = h_n[:, :, cy, cx]
        if self.spatial_agg == "center":
            return ctr
        return torch.cat([ctr, h_n.mean(dim=(2, 3))], dim=1)

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x_seq))


def sync_custom_convlstm_forecast_to_torch(
    custom: ConvLSTMForecastNet,
    pt: TorchConvLSTMForecastNet,
    *,
    dtype: torch.dtype = torch.float64,
) -> None:
    pt.to(dtype=dtype)
    sync_custom_convlstm_to_torch(custom.convlstm, pt.convlstm)
    with torch.no_grad():
        pt.head.weight.copy_(torch.tensor(custom.head.weight._data.T, dtype=dtype))
        if pt.head.bias is not None and custom.head.bias is not None:
            pt.head.bias.copy_(torch.tensor(custom.head.bias._data, dtype=dtype))


# ---------------------------------------------------------------------------
# 4. Factorized Spatiotemporal Attention
# ---------------------------------------------------------------------------


class FactorizedSpatiotemporalAttentionNet(Module):
    """Custom factorized Space-then-Time Transformer avoiding dense `O((T*H*W)^2)` attention.

    Factorization:
      1. Project grid cells `(B, T, C, H, W)` -> `(B*T, H*W, E)` and add learned 2D spatial pos embedding.
      2. Apply Spatial TransformerEncoder independently per timestep (`H*W` tokens per frame).
      3. Pool spatial tokens via center + grid mean -> project `(2*E -> E)` -> `(B, T, E)`.
      4. Optionally append calendar features and apply TemporalTransformerNet (`T` tokens).
    """

    def __init__(
        self,
        in_channels: int,
        *,
        grid_height: int = 9,
        grid_width: int = 9,
        embed_dim: int = 32,
        num_heads: int = 4,
        spatial_layers: int = 1,
        temporal_layers: int = 1,
        d_ff: int = 64,
        dropout_p: float = 0.05,
        cal_dim: int = 0,
        out_features: int = 1,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.grid_height = int(grid_height)
        self.grid_width = int(grid_width)
        self.n_cells = self.grid_height * self.grid_width
        self.embed_dim = int(embed_dim)
        self.cal_dim = int(cal_dim)

        rng = np.random.default_rng(int(seed))
        self.cell_proj = Linear(self.in_channels, self.embed_dim, init_method="xavier_uniform", seed=seed)
        self.spatial_pos = Parameter(
            rng.normal(0.0, 0.02, size=(1, self.n_cells, self.embed_dim)),
            requires_grad=True,
            label="factorized.spatial_pos",
        )
        self.spatial_encoder = TransformerEncoder(
            num_layers=int(spatial_layers),
            d_model=self.embed_dim,
            num_heads=int(num_heads),
            d_ff=int(d_ff),
            dropout=float(dropout_p),
            norm_first=True,
            final_norm=True,
            seed=int(seed) + 17,
        )
        self.spatial_readout = Linear(2 * self.embed_dim, self.embed_dim, init_method="xavier_uniform", seed=int(seed) + 41)
        self.temporal = TemporalTransformerNet(
            self.embed_dim + self.cal_dim,
            d_model=self.embed_dim,
            num_heads=int(num_heads),
            num_layers=int(temporal_layers),
            d_ff=int(d_ff),
            positional_encoding="sinusoidal",
            forecast_relative=True,
            aggregation="last_mean",
            head_hidden_dim=32,
            out_features=int(out_features),
            dropout_p=float(dropout_p),
            norm_first=True,
            use_causal_mask=False,
            seed=int(seed) + 73,
        )
        self.temporal_out_dim = 2 * self.embed_dim

    def _encode_spatial_sequence(self, x_seq: Tensor, x_cal: Tensor | None = None) -> Tensor:
        xt = ensure_tensor(x_seq)
        b, t, c, h, w = xt.shape
        if c != self.in_channels or h != self.grid_height or w != self.grid_width:
            raise ValueError(
                f"Expected (B, T, {self.in_channels}, {self.grid_height}, {self.grid_width}); got {xt.shape}."
            )
        # (B, T, C, H, W) -> (B*T, H*W, C)
        x_cells = xt.transpose((0, 1, 3, 4, 2)).reshape((b * t, h * w, c))
        tok = self.cell_proj(x_cells) + self.spatial_pos
        s_out = self.spatial_encoder(tok, return_weights=False)
        ctr_idx = (h // 2) * w + (w // 2)
        ctr = s_out[:, ctr_idx, :]
        s_mean = s_out.mean(axis=1)
        frame_emb = self.spatial_readout(concatenate([ctr, s_mean], axis=1)).reshape((b, t, self.embed_dim))
        return _append_calendar_to_seq_custom(frame_emb, x_cal)

    def encode(self, x_seq: Tensor, x_cal: Tensor | None = None) -> Tensor:
        return self.temporal.encode(self._encode_spatial_sequence(x_seq, x_cal))

    def forward(self, x_seq: Tensor, x_cal: Tensor | None = None) -> Tensor:
        return self.temporal(self._encode_spatial_sequence(x_seq, x_cal))


class TorchFactorizedSpatiotemporalAttentionNet(torch_nn.Module):
    """Exact PyTorch counterpart to `FactorizedSpatiotemporalAttentionNet`."""

    def __init__(
        self,
        in_channels: int,
        *,
        grid_height: int = 9,
        grid_width: int = 9,
        embed_dim: int = 32,
        num_heads: int = 4,
        spatial_layers: int = 1,
        temporal_layers: int = 1,
        d_ff: int = 64,
        dropout_p: float = 0.05,
        cal_dim: int = 0,
        out_features: int = 1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.grid_height = int(grid_height)
        self.grid_width = int(grid_width)
        self.n_cells = self.grid_height * self.grid_width
        self.embed_dim = int(embed_dim)
        self.cal_dim = int(cal_dim)

        self.cell_proj = torch_nn.Linear(self.in_channels, self.embed_dim)
        self.spatial_pos = torch_nn.Parameter(torch.randn(1, self.n_cells, self.embed_dim) * 0.02)
        from earthcast.models.transformer import _TorchEncoderBlock

        self.spatial_layers = torch_nn.ModuleList(
            [_TorchEncoderBlock(self.embed_dim, int(num_heads), int(d_ff), float(dropout_p), True) for _ in range(int(spatial_layers))]
        )
        self.spatial_norm = torch_nn.LayerNorm(self.embed_dim, eps=1e-5)
        self.spatial_readout = torch_nn.Linear(2 * self.embed_dim, self.embed_dim)
        self.temporal = TorchTemporalTransformerNet(
            self.embed_dim + self.cal_dim,
            d_model=self.embed_dim,
            num_heads=int(num_heads),
            num_layers=int(temporal_layers),
            d_ff=int(d_ff),
            positional_encoding="sinusoidal",
            forecast_relative=True,
            aggregation="last_mean",
            head_hidden_dim=32,
            out_features=int(out_features),
            dropout_p=float(dropout_p),
            norm_first=True,
            use_causal_mask=False,
        )
        self.temporal_out_dim = 2 * self.embed_dim

    def _encode_spatial_sequence(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        b, t, c, h, w = x_seq.shape
        x_cells = x_seq.permute(0, 1, 3, 4, 2).reshape(b * t, h * w, c)
        z = self.cell_proj(x_cells) + self.spatial_pos
        for lyr in self.spatial_layers:
            z, _ = lyr(z)
        z = self.spatial_norm(z)
        ctr_idx = (h // 2) * w + (w // 2)
        ctr = z[:, ctr_idx, :]
        s_mean = z.mean(dim=1)
        frame_emb = self.spatial_readout(torch.cat([ctr, s_mean], dim=1)).reshape(b, t, self.embed_dim)
        return _append_calendar_to_seq_torch(frame_emb, x_cal)

    def encode(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        return self.temporal.encode(self._encode_spatial_sequence(x_seq, x_cal))

    def forward(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        return self.temporal(self._encode_spatial_sequence(x_seq, x_cal))


def sync_custom_factorized_to_torch(
    custom: FactorizedSpatiotemporalAttentionNet,
    pt: TorchFactorizedSpatiotemporalAttentionNet,
    *,
    dtype: torch.dtype = torch.float64,
) -> None:
    pt.to(dtype=dtype)
    with torch.no_grad():
        pt.cell_proj.weight.copy_(torch.tensor(custom.cell_proj.weight._data.T, dtype=dtype))
        if custom.cell_proj.bias is not None and pt.cell_proj.bias is not None:
            pt.cell_proj.bias.copy_(torch.tensor(custom.cell_proj.bias._data, dtype=dtype))
        pt.spatial_pos.copy_(torch.tensor(custom.spatial_pos._data, dtype=dtype))
        for c_lyr, t_lyr in zip(custom.spatial_encoder.layers_tuple, pt.spatial_layers):
            in_w = np.concatenate(
                [c_lyr.self_attn.q_proj.weight._data.T, c_lyr.self_attn.k_proj.weight._data.T, c_lyr.self_attn.v_proj.weight._data.T],
                axis=0,
            )
            t_lyr.self_attn.in_proj_weight.copy_(torch.tensor(in_w, dtype=dtype))
            in_b = np.concatenate(
                [c_lyr.self_attn.q_proj.bias._data, c_lyr.self_attn.k_proj.bias._data, c_lyr.self_attn.v_proj.bias._data],
                axis=0,
            )
            t_lyr.self_attn.in_proj_bias.copy_(torch.tensor(in_b, dtype=dtype))
            t_lyr.self_attn.out_proj.weight.copy_(torch.tensor(c_lyr.self_attn.out_proj.weight._data.T, dtype=dtype))
            t_lyr.self_attn.out_proj.bias.copy_(torch.tensor(c_lyr.self_attn.out_proj.bias._data, dtype=dtype))
            t_lyr.linear1.weight.copy_(torch.tensor(c_lyr.linear1.weight._data.T, dtype=dtype))
            t_lyr.linear1.bias.copy_(torch.tensor(c_lyr.linear1.bias._data, dtype=dtype))
            t_lyr.linear2.weight.copy_(torch.tensor(c_lyr.linear2.weight._data.T, dtype=dtype))
            t_lyr.linear2.bias.copy_(torch.tensor(c_lyr.linear2.bias._data, dtype=dtype))
            t_lyr.norm1.weight.copy_(torch.tensor(c_lyr.norm1.weight._data, dtype=dtype))
            t_lyr.norm1.bias.copy_(torch.tensor(c_lyr.norm1.bias._data, dtype=dtype))
            t_lyr.norm2.weight.copy_(torch.tensor(c_lyr.norm2.weight._data, dtype=dtype))
            t_lyr.norm2.bias.copy_(torch.tensor(c_lyr.norm2.bias._data, dtype=dtype))
        assert custom.spatial_encoder.norm is not None
        pt.spatial_norm.weight.copy_(torch.tensor(custom.spatial_encoder.norm.weight._data, dtype=dtype))
        pt.spatial_norm.bias.copy_(torch.tensor(custom.spatial_encoder.norm.bias._data, dtype=dtype))
        pt.spatial_readout.weight.copy_(torch.tensor(custom.spatial_readout.weight._data.T, dtype=dtype))
        if custom.spatial_readout.bias is not None and pt.spatial_readout.bias is not None:
            pt.spatial_readout.bias.copy_(torch.tensor(custom.spatial_readout.bias._data, dtype=dtype))
    sync_custom_transformer_to_torch(custom.temporal, pt.temporal, dtype=dtype)


# ---------------------------------------------------------------------------
# 5. Matched Spatiotemporal Baselines (PyTorch)
# ---------------------------------------------------------------------------


class TorchFlatSpatiotemporalMLP(torch_nn.Module):
    """Matched-information baseline flattening `(B, T, C, H, W)` -> `(B, T*C*H*W)` into an MLP."""

    def __init__(
        self,
        lookback: int,
        in_channels: int,
        grid_height: int = 9,
        grid_width: int = 9,
        *,
        hidden_dims: tuple[int, ...] = (64, 32),
        out_features: int = 1,
        cal_dim: int = 0,
        dropout_p: float = 0.05,
    ) -> None:
        super().__init__()
        flat_dim = int(lookback) * int(in_channels) * int(grid_height) * int(grid_width) + int(cal_dim)
        layers: list[torch_nn.Module] = []
        cur = flat_dim
        for h in hidden_dims:
            layers.append(torch_nn.Linear(cur, int(h)))
            layers.append(torch_nn.LayerNorm(int(h)))
            layers.append(torch_nn.GELU(approximate="tanh"))
            if dropout_p > 0.0:
                layers.append(torch_nn.Dropout(float(dropout_p)))
            cur = int(h)
        self.backbone = torch_nn.Sequential(*layers)
        self.temporal_out_dim = cur
        self.head = torch_nn.Linear(cur, int(out_features))

    def encode(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        flat = x_seq.reshape(x_seq.shape[0], -1)
        if x_cal is not None:
            flat = torch.cat([flat, x_cal], dim=1)
        return self.backbone(flat)

    def forward(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.encode(x_seq, x_cal))


class TorchCNNTemporalPoolNet(torch_nn.Module):
    """Matched CNN + non-recurrent temporal pooling (`mean`, `last`, or `last_mean`) baseline."""

    def __init__(
        self,
        in_channels: int,
        *,
        spatial_hidden: tuple[int, int] = (16, 32),
        embed_dim: int = 32,
        norm_type: str = "groupnorm",
        spatial_agg: str = "center_gap",
        temporal_pool: str = "last_mean",
        head_hidden_dim: int | None = 32,
        out_features: int = 1,
        cal_dim: int = 0,
        dropout_p: float = 0.05,
    ) -> None:
        super().__init__()
        self.spatial = TorchSharedSpatialEncoder(
            int(in_channels),
            hidden_channels=spatial_hidden,
            embed_dim=int(embed_dim),
            norm_type=norm_type,
            spatial_agg=spatial_agg,
        )
        tp = str(temporal_pool).lower()
        if tp not in ("mean", "last", "last_mean"):
            raise ValueError(f"Unsupported temporal_pool={temporal_pool!r}")
        self.temporal_pool = tp
        d_in = int(embed_dim) * (2 if tp == "last_mean" else 1) + int(cal_dim)
        self.norm = torch_nn.LayerNorm(d_in, eps=1e-5)
        head_layers: list[torch_nn.Module] = []
        cur = d_in
        if head_hidden_dim is not None and int(head_hidden_dim) > 0:
            head_layers.append(torch_nn.Linear(cur, int(head_hidden_dim)))
            head_layers.append(torch_nn.GELU(approximate="tanh"))
            if dropout_p > 0.0:
                head_layers.append(torch_nn.Dropout(float(dropout_p)))
            cur = int(head_hidden_dim)
        head_layers.append(torch_nn.Linear(cur, int(out_features)))
        self.head = torch_nn.Sequential(*head_layers)
        self.temporal_out_dim = d_in

    def encode(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        emb = self.spatial(x_seq)
        if self.temporal_pool == "last":
            pooled = emb[:, -1, :]
        elif self.temporal_pool == "mean":
            pooled = emb.mean(dim=1)
        else:
            pooled = torch.cat([emb[:, -1, :], emb.mean(dim=1)], dim=1)
        if x_cal is not None:
            pooled = torch.cat([pooled, x_cal], dim=1)
        return self.norm(pooled)

    def forward(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.encode(x_seq, x_cal))


# ---------------------------------------------------------------------------
# 6. High-Level Custom NumPy Estimators (Bounded Real-Data & Synthetic Tests)
# ---------------------------------------------------------------------------


class _CustomSpatiotemporalEstimatorBase:
    """High-level NumPy autodiff estimator for `(N, T, C, H, W)` forecasting with safe checkpoints."""

    model_kind: str = "cnn_gru"
    task: str = "regression"

    def __init__(
        self,
        *,
        embed_dim: int = 16,
        hidden_size: int = 16,
        num_heads: int = 2,
        num_layers: int = 1,
        d_ff: int = 32,
        dropout_p: float = 0.0,
        l2_lambda: float = 1e-4,
        optimizer: Optimizer | None = None,
        batch_size: int = 32,
        max_epochs: int = 4,
        patience: int = 2,
        max_grad_norm: float | None = 5.0,
        residual_mode: bool = False,
        scale_target: bool = True,
        seed: int = 42,
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.d_ff = int(d_ff)
        self.dropout_p = float(dropout_p)
        self.l2_lambda = float(l2_lambda)
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=2e-3)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.max_grad_norm = max_grad_norm
        self.residual_mode = bool(residual_mode)
        self.scale_target = bool(scale_target)
        self.seed = int(seed)
        self.network_: Module | None = None
        self.target_scaler_: TargetScaler = TargetScaler()
        self.history_: list[dict[str, Any]] = []
        self.in_channels_: int = 0
        self.feature_names_: tuple[str, ...] = ()
        self.threshold: float = 0.5

    def _build_network(self, in_channels: int) -> Module:
        if self.model_kind == "cnn_transformer":
            return SpatiotemporalCNNTransformerNet(
                in_channels,
                spatial_hidden=(8, 16),
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                num_layers=self.num_layers,
                d_ff=self.d_ff,
                aggregation="last_mean",
                head_hidden_dim=16,
                dropout_p=self.dropout_p,
                seed=self.seed,
            )
        return SpatiotemporalCNNRecurrentNet(
            in_channels,
            spatial_hidden=(8, 16),
            embed_dim=self.embed_dim,
            cell_type="gru",
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            aggregation="last_mean",
            head_hidden_dim=16,
            dropout_p=self.dropout_p,
            seed=self.seed,
        )

    def fit(
        self,
        X_seq: np.ndarray,
        y: np.ndarray,
        *,
        X_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
        baseline_train: np.ndarray | None = None,
        baseline_dev: np.ndarray | None = None,
        feature_names: tuple[str, ...] | list[str] | None = None,
    ) -> _CustomSpatiotemporalEstimatorBase:
        x_tr = np.asarray(X_seq, dtype=np.float64)
        y_tr = np.asarray(y, dtype=np.float64).reshape(-1)
        self.in_channels_ = int(x_tr.shape[2])
        self.feature_names_ = tuple(feature_names) if feature_names is not None else tuple(f"ch_{i}" for i in range(self.in_channels_))
        self.network_ = self._build_network(self.in_channels_)

        if self.task == "regression":
            y_fit = y_tr - np.asarray(baseline_train, dtype=np.float64).reshape(-1) if (self.residual_mode and baseline_train is not None) else y_tr
            y_opt = self.target_scaler_.fit(y_fit).transform(y_fit).reshape(-1, 1)
            y_d_fit = (
                (np.asarray(y_dev, dtype=np.float64) - np.asarray(baseline_dev, dtype=np.float64)).reshape(-1, 1)
                if (X_dev is not None and y_dev is not None and self.residual_mode and baseline_dev is not None)
                else (np.asarray(y_dev, dtype=np.float64).reshape(-1, 1) if y_dev is not None else None)
            )
            y_d_opt = self.target_scaler_.transform(y_d_fit).reshape(-1, 1) if y_d_fit is not None else None
            def _loss(pred: Tensor, yb: Tensor) -> Tensor:
                return mse_loss(pred, yb) + (l2_regularization(list(self.network_.parameters()), self.l2_lambda) if self.l2_lambda > 0 else 0.0)
        else:
            y_opt = y_tr.reshape(-1, 1)
            y_d_opt = np.asarray(y_dev, dtype=np.float64).reshape(-1, 1) if y_dev is not None else None
            def _loss(pred: Tensor, yb: Tensor) -> Tensor:
                return binary_cross_entropy_with_logits(pred, yb) + (l2_regularization(list(self.network_.parameters()), self.l2_lambda) if self.l2_lambda > 0 else 0.0)

        sched = make_scheduler(self.optimizer, {"name": "cosine_annealing", "t_max": max(1, self.max_epochs)})
        trainer = Trainer(
            self.network_,
            self.optimizer,
            _loss,
            scheduler=sched,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            patience=self.patience,
            monitor_mode="min" if self.task == "regression" else "min",
            max_grad_norm=self.max_grad_norm,
            seed=self.seed,
        )
        res = trainer.fit(
            x_tr,
            y_opt,
            X_dev=np.asarray(X_dev, dtype=np.float64) if X_dev is not None else None,
            y_dev=y_d_opt,
        )
        self.history_ = list(res.get("history", []))
        return self

    def _raw_predict(self, X_seq: np.ndarray) -> np.ndarray:
        assert self.network_ is not None
        self.network_.eval()
        x = np.asarray(X_seq, dtype=np.float64)
        outs: list[np.ndarray] = []
        for i0 in range(0, len(x), max(1, self.batch_size)):
            out = self.network_(Tensor(x[i0 : i0 + self.batch_size], requires_grad=False))
            outs.append(out._data.reshape(-1))
        return np.concatenate(outs, axis=0) if outs else np.zeros((0,), dtype=np.float64)

    def save_checkpoint(
        self,
        base_path: Any,
        *,
        git_commit: str | None = None,
        dataset_identity: dict[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        assert self.network_ is not None
        arch = {
            "model_class": self.__class__.__name__,
            "model_kind": self.model_kind,
            "task": self.task,
            "in_channels": self.in_channels_,
            "embed_dim": self.embed_dim,
            "hidden_size": self.hidden_size,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "d_ff": self.d_ff,
            "dropout_p": self.dropout_p,
            "residual_mode": self.residual_mode,
            "scale_target": self.scale_target,
        }
        return save_inference_checkpoint(
            base_path,
            model=self.network_,
            architecture=arch,
            feature_ordering=self.feature_names_,
            target_scaler_state=self.target_scaler_.to_state(),
            threshold=self.threshold if self.task == "classification" else None,
            seed=self.seed,
            git_commit=git_commit,
            dataset_identity=dataset_identity,
        )

    @classmethod
    def load_checkpoint(cls, base_path: Any) -> tuple[Any, dict[str, Any]]:
        loaded = load_inference_checkpoint(base_path)
        meta = loaded["metadata"]
        arch = meta["architecture"]
        obj = cls(
            embed_dim=int(arch["embed_dim"]),
            hidden_size=int(arch["hidden_size"]),
            num_heads=int(arch["num_heads"]),
            num_layers=int(arch["num_layers"]),
            d_ff=int(arch["d_ff"]),
            dropout_p=float(arch["dropout_p"]),
            residual_mode=bool(arch["residual_mode"]),
            scale_target=bool(arch["scale_target"]),
            seed=int(meta.get("seed") or 42),
        )
        obj.in_channels_ = int(arch["in_channels"])
        obj.feature_names_ = tuple(meta["feature_ordering"])
        obj.network_ = obj._build_network(obj.in_channels_)
        obj.network_.load_state_dict(loaded["state_dict"], strict=True)
        if meta.get("target_scaler_state"):
            obj.target_scaler_ = TargetScaler.from_state(meta["target_scaler_state"])
        if meta.get("threshold") is not None:
            obj.threshold = float(meta["threshold"])
        obj.network_.eval()
        return obj, meta


class SpatiotemporalCNNGRURegressor(_CustomSpatiotemporalEstimatorBase):
    model_kind = "cnn_gru"
    task = "regression"

    def predict(self, X_seq: np.ndarray, *, baseline: np.ndarray | None = None) -> np.ndarray:
        raw = self.target_scaler_.inverse_transform(self._raw_predict(X_seq))
        if self.residual_mode and baseline is not None:
            raw = raw + np.asarray(baseline, dtype=np.float64).reshape(-1)
        return raw


class SpatiotemporalCNNGRUClassifier(_CustomSpatiotemporalEstimatorBase):
    model_kind = "cnn_gru"
    task = "classification"

    def predict_proba(self, X_seq: np.ndarray) -> np.ndarray:
        return stable_sigmoid(self._raw_predict(X_seq))

    def predict(self, X_seq: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X_seq) >= self.threshold).astype(np.int64)


class SpatiotemporalCNNTransformerRegressor(SpatiotemporalCNNGRURegressor):
    model_kind = "cnn_transformer"
    task = "regression"


class SpatiotemporalCNNTransformerClassifier(SpatiotemporalCNNGRUClassifier):
    model_kind = "cnn_transformer"
    task = "classification"
