"""Hybrid Temporal Transformer + Historical Tabular MLP architecture and PyTorch mirror."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn as torch_nn

from earthcast.autodiff import (
    Tensor,
    binary_cross_entropy_with_logits,
    concatenate,
    half_mse_loss,
    l2_regularization,
    mse_loss,
)
from earthcast.classification_metrics import average_precision_score
from earthcast.metrics import root_mean_squared_error
from earthcast.models.logistic_regression import compute_sample_weights, stable_sigmoid
from earthcast.models.mlp import TargetScaler
from earthcast.models.transformer import (
    TemporalTransformerNet,
    TorchTemporalTransformerNet,
    sync_custom_transformer_to_torch,
)
from earthcast.nn import Linear, Module, Trainer, build_mlp_backbone, make_activation, make_scheduler, predict_batched
from earthcast.optimization import Adam, Optimizer


class HybridTransformerMLPNet(Module):
    """Dual-branch fusion combining a Temporal Transformer sequence encoder and a Tabular MLP encoder."""

    def __init__(
        self,
        *,
        seq_input_size: int,
        tabular_features: int,
        out_features: int = 1,
        d_model: int = 32,
        num_heads: int = 4,
        num_layers: int = 1,
        d_ff: int = 64,
        positional_encoding: str = "sinusoidal",
        forecast_relative: bool = True,
        aggregation: str = "last_mean",
        seq_embed_dim: int = 32,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        dropout_p: float = 0.0,
        norm_first: bool = True,
        use_causal_mask: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.seq_encoder = TemporalTransformerNet(
            int(seq_input_size),
            d_model=int(d_model),
            num_heads=int(num_heads),
            num_layers=int(num_layers),
            d_ff=int(d_ff),
            positional_encoding=positional_encoding,
            forecast_relative=forecast_relative,
            aggregation=aggregation,
            head_hidden_dim=None,
            out_features=int(seq_embed_dim),
            dropout_p=float(dropout_p),
            norm_first=norm_first,
            use_causal_mask=use_causal_mask,
            seed=seed,
        )
        tab_hidden = tuple(int(h) for h in tabular_hidden_dims)
        tab_out = tab_hidden[-1] if tab_hidden else int(tabular_features)
        self.tabular_encoder = build_mlp_backbone(
            int(tabular_features),
            tab_hidden[:-1] if len(tab_hidden) > 1 else (),
            tab_out,
            activation="relu",
            init_method="he_normal",
            dropout_p=float(dropout_p),
            seed=int(seed) + 301,
        )
        self.tabular_act = make_activation("relu")
        self.fusion_head = build_mlp_backbone(
            int(seq_embed_dim) + int(tab_out),
            tuple(int(h) for h in fusion_hidden_dims),
            int(out_features),
            activation="relu",
            init_method="he_normal",
            dropout_p=float(dropout_p),
            seed=int(seed) + 701,
        )

    def forward(self, inputs: dict[str, Tensor] | tuple[Tensor, Tensor]) -> Tensor:
        if isinstance(inputs, dict):
            x_seq, x_tab = inputs["sequence"], inputs["tabular"]
        else:
            x_seq, x_tab = inputs
        z_seq = self.seq_encoder(x_seq)
        z_tab = self.tabular_act(self.tabular_encoder(x_tab))
        return self.fusion_head(concatenate([z_seq, z_tab], axis=1))


class TorchHybridTransformerMLPNet(torch_nn.Module):
    """Exact PyTorch counterpart to ``HybridTransformerMLPNet``."""

    def __init__(
        self,
        *,
        seq_input_size: int,
        tabular_features: int,
        out_features: int = 1,
        d_model: int = 32,
        num_heads: int = 4,
        num_layers: int = 1,
        d_ff: int = 64,
        positional_encoding: str = "sinusoidal",
        forecast_relative: bool = True,
        aggregation: str = "last_mean",
        seq_embed_dim: int = 32,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        dropout_p: float = 0.0,
        norm_first: bool = True,
        use_causal_mask: bool = False,
    ) -> None:
        super().__init__()
        self.seq_encoder = TorchTemporalTransformerNet(
            int(seq_input_size),
            d_model=int(d_model),
            num_heads=int(num_heads),
            num_layers=int(num_layers),
            d_ff=int(d_ff),
            positional_encoding=positional_encoding,
            forecast_relative=forecast_relative,
            aggregation=aggregation,
            head_hidden_dim=None,
            out_features=int(seq_embed_dim),
            dropout_p=float(dropout_p),
            norm_first=norm_first,
            use_causal_mask=use_causal_mask,
        )
        t_layers: list[torch_nn.Module] = []
        prev = int(tabular_features)
        for h in tabular_hidden_dims:
            t_layers.append(torch_nn.Linear(prev, int(h)))
            t_layers.append(torch_nn.ReLU())
            if float(dropout_p) > 0.0:
                t_layers.append(torch_nn.Dropout(float(dropout_p)))
            prev = int(h)
        self.tabular_encoder = torch_nn.Sequential(*t_layers) if t_layers else torch_nn.Identity()

        f_layers: list[torch_nn.Module] = []
        f_prev = int(seq_embed_dim) + prev
        for h in fusion_hidden_dims:
            f_layers.append(torch_nn.Linear(f_prev, int(h)))
            f_layers.append(torch_nn.ReLU())
            if float(dropout_p) > 0.0:
                f_layers.append(torch_nn.Dropout(float(dropout_p)))
            f_prev = int(h)
        f_layers.append(torch_nn.Linear(f_prev, int(out_features)))
        self.fusion_head = torch_nn.Sequential(*f_layers)

    def forward(self, x_seq: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        z_seq = self.seq_encoder(x_seq)
        z_tab = self.tabular_encoder(x_tab)
        return self.fusion_head(torch.cat([z_seq, z_tab], dim=1))


def sync_custom_hybrid_transformer_to_torch(
    custom_net: HybridTransformerMLPNet,
    torch_net: TorchHybridTransformerMLPNet,
    *,
    dtype: torch.dtype = torch.float64,
) -> None:
    """Copy parameters strictly from ``HybridTransformerMLPNet`` into ``TorchHybridTransformerMLPNet``."""
    torch_net.to(dtype=dtype)
    sync_custom_transformer_to_torch(custom_net.seq_encoder, torch_net.seq_encoder, dtype=dtype)
    with torch.no_grad():
        for c_branch, t_branch in (
            (custom_net.tabular_encoder, torch_net.tabular_encoder),
            (custom_net.fusion_head, torch_net.fusion_head),
        ):
            c_lins = [m for m in c_branch.modules() if isinstance(m, Linear)]
            t_lins = [m for m in t_branch.modules() if isinstance(m, torch_nn.Linear)]
            if len(c_lins) != len(t_lins):
                raise ValueError(f"Hybrid branch Linear count mismatch: {len(c_lins)} != {len(t_lins)}")
            for cm, tm in zip(c_lins, t_lins):
                tm.weight.copy_(torch.tensor(cm.weight._data.T, dtype=dtype))
                if cm.bias is not None and tm.bias is not None:
                    tm.bias.copy_(torch.tensor(cm.bias._data, dtype=dtype))


class _HybridTransformerBase:
    def __init__(
        self,
        *,
        d_model: int = 32,
        num_heads: int = 4,
        num_layers: int = 1,
        d_ff: int = 64,
        positional_encoding: str = "sinusoidal",
        forecast_relative: bool = True,
        aggregation: str = "last_mean",
        seq_embed_dim: int = 32,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        dropout_p: float = 0.0,
        l2_lambda: float = 0.0,
        optimizer: Optimizer | None = None,
        batch_size: int | None = 64,
        max_epochs: int = 15,
        patience: int | None = 4,
        min_delta: float = 1e-4,
        seed: int = 42,
        scale_target: bool = True,
        max_grad_norm: float | None = 2.0,
        scheduler_config: dict[str, Any] | None = None,
    ) -> None:
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.num_layers = int(num_layers)
        self.d_ff = int(d_ff)
        self.positional_encoding = str(positional_encoding)
        self.forecast_relative = bool(forecast_relative)
        self.aggregation = str(aggregation)
        self.seq_embed_dim = int(seq_embed_dim)
        self.tabular_hidden_dims = tuple(int(h) for h in tabular_hidden_dims)
        self.fusion_hidden_dims = tuple(int(h) for h in fusion_hidden_dims)
        self.dropout_p = float(dropout_p)
        self.l2_lambda = float(l2_lambda)
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=0.002)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.patience = patience
        self.min_delta = float(min_delta)
        self.seed = int(seed)
        self.scale_target = bool(scale_target)
        self.max_grad_norm = max_grad_norm
        self.scheduler_config = dict(scheduler_config) if scheduler_config is not None else None
        self.network_: HybridTransformerMLPNet | None = None
        self.target_scaler_: TargetScaler = TargetScaler()
        self.fit_summary_: dict[str, Any] = {}

    def _build(self, seq_dim: int, tab_dim: int) -> HybridTransformerMLPNet:
        return HybridTransformerMLPNet(
            seq_input_size=seq_dim,
            tabular_features=tab_dim,
            out_features=1,
            d_model=self.d_model,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            d_ff=self.d_ff,
            positional_encoding=self.positional_encoding,
            forecast_relative=self.forecast_relative,
            aggregation=self.aggregation,
            seq_embed_dim=self.seq_embed_dim,
            tabular_hidden_dims=self.tabular_hidden_dims,
            fusion_hidden_dims=self.fusion_hidden_dims,
            dropout_p=self.dropout_p,
            seed=self.seed,
        )


class HybridTransformerRegressor(_HybridTransformerBase):
    def fit(
        self,
        X_seq_train: np.ndarray,
        X_tab_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_seq_dev: np.ndarray | None = None,
        X_tab_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
    ) -> HybridTransformerRegressor:
        xs = np.asarray(X_seq_train, dtype=np.float64)
        xt = np.asarray(X_tab_train, dtype=np.float64)
        yt = np.asarray(y_train, dtype=np.float64).reshape(-1)
        self.network_ = self._build(xs.shape[2], xt.shape[1])
        if self.scale_target:
            self.target_scaler_.fit(yt)
            y_s = self.target_scaler_.transform(yt)
        else:
            self.target_scaler_ = TargetScaler(mean_=0.0, scale_=1.0, fitted_=True)
            y_s = yt

        def _loss(preds: Tensor, targets: np.ndarray) -> Tensor:
            total = half_mse_loss(preds.reshape(-1), targets)
            if self.l2_lambda > 0.0 and self.network_ is not None:
                ws = [p for p in self.network_.parameters() if p.ndim >= 2]
                if ws:
                    total = total + l2_regularization(ws, self.l2_lambda)
            return total

        xd_in = None
        yd_s = None
        eval_metric_fn = None
        if X_seq_dev is not None and X_tab_dev is not None and y_dev is not None:
            xd_in = {"sequence": np.asarray(X_seq_dev, dtype=np.float64), "tabular": np.asarray(X_tab_dev, dtype=np.float64)}
            yd_raw = np.asarray(y_dev, dtype=np.float64).reshape(-1)
            yd_s = self.target_scaler_.transform(yd_raw)
            eval_metric_fn = lambda _ys, pr: float(root_mean_squared_error(yd_raw, self.target_scaler_.inverse_transform(pr.reshape(-1))))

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
        self.fit_summary_ = trainer.fit({"sequence": xs, "tabular": xt}, y_s, X_dev=xd_in, y_dev=yd_s, eval_metric_fn=eval_metric_fn)
        return self

    def predict(self, X_seq: np.ndarray, X_tab: np.ndarray, *, batch_size: int = 256) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before predict().")
        preds_s = predict_batched(
            self.network_,
            {"sequence": np.asarray(X_seq, dtype=np.float64), "tabular": np.asarray(X_tab, dtype=np.float64)},
            batch_size=batch_size,
        ).reshape(-1)
        return self.target_scaler_.inverse_transform(preds_s)


class HybridTransformerClassifier(_HybridTransformerBase):
    def __init__(self, *, class_weight: str | None = None, pos_weight: float | None = None, threshold: float = 0.5, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.class_weight = class_weight
        self.pos_weight = pos_weight
        self.threshold = float(threshold)

    def fit(
        self,
        X_seq_train: np.ndarray,
        X_tab_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_seq_dev: np.ndarray | None = None,
        X_tab_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
    ) -> HybridTransformerClassifier:
        xs = np.asarray(X_seq_train, dtype=np.float64)
        xt = np.asarray(X_tab_train, dtype=np.float64)
        yt = np.asarray(y_train, dtype=np.int64).reshape(-1)
        self.network_ = self._build(xs.shape[2], xt.shape[1])

        if self.pos_weight is not None:
            w_arr = np.where(yt == 1, float(self.pos_weight), 1.0)
        elif self.class_weight is not None:
            w_arr = compute_sample_weights(yt, self.class_weight)
        else:
            w_arr = np.ones(len(yt), dtype=np.float64)

        def _loss(logits: Tensor, targets: np.ndarray, *, sample_weights: np.ndarray | None = None) -> Tensor:
            total = binary_cross_entropy_with_logits(logits.reshape(-1), targets, sample_weights=sample_weights)
            if self.l2_lambda > 0.0 and self.network_ is not None:
                ws = [p for p in self.network_.parameters() if p.ndim >= 2]
                if ws:
                    total = total + l2_regularization(ws, self.l2_lambda)
            return total

        xd_in = None
        yd_f = None
        sw_dv = None
        eval_metric_fn = None
        if X_seq_dev is not None and X_tab_dev is not None and y_dev is not None:
            xd_in = {"sequence": np.asarray(X_seq_dev, dtype=np.float64), "tabular": np.asarray(X_tab_dev, dtype=np.float64)}
            yd_int = np.asarray(y_dev, dtype=np.int64).reshape(-1)
            yd_f = yd_int.astype(np.float64)
            if self.pos_weight is not None:
                sw_dv = np.where(yd_int == 1, float(self.pos_weight), 1.0)
            elif self.class_weight is not None:
                sw_dv = compute_sample_weights(yd_int, self.class_weight)
            eval_metric_fn = lambda _ys, lg: float(average_precision_score(yd_int, stable_sigmoid(lg.reshape(-1))))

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
            {"sequence": xs, "tabular": xt},
            yt.astype(np.float64),
            X_dev=xd_in,
            y_dev=yd_f,
            sample_weights=w_arr,
            dev_sample_weights=sw_dv,
            eval_metric_fn=eval_metric_fn,
        )
        return self

    def predict_proba(self, X_seq: np.ndarray, X_tab: np.ndarray, *, batch_size: int = 256) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before predict_proba().")
        logits = predict_batched(
            self.network_,
            {"sequence": np.asarray(X_seq, dtype=np.float64), "tabular": np.asarray(X_tab, dtype=np.float64)},
            batch_size=batch_size,
        ).reshape(-1)
        return stable_sigmoid(logits)
