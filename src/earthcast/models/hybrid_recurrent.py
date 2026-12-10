"""Hybrid Recurrent + Historical Tabular MLP architecture and PyTorch mirror."""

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
from earthcast.models.recurrent import (
    RecurrentEncoderNet,
    TorchRecurrentNet,
    sync_custom_recurrent_to_torch,
)
from earthcast.nn import Linear, Module, Trainer, build_mlp_backbone, make_activation, make_scheduler, predict_batched
from earthcast.optimization import Adam, Optimizer


class HybridRecurrentMLPNet(Module):
    """Dual-branch fusion network combining a Recurrent temporal encoder and a Tabular MLP encoder."""

    def __init__(
        self,
        *,
        seq_input_size: int,
        tabular_features: int,
        out_features: int = 1,
        cell_type: str = "gru",
        hidden_size: int = 64,
        num_layers: int = 1,
        aggregation: str = "last",
        seq_embed_dim: int = 32,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        dropout_p: float = 0.0,
        use_layernorm: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.seq_encoder = RecurrentEncoderNet(
            int(seq_input_size),
            int(hidden_size),
            int(seq_embed_dim),
            cell_type=cell_type,
            num_layers=num_layers,
            aggregation=aggregation,
            head_hidden_dim=None,
            dropout_p=dropout_p,
            use_layernorm=use_layernorm,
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
            x_seq = inputs["sequence"]
            x_tab = inputs["tabular"]
        else:
            x_seq, x_tab = inputs
        z_seq = self.seq_encoder(x_seq)
        z_tab = self.tabular_act(self.tabular_encoder(x_tab))
        fused = concatenate([z_seq, z_tab], axis=1)
        return self.fusion_head(fused)

    def reset_states(self) -> None:
        self.seq_encoder.reset_states()


class TorchHybridRecurrentMLPNet(torch_nn.Module):
    """PyTorch counterpart to ``HybridRecurrentMLPNet`` for float32 training & float64 parity."""

    def __init__(
        self,
        *,
        seq_input_size: int,
        tabular_features: int,
        out_features: int = 1,
        cell_type: str = "gru",
        hidden_size: int = 64,
        num_layers: int = 1,
        aggregation: str = "last",
        seq_embed_dim: int = 32,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        dropout_p: float = 0.0,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        self.seq_encoder = TorchRecurrentNet(
            int(seq_input_size),
            int(hidden_size),
            int(seq_embed_dim),
            cell_type=cell_type,
            num_layers=num_layers,
            aggregation=aggregation,
            head_hidden_dim=None,
            dropout_p=dropout_p,
            use_layernorm=use_layernorm,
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


def sync_custom_hybrid_recurrent_to_torch(
    custom_net: HybridRecurrentMLPNet,
    torch_net: TorchHybridRecurrentMLPNet,
    *,
    dtype: torch.dtype = torch.float64,
) -> None:
    """Copy parameters from ``HybridRecurrentMLPNet`` into ``TorchHybridRecurrentMLPNet``."""
    torch_net.to(dtype=dtype)
    sync_custom_recurrent_to_torch(custom_net.seq_encoder, torch_net.seq_encoder, dtype=dtype)
    with torch.no_grad():
        for src_mod, dst_mod in (
            (custom_net.tabular_encoder, torch_net.tabular_encoder),
            (custom_net.fusion_head, torch_net.fusion_head),
        ):
            c_lin = [m for m in src_mod.modules() if isinstance(m, Linear)]
            t_lin = [m for m in dst_mod.modules() if isinstance(m, torch_nn.Linear)]
            for cm, tm in zip(c_lin, t_lin):
                tm.weight.copy_(torch.tensor(cm.weight._data.T, dtype=dtype))
                if cm.bias is not None and tm.bias is not None:
                    tm.bias.copy_(torch.tensor(cm.bias._data, dtype=dtype))


class HybridRecurrentRegressor:
    """Custom NumPy Trainer wrapper for Hybrid Temporal Recurrent + Tabular regression."""

    def __init__(
        self,
        *,
        cell_type: str = "gru",
        hidden_size: int = 64,
        num_layers: int = 1,
        aggregation: str = "last",
        seq_embed_dim: int = 32,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        dropout_p: float = 0.0,
        use_layernorm: bool = True,
        l2_lambda: float = 0.0,
        optimizer: Optimizer | None = None,
        batch_size: int = 64,
        max_epochs: int = 15,
        patience: int | None = 4,
        seed: int = 42,
        max_grad_norm: float | None = 2.0,
        scheduler_config: dict[str, Any] | None = None,
    ) -> None:
        self.cell_type = str(cell_type)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.aggregation = str(aggregation)
        self.seq_embed_dim = int(seq_embed_dim)
        self.tabular_hidden_dims = tuple(int(h) for h in tabular_hidden_dims)
        self.fusion_hidden_dims = tuple(int(h) for h in fusion_hidden_dims)
        self.dropout_p = float(dropout_p)
        self.use_layernorm = bool(use_layernorm)
        self.l2_lambda = float(l2_lambda)
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=0.002)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = patience
        self.seed = int(seed)
        self.max_grad_norm = max_grad_norm
        self.scheduler_config = dict(scheduler_config) if scheduler_config is not None else None
        self.network_: HybridRecurrentMLPNet | None = None
        self.target_scaler_: TargetScaler = TargetScaler()
        self.fit_summary_: dict[str, Any] = {}

    def fit(
        self,
        X_seq_train: np.ndarray,
        X_tab_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_seq_dev: np.ndarray | None = None,
        X_tab_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
    ) -> HybridRecurrentRegressor:
        y_tr_arr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        self.target_scaler_.fit(y_tr_arr)
        y_tr_sc = self.target_scaler_.transform(y_tr_arr)
        self.network_ = HybridRecurrentMLPNet(
            seq_input_size=X_seq_train.shape[2],
            tabular_features=X_tab_train.shape[1],
            out_features=1,
            cell_type=self.cell_type,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            aggregation=self.aggregation,
            seq_embed_dim=self.seq_embed_dim,
            tabular_hidden_dims=self.tabular_hidden_dims,
            fusion_hidden_dims=self.fusion_hidden_dims,
            dropout_p=self.dropout_p,
            use_layernorm=self.use_layernorm,
            seed=self.seed,
        )

        def _loss(preds: Tensor, targets: np.ndarray) -> Tensor:
            total = half_mse_loss(preds.reshape(-1), targets)
            if self.l2_lambda > 0.0 and self.network_ is not None:
                weights = [p for p in self.network_.parameters() if p.ndim >= 2]
                if weights:
                    total = total + l2_regularization(weights, self.l2_lambda)
            return total

        dev_dict = None
        y_dev_sc = None
        eval_fn = None
        if X_seq_dev is not None and X_tab_dev is not None and y_dev is not None:
            dev_dict = {"sequence": X_seq_dev, "tabular": X_tab_dev}
            y_dv_arr = np.asarray(y_dev, dtype=np.float64).reshape(-1)
            y_dev_sc = self.target_scaler_.transform(y_dv_arr)

            def _dev_rmse(_y: np.ndarray, raw: np.ndarray) -> float:
                return float(root_mean_squared_error(y_dv_arr, self.target_scaler_.inverse_transform(raw.reshape(-1))))

            eval_fn = _dev_rmse

        sched = make_scheduler(self.optimizer, self.scheduler_config) if self.scheduler_config else None
        trainer = Trainer(
            self.network_,
            self.optimizer,
            _loss,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            seed=self.seed,
            patience=self.patience,
            monitor_mode="min",
            max_grad_norm=self.max_grad_norm,
            scheduler=sched,
        )
        self.fit_summary_ = trainer.fit(
            {"sequence": X_seq_train, "tabular": X_tab_train},
            y_tr_sc,
            X_dev=dev_dict,
            y_dev=y_dev_sc,
            eval_metric_fn=eval_fn,
        )
        return self

    def predict(self, X_seq: np.ndarray, X_tab: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before predict().")
        raw = predict_batched(self.network_, {"sequence": X_seq, "tabular": X_tab}, batch_size=batch_size).reshape(-1)
        return self.target_scaler_.inverse_transform(raw).astype(np.float64)


class HybridRecurrentClassifier:
    """Custom NumPy Trainer wrapper for Hybrid Temporal Recurrent + Tabular classification."""

    def __init__(
        self,
        *,
        cell_type: str = "gru",
        hidden_size: int = 64,
        num_layers: int = 1,
        aggregation: str = "last",
        seq_embed_dim: int = 32,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        dropout_p: float = 0.0,
        use_layernorm: bool = True,
        class_weight: str | dict[int, float] | None = None,
        threshold: float = 0.5,
        optimizer: Optimizer | None = None,
        batch_size: int = 64,
        max_epochs: int = 15,
        patience: int | None = 4,
        seed: int = 42,
        max_grad_norm: float | None = 2.0,
        scheduler_config: dict[str, Any] | None = None,
    ) -> None:
        self.cell_type = str(cell_type)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.aggregation = str(aggregation)
        self.seq_embed_dim = int(seq_embed_dim)
        self.tabular_hidden_dims = tuple(int(h) for h in tabular_hidden_dims)
        self.fusion_hidden_dims = tuple(int(h) for h in fusion_hidden_dims)
        self.dropout_p = float(dropout_p)
        self.use_layernorm = bool(use_layernorm)
        self.class_weight = class_weight
        self.threshold = float(threshold)
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=0.002)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = patience
        self.seed = int(seed)
        self.max_grad_norm = max_grad_norm
        self.scheduler_config = dict(scheduler_config) if scheduler_config is not None else None
        self.network_: HybridRecurrentMLPNet | None = None
        self.fit_summary_: dict[str, Any] = {}

    def fit(
        self,
        X_seq_train: np.ndarray,
        X_tab_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_seq_dev: np.ndarray | None = None,
        X_tab_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
    ) -> HybridRecurrentClassifier:
        y_tr_int = np.asarray(y_train, dtype=np.int64).reshape(-1)
        self.network_ = HybridRecurrentMLPNet(
            seq_input_size=X_seq_train.shape[2],
            tabular_features=X_tab_train.shape[1],
            out_features=1,
            cell_type=self.cell_type,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            aggregation=self.aggregation,
            seq_embed_dim=self.seq_embed_dim,
            tabular_hidden_dims=self.tabular_hidden_dims,
            fusion_hidden_dims=self.fusion_hidden_dims,
            dropout_p=self.dropout_p,
            use_layernorm=self.use_layernorm,
            seed=self.seed,
        )
        sw_tr = compute_sample_weights(y_tr_int, self.class_weight) if self.class_weight is not None else None
        sw_dv = None
        dev_dict = None
        y_dv_float = None
        eval_fn = None
        if X_seq_dev is not None and X_tab_dev is not None and y_dev is not None:
            dev_dict = {"sequence": X_seq_dev, "tabular": X_tab_dev}
            y_dv_int = np.asarray(y_dev, dtype=np.int64).reshape(-1)
            y_dv_float = y_dv_int.astype(np.float64)
            if self.class_weight is not None:
                sw_dv = compute_sample_weights(y_dv_int, self.class_weight)

            def _dev_ap(_y: np.ndarray, raw_logits: np.ndarray) -> float:
                return float(average_precision_score(y_dv_int, stable_sigmoid(raw_logits.reshape(-1))))

            eval_fn = _dev_ap

        def _loss(preds: Tensor, targets: np.ndarray, *, sample_weights: np.ndarray | None = None) -> Tensor:
            return binary_cross_entropy_with_logits(preds.reshape(-1), targets, sample_weights=sample_weights)

        sched = make_scheduler(self.optimizer, self.scheduler_config) if self.scheduler_config else None
        trainer = Trainer(
            self.network_,
            self.optimizer,
            _loss,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            seed=self.seed,
            patience=self.patience,
            monitor_mode="max",
            max_grad_norm=self.max_grad_norm,
            scheduler=sched,
        )
        self.fit_summary_ = trainer.fit(
            {"sequence": X_seq_train, "tabular": X_tab_train},
            y_tr_int.astype(np.float64),
            X_dev=dev_dict,
            y_dev=y_dv_float,
            eval_metric_fn=eval_fn,
            sample_weights=sw_tr,
            dev_sample_weights=sw_dv,
        )
        return self

    def predict_proba(self, X_seq: np.ndarray, X_tab: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before predict_proba().")
        logits = predict_batched(self.network_, {"sequence": X_seq, "tabular": X_tab}, batch_size=batch_size).reshape(-1)
        return stable_sigmoid(logits)
