"""Hybrid Spatial CNN + Historical Tabular MLP architecture and PyTorch mirror."""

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
from earthcast.models.spatial_cnn import SpatialCNNNet, TorchSpatialCNNNet, _torch_act, sync_custom_cnn_to_torch
from earthcast.nn import Module, Trainer, build_mlp_backbone, make_scheduler, predict_batched
from earthcast.optimization import Adam, Optimizer


class HybridCNNMLPNet(Module):
    """Dual-branch fusion network combining a Spatial CNN encoder and a Tabular MLP encoder."""

    def __init__(
        self,
        *,
        spatial_channels: int,
        spatial_height: int,
        spatial_width: int,
        tabular_features: int,
        out_features: int = 1,
        spatial_architecture: str = "norm_cnn",
        conv_channels: Sequence[int] = (16, 32),
        kernel_size: int = 3,
        aggregation: str = "center_gap",
        spatial_embed_dim: int = 32,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        activation: str = "relu",
        use_batchnorm: bool = True,
        dropout_p: float = 0.0,
        init_method: str = "he_normal",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.spatial_encoder = SpatialCNNNet(
            spatial_channels,
            spatial_height,
            spatial_width,
            out_features=int(spatial_embed_dim),
            architecture=spatial_architecture,
            conv_channels=conv_channels,
            kernel_size=kernel_size,
            activation=activation,
            use_batchnorm=use_batchnorm,
            aggregation=aggregation,
            head_hidden_dim=None,
            dropout_p=dropout_p,
            init_method=init_method,
            seed=seed,
        )
        tab_hidden = tuple(int(h) for h in tabular_hidden_dims)
        tab_out_dim = tab_hidden[-1] if tab_hidden else int(tabular_features)
        self.tabular_encoder = build_mlp_backbone(
            int(tabular_features),
            tab_hidden[:-1] if len(tab_hidden) > 1 else (),
            tab_out_dim,
            activation=activation,
            init_method=init_method,
            dropout_p=dropout_p,
            seed=int(seed) + 301,
        )
        from earthcast.nn import make_activation

        self.tabular_act = make_activation(activation)
        fused_in = int(spatial_embed_dim) + int(tab_out_dim)
        self.fusion_head = build_mlp_backbone(
            fused_in,
            tuple(int(h) for h in fusion_hidden_dims),
            int(out_features),
            activation=activation,
            init_method=init_method,
            dropout_p=dropout_p,
            seed=int(seed) + 701,
        )

    def forward(self, inputs: dict[str, Tensor] | tuple[Tensor, Tensor]) -> Tensor:
        if isinstance(inputs, dict):
            x_sp = inputs["regional"]
            x_tab = inputs["tabular"]
        else:
            x_sp, x_tab = inputs
        sp_vec = self.spatial_encoder(x_sp)
        tab_vec = self.tabular_act(self.tabular_encoder(x_tab))
        fused = concatenate([sp_vec, tab_vec], axis=1)
        return self.fusion_head(fused)


class HybridCNNRegressor:
    """Custom EarthCast Hybrid Spatial CNN + Tabular MLP regressor."""

    def __init__(
        self,
        *,
        spatial_architecture: str = "norm_cnn",
        conv_channels: Sequence[int] = (16, 32),
        kernel_size: int = 3,
        aggregation: str = "center_gap",
        spatial_embed_dim: int = 32,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        activation: str = "relu",
        use_batchnorm: bool = True,
        dropout_p: float = 0.0,
        l2_lambda: float = 0.0,
        optimizer: Optimizer | None = None,
        batch_size: int | None = 128,
        max_epochs: int = 20,
        patience: int | None = 6,
        seed: int = 42,
        scale_target: bool = True,
        max_grad_norm: float | None = 5.0,
    ) -> None:
        self.kwargs = {
            "spatial_architecture": spatial_architecture,
            "conv_channels": tuple(int(c) for c in conv_channels),
            "kernel_size": int(kernel_size),
            "aggregation": aggregation,
            "spatial_embed_dim": int(spatial_embed_dim),
            "tabular_hidden_dims": tuple(int(h) for h in tabular_hidden_dims),
            "fusion_hidden_dims": tuple(int(h) for h in fusion_hidden_dims),
            "activation": activation,
            "use_batchnorm": bool(use_batchnorm),
            "dropout_p": float(dropout_p),
            "seed": int(seed),
        }
        self.l2_lambda = float(l2_lambda)
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=0.002)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.patience = patience
        self.seed = int(seed)
        self.scale_target = bool(scale_target)
        self.max_grad_norm = max_grad_norm

        self.network_: HybridCNNMLPNet | None = None
        self.target_scaler_: TargetScaler = TargetScaler()
        self.fit_summary_: dict[str, Any] = {}

    def fit(
        self,
        X_spatial_train: np.ndarray,
        X_tab_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_spatial_dev: np.ndarray | None = None,
        X_tab_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
    ) -> "HybridCNNRegressor":
        x_sp = np.asarray(X_spatial_train, dtype=np.float64)
        x_tb = np.asarray(X_tab_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        y_tr_s = self.target_scaler_.fit(y_tr).transform(y_tr) if self.scale_target else y_tr
        if not self.scale_target:
            self.target_scaler_.mean_, self.target_scaler_.scale_, self.target_scaler_.fitted_ = 0.0, 1.0, True

        self.network_ = HybridCNNMLPNet(
            spatial_channels=x_sp.shape[1],
            spatial_height=x_sp.shape[2],
            spatial_width=x_sp.shape[3],
            tabular_features=x_tb.shape[1],
            out_features=1,
            **self.kwargs,
        )

        def _loss(preds: Tensor, targets: np.ndarray, sample_weights: np.ndarray | None = None) -> Tensor:
            t_arr = np.asarray(targets, dtype=np.float64).reshape(-1)
            if sample_weights is not None:
                w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
                diff = preds.reshape(-1) - t_arr
                loss = 0.5 * ((diff * diff) * w).sum() / float(np.sum(w))
            else:
                loss = half_mse_loss(preds.reshape(-1), t_arr)
            if self.l2_lambda > 0.0:
                assert self.network_ is not None
                loss = loss + l2_regularization([p for p in self.network_.parameters() if p.ndim >= 2], self.l2_lambda)
            return loss

        X_dv = None
        y_dv_s = None
        metric_fn = None
        if X_spatial_dev is not None and X_tab_dev is not None and y_dev is not None:
            X_dv = {"regional": X_spatial_dev, "tabular": X_tab_dev}
            y_dv_raw = np.asarray(y_dev, dtype=np.float64).reshape(-1)
            y_dv_s = self.target_scaler_.transform(y_dv_raw)
            metric_fn = lambda _y, p: root_mean_squared_error(
                y_dv_raw, self.target_scaler_.inverse_transform(p.reshape(-1))
            )

        trainer = Trainer(
            self.network_,
            self.optimizer,
            _loss,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            seed=self.seed,
            patience=self.patience if X_dv is not None else None,
            monitor_mode="min",
            max_grad_norm=self.max_grad_norm,
        )
        self.fit_summary_ = trainer.fit(
            {"regional": x_sp, "tabular": x_tb},
            y_tr_s,
            X_dev=X_dv,
            y_dev=y_dv_s,
            eval_metric_fn=metric_fn,
        )
        return self

    def predict(self, X_spatial: np.ndarray, X_tab: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("HybridCNNRegressor must be fitted before predict().")
        preds = predict_batched(self.network_, {"regional": X_spatial, "tabular": X_tab}, batch_size=batch_size)
        return self.target_scaler_.inverse_transform(preds.reshape(-1))


class HybridCNNClassifier:
    """Custom EarthCast Hybrid Spatial CNN + Tabular MLP classifier."""

    def __init__(
        self,
        *,
        spatial_architecture: str = "norm_cnn",
        conv_channels: Sequence[int] = (16, 32),
        kernel_size: int = 3,
        aggregation: str = "center_gap",
        spatial_embed_dim: int = 32,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        activation: str = "relu",
        use_batchnorm: bool = True,
        dropout_p: float = 0.0,
        l2_lambda: float = 0.0,
        class_weight: str | dict[int, float] | None = None,
        optimizer: Optimizer | None = None,
        batch_size: int | None = 128,
        max_epochs: int = 20,
        patience: int | None = 6,
        threshold: float = 0.5,
        seed: int = 42,
        max_grad_norm: float | None = 5.0,
    ) -> None:
        self.kwargs = {
            "spatial_architecture": spatial_architecture,
            "conv_channels": tuple(int(c) for c in conv_channels),
            "kernel_size": int(kernel_size),
            "aggregation": aggregation,
            "spatial_embed_dim": int(spatial_embed_dim),
            "tabular_hidden_dims": tuple(int(h) for h in tabular_hidden_dims),
            "fusion_hidden_dims": tuple(int(h) for h in fusion_hidden_dims),
            "activation": activation,
            "use_batchnorm": bool(use_batchnorm),
            "dropout_p": float(dropout_p),
            "seed": int(seed),
        }
        self.l2_lambda = float(l2_lambda)
        self.class_weight = class_weight
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=0.002)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.patience = patience
        self.threshold = float(threshold)
        self.seed = int(seed)
        self.max_grad_norm = max_grad_norm

        self.network_: HybridCNNMLPNet | None = None
        self.fit_summary_: dict[str, Any] = {}

    def fit(
        self,
        X_spatial_train: np.ndarray,
        X_tab_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_spatial_dev: np.ndarray | None = None,
        X_tab_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
    ) -> "HybridCNNClassifier":
        x_sp = np.asarray(X_spatial_train, dtype=np.float64)
        x_tb = np.asarray(X_tab_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.int64).reshape(-1)
        sw_tr = compute_sample_weights(y_tr, self.class_weight) if self.class_weight is not None else None

        self.network_ = HybridCNNMLPNet(
            spatial_channels=x_sp.shape[1],
            spatial_height=x_sp.shape[2],
            spatial_width=x_sp.shape[3],
            tabular_features=x_tb.shape[1],
            out_features=1,
            **self.kwargs,
        )

        def _loss(preds: Tensor, targets: np.ndarray, sample_weights: np.ndarray | None = None) -> Tensor:
            loss = binary_cross_entropy_with_logits(
                preds.reshape(-1), targets.reshape(-1), sample_weights=sample_weights
            )
            if self.l2_lambda > 0.0:
                assert self.network_ is not None
                loss = loss + l2_regularization([p for p in self.network_.parameters() if p.ndim >= 2], self.l2_lambda)
            return loss

        X_dv = None
        y_dv_f = None
        metric_fn = None
        if X_spatial_dev is not None and X_tab_dev is not None and y_dev is not None:
            X_dv = {"regional": X_spatial_dev, "tabular": X_tab_dev}
            y_dv_i = np.asarray(y_dev, dtype=np.int64).reshape(-1)
            y_dv_f = y_dv_i.astype(np.float64)
            metric_fn = lambda _y, p: float(average_precision_score(y_dv_i, stable_sigmoid(p.reshape(-1))))

        trainer = Trainer(
            self.network_,
            self.optimizer,
            _loss,
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            seed=self.seed,
            patience=self.patience if X_dv is not None else None,
            monitor_mode="max",
            max_grad_norm=self.max_grad_norm,
        )
        self.fit_summary_ = trainer.fit(
            {"regional": x_sp, "tabular": x_tb},
            y_tr.astype(np.float64),
            X_dev=X_dv,
            y_dev=y_dv_f,
            eval_metric_fn=metric_fn,
            sample_weights=sw_tr,
        )
        return self

    def predict_logits(self, X_spatial: np.ndarray, X_tab: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("HybridCNNClassifier must be fitted before predict_logits().")
        return predict_batched(self.network_, {"regional": X_spatial, "tabular": X_tab}, batch_size=batch_size).reshape(-1)

    def predict_proba(self, X_spatial: np.ndarray, X_tab: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        return stable_sigmoid(self.predict_logits(X_spatial, X_tab, batch_size=batch_size))

    def predict(
        self,
        X_spatial: np.ndarray,
        X_tab: np.ndarray,
        *,
        threshold: float | None = None,
        batch_size: int = 512,
    ) -> np.ndarray:
        thr = self.threshold if threshold is None else float(threshold)
        return (self.predict_proba(X_spatial, X_tab, batch_size=batch_size) >= thr).astype(np.int64)


class TorchHybridCNNMLPNet(torch_nn.Module):
    """Equivalent PyTorch Hybrid Spatial CNN + Tabular MLP."""

    def __init__(
        self,
        *,
        spatial_channels: int,
        spatial_height: int,
        spatial_width: int,
        tabular_features: int,
        out_features: int = 1,
        spatial_architecture: str = "norm_cnn",
        conv_channels: Sequence[int] = (16, 32),
        kernel_size: int = 3,
        aggregation: str = "center_gap",
        spatial_embed_dim: int = 32,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        activation: str = "relu",
        use_batchnorm: bool = True,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.spatial_encoder = TorchSpatialCNNNet(
            spatial_channels,
            spatial_height,
            spatial_width,
            out_features=int(spatial_embed_dim),
            architecture=spatial_architecture,
            conv_channels=conv_channels,
            kernel_size=kernel_size,
            activation=activation,
            use_batchnorm=use_batchnorm,
            aggregation=aggregation,
            head_hidden_dim=None,
            dropout_p=dropout_p,
        )
        tab_layers: list[torch_nn.Module] = []
        in_t = int(tabular_features)
        for h_t in tabular_hidden_dims:
            tab_layers.append(torch_nn.Linear(in_t, int(h_t)))
            tab_layers.append(_torch_act(activation))
            if dropout_p > 0.0:
                tab_layers.append(torch_nn.Dropout(float(dropout_p)))
            in_t = int(h_t)
        self.tabular_encoder = torch_nn.Sequential(*tab_layers)

        fus_layers: list[torch_nn.Module] = []
        in_f = int(spatial_embed_dim) + in_t
        for h_f in fusion_hidden_dims:
            fus_layers.append(torch_nn.Linear(in_f, int(h_f)))
            fus_layers.append(_torch_act(activation))
            if dropout_p > 0.0:
                fus_layers.append(torch_nn.Dropout(float(dropout_p)))
            in_f = int(h_f)
        fus_layers.append(torch_nn.Linear(in_f, int(out_features)))
        self.fusion_head = torch_nn.Sequential(*fus_layers)

    def forward(self, x_spatial: torch.Tensor, x_tabular: torch.Tensor) -> torch.Tensor:
        sp = self.spatial_encoder(x_spatial)
        tb = self.tabular_encoder(x_tabular)
        return self.fusion_head(torch.cat([sp, tb], dim=1))
