"""Spatial-temporal-tabular hybrid fusion, multi-task learning, gradient diagnostics, and frozen ensembles."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from torch import nn as torch_nn

from earthcast.autodiff import Tensor, concatenate
from earthcast.classification_metrics import average_precision_score
from earthcast.metrics import root_mean_squared_error
from earthcast.models.logistic_regression import stable_sigmoid
from earthcast.models.spatiotemporal import (
    SpatiotemporalCNNRecurrentNet,
    SpatiotemporalCNNTransformerNet,
    TorchFactorizedSpatiotemporalAttentionNet,
    TorchFlatSpatiotemporalMLP,
    TorchSpatiotemporalCNNRecurrentNet,
    TorchSpatiotemporalCNNTransformerNet,
    sync_custom_cnn_recurrent_to_torch,
    sync_custom_cnn_transformer_to_torch,
)
from earthcast.nn import Linear, Module, build_mlp_backbone, make_activation
from earthcast.nn.normalization import LayerNorm


# ---------------------------------------------------------------------------
# 1. Hybrid Spatiotemporal + Tabular (+ Optional Calendar) Fusion
# ---------------------------------------------------------------------------


class HybridSpatiotemporalMLPNet(Module):
    """Custom multi-branch fusion: Spatiotemporal sequence branch + Historical Tabular MLP (+ optional calendar)."""

    def __init__(
        self,
        *,
        st_kind: str = "cnn_gru",
        in_channels: int,
        tabular_features: int,
        embed_dim: int = 32,
        hidden_size: int = 32,
        num_heads: int = 4,
        num_layers: int = 1,
        d_ff: int = 64,
        cal_dim: int = 0,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        out_features: int = 1,
        dropout_p: float = 0.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.st_kind = str(st_kind).lower()
        self.cal_dim = int(cal_dim)
        if self.st_kind == "cnn_transformer":
            self.st_branch: Module = SpatiotemporalCNNTransformerNet(
                in_channels,
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                d_ff=d_ff,
                cal_dim=self.cal_dim,
                head_hidden_dim=None,
                out_features=embed_dim,
                dropout_p=dropout_p,
                seed=seed,
            )
        else:
            self.st_branch = SpatiotemporalCNNRecurrentNet(
                in_channels,
                embed_dim=embed_dim,
                cell_type="lstm" if self.st_kind == "cnn_lstm" else "gru",
                hidden_size=hidden_size,
                num_layers=1,
                cal_dim=self.cal_dim,
                head_hidden_dim=None,
                out_features=hidden_size,
                dropout_p=dropout_p,
                seed=seed,
            )
        st_out = int(self.st_branch.temporal_out_dim)
        tab_h = tuple(int(h) for h in tabular_hidden_dims)
        tab_out = tab_h[-1] if tab_h else int(tabular_features)
        self.tabular_branch = build_mlp_backbone(
            int(tabular_features),
            tab_h[:-1] if len(tab_h) > 1 else (),
            tab_out,
            activation="relu",
            init_method="he_normal",
            dropout_p=float(dropout_p),
            seed=int(seed) + 211,
        )
        self.tabular_act = make_activation("relu")
        self.fusion_norm = LayerNorm(st_out + tab_out)
        self.fusion_head = build_mlp_backbone(
            st_out + tab_out,
            tuple(int(h) for h in fusion_hidden_dims),
            int(out_features),
            activation="relu",
            init_method="he_normal",
            dropout_p=float(dropout_p),
            seed=int(seed) + 331,
        )

    def encode(self, x_seq: Tensor, x_tab: Tensor, x_cal: Tensor | None = None) -> Tensor:
        z_st = self.st_branch.encode(x_seq, x_cal)
        z_tb = self.tabular_act(self.tabular_branch(x_tab))
        return self.fusion_norm(concatenate([z_st, z_tb], axis=1))

    def forward(self, x_seq: Tensor, x_tab: Tensor, x_cal: Tensor | None = None) -> Tensor:
        return self.fusion_head(self.encode(x_seq, x_tab, x_cal))


class TorchHybridSpatiotemporalNet(torch_nn.Module):
    """Exact PyTorch dual/tri-branch fusion combining any spatiotemporal branch + tabular MLP."""

    def __init__(
        self,
        *,
        st_kind: str = "cnn_gru",
        in_channels: int,
        tabular_features: int,
        lookback: int = 12,
        crop_size: int = 9,
        embed_dim: int = 32,
        hidden_size: int = 32,
        num_heads: int = 4,
        num_layers: int = 1,
        d_ff: int = 64,
        cal_dim: int = 0,
        tabular_hidden_dims: Sequence[int] = (64, 32),
        fusion_hidden_dims: Sequence[int] = (32,),
        out_features: int = 1,
        dropout_p: float = 0.05,
    ) -> None:
        super().__init__()
        self.st_kind = str(st_kind).lower()
        self.cal_dim = int(cal_dim)
        if self.st_kind == "cnn_transformer":
            self.st_branch: torch_nn.Module = TorchSpatiotemporalCNNTransformerNet(
                in_channels,
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                d_ff=d_ff,
                cal_dim=self.cal_dim,
                head_hidden_dim=None,
                out_features=embed_dim,
                dropout_p=dropout_p,
            )
        elif self.st_kind == "factorized_attention":
            self.st_branch = TorchFactorizedSpatiotemporalAttentionNet(
                in_channels,
                grid_height=crop_size,
                grid_width=crop_size,
                embed_dim=embed_dim,
                num_heads=num_heads,
                temporal_layers=num_layers,
                d_ff=d_ff,
                cal_dim=self.cal_dim,
                dropout_p=dropout_p,
            )
        elif self.st_kind == "flat_mlp":
            self.st_branch = TorchFlatSpatiotemporalMLP(
                lookback, in_channels, crop_size, crop_size, cal_dim=self.cal_dim, dropout_p=dropout_p
            )
        else:
            self.st_branch = TorchSpatiotemporalCNNRecurrentNet(
                in_channels,
                embed_dim=embed_dim,
                cell_type="lstm" if self.st_kind == "cnn_lstm" else "gru",
                hidden_size=hidden_size,
                num_layers=1,
                cal_dim=self.cal_dim,
                head_hidden_dim=None,
                out_features=hidden_size,
                dropout_p=dropout_p,
            )

        st_out = int(self.st_branch.temporal_out_dim)
        tab_layers: list[torch_nn.Module] = []
        cur = int(tabular_features)
        for h in tabular_hidden_dims:
            tab_layers.append(torch_nn.Linear(cur, int(h)))
            tab_layers.append(torch_nn.ReLU())
            if dropout_p > 0.0:
                tab_layers.append(torch_nn.Dropout(float(dropout_p)))
            cur = int(h)
        self.tabular_branch = torch_nn.Sequential(*tab_layers)
        self.fusion_norm = torch_nn.LayerNorm(st_out + cur, eps=1e-5)

        fus_layers: list[torch_nn.Module] = []
        f_cur = st_out + cur
        for h in fusion_hidden_dims:
            fus_layers.append(torch_nn.Linear(f_cur, int(h)))
            fus_layers.append(torch_nn.ReLU())
            if dropout_p > 0.0:
                fus_layers.append(torch_nn.Dropout(float(dropout_p)))
            f_cur = int(h)
        fus_layers.append(torch_nn.Linear(f_cur, int(out_features)))
        self.fusion_head = torch_nn.Sequential(*fus_layers)

    def encode(self, x_seq: torch.Tensor, x_tab: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        z_st = self.st_branch.encode(x_seq, x_cal)
        z_tb = self.tabular_branch(x_tab)
        return self.fusion_norm(torch.cat([z_st, z_tb], dim=1))

    def forward(self, x_seq: torch.Tensor, x_tab: torch.Tensor, x_cal: torch.Tensor | None = None) -> torch.Tensor:
        return self.fusion_head(self.encode(x_seq, x_tab, x_cal))


def sync_custom_hybrid_spatiotemporal_to_torch(
    custom: HybridSpatiotemporalMLPNet,
    pt: TorchHybridSpatiotemporalNet,
    *,
    dtype: torch.dtype = torch.float64,
) -> None:
    pt.to(dtype=dtype)
    if isinstance(custom.st_branch, SpatiotemporalCNNTransformerNet) and isinstance(pt.st_branch, TorchSpatiotemporalCNNTransformerNet):
        sync_custom_cnn_transformer_to_torch(custom.st_branch, pt.st_branch, dtype=dtype)
    else:
        assert isinstance(custom.st_branch, SpatiotemporalCNNRecurrentNet) and isinstance(pt.st_branch, TorchSpatiotemporalCNNRecurrentNet)
        sync_custom_cnn_recurrent_to_torch(custom.st_branch, pt.st_branch, dtype=dtype)

    with torch.no_grad():
        c_tab = [m for m in custom.tabular_branch.modules() if isinstance(m, Linear)]
        t_tab = [m for m in pt.tabular_branch.modules() if isinstance(m, torch_nn.Linear)]
        for cm, tm in zip(c_tab, t_tab):
            tm.weight.copy_(torch.tensor(cm.weight._data.T, dtype=dtype))
            if cm.bias is not None and tm.bias is not None:
                tm.bias.copy_(torch.tensor(cm.bias._data, dtype=dtype))

        assert custom.fusion_norm.weight is not None and custom.fusion_norm.bias is not None
        pt.fusion_norm.weight.copy_(torch.tensor(custom.fusion_norm.weight._data, dtype=dtype))
        pt.fusion_norm.bias.copy_(torch.tensor(custom.fusion_norm.bias._data, dtype=dtype))

        c_fus = [m for m in custom.fusion_head.modules() if isinstance(m, Linear)]
        t_fus = [m for m in pt.fusion_head.modules() if isinstance(m, torch_nn.Linear)]
        for cm, tm in zip(c_fus, t_fus):
            tm.weight.copy_(torch.tensor(cm.weight._data.T, dtype=dtype))
            if cm.bias is not None and tm.bias is not None:
                tm.bias.copy_(torch.tensor(cm.bias._data, dtype=dtype))


# ---------------------------------------------------------------------------
# 2. Multi-Task Spatiotemporal Learning (Shared Encoder + Two Heads)
# ---------------------------------------------------------------------------


class MultiTaskSpatiotemporalNet(Module):
    """Custom shared spatiotemporal backbone predicting temperature residual and rain logit simultaneously."""

    def __init__(
        self,
        in_channels: int,
        *,
        st_kind: str = "cnn_gru",
        embed_dim: int = 32,
        hidden_size: int = 32,
        num_heads: int = 4,
        d_ff: int = 64,
        cal_dim: int = 0,
        head_hidden_dim: int = 32,
        dropout_p: float = 0.0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if st_kind == "cnn_transformer":
            self.shared_encoder: Module = SpatiotemporalCNNTransformerNet(
                in_channels, embed_dim=embed_dim, num_heads=num_heads, d_ff=d_ff, cal_dim=cal_dim, head_hidden_dim=None, out_features=embed_dim, dropout_p=dropout_p, seed=seed
            )
        else:
            self.shared_encoder = SpatiotemporalCNNRecurrentNet(
                in_channels, embed_dim=embed_dim, hidden_size=hidden_size, cal_dim=cal_dim, head_hidden_dim=None, out_features=hidden_size, dropout_p=dropout_p, seed=seed
            )
        d_shared = int(self.shared_encoder.temporal_out_dim)
        self.temp_head = build_mlp_backbone(d_shared, (head_hidden_dim,), 1, activation="gelu", seed=int(seed) + 101)
        self.rain_head = build_mlp_backbone(d_shared, (head_hidden_dim,), 1, activation="gelu", seed=int(seed) + 202)

    def forward(self, x_seq: Tensor, x_cal: Tensor | None = None) -> tuple[Tensor, Tensor]:
        rep = self.shared_encoder.encode(x_seq, x_cal)
        return self.temp_head(rep), self.rain_head(rep)


class TorchMultiTaskSpatiotemporalNet(torch_nn.Module):
    """PyTorch shared spatiotemporal backbone with joint temperature + precipitation heads."""

    def __init__(
        self,
        in_channels: int,
        *,
        st_kind: str = "cnn_gru",
        embed_dim: int = 32,
        hidden_size: int = 32,
        num_heads: int = 4,
        d_ff: int = 64,
        cal_dim: int = 0,
        head_hidden_dim: int = 32,
        dropout_p: float = 0.05,
    ) -> None:
        super().__init__()
        self.st_kind = str(st_kind).lower()
        if self.st_kind == "cnn_transformer":
            self.shared_encoder: torch_nn.Module = TorchSpatiotemporalCNNTransformerNet(
                in_channels, embed_dim=embed_dim, num_heads=num_heads, d_ff=d_ff, cal_dim=cal_dim, head_hidden_dim=None, out_features=embed_dim, dropout_p=dropout_p
            )
        else:
            self.shared_encoder = TorchSpatiotemporalCNNRecurrentNet(
                in_channels, embed_dim=embed_dim, hidden_size=hidden_size, cal_dim=cal_dim, head_hidden_dim=None, out_features=hidden_size, dropout_p=dropout_p
            )
        d_shared = int(self.shared_encoder.temporal_out_dim)
        self.temp_head = torch_nn.Sequential(
            torch_nn.Linear(d_shared, head_hidden_dim),
            torch_nn.GELU(approximate="tanh"),
            torch_nn.Linear(head_hidden_dim, 1),
        )
        self.rain_head = torch_nn.Sequential(
            torch_nn.Linear(d_shared, head_hidden_dim),
            torch_nn.GELU(approximate="tanh"),
            torch_nn.Linear(head_hidden_dim, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_cal: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        rep = self.shared_encoder.encode(x_seq, x_cal)
        return self.temp_head(rep), self.rain_head(rep)


def sync_custom_multitask_spatiotemporal_to_torch(
    custom: MultiTaskSpatiotemporalNet,
    pt: TorchMultiTaskSpatiotemporalNet,
    *,
    dtype: torch.dtype = torch.float64,
) -> None:
    pt.to(dtype=dtype)
    if isinstance(custom.shared_encoder, SpatiotemporalCNNTransformerNet) and isinstance(pt.shared_encoder, TorchSpatiotemporalCNNTransformerNet):
        sync_custom_cnn_transformer_to_torch(custom.shared_encoder, pt.shared_encoder, dtype=dtype)
    else:
        assert isinstance(custom.shared_encoder, SpatiotemporalCNNRecurrentNet) and isinstance(pt.shared_encoder, TorchSpatiotemporalCNNRecurrentNet)
        sync_custom_cnn_recurrent_to_torch(custom.shared_encoder, pt.shared_encoder, dtype=dtype)
    with torch.no_grad():
        for c_h, t_h in ((custom.temp_head, pt.temp_head), (custom.rain_head, pt.rain_head)):
            c_l = [m for m in c_h.modules() if isinstance(m, Linear)]
            t_l = [m for m in t_h.modules() if isinstance(m, torch_nn.Linear)]
            for cm, tm in zip(c_l, t_l):
                tm.weight.copy_(torch.tensor(cm.weight._data.T, dtype=dtype))
                if cm.bias is not None and tm.bias is not None:
                    tm.bias.copy_(torch.tensor(cm.bias._data, dtype=dtype))


def compute_multitask_gradient_diagnostics(
    model: TorchMultiTaskSpatiotemporalNet,
    x_seq: torch.Tensor,
    y_temp_std: torch.Tensor,
    y_rain: torch.Tensor,
    *,
    x_cal: torch.Tensor | None = None,
    lambda_temp: float = 1.0,
    lambda_rain: float = 1.0,
) -> dict[str, float]:
    """Compute per-task shared encoder gradient L2 norms and cosine similarity without mutating state."""
    model.eval()
    shared_params = [p for p in model.shared_encoder.parameters() if p.requires_grad]
    p_temp, p_rain = model(x_seq, x_cal)
    l_temp = float(lambda_temp) * torch_nn.functional.mse_loss(p_temp.reshape(-1), y_temp_std.reshape(-1))
    l_rain = float(lambda_rain) * torch_nn.functional.binary_cross_entropy_with_logits(p_rain.reshape(-1), y_rain.reshape(-1))

    g_t = torch.autograd.grad(l_temp, shared_params, retain_graph=True, allow_unused=True)
    g_r = torch.autograd.grad(l_rain, shared_params, retain_graph=False, allow_unused=True)

    vt = torch.cat([g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for p, g in zip(shared_params, g_t)])
    vr = torch.cat([g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for p, g in zip(shared_params, g_r)])
    nt = float(torch.linalg.vector_norm(vt).item())
    nr = float(torch.linalg.vector_norm(vr).item())
    cos = float(torch.dot(vt, vr).item() / (nt * nr)) if (nt > 1e-12 and nr > 1e-12) else 0.0
    return {
        "temp_shared_grad_norm": nt,
        "rain_shared_grad_norm": nr,
        "shared_grad_cosine_similarity": cos,
        "loss_temp_weighted": float(l_temp.item()),
        "loss_rain_weighted": float(l_rain.item()),
    }


# ---------------------------------------------------------------------------
# 3. Frozen 2023-Weighted Multi-Model Ensemble Helpers (Section 21)
# ---------------------------------------------------------------------------


def fit_frozen_regression_ensemble(
    dev_preds_by_model: dict[str, np.ndarray],
    y_dev: np.ndarray,
) -> dict[str, Any]:
    """Fit constrained non-negative simplex weights strictly on 2023 development predictions."""
    names = list(dev_preds_by_model.keys())
    if len(names) < 2:
        raise ValueError("Ensemble requires >= 2 member predictions.")
    mat = np.column_stack([np.asarray(dev_preds_by_model[k], dtype=np.float64).reshape(-1) for k in names])
    yt = np.asarray(y_dev, dtype=np.float64).reshape(-1)
    k_cnt = len(names)
    w0 = np.full(k_cnt, 1.0 / k_cnt, dtype=np.float64)

    def _mse(w: np.ndarray) -> float:
        diff = mat @ w - yt
        return float(np.mean(diff * diff))

    res = minimize(
        _mse,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k_cnt,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    w_opt = np.clip(np.asarray(res.x if res.success else w0, dtype=np.float64), 0.0, 1.0)
    w_opt = w_opt / max(1e-12, float(np.sum(w_opt)))
    return {
        "member_names": names,
        "equal_weights": {k: float(1.0 / k_cnt) for k in names},
        "constrained_weights": {k: float(w) for k, w in zip(names, w_opt)},
        "dev_2023_equal_rmse": float(root_mean_squared_error(yt, mat @ w0)),
        "dev_2023_weighted_rmse": float(root_mean_squared_error(yt, mat @ w_opt)),
    }


def apply_regression_ensemble(preds_by_model: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Combine frozen regression predictions using pre-fitted weights."""
    total = None
    for name, w in weights.items():
        term = float(w) * np.asarray(preds_by_model[name], dtype=np.float64).reshape(-1)
        total = term if total is None else (total + term)
    assert total is not None
    return total


def fit_frozen_classification_ensemble(
    dev_probs_by_model: dict[str, np.ndarray],
    y_dev: np.ndarray,
) -> dict[str, Any]:
    """Fit probability/logit blend weights and 2023 F1 decision thresholds strictly on 2023 dev."""
    from earthcast.unsupervised_experiments import _select_best_threshold_dev
    names = list(dev_probs_by_model.keys())
    if len(names) < 2:
        raise ValueError("Ensemble requires >= 2 member probability vectors.")
    probs_mat = np.column_stack([np.clip(np.asarray(dev_probs_by_model[k], dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6) for k in names])
    logits_mat = np.log(probs_mat / (1.0 - probs_mat))
    yt = np.asarray(y_dev, dtype=np.int64).reshape(-1)
    k_cnt = len(names)
    w0 = np.full(k_cnt, 1.0 / k_cnt, dtype=np.float64)

    def _bce(w: np.ndarray) -> float:
        p = np.clip(probs_mat @ w, 1e-6, 1.0 - 1e-6)
        return float(-np.mean(yt * np.log(p) + (1.0 - yt) * np.log(1.0 - p)))

    res = minimize(
        _bce,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k_cnt,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
    )
    w_opt = np.clip(np.asarray(res.x if res.success else w0, dtype=np.float64), 0.0, 1.0)
    w_opt = w_opt / max(1e-12, float(np.sum(w_opt)))

    p_eq = probs_mat @ w0
    p_lg = stable_sigmoid(logits_mat @ w0)
    p_wt = probs_mat @ w_opt
    return {
        "member_names": names,
        "equal_weights": {k: float(1.0 / k_cnt) for k in names},
        "constrained_weights": {k: float(w) for k, w in zip(names, w_opt)},
        "equal_prob_thr_2023": float(_select_best_threshold_dev(yt, p_eq)),
        "equal_logit_thr_2023": float(_select_best_threshold_dev(yt, p_lg)),
        "weighted_prob_thr_2023": float(_select_best_threshold_dev(yt, p_wt)),
        "dev_2023_equal_prob_ap": float(average_precision_score(yt, p_eq)),
        "dev_2023_equal_logit_ap": float(average_precision_score(yt, p_lg)),
        "dev_2023_weighted_prob_ap": float(average_precision_score(yt, p_wt)),
    }


def apply_classification_ensemble(
    probs_by_model: dict[str, np.ndarray],
    weights: dict[str, float],
    *,
    space: str = "prob",
) -> np.ndarray:
    """Combine frozen probability predictions in probability space or logit space."""
    total = None
    for name, w in weights.items():
        p = np.clip(np.asarray(probs_by_model[name], dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
        val = np.log(p / (1.0 - p)) if space == "logit" else p
        term = float(w) * val
        total = term if total is None else (total + term)
    assert total is not None
    return stable_sigmoid(total) if space == "logit" else np.clip(total, 1e-6, 1.0 - 1e-6)
