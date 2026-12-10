"""Custom recurrent weather forecasting architectures (RNN, LSTM, GRU) and PyTorch mirrors."""

from __future__ import annotations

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
    half_mse_loss,
    l2_regularization,
    mse_loss,
    sequence_mean,
)
from earthcast.classification_metrics import average_precision_score
from earthcast.metrics import root_mean_squared_error
from earthcast.models.logistic_regression import compute_sample_weights, stable_sigmoid
from earthcast.models.mlp import TargetScaler
from earthcast.nn import (
    GRU,
    LSTM,
    RNN,
    Dropout,
    LayerNorm,
    Linear,
    Module,
    Trainer,
    build_mlp_backbone,
    load_inference_checkpoint,
    make_scheduler,
    predict_batched,
    save_inference_checkpoint,
)
from earthcast.optimization import Adam, Optimizer


def _build_custom_head(
    in_dim: int,
    head_hidden_dim: int | None,
    out_features: int,
    *,
    dropout_p: float,
    seed: int,
) -> Module:
    hidden = (int(head_hidden_dim),) if head_hidden_dim is not None else ()
    return build_mlp_backbone(
        int(in_dim),
        hidden,
        int(out_features),
        activation="relu",
        init_method="he_normal",
        dropout_p=float(dropout_p),
        seed=int(seed),
    )


class RecurrentEncoderNet(Module):
    """Sequence-to-one custom NumPy recurrent forecasting network (RNN / LSTM / GRU)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        out_features: int = 1,
        *,
        cell_type: str = "gru",
        num_layers: int = 1,
        aggregation: str = "last",
        head_hidden_dim: int | None = 32,
        dropout_p: float = 0.0,
        use_layernorm: bool = True,
        nonlinearity: str = "tanh",
        forget_bias: float = 1.0,
        input_init: str = "xavier_uniform",
        recurrent_init: str = "orthogonal",
        truncate_steps: int | None = None,
        bias: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__()
        ck = str(cell_type).lower()
        if ck not in ("rnn", "lstm", "gru"):
            raise ValueError(f"cell_type must be 'rnn', 'lstm', or 'gru'; got {cell_type!r}.")
        ag = str(aggregation).lower()
        if ag not in ("last", "mean", "last_mean"):
            raise ValueError(f"aggregation must be 'last', 'mean', or 'last_mean'; got {aggregation!r}.")

        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.out_features = int(out_features)
        self.cell_type = ck
        self.num_layers = int(num_layers)
        self.aggregation = ag
        self.head_hidden_dim = head_hidden_dim
        self.dropout_p = float(dropout_p)
        self.use_layernorm = bool(use_layernorm)
        self.nonlinearity = str(nonlinearity)
        self.forget_bias = float(forget_bias)
        self.input_init = str(input_init)
        self.recurrent_init = str(recurrent_init)
        self.truncate_steps = truncate_steps
        self.use_bias = bool(bias)
        self.seed = int(seed)

        if ck == "rnn":
            self.encoder: Module = RNN(
                self.input_size,
                self.hidden_size,
                num_layers=self.num_layers,
                bias=self.use_bias,
                batch_first=True,
                dropout=self.dropout_p,
                nonlinearity=self.nonlinearity,
                input_init=self.input_init,
                recurrent_init=self.recurrent_init,
                truncate_steps=self.truncate_steps,
                seed=self.seed,
            )
        elif ck == "lstm":
            self.encoder = LSTM(
                self.input_size,
                self.hidden_size,
                num_layers=self.num_layers,
                bias=self.use_bias,
                batch_first=True,
                dropout=self.dropout_p,
                forget_bias=self.forget_bias,
                input_init=self.input_init,
                recurrent_init=self.recurrent_init,
                truncate_steps=self.truncate_steps,
                seed=self.seed,
            )
        else:
            self.encoder = GRU(
                self.input_size,
                self.hidden_size,
                num_layers=self.num_layers,
                bias=self.use_bias,
                batch_first=True,
                dropout=self.dropout_p,
                input_init=self.input_init,
                recurrent_init=self.recurrent_init,
                truncate_steps=self.truncate_steps,
                seed=self.seed,
            )

        agg_dim = self.hidden_size * (2 if self.aggregation == "last_mean" else 1)
        self.norm: LayerNorm | None = LayerNorm(agg_dim) if self.use_layernorm else None
        self.agg_dropout: Dropout | None = (
            Dropout(self.dropout_p, seed=self.seed + 71) if self.dropout_p > 0.0 else None
        )
        self.head = _build_custom_head(
            agg_dim,
            self.head_hidden_dim,
            self.out_features,
            dropout_p=self.dropout_p,
            seed=self.seed + 313,
        )

    def encode(self, x: Tensor, hx: Any | None = None) -> Tensor:
        """Encode ``(B, L, F)`` sequence into an aggregated ``(B, D)`` temporal representation."""
        if self.cell_type == "lstm":
            seq_out, (h_n, _) = self.encoder(x, hx)
        else:
            seq_out, h_n = self.encoder(x, hx)
        last_h = h_n[-1]
        if self.aggregation == "last":
            feat = last_h
        elif self.aggregation == "mean":
            feat = sequence_mean(seq_out, axis=1)
        else:
            feat = concatenate([last_h, sequence_mean(seq_out, axis=1)], axis=1)
        if self.norm is not None:
            feat = self.norm(feat)
        if self.agg_dropout is not None:
            feat = self.agg_dropout(feat)
        return feat

    def forward(self, x: Tensor, hx: Any | None = None) -> Tensor:
        return self.head(self.encode(x, hx))

    def reset_states(self) -> None:
        if hasattr(self.encoder, "reset_states"):
            self.encoder.reset_states()


class TorchRecurrentNet(torch_nn.Module):
    """Exact PyTorch counterpart to ``RecurrentEncoderNet`` for fast float32 training & float64 parity."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        out_features: int = 1,
        *,
        cell_type: str = "gru",
        num_layers: int = 1,
        aggregation: str = "last",
        head_hidden_dim: int | None = 32,
        dropout_p: float = 0.0,
        use_layernorm: bool = True,
        nonlinearity: str = "tanh",
        bias: bool = True,
    ) -> None:
        super().__init__()
        ck = str(cell_type).lower()
        ag = str(aggregation).lower()
        if ck not in ("rnn", "lstm", "gru"):
            raise ValueError(f"Unsupported cell_type {cell_type!r}.")
        if ag not in ("last", "mean", "last_mean"):
            raise ValueError(f"Unsupported aggregation {aggregation!r}.")
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.out_features = int(out_features)
        self.cell_type = ck
        self.num_layers = int(num_layers)
        self.aggregation = ag
        self.use_layernorm = bool(use_layernorm)
        self.dropout_p = float(dropout_p)

        inter_drop = float(dropout_p) if self.num_layers > 1 else 0.0
        if ck == "rnn":
            self.encoder: torch_nn.Module = torch_nn.RNN(
                self.input_size,
                self.hidden_size,
                num_layers=self.num_layers,
                nonlinearity=str(nonlinearity).lower(),
                bias=bool(bias),
                batch_first=True,
                dropout=inter_drop,
            )
        elif ck == "lstm":
            self.encoder = torch_nn.LSTM(
                self.input_size,
                self.hidden_size,
                num_layers=self.num_layers,
                bias=bool(bias),
                batch_first=True,
                dropout=inter_drop,
            )
        else:
            self.encoder = torch_nn.GRU(
                self.input_size,
                self.hidden_size,
                num_layers=self.num_layers,
                bias=bool(bias),
                batch_first=True,
                dropout=inter_drop,
            )

        agg_dim = self.hidden_size * (2 if ag == "last_mean" else 1)
        self.norm: torch_nn.LayerNorm | None = torch_nn.LayerNorm(agg_dim) if use_layernorm else None
        self.agg_dropout: torch_nn.Dropout | None = (
            torch_nn.Dropout(float(dropout_p)) if float(dropout_p) > 0.0 else None
        )
        head_layers: list[torch_nn.Module] = []
        cur_dim = agg_dim
        if head_hidden_dim is not None:
            head_layers.append(torch_nn.Linear(cur_dim, int(head_hidden_dim)))
            head_layers.append(torch_nn.ReLU())
            if float(dropout_p) > 0.0:
                head_layers.append(torch_nn.Dropout(float(dropout_p)))
            cur_dim = int(head_hidden_dim)
        head_layers.append(torch_nn.Linear(cur_dim, int(out_features)))
        self.head = torch_nn.Sequential(*head_layers)

    def encode(self, x: torch.Tensor, hx: Any | None = None) -> torch.Tensor:
        if self.cell_type == "lstm":
            seq_out, (h_n, _) = self.encoder(x, hx)
        else:
            seq_out, h_n = self.encoder(x, hx)
        last_h = h_n[-1]
        if self.aggregation == "last":
            feat = last_h
        elif self.aggregation == "mean":
            feat = seq_out.mean(dim=1)
        else:
            feat = torch.cat([last_h, seq_out.mean(dim=1)], dim=1)
        if self.norm is not None:
            feat = self.norm(feat)
        if self.agg_dropout is not None:
            feat = self.agg_dropout(feat)
        return feat

    def forward(self, x: torch.Tensor, hx: Any | None = None) -> torch.Tensor:
        return self.head(self.encode(x, hx))


def sync_custom_recurrent_to_torch(
    custom_net: RecurrentEncoderNet,
    torch_net: TorchRecurrentNet,
    *,
    dtype: torch.dtype = torch.float64,
) -> None:
    """Copy parameters strictly from ``RecurrentEncoderNet`` into ``TorchRecurrentNet`` (accounting for transpose)."""
    torch_net.to(dtype=dtype)
    with torch.no_grad():
        for l_idx in range(custom_net.num_layers):
            cell = custom_net.encoder.cells[l_idx]
            getattr(torch_net.encoder, f"weight_ih_l{l_idx}").copy_(
                torch.tensor(cell.weight_ih._data.T, dtype=dtype)
            )
            getattr(torch_net.encoder, f"weight_hh_l{l_idx}").copy_(
                torch.tensor(cell.weight_hh._data.T, dtype=dtype)
            )
            if cell.use_bias and cell.bias_ih is not None and cell.bias_hh is not None:
                getattr(torch_net.encoder, f"bias_ih_l{l_idx}").copy_(
                    torch.tensor(cell.bias_ih._data, dtype=dtype)
                )
                getattr(torch_net.encoder, f"bias_hh_l{l_idx}").copy_(
                    torch.tensor(cell.bias_hh._data, dtype=dtype)
                )

        if custom_net.norm is not None and torch_net.norm is not None:
            assert custom_net.norm.weight is not None and custom_net.norm.bias is not None
            torch_net.norm.weight.copy_(torch.tensor(custom_net.norm.weight._data, dtype=dtype))
            torch_net.norm.bias.copy_(torch.tensor(custom_net.norm.bias._data, dtype=dtype))

        c_linears = [m for m in custom_net.head.modules() if isinstance(m, Linear)]
        t_linears = [m for m in torch_net.head.modules() if isinstance(m, torch_nn.Linear)]
        if len(c_linears) != len(t_linears):
            raise ValueError(f"Head Linear layer count mismatch: {len(c_linears)} != {len(t_linears)}.")
        for cm, tm in zip(c_linears, t_linears):
            tm.weight.copy_(torch.tensor(cm.weight._data.T, dtype=dtype))
            if cm.bias is not None and tm.bias is not None:
                tm.bias.copy_(torch.tensor(cm.bias._data, dtype=dtype))


class _BaseRecurrentRegressor:
    cell_type: str = "gru"

    def __init__(
        self,
        *,
        hidden_size: int = 64,
        num_layers: int = 1,
        aggregation: str = "last",
        head_hidden_dim: int | None = 32,
        dropout_p: float = 0.0,
        use_layernorm: bool = True,
        nonlinearity: str = "tanh",
        forget_bias: float = 1.0,
        truncate_steps: int | None = None,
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
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.aggregation = str(aggregation)
        self.head_hidden_dim = head_hidden_dim
        self.dropout_p = float(dropout_p)
        self.use_layernorm = bool(use_layernorm)
        self.nonlinearity = str(nonlinearity)
        self.forget_bias = float(forget_bias)
        self.truncate_steps = truncate_steps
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

        self.network_: RecurrentEncoderNet | None = None
        self.target_scaler_: TargetScaler = TargetScaler()
        self.input_size_: int | None = None
        self.feature_names_: tuple[str, ...] = ()
        self.fit_summary_: dict[str, Any] = {}

    def _build_loss_fn(self):
        base_fn = half_mse_loss if self.loss_type == "half_mse" else mse_loss

        def _loss(preds: Tensor, targets: np.ndarray) -> Tensor:
            total = base_fn(preds.reshape(-1), targets)
            if self.l2_lambda > 0.0 and self.network_ is not None:
                weights = [p for p in self.network_.parameters() if p.ndim >= 2]
                if weights:
                    total = total + l2_regularization(weights, self.l2_lambda)
            return total

        return _loss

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
        self.feature_names_ = (
            tuple(str(c) for c in feature_names)
            if feature_names is not None
            else tuple(f"ch_{i}" for i in range(self.input_size_))
        )
        self.network_ = RecurrentEncoderNet(
            self.input_size_,
            self.hidden_size,
            1,
            cell_type=self.cell_type,
            num_layers=self.num_layers,
            aggregation=self.aggregation,
            head_hidden_dim=self.head_hidden_dim,
            dropout_p=self.dropout_p,
            use_layernorm=self.use_layernorm,
            nonlinearity=self.nonlinearity,
            forget_bias=self.forget_bias,
            truncate_steps=self.truncate_steps,
            seed=self.seed,
        )

        y_tr_target = (
            y_tr_arr - np.asarray(baseline_train, dtype=np.float64).reshape(-1)
            if (self.residual_mode and baseline_train is not None)
            else y_tr_arr
        )
        if self.scale_target:
            self.target_scaler_.fit(y_tr_target)
        else:
            self.target_scaler_.mean_, self.target_scaler_.scale_, self.target_scaler_.fitted_ = 0.0, 1.0, True
        y_tr_scaled = self.target_scaler_.transform(y_tr_target)

        y_dev_scaled = None
        eval_metric_fn = None
        if X_dev is not None and y_dev is not None:
            y_dv_arr = np.asarray(y_dev, dtype=np.float64).reshape(-1)
            b_dv = np.asarray(baseline_dev, dtype=np.float64).reshape(-1) if (self.residual_mode and baseline_dev is not None) else None
            y_dv_target = y_dv_arr - b_dv if b_dv is not None else y_dv_arr
            y_dev_scaled = self.target_scaler_.transform(y_dv_target)

            def _dev_rmse(_y: np.ndarray, raw: np.ndarray) -> float:
                pred = self.target_scaler_.inverse_transform(raw.reshape(-1))
                if b_dv is not None:
                    pred = pred + b_dv
                return float(root_mean_squared_error(y_dv_arr, pred))

            eval_metric_fn = _dev_rmse

        sched = make_scheduler(self.optimizer, self.scheduler_config) if self.scheduler_config else None
        trainer = Trainer(
            self.network_,
            self.optimizer,
            self._build_loss_fn(),
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            seed=self.seed,
            patience=self.patience,
            min_delta=self.min_delta,
            monitor_mode="min",
            max_grad_norm=self.max_grad_norm,
            scheduler=sched,
        )
        self.fit_summary_ = trainer.fit(
            X_tr, y_tr_scaled, X_dev=X_dev, y_dev=y_dev_scaled, eval_metric_fn=eval_metric_fn
        )
        return self

    def predict(
        self,
        X: np.ndarray,
        *,
        baseline: np.ndarray | None = None,
        batch_size: int = 512,
    ) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before predict().")
        raw = predict_batched(self.network_, X, batch_size=batch_size).reshape(-1)
        pred = self.target_scaler_.inverse_transform(raw)
        if self.residual_mode and baseline is not None:
            pred = pred + np.asarray(baseline, dtype=np.float64).reshape(-1)
        return pred.astype(np.float64)

    def parameter_count(self) -> int:
        if self.network_ is None:
            raise RuntimeError("Network not built.")
        return self.network_.parameter_count()

    def architecture_spec(self) -> dict[str, Any]:
        return {
            "model_class": type(self).__name__,
            "cell_type": self.cell_type,
            "input_size": self.input_size_,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "aggregation": self.aggregation,
            "head_hidden_dim": self.head_hidden_dim,
            "dropout_p": self.dropout_p,
            "use_layernorm": self.use_layernorm,
            "nonlinearity": self.nonlinearity,
            "forget_bias": self.forget_bias,
            "residual_mode": self.residual_mode,
        }

    def save_checkpoint(self, base_path: Path | str) -> tuple[Path, Path]:
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before save_checkpoint().")
        return save_inference_checkpoint(
            base_path,
            model=self.network_,
            architecture=self.architecture_spec(),
            feature_ordering=self.feature_names_,
            target_scaler_state=self.target_scaler_.to_state(),
            target_definition={"name": "target_temperature_24h", "unit": "degC", "residual_mode": self.residual_mode},
            seed=self.seed,
        )

    @classmethod
    def load_checkpoint(cls, base_path: Path | str) -> tuple[Any, dict[str, Any]]:
        loaded = load_inference_checkpoint(base_path)
        meta = loaded["metadata"]
        arch = meta["architecture"]
        obj = cls(
            hidden_size=int(arch["hidden_size"]),
            num_layers=int(arch["num_layers"]),
            aggregation=str(arch["aggregation"]),
            head_hidden_dim=arch["head_hidden_dim"],
            dropout_p=float(arch["dropout_p"]),
            use_layernorm=bool(arch["use_layernorm"]),
            nonlinearity=str(arch.get("nonlinearity", "tanh")),
            forget_bias=float(arch.get("forget_bias", 1.0)),
            residual_mode=bool(arch["residual_mode"]),
            seed=int(meta["seed"]) if meta.get("seed") is not None else 42,
        )
        obj.input_size_ = int(arch["input_size"])
        obj.feature_names_ = tuple(meta["feature_ordering"])
        obj.network_ = RecurrentEncoderNet(
            obj.input_size_,
            obj.hidden_size,
            1,
            cell_type=obj.cell_type,
            num_layers=obj.num_layers,
            aggregation=obj.aggregation,
            head_hidden_dim=obj.head_hidden_dim,
            dropout_p=obj.dropout_p,
            use_layernorm=obj.use_layernorm,
            nonlinearity=obj.nonlinearity,
            forget_bias=obj.forget_bias,
            seed=obj.seed,
        )
        obj.network_.load_state_dict(loaded["state_dict"], strict=True)
        if meta.get("target_scaler_state") is not None:
            obj.target_scaler_ = TargetScaler.from_state(meta["target_scaler_state"])
        obj.network_.eval()
        return obj, meta


class _BaseRecurrentClassifier:
    cell_type: str = "gru"

    def __init__(
        self,
        *,
        hidden_size: int = 64,
        num_layers: int = 1,
        aggregation: str = "last",
        head_hidden_dim: int | None = 32,
        dropout_p: float = 0.0,
        use_layernorm: bool = True,
        nonlinearity: str = "tanh",
        forget_bias: float = 1.0,
        truncate_steps: int | None = None,
        l2_lambda: float = 0.0,
        class_weight: str | dict[int, float] | None = None,
        threshold: float = 0.5,
        optimizer: Optimizer | None = None,
        batch_size: int | None = 64,
        max_epochs: int = 15,
        patience: int | None = 4,
        min_delta: float = 1e-4,
        seed: int = 42,
        max_grad_norm: float | None = 2.0,
        scheduler_config: dict[str, Any] | None = None,
    ) -> None:
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.aggregation = str(aggregation)
        self.head_hidden_dim = head_hidden_dim
        self.dropout_p = float(dropout_p)
        self.use_layernorm = bool(use_layernorm)
        self.nonlinearity = str(nonlinearity)
        self.forget_bias = float(forget_bias)
        self.truncate_steps = truncate_steps
        self.l2_lambda = float(l2_lambda)
        self.class_weight = class_weight
        self.threshold = float(threshold)
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=0.002)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.patience = patience
        self.min_delta = float(min_delta)
        self.seed = int(seed)
        self.max_grad_norm = max_grad_norm
        self.scheduler_config = dict(scheduler_config) if scheduler_config is not None else None

        self.network_: RecurrentEncoderNet | None = None
        self.input_size_: int | None = None
        self.feature_names_: tuple[str, ...] = ()
        self.fit_summary_: dict[str, Any] = {}

    def _build_loss_fn(self):
        def _loss(preds: Tensor, targets: np.ndarray, *, sample_weights: np.ndarray | None = None) -> Tensor:
            total = binary_cross_entropy_with_logits(preds.reshape(-1), targets, sample_weights=sample_weights)
            if self.l2_lambda > 0.0 and self.network_ is not None:
                weights = [p for p in self.network_.parameters() if p.ndim >= 2]
                if weights:
                    total = total + l2_regularization(weights, self.l2_lambda)
            return total

        return _loss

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
        y_tr_int = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if X_tr.ndim != 3 or len(y_tr_int) != X_tr.shape[0]:
            raise ValueError("X_train must be 3D (B, L, F) matching y_train sample count.")
        self.input_size_ = int(X_tr.shape[2])
        self.feature_names_ = (
            tuple(str(c) for c in feature_names)
            if feature_names is not None
            else tuple(f"ch_{i}" for i in range(self.input_size_))
        )
        self.network_ = RecurrentEncoderNet(
            self.input_size_,
            self.hidden_size,
            1,
            cell_type=self.cell_type,
            num_layers=self.num_layers,
            aggregation=self.aggregation,
            head_hidden_dim=self.head_hidden_dim,
            dropout_p=self.dropout_p,
            use_layernorm=self.use_layernorm,
            nonlinearity=self.nonlinearity,
            forget_bias=self.forget_bias,
            truncate_steps=self.truncate_steps,
            seed=self.seed,
        )

        sw_tr = compute_sample_weights(y_tr_int, self.class_weight) if self.class_weight is not None else None
        sw_dv = None
        y_dv_float = None
        eval_metric_fn = None
        if X_dev is not None and y_dev is not None:
            y_dv_int = np.asarray(y_dev, dtype=np.int64).reshape(-1)
            y_dv_float = y_dv_int.astype(np.float64)
            if self.class_weight is not None:
                sw_dv = compute_sample_weights(y_dv_int, self.class_weight)

            def _dev_ap(_y: np.ndarray, raw_logits: np.ndarray) -> float:
                return float(average_precision_score(y_dv_int, stable_sigmoid(raw_logits.reshape(-1))))

            eval_metric_fn = _dev_ap

        sched = make_scheduler(self.optimizer, self.scheduler_config) if self.scheduler_config else None
        trainer = Trainer(
            self.network_,
            self.optimizer,
            self._build_loss_fn(),
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            seed=self.seed,
            patience=self.patience,
            min_delta=self.min_delta,
            monitor_mode="max",
            max_grad_norm=self.max_grad_norm,
            scheduler=sched,
        )
        self.fit_summary_ = trainer.fit(
            X_tr,
            y_tr_int.astype(np.float64),
            X_dev=X_dev,
            y_dev=y_dv_float,
            eval_metric_fn=eval_metric_fn,
            sample_weights=sw_tr,
            dev_sample_weights=sw_dv,
        )
        return self

    def predict_logits(self, X: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before predict_logits().")
        return predict_batched(self.network_, X, batch_size=batch_size).reshape(-1).astype(np.float64)

    def predict_proba(self, X: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        return stable_sigmoid(self.predict_logits(X, batch_size=batch_size))

    def predict(self, X: np.ndarray, *, threshold: float | None = None, batch_size: int = 512) -> np.ndarray:
        thr = self.threshold if threshold is None else float(threshold)
        return (self.predict_proba(X, batch_size=batch_size) >= thr).astype(np.int64)

    def parameter_count(self) -> int:
        if self.network_ is None:
            raise RuntimeError("Network not built.")
        return self.network_.parameter_count()

    def architecture_spec(self) -> dict[str, Any]:
        return {
            "model_class": type(self).__name__,
            "cell_type": self.cell_type,
            "input_size": self.input_size_,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "aggregation": self.aggregation,
            "head_hidden_dim": self.head_hidden_dim,
            "dropout_p": self.dropout_p,
            "use_layernorm": self.use_layernorm,
            "nonlinearity": self.nonlinearity,
            "forget_bias": self.forget_bias,
            "class_weight": self.class_weight,
        }

    def save_checkpoint(self, base_path: Path | str) -> tuple[Path, Path]:
        if self.network_ is None:
            raise RuntimeError("Model must be fitted before save_checkpoint().")
        return save_inference_checkpoint(
            base_path,
            model=self.network_,
            architecture=self.architecture_spec(),
            feature_ordering=self.feature_names_,
            target_definition={"name": "target_rain_24h", "horizon_hours": 24, "rain_threshold_mm": 1.0},
            threshold=self.threshold,
            seed=self.seed,
        )

    @classmethod
    def load_checkpoint(cls, base_path: Path | str) -> tuple[Any, dict[str, Any]]:
        loaded = load_inference_checkpoint(base_path)
        meta = loaded["metadata"]
        arch = meta["architecture"]
        obj = cls(
            hidden_size=int(arch["hidden_size"]),
            num_layers=int(arch["num_layers"]),
            aggregation=str(arch["aggregation"]),
            head_hidden_dim=arch["head_hidden_dim"],
            dropout_p=float(arch["dropout_p"]),
            use_layernorm=bool(arch["use_layernorm"]),
            nonlinearity=str(arch.get("nonlinearity", "tanh")),
            forget_bias=float(arch.get("forget_bias", 1.0)),
            class_weight=arch.get("class_weight"),
            threshold=float(meta["threshold"]) if meta.get("threshold") is not None else 0.5,
            seed=int(meta["seed"]) if meta.get("seed") is not None else 42,
        )
        obj.input_size_ = int(arch["input_size"])
        obj.feature_names_ = tuple(meta["feature_ordering"])
        obj.network_ = RecurrentEncoderNet(
            obj.input_size_,
            obj.hidden_size,
            1,
            cell_type=obj.cell_type,
            num_layers=obj.num_layers,
            aggregation=obj.aggregation,
            head_hidden_dim=obj.head_hidden_dim,
            dropout_p=obj.dropout_p,
            use_layernorm=obj.use_layernorm,
            nonlinearity=obj.nonlinearity,
            forget_bias=obj.forget_bias,
            seed=obj.seed,
        )
        obj.network_.load_state_dict(loaded["state_dict"], strict=True)
        obj.network_.eval()
        return obj, meta


class RNNRegressor(_BaseRecurrentRegressor):
    cell_type = "rnn"


class LSTMRegressor(_BaseRecurrentRegressor):
    cell_type = "lstm"


class GRURegressor(_BaseRecurrentRegressor):
    cell_type = "gru"


class RNNClassifier(_BaseRecurrentClassifier):
    cell_type = "rnn"


class LSTMClassifier(_BaseRecurrentClassifier):
    cell_type = "lstm"


class GRUClassifier(_BaseRecurrentClassifier):
    cell_type = "gru"
