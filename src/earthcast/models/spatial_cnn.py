"""Spatial CNN architectures, receptive-field analysis, crop/static scaling helpers, and PyTorch mirrors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn as torch_nn

from earthcast.autodiff import (
    Tensor,
    binary_cross_entropy_with_logits,
    half_mse_loss,
    l2_regularization,
    mse_loss,
)
from earthcast.classification_metrics import average_precision_score
from earthcast.metrics import root_mean_squared_error
from earthcast.models.logistic_regression import compute_sample_weights, stable_sigmoid
from earthcast.models.mlp import TargetScaler
from earthcast.nn import (
    BatchNorm2d,
    Conv2d,
    Dropout,
    Flatten,
    GELU,
    Identity,
    Linear,
    MaxPool2d,
    Module,
    ReLU,
    Sequential,
    SiLU,
    SpatialAggregator,
    SpatialResidualBlock,
    Tanh,
    Trainer,
    build_mlp_backbone,
    load_inference_checkpoint,
    make_activation,
    make_scheduler,
    predict_batched,
    save_inference_checkpoint,
)
from earthcast.optimization import Adam, Optimizer
from earthcast.regional.grid import RegionalGridConfig


@dataclass
class StaticFeatureScaler:
    """Reproducible geographic scaling for ``(3, H, W)`` static channels ``(lat, lon, elev_m)``.

    Latitude and longitude are scaled as bounded relative offsets from the grid center
    ``[-1, 1]``, while elevation is z-score standardized using verified training-region
    grid statistics so all static channels share the ``O(1)`` scale of standardized weather inputs.
    """

    center_lat: float = 37.00
    center_lon: float = 30.75
    lat_half_span: float = 1.0
    lon_half_span: float = 1.0
    elev_mean: float = 0.0
    elev_std: float = 1.0
    fitted_: bool = False

    def fit(self, static_hw: np.ndarray, grid: RegionalGridConfig) -> "StaticFeatureScaler":
        st = np.asarray(static_hw, dtype=np.float64)
        if st.ndim != 3 or st.shape[0] < 3:
            raise ValueError(f"Expected static_hw shape (3, H, W); got {st.shape}.")
        if not np.isfinite(st[:3]).all():
            raise ValueError("Static features contain NaN or infinite values.")
        self.center_lat = float(grid.center_lat)
        self.center_lon = float(grid.center_lon)
        self.lat_half_span = max(1e-6, float(np.max(np.abs(st[0] - self.center_lat))))
        self.lon_half_span = max(1e-6, float(np.max(np.abs(st[1] - self.center_lon))))
        elev = st[2]
        self.elev_mean = float(np.mean(elev))
        elev_std = float(np.std(elev, ddof=0))
        self.elev_std = elev_std if elev_std > 1e-6 else 1.0
        self.fitted_ = True
        return self

    def transform(self, static_hw: np.ndarray, *, dtype: np.dtype[Any] | type = np.float32) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("StaticFeatureScaler must be fitted before transform.")
        st = np.asarray(static_hw, dtype=np.float64)
        out = np.empty_like(st[:3], dtype=np.float64)
        out[0] = (st[0] - self.center_lat) / self.lat_half_span
        out[1] = (st[1] - self.center_lon) / self.lon_half_span
        out[2] = (st[2] - self.elev_mean) / self.elev_std
        return out.astype(dtype, copy=False)

    def to_state(self) -> dict[str, Any]:
        return {
            "center_lat": self.center_lat,
            "center_lon": self.center_lon,
            "lat_half_span": self.lat_half_span,
            "lon_half_span": self.lon_half_span,
            "elev_mean": self.elev_mean,
            "elev_std": self.elev_std,
            "fitted": self.fitted_,
        }


def extract_spatial_crop(X: np.ndarray, crop_size: int) -> np.ndarray:
    """Extract centered ``(crop_size, crop_size)`` crop from ``(..., H, W)`` preserving target center."""
    arr = np.asarray(X)
    if arr.ndim < 2:
        raise ValueError(f"Expected >= 2D trailing spatial array; got shape {arr.shape}.")
    h, w = int(arr.shape[-2]), int(arr.shape[-1])
    cs = int(crop_size)
    if cs < 1 or cs % 2 != 1 or cs > h or cs > w:
        raise ValueError(f"crop_size must be positive odd integer <= min({h}, {w}); got {crop_size}.")
    if cs == h and cs == w:
        return arr
    r0 = (h // 2) - (cs // 2)
    c0 = (w // 2) - (cs // 2)
    return arr[..., r0 : r0 + cs, c0 : c0 + cs]


def compute_receptive_field(
    layer_specs: Sequence[dict[str, Any] | tuple[int, int, int]],
    *,
    input_height: int = 9,
    input_width: int = 9,
) -> dict[str, Any]:
    """Compute exact theoretical receptive field, jump, and grid coverage for stacked 2D layers."""
    rf_h, rf_w = 1, 1
    jump_h, jump_w = 1, 1
    cur_h, cur_w = int(input_height), int(input_width)
    trace: list[dict[str, Any]] = []

    for idx, raw_spec in enumerate(layer_specs):
        if isinstance(raw_spec, tuple):
            k_v, s_v, d_v = int(raw_spec[0]), int(raw_spec[1]), int(raw_spec[2])
            spec: dict[str, Any] = {"kernel_size": k_v, "stride": s_v, "dilation": d_v, "padding": (d_v * (k_v - 1)) // 2}
        else:
            spec = raw_spec
        k = spec.get("kernel_size", 3)
        k_h, k_w = (int(k), int(k)) if isinstance(k, int) else (int(k[0]), int(k[1]))
        s = spec.get("stride", 1)
        s_h, s_w = (int(s), int(s)) if isinstance(s, int) else (int(s[0]), int(s[1]))
        p = spec.get("padding", 0)
        p_h, p_w = (int(p), int(p)) if isinstance(p, int) else (int(p[0]), int(p[1]))
        d = spec.get("dilation", 1)
        d_h, d_w = (int(d), int(d)) if isinstance(d, int) else (int(d[0]), int(d[1]))

        eff_kh = d_h * (k_h - 1) + 1
        eff_kw = d_w * (k_w - 1) + 1
        rf_h = rf_h + (eff_kh - 1) * jump_h
        rf_w = rf_w + (eff_kw - 1) * jump_w
        jump_h *= s_h
        jump_w *= s_w
        cur_h = (cur_h + 2 * p_h - eff_kh) // s_h + 1
        cur_w = (cur_w + 2 * p_w - eff_kw) // s_w + 1
        cov_frac = float(min(rf_h, input_height) * min(rf_w, input_width)) / float(input_height * input_width)
        trace.append(
            {
                "layer_index": idx,
                "name": spec.get("name", f"layer_{idx}"),
                "kernel_size": [k_h, k_w],
                "stride": [s_h, s_w],
                "padding": [p_h, p_w],
                "dilation": [d_h, d_w],
                "receptive_field": [rf_h, rf_w],
                "jump": [jump_h, jump_w],
                "output_spatial_shape": [cur_h, cur_w],
                "grid_coverage_fraction": cov_frac,
            }
        )

    return {
        "input_shape": [int(input_height), int(input_width)],
        "receptive_field": int(rf_h),
        "final_receptive_field": [rf_h, rf_w],
        "final_jump": [jump_h, jump_w],
        "final_spatial_shape": [cur_h, cur_w],
        "effective_grid_coverage_fraction": float(min(rf_h, input_height) * min(rf_w, input_width))
        / float(input_height * input_width),
        "layers": trace,
    }


class SpatialCNNNet(Module):
    """Reusable custom EarthCast Spatial CNN module supporting multiple architecture families."""

    def __init__(
        self,
        in_channels: int,
        spatial_height: int,
        spatial_width: int,
        *,
        out_features: int = 1,
        architecture: str = "small_cnn",
        conv_channels: Sequence[int] = (16, 32),
        kernel_size: int = 3,
        activation: str = "relu",
        use_batchnorm: bool = False,
        aggregation: str = "center",
        head_hidden_dim: int | None = 32,
        dropout_p: float = 0.0,
        init_method: str = "he_normal",
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.spatial_height = int(spatial_height)
        self.spatial_width = int(spatial_width)
        self.out_features = int(out_features)
        self.architecture = str(architecture).lower()
        self.conv_channels = tuple(int(c) for c in conv_channels)
        self.kernel_size = int(kernel_size)
        self.activation_name = str(activation).lower()
        self.use_batchnorm = bool(use_batchnorm)
        self.aggregation_mode = str(aggregation).lower()
        self.head_hidden_dim = int(head_hidden_dim) if head_hidden_dim is not None else None
        self.dropout_p = float(dropout_p)
        self.init_method = str(init_method).lower()
        self.seed = int(seed)

        if self.architecture == "center_mlp":
            self.features: Module = Flatten(start_dim=1)
            rep_dim = self.in_channels * self.spatial_height * self.spatial_width
            self.aggregator: Module = Identity()
            self.head = build_mlp_backbone(
                rep_dim,
                (self.head_hidden_dim,) if self.head_hidden_dim else (),
                self.out_features,
                activation=self.activation_name,
                init_method=self.init_method,
                dropout_p=self.dropout_p,
                seed=self.seed,
            )
            self._last_conv_channels = self.in_channels
            self._feat_h = self.spatial_height
            self._feat_w = self.spatial_width
            return

        if self.kernel_size % 2 != 1 or self.kernel_size < 1:
            raise ValueError(f"kernel_size must be a positive odd integer; got {self.kernel_size}.")
        pad = self.kernel_size // 2

        blocks: list[Module] = []
        cur_c = self.in_channels
        if self.architecture == "residual_cnn":
            stem_c = self.conv_channels[0] if self.conv_channels else 16
            blocks.append(
                Conv2d(
                    cur_c,
                    stem_c,
                    self.kernel_size,
                    padding=pad,
                    bias=not self.use_batchnorm,
                    init_method=self.init_method,
                    seed=self.seed,
                )
            )
            if self.use_batchnorm:
                blocks.append(BatchNorm2d(stem_c))
            blocks.append(make_activation(self.activation_name))
            cur_c = stem_c
            res_targets = self.conv_channels[1:] if len(self.conv_channels) > 1 else (stem_c,)
            for b_idx, out_c in enumerate(res_targets):
                blocks.append(
                    SpatialResidualBlock(
                        cur_c,
                        out_c,
                        kernel_size=self.kernel_size,
                        activation=self.activation_name,
                        use_batchnorm=self.use_batchnorm,
                        init_method=self.init_method,
                        seed=self.seed + (b_idx + 1) * 101,
                    )
                )
                cur_c = out_c
        elif self.architecture in ("small_cnn", "norm_cnn", "deep_cnn"):
            bn_flag = self.use_batchnorm or (self.architecture == "norm_cnn")
            ch_list = self.conv_channels
            if self.architecture == "deep_cnn" and len(ch_list) < 3:
                ch_list = (16, 32, 64)
            for idx, out_c in enumerate(ch_list):
                blocks.append(
                    Conv2d(
                        cur_c,
                        out_c,
                        self.kernel_size,
                        padding=pad,
                        bias=not bn_flag,
                        init_method=self.init_method,
                        seed=self.seed + idx * 101,
                    )
                )
                if bn_flag:
                    blocks.append(BatchNorm2d(out_c))
                blocks.append(make_activation(self.activation_name))
                cur_c = out_c
        else:
            raise ValueError(
                f"Unsupported SpatialCNN architecture {architecture!r}; expected one of "
                "('center_mlp', 'small_cnn', 'norm_cnn', 'deep_cnn', 'residual_cnn')."
            )

        self.features = Sequential(*blocks)
        self._last_conv_channels = cur_c
        self._feat_h = self.spatial_height
        self._feat_w = self.spatial_width
        agg = SpatialAggregator(self.aggregation_mode)
        self.aggregator = agg
        rep_dim = agg.output_dim(cur_c, self._feat_h, self._feat_w)

        head_layers: Sequence[int] = (self.head_hidden_dim,) if self.head_hidden_dim else ()
        self.head = build_mlp_backbone(
            rep_dim,
            head_layers,
            self.out_features,
            activation=self.activation_name,
            init_method=self.init_method,
            dropout_p=self.dropout_p,
            seed=self.seed + 1001,
        )

    def encode_spatial(self, x: Tensor) -> Tensor:
        return self.aggregator(self.features(x))

    def forward(self, x: Tensor) -> Tensor:
        rep = self.encode_spatial(x)
        return self.head(rep)


def _weight_tensors(model: Module) -> list[Tensor]:
    return [p for p in model.parameters() if p.ndim >= 2]


class SpatialCNNRegressor:
    """Custom EarthCast Spatial CNN for 24h temperature regression."""

    def __init__(
        self,
        *,
        architecture: str = "small_cnn",
        conv_channels: Sequence[int] = (16, 32),
        kernel_size: int = 3,
        activation: str = "relu",
        use_batchnorm: bool = False,
        aggregation: str = "center",
        head_hidden_dim: int | None = 32,
        dropout_p: float = 0.0,
        init_method: str = "he_normal",
        l2_lambda: float = 0.0,
        loss_type: str = "half_mse",
        optimizer: Optimizer | None = None,
        batch_size: int | None = 128,
        max_epochs: int = 20,
        patience: int | None = 6,
        min_delta: float = 1e-4,
        seed: int = 42,
        scale_target: bool = True,
        residual_mode: bool = False,
        max_grad_norm: float | None = 5.0,
        scheduler_config: dict[str, Any] | None = None,
    ) -> None:
        self.architecture = str(architecture)
        self.conv_channels = tuple(int(c) for c in conv_channels)
        self.kernel_size = int(kernel_size)
        self.activation = str(activation)
        self.use_batchnorm = bool(use_batchnorm)
        self.aggregation = str(aggregation)
        self.head_hidden_dim = head_hidden_dim
        self.dropout_p = float(dropout_p)
        self.init_method = str(init_method)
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

        self.network_: SpatialCNNNet | None = None
        self.target_scaler_: TargetScaler = TargetScaler()
        self.input_shape_: tuple[int, int, int] | None = None
        self.channel_names_: tuple[str, ...] = ()
        self.fit_summary_: dict[str, Any] = {}

    def _build_loss_fn(self):
        base_fn = half_mse_loss if self.loss_type == "half_mse" else mse_loss

        def _loss(preds: Tensor, targets: np.ndarray, sample_weights: np.ndarray | None = None) -> Tensor:
            t_arr = np.asarray(targets, dtype=np.float64).reshape(-1)
            if sample_weights is not None:
                w = np.asarray(sample_weights, dtype=np.float64).reshape(-1)
                diff = preds.reshape(-1) - t_arr
                loss = ((diff * diff) * w).sum() / float(np.sum(w))
                if self.loss_type == "half_mse":
                    loss = 0.5 * loss
            else:
                loss = base_fn(preds.reshape(-1), t_arr)
            if self.l2_lambda > 0.0:
                assert self.network_ is not None
                loss = loss + l2_regularization(_weight_tensors(self.network_), self.l2_lambda)
            return loss

        return _loss

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
        current_temp_train: np.ndarray | None = None,
        current_temp_dev: np.ndarray | None = None,
        channel_names: Sequence[str] = (),
    ) -> "SpatialCNNRegressor":
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        if X_tr.ndim != 4:
            raise ValueError(f"SpatialCNNRegressor expects 4D (N, C, H, W) input; got {X_tr.shape}.")
        if self.residual_mode:
            if current_temp_train is None:
                raise ValueError("residual_mode=True requires current_temp_train.")
            y_tr_fit = y_tr - np.asarray(current_temp_train, dtype=np.float64).reshape(-1)
        else:
            y_tr_fit = y_tr

        if self.scale_target:
            y_tr_scaled = self.target_scaler_.fit(y_tr_fit).transform(y_tr_fit)
        else:
            self.target_scaler_.mean_ = 0.0
            self.target_scaler_.scale_ = 1.0
            self.target_scaler_.fitted_ = True
            y_tr_scaled = y_tr_fit

        self.input_shape_ = (int(X_tr.shape[1]), int(X_tr.shape[2]), int(X_tr.shape[3]))
        self.channel_names_ = tuple(channel_names)
        self.network_ = SpatialCNNNet(
            self.input_shape_[0],
            self.input_shape_[1],
            self.input_shape_[2],
            out_features=1,
            architecture=self.architecture,
            conv_channels=self.conv_channels,
            kernel_size=self.kernel_size,
            activation=self.activation,
            use_batchnorm=self.use_batchnorm,
            aggregation=self.aggregation,
            head_hidden_dim=self.head_hidden_dim,
            dropout_p=self.dropout_p,
            init_method=self.init_method,
            seed=self.seed,
        )

        y_dv_scaled: np.ndarray | None = None
        eval_metric_fn = None
        if X_dev is not None and y_dev is not None:
            y_dv_raw = np.asarray(y_dev, dtype=np.float64).reshape(-1)
            if self.residual_mode:
                if current_temp_dev is None:
                    raise ValueError("residual_mode=True requires current_temp_dev when X_dev is provided.")
                cur_dv = np.asarray(current_temp_dev, dtype=np.float64).reshape(-1)
                y_dv_fit = y_dv_raw - cur_dv
            else:
                cur_dv = None
                y_dv_fit = y_dv_raw
            y_dv_scaled = self.target_scaler_.transform(y_dv_fit)

            def _dev_rmse(_y_scaled: np.ndarray, preds_scaled: np.ndarray) -> float:
                p_fit = self.target_scaler_.inverse_transform(preds_scaled.reshape(-1))
                p_deg = (cur_dv + p_fit) if cur_dv is not None else p_fit
                return root_mean_squared_error(y_dv_raw, p_deg)

            eval_metric_fn = _dev_rmse

        sched = make_scheduler(self.optimizer, self.scheduler_config) if self.scheduler_config else None
        trainer = Trainer(
            self.network_,
            self.optimizer,
            self._build_loss_fn(),
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            seed=self.seed,
            patience=self.patience if X_dev is not None else None,
            min_delta=self.min_delta,
            monitor_mode="min",
            max_grad_norm=self.max_grad_norm,
            scheduler=sched,
        )
        self.fit_summary_ = trainer.fit(
            X_tr,
            y_tr_scaled,
            X_dev=X_dev,
            y_dev=y_dv_scaled,
            eval_metric_fn=eval_metric_fn,
            feature_ordering=self.channel_names_,
        )
        return self

    def predict(
        self,
        X: np.ndarray,
        *,
        current_temp: np.ndarray | None = None,
        batch_size: int = 512,
    ) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("SpatialCNNRegressor must be fitted before predict().")
        preds_scaled = predict_batched(self.network_, X, batch_size=batch_size).reshape(-1)
        preds_fit = self.target_scaler_.inverse_transform(preds_scaled)
        if self.residual_mode:
            if current_temp is None:
                raise ValueError("residual_mode=True requires current_temp during predict().")
            return np.asarray(current_temp, dtype=np.float64).reshape(-1) + preds_fit
        return preds_fit


class SpatialCNNClassifier:
    """Custom EarthCast Spatial CNN for binary 24h precipitation classification."""

    def __init__(
        self,
        *,
        architecture: str = "small_cnn",
        conv_channels: Sequence[int] = (16, 32),
        kernel_size: int = 3,
        activation: str = "relu",
        use_batchnorm: bool = False,
        aggregation: str = "center",
        head_hidden_dim: int | None = 32,
        dropout_p: float = 0.0,
        init_method: str = "he_normal",
        l2_lambda: float = 0.0,
        class_weight: str | dict[int, float] | None = None,
        optimizer: Optimizer | None = None,
        batch_size: int | None = 128,
        max_epochs: int = 20,
        patience: int | None = 6,
        min_delta: float = 1e-4,
        threshold: float = 0.5,
        seed: int = 42,
        max_grad_norm: float | None = 5.0,
        scheduler_config: dict[str, Any] | None = None,
    ) -> None:
        self.architecture = str(architecture)
        self.conv_channels = tuple(int(c) for c in conv_channels)
        self.kernel_size = int(kernel_size)
        self.activation = str(activation)
        self.use_batchnorm = bool(use_batchnorm)
        self.aggregation = str(aggregation)
        self.head_hidden_dim = head_hidden_dim
        self.dropout_p = float(dropout_p)
        self.init_method = str(init_method)
        self.l2_lambda = float(l2_lambda)
        self.class_weight = class_weight
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=0.002)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.patience = patience
        self.min_delta = float(min_delta)
        self.threshold = float(threshold)
        self.seed = int(seed)
        self.max_grad_norm = max_grad_norm
        self.scheduler_config = dict(scheduler_config) if scheduler_config is not None else None

        self.network_: SpatialCNNNet | None = None
        self.input_shape_: tuple[int, int, int] | None = None
        self.channel_names_: tuple[str, ...] = ()
        self.fit_summary_: dict[str, Any] = {}

    def _build_loss_fn(self):
        def _loss(preds: Tensor, targets: np.ndarray, sample_weights: np.ndarray | None = None) -> Tensor:
            loss = binary_cross_entropy_with_logits(
                preds.reshape(-1),
                np.asarray(targets, dtype=np.float64).reshape(-1),
                sample_weights=sample_weights,
            )
            if self.l2_lambda > 0.0:
                assert self.network_ is not None
                loss = loss + l2_regularization(_weight_tensors(self.network_), self.l2_lambda)
            return loss

        return _loss

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
        channel_names: Sequence[str] = (),
    ) -> "SpatialCNNClassifier":
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if X_tr.ndim != 4:
            raise ValueError(f"SpatialCNNClassifier expects 4D (N, C, H, W) input; got {X_tr.shape}.")
        sw_tr = compute_sample_weights(y_tr, self.class_weight) if self.class_weight is not None else None

        self.input_shape_ = (int(X_tr.shape[1]), int(X_tr.shape[2]), int(X_tr.shape[3]))
        self.channel_names_ = tuple(channel_names)
        self.network_ = SpatialCNNNet(
            self.input_shape_[0],
            self.input_shape_[1],
            self.input_shape_[2],
            out_features=1,
            architecture=self.architecture,
            conv_channels=self.conv_channels,
            kernel_size=self.kernel_size,
            activation=self.activation,
            use_batchnorm=self.use_batchnorm,
            aggregation=self.aggregation,
            head_hidden_dim=self.head_hidden_dim,
            dropout_p=self.dropout_p,
            init_method=self.init_method,
            seed=self.seed,
        )

        eval_metric_fn = None
        y_dv_arr: np.ndarray | None = None
        if X_dev is not None and y_dev is not None:
            y_dv_arr = np.asarray(y_dev, dtype=np.int64).reshape(-1)

            def _dev_ap(_y_t: np.ndarray, logits: np.ndarray) -> float:
                probs = stable_sigmoid(logits.reshape(-1))
                return float(average_precision_score(y_dv_arr, probs))

            eval_metric_fn = _dev_ap

        sched = make_scheduler(self.optimizer, self.scheduler_config) if self.scheduler_config else None
        trainer = Trainer(
            self.network_,
            self.optimizer,
            self._build_loss_fn(),
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            seed=self.seed,
            patience=self.patience if X_dev is not None else None,
            min_delta=self.min_delta,
            monitor_mode="max",
            max_grad_norm=self.max_grad_norm,
            scheduler=sched,
        )
        self.fit_summary_ = trainer.fit(
            X_tr,
            y_tr.astype(np.float64),
            X_dev=X_dev,
            y_dev=y_dv_arr.astype(np.float64) if y_dv_arr is not None else None,
            eval_metric_fn=eval_metric_fn,
            sample_weights=sw_tr,
            feature_ordering=self.channel_names_,
        )
        return self

    def predict_logits(self, X: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("SpatialCNNClassifier must be fitted before predict_logits().")
        return predict_batched(self.network_, X, batch_size=batch_size).reshape(-1)

    def predict_proba(self, X: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        return stable_sigmoid(self.predict_logits(X, batch_size=batch_size))

    def predict(
        self,
        X: np.ndarray,
        *,
        threshold: float | None = None,
        batch_size: int = 512,
    ) -> np.ndarray:
        thr = self.threshold if threshold is None else float(threshold)
        return (self.predict_proba(X, batch_size=batch_size) >= thr).astype(np.int64)


# ---------------------------------------------------------------------------
# Equivalent PyTorch Reference Spatial CNN (float64 parity + float32 training)
# ---------------------------------------------------------------------------


def _torch_act(name: str) -> torch_nn.Module:
    key = str(name).lower()
    if key == "relu":
        return torch_nn.ReLU()
    if key == "tanh":
        return torch_nn.Tanh()
    if key == "silu":
        return torch_nn.SiLU()
    if key == "gelu":
        return torch_nn.GELU(approximate="tanh")
    if key == "sigmoid":
        return torch_nn.Sigmoid()
    if key in ("identity", "linear"):
        return torch_nn.Identity()
    raise ValueError(f"Unsupported torch activation {name!r}.")


class TorchSpatialResBlock(torch_nn.Module):
    """Exact PyTorch mirror of ``earthcast.nn.SpatialResidualBlock``."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        *,
        kernel_size: int = 3,
        activation: str = "relu",
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        use_bias = not use_batchnorm
        self.use_projection = in_c != out_c
        self.conv1 = torch_nn.Conv2d(in_c, out_c, kernel_size, stride=1, padding=pad, bias=use_bias)
        self.bn1: torch_nn.Module = torch_nn.BatchNorm2d(out_c) if use_batchnorm else torch_nn.Identity()
        self.act1 = _torch_act(activation)
        self.conv2 = torch_nn.Conv2d(out_c, out_c, kernel_size, stride=1, padding=pad, bias=use_bias)
        self.bn2: torch_nn.Module = torch_nn.BatchNorm2d(out_c) if use_batchnorm else torch_nn.Identity()
        self.act_out = _torch_act(activation)
        if self.use_projection:
            self.shortcut: torch_nn.Module = torch_nn.Conv2d(in_c, out_c, 1, stride=1, padding=0, bias=False)
            self.shortcut_bn: torch_nn.Module = torch_nn.BatchNorm2d(out_c) if use_batchnorm else torch_nn.Identity()
        else:
            self.shortcut = torch_nn.Identity()
            self.shortcut_bn = torch_nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        sc = self.shortcut_bn(self.shortcut(x)) if self.use_projection else self.shortcut(x)
        return self.act_out(sc + h)


class TorchSpatialCNNNet(torch_nn.Module):
    """Equivalent PyTorch Spatial CNN supporting float64 weight parity and fast float32 training."""

    def __init__(
        self,
        in_channels: int,
        spatial_height: int,
        spatial_width: int,
        *,
        out_features: int = 1,
        architecture: str = "small_cnn",
        conv_channels: Sequence[int] = (16, 32),
        kernel_size: int = 3,
        activation: str = "relu",
        use_batchnorm: bool = False,
        aggregation: str = "center",
        head_hidden_dim: int | None = 32,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.architecture = str(architecture).lower()
        self.aggregation = str(aggregation).lower()
        self.spatial_height = int(spatial_height)
        self.spatial_width = int(spatial_width)

        if self.architecture == "center_mlp":
            self.features = torch_nn.Flatten(start_dim=1)
            rep_dim = in_channels * spatial_height * spatial_width
        else:
            pad = kernel_size // 2
            layers: list[torch_nn.Module] = []
            cur_c = in_channels
            if self.architecture == "residual_cnn":
                stem_c = conv_channels[0] if conv_channels else 16
                layers.append(torch_nn.Conv2d(cur_c, stem_c, kernel_size, padding=pad, bias=not use_batchnorm))
                if use_batchnorm:
                    layers.append(torch_nn.BatchNorm2d(stem_c))
                layers.append(_torch_act(activation))
                cur_c = stem_c
                res_targets = conv_channels[1:] if len(conv_channels) > 1 else (stem_c,)
                for out_c in res_targets:
                    layers.append(
                        TorchSpatialResBlock(
                            cur_c,
                            out_c,
                            kernel_size=kernel_size,
                            activation=activation,
                            use_batchnorm=use_batchnorm,
                        )
                    )
                    cur_c = out_c
            else:
                bn_flag = use_batchnorm or (self.architecture == "norm_cnn")
                ch_list = conv_channels if not (self.architecture == "deep_cnn" and len(conv_channels) < 3) else (16, 32, 64)
                for out_c in ch_list:
                    layers.append(torch_nn.Conv2d(cur_c, out_c, kernel_size, padding=pad, bias=not bn_flag))
                    if bn_flag:
                        layers.append(torch_nn.BatchNorm2d(out_c))
                    layers.append(_torch_act(activation))
                    cur_c = out_c
            self.features = torch_nn.Sequential(*layers)
            if self.aggregation in ("gap", "center"):
                rep_dim = cur_c
            elif self.aggregation == "center_gap":
                rep_dim = 2 * cur_c
            elif self.aggregation == "flatten":
                rep_dim = cur_c * spatial_height * spatial_width
            else:
                raise ValueError(f"Unsupported aggregation {aggregation!r}.")

        head_mods: list[torch_nn.Module] = []
        in_d = rep_dim
        if head_hidden_dim is not None:
            head_mods.append(torch_nn.Linear(in_d, int(head_hidden_dim)))
            head_mods.append(_torch_act(activation))
            if dropout_p > 0.0:
                head_mods.append(torch_nn.Dropout(float(dropout_p)))
            in_d = int(head_hidden_dim)
        head_mods.append(torch_nn.Linear(in_d, out_features))
        self.head = torch_nn.Sequential(*head_mods)

    def encode_spatial(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.features(x)
        if self.architecture == "center_mlp":
            return feat
        if self.aggregation == "gap":
            return feat.mean(dim=(2, 3))
        if self.aggregation == "flatten":
            return feat.flatten(start_dim=1)
        r, c = feat.shape[2] // 2, feat.shape[3] // 2
        center_v = feat[:, :, r, c]
        if self.aggregation == "center":
            return center_v
        return torch.cat([center_v, feat.mean(dim=(2, 3))], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode_spatial(x))


def sync_custom_cnn_to_torch(custom_net: SpatialCNNNet, torch_net: TorchSpatialCNNNet) -> None:
    """Copy exact float64 weights, biases, and BN buffers from custom ``SpatialCNNNet`` to PyTorch mirror."""
    c_params = list(custom_net.named_parameters())
    t_params = list(torch_net.named_parameters())
    if len(c_params) != len(t_params):
        raise ValueError(f"Parameter count mismatch: custom={len(c_params)} vs torch={len(t_params)}.")
    with torch.no_grad():
        for (cname, cp), (tname, tp) in zip(c_params, t_params):
            arr = cp.numpy()
            if arr.ndim == 2 and "head" in tname and tname.endswith(".weight"):
                arr = arr.T
            if tuple(arr.shape) != tuple(tp.shape):
                raise ValueError(f"Shape mismatch syncing {cname} {arr.shape} -> {tname} {tuple(tp.shape)}.")
            tp.copy_(torch.tensor(arr, dtype=tp.dtype))

        c_bufs = {k: v for k, v in custom_net.named_buffers(persistent_only=True)}
        t_bufs = {k: v for k, v in torch_net.named_buffers() if not k.endswith("num_batches_tracked")}
        c_norm_bufs = [(k, v) for k, v in c_bufs.items() if not k.endswith("num_batches_tracked")]
        for (ck, cv), (tk, tv) in zip(c_norm_bufs, t_bufs.items()):
            tv.copy_(torch.tensor(cv, dtype=tv.dtype))
