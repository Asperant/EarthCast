"""Custom EarthCast MLPRegressor and MLPClassifier built on earthcast.nn."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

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
from earthcast.nn import (
    Module,
    Trainer,
    build_mlp_backbone,
    load_inference_checkpoint,
    make_scheduler,
    predict_batched,
    save_inference_checkpoint,
)
from earthcast.optimization import Adam, Optimizer


class TargetScaler:
    """Train-only affine target scaler ``z = (y - mean) / scale``."""

    def __init__(self) -> None:
        self.mean_: float = 0.0
        self.scale_: float = 1.0
        self.fitted_: bool = False

    def fit(self, y: np.ndarray) -> TargetScaler:
        arr = np.asarray(y, dtype=np.float64).reshape(-1)
        if arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError("TargetScaler requires non-empty finite targets.")
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=0))
        self.mean_ = mean
        self.scale_ = std if std > 1e-12 else 1.0
        self.fitted_ = True
        return self

    def transform(self, y: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("TargetScaler must be fitted before transform.")
        return (np.asarray(y, dtype=np.float64) - self.mean_) / self.scale_

    def inverse_transform(self, y_scaled: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("TargetScaler must be fitted before inverse_transform.")
        return np.asarray(y_scaled, dtype=np.float64) * self.scale_ + self.mean_

    def to_state(self) -> dict[str, Any]:
        return {"mean": self.mean_, "scale": self.scale_, "fitted": self.fitted_}

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> TargetScaler:
        obj = cls()
        obj.mean_ = float(state["mean"])
        obj.scale_ = float(state["scale"])
        obj.fitted_ = bool(state["fitted"])
        return obj


def _weight_tensors(model: Module) -> list[Tensor]:
    return [p for p in model.parameters() if p.ndim >= 2]


class MLPRegressor:
    """Multilayer Perceptron for 24-hour temperature forecasting built on ``earthcast.nn``."""

    def __init__(
        self,
        *,
        hidden_dims: Sequence[int] = (64, 32),
        activation: str = "relu",
        init_method: str = "he_normal",
        output_init_method: str | None = None,
        l2_lambda: float = 0.0,
        loss_type: str = "half_mse",
        optimizer: Optimizer | None = None,
        batch_size: int | None = 256,
        max_epochs: int = 40,
        patience: int | None = 8,
        min_delta: float = 1e-4,
        seed: int = 42,
        scale_target: bool = True,
        residual_mode: bool = False,
        max_grad_norm: float | None = None,
        clip_grad_value_thr: float | None = None,
        dropout_p: float = 0.0,
        norm_type: str | None = None,
        norm_position: str = "post",
        use_residual_blocks: bool = False,
        scheduler_config: dict[str, Any] | None = None,
    ) -> None:
        if l2_lambda < 0.0 or not np.isfinite(l2_lambda):
            raise ValueError(f"l2_lambda must be non-negative and finite; got {l2_lambda!r}.")
        if loss_type not in ("mse", "half_mse"):
            raise ValueError(f"loss_type must be 'mse' or 'half_mse'; got {loss_type!r}.")

        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.activation = str(activation)
        self.init_method = str(init_method)
        self.output_init_method = output_init_method
        self.l2_lambda = float(l2_lambda)
        self.loss_type = str(loss_type)
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=0.003)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.patience = patience
        self.min_delta = float(min_delta)
        self.seed = int(seed)
        self.scale_target = bool(scale_target)
        self.residual_mode = bool(residual_mode)
        self.max_grad_norm = max_grad_norm
        self.clip_grad_value_thr = clip_grad_value_thr
        self.dropout_p = float(dropout_p)
        self.norm_type = norm_type
        self.norm_position = str(norm_position)
        self.use_residual_blocks = bool(use_residual_blocks)
        self.scheduler_config = dict(scheduler_config) if scheduler_config is not None else None

        self.network_: Module | None = None
        self.scheduler_: Any | None = None
        self.target_scaler_: TargetScaler = TargetScaler()
        self.n_features_in_: int | None = None
        self.feature_names_: tuple[str, ...] = ()
        self.fit_summary_: dict[str, Any] = {}

    def _build_loss_fn(self):
        base_fn = half_mse_loss if self.loss_type == "half_mse" else mse_loss

        def _loss(preds: Tensor, targets: np.ndarray) -> Tensor:
            pred_1d = preds.reshape(-1)
            total = base_fn(pred_1d, targets)
            if self.l2_lambda > 0.0:
                weights = _weight_tensors(self.network_)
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
    ) -> MLPRegressor:
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        if X_tr.ndim != 2:
            raise ValueError(f"X_train must be 2D; got shape {X_tr.shape}.")
        if len(y_tr) != X_tr.shape[0]:
            raise ValueError("X_train and y_train row counts must match.")
        if self.residual_mode and baseline_train is None:
            raise ValueError("baseline_train is required when residual_mode=True.")

        self.n_features_in_ = int(X_tr.shape[1])
        self.feature_names_ = (
            tuple(str(c) for c in feature_names)
            if feature_names is not None
            else tuple(f"f_{i}" for i in range(self.n_features_in_))
        )
        self.network_ = build_mlp_backbone(
            self.n_features_in_,
            self.hidden_dims,
            1,
            activation=self.activation,
            init_method=self.init_method,
            output_init_method=self.output_init_method,
            seed=self.seed,
            dropout_p=self.dropout_p,
            norm_type=self.norm_type,
            norm_position=self.norm_position,
            residual=self.use_residual_blocks,
        )

        y_tr_target = (
            y_tr - np.asarray(baseline_train, dtype=np.float64).reshape(-1)
            if self.residual_mode
            else y_tr
        )
        if self.scale_target:
            self.target_scaler_.fit(y_tr_target)
        else:
            self.target_scaler_.mean_ = 0.0
            self.target_scaler_.scale_ = 1.0
            self.target_scaler_.fitted_ = True
        y_tr_scaled = self.target_scaler_.transform(y_tr_target)

        y_dev_scaled = None
        eval_metric_fn = None
        if (X_dev is None) != (y_dev is None):
            raise ValueError("X_dev and y_dev must both be provided together or both omitted.")
        if X_dev is not None and y_dev is not None:
            y_dev_arr = np.asarray(y_dev, dtype=np.float64).reshape(-1)
            if self.residual_mode and baseline_dev is None:
                raise ValueError("baseline_dev is required when residual_mode=True and X_dev is supplied.")
            b_dev_arr = (
                np.asarray(baseline_dev, dtype=np.float64).reshape(-1)
                if self.residual_mode
                else None
            )
            y_dev_target = y_dev_arr - b_dev_arr if b_dev_arr is not None else y_dev_arr
            y_dev_scaled = self.target_scaler_.transform(y_dev_target)

            def _dev_celsius_rmse(_y_scaled: np.ndarray, raw_preds: np.ndarray) -> float:
                pred_target = self.target_scaler_.inverse_transform(raw_preds.reshape(-1))
                pred_c = pred_target + b_dev_arr if b_dev_arr is not None else pred_target
                return float(root_mean_squared_error(y_dev_arr, pred_c))

            eval_metric_fn = _dev_celsius_rmse

        self.scheduler_ = (
            make_scheduler(self.optimizer, self.scheduler_config)
            if self.scheduler_config is not None
            else None
        )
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
            clip_grad_value_thr=self.clip_grad_value_thr,
            scheduler=self.scheduler_,
        )
        self.fit_summary_ = trainer.fit(
            X_tr,
            y_tr_scaled,
            X_dev=X_dev,
            y_dev=y_dev_scaled,
            eval_metric_fn=eval_metric_fn,
            architecture=self.architecture_spec(),
            feature_ordering=self.feature_names_,
        )
        return self

    def predict(
        self,
        X: np.ndarray,
        *,
        baseline: np.ndarray | None = None,
        batch_size: int = 2048,
    ) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("MLPRegressor must be fitted before predict().")
        if self.residual_mode and baseline is None:
            raise ValueError("baseline must be supplied for predict() when residual_mode=True.")
        raw = predict_batched(self.network_, X, batch_size=batch_size).reshape(-1)
        pred_target = self.target_scaler_.inverse_transform(raw)
        if self.residual_mode:
            base = np.asarray(baseline, dtype=np.float64).reshape(-1)
            if len(base) != len(pred_target):
                raise ValueError("baseline length must match prediction sample count.")
            return (pred_target + base).astype(np.float64)
        return pred_target.astype(np.float64)

    def parameter_count(self) -> int:
        if self.network_ is None:
            raise RuntimeError("MLPRegressor is not built yet.")
        return self.network_.parameter_count()

    def architecture_spec(self) -> dict[str, Any]:
        return {
            "model_class": "MLPRegressor",
            "in_features": self.n_features_in_,
            "hidden_dims": list(self.hidden_dims),
            "out_features": 1,
            "activation": self.activation,
            "init_method": self.init_method,
            "output_init_method": self.output_init_method,
            "l2_lambda": self.l2_lambda,
            "loss_type": self.loss_type,
            "scale_target": self.scale_target,
            "residual_mode": self.residual_mode,
            "dropout_p": self.dropout_p,
            "norm_type": self.norm_type,
            "norm_position": self.norm_position,
            "use_residual_blocks": self.use_residual_blocks,
        }

    def save_checkpoint(
        self,
        base_path: Path | str,
        *,
        input_standardizer_state: dict[str, Any] | None = None,
        git_commit: str | None = None,
        dataset_identity: dict[str, Any] | None = None,
    ) -> tuple[Path, Path]:
        if self.network_ is None:
            raise RuntimeError("MLPRegressor must be fitted before save_checkpoint().")
        return save_inference_checkpoint(
            base_path,
            model=self.network_,
            architecture=self.architecture_spec(),
            feature_ordering=self.feature_names_,
            input_standardizer_state=input_standardizer_state,
            target_scaler_state=self.target_scaler_.to_state(),
            target_definition={"name": "target_temperature_24h", "unit": "degC", "residual_mode": self.residual_mode},
            seed=self.seed,
            git_commit=git_commit,
            dataset_identity=dataset_identity,
        )

    @classmethod
    def load_checkpoint(cls, base_path: Path | str) -> tuple[MLPRegressor, dict[str, Any]]:
        loaded = load_inference_checkpoint(base_path)
        meta = loaded["metadata"]
        arch = meta["architecture"]
        if arch.get("model_class") != "MLPRegressor":
            raise ValueError(f"Expected MLPRegressor checkpoint; got {arch.get('model_class')!r}.")
        obj = cls(
            hidden_dims=tuple(arch["hidden_dims"]),
            activation=arch["activation"],
            init_method=arch["init_method"],
            output_init_method=arch.get("output_init_method"),
            l2_lambda=float(arch["l2_lambda"]),
            loss_type=arch["loss_type"],
            seed=int(meta["seed"]) if meta.get("seed") is not None else 42,
            scale_target=bool(arch["scale_target"]),
            residual_mode=bool(arch["residual_mode"]),
            dropout_p=float(arch.get("dropout_p", 0.0)),
            norm_type=arch.get("norm_type"),
            norm_position=str(arch.get("norm_position", "post")),
            use_residual_blocks=bool(arch.get("use_residual_blocks", False)),
        )
        obj.n_features_in_ = int(arch["in_features"])
        obj.feature_names_ = tuple(meta["feature_ordering"])
        obj.network_ = build_mlp_backbone(
            obj.n_features_in_,
            obj.hidden_dims,
            1,
            activation=obj.activation,
            init_method=obj.init_method,
            output_init_method=obj.output_init_method,
            seed=obj.seed,
            dropout_p=obj.dropout_p,
            norm_type=obj.norm_type,
            norm_position=obj.norm_position,
            residual=obj.use_residual_blocks,
        )
        obj.network_.load_state_dict(loaded["state_dict"], strict=True)
        if meta.get("target_scaler_state") is not None:
            obj.target_scaler_ = TargetScaler.from_state(meta["target_scaler_state"])
        obj.network_.eval()
        return obj, meta


class MLPClassifier:
    """Multilayer Perceptron for 24-hour binary rain classification (logit output + stable BCE)."""

    def __init__(
        self,
        *,
        hidden_dims: Sequence[int] = (64, 32),
        activation: str = "relu",
        init_method: str = "he_normal",
        output_init_method: str | None = None,
        l2_lambda: float = 0.0,
        class_weight: str | dict[int, float] | None = None,
        optimizer: Optimizer | None = None,
        batch_size: int | None = 256,
        max_epochs: int = 40,
        patience: int | None = 8,
        min_delta: float = 1e-4,
        threshold: float = 0.5,
        seed: int = 42,
        max_grad_norm: float | None = None,
        clip_grad_value_thr: float | None = None,
        dropout_p: float = 0.0,
        norm_type: str | None = None,
        norm_position: str = "post",
        use_residual_blocks: bool = False,
        scheduler_config: dict[str, Any] | None = None,
    ) -> None:
        if l2_lambda < 0.0 or not np.isfinite(l2_lambda):
            raise ValueError(f"l2_lambda must be non-negative and finite; got {l2_lambda!r}.")
        if not np.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
            raise ValueError(f"threshold must lie in [0, 1]; got {threshold!r}.")

        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.activation = str(activation)
        self.init_method = str(init_method)
        self.output_init_method = output_init_method
        self.l2_lambda = float(l2_lambda)
        self.class_weight = class_weight
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=0.003)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.patience = patience
        self.min_delta = float(min_delta)
        self.threshold = float(threshold)
        self.seed = int(seed)
        self.max_grad_norm = max_grad_norm
        self.clip_grad_value_thr = clip_grad_value_thr
        self.dropout_p = float(dropout_p)
        self.norm_type = norm_type
        self.norm_position = str(norm_position)
        self.use_residual_blocks = bool(use_residual_blocks)
        self.scheduler_config = dict(scheduler_config) if scheduler_config is not None else None

        self.network_: Module | None = None
        self.scheduler_: Any | None = None
        self.n_features_in_: int | None = None
        self.feature_names_: tuple[str, ...] = ()
        self.fit_summary_: dict[str, Any] = {}

    def _build_loss_fn(self):
        def _loss(preds: Tensor, targets: np.ndarray, *, sample_weights: np.ndarray | None = None) -> Tensor:
            logits_1d = preds.reshape(-1)
            total = binary_cross_entropy_with_logits(
                logits_1d, targets, sample_weights=sample_weights
            )
            if self.l2_lambda > 0.0:
                weights = _weight_tensors(self.network_)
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
    ) -> MLPClassifier:
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr_int = np.asarray(y_train, dtype=np.int64).reshape(-1)
        if X_tr.ndim != 2 or len(y_tr_int) != X_tr.shape[0]:
            raise ValueError("X_train must be 2D and match y_train sample count.")
        if not np.all(np.isin(y_tr_int, (0, 1))):
            raise ValueError("y_train must contain binary 0/1 labels.")
        if len(np.unique(y_tr_int)) < 2:
            raise ValueError("MLPClassifier requires both binary classes (0 and 1) in training y.")

        self.n_features_in_ = int(X_tr.shape[1])
        self.feature_names_ = (
            tuple(str(c) for c in feature_names)
            if feature_names is not None
            else tuple(f"f_{i}" for i in range(self.n_features_in_))
        )
        self.network_ = build_mlp_backbone(
            self.n_features_in_,
            self.hidden_dims,
            1,
            activation=self.activation,
            init_method=self.init_method,
            output_init_method=self.output_init_method,
            seed=self.seed,
            dropout_p=self.dropout_p,
            norm_type=self.norm_type,
            norm_position=self.norm_position,
            residual=self.use_residual_blocks,
        )

        sw_train = compute_sample_weights(y_tr_int, self.class_weight) if self.class_weight is not None else None
        sw_dev = None
        y_dev_float = None
        eval_metric_fn = None
        if (X_dev is None) != (y_dev is None):
            raise ValueError("X_dev and y_dev must both be provided together or both omitted.")
        if X_dev is not None and y_dev is not None:
            y_dev_int = np.asarray(y_dev, dtype=np.int64).reshape(-1)
            y_dev_float = y_dev_int.astype(np.float64)
            if self.class_weight is not None:
                sw_dev = compute_sample_weights(y_dev_int, self.class_weight)

            def _dev_ap(_y: np.ndarray, raw_logits: np.ndarray) -> float:
                probs = stable_sigmoid(raw_logits.reshape(-1))
                return float(average_precision_score(y_dev_int, probs))

            eval_metric_fn = _dev_ap

        self.scheduler_ = (
            make_scheduler(self.optimizer, self.scheduler_config)
            if self.scheduler_config is not None
            else None
        )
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
            clip_grad_value_thr=self.clip_grad_value_thr,
            scheduler=self.scheduler_,
        )
        self.fit_summary_ = trainer.fit(
            X_tr,
            y_tr_int.astype(np.float64),
            X_dev=X_dev,
            y_dev=y_dev_float,
            eval_metric_fn=eval_metric_fn,
            sample_weights=sw_train,
            dev_sample_weights=sw_dev,
            architecture=self.architecture_spec(),
            feature_ordering=self.feature_names_,
        )
        return self

    def predict_logits(self, X: np.ndarray, *, batch_size: int = 2048) -> np.ndarray:
        if self.network_ is None:
            raise RuntimeError("MLPClassifier must be fitted before predict_logits().")
        return predict_batched(self.network_, X, batch_size=batch_size).reshape(-1).astype(np.float64)

    def predict_proba(self, X: np.ndarray, *, batch_size: int = 2048) -> np.ndarray:
        return stable_sigmoid(self.predict_logits(X, batch_size=batch_size))

    def predict(
        self,
        X: np.ndarray,
        *,
        threshold: float | None = None,
        batch_size: int = 2048,
    ) -> np.ndarray:
        thr = self.threshold if threshold is None else float(threshold)
        if not np.isfinite(thr) or not (0.0 <= thr <= 1.0):
            raise ValueError(f"threshold must lie in [0, 1]; got {thr!r}.")
        return (self.predict_proba(X, batch_size=batch_size) >= thr).astype(np.int64)

    def parameter_count(self) -> int:
        if self.network_ is None:
            raise RuntimeError("MLPClassifier is not built yet.")
        return self.network_.parameter_count()

    def architecture_spec(self) -> dict[str, Any]:
        return {
            "model_class": "MLPClassifier",
            "in_features": self.n_features_in_,
            "hidden_dims": list(self.hidden_dims),
            "out_features": 1,
            "activation": self.activation,
            "init_method": self.init_method,
            "output_init_method": self.output_init_method,
            "l2_lambda": self.l2_lambda,
            "class_weight": self.class_weight,
            "dropout_p": self.dropout_p,
            "norm_type": self.norm_type,
            "norm_position": self.norm_position,
            "use_residual_blocks": self.use_residual_blocks,
        }

    def save_checkpoint(
        self,
        base_path: Path | str,
        *,
        input_standardizer_state: dict[str, Any] | None = None,
        calibration_state: dict[str, Any] | None = None,
        git_commit: str | None = None,
        dataset_identity: dict[str, Any] | None = None,
    ) -> tuple[Path, Path]:
        if self.network_ is None:
            raise RuntimeError("MLPClassifier must be fitted before save_checkpoint().")
        return save_inference_checkpoint(
            base_path,
            model=self.network_,
            architecture=self.architecture_spec(),
            feature_ordering=self.feature_names_,
            input_standardizer_state=input_standardizer_state,
            target_definition={"name": "target_rain_24h", "horizon_hours": 24, "rain_threshold_mm": 1.0},
            threshold=self.threshold,
            calibration_state=calibration_state,
            seed=self.seed,
            git_commit=git_commit,
            dataset_identity=dataset_identity,
        )

    @classmethod
    def load_checkpoint(cls, base_path: Path | str) -> tuple[MLPClassifier, dict[str, Any]]:
        loaded = load_inference_checkpoint(base_path)
        meta = loaded["metadata"]
        arch = meta["architecture"]
        if arch.get("model_class") != "MLPClassifier":
            raise ValueError(f"Expected MLPClassifier checkpoint; got {arch.get('model_class')!r}.")
        obj = cls(
            hidden_dims=tuple(arch["hidden_dims"]),
            activation=arch["activation"],
            init_method=arch["init_method"],
            output_init_method=arch.get("output_init_method"),
            l2_lambda=float(arch["l2_lambda"]),
            class_weight=arch.get("class_weight"),
            threshold=float(meta["threshold"]) if meta.get("threshold") is not None else 0.5,
            seed=int(meta["seed"]) if meta.get("seed") is not None else 42,
            dropout_p=float(arch.get("dropout_p", 0.0)),
            norm_type=arch.get("norm_type"),
            norm_position=str(arch.get("norm_position", "post")),
            use_residual_blocks=bool(arch.get("use_residual_blocks", False)),
        )
        obj.n_features_in_ = int(arch["in_features"])
        obj.feature_names_ = tuple(meta["feature_ordering"])
        obj.network_ = build_mlp_backbone(
            obj.n_features_in_,
            obj.hidden_dims,
            1,
            activation=obj.activation,
            init_method=obj.init_method,
            output_init_method=obj.output_init_method,
            seed=obj.seed,
            dropout_p=obj.dropout_p,
            norm_type=obj.norm_type,
            norm_position=obj.norm_position,
            residual=obj.use_residual_blocks,
        )
        obj.network_.load_state_dict(loaded["state_dict"], strict=True)
        obj.network_.eval()
        return obj, meta
