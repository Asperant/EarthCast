"""Shared-trunk multi-task MLP predicting 24h temperature and 24h binary rain jointly."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from earthcast.autodiff import (
    Tensor,
    binary_cross_entropy_with_logits,
    half_mse_loss,
    l2_regularization,
    no_grad,
    optimizer_step,
)
from earthcast.classification_metrics import average_precision_score
from earthcast.metrics import root_mean_squared_error
from earthcast.models.logistic_regression import stable_sigmoid
from earthcast.models.mlp import TargetScaler, _weight_tensors
from earthcast.nn import (
    Linear,
    Module,
    Sequential,
    compute_parameter_norm,
    compute_total_gradient_norm,
    load_inference_checkpoint,
    make_activation,
    save_inference_checkpoint,
)
from earthcast.optimization import Adam, Optimizer, iter_batches


class MultiTaskWeatherModule(Module):
    """Shared trunk followed by linear temperature head and logit precipitation head."""

    def __init__(
        self,
        in_features: int,
        hidden_dims: Sequence[int] = (128, 64, 32),
        *,
        activation: str = "relu",
        init_method: str = "he_normal",
        seed: int = 42,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("MultiTaskWeatherModule requires at least one hidden layer.")
        trunk_layers: list[Module] = []
        prev_dim = int(in_features)
        for idx, h_dim in enumerate(hidden_dims):
            trunk_layers.append(
                Linear(
                    prev_dim,
                    int(h_dim),
                    bias=True,
                    init_method=init_method,
                    seed=int(seed) + idx * 101,
                )
            )
            trunk_layers.append(make_activation(activation))
            prev_dim = int(h_dim)

        self.shared_trunk = Sequential(*trunk_layers)
        self.temp_head = Linear(
            prev_dim, 1, bias=True, init_method=init_method, seed=int(seed) + 503
        )
        self.rain_head = Linear(
            prev_dim, 1, bias=True, init_method=init_method, seed=int(seed) + 709
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        h = self.shared_trunk(x)
        return self.temp_head(h).reshape(-1), self.rain_head(h).reshape(-1)

    def shared_parameter_count(self) -> int:
        return self.shared_trunk.parameter_count()

    def temp_head_parameter_count(self) -> int:
        return self.temp_head.parameter_count()

    def rain_head_parameter_count(self) -> int:
        return self.rain_head.parameter_count()

    def shared_gradient_norm(self) -> float:
        return compute_total_gradient_norm(self.shared_trunk)


class MultiTaskMLP:
    """Joint trainer and forecaster for aligned 24h temperature and precipitation targets."""

    def __init__(
        self,
        *,
        hidden_dims: Sequence[int] = (128, 64, 32),
        activation: str = "relu",
        init_method: str = "he_normal",
        lambda_temp: float = 1.0,
        lambda_rain: float = 1.0,
        l2_lambda: float = 0.0,
        optimizer: Optimizer | None = None,
        batch_size: int | None = 256,
        max_epochs: int = 40,
        patience: int | None = 8,
        min_delta: float = 1e-4,
        threshold: float = 0.5,
        seed: int = 42,
        scale_temp_target: bool = True,
    ) -> None:
        if lambda_temp <= 0.0 or lambda_rain <= 0.0:
            raise ValueError("lambda_temp and lambda_rain must be positive.")
        if l2_lambda < 0.0 or not np.isfinite(l2_lambda):
            raise ValueError("l2_lambda must be non-negative and finite.")

        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.activation = str(activation)
        self.init_method = str(init_method)
        self.lambda_temp = float(lambda_temp)
        self.lambda_rain = float(lambda_rain)
        self.l2_lambda = float(l2_lambda)
        self.optimizer = optimizer if optimizer is not None else Adam(learning_rate=0.003)
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.patience = patience
        self.min_delta = float(min_delta)
        self.threshold = float(threshold)
        self.seed = int(seed)
        self.scale_temp_target = bool(scale_temp_target)

        self.network_: MultiTaskWeatherModule | None = None
        self.temp_scaler_: TargetScaler = TargetScaler()
        self.n_features_in_: int | None = None
        self.feature_names_: tuple[str, ...] = ()
        self.fit_summary_: dict[str, Any] = {}

    def _eval_split(
        self,
        X: np.ndarray,
        y_temp_scaled: np.ndarray,
        y_rain: np.ndarray,
        *,
        batch_size: int = 2048,
    ) -> dict[str, Any]:
        assert self.network_ is not None
        was_training = self.network_.training
        self.network_.eval()
        n = X.shape[0]
        sum_temp, sum_rain, sum_tot = 0.0, 0.0, 0.0
        temp_chunks, rain_chunks = [], []
        try:
            with no_grad():
                for start in range(0, n, batch_size):
                    end = min(start + batch_size, n)
                    m = float(end - start)
                    xb = Tensor(X[start:end], requires_grad=False)
                    t_out, r_out = self.network_(xb)
                    lt = half_mse_loss(t_out, y_temp_scaled[start:end]).item()
                    lr = binary_cross_entropy_with_logits(r_out, y_rain[start:end]).item()
                    tot = self.lambda_temp * lt + self.lambda_rain * lr
                    if self.l2_lambda > 0.0:
                        tot += l2_regularization(_weight_tensors(self.network_), self.l2_lambda).item()
                    sum_temp += lt * m
                    sum_rain += lr * m
                    sum_tot += tot * m
                    temp_chunks.append(t_out.numpy())
                    rain_chunks.append(r_out.numpy())
        finally:
            self.network_.train(was_training)

        return {
            "temp_loss": sum_temp / n,
            "rain_loss": sum_rain / n,
            "total_loss": sum_tot / n,
            "temp_pred_scaled": np.concatenate(temp_chunks, axis=0),
            "rain_logits": np.concatenate(rain_chunks, axis=0),
        }

    def fit(
        self,
        X_train: np.ndarray,
        y_temp_train: np.ndarray,
        y_rain_train: np.ndarray,
        *,
        X_dev: np.ndarray | None = None,
        y_temp_dev: np.ndarray | None = None,
        y_rain_dev: np.ndarray | None = None,
        feature_names: Sequence[str] | None = None,
    ) -> MultiTaskMLP:
        X_tr = np.asarray(X_train, dtype=np.float64)
        yt_tr = np.asarray(y_temp_train, dtype=np.float64).reshape(-1)
        yr_tr = np.asarray(y_rain_train, dtype=np.int64).reshape(-1)
        n = X_tr.shape[0]
        if X_tr.ndim != 2 or len(yt_tr) != n or len(yr_tr) != n:
            raise ValueError("Aligned X_train, y_temp_train, and y_rain_train must share sample count.")

        self.n_features_in_ = int(X_tr.shape[1])
        self.feature_names_ = (
            tuple(str(c) for c in feature_names)
            if feature_names is not None
            else tuple(f"f_{i}" for i in range(self.n_features_in_))
        )
        self.network_ = MultiTaskWeatherModule(
            self.n_features_in_,
            self.hidden_dims,
            activation=self.activation,
            init_method=self.init_method,
            seed=self.seed,
        )

        if self.scale_temp_target:
            self.temp_scaler_.fit(yt_tr)
        else:
            self.temp_scaler_.mean_ = 0.0
            self.temp_scaler_.scale_ = 1.0
            self.temp_scaler_.fitted_ = True

        yt_tr_scaled = self.temp_scaler_.transform(yt_tr)
        yr_tr_f = yr_tr.astype(np.float64)

        has_dev = X_dev is not None and y_temp_dev is not None and y_rain_dev is not None
        yt_dev_raw = np.asarray(y_temp_dev, dtype=np.float64).reshape(-1) if has_dev else None
        yt_dev_scaled = self.temp_scaler_.transform(yt_dev_raw) if yt_dev_raw is not None else None
        yr_dev_int = np.asarray(y_rain_dev, dtype=np.int64).reshape(-1) if has_dev else None
        yr_dev_f = yr_dev_int.astype(np.float64) if yr_dev_int is not None else None

        self.optimizer.reset()
        rng = np.random.default_rng(self.seed)
        is_full = self.batch_size is None or self.batch_size >= n

        history: dict[str, list[Any]] = {
            "epoch": [],
            "train_total_loss": [],
            "train_temp_loss": [],
            "train_rain_loss": [],
            "dev_total_loss": [],
            "dev_temp_loss": [],
            "dev_rain_loss": [],
            "dev_temp_rmse": [],
            "dev_rain_ap": [],
            "shared_grad_norm": [],
            "total_grad_norm": [],
            "param_norm": [],
        }

        best_epoch = 0
        best_dev_loss: float | None = None
        best_state: dict[str, np.ndarray] | None = None
        epochs_no_imp = 0
        diverged = False
        interrupted = False
        stop_reason = "max_epochs_reached"
        t0 = time.perf_counter()

        try:
            for epoch in range(1, self.max_epochs + 1):
                self.network_.train(True)
                batches = (
                    (np.arange(n, dtype=np.int64),)
                    if is_full
                    else iter_batches(n, int(self.batch_size), shuffle=True, rng=rng)
                )
                sh_gnorms, tot_gnorms = [], []
                for idx in batches:
                    self.network_.zero_grad()
                    t_out, r_out = self.network_(Tensor(X_tr[idx], requires_grad=False))
                    l_temp = half_mse_loss(t_out, yt_tr_scaled[idx])
                    l_rain = binary_cross_entropy_with_logits(r_out, yr_tr_f[idx])
                    total = self.lambda_temp * l_temp + self.lambda_rain * l_rain
                    if self.l2_lambda > 0.0:
                        total = total + l2_regularization(_weight_tensors(self.network_), self.l2_lambda)
                    if not np.isfinite(total.item()):
                        diverged = True
                        stop_reason = "diverged_loss"
                        break
                    total.backward()
                    sh_gnorms.append(self.network_.shared_gradient_norm())
                    tot_gnorms.append(compute_total_gradient_norm(self.network_))
                    try:
                        optimizer_step(self.network_.parameters(), self.optimizer)
                    except ValueError:
                        diverged = True
                        stop_reason = "diverged_parameter_overflow"
                        break

                if diverged:
                    break

                tr_ev = self._eval_split(X_tr, yt_tr_scaled, yr_tr_f)
                history["epoch"].append(epoch)
                history["train_total_loss"].append(tr_ev["total_loss"])
                history["train_temp_loss"].append(tr_ev["temp_loss"])
                history["train_rain_loss"].append(tr_ev["rain_loss"])
                history["shared_grad_norm"].append(float(np.mean(sh_gnorms)) if sh_gnorms else 0.0)
                history["total_grad_norm"].append(float(np.mean(tot_gnorms)) if tot_gnorms else 0.0)
                history["param_norm"].append(compute_parameter_norm(self.network_))

                if has_dev:
                    assert X_dev is not None and yt_dev_scaled is not None and yr_dev_f is not None
                    assert yt_dev_raw is not None and yr_dev_int is not None
                    dv_ev = self._eval_split(X_dev, yt_dev_scaled, yr_dev_f)
                    dev_t_pred = self.temp_scaler_.inverse_transform(dv_ev["temp_pred_scaled"])
                    dev_r_prob = stable_sigmoid(dv_ev["rain_logits"])
                    dev_rmse = float(root_mean_squared_error(yt_dev_raw, dev_t_pred))
                    dev_ap = float(average_precision_score(yr_dev_int, dev_r_prob))

                    history["dev_total_loss"].append(dv_ev["total_loss"])
                    history["dev_temp_loss"].append(dv_ev["temp_loss"])
                    history["dev_rain_loss"].append(dv_ev["rain_loss"])
                    history["dev_temp_rmse"].append(dev_rmse)
                    history["dev_rain_ap"].append(dev_ap)

                    if best_dev_loss is None or dv_ev["total_loss"] < (best_dev_loss - self.min_delta):
                        best_dev_loss = float(dv_ev["total_loss"])
                        best_epoch = epoch
                        best_state = self.network_.state_dict()
                        epochs_no_imp = 0
                    else:
                        epochs_no_imp += 1
                        if self.patience is not None and epochs_no_imp >= self.patience:
                            stop_reason = "early_stopping"
                            break
                else:
                    history["dev_total_loss"].append(None)
                    history["dev_temp_loss"].append(None)
                    history["dev_rain_loss"].append(None)
                    history["dev_temp_rmse"].append(None)
                    history["dev_rain_ap"].append(None)
        except KeyboardInterrupt:
            interrupted = True
            stop_reason = "interrupted"

        if best_state is not None and not diverged and not interrupted:
            self.network_.load_state_dict(best_state, strict=True)
        self.network_.eval()

        if diverged:
            status = "diverged"
        elif interrupted:
            status = "interrupted"
        elif stop_reason == "early_stopping":
            status = "early_stopped"
        else:
            status = "completed_budget"

        self.fit_summary_ = {
            "status": status,
            "training_completed": (not diverged) and (not interrupted),
            "completed_budget": stop_reason == "max_epochs_reached",
            "early_stopped": stop_reason == "early_stopping",
            "converged": False,
            "diverged": diverged,
            "interrupted": interrupted,
            "stop_reason": stop_reason,
            "epochs_completed": len(history["epoch"]),
            "best_epoch": int(best_epoch),
            "best_dev_total_loss": best_dev_loss,
            "updates_completed": int(self.optimizer.update_count),
            "train_duration_sec": float(time.perf_counter() - t0),
            "shared_parameter_count": self.network_.shared_parameter_count(),
            "temp_head_parameter_count": self.network_.temp_head_parameter_count(),
            "rain_head_parameter_count": self.network_.rain_head_parameter_count(),
            "total_parameter_count": self.network_.parameter_count(),
            "history": history,
        }
        return self

    def predict(self, X: np.ndarray, *, batch_size: int = 2048) -> tuple[np.ndarray, np.ndarray]:
        """Predict ``(temperature_celsius, rain_probability)`` under ``no_grad()``."""
        if self.network_ is None:
            raise RuntimeError("MultiTaskMLP must be fitted before predict().")
        X_arr = np.asarray(X, dtype=np.float64)
        was_training = self.network_.training
        self.network_.eval()
        t_chunks, r_chunks = [], []
        try:
            with no_grad():
                for start in range(0, X_arr.shape[0], batch_size):
                    xb = Tensor(X_arr[start : start + batch_size], requires_grad=False)
                    t_out, r_out = self.network_(xb)
                    t_chunks.append(t_out.numpy())
                    r_chunks.append(r_out.numpy())
        finally:
            self.network_.train(was_training)
        temp_c = self.temp_scaler_.inverse_transform(np.concatenate(t_chunks, axis=0))
        rain_p = stable_sigmoid(np.concatenate(r_chunks, axis=0))
        return temp_c.astype(np.float64), rain_p.astype(np.float64)

    def predict_temperature(self, X: np.ndarray, *, batch_size: int = 2048) -> np.ndarray:
        return self.predict(X, batch_size=batch_size)[0]

    def predict_rain_proba(self, X: np.ndarray, *, batch_size: int = 2048) -> np.ndarray:
        return self.predict(X, batch_size=batch_size)[1]

    def predict_rain(
        self, X: np.ndarray, *, threshold: float | None = None, batch_size: int = 2048
    ) -> np.ndarray:
        thr = self.threshold if threshold is None else float(threshold)
        return (self.predict_rain_proba(X, batch_size=batch_size) >= thr).astype(np.int64)

    def architecture_spec(self) -> dict[str, Any]:
        return {
            "model_class": "MultiTaskMLP",
            "in_features": self.n_features_in_,
            "hidden_dims": list(self.hidden_dims),
            "activation": self.activation,
            "init_method": self.init_method,
            "lambda_temp": self.lambda_temp,
            "lambda_rain": self.lambda_rain,
            "l2_lambda": self.l2_lambda,
            "scale_temp_target": self.scale_temp_target,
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
            raise RuntimeError("MultiTaskMLP must be fitted before save_checkpoint().")
        return save_inference_checkpoint(
            base_path,
            model=self.network_,
            architecture=self.architecture_spec(),
            feature_ordering=self.feature_names_,
            input_standardizer_state=input_standardizer_state,
            target_scaler_state=self.temp_scaler_.to_state(),
            target_definition={
                "temperature_target": "target_temperature_24h",
                "rain_target": "target_rain_24h",
                "horizon_hours": 24,
                "rain_threshold_mm": 1.0,
            },
            threshold=self.threshold,
            seed=self.seed,
            git_commit=git_commit,
            dataset_identity=dataset_identity,
        )

    @classmethod
    def load_checkpoint(cls, base_path: Path | str) -> tuple[MultiTaskMLP, dict[str, Any]]:
        loaded = load_inference_checkpoint(base_path)
        meta = loaded["metadata"]
        arch = meta["architecture"]
        if arch.get("model_class") != "MultiTaskMLP":
            raise ValueError(f"Expected MultiTaskMLP checkpoint; got {arch.get('model_class')!r}.")
        obj = cls(
            hidden_dims=tuple(arch["hidden_dims"]),
            activation=arch["activation"],
            init_method=arch["init_method"],
            lambda_temp=float(arch["lambda_temp"]),
            lambda_rain=float(arch["lambda_rain"]),
            l2_lambda=float(arch["l2_lambda"]),
            threshold=float(meta["threshold"]) if meta.get("threshold") is not None else 0.5,
            seed=int(meta["seed"]) if meta.get("seed") is not None else 42,
            scale_temp_target=bool(arch["scale_temp_target"]),
        )
        obj.n_features_in_ = int(arch["in_features"])
        obj.feature_names_ = tuple(meta["feature_ordering"])
        obj.network_ = MultiTaskWeatherModule(
            obj.n_features_in_,
            obj.hidden_dims,
            activation=obj.activation,
            init_method=obj.init_method,
            seed=obj.seed,
        )
        obj.network_.load_state_dict(loaded["state_dict"], strict=True)
        if meta.get("target_scaler_state") is not None:
            obj.temp_scaler_ = TargetScaler.from_state(meta["target_scaler_state"])
        obj.network_.eval()
        return obj, meta
