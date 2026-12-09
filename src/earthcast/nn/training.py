"""Reusable neural network training loop, early stopping, and gradient/activation diagnostics."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from earthcast.autodiff import Tensor, no_grad, optimizer_step
from earthcast.nn.activations import make_activation
from earthcast.nn.checkpoint import load_training_checkpoint, save_training_checkpoint
from earthcast.nn.layers import Linear
from earthcast.nn.module import Module
from earthcast.nn.sequential import Sequential
from earthcast.optimization.base import Optimizer, iter_batches


def build_mlp_backbone(
    in_features: int,
    hidden_dims: Sequence[int],
    out_features: int,
    *,
    activation: str = "relu",
    init_method: str = "he_normal",
    output_init_method: str | None = None,
    seed: int = 42,
    use_output_bias: bool = True,
) -> Sequential:
    """Build a feed-forward ``Sequential`` MLP with deterministic per-layer seeds."""
    layers: list[Module] = []
    prev_dim = int(in_features)
    for idx, h_dim in enumerate(hidden_dims):
        layer_seed = int(seed) + idx * 101
        layers.append(
            Linear(
                prev_dim,
                int(h_dim),
                bias=True,
                init_method=init_method,
                seed=layer_seed,
            )
        )
        layers.append(make_activation(activation))
        prev_dim = int(h_dim)

    out_init = output_init_method if output_init_method is not None else init_method
    layers.append(
        Linear(
            prev_dim,
            int(out_features),
            bias=use_output_bias,
            init_method=out_init,
            seed=int(seed) + len(hidden_dims) * 101,
        )
    )
    return Sequential(*layers)


def compute_layer_gradient_norms(model: Module) -> dict[str, float]:
    """Compute Euclidean L2 gradient norm for every named parameter with an active gradient."""
    norms: dict[str, float] = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            norms[name] = float(np.linalg.norm(param.grad))
    return norms


def compute_total_gradient_norm(model: Module) -> float:
    """Compute global Euclidean norm across all parameter gradients."""
    sq_sum = 0.0
    for param in model.parameters():
        if param.grad is not None:
            sq_sum += float(np.sum(param.grad * param.grad, dtype=np.float64))
    return float(np.sqrt(sq_sum))


def compute_parameter_norm(model: Module) -> float:
    """Compute global Euclidean norm across all parameter weights."""
    sq_sum = 0.0
    for param in model.parameters():
        sq_sum += float(np.sum(param._data * param._data, dtype=np.float64))
    return float(np.sqrt(sq_sum))


def build_adamw_weight_decays(model: Module, weight_decay: float) -> list[float]:
    """Build per-parameter decoupled decay rates excluding biases and normalization parameters.

    Follows standard modern deep learning practice: ``0.0`` decay for 1D biases
    and ``BatchNorm1d`` / ``LayerNorm`` affine scale & shift parameters, and
    ``weight_decay`` for multi-dimensional linear/projection weight matrices.
    """
    from earthcast.nn.normalization import BatchNorm1d, LayerNorm

    wd = float(weight_decay)
    if not np.isfinite(wd) or wd < 0.0:
        raise ValueError(f"weight_decay must be finite and non-negative; got {weight_decay!r}.")

    no_decay_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, (BatchNorm1d, LayerNorm)):
            for p in mod.parameters(recurse=False):
                no_decay_ids.add(id(p))

    decays: list[float] = []
    for name, param in model.named_parameters():
        if id(param) in no_decay_ids or name.endswith(".bias") or name == "bias" or param.ndim < 2:
            decays.append(0.0)
        else:
            decays.append(wd)
    return decays


def track_persistent_inactivity(
    epoch_inactive_masks: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Summarize neurons that remained zero-output across every recorded epoch sample."""
    if not epoch_inactive_masks:
        raise ValueError("epoch_inactive_masks must contain at least one epoch mask.")
    masks = [np.asarray(m, dtype=bool).reshape(-1) for m in epoch_inactive_masks]
    n_units = masks[0].size
    if n_units == 0 or any(m.size != n_units for m in masks):
        raise ValueError("All epoch inactive masks must be non-empty and match in neuron count.")
    persistent_mask = np.logical_and.reduce(masks)
    return {
        "n_epochs_tracked": len(masks),
        "total_neurons": int(n_units),
        "persistent_inactive_neuron_count": int(np.sum(persistent_mask)),
        "persistent_inactive_neuron_fraction": float(np.mean(persistent_mask)),
        "note": "Persistent inactivity across finite diagnostic samples does not prove permanent neuron death.",
    }


def compute_activation_diagnostics(
    model: Module,
    X_sample: np.ndarray,
    *,
    saturation_eps: float = 1e-3,
    return_inactive_masks: bool = False,
) -> dict[str, Any]:
    """Inspect intermediate activation distributions, zero/inactive ReLU fractions, and saturation under ``no_grad()``."""
    X_arr = np.asarray(X_sample, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0 or not np.isfinite(X_arr).all():
        raise ValueError("X_sample must be a non-empty, finite 2D array.")
    was_training = model.training
    model.eval()
    layer_stats: list[dict[str, Any]] = []
    inactive_masks: dict[int, np.ndarray] = {}
    layers_iter: Sequence[Module] = list(model) if hasattr(model, "__iter__") else [model]
    try:
        with no_grad():
            cur: Any = Tensor(X_arr, requires_grad=False)
            for idx, layer in enumerate(layers_iter):
                cur = layer(cur)
                arr = cur.numpy()
                entry: dict[str, Any] = {
                    "layer_index": idx,
                    "layer_type": type(layer).__name__,
                    "shape": list(arr.shape),
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr)),
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                    "zero_activation_fraction": None,
                    "inactive_neuron_fraction": None,
                    "inactive_neuron_count": None,
                    "total_neurons": int(arr.shape[-1]) if arr.ndim >= 2 else int(arr.size),
                    "saturated_fraction": None,
                    "saturation_threshold_eps": float(saturation_eps),
                }
                lname = type(layer).__name__
                if lname in ("ReLU", "LeakyReLU"):
                    zero_mask = arr == 0.0
                    entry["zero_activation_fraction"] = float(np.mean(zero_mask))
                    sample_axes = tuple(range(arr.ndim - 1)) if arr.ndim >= 2 else ()
                    unit_inactive = np.all(zero_mask, axis=sample_axes) if sample_axes else zero_mask
                    entry["inactive_neuron_count"] = int(np.sum(unit_inactive))
                    entry["inactive_neuron_fraction"] = float(np.mean(unit_inactive))
                    entry["sample_inactivity_note"] = (
                        "Inactivity across this finite diagnostic sample does not prove permanent neuron death."
                    )
                    inactive_masks[idx] = unit_inactive
                elif lname == "Tanh":
                    entry["saturated_fraction"] = float(np.mean(np.abs(arr) >= (1.0 - saturation_eps)))
                elif lname == "Sigmoid":
                    entry["saturated_fraction"] = float(
                        np.mean((arr <= saturation_eps) | (arr >= (1.0 - saturation_eps)))
                    )
                layer_stats.append(entry)
    finally:
        model.train(was_training)
    out: dict[str, Any] = {"n_samples": int(len(X_arr)), "layers": layer_stats}
    if return_inactive_masks:
        out["inactive_masks"] = inactive_masks
    return out


def predict_batched(
    model: Module,
    X: np.ndarray,
    *,
    batch_size: int = 2048,
) -> np.ndarray:
    """Run memory-bounded inference under ``eval()`` and ``no_grad()`` without retaining graphs."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D input matrix; got shape {X_arr.shape}.")
    was_training = model.training
    model.eval()
    chunks: list[np.ndarray] = []
    try:
        with no_grad():
            for start in range(0, X_arr.shape[0], batch_size):
                xb = Tensor(X_arr[start : start + batch_size], requires_grad=False)
                out = model(xb)
                chunks.append(out.numpy())
    finally:
        model.train(was_training)
    return np.concatenate(chunks, axis=0)


class Trainer:
    """Reusable mini-batch training loop with early stopping, partial-batch exact averaging, and checkpointing."""

    def __init__(
        self,
        model: Module,
        optimizer: Optimizer,
        loss_fn: Callable[..., Tensor],
        *,
        batch_size: int | None = 256,
        max_epochs: int = 50,
        seed: int = 42,
        patience: int | None = 10,
        min_delta: float = 1e-5,
        monitor_mode: str = "min",
        max_grad_norm: float | None = None,
        divergence_threshold: float = 1e9,
        loss_tol: float | None = None,
    ) -> None:
        if monitor_mode not in ("min", "max"):
            raise ValueError(f"monitor_mode must be 'min' or 'max'; got {monitor_mode!r}.")
        if batch_size is not None and batch_size < 1:
            raise ValueError(f"batch_size must be >= 1 or None; got {batch_size}.")
        if max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1; got {max_epochs}.")
        if patience is not None and patience < 1:
            raise ValueError(f"patience must be >= 1 or None; got {patience}.")
        if max_grad_norm is not None and (not np.isfinite(max_grad_norm) or max_grad_norm <= 0.0):
            raise ValueError(f"max_grad_norm must be positive and finite; got {max_grad_norm!r}.")
        if loss_tol is not None and (not np.isfinite(loss_tol) or loss_tol < 0.0):
            raise ValueError(f"loss_tol must be non-negative and finite; got {loss_tol!r}.")

        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.batch_size = batch_size
        self.max_epochs = int(max_epochs)
        self.seed = int(seed)
        self.patience = patience
        self.min_delta = float(min_delta)
        self.monitor_mode = monitor_mode
        self.max_grad_norm = max_grad_norm
        self.divergence_threshold = float(divergence_threshold)
        self.loss_tol = float(loss_tol) if loss_tol is not None else None

    def _compute_loss(
        self,
        preds: Tensor,
        targets: np.ndarray,
        weights: np.ndarray | None,
    ) -> Tensor:
        if weights is not None:
            return self.loss_fn(preds, targets, sample_weights=weights)
        return self.loss_fn(preds, targets)

    @staticmethod
    def _validate_dataset_arrays(
        X: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None,
        split_name: str,
        expected_features: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError(f"{split_name} X must be a non-empty 2D matrix; got shape {X_arr.shape}.")
        if expected_features is not None and X_arr.shape[1] != expected_features:
            raise ValueError(
                f"{split_name} X feature count {X_arr.shape[1]} != expected {expected_features}."
            )
        if y_arr.ndim < 1 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError(
                f"{split_name} X ({X_arr.shape[0]}) and y ({y_arr.shape}) sample counts must match."
            )
        if not np.isfinite(X_arr).all():
            raise ValueError(f"{split_name} X contains NaN or infinite values.")
        if not np.isfinite(y_arr).all():
            raise ValueError(f"{split_name} y contains NaN or infinite values.")
        sw_arr: np.ndarray | None = None
        if sample_weights is not None:
            sw_arr = np.asarray(sample_weights, dtype=np.float64)
            if sw_arr.ndim != 1 or sw_arr.shape[0] != X_arr.shape[0]:
                raise ValueError(
                    f"{split_name} sample_weights must be 1D with length {X_arr.shape[0]}; got {sw_arr.shape}."
                )
            if not np.isfinite(sw_arr).all() or np.any(sw_arr < 0.0) or float(np.sum(sw_arr)) <= 0.0:
                raise ValueError(
                    f"{split_name} sample_weights must be finite, non-negative, and have positive sum."
                )
        return X_arr, y_arr, sw_arr

    def evaluate_dataset(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        eval_batch_size: int = 2048,
    ) -> tuple[float, np.ndarray]:
        """Compute exact sample-weighted average loss and concatenated predictions under ``no_grad()``."""
        if isinstance(eval_batch_size, bool) or int(eval_batch_size) < 1:
            raise ValueError(f"eval_batch_size must be an integer >= 1; got {eval_batch_size!r}.")
        ebs = int(eval_batch_size)
        X_arr, y_arr, sw_arr = self._validate_dataset_arrays(
            X, y, sample_weights=sample_weights, split_name="eval"
        )
        n = X_arr.shape[0]
        was_training = self.model.training
        self.model.eval()
        total_weighted_loss = 0.0
        total_weight = 0.0
        preds_chunks: list[np.ndarray] = []
        try:
            with no_grad():
                for start in range(0, n, ebs):
                    end = min(start + ebs, n)
                    xb = Tensor(X_arr[start:end], requires_grad=False)
                    yb = y_arr[start:end]
                    sw_b = sw_arr[start:end] if sw_arr is not None else None
                    out = self.model(xb)
                    loss_val = self._compute_loss(out, yb, sw_b).item()
                    if not np.isfinite(loss_val):
                        raise ValueError("Evaluation loss is non-finite.")
                    # Account accurately for partial last batches (and sample weights when weighted)
                    chunk_w = float(np.sum(sw_b)) if sw_b is not None else float(end - start)
                    total_weighted_loss += loss_val * chunk_w
                    total_weight += chunk_w
                    preds_chunks.append(out.numpy())
        finally:
            self.model.train(was_training)
        return float(total_weighted_loss / max(1e-12, total_weight)), np.concatenate(preds_chunks, axis=0)

    def _is_improved(self, current: float, best: float | None) -> bool:
        if best is None:
            return True
        if self.monitor_mode == "min":
            return current < (best - self.min_delta)
        return current > (best + self.min_delta)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        *,
        X_dev: np.ndarray | None = None,
        y_dev: np.ndarray | None = None,
        eval_metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
        sample_weights: np.ndarray | None = None,
        dev_sample_weights: np.ndarray | None = None,
        resume_checkpoint: Path | str | None = None,
        save_checkpoint_path: Path | str | None = None,
        architecture: dict[str, Any] | None = None,
        feature_ordering: Sequence[str] = (),
    ) -> dict[str, Any]:
        """Train ``self.model`` using mini-batch SGD/Adam with optional early stopping & checkpointing."""
        X_tr, y_tr, sw_tr = self._validate_dataset_arrays(
            X_train, y_train, sample_weights=sample_weights, split_name="train"
        )
        n_samples = X_tr.shape[0]
        if (X_dev is None) != (y_dev is None):
            raise ValueError("X_dev and y_dev must both be provided together or both omitted.")
        X_dv: np.ndarray | None = None
        y_dv: np.ndarray | None = None
        sw_dv: np.ndarray | None = None
        if X_dev is not None and y_dev is not None:
            X_dv, y_dv, sw_dv = self._validate_dataset_arrays(
                X_dev,
                y_dev,
                sample_weights=dev_sample_weights,
                split_name="dev",
                expected_features=X_tr.shape[1],
            )
        elif dev_sample_weights is not None:
            raise ValueError("dev_sample_weights requires X_dev and y_dev.")

        if resume_checkpoint is not None:
            restored = load_training_checkpoint(
                resume_checkpoint,
                model=self.model,
                optimizer=self.optimizer,
                architecture=architecture,
                feature_ordering=list(feature_ordering) if feature_ordering else None,
            )
            rng = restored["rng"]
            start_epoch = restored["epoch"] + 1
            best_epoch = restored["best_epoch"]
            best_metric = restored["best_metric"]
            epochs_no_imp = restored["epochs_without_improvement"]
            best_state = restored["best_state_dict"]
            history = restored["training_history"]
        else:
            self.optimizer.reset()
            rng = np.random.default_rng(self.seed)
            start_epoch = 1
            best_epoch = 0
            best_metric = None
            epochs_no_imp = 0
            best_state = None
            history = {
                "epoch": [],
                "train_loss": [],
                "dev_loss": [],
                "dev_metric": [],
                "grad_norm": [],
                "param_norm": [],
                "epoch_duration_sec": [],
            }

        is_full_batch = self.batch_size is None or self.batch_size >= n_samples
        diverged = False
        interrupted = False
        stop_reason = "max_epochs_reached"
        prev_train_loss: float | None = history["train_loss"][-1] if history["train_loss"] else None
        t_fit_start = time.perf_counter()

        try:
            for epoch in range(start_epoch, self.max_epochs + 1):
                t_ep = time.perf_counter()
                self.model.train(True)
                batches = (
                    (np.arange(n_samples, dtype=np.int64),)
                    if is_full_batch
                    else iter_batches(n_samples, int(self.batch_size), shuffle=True, rng=rng)
                )
                epoch_grad_norms: list[float] = []

                for idx in batches:
                    self.model.zero_grad()
                    xb = Tensor(X_tr[idx], requires_grad=False)
                    yb = y_tr[idx]
                    sw_b = sw_tr[idx] if sw_tr is not None else None
                    preds = self.model(xb)
                    loss = self._compute_loss(preds, yb, sw_b)
                    loss_val = loss.item()
                    if not np.isfinite(loss_val) or loss_val > self.divergence_threshold:
                        diverged = True
                        stop_reason = "diverged_loss"
                        break

                    try:
                        loss.backward()
                    except ValueError:
                        diverged = True
                        stop_reason = "diverged_nonfinite_gradient"
                        break

                    gnorm = compute_total_gradient_norm(self.model)
                    if not np.isfinite(gnorm):
                        diverged = True
                        stop_reason = "diverged_nonfinite_gradient"
                        break
                    if self.max_grad_norm is not None and gnorm > self.max_grad_norm:
                        scale = self.max_grad_norm / (gnorm + 1e-12)
                        for param in self.model.parameters():
                            if param.grad is not None:
                                param.grad = param.grad * scale
                        gnorm = float(self.max_grad_norm)

                    epoch_grad_norms.append(gnorm)
                    try:
                        optimizer_step(self.model.parameters(), self.optimizer)
                    except ValueError:
                        diverged = True
                        stop_reason = "diverged_parameter_overflow"
                        break

                if diverged:
                    break

                train_loss_ep, _ = self.evaluate_dataset(X_tr, y_tr, sample_weights=sw_tr)
                pnorm_ep = compute_parameter_norm(self.model)
                mean_gnorm_ep = float(np.mean(epoch_grad_norms)) if epoch_grad_norms else 0.0

                dev_loss_ep: float | None = None
                dev_metric_ep: float | None = None
                if X_dv is not None and y_dv is not None:
                    dev_loss_ep, dev_preds = self.evaluate_dataset(
                        X_dv, y_dv, sample_weights=sw_dv
                    )
                    monitored = (
                        float(eval_metric_fn(y_dv, dev_preds))
                        if eval_metric_fn is not None
                        else float(dev_loss_ep)
                    )
                    if not np.isfinite(monitored):
                        raise ValueError(f"Monitored development metric must be finite; got {monitored!r}.")
                    dev_metric_ep = monitored
                    if self._is_improved(monitored, best_metric):
                        best_metric = monitored
                        best_epoch = epoch
                        best_state = self.model.state_dict()
                        epochs_no_imp = 0
                    else:
                        epochs_no_imp += 1

                history["epoch"].append(int(epoch))
                history["train_loss"].append(float(train_loss_ep))
                history["dev_loss"].append(dev_loss_ep)
                history["dev_metric"].append(dev_metric_ep)
                history["grad_norm"].append(mean_gnorm_ep)
                history["param_norm"].append(pnorm_ep)
                history["epoch_duration_sec"].append(float(time.perf_counter() - t_ep))

                if save_checkpoint_path is not None:
                    save_training_checkpoint(
                        save_checkpoint_path,
                        model=self.model,
                        optimizer=self.optimizer,
                        rng=rng,
                        epoch=epoch,
                        best_epoch=best_epoch,
                        best_metric=best_metric,
                        epochs_without_improvement=epochs_no_imp,
                        best_state_dict=best_state,
                        training_history=history,
                        architecture=architecture or {"model": type(self.model).__name__},
                        feature_ordering=feature_ordering,
                        seed=self.seed,
                    )

                if (
                    self.loss_tol is not None
                    and prev_train_loss is not None
                    and abs(prev_train_loss - float(train_loss_ep)) <= self.loss_tol
                ):
                    stop_reason = "converged_loss_tolerance"
                    break
                prev_train_loss = float(train_loss_ep)

                if self.patience is not None and X_dev is not None and epochs_no_imp >= self.patience:
                    stop_reason = "early_stopping"
                    break
        except KeyboardInterrupt:
            interrupted = True
            stop_reason = "interrupted"

        if best_state is not None and not diverged and not interrupted:
            self.model.load_state_dict(best_state, strict=True)

        self.model.eval()
        converged = stop_reason == "converged_loss_tolerance"
        if diverged:
            status = "diverged"
        elif interrupted:
            status = "interrupted"
        elif converged:
            status = "converged"
        elif stop_reason == "early_stopping":
            status = "early_stopped"
        else:
            status = "completed_budget"

        return {
            "status": status,
            "training_completed": (not diverged) and (not interrupted),
            "completed_budget": stop_reason == "max_epochs_reached",
            "early_stopped": stop_reason == "early_stopping",
            "converged": converged,
            "diverged": diverged,
            "interrupted": interrupted,
            "stop_reason": stop_reason,
            "epochs_completed": len(history["epoch"]),
            "best_epoch": int(best_epoch),
            "best_metric": float(best_metric) if best_metric is not None else None,
            "updates_completed": int(self.optimizer.update_count),
            "train_duration_sec": float(time.perf_counter() - t_fit_start),
            "history": history,
        }
