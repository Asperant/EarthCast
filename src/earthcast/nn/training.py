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
from earthcast.nn.clipping import clip_grad_norm, clip_grad_value, compute_stable_global_norm
from earthcast.nn.dropout import Dropout
from earthcast.nn.layers import Linear
from earthcast.nn.module import Module
from earthcast.nn.normalization import BatchNorm1d, LayerNorm
from earthcast.nn.residual import ResidualBlock
from earthcast.nn.schedulers import LRScheduler
from earthcast.nn.sequential import Sequential
from earthcast.optimization.adamw import AdamW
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
    dropout_p: float = 0.0,
    norm_type: str | None = None,
    norm_position: str = "post",
    residual: bool = False,
) -> Sequential:
    """Build a feed-forward ``Sequential`` MLP or Residual MLP with deterministic seeds."""
    norm_key = None if norm_type is None or str(norm_type).lower() in ("none", "") else str(norm_type).lower()
    if norm_key not in (None, "batchnorm", "layernorm", "batchnorm1d"):
        raise ValueError(f"Unsupported norm_type {norm_type!r}; expected None, 'batchnorm', or 'layernorm'.")
    if norm_key == "batchnorm1d":
        norm_key = "batchnorm"
    drop_p = float(dropout_p)

    def _norm_mod(width: int) -> Module:
        return BatchNorm1d(width) if norm_key == "batchnorm" else LayerNorm(width)

    layers: list[Module] = []
    prev_dim = int(in_features)
    if residual and len(hidden_dims) > 0:
        stem_dim = int(hidden_dims[0])
        layers.append(
            Linear(
                prev_dim,
                stem_dim,
                bias=(norm_key != "batchnorm"),
                init_method=init_method,
                seed=int(seed),
            )
        )
        if norm_key is not None:
            layers.append(_norm_mod(stem_dim))
        layers.append(make_activation(activation))
        if drop_p > 0.0:
            layers.append(Dropout(drop_p, seed=int(seed) + 17))
        prev_dim = stem_dim

        # Add one ResidualBlock per remaining hidden stage (or one identity block if len==1)
        block_targets = hidden_dims[1:] if len(hidden_dims) > 1 else [stem_dim]
        for b_idx, h_dim in enumerate(block_targets):
            layers.append(
                ResidualBlock(
                    prev_dim,
                    int(h_dim),
                    activation=activation,
                    norm_type=norm_key,
                    norm_position=norm_position,
                    dropout_p=drop_p,
                    init_method=init_method,
                    seed=int(seed) + (b_idx + 1) * 101,
                )
            )
            prev_dim = int(h_dim)
        if norm_key is not None and norm_position == "pre":
            layers.append(_norm_mod(prev_dim))
    else:
        for idx, h_dim in enumerate(hidden_dims):
            layer_seed = int(seed) + idx * 101
            h_int = int(h_dim)
            layers.append(
                Linear(
                    prev_dim,
                    h_int,
                    bias=(norm_key != "batchnorm"),
                    init_method=init_method,
                    seed=layer_seed,
                )
            )
            if norm_key is not None:
                layers.append(_norm_mod(h_int))
            layers.append(make_activation(activation))
            if drop_p > 0.0:
                layers.append(Dropout(drop_p, seed=layer_seed + 17))
            prev_dim = h_int

    out_init = output_init_method if output_init_method is not None else init_method
    layers.append(
        Linear(
            prev_dim,
            int(out_features),
            bias=use_output_bias,
            init_method=out_init,
            seed=int(seed) + max(1, len(hidden_dims)) * 101 if residual else int(seed) + len(hidden_dims) * 101,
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
    from earthcast.nn.spatial import BatchNorm2d, GroupNorm

    wd = float(weight_decay)
    if not np.isfinite(wd) or wd < 0.0:
        raise ValueError(f"weight_decay must be finite and non-negative; got {weight_decay!r}.")

    no_decay_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, (BatchNorm1d, BatchNorm2d, GroupNorm, LayerNorm)):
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


def _validate_x_input(
    X: Any,
    *,
    split_name: str,
    expected_features: int | None = None,
) -> tuple[Any, int]:
    """Validate 2D/ND NumPy array or dict of aligned multi-input arrays for NN training/inference."""
    if isinstance(X, dict):
        if not X:
            raise ValueError(f"{split_name} dict input cannot be empty.")
        cleaned: dict[str, np.ndarray] = {}
        n_rows: int | None = None
        for key, val in X.items():
            arr = np.asarray(val, dtype=np.float64)
            if arr.ndim < 2 or arr.shape[0] == 0 or any(int(d) == 0 for d in arr.shape):
                raise ValueError(
                    f"{split_name} input[{key!r}] must be non-empty >=2D array; got shape {arr.shape}."
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"{split_name} input[{key!r}] contains NaN or infinite values.")
            if n_rows is None:
                n_rows = int(arr.shape[0])
            elif int(arr.shape[0]) != n_rows:
                raise ValueError(
                    f"{split_name} multi-input batch size mismatch: {key!r} has {arr.shape[0]} != {n_rows}."
                )
            cleaned[str(key)] = arr
        assert n_rows is not None
        return cleaned, n_rows

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim < 2 or X_arr.shape[0] == 0 or any(int(d) == 0 for d in X_arr.shape):
        raise ValueError(f"{split_name} X must be a non-empty >=2D array; got shape {X_arr.shape}.")
    if expected_features is not None and X_arr.shape[1] != expected_features:
        raise ValueError(
            f"{split_name} X feature count {X_arr.shape[1]} != expected {expected_features}."
        )
    if not np.isfinite(X_arr).all():
        raise ValueError(f"{split_name} X contains NaN or infinite values.")
    return X_arr, int(X_arr.shape[0])


def _slice_x_to_tensor(X: Any, idx: Any) -> Any:
    if isinstance(X, dict):
        return {k: Tensor(v[idx], requires_grad=False) for k, v in X.items()}
    return Tensor(X[idx], requires_grad=False)


def predict_batched(
    model: Module,
    X: Any,
    *,
    batch_size: int = 2048,
) -> np.ndarray:
    """Run memory-bounded inference under ``eval()`` and ``no_grad()`` without retaining graphs."""
    X_clean, n_samples = _validate_x_input(X, split_name="predict")
    was_training = model.training
    model.eval()
    chunks: list[np.ndarray] = []
    try:
        with no_grad():
            for start in range(0, n_samples, batch_size):
                xb = _slice_x_to_tensor(X_clean, slice(start, start + batch_size))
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
        clip_grad_value_thr: float | None = None,
        scheduler: LRScheduler | None = None,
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
        if clip_grad_value_thr is not None and (
            not np.isfinite(clip_grad_value_thr) or clip_grad_value_thr <= 0.0
        ):
            raise ValueError(
                f"clip_grad_value_thr must be positive and finite; got {clip_grad_value_thr!r}."
            )
        if scheduler is not None and not isinstance(scheduler, LRScheduler):
            raise TypeError(f"scheduler must be an LRScheduler; got {type(scheduler).__name__}.")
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
        self.max_grad_norm = float(max_grad_norm) if max_grad_norm is not None else None
        self.clip_grad_value_thr = (
            float(clip_grad_value_thr) if clip_grad_value_thr is not None else None
        )
        self.scheduler = scheduler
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
        X: Any,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None,
        split_name: str,
        expected_features: int | None = None,
    ) -> tuple[Any, np.ndarray, np.ndarray | None]:
        X_clean, n_rows = _validate_x_input(
            X, split_name=split_name, expected_features=expected_features
        )
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim < 1 or y_arr.shape[0] != n_rows:
            raise ValueError(
                f"{split_name} X ({n_rows}) and y ({y_arr.shape}) sample counts must match."
            )
        if not np.isfinite(y_arr).all():
            raise ValueError(f"{split_name} y contains NaN or infinite values.")
        sw_arr: np.ndarray | None = None
        if sample_weights is not None:
            sw_arr = np.asarray(sample_weights, dtype=np.float64)
            if sw_arr.ndim != 1 or sw_arr.shape[0] != n_rows:
                raise ValueError(
                    f"{split_name} sample_weights must be 1D with length {n_rows}; got {sw_arr.shape}."
                )
            if not np.isfinite(sw_arr).all() or np.any(sw_arr < 0.0) or float(np.sum(sw_arr)) <= 0.0:
                raise ValueError(
                    f"{split_name} sample_weights must be finite, non-negative, and have positive sum."
                )
        return X_clean, y_arr, sw_arr

    def evaluate_dataset(
        self,
        X: Any,
        y: np.ndarray,
        *,
        sample_weights: np.ndarray | None = None,
        eval_batch_size: int = 2048,
    ) -> tuple[float, np.ndarray]:
        """Compute exact sample-weighted average loss and concatenated predictions under ``no_grad()``."""
        if isinstance(eval_batch_size, bool) or int(eval_batch_size) < 1:
            raise ValueError(f"eval_batch_size must be an integer >= 1; got {eval_batch_size!r}.")
        ebs = int(eval_batch_size)
        X_clean, y_arr, sw_arr = self._validate_dataset_arrays(
            X, y, sample_weights=sample_weights, split_name="eval"
        )
        n = int(y_arr.shape[0])
        was_training = self.model.training
        self.model.eval()
        total_weighted_loss = 0.0
        total_weight = 0.0
        preds_chunks: list[np.ndarray] = []
        try:
            with no_grad():
                for start in range(0, n, ebs):
                    end = min(start + ebs, n)
                    xb = _slice_x_to_tensor(X_clean, slice(start, end))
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
        X_train: Any,
        y_train: np.ndarray,
        *,
        X_dev: Any | None = None,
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
        n_samples = int(y_tr.shape[0])
        if (X_dev is None) != (y_dev is None):
            raise ValueError("X_dev and y_dev must both be provided together or both omitted.")
        X_dv: Any | None = None
        y_dv: np.ndarray | None = None
        sw_dv: np.ndarray | None = None
        if X_dev is not None and y_dev is not None:
            exp_feats = None if isinstance(X_tr, dict) else int(X_tr.shape[1])
            X_dv, y_dv, sw_dv = self._validate_dataset_arrays(
                X_dev,
                y_dev,
                sample_weights=dev_sample_weights,
                split_name="dev",
                expected_features=exp_feats,
            )
            if isinstance(X_tr, dict):
                if not isinstance(X_dv, dict) or set(X_tr.keys()) != set(X_dv.keys()):
                    raise ValueError("dev dict input keys must match train dict input keys.")
                for k in X_tr:
                    if X_tr[k].shape[1:] != X_dv[k].shape[1:]:
                        raise ValueError(f"dev input[{k!r}] shape {X_dv[k].shape[1:]} != train {X_tr[k].shape[1:]}.")
            elif X_dv.shape[1:] != X_tr.shape[1:]:
                raise ValueError(f"dev X shape {X_dv.shape[1:]} != train X shape {X_tr.shape[1:]}.")
        elif dev_sample_weights is not None:
            raise ValueError("dev_sample_weights requires X_dev and y_dev.")

        if self.scheduler is not None and self.scheduler.step_unit == "metric" and X_dv is None:
            raise ValueError("Metric-based ReduceLROnPlateau scheduler requires X_dev and y_dev.")

        if isinstance(self.optimizer, AdamW) and self.optimizer.param_weight_decays is None:
            self.optimizer.set_param_weight_decays(
                build_adamw_weight_decays(self.model, self.optimizer.weight_decay)
            )

        if resume_checkpoint is not None:
            restored = load_training_checkpoint(
                resume_checkpoint,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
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
            clipped_updates = int(history.get("_clipped_updates", 0))
            total_updates = int(history.get("_total_updates", self.optimizer.update_count))
            numerical_failures = int(history.get("_numerical_failures", 0))
        else:
            self.optimizer.reset()
            rng = np.random.default_rng(self.seed)
            start_epoch = 1
            best_epoch = 0
            best_metric = None
            epochs_no_imp = 0
            best_state = None
            clipped_updates = 0
            total_updates = 0
            numerical_failures = 0
            history = {
                "epoch": [],
                "train_loss": [],
                "dev_loss": [],
                "dev_metric": [],
                "grad_norm": [],
                "pre_clip_grad_norm": [],
                "param_norm": [],
                "lr": [],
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
                epoch_pre_clip_norms: list[float] = []
                epoch_grad_norms: list[float] = []

                for idx in batches:
                    self.model.zero_grad()
                    xb = _slice_x_to_tensor(X_tr, idx)
                    yb = y_tr[idx]
                    sw_b = sw_tr[idx] if sw_tr is not None else None
                    preds = self.model(xb)
                    loss = self._compute_loss(preds, yb, sw_b)
                    loss_val = loss.item()
                    if not np.isfinite(loss_val) or loss_val > self.divergence_threshold:
                        diverged = True
                        numerical_failures += 1
                        stop_reason = "diverged_loss"
                        break

                    try:
                        loss.backward()
                    except ValueError:
                        diverged = True
                        numerical_failures += 1
                        stop_reason = "diverged_nonfinite_gradient"
                        break

                    pre_gnorm = compute_stable_global_norm(
                        [np.asarray(p.grad, dtype=np.float64) for p in self.model.parameters() if p.grad is not None]
                    )
                    if not np.isfinite(pre_gnorm) or any(
                        p.grad is not None and not np.isfinite(p.grad).all()
                        for p in self.model.parameters()
                    ):
                        diverged = True
                        numerical_failures += 1
                        stop_reason = "diverged_nonfinite_gradient"
                        break

                    post_gnorm = pre_gnorm
                    was_clipped = False
                    if self.clip_grad_value_thr is not None:
                        v_res = clip_grad_value(self.model.parameters(), self.clip_grad_value_thr)
                        post_gnorm = v_res["post_clip_norm"]
                        was_clipped = was_clipped or v_res["clipped"]
                    if self.max_grad_norm is not None:
                        n_res = clip_grad_norm(self.model.parameters(), self.max_grad_norm)
                        post_gnorm = n_res["post_clip_norm"]
                        was_clipped = was_clipped or n_res["clipped"]

                    epoch_pre_clip_norms.append(pre_gnorm)
                    epoch_grad_norms.append(post_gnorm)
                    if was_clipped:
                        clipped_updates += 1

                    try:
                        optimizer_step(self.model.parameters(), self.optimizer)
                    except ValueError:
                        diverged = True
                        numerical_failures += 1
                        stop_reason = "diverged_parameter_overflow"
                        break

                    total_updates += 1
                    if self.scheduler is not None and self.scheduler.step_unit == "update":
                        self.scheduler.step()

                if diverged:
                    break

                train_loss_ep, _ = self.evaluate_dataset(X_tr, y_tr, sample_weights=sw_tr)
                pnorm_ep = compute_parameter_norm(self.model)
                mean_pre_ep = float(np.mean(epoch_pre_clip_norms)) if epoch_pre_clip_norms else 0.0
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

                if self.scheduler is not None:
                    if self.scheduler.step_unit == "epoch":
                        self.scheduler.step()
                    elif self.scheduler.step_unit == "metric":
                        assert dev_metric_ep is not None
                        self.scheduler.step(dev_metric_ep)

                history["epoch"].append(int(epoch))
                history["train_loss"].append(float(train_loss_ep))
                history["dev_loss"].append(dev_loss_ep)
                history["dev_metric"].append(dev_metric_ep)
                history["grad_norm"].append(mean_gnorm_ep)
                history.setdefault("pre_clip_grad_norm", []).append(mean_pre_ep)
                history["param_norm"].append(pnorm_ep)
                history.setdefault("lr", []).append(float(self.optimizer.learning_rate))
                history["epoch_duration_sec"].append(float(time.perf_counter() - t_ep))

                if save_checkpoint_path is not None:
                    ckpt_history = {
                        **history,
                        "_clipped_updates": int(clipped_updates),
                        "_total_updates": int(total_updates),
                        "_numerical_failures": int(numerical_failures),
                    }
                    save_training_checkpoint(
                        save_checkpoint_path,
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        rng=rng,
                        epoch=epoch,
                        best_epoch=best_epoch,
                        best_metric=best_metric,
                        epochs_without_improvement=epochs_no_imp,
                        best_state_dict=best_state,
                        training_history=ckpt_history,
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

        clean_history = {k: v for k, v in history.items() if not k.startswith("_")}
        return {
            "status": status,
            "training_completed": (not diverged) and (not interrupted),
            "completed_budget": stop_reason == "max_epochs_reached",
            "early_stopped": stop_reason == "early_stopping",
            "converged": converged,
            "diverged": diverged,
            "interrupted": interrupted,
            "stop_reason": stop_reason,
            "epochs_completed": len(clean_history["epoch"]),
            "best_epoch": int(best_epoch),
            "best_metric": float(best_metric) if best_metric is not None else None,
            "updates_completed": int(self.optimizer.update_count),
            "clipped_updates": int(clipped_updates),
            "clipped_fraction": float(clipped_updates / max(1, total_updates)),
            "numerical_failures": int(numerical_failures),
            "final_lr": float(self.optimizer.learning_rate),
            "train_duration_sec": float(time.perf_counter() - t_fit_start),
            "history": clean_history,
        }
