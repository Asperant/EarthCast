"""Safe JSON + NPZ (no-pickle) checkpoint serialization for inference and resumable training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from earthcast.nn.module import Module
from earthcast.optimization.base import Optimizer


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _save_state_npz(npz_path: Path, state_dict: dict[str, np.ndarray]) -> None:
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for name, arr in state_dict.items():
        raw = np.asarray(arr)
        if raw.dtype == np.object_ or raw.dtype == np.bool_:
            raise ValueError(f"Unsupported dtype {raw.dtype} in checkpoints (key '{name}').")
        clean = raw.astype(np.int64) if np.issubdtype(raw.dtype, np.integer) else raw.astype(np.float64)
        if not np.isfinite(clean).all():
            raise ValueError(f"Non-finite values in state '{name}' cannot be checkpointed.")
        arrays[str(name)] = clean
    np.savez(npz_path, **arrays)


def _load_state_npz(npz_path: Path, expected_names: list[str] | None = None) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as archive:
        keys = list(archive.files)
        if expected_names is not None and keys != expected_names:
            raise ValueError(
                f"Checkpoint state ordering mismatch: {keys} != {expected_names}."
            )
        out: dict[str, np.ndarray] = {}
        for k in keys:
            raw = np.asarray(archive[k])
            arr = raw.astype(np.int64) if np.issubdtype(raw.dtype, np.integer) else raw.astype(np.float64)
            if not np.isfinite(arr).all():
                raise ValueError(f"Loaded checkpoint state '{k}' contains non-finite values.")
            out[k] = arr.copy()
    return out


def save_inference_checkpoint(
    base_path: Path | str,
    *,
    model: Module,
    architecture: dict[str, Any],
    feature_ordering: list[str] | tuple[str, ...],
    input_standardizer_state: dict[str, Any] | None = None,
    target_scaler_state: dict[str, Any] | None = None,
    target_definition: dict[str, Any] | None = None,
    threshold: float | None = None,
    calibration_state: dict[str, Any] | None = None,
    seed: int | None = None,
    git_commit: str | None = None,
    dataset_identity: dict[str, Any] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    """Save an inference-only checkpoint (``<base>.meta.json`` + ``<base>.weights.npz``)."""
    base = Path(base_path)
    meta_path = Path(f"{base}.meta.json")
    npz_path = Path(f"{base}.weights.npz")

    state_dict = model.state_dict()
    _save_state_npz(npz_path, state_dict)

    payload: dict[str, Any] = {
        "checkpoint_type": "inference",
        "architecture": architecture,
        "parameter_names": list(state_dict.keys()),
        "buffer_names": [name for name, _ in model.named_buffers(persistent_only=True)],
        "parameter_shapes": {k: list(v.shape) for k, v in state_dict.items()},
        "parameter_count": int(sum(v.size for v in state_dict.values())),
        "feature_ordering": list(feature_ordering),
        "input_standardizer_state": input_standardizer_state,
        "target_scaler_state": target_scaler_state,
        "target_definition": target_definition,
        "threshold": float(threshold) if threshold is not None else None,
        "calibration_state": calibration_state,
        "seed": int(seed) if seed is not None else None,
        "git_commit": git_commit,
        "dataset_identity": dataset_identity,
        "extra_metadata": extra_metadata or {},
    }
    _write_json(meta_path, payload)
    return meta_path, npz_path


def load_inference_checkpoint(
    base_path: Path | str,
    *,
    model: Module | None = None,
) -> dict[str, Any]:
    """Load and validate an inference checkpoint, optionally restoring ``model`` weights and buffers."""
    base = Path(base_path)
    meta_path = Path(f"{base}.meta.json")
    npz_path = Path(f"{base}.weights.npz")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    state_dict = _load_state_npz(npz_path, expected_names=list(meta["parameter_names"]))
    if model is not None:
        model.load_state_dict(state_dict, strict=True)
    return {"metadata": meta, "state_dict": state_dict, "meta_path": meta_path, "npz_path": npz_path}


def _collect_dropout_rng_states(model: Module) -> dict[str, dict[str, Any]]:
    from earthcast.nn.dropout import Dropout

    states: dict[str, dict[str, Any]] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, Dropout):
            states[name] = mod.get_rng_state()
    return states


def save_training_checkpoint(
    base_path: Path | str,
    *,
    model: Module,
    optimizer: Optimizer,
    rng: np.random.Generator,
    epoch: int,
    best_epoch: int,
    best_metric: float | None,
    epochs_without_improvement: int,
    best_state_dict: dict[str, np.ndarray] | None,
    training_history: dict[str, Any],
    architecture: dict[str, Any],
    feature_ordering: list[str] | tuple[str, ...],
    seed: int | None = None,
    scheduler: Any | None = None,
) -> tuple[Path, Path]:
    """Save a resumable training checkpoint including parameters, buffers, optimizer, scheduler, and RNG states."""
    base = Path(base_path)
    meta_path = Path(f"{base}.train.meta.json")
    npz_path = Path(f"{base}.train.weights.npz")

    current_state = model.state_dict()
    _save_state_npz(npz_path, current_state)

    best_npz_path: Path | None = None
    if best_state_dict is not None:
        best_npz_path = Path(f"{base}.train.best_weights.npz")
        _save_state_npz(best_npz_path, best_state_dict)

    payload: dict[str, Any] = {
        "checkpoint_type": "resumable_training",
        "architecture": architecture,
        "parameter_names": list(current_state.keys()),
        "buffer_names": [name for name, _ in model.named_buffers(persistent_only=True)],
        "feature_ordering": list(feature_ordering),
        "seed": int(seed) if seed is not None else None,
        "epoch": int(epoch),
        "best_epoch": int(best_epoch),
        "best_metric": float(best_metric) if best_metric is not None else None,
        "epochs_without_improvement": int(epochs_without_improvement),
        "has_best_weights": best_npz_path is not None,
        "optimizer_state": optimizer.get_state(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "rng_state": rng.bit_generator.state,
        "dropout_rng_states": _collect_dropout_rng_states(model),
        "training_history": training_history,
    }
    _write_json(meta_path, payload)
    return meta_path, npz_path


def _validate_optimizer_config_match(
    saved_cfg: dict[str, Any],
    live_cfg: dict[str, Any],
    *,
    allow_lr_mismatch: bool = False,
) -> None:
    if saved_cfg.get("name") != live_cfg.get("name"):
        raise ValueError(
            f"Resume optimizer mismatch: checkpoint has {saved_cfg.get('name')!r}, "
            f"got {live_cfg.get('name')!r}."
        )
    all_keys = set(saved_cfg.keys()) | set(live_cfg.keys())
    for k in sorted(all_keys):
        if allow_lr_mismatch and k == "learning_rate":
            continue
        v_saved = saved_cfg.get(k)
        v_live = live_cfg.get(k)
        if isinstance(v_saved, float) or isinstance(v_live, float):
            if v_saved is None or v_live is None or not np.isclose(float(v_saved), float(v_live), rtol=1e-12, atol=1e-15):
                raise ValueError(
                    f"Resume optimizer config mismatch for '{k}': checkpoint={v_saved!r}, current={v_live!r}."
                )
        elif v_saved != v_live:
            raise ValueError(
                f"Resume optimizer config mismatch for '{k}': checkpoint={v_saved!r}, current={v_live!r}."
            )


def load_training_checkpoint(
    base_path: Path | str,
    *,
    model: Module,
    optimizer: Optimizer,
    scheduler: Any | None = None,
    architecture: dict[str, Any] | None = None,
    feature_ordering: list[str] | tuple[str, ...] | None = None,
    allow_lr_mismatch: bool = False,
) -> dict[str, Any]:
    """Validate and atomically restore parameters, buffers, optimizer, scheduler, and RNG states."""
    from earthcast.nn.dropout import Dropout

    base = Path(base_path)
    meta_path = Path(f"{base}.train.meta.json")
    npz_path = Path(f"{base}.train.weights.npz")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("checkpoint_type") != "resumable_training":
        raise ValueError("Checkpoint is not a resumable_training checkpoint.")

    if architecture is not None and meta.get("architecture") != architecture:
        raise ValueError(
            f"Resume architecture mismatch: checkpoint={meta.get('architecture')!r}, current={architecture!r}."
        )
    if feature_ordering is not None and list(meta.get("feature_ordering", [])) != list(feature_ordering):
        raise ValueError(
            "Resume feature_ordering mismatch: "
            f"checkpoint={meta.get('feature_ordering')!r}, current={list(feature_ordering)!r}."
        )

    saved_sched = meta.get("scheduler_state")
    if (saved_sched is None) != (scheduler is None):
        raise ValueError("Resume scheduler mismatch: checkpoint scheduler presence differs from Trainer.")
    if saved_sched is not None and scheduler is not None:
        if saved_sched.get("config") != scheduler.get_config():
            raise ValueError(
                f"Resume scheduler config mismatch: checkpoint={saved_sched.get('config')!r}, "
                f"current={scheduler.get_config()!r}."
            )

    opt_payload = meta.get("optimizer_state")
    if not isinstance(opt_payload, dict) or "config" not in opt_payload:
        raise ValueError("Checkpoint missing valid 'optimizer_state.config'.")
    _validate_optimizer_config_match(
        opt_payload["config"],
        optimizer.get_config(),
        allow_lr_mismatch=allow_lr_mismatch or (scheduler is not None),
    )

    expected_names = list(meta["parameter_names"])
    state_dict = _load_state_npz(npz_path, expected_names=expected_names)
    best_state_dict = None
    if meta.get("has_best_weights"):
        best_npz = Path(f"{base}.train.best_weights.npz")
        best_state_dict = _load_state_npz(best_npz, expected_names=expected_names)

    rng = np.random.default_rng()
    try:
        rng.bit_generator.state = meta["rng_state"]
    except Exception as exc:
        raise ValueError(f"Invalid checkpoint RNG state: {exc}") from exc

    saved_dropout_rng = meta.get("dropout_rng_states", {})
    live_dropouts = {name: mod for name, mod in model.named_modules() if isinstance(mod, Dropout)}
    if set(saved_dropout_rng.keys()) != set(live_dropouts.keys()):
        raise ValueError(
            f"Resume Dropout module mismatch: checkpoint={sorted(saved_dropout_rng)}, "
            f"live={sorted(live_dropouts)}."
        )

    prev_model_state = model.state_dict()
    prev_opt_state = optimizer.get_state()
    prev_sched_state = scheduler.state_dict() if scheduler is not None else None
    prev_dropout_rng = {name: mod.get_rng_state() for name, mod in live_dropouts.items()}
    try:
        model.load_state_dict(state_dict, strict=True)
        optimizer.load_state(opt_payload)
        if scheduler is not None and saved_sched is not None:
            scheduler.load_state_dict(saved_sched)
        for name, mod in live_dropouts.items():
            mod.set_rng_state(saved_dropout_rng[name])
    except Exception:
        model.load_state_dict(prev_model_state, strict=True)
        optimizer.load_state(prev_opt_state)
        if scheduler is not None and prev_sched_state is not None:
            scheduler.load_state_dict(prev_sched_state)
        for name, mod in live_dropouts.items():
            mod.set_rng_state(prev_dropout_rng[name])
        raise

    return {
        "metadata": meta,
        "rng": rng,
        "epoch": int(meta["epoch"]),
        "best_epoch": int(meta["best_epoch"]),
        "best_metric": meta["best_metric"],
        "epochs_without_improvement": int(meta["epochs_without_improvement"]),
        "best_state_dict": best_state_dict,
        "training_history": meta["training_history"],
    }
