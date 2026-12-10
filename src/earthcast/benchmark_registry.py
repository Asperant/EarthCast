"""Reusable verified artifact serialization, provenance tracking, and persisted benchmark registry."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn as torch_nn


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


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


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


# ---------------------------------------------------------------------------
# Source-Code & Configuration Provenance
# ---------------------------------------------------------------------------


def compute_source_provenance(config_payload: Any | None = None) -> dict[str, Any]:
    """Capture committed git identity, source-tree cleanliness, and source/config SHA-256."""
    commit = "unknown"
    dirty_all = True
    uncommitted_source: list[str] = []
    generated_reports: list[str] = []
    other_dirty: list[str] = []

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        porcelain = subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL)
        lines = [ln for ln in porcelain.splitlines() if ln.strip()]
        dirty_all = len(lines) > 0
        for ln in lines:
            path_part = ln[3:].strip().split(" -> ")[-1]
            if path_part.startswith(("src/", "tests/", "pyproject.toml")):
                uncommitted_source.append(path_part)
            elif path_part.startswith("reports/"):
                generated_reports.append(path_part)
            else:
                other_dirty.append(path_part)
    except Exception:
        pass

    src_hasher = hashlib.sha256()
    root_src = Path("src/earthcast")
    if root_src.exists():
        for py_file in sorted(root_src.rglob("*.py")):
            src_hasher.update(str(py_file).encode("utf-8"))
            src_hasher.update(_sha256_file(py_file).encode("utf-8"))
    if Path("pyproject.toml").exists():
        src_hasher.update(b"pyproject.toml")
        src_hasher.update(_sha256_file(Path("pyproject.toml")).encode("utf-8"))

    return {
        "commit": commit,
        "source_tree_clean": len(uncommitted_source) == 0,
        "dirty_working_tree": dirty_all,
        "uncommitted_source_paths": uncommitted_source,
        "generated_report_paths": generated_reports,
        "other_dirty_paths": other_dirty,
        "source_code_sha256": src_hasher.hexdigest(),
        "config_sha256": _sha256_json(_sanitize_json(config_payload)) if config_payload is not None else None,
    }


# ---------------------------------------------------------------------------
# Pure-JSON Probability Calibrator Serialization (No Pickle / No Refit)
# ---------------------------------------------------------------------------


def serialize_calibrator_bundle(
    platt_state: dict[str, Any],
    iso_state: dict[str, Any],
    *,
    platt_threshold_2023: float,
    isotonic_threshold_2023: float,
) -> dict[str, Any]:
    """Serialize Platt + Isotonic parameters cleanly to JSON-compatible dicts."""
    iso_obj = iso_state["model_obj"]
    return {
        "fitted_on": "2023_development",
        "platt": {
            "coef": float(platt_state["coef"]),
            "intercept": float(platt_state["intercept"]),
            "threshold_2023": float(platt_threshold_2023),
        },
        "isotonic": {
            "x_thresholds": [float(v) for v in np.asarray(iso_obj.X_thresholds_, dtype=np.float64)],
            "y_thresholds": [float(v) for v in np.asarray(iso_obj.y_thresholds_, dtype=np.float64)],
            "threshold_2023": float(isotonic_threshold_2023),
        },
    }


def apply_serialized_calibrator_bundle(
    probs: np.ndarray,
    bundle: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply frozen 2023-fitted Platt and Isotonic calibrators without sklearn or refitting."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    pl_cfg = bundle["platt"]
    z = float(pl_cfg["coef"]) * logits + float(pl_cfg["intercept"])
    p_platt = np.where(z >= 0.0, 1.0 / (1.0 + np.exp(-z)), np.exp(z) / (1.0 + np.exp(z)))

    iso_cfg = bundle["isotonic"]
    xt = np.asarray(iso_cfg["x_thresholds"], dtype=np.float64)
    yt = np.asarray(iso_cfg["y_thresholds"], dtype=np.float64)
    p_iso = np.clip(np.interp(p, xt, yt), 1e-6, 1.0 - 1e-6)
    return p_platt, p_iso


# ---------------------------------------------------------------------------
# Verified Model Checkpoint Serialization (PyTorch weights_only + Native LGBM)
# ---------------------------------------------------------------------------


def resolve_permitted_artifact_path(
    path: Path | str,
    *,
    permitted_root: Path | str | None = None,
) -> Path:
    """Resolve an artifact path and verify it stays strictly inside permitted_root when supplied."""
    resolved = Path(path).resolve()
    if permitted_root is not None:
        root_res = Path(permitted_root).resolve()
        try:
            resolved.relative_to(root_res)
        except ValueError as exc:
            raise PermissionError(
                f"Artifact path {resolved} escapes permitted artifact directory {root_res}."
            ) from exc
    return resolved


def compute_artifact_checksums(ckpt_dir: Path, *, artifact_file: str = "model_state.pt") -> dict[str, str]:
    """Return SHA-256 checksums for both binary/model weights and metadata.json."""
    w_path = ckpt_dir / artifact_file
    m_path = ckpt_dir / "metadata.json"
    if not w_path.exists() or not m_path.exists():
        raise FileNotFoundError(f"Incomplete artifact directory for checksums: {ckpt_dir}")
    return {
        "weights_sha256": _sha256_file(w_path),
        "metadata_sha256": _sha256_file(m_path),
    }


COMPLETED_RUN_INDEX_FILENAME = "completed-run-index.json"

MANDATORY_RESUME_IDENTITY_FIELDS: tuple[str, ...] = (
    "candidate_id",
    "spec_dict",
    "training_algorithm",
    "architecture",
    "seed",
    "dataset_fingerprint",
    "target_fingerprints",
    "origin_fingerprints",
    "train_sample_identity",
    "dev_sample_identity",
    "feature_ordering",
    "normalizer_config_fingerprint",
    "temporal_cache_fingerprint",
    "target_transformation",
    "optimizer_config",
)


def save_completed_run_entry(
    index_path: Path,
    candidate_key: str,
    entry: dict[str, Any],
) -> None:
    """Atomically record a verified completed training entry in the trusted run index."""
    if index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        entries = dict(data.get("entries", {}))
    else:
        entries = {}
    entries[str(candidate_key)] = _sanitize_json(entry)
    _write_json(index_path, {"index_version": "completed_run_v1", "entries": entries})


def verify_completed_run_entry(
    index_path: Path,
    candidate_key: str,
    ckpt_dir: Path,
    expected_identity: dict[str, Any],
    *,
    require_source_match: bool = True,
    artifact_file: str = "model_state.pt",
) -> dict[str, Any]:
    """Verify completed checkpoint against trusted run index, full identity contract, and disk SHA-256s."""
    if not index_path.exists():
        raise FileNotFoundError(f"Trusted completed-run index not found at {index_path}")
    data = json.loads(index_path.read_text(encoding="utf-8"))
    entries = data.get("entries", {})
    if str(candidate_key) not in entries:
        raise KeyError(f"Candidate '{candidate_key}' absent from completed-run index {index_path}")
    entry = entries[str(candidate_key)]
    if entry.get("training_completed") is not True:
        raise ValueError(f"Candidate '{candidate_key}' is not marked training_completed=True in {index_path}")

    for key in MANDATORY_RESUME_IDENTITY_FIELDS:
        if key not in expected_identity:
            raise ValueError(f"Expected resume identity missing field '{key}'.")
        if key not in entry:
            raise ValueError(f"Recorded resume entry missing mandatory field '{key}' for '{candidate_key}'.")
        if _sanitize_json(entry[key]) != _sanitize_json(expected_identity[key]):
            raise ValueError(
                f"Resume identity mismatch on '{key}' for '{candidate_key}': recorded={entry[key]!r} != current={expected_identity[key]!r}"
            )

    if require_source_match and not (entry.get("migration_verified") is True and bool(entry.get("migration_reason"))):
        for src_key in ("original_training_source_commit", "training_source_sha256"):
            if entry.get(src_key) != expected_identity.get(src_key):
                raise ValueError(
                    f"Resume source mismatch on '{src_key}' for '{candidate_key}': "
                    f"recorded={entry.get(src_key)!r} != current={expected_identity.get(src_key)!r}"
                )

    actual_hashes = compute_artifact_checksums(ckpt_dir, artifact_file=artifact_file)
    if entry.get("weights_sha256") != actual_hashes["weights_sha256"]:
        raise ValueError(
            f"Resume artifact weights checksum mismatch for '{candidate_key}': "
            f"actual={actual_hashes['weights_sha256']} != index={entry.get('weights_sha256')}"
        )
    if entry.get("metadata_sha256") != actual_hashes["metadata_sha256"]:
        raise ValueError(
            f"Resume artifact metadata checksum mismatch for '{candidate_key}': "
            f"actual={actual_hashes['metadata_sha256']} != index={entry.get('metadata_sha256')}"
        )

    orig_fit = entry.get("original_fit_sec")
    if orig_fit is None:
        if not entry.get("original_fit_sec_unavailable_reason"):
            raise ValueError(f"Missing original_fit_sec without unavailable reason for '{candidate_key}'.")
    elif float(orig_fit) <= 0.0:
        raise ValueError(f"Invalid zero/non-positive original_fit_sec={orig_fit} in completed-run index for '{candidate_key}'.")

    return dict(entry)


def save_verified_torch_artifact(
    model: torch_nn.Module,
    ckpt_dir: Path,
    *,
    metadata: dict[str, Any],
) -> str:
    """Save PyTorch state_dict alongside full contract metadata and SHA-256 integrity hash."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    weights_path = ckpt_dir / "model_state.pt"
    meta_path = ckpt_dir / "metadata.json"

    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    for k, v in state.items():
        if not torch.isfinite(v).all():
            raise ValueError(f"Non-finite weights detected in '{k}' prior to saving.")
    torch.save(state, weights_path)
    sha = _sha256_file(weights_path)
    full_meta = {
        **metadata,
        "artifact_format": "torch_state_dict_weights_only",
        "weights_file": weights_path.name,
        "weights_sha256": sha,
        "parameter_names": list(state.keys()),
        "parameter_shapes": {k: [int(d) for d in v.shape] for k, v in state.items()},
        "parameter_dtypes": {k: str(v.dtype) for k, v in state.items()},
        "parameter_count": int(sum(p.numel() for p in model.parameters())),
    }
    _write_json(meta_path, full_meta)
    return sha


def load_verified_torch_artifact(
    model: torch_nn.Module,
    ckpt_dir: Path,
    *,
    expected_sha256: str | None = None,
    expected_metadata_sha256: str | None = None,
    expected_dataset_fingerprint: str | None = None,
    expected_feature_ordering: list[str] | tuple[str, ...] | None = None,
    expected_target_definition: str | None = None,
    expected_target_transformation: dict[str, Any] | None = None,
    expected_normalization_identity: Any | None = None,
    expected_training_scope: str | None = None,
    expected_model_config: dict[str, Any] | None = None,
    expected_architecture: str | None = None,
    permitted_artifacts_root: Path | None = None,
) -> dict[str, Any]:
    """Verify SHA-256 checksums & mandatory metadata contracts BEFORE loading weights_only state_dict."""
    ckpt_res = resolve_permitted_artifact_path(ckpt_dir, permitted_root=permitted_artifacts_root)
    weights_path = ckpt_res / "model_state.pt"
    meta_path = ckpt_res / "metadata.json"
    if not weights_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Incomplete PyTorch checkpoint directory: {ckpt_res}")

    if expected_metadata_sha256 is not None:
        actual_meta_sha = _sha256_file(meta_path)
        if actual_meta_sha != expected_metadata_sha256:
            raise ValueError(
                f"Metadata corruption: actual SHA-256 {actual_meta_sha} != manifest {expected_metadata_sha256} ({meta_path})."
            )

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("artifact_format") != "torch_state_dict_weights_only":
        raise ValueError(f"Unsupported or missing artifact_format in {meta_path}: {meta.get('artifact_format')!r}")

    recorded_sha = meta.get("weights_sha256")
    if not isinstance(recorded_sha, str) or not recorded_sha:
        raise ValueError(f"Mandatory weights_sha256 missing in {meta_path}.")
    actual_sha = _sha256_file(weights_path)
    if actual_sha != recorded_sha:
        raise ValueError(f"Checkpoint corruption: actual SHA-256 {actual_sha} != metadata {recorded_sha} ({weights_path}).")
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"Checkpoint mismatch against manifest SHA-256: {actual_sha} != {expected_sha256}.")

    for req_key in ("parameter_names", "parameter_shapes", "parameter_dtypes"):
        if req_key not in meta or not meta[req_key]:
            raise ValueError(f"Mandatory checkpoint metadata field '{req_key}' missing in {meta_path}.")

    if expected_dataset_fingerprint is not None:
        if meta.get("dataset_fingerprint") != expected_dataset_fingerprint:
            raise ValueError(
                f"Checkpoint dataset_fingerprint mismatch: {meta.get('dataset_fingerprint')} != {expected_dataset_fingerprint}"
            )

    if expected_feature_ordering is not None:
        if "feature_ordering" not in meta:
            raise ValueError(f"Mandatory 'feature_ordering' missing in {meta_path}.")
        if list(meta["feature_ordering"]) != list(expected_feature_ordering):
            raise ValueError(f"Checkpoint feature ordering mismatch: {meta['feature_ordering']} != {list(expected_feature_ordering)}")

    if expected_target_definition is not None:
        if "target_definition" not in meta:
            raise ValueError(f"Mandatory 'target_definition' missing in {meta_path}.")
        if meta["target_definition"] != expected_target_definition:
            raise ValueError(f"Checkpoint target definition mismatch: {meta['target_definition']} != {expected_target_definition}")

    if expected_target_transformation is not None:
        if "target_transformation" not in meta:
            raise ValueError(f"Mandatory 'target_transformation' missing in {meta_path}.")
        if meta["target_transformation"] != expected_target_transformation:
            raise ValueError("Checkpoint target_transformation mismatch.")

    if expected_normalization_identity is not None:
        if "normalization_identity" not in meta:
            raise ValueError(f"Mandatory 'normalization_identity' missing in {meta_path}.")
        if meta["normalization_identity"] != expected_normalization_identity:
            raise ValueError("Checkpoint normalization_identity mismatch.")

    if expected_training_scope is not None:
        if "training_scope" not in meta:
            raise ValueError(f"Mandatory 'training_scope' missing in {meta_path}.")
        if meta["training_scope"] != expected_training_scope:
            raise ValueError(f"Checkpoint training_scope mismatch: {meta['training_scope']} != {expected_training_scope}")

    if expected_model_config is not None:
        if "model_config" not in meta:
            raise ValueError(f"Mandatory 'model_config' missing in {meta_path}.")
        if meta["model_config"] != expected_model_config:
            raise ValueError("Checkpoint model_config mismatch.")

    if expected_architecture is not None:
        if "architecture" not in meta:
            raise ValueError(f"Mandatory 'architecture' missing in {meta_path}.")
        if meta["architecture"] != expected_architecture:
            raise ValueError(f"Checkpoint architecture mismatch: {meta['architecture']} != {expected_architecture}")

    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    expected_keys = list(meta["parameter_names"])
    if list(state.keys()) != expected_keys:
        raise ValueError(f"State key mismatch in {weights_path}: {list(state.keys())} != {expected_keys}")

    expected_shapes = meta["parameter_shapes"]
    expected_dtypes = meta["parameter_dtypes"]
    model_state = model.state_dict()
    if set(state.keys()) != set(model_state.keys()):
        raise ValueError(f"Model architecture state keys mismatch for {ckpt_res}")
    for k, tensor_val in state.items():
        if not torch.isfinite(tensor_val).all():
            raise ValueError(f"Non-finite parameter value loaded for {k} in {weights_path}")
        if k not in expected_shapes or list(tensor_val.shape) != list(expected_shapes[k]):
            raise ValueError(f"Shape mismatch for {k}: {list(tensor_val.shape)} != {expected_shapes.get(k)}")
        if list(tensor_val.shape) != list(model_state[k].shape):
            raise ValueError(f"Model parameter shape mismatch for {k}: {list(tensor_val.shape)} != {list(model_state[k].shape)}")
        if k not in expected_dtypes or str(tensor_val.dtype) != str(expected_dtypes[k]):
            raise ValueError(f"Metadata dtype mismatch for {k}: {tensor_val.dtype} != {expected_dtypes.get(k)}")
        if tensor_val.dtype != model_state[k].dtype:
            raise ValueError(f"Destination model dtype mismatch for {k}: {tensor_val.dtype} != {model_state[k].dtype}")

    model.load_state_dict(state, strict=True)
    model.eval()
    return meta


def save_verified_lightgbm_artifact(
    model: Any,
    ckpt_dir: Path,
    *,
    metadata: dict[str, Any],
) -> str:
    """Save LightGBM model in safe native text format (no pickle) with SHA-256 checksum."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    txt_path = ckpt_dir / "lgb_model.txt"
    meta_path = ckpt_dir / "metadata.json"
    model.booster_.save_model(str(txt_path))
    sha = _sha256_file(txt_path)
    full_meta = {
        **metadata,
        "artifact_format": "lightgbm_native_text",
        "model_file": txt_path.name,
        "model_sha256": sha,
    }
    _write_json(meta_path, full_meta)
    return sha


def load_verified_lightgbm_artifact(
    ckpt_dir: Path,
    *,
    expected_sha256: str | None = None,
    expected_metadata_sha256: str | None = None,
    expected_dataset_fingerprint: str | None = None,
    expected_feature_ordering: list[str] | tuple[str, ...] | None = None,
    expected_target_definition: str | None = None,
    expected_training_scope: str | None = None,
    permitted_artifacts_root: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Verify SHA-256 checksums and mandatory metadata before loading a safe native LightGBM Booster."""
    import lightgbm as lgb

    ckpt_res = resolve_permitted_artifact_path(ckpt_dir, permitted_root=permitted_artifacts_root)
    txt_path = ckpt_res / "lgb_model.txt"
    meta_path = ckpt_res / "metadata.json"
    if not txt_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Incomplete LightGBM artifact directory: {ckpt_res}")
    if expected_metadata_sha256 is not None:
        actual_meta_sha = _sha256_file(meta_path)
        if actual_meta_sha != expected_metadata_sha256:
            raise ValueError(
                f"LightGBM metadata corrupted: {actual_meta_sha} != {expected_metadata_sha256} ({meta_path})"
            )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("artifact_format") != "lightgbm_native_text":
        raise ValueError(f"Unsupported LightGBM artifact_format: {meta.get('artifact_format')!r}")
    recorded_sha = meta.get("model_sha256")
    if not isinstance(recorded_sha, str) or not recorded_sha:
        raise ValueError(f"Mandatory model_sha256 missing in {meta_path}")
    actual_sha = _sha256_file(txt_path)
    if actual_sha != recorded_sha:
        raise ValueError(f"LightGBM artifact corrupted: {actual_sha} != {recorded_sha}")
    if expected_sha256 is not None and actual_sha != expected_sha256:
        raise ValueError(f"LightGBM artifact manifest SHA mismatch: {actual_sha} != {expected_sha256}")
    if expected_dataset_fingerprint is not None:
        if meta.get("dataset_fingerprint") != expected_dataset_fingerprint:
            raise ValueError(
                f"LightGBM dataset_fingerprint mismatch: {meta.get('dataset_fingerprint')} != {expected_dataset_fingerprint}"
            )
    if expected_feature_ordering is not None:
        if "feature_ordering" not in meta:
            raise ValueError(f"Mandatory 'feature_ordering' missing in {meta_path}")
        if list(meta["feature_ordering"]) != list(expected_feature_ordering):
            raise ValueError("LightGBM feature_ordering mismatch.")
    if expected_target_definition is not None:
        if meta.get("target_definition") != expected_target_definition:
            raise ValueError(f"LightGBM target_definition mismatch: {meta.get('target_definition')} != {expected_target_definition}")
    if expected_training_scope is not None:
        if meta.get("training_scope") != expected_training_scope:
            raise ValueError(f"LightGBM training_scope mismatch: {meta.get('training_scope')} != {expected_training_scope}")
    booster = lgb.Booster(model_file=str(txt_path))
    return booster, meta


# ---------------------------------------------------------------------------
# Historical Benchmark Registry (Reads Actual Persisted Reports)
# ---------------------------------------------------------------------------


def _read_csv_row(csv_path: Path, key_col: str, key_val: str) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    sub = df.loc[df[key_col] == key_val]
    if sub.empty:
        raise KeyError(f"Benchmark entry {key_val!r} not found in {csv_path}")
    return sub.iloc[0].to_dict()


def _val_or_none(v: Any) -> float | None:
    if v is None or (isinstance(v, float) and not np.isfinite(v)) or pd.isna(v):
        return None
    return float(v)


def load_historical_benchmark_registry(*, include_task13: bool = False, include_task14: bool = False) -> dict[str, Any]:
    """Load verified Task 07, Task 10, Task 12, and optionally Task 13/14 benchmarks directly from persisted reports."""
    reg_entries: list[dict[str, Any]] = []
    cls_entries: list[dict[str, Any]] = []
    source_checksums: dict[str, str] = {}

    def _track(path: Path) -> str:
        s = str(path)
        if s not in source_checksums:
            source_checksums[s] = _sha256_file(path)
        return source_checksums[s]

    # Task 07 persisted references (if present)
    t07_reg_p = Path("reports/modeling/task07/regression-leaderboard.csv")
    t07_cls_p = Path("reports/modeling/task07/classification-leaderboard.csv")
    if t07_reg_p.exists():
        sha = _track(t07_reg_p)
        for lbl, task_tag in (
            ("CatBoost (140F)", "Task 07"),
            ("LightGBM (140F)", "Task 07"),
            ("Ridge (alpha=0.01, 140F)", "Task 03/07"),
        ):
            r = _read_csv_row(t07_reg_p, "model_label", lbl)
            reg_entries.append(
                {
                    "original_task": task_tag,
                    "source_report": str(t07_reg_p),
                    "source_report_sha256": sha,
                    "model_id": lbl,
                    "model_family": "Task07Historical",
                    "info_scope": "140F Historical",
                    "evaluation_period": "2024_internal_comparison",
                    "dataset_identity": "data/prepared/validation_24h.parquet",
                    "forecast_origin_scope": f"{int(r['eval_sample_count'])} origins ({r['train_scope']})",
                    "dev_2023_rmse": _val_or_none(r.get("dev_2023_rmse")),
                    "eval_2024_rmse": _val_or_none(r.get("eval_2024_rmse")),
                    "eval_2024_mae": _val_or_none(r.get("eval_2024_mae")),
                    "eval_2024_r2": _val_or_none(r.get("eval_2024_r2")),
                    "eval_2024_mbe": _val_or_none(r.get("eval_2024_mbe")),
                    "skill_persistence": _val_or_none(r.get("eval_2024_skill_pers")),
                    "skill_climatology": _val_or_none(r.get("eval_2024_skill_clim")),
                    "n_params": None,
                    "source": "task07_persisted_report",
                }
            )
    if t07_cls_p.exists():
        sha = _track(t07_cls_p)
        for lbl, task_tag, scope in (
            ("ExtraTrees (sklearn) (140F)", "Task 07", "140F Historical"),
            ("LightGBM (140F)", "Task 07", "140F Historical"),
            ("LogisticRegression (87F)", "Task 05/07", "87F Historical"),
        ):
            r = _read_csv_row(t07_cls_p, "model_label", lbl)
            cls_entries.append(
                {
                    "original_task": task_tag,
                    "source_report": str(t07_cls_p),
                    "source_report_sha256": sha,
                    "model_id": lbl,
                    "model_family": "Task07Historical",
                    "info_scope": scope,
                    "evaluation_period": "2024_internal_comparison",
                    "dataset_identity": "data/prepared/classification_validation_24h.parquet",
                    "forecast_origin_scope": f"{int(r['eval_sample_count'])} origins ({r['train_scope']})",
                    "threshold_2023": _val_or_none(r.get("threshold_2023")),
                    "dev_2023_ap": _val_or_none(r.get("dev_2023_pr_auc")),
                    "eval_2024_ap": _val_or_none(r.get("eval_2024_pr_auc")),
                    "eval_2024_roc_auc": _val_or_none(r.get("eval_2024_roc_auc")),
                    "eval_2024_f1_tuned": _val_or_none(r.get("eval_2024_f1_tuned")),
                    "eval_2024_precision": _val_or_none(r.get("eval_2024_precision_tuned")),
                    "eval_2024_recall": _val_or_none(r.get("eval_2024_recall_tuned")),
                    "eval_2024_mcc": _val_or_none(r.get("eval_2024_mcc_tuned")),
                    "eval_2024_brier": _val_or_none(r.get("eval_2024_brier")),
                    "eval_2024_log_loss": _val_or_none(r.get("eval_2024_log_loss")),
                    "eval_2024_ece": _val_or_none(r.get("eval_2024_ece")),
                    "n_params": None,
                    "source": "task07_persisted_report",
                }
            )

    # Task 10 persisted references
    t10_reg_ab = Path("reports/modeling/task10/ablation-regression.csv")
    if t10_reg_ab.exists():
        sha = _track(t10_reg_ab)
        for cid, label in (
            ("t10_reg_combined_140_res", "Task 10 Combined ResMLP (140F Ref)"),
            ("t10_reg_gelu_ln", "Task 10 Selected MLP (19F Ref)"),
        ):
            r = _read_csv_row(t10_reg_ab, "candidate_id", cid)
            reg_entries.append(
                {
                    "original_task": "Task 10",
                    "source_report": str(t10_reg_ab),
                    "source_report_sha256": sha,
                    "model_id": label,
                    "model_family": "Task10Historical",
                    "info_scope": f"{r['representation']} Historical",
                    "evaluation_period": "2024_internal_comparison",
                    "dataset_identity": "data/prepared/validation_24h.parquet",
                    "forecast_origin_scope": "8760 origins (full_train)",
                    "dev_2023_rmse": _val_or_none(r.get("dev_rmse")),
                    "eval_2024_rmse": _val_or_none(r.get("eval_rmse")),
                    "eval_2024_mae": _val_or_none(r.get("eval_mae")),
                    "eval_2024_r2": _val_or_none(r.get("eval_r2")),
                    "eval_2024_mbe": _val_or_none(r.get("eval_mbe")),
                    "skill_persistence": None,
                    "skill_climatology": None,
                    "n_params": None,
                    "source": "task10_persisted_report",
                }
            )

    t10_cls_ab = Path("reports/modeling/task10/ablation-classification.csv")
    if t10_cls_ab.exists():
        sha = _track(t10_cls_ab)
        for cid, label in (
            ("t10_cls_dropout_01", "Task 10 Selected MLP (87F Ref)"),
            ("t10_cls_residual_87", "Task 10 Residual MLP (87F Ref)"),
        ):
            r = _read_csv_row(t10_cls_ab, "candidate_id", cid)
            cls_entries.append(
                {
                    "original_task": "Task 10",
                    "source_report": str(t10_cls_ab),
                    "source_report_sha256": sha,
                    "model_id": label,
                    "model_family": "Task10Historical",
                    "info_scope": f"{r['representation']} Historical",
                    "evaluation_period": "2024_internal_comparison",
                    "dataset_identity": "data/prepared/classification_validation_24h.parquet",
                    "forecast_origin_scope": "8760 origins (full_train)",
                    "threshold_2023": None,
                    "dev_2023_ap": _val_or_none(r.get("dev_average_precision")),
                    "eval_2024_ap": _val_or_none(r.get("eval_average_precision")),
                    "eval_2024_roc_auc": _val_or_none(r.get("eval_roc_auc")),
                    "eval_2024_f1_tuned": _val_or_none(r.get("eval_f1_tuned")),
                    "eval_2024_precision": None,
                    "eval_2024_recall": None,
                    "eval_2024_mcc": None,
                    "eval_2024_brier": _val_or_none(r.get("eval_brier")),
                    "eval_2024_log_loss": _val_or_none(r.get("eval_log_loss")),
                    "eval_2024_ece": None,
                    "n_params": None,
                    "source": "task10_persisted_report",
                }
            )

    # Task 12 persisted spatial references
    t12_reg_p = Path("reports/modeling/task12/regression-leaderboard.csv")
    if t12_reg_p.exists():
        sha = _track(t12_reg_p)
        for mid, disp in (
            ("reg_flat_plus_140f_mlp", "Task 12 Flattened 9x9 + 140F MLP (Ref)"),
            ("reg_hybrid_140f", "Task 12 Hybrid CNN + 140F (Ref)"),
            ("reg_cnn_agg_flatten", "Task 12 Selected Spatial CNN (Ref)"),
            ("reg_cnn_9x9_center_gap", "Task 12 Spatial CNN Center+GAP (Ref)"),
        ):
            r = _read_csv_row(t12_reg_p, "model_name", mid)
            reg_entries.append(
                {
                    "original_task": "Task 12",
                    "source_report": str(t12_reg_p),
                    "source_report_sha256": sha,
                    "model_id": disp,
                    "model_family": "Task12SpatialRef",
                    "info_scope": str(r["info_scope"]),
                    "evaluation_period": "2024_internal_comparison",
                    "dataset_identity": "data/regional/era5_9x9_2015_2024.zarr",
                    "forecast_origin_scope": "8760 origins (full_train)",
                    "dev_2023_rmse": _val_or_none(r.get("dev_2023_rmse")),
                    "eval_2024_rmse": _val_or_none(r.get("eval_2024_rmse")),
                    "eval_2024_mae": _val_or_none(r.get("eval_2024_mae")),
                    "eval_2024_r2": _val_or_none(r.get("eval_2024_r2")),
                    "eval_2024_mbe": _val_or_none(r.get("eval_2024_mbe")),
                    "skill_persistence": _val_or_none(r.get("skill_persistence")),
                    "skill_climatology": _val_or_none(r.get("skill_climatology")),
                    "n_params": int(r["n_params"]) if pd.notna(r.get("n_params")) else None,
                    "source": "task12_persisted_report",
                }
            )

    t12_cls_p = Path("reports/modeling/task12/classification-leaderboard.csv")
    if t12_cls_p.exists():
        sha = _track(t12_cls_p)
        for mid, disp in (
            ("cls_flat_plus_140f_mlp", "Task 12 Flattened 9x9 + 140F MLP (Ref)"),
            ("cls_cnn_agg_gap", "Task 12 Selected Spatial CNN (Ref)"),
            ("cls_hybrid_19f", "Task 12 Hybrid CNN + 19F (Ref)"),
        ):
            r = _read_csv_row(t12_cls_p, "model_name", mid)
            cls_entries.append(
                {
                    "original_task": "Task 12",
                    "source_report": str(t12_cls_p),
                    "source_report_sha256": sha,
                    "model_id": disp,
                    "model_family": "Task12SpatialRef",
                    "info_scope": str(r["info_scope"]),
                    "evaluation_period": "2024_internal_comparison",
                    "dataset_identity": "data/regional/era5_9x9_2015_2024.zarr",
                    "forecast_origin_scope": "8760 origins (full_train)",
                    "threshold_2023": _val_or_none(r.get("threshold_2023")),
                    "dev_2023_ap": _val_or_none(r.get("dev_2023_ap")),
                    "eval_2024_ap": _val_or_none(r.get("eval_2024_ap")),
                    "eval_2024_roc_auc": _val_or_none(r.get("eval_2024_roc_auc")),
                    "eval_2024_f1_tuned": _val_or_none(r.get("eval_2024_f1_tuned")),
                    "eval_2024_precision": _val_or_none(r.get("eval_2024_precision")),
                    "eval_2024_recall": _val_or_none(r.get("eval_2024_recall")),
                    "eval_2024_mcc": _val_or_none(r.get("eval_2024_mcc")),
                    "eval_2024_brier": _val_or_none(r.get("eval_2024_brier")),
                    "eval_2024_log_loss": _val_or_none(r.get("eval_2024_log_loss")),
                    "eval_2024_ece": _val_or_none(r.get("eval_2024_ece")),
                    "n_params": int(r["n_params"]) if pd.notna(r.get("n_params")) else None,
                    "source": "task12_persisted_report",
                }
            )

    if include_task13:
        t13_man_p = Path("reports/modeling/task13/frozen-selection-manifest.json")
        t13_selected: set[str] = set()
        if t13_man_p.exists():
            _track(t13_man_p)
            m13 = json.loads(t13_man_p.read_text(encoding="utf-8"))
            for mk in (
                "selected_recurrent_regression",
                "selected_hybrid_regression",
                "selected_recurrent_classification",
                "selected_hybrid_classification",
            ):
                if m13.get(mk):
                    t13_selected.add(str(m13[mk]))

        t13_reg_p = Path("reports/modeling/task13/regression-leaderboard.csv")
        if t13_reg_p.exists():
            sha = _track(t13_reg_p)
            for mid, disp in (
                ("reg_gru_L24_residual_target", "Task 13 Selected GRU (37ch Residual)"),
                ("reg_hybrid_gru24_87f", "Task 13 Hybrid GRU24 + 87F"),
                ("reg_hybrid_gru24_19f", "Task 13 Selected Hybrid GRU24 + 19F"),
                ("reg_gru_L24_center", "Task 13 Center GRU (L=24, 11ch)"),
                ("reg_flat_seq_mlp_24h", "Task 13 Center FlatSeqMLP (L=24, 11ch)"),
            ):
                r = _read_csv_row(t13_reg_p, "model_name", mid)
                reg_entries.append(
                    {
                        "original_task": "Task 13",
                        "source_report": str(t13_reg_p),
                        "source_report_sha256": sha,
                        "model_id": disp,
                        "raw_model_id": mid,
                        "model_family": "Task13RecurrentRef",
                        "info_scope": str(r["info_scope"]),
                        "evaluation_period": "2024_internal_comparison",
                        "dataset_identity": "data/regional/era5_9x9_2015_2024.zarr",
                        "target_identity": "target_temperature_24h",
                        "forecast_origin_scope": "8760 origins (full_train)",
                        "dev_selected": mid in t13_selected,
                        "dev_2023_rmse": _val_or_none(r.get("dev_2023_rmse")),
                        "eval_2024_rmse": _val_or_none(r.get("eval_2024_rmse")),
                        "eval_2024_mae": _val_or_none(r.get("eval_2024_mae")),
                        "eval_2024_r2": _val_or_none(r.get("eval_2024_r2")),
                        "eval_2024_mbe": _val_or_none(r.get("eval_2024_mbe")),
                        "skill_persistence": _val_or_none(r.get("skill_persistence")),
                        "skill_climatology": _val_or_none(r.get("skill_climatology")),
                        "n_params": int(r["n_params"]) if pd.notna(r.get("n_params")) else None,
                        "source": "task13_persisted_report",
                    }
                )

        t13_cls_p = Path("reports/modeling/task13/classification-leaderboard.csv")
        if t13_cls_p.exists():
            sha = _track(t13_cls_p)
            for mid, disp in (
                ("cls_gru_L24_center_plus_sum", "Task 13 Selected GRU (37ch)"),
                ("cls_gru_L24_sum26", "Task 13 Regional Summary GRU (26ch)"),
                ("cls_hybrid_gru24_19f", "Task 13 Selected Hybrid GRU24 + 19F"),
                ("cls_gru_L24_center", "Task 13 Center GRU (L=24, 11ch)"),
                ("cls_flat_seq_mlp_24h", "Task 13 Center FlatSeqMLP (L=24, 11ch)"),
            ):
                r = _read_csv_row(t13_cls_p, "model_name", mid)
                cls_entries.append(
                    {
                        "original_task": "Task 13",
                        "source_report": str(t13_cls_p),
                        "source_report_sha256": sha,
                        "model_id": disp,
                        "raw_model_id": mid,
                        "model_family": "Task13RecurrentRef",
                        "info_scope": str(r["info_scope"]),
                        "evaluation_period": "2024_internal_comparison",
                        "dataset_identity": "data/regional/era5_9x9_2015_2024.zarr",
                        "target_identity": "target_rain_24h",
                        "forecast_origin_scope": "8760 origins (full_train)",
                        "dev_selected": mid in t13_selected,
                        "threshold_2023": _val_or_none(r.get("threshold_2023")),
                        "dev_2023_ap": _val_or_none(r.get("dev_2023_ap")),
                        "eval_2024_ap": _val_or_none(r.get("eval_2024_ap")),
                        "eval_2024_roc_auc": _val_or_none(r.get("eval_2024_roc_auc")),
                        "eval_2024_f1_tuned": _val_or_none(r.get("eval_2024_f1_tuned")),
                        "eval_2024_precision": _val_or_none(r.get("eval_2024_precision")),
                        "eval_2024_recall": _val_or_none(r.get("eval_2024_recall")),
                        "eval_2024_mcc": _val_or_none(r.get("eval_2024_mcc")),
                        "eval_2024_brier": _val_or_none(r.get("eval_2024_brier")),
                        "eval_2024_log_loss": _val_or_none(r.get("eval_2024_log_loss")),
                        "eval_2024_ece": _val_or_none(r.get("eval_2024_ece")),
                        "n_params": int(r["n_params"]) if pd.notna(r.get("n_params")) else None,
                        "source": "task13_persisted_report",
                    }
                )

    if include_task14:
        t14_man_p = Path("reports/modeling/task14/frozen-selection-manifest.json")
        t14_selected: set[str] = set()
        if t14_man_p.exists():
            _track(t14_man_p)
            m14 = json.loads(t14_man_p.read_text(encoding="utf-8"))
            for mk in ("best_tr_reg_id", "best_hyb_reg_id", "best_tr_cls_id", "best_hyb_cls_id"):
                if m14.get(mk):
                    t14_selected.add(str(m14[mk]))

        t14_reg_p = Path("reports/modeling/task14/temperature-model-comparison.csv")
        if t14_reg_p.exists():
            sha = _track(t14_reg_p)
            for mid, disp in (
                ("reg_tr_24h_cal41", "Task 14 Selected Transformer (24h, +Cal 41ch)"),
                ("reg_hybrid_tr_140f", "Task 14 Hybrid Transformer + 140F"),
                ("reg_hybrid_tr_19f", "Task 14 Selected Hybrid Transformer + 19F"),
                ("reg_matched_tr_24h_37ch", "Task 14 Matched Transformer (24h, 37ch)"),
                ("reg_matched_gru_24h_37ch", "Task 14 Matched GRU (24h, 37ch)"),
                ("reg_matched_flatseq_24h_37ch", "Task 14 Matched FlatSeqMLP (24h, 37ch)"),
            ):
                r = _read_csv_row(t14_reg_p, "candidate_id", mid)
                reg_entries.append(
                    {
                        "original_task": "Task 14",
                        "source_report": str(t14_reg_p),
                        "source_report_sha256": sha,
                        "model_id": disp,
                        "raw_model_id": mid,
                        "model_family": "Task14TransformerRef",
                        "info_scope": f"L={int(r['lookback'])}h ({r['representation']})",
                        "evaluation_period": "2024_internal_comparison",
                        "dataset_identity": "data/regional/era5_9x9_2015_2024.zarr",
                        "target_identity": "target_temperature_24h",
                        "forecast_origin_scope": str(r.get("origin_scope", "canonical_8760")),
                        "dev_selected": mid in t14_selected,
                        "dev_2023_rmse": _val_or_none(r.get("dev_2023_rmse")),
                        "eval_2024_rmse": _val_or_none(r.get("eval_2024_rmse")),
                        "eval_2024_mae": _val_or_none(r.get("eval_2024_mae")),
                        "eval_2024_r2": _val_or_none(r.get("eval_2024_r2")),
                        "eval_2024_mbe": _val_or_none(r.get("eval_2024_mbe")),
                        "n_params": int(float(r["n_params"])) if pd.notna(r.get("n_params")) else None,
                        "source": "task14_persisted_report",
                    }
                )

        t14_cls_p = Path("reports/modeling/task14/precipitation-model-comparison.csv")
        if t14_cls_p.exists():
            sha = _track(t14_cls_p)
            for mid, disp in (
                ("cls_tr_24h_cal41", "Task 14 Selected Transformer (24h, +Cal 41ch)"),
                ("cls_gru_last_mean_24h_37ch", "Task 14 GRU last+mean (24h, 37ch)"),
                ("cls_hybrid_tr_87f", "Task 14 Selected Hybrid Transformer + 87F"),
                ("cls_hybrid_tr_19f", "Task 14 Hybrid Transformer + 19F"),
                ("cls_matched_tr_24h_37ch", "Task 14 Matched Transformer (24h, 37ch)"),
                ("cls_matched_gru_24h_37ch", "Task 14 Matched GRU (24h, 37ch)"),
                ("cls_matched_flatseq_24h_37ch", "Task 14 Matched FlatSeqMLP (24h, 37ch)"),
            ):
                r = _read_csv_row(t14_cls_p, "candidate_id", mid)
                cls_entries.append(
                    {
                        "original_task": "Task 14",
                        "source_report": str(t14_cls_p),
                        "source_report_sha256": sha,
                        "model_id": disp,
                        "raw_model_id": mid,
                        "model_family": "Task14TransformerRef",
                        "info_scope": f"L={int(r['lookback'])}h ({r['representation']})",
                        "evaluation_period": "2024_internal_comparison",
                        "dataset_identity": "data/regional/era5_9x9_2015_2024.zarr",
                        "target_identity": "target_rain_24h",
                        "forecast_origin_scope": str(r.get("origin_scope", "canonical_8760")),
                        "dev_selected": mid in t14_selected,
                        "threshold_2023": _val_or_none(r.get("threshold_2023")),
                        "dev_2023_ap": _val_or_none(r.get("dev_2023_ap")),
                        "eval_2024_ap": _val_or_none(r.get("eval_2024_ap")),
                        "eval_2024_roc_auc": _val_or_none(r.get("eval_2024_roc_auc")),
                        "eval_2024_f1_tuned": _val_or_none(r.get("eval_2024_f1")),
                        "eval_2024_precision": _val_or_none(r.get("eval_2024_precision")),
                        "eval_2024_recall": _val_or_none(r.get("eval_2024_recall")),
                        "eval_2024_brier": _val_or_none(r.get("eval_2024_brier")),
                        "eval_2024_log_loss": _val_or_none(r.get("eval_2024_log_loss")),
                        "eval_2024_ece": _val_or_none(r.get("eval_2024_ece")),
                        "n_params": int(float(r["n_params"])) if pd.notna(r.get("n_params")) else None,
                        "source": "task14_persisted_report",
                    }
                )

    return {
        "source_report_sha256": source_checksums,
        "regression": reg_entries,
        "classification": cls_entries,
    }
