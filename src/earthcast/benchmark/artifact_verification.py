"""Pre-holdout cryptographic and structural verification for heterogeneous Task 03–15 artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from earthcast.benchmark.contracts import ArtifactAuditStatus
from earthcast.benchmark_registry import _sha256_file


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_json_file_finite(path: Path) -> tuple[bool, str | None, dict[str, Any] | None]:
    if not path.exists():
        return False, f"Missing JSON artifact: {path}", None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Invalid JSON at {path}: {exc}", None
    return True, None, payload


def verify_npz_weights_finite(weights_path: Path, meta_path: Path) -> dict[str, Any]:
    """Verify custom NumPy `.weights.npz` + `.meta.json` using allow_pickle=False."""
    if not weights_path.exists() or not meta_path.exists():
        return {"status": ArtifactAuditStatus.MISSING_ARTIFACT, "reason": f"Missing {weights_path} or {meta_path}"}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(weights_path, allow_pickle=False) as zf:
            names = list(zf.files)
            for k in names:
                arr = zf[k]
                if not np.isfinite(arr).all():
                    return {"status": ArtifactAuditStatus.CORRUPTED, "reason": f"Non-finite weights in {weights_path}:{k}"}
            exp_names = list(meta.get("parameter_names", [])) + list(meta.get("buffer_names", []))
            if exp_names and set(exp_names) != set(names):
                return {
                    "status": ArtifactAuditStatus.INCOMPATIBLE,
                    "reason": f"Parameter names mismatch in {weights_path}",
                }
        return {
            "status": ArtifactAuditStatus.VERIFIED_ORIGINAL,
            "weights_sha256": _sha256_file(weights_path),
            "metadata_sha256": _sha256_file(meta_path),
            "parameter_count": int(meta.get("parameter_count", 0)),
            "metadata": meta,
        }
    except Exception as exc:
        return {"status": ArtifactAuditStatus.CORRUPTED, "reason": f"NPZ verification failed: {exc}"}


def verify_torch_checkpoint_safe(
    ckpt_dir: Path,
    *,
    expected_weights_sha256: str | None = None,
    expected_metadata_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify PyTorch `model_state.pt` + `metadata.json` with `weights_only=True` and finite parameter checks."""
    w_path = ckpt_dir / "model_state.pt"
    m_path = ckpt_dir / "metadata.json"
    if not w_path.exists() or not m_path.exists():
        return {"status": ArtifactAuditStatus.MISSING_ARTIFACT, "reason": f"Missing checkpoint files in {ckpt_dir}"}
    w_sha = _sha256_file(w_path)
    m_sha = _sha256_file(m_path)
    if expected_weights_sha256 is not None and w_sha != expected_weights_sha256:
        return {"status": ArtifactAuditStatus.CORRUPTED, "reason": f"Weights SHA-256 mismatch at {w_path}"}
    if expected_metadata_sha256 is not None and m_sha != expected_metadata_sha256:
        return {"status": ArtifactAuditStatus.CORRUPTED, "reason": f"Metadata SHA-256 mismatch at {m_path}"}
    try:
        meta = json.loads(m_path.read_text(encoding="utf-8"))
        state = torch.load(w_path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not state:
            return {"status": ArtifactAuditStatus.CORRUPTED, "reason": f"Invalid state_dict at {w_path}"}
        n_params = 0
        shapes: dict[str, list[int]] = {}
        dtypes: dict[str, str] = {}
        for k, v in state.items():
            if not isinstance(v, torch.Tensor):
                return {"status": ArtifactAuditStatus.CORRUPTED, "reason": f"Non-tensor entry {k} in {w_path}"}
            if v.is_floating_point() and not bool(torch.isfinite(v).all().item()):
                return {"status": ArtifactAuditStatus.CORRUPTED, "reason": f"Non-finite tensor {k} in {w_path}"}
            shapes[str(k)] = [int(s) for s in v.shape]
            dtypes[str(k)] = str(v.dtype)
            if "running_" not in k and "num_batches_tracked" not in k:
                n_params += int(v.numel())
        return {
            "status": ArtifactAuditStatus.VERIFIED_ORIGINAL,
            "weights_sha256": w_sha,
            "metadata_sha256": m_sha,
            "parameter_count": n_params,
            "shapes": shapes,
            "dtypes": dtypes,
            "metadata": meta,
        }
    except Exception as exc:
        return {"status": ArtifactAuditStatus.CORRUPTED, "reason": f"Torch weights_only load failed: {exc}"}


def verify_ensemble_dependencies_acyclic(
    model_id: str,
    member_ids: list[str],
    registry_map: dict[str, dict[str, Any]],
    *,
    _visiting: set[str] | None = None,
) -> tuple[bool, str | None]:
    """Recursively verify ensemble dependencies have no cycles, duplicates, or missing/corrupted members."""
    if len(set(member_ids)) != len(member_ids):
        return False, f"Duplicate member IDs in ensemble {model_id}: {member_ids}"
    visiting = set(_visiting or set())
    if model_id in visiting:
        return False, f"Cyclic ensemble dependency detected at {model_id}"
    visiting.add(model_id)
    for mid in member_ids:
        if mid not in registry_map:
            return False, f"Missing ensemble dependency {mid} for {model_id}"
        rec = registry_map[mid]
        if rec.get("artifact_status") not in (ArtifactAuditStatus.VERIFIED_ORIGINAL, ArtifactAuditStatus.VERIFIED_RECONSTRUCTED):
            return False, f"Ineligible ensemble dependency {mid} (status={rec.get('artifact_status')}) for {model_id}"
        sub_members = rec.get("ensemble_members") or []
        if sub_members:
            ok, err = verify_ensemble_dependencies_acyclic(mid, list(sub_members), registry_map, _visiting=visiting)
            if not ok:
                return False, err
    return True, None
