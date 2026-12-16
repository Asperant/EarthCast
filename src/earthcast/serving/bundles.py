"""Portable production bundle loading and trusted-release identity verification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from earthcast.benchmark.reporting import verify_production_bundle
from earthcast.serving.contracts import TRUSTED_RELEASE_SPEC
from earthcast.serving.errors import BundleIntegrityError


@dataclass(frozen=True)
class LoadedComponentArtifact:
    model_id: str
    adapter_type: str
    architecture_spec: dict[str, Any]
    metadata: dict[str, Any]
    weights_path: Path


@dataclass(frozen=True)
class LoadedProductionBundle:
    target: str
    bundle_dir: Path
    bundle_manifest: dict[str, Any]
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    preprocessing_state: dict[str, Any]
    feature_ordering: dict[str, Any]
    static_geo_metadata: dict[str, Any]
    static_scaled: np.ndarray
    components: dict[str, LoadedComponentArtifact]
    checksums_sha256_count: int
    checksums_sha256: str


def load_and_verify_bundle(
    bundle_dir: Path,
    *,
    expected_target: str,
    verify_trusted_release: bool = True,
) -> LoadedProductionBundle:
    """Verify SHA-256 checksums, trusted release identity, safe paths, and required files."""
    try:
        ver = verify_production_bundle(bundle_dir)
    except Exception as exc:
        raise BundleIntegrityError(f"Bundle integrity check failed for {expected_target}: {exc}") from exc

    b_man = ver["bundle_manifest"]
    checksums: dict[str, str] = ver["checksums"]
    chk_sha = str(ver["checksums_sha256"])

    if b_man.get("task") not in {"regression", "classification"}:
        raise BundleIntegrityError(f"Invalid bundle task in {expected_target}: {b_man.get('task')!r}")
    if expected_target == "temperature" and b_man.get("task") != "regression":
        raise BundleIntegrityError("Temperature bundle must be a regression bundle.")
    if expected_target == "precipitation" and b_man.get("task") != "classification":
        raise BundleIntegrityError("Precipitation bundle must be a classification bundle.")

    if verify_trusted_release:
        if b_man.get("model_release") != TRUSTED_RELEASE_SPEC["model_release"]:
            raise BundleIntegrityError(f"Untrusted model_release: {b_man.get('model_release')!r}")
        if b_man.get("frozen_manifest_sha256") != TRUSTED_RELEASE_SPEC["frozen_manifest_sha256"]:
            raise BundleIntegrityError("Untrusted frozen_manifest_sha256 in bundle.")
        exp_spec: dict[str, Any] = TRUSTED_RELEASE_SPEC[expected_target]  # type: ignore[index]
        if chk_sha != exp_spec["checksums_sha256"]:
            raise BundleIntegrityError(
                f"Bundle checksums.json SHA-256 mismatch vs trusted release: {chk_sha} != {exp_spec['checksums_sha256']}"
            )
        if int(ver["files_checked"]) != int(exp_spec["file_count"]):
            raise BundleIntegrityError(f"Unexpected bundle file count: {ver['files_checked']} != {exp_spec['file_count']}")
        if b_man.get("model_id") != exp_spec["model_id"]:
            raise BundleIntegrityError(f"Unexpected model_id: {b_man.get('model_id')!r} != {exp_spec['model_id']!r}")
        if expected_target == "precipitation":
            members = list(b_man.get("ensemble_members") or [])
            exp_members = list(exp_spec["ensemble_members"])
            if len(members) != len(set(members)) or members != exp_members:
                raise BundleIntegrityError(f"Ensemble membership mismatch: {members!r} != {exp_members!r}")
            if b_man.get("ensemble_weights") != exp_spec["ensemble_weights"]:
                raise BundleIntegrityError("Ensemble weights do not match trusted release.")
            if b_man.get("ensemble_space") != exp_spec["ensemble_space"]:
                raise BundleIntegrityError("Ensemble space does not match trusted release.")
            if float(b_man.get("threshold_2023", -1.0)) != float(exp_spec["threshold_2023"]):
                raise BundleIntegrityError("Frozen classification threshold does not match trusted release.")

    prep_dir = bundle_dir / "preprocessing"
    req_prep = [
        prep_dir / "preprocessing_state.json",
        prep_dir / "static_scaled.npy",
        prep_dir / "feature_ordering.json",
        prep_dir / "static_geographical_metadata.json",
    ]
    for p in req_prep:
        if not p.exists():
            raise BundleIntegrityError(f"Missing required preprocessing artifact {p.name} in {expected_target} bundle.")

    prep_state = json.loads((prep_dir / "preprocessing_state.json").read_text(encoding="utf-8"))
    feat_ord = json.loads((prep_dir / "feature_ordering.json").read_text(encoding="utf-8"))
    geo_meta = json.loads((prep_dir / "static_geographical_metadata.json").read_text(encoding="utf-8"))
    static_scaled = np.load(prep_dir / "static_scaled.npy", allow_pickle=False).astype(np.float32)
    if static_scaled.shape != (3, 9, 9) or not np.all(np.isfinite(static_scaled)):
        raise BundleIntegrityError("Invalid or non-finite static_scaled.npy in bundle.")
    in_schema = json.loads((bundle_dir / "input-schema.json").read_text(encoding="utf-8"))
    out_schema = json.loads((bundle_dir / "output-schema.json").read_text(encoding="utf-8"))

    comp_ids = list(b_man.get("ensemble_members") or [b_man["model_id"]])
    components: dict[str, LoadedComponentArtifact] = {}
    for cid in comp_ids:
        cdir = bundle_dir / "model" / cid
        arch_p = cdir / "architecture_spec.json"
        if not arch_p.exists():
            raise BundleIntegrityError(f"Missing architecture_spec.json for component {cid}.")
        arch = json.loads(arch_p.read_text(encoding="utf-8"))
        w_name = str(arch["weights_file"])
        m_name = str(arch["metadata_file"])
        if Path(w_name).name != w_name or Path(m_name).name != m_name:
            raise BundleIntegrityError(f"Unsafe weights/metadata filename in architecture_spec for {cid}.")
        rel_w = f"model/{cid}/{w_name}"
        rel_m = f"model/{cid}/{m_name}"
        if rel_w not in checksums or rel_m not in checksums:
            raise BundleIntegrityError(f"Component {cid} weights/metadata not covered by bundle checksums.json.")
        meta_p = cdir / m_name
        w_p = cdir / w_name
        if not meta_p.exists() or not w_p.exists():
            raise BundleIntegrityError(f"Missing metadata or weights file for component {cid}.")
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        components[cid] = LoadedComponentArtifact(
            model_id=cid,
            adapter_type=str(arch["adapter_type"]),
            architecture_spec=arch,
            metadata=meta,
            weights_path=w_p,
        )

    return LoadedProductionBundle(
        target=expected_target,
        bundle_dir=bundle_dir,
        bundle_manifest=b_man,
        input_schema=in_schema,
        output_schema=out_schema,
        preprocessing_state=prep_state,
        feature_ordering=feat_ord,
        static_geo_metadata=geo_meta,
        static_scaled=static_scaled,
        components=components,
        checksums_sha256_count=int(ver["files_checked"]),
        checksums_sha256=chk_sha,
    )
