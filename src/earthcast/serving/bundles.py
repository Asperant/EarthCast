"""Portable production bundle loading and cryptographic integrity verification."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from earthcast.benchmark.reporting import verify_production_bundle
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


def load_and_verify_bundle(bundle_dir: Path, *, expected_target: str) -> LoadedProductionBundle:
    """Verify SHA-256 checksums, safe paths, and required files for a portable production bundle."""
    try:
        ver = verify_production_bundle(bundle_dir)
    except Exception as exc:
        raise BundleIntegrityError(f"Bundle integrity check failed for {expected_target}: {exc}") from exc

    b_man = ver["bundle_manifest"]
    if b_man.get("task") not in {"regression", "classification"}:
        raise BundleIntegrityError(f"Invalid bundle task in {expected_target}: {b_man.get('task')!r}")
    if expected_target == "temperature" and b_man.get("task") != "regression":
        raise BundleIntegrityError("Temperature bundle must be a regression bundle.")
    if expected_target == "precipitation" and b_man.get("task") != "classification":
        raise BundleIntegrityError("Precipitation bundle must be a classification bundle.")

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
        meta_p = cdir / str(arch["metadata_file"])
        w_p = cdir / str(arch["weights_file"])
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
    )
