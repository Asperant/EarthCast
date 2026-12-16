"""Startup model instantiation and weights_only=True restoration for EarthCast serving."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from earthcast.benchmark.adapters import _build_t12_torch_model, _build_t15_torch_model
from earthcast.serving.bundles import LoadedComponentArtifact, LoadedProductionBundle
from earthcast.serving.errors import BundleIntegrityError


@dataclass(frozen=True)
class LoadedTorchModel:
    model_id: str
    module: torch.nn.Module
    config: dict[str, Any]
    t_mean: float
    t_scale: float
    parameter_count: int


def load_component_model(comp: LoadedComponentArtifact) -> LoadedTorchModel:
    """Load a verified PyTorch model with weights_only=True, verify finite/shape/dtype, in eval() mode."""
    try:
        st_dict = torch.load(comp.weights_path, map_location="cpu", weights_only=True)
        if not isinstance(st_dict, dict) or not st_dict:
            raise BundleIntegrityError(f"Empty or invalid state_dict for {comp.model_id}.")

        exp_shapes = comp.metadata.get("parameter_shapes")
        exp_dtypes = comp.metadata.get("parameter_dtypes")
        for pname, tensor in st_dict.items():
            if not torch.is_tensor(tensor) or not bool(torch.isfinite(tensor).all()):
                raise BundleIntegrityError(f"Non-finite tensor {pname!r} in {comp.model_id}.")
            if isinstance(exp_shapes, dict) and pname in exp_shapes and list(tensor.shape) != list(exp_shapes[pname]):
                raise BundleIntegrityError(f"Shape mismatch for {pname!r} in {comp.model_id}: {list(tensor.shape)} != {exp_shapes[pname]}.")
            if isinstance(exp_dtypes, dict) and pname in exp_dtypes and str(tensor.dtype) != str(exp_dtypes[pname]):
                raise BundleIntegrityError(f"Dtype mismatch for {pname!r} in {comp.model_id}: {tensor.dtype} != {exp_dtypes[pname]}.")

        if comp.adapter_type == "torch_spatial_cnn":
            cinfo = comp.architecture_spec.get("t12_manifest_entry")
            if not isinstance(cinfo, dict):
                raise BundleIntegrityError(f"Missing embedded t12_manifest_entry for {comp.model_id}.")
            mdl, cfg = _build_t12_torch_model(cinfo, st_dict)
        elif comp.adapter_type == "torch_spatiotemporal":
            mdl, cfg = _build_t15_torch_model(comp.metadata)
        else:
            raise BundleIntegrityError(f"Unsupported adapter_type {comp.adapter_type!r} for {comp.model_id}.")

        mdl.load_state_dict(st_dict, strict=True)
        mdl.eval()
        for p in mdl.parameters():
            p.requires_grad_(False)
        n_params = sum(int(p.numel()) for p in mdl.parameters())
        exp_count = comp.metadata.get("parameter_count")
        if exp_count is not None and n_params != int(exp_count):
            raise BundleIntegrityError(f"Parameter count mismatch for {comp.model_id}: {n_params} != {exp_count}.")
        tt = comp.architecture_spec.get("target_transform", {})
        return LoadedTorchModel(
            model_id=comp.model_id,
            module=mdl,
            config=cfg,
            t_mean=float(tt.get("t_mean", comp.metadata.get("t_mean", 0.0))),
            t_scale=float(tt.get("t_scale", comp.metadata.get("t_scale", 1.0))),
            parameter_count=n_params,
        )
    except BundleIntegrityError:
        raise
    except Exception as exc:
        raise BundleIntegrityError(f"Failed to load model component {comp.model_id}: {exc}") from exc


def load_all_bundle_models(bundle: LoadedProductionBundle) -> dict[str, LoadedTorchModel]:
    return {cid: load_component_model(comp) for cid, comp in bundle.components.items()}
