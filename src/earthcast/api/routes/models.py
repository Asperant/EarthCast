"""Model registry and benchmark performance endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends

from earthcast.api.dependencies import get_config, get_service
from earthcast.serving.config import ServingConfig
from earthcast.serving.errors import ModelNotReadyError
from earthcast.serving.predictor import ForecastService

router = APIRouter(prefix="/api/v1", tags=["models"])


@router.get("/models")
async def get_models(
    config: ServingConfig = Depends(get_config),
    service: ForecastService = Depends(get_service),
) -> dict[str, Any]:
    if not service.ready or service.temperature_bundle is None or service.precipitation_bundle is None:
        raise ModelNotReadyError("Models are not loaded.")
    t_man = service.temperature_bundle.bundle_manifest
    p_man = service.precipitation_bundle.bundle_manifest
    return {
        "model_release": config.model_release,
        "app_version": config.app_version,
        "api_schema_version": config.api_schema_version,
        "temperature": {
            "model_id": t_man["model_id"],
            "task": t_man["task"],
            "adapter_type": t_man["adapter_type"],
            "parameter_count": sum(m.parameter_count for m in service.temp_models.values()),
            "input_schema": service.temperature_bundle.input_schema,
            "output_schema": service.temperature_bundle.output_schema,
            "frozen_manifest_sha256": t_man["frozen_manifest_sha256"],
        },
        "precipitation": {
            "model_id": p_man["model_id"],
            "task": p_man["task"],
            "adapter_type": p_man["adapter_type"],
            "ensemble_members": p_man["ensemble_members"],
            "ensemble_weights": p_man["ensemble_weights"],
            "ensemble_space": p_man["ensemble_space"],
            "frozen_threshold_2023": p_man["threshold_2023"],
            "component_parameter_counts": {k: m.parameter_count for k, m in service.precip_models.items()},
            "component_manifests": p_man.get("component_manifests", {}),
            "input_schema": service.precipitation_bundle.input_schema,
            "output_schema": service.precipitation_bundle.output_schema,
            "frozen_manifest_sha256": p_man["frozen_manifest_sha256"],
        },
    }


@router.get("/models/performance")
async def get_models_performance(
    config: ServingConfig = Depends(get_config),
    service: ForecastService = Depends(get_service),
) -> dict[str, Any]:
    if not service.ready or service.temperature_bundle is None or service.precipitation_bundle is None:
        raise ModelNotReadyError("Models are not loaded.")
    t_dec = service.temperature_bundle.bundle_manifest.get("production_decision", {})
    p_dec = service.precipitation_bundle.bundle_manifest.get("production_decision", {})
    return {
        "model_release": config.model_release,
        "temperature_primary": {
            **t_dec,
            "reported_2023_rmse": 1.5826145491,
            "reported_2024_rmse": 1.6740451544,
            "audited_2025_persistence_rmse_relative_reduction": 0.1876607975,
            "audited_2025_persistence_mse_skill": 0.3401046750,
        },
        "precipitation_primary": {
            **p_dec,
            "reported_2023_ap": 0.8885686900,
            "reported_2024_ap": 0.8714863630,
        },
        "audit_note": "Retrospective ERA5 reanalysis benchmark metrics (2023 dev, 2024 cmp, 2025 independent holdout).",
    }
