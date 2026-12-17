"""Fresh-clone preflight check for EarthCast production bundles, baselines, and replay datasets."""

from __future__ import annotations

import json
import sys
from typing import Any

from earthcast.serving.config import ServingConfig


def run_preflight_check(config: ServingConfig | None = None) -> dict[str, Any]:
    """Inspect required production bundles, monitoring baselines, and optional replay datasets."""
    cfg = config or ServingConfig.from_env()
    temp_dir = cfg.model_root / "temperature"
    precip_dir = cfg.model_root / "precipitation"
    baselines_path = cfg.monitoring_baselines_path
    zarr_path = cfg.replay_data_root / "regional" / "era5_9x9_2015_2024.zarr"
    legacy_2024 = cfg.replay_data_root / "raw" / "antalya_era5_2015-01-01_2025-12-31" / "2024-01-01_2024-12-31.json"

    checks = {
        "temperature_bundle": (temp_dir / "bundle-manifest.json").exists(),
        "precipitation_bundle": (precip_dir / "bundle-manifest.json").exists(),
        "monitoring_baselines": baselines_path.exists(),
        "regional_replay_zarr": zarr_path.exists(),
        "legacy_replay_2024": legacy_2024.exists(),
    }
    missing = [k for k, ok in checks.items() if not ok]
    ready_for_inference = checks["temperature_bundle"] and checks["precipitation_bundle"]
    ready_for_replay = ready_for_inference and checks["regional_replay_zarr"] and checks["legacy_replay_2024"]

    guidance: list[str] = []
    if not ready_for_inference:
        guidance.append(
            "Production model bundles are not tracked in Git. Download the earthcast-v1.0.0 release assets "
            "into artifacts/production/ or see docs/fresh-clone-and-release-assets.md."
        )
    if not checks["monitoring_baselines"]:
        guidance.append(
            "Monitoring baselines are missing at artifacts/monitoring/training_baselines_v1.json. "
            "Run build_training_baselines() with 2015-2022 training data or install the release asset."
        )
    if not ready_for_replay:
        guidance.append(
            "Historical 2023-2024 replay datasets are excluded from Git. Acquire authorized ERA5 inputs "
            "with earthcast-download / earthcast-download-regional before enabling EARTHCAST_REPLAY_ENABLED=true."
        )

    return {
        "model_release": cfg.model_release,
        "ready_for_inference": ready_for_inference,
        "ready_for_replay": ready_for_replay,
        "checks": checks,
        "missing": missing,
        "guidance": guidance,
    }


def main() -> None:
    report = run_preflight_check()
    print(json.dumps(report, indent=2))
    if not report["ready_for_inference"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
