"""EarthCast Task 16 unified benchmark, frozen holdout gate, and production bundle package."""

from earthcast.benchmark.contracts import (
    PROTOCOL_VERSION,
    ArtifactAuditStatus,
    ForecastResult,
    HoldoutAuthorizationError,
    HoldoutLedgerState,
)
from earthcast.benchmark.freeze import freeze_holdout_protocol, verify_frozen_holdout_manifest
from earthcast.benchmark.registry import build_and_audit_candidate_registry
from earthcast.benchmark.reporting import (
    TASK16_FIGURE_FILES,
    export_production_bundles,
    generate_benchmark_figures,
    regenerate_benchmark_figures,
    verify_production_bundle,
)

__all__ = [
    "ArtifactAuditStatus",
    "ForecastResult",
    "HoldoutAuthorizationError",
    "HoldoutLedgerState",
    "PROTOCOL_VERSION",
    "TASK16_FIGURE_FILES",
    "build_and_audit_candidate_registry",
    "export_production_bundles",
    "freeze_holdout_protocol",
    "generate_benchmark_figures",
    "regenerate_benchmark_figures",
    "verify_frozen_holdout_manifest",
    "verify_production_bundle",
]
