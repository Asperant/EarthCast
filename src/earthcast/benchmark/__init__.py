"""EarthCast Task 16 unified benchmark, frozen holdout gate, and production bundle package."""

from earthcast.benchmark.contracts import (
    ArtifactAuditStatus,
    ForecastResult,
    HoldoutAuthorizationError,
    HoldoutLedgerState,
    PROTOCOL_VERSION,
)
from earthcast.benchmark.freeze import freeze_holdout_protocol, verify_frozen_holdout_manifest
from earthcast.benchmark.registry import build_and_audit_candidate_registry
from earthcast.benchmark.reporting import (
    TASK16_FIGURE_FILES,
    export_production_bundles,
    generate_task16_figures,
    regenerate_task16_figures_from_reports,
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
    "generate_task16_figures",
    "regenerate_task16_figures_from_reports",
    "verify_frozen_holdout_manifest",
    "verify_production_bundle",
]
