"""Research benchmark, Task 01-18 summary, and allowlisted figure serving endpoints."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

router = APIRouter(prefix="/api/v1/research", tags=["research"])

REPORTS_ROOT = Path("reports")
FIGURES_ALLOWLIST_DIRS = (
    REPORTS_ROOT / "figures",
    REPORTS_ROOT / "modeling" / "task12" / "figures",
    REPORTS_ROOT / "modeling" / "task13" / "figures",
    REPORTS_ROOT / "modeling" / "task14" / "figures",
    REPORTS_ROOT / "modeling" / "task15" / "figures",
    REPORTS_ROOT / "modeling" / "task16" / "figures",
    REPORTS_ROOT / "production" / "task17" / "figures",
)


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _collect_allowlisted_figures() -> dict[str, dict[str, Any]]:
    catalog: dict[str, dict[str, Any]] = {}
    for d in FIGURES_ALLOWLIST_DIRS:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.png")):
            rel = p.relative_to(REPORTS_ROOT).as_posix()
            fig_id = rel.replace("/", "__")
            catalog[fig_id] = {
                "figure_id": fig_id,
                "filename": p.name,
                "relative_path": rel,
                "category": d.parent.name if d.name == "figures" else "core",
                "size_bytes": int(p.stat().st_size),
                "url": f"/api/v1/research/figures/{fig_id}",
                "_abs_path": p.resolve(),
            }
    return catalog


@router.get("/summary")
async def get_research_summary() -> dict[str, Any]:
    task16_dir = REPORTS_ROOT / "modeling" / "task16"
    sel_p = task16_dir / "primary-model-selection.json"
    audit_p = task16_dir / "audit" / "integrity-audit.json"
    sel = json.loads(sel_p.read_text(encoding="utf-8")) if sel_p.exists() else {}
    audit = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.exists() else {}

    progression = {
        "temperature_rmse_c": [
            {"task": "Task 03", "model": "Persistence Baseline", "rmse_2024": 2.0491, "selected_pre_holdout": True},
            {"task": "Task 10", "model": "Combined Residual MLP", "rmse_2024": 1.7595, "selected_pre_holdout": True},
            {"task": "Task 12", "model": "Hybrid CNN + 140F", "rmse_2024": 1.7128, "selected_pre_holdout": False},
            {"task": "Task 13", "model": "Selected GRU", "rmse_2024": 1.6854, "selected_pre_holdout": True},
            {"task": "Task 14", "model": "Selected Transformer", "rmse_2024": 1.6837, "selected_pre_holdout": True},
            {"task": "Task 14", "model": "Hybrid Transformer + 140F", "rmse_2024": 1.6757, "selected_pre_holdout": False},
            {"task": "Task 12", "model": "Flat Regional + 140F MLP (Primary)", "rmse_2024": 1.6740, "selected_pre_holdout": True},
        ],
        "precipitation_ap": [
            {"task": "Task 07", "model": "ExtraTrees", "ap_2024": 0.8365, "selected_pre_holdout": False},
            {"task": "Task 13", "model": "Selected GRU", "ap_2024": 0.8629, "selected_pre_holdout": True},
            {"task": "Task 12", "model": "Selected Spatial CNN", "ap_2024": 0.8657, "selected_pre_holdout": True},
            {"task": "Task 12", "model": "Flat Regional + 140F MLP", "ap_2024": 0.8689, "selected_pre_holdout": True},
            {"task": "Task 14", "model": "Selected Transformer", "ap_2024": 0.8711, "selected_pre_holdout": True},
            {"task": "Task 15", "model": "Equal-Probability ST Ensemble (Primary)", "ap_2024": 0.8715, "selected_pre_holdout": True},
        ],
    }

    return {
        "project": "EarthCast",
        "location": "Antalya, Turkey (37.00 N, 30.75 E)",
        "dataset": {
            "regional_store": "data/regional/era5_9x9_2015_2024.zarr",
            "dynamic_shape": [87672, 11, 9, 9],
            "static_shape": [3, 9, 9],
            "train_origins": 69936,
            "dev_origins_2023": 8736,
            "comparison_origins_2024": 8760,
        },
        "primary_selection": sel,
        "task16_integrity_audit": audit,
        "progression": progression,
    }


@router.get("/benchmark")
async def get_research_benchmark(
    task: str | None = Query(default=None),
    period: str | None = Query(default=None),
) -> dict[str, Any]:
    task16_dir = REPORTS_ROOT / "modeling" / "task16"
    reg_p = task16_dir / "executable-candidate-registry.json"
    b23_csv = task16_dir / "benchmark-2023.csv"
    b24_csv = task16_dir / "benchmark-2024.csv"
    hold_csv = task16_dir / "holdout-2025-benchmark.csv"
    skill_csv = task16_dir / "audit" / "corrected-skill-metrics.csv"

    registry = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.exists() else []
    unified = [
        {**r, "period": "2023_dev", "is_primary": r.get("model_id") in {"reg_t12_flat_140f_mlp", "cls_st_equal_probability_ensemble"}}
        for r in _read_csv_rows(b23_csv)
    ] + [
        {**r, "period": "2024_comparison", "is_primary": r.get("model_id") in {"reg_t12_flat_140f_mlp", "cls_st_equal_probability_ensemble"}}
        for r in _read_csv_rows(b24_csv)
    ]
    holdout = _read_csv_rows(hold_csv)
    corrected_skill = _read_csv_rows(skill_csv)

    if task:
        unified = [r for r in unified if r.get("task") == task]
        holdout = [r for r in holdout if r.get("task") == task]
    if period:
        unified = [r for r in unified if r.get("period") == period]

    return {
        "candidate_registry_count": len(registry) if isinstance(registry, list) else len(registry.get("candidates", [])),
        "candidates": registry if isinstance(registry, list) else registry.get("candidates", []),
        "unified_2023_2024": unified,
        "holdout_2025_published": holdout,
        "corrected_skill_2025": corrected_skill,
    }


@router.get("/figures")
async def list_research_figures() -> dict[str, Any]:
    cat = _collect_allowlisted_figures()
    items = [{k: v for k, v in meta.items() if k != "_abs_path"} for meta in cat.values()]
    return {"count": len(items), "items": items}


@router.get("/figures/{figure_id}")
async def get_research_figure(figure_id: str) -> FileResponse:
    cat = _collect_allowlisted_figures()
    meta = cat.get(figure_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Figure {figure_id!r} not found in allowlisted catalog.")
    return FileResponse(meta["_abs_path"], media_type="image/png")
