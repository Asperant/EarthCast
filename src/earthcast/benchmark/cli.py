"""CLI entrypoint `earthcast-final-benchmark` for Task 16 Stage A & Stage B execution."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.benchmark.contracts import (
    TASK16_ARTIFACTS_DIR,
    TASK16_HOLDOUT_CACHE_DIR,
    TASK16_HOLDOUT_RAW_DIR,
    TASK16_HOLDOUT_ZARR_PATH,
    TASK16_PRODUCTION_DIR,
    TASK16_REPORTS_DIR,
)
from earthcast.benchmark.evaluation import score_holdout_2025
from earthcast.benchmark.freeze import freeze_holdout_protocol
from earthcast.benchmark.holdout import (
    acquire_authorized_regional_holdout_2025,
    predict_holdout_2025,
    prepare_holdout_features_2025,
)
from earthcast.benchmark.registry import (
    build_and_audit_candidate_registry,
    build_task15_review_corrections_report,
    build_warning_audit_report,
)
from earthcast.benchmark.reporting import (
    export_production_bundles,
    generate_task16_figures,
    regenerate_task16_figures_from_reports,
    write_task16_markdown_reports,
)
from earthcast.benchmark.selection import run_pre_holdout_reproduction_and_selection
from earthcast.benchmark_registry import _write_json
from earthcast.classification_metrics import calibration_curve_bins, precision_recall_curve_points


def _build_and_save_figure_payload(reports_dir: Path, cache_dir: Path) -> dict[str, Any]:
    df_reg = pd.read_csv(reports_dir / "final-regression-leaderboard.csv")
    df_cls = pd.read_csv(reports_dir / "final-classification-leaderboard.csv")
    df_mon = pd.read_csv(reports_dir / "monthly-performance.csv")
    df_sea = pd.read_csv(reports_dir / "seasonal-performance.csv")
    df_regm = pd.read_csv(reports_dir / "weather-regime-performance.csv")
    df_sum = pd.read_csv(reports_dir / "summer-rain-analysis.csv")
    df_cal = pd.read_csv(reports_dir / "calibration-results.csv")
    df_boot = pd.read_csv(reports_dir / "paired-bootstrap-comparisons.csv")
    df_inf = pd.read_csv(reports_dir / "inference-benchmark.csv")
    df_repro = pd.read_csv(reports_dir / "model-reproduction-results.csv")
    shift = json.loads((reports_dir / "distribution-shift-analysis.json").read_text(encoding="utf-8"))
    man = json.loads((reports_dir / "frozen-holdout-manifest.json").read_text(encoding="utf-8"))
    pred_man = json.loads((reports_dir / "holdout-prediction-manifest.json").read_text(encoding="utf-8"))

    preds_z = np.load(pred_man["predictions_npz"], allow_pickle=False)
    targets_z = np.load(cache_dir / "targets_2025.npz", allow_pickle=False)
    y_reg = targets_z["y_reg"].astype(np.float64)
    y_cls = targets_z["y_cls"].astype(np.int64)
    prim_r = man["primary_temperature_model"]
    prim_c = man["primary_precipitation_model"]
    p_r = np.asarray(preds_z[prim_r], dtype=np.float64)
    p_c = np.asarray(preds_z[prim_c], dtype=np.float64)

    # Sampled PR/ROC/reliability curves
    pr_curves = {}
    roc_curves = {}
    rel_curves = {}
    for mid in [prim_c] + list(man["classification_challengers"][:3]):
        pm = np.asarray(preds_z[mid], dtype=np.float64)
        prec_arr, rec_arr, _ = precision_recall_curve_points(y_cls, pm)
        step = max(1, len(rec_arr) // 120)
        pr_curves[mid] = {"recall": rec_arr[::step].tolist(), "precision": prec_arr[::step].tolist()}
        thrs = np.linspace(0.0, 1.0, 81)
        tprs, fprs = [], []
        pos = max(1, int(np.sum(y_cls == 1)))
        neg = max(1, int(np.sum(y_cls == 0)))
        for t in thrs:
            yp = pm >= t
            tprs.append(float(np.sum(yp & (y_cls == 1)) / pos))
            fprs.append(float(np.sum(yp & (y_cls == 0)) / neg))
        roc_curves[mid] = {"fpr": fprs, "tpr": tprs}
        cb = calibration_curve_bins(y_cls, pm, n_bins=10)
        rel_curves[mid] = {
            "mean_pred": [b["mean_predicted_probability"] for b in cb["bins"] if b["count"] > 0],
            "frac_pos": [b["observed_positive_frequency"] for b in cb["bins"] if b["count"] > 0],
        }

    n_ts = min(240, len(y_reg))
    payload = {
        "primary_reg": prim_r,
        "primary_cls": prim_c,
        "reg_leaderboard": df_reg.to_dict(orient="records"),
        "cls_leaderboard": df_cls.to_dict(orient="records"),
        "monthly": df_mon.to_dict(orient="records"),
        "seasonal": df_sea.to_dict(orient="records"),
        "regimes": df_regm.to_dict(orient="records"),
        "summer": df_sum.to_dict(orient="records"),
        "calibration": df_cal.to_dict(orient="records"),
        "bootstrap": df_boot.to_dict(orient="records"),
        "inference": df_inf.to_dict(orient="records"),
        "reproduction": df_repro.to_dict(orient="records"),
        "shift": shift,
        "sample_timeseries": {"y_true": y_reg[:n_ts].tolist(), "primary": p_r[:n_ts].tolist()},
        "primary_reg_errors_sample": (y_reg - p_r)[::4].tolist(),
        "pr_curves": pr_curves,
        "roc_curves": roc_curves,
        "reliability_curves": rel_curves,
    }
    _write_json(reports_dir / "figure-payload.json", payload)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EarthCast Task 16 Unified Benchmark & Authorized 2025 Holdout CLI")
    parser.add_argument("--reports-dir", type=Path, default=TASK16_REPORTS_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=TASK16_ARTIFACTS_DIR)
    parser.add_argument("--production-dir", type=Path, default=TASK16_PRODUCTION_DIR)
    parser.add_argument("--audit-artifacts", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--pre-holdout", action="store_true")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--acquire-holdout", action="store_true")
    parser.add_argument("--prepare-holdout", action="store_true")
    parser.add_argument("--predict-holdout", action="store_true")
    parser.add_argument("--score-holdout", action="store_true")
    parser.add_argument("--export-bundles", action="store_true")
    parser.add_argument("--regenerate-figures", action="store_true")
    parser.add_argument("--audit-holdout", action="store_true")
    parser.add_argument("--no-git-anchor", action="store_true", help="Used only in isolated temporary-dir unit tests.")
    args = parser.parse_args(argv)

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    args.artifacts_dir.mkdir(parents=True, exist_ok=True)
    req_anchor = not bool(args.no_git_anchor)

    if args.audit_holdout:
        from earthcast.benchmark.audit import run_task16_integrity_audit
        res = run_task16_integrity_audit(reports_dir=args.reports_dir, cache_dir=TASK16_HOLDOUT_CACHE_DIR)
        print(f"Task 16 integrity audit complete: {res['reproduction_taxonomy_counts']}")
        return 0

    if args.regenerate_figures:
        figs = regenerate_task16_figures_from_reports(args.reports_dir)
        print(f"Regenerated {len(figs)} Task 16 figures.")
        return 0

    # Default (no Stage B flags) -> Stage A audit/verify only, NEVER touches 2025
    any_stage_b = any([args.acquire_holdout, args.prepare_holdout, args.predict_holdout, args.score_holdout, args.export_bundles])
    if args.audit_artifacts or args.verify or (not any_stage_b and not args.pre_holdout and not args.freeze):
        _write_json(args.reports_dir / "task15-review-corrections.json", build_task15_review_corrections_report())
        _write_json(args.reports_dir / "warning-audit.json", build_warning_audit_report())
        reg = build_and_audit_candidate_registry(artifacts_root=args.artifacts_dir, reconstruct_missing=False)
        _write_json(args.reports_dir / "executable-candidate-registry.json", reg)
        print(f"Audited {reg['total_registered']} candidates ({reg['eligible_count']} eligible); holdout_2025_accessed=False.")
        if not args.pre_holdout and not args.freeze and not any_stage_b:
            return 0

    if args.pre_holdout or args.freeze:
        _write_json(args.reports_dir / "task15-review-corrections.json", build_task15_review_corrections_report())
        _write_json(args.reports_dir / "warning-audit.json", build_warning_audit_report())
        sel_bundle = run_pre_holdout_reproduction_and_selection(reports_dir=args.reports_dir, artifacts_dir=args.artifacts_dir)
        print(
            f"Pre-holdout selection complete: temp={sel_bundle['selection']['primary_temperature_model']}, "
            f"precip={sel_bundle['selection']['primary_precipitation_model']}"
        )
        if args.freeze:
            frz = freeze_holdout_protocol(selection_bundle=sel_bundle, reports_dir=args.reports_dir)
            print(f"Frozen protocol SHA-256: {frz['manifest_sha256']}")

    if args.acquire_holdout:
        acquire_authorized_regional_holdout_2025(
            reports_dir=args.reports_dir,
            raw_dir=TASK16_HOLDOUT_RAW_DIR,
            store_path=TASK16_HOLDOUT_ZARR_PATH,
            require_committed_anchor=req_anchor,
        )
        print("Acquired and validated 2025 regional ERA5 9x9 holdout store.")

    if args.prepare_holdout:
        align = prepare_holdout_features_2025(
            reports_dir=args.reports_dir,
            cache_dir=TASK16_HOLDOUT_CACHE_DIR,
            store_2025_path=TASK16_HOLDOUT_ZARR_PATH,
            require_committed_anchor=req_anchor,
        )
        print(f"Prepared causal 2025 holdout features across {align['n_origins']} origins.")

    if args.predict_holdout:
        pman = predict_holdout_2025(
            reports_dir=args.reports_dir,
            artifacts_dir=args.artifacts_dir,
            cache_dir=TASK16_HOLDOUT_CACHE_DIR,
            require_committed_anchor=req_anchor,
        )
        print(f"Persisted frozen 2025 predictions ({pman['predictions_npz_sha256'][:12]}...).")

    if args.score_holdout:
        score_holdout_2025(
            reports_dir=args.reports_dir,
            artifacts_dir=args.artifacts_dir,
            cache_dir=TASK16_HOLDOUT_CACHE_DIR,
            require_committed_anchor=req_anchor,
        )
        payload = _build_and_save_figure_payload(args.reports_dir, TASK16_HOLDOUT_CACHE_DIR)
        figs = generate_task16_figures(payload, args.reports_dir / "figures")
        write_task16_markdown_reports(args.reports_dir)
        print(f"Scored 2025 holdout and generated {len(figs)} figures.")

    if args.export_bundles:
        bsum = export_production_bundles(reports_dir=args.reports_dir, production_dir=args.production_dir)
        print(f"Exported production bundles: {list(bsum.keys())}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
