"""End-to-end tests for EarthCast Task 10 leakage guards, CLI, and 2024 label invariance."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from earthcast.advanced_neural_experiments import (
    DEFAULT_TASK10_ARTIFACTS_DIR,
    run_advanced_neural_experiments,
)
from earthcast.advanced_neural_visualization import TASK10_FIGURE_FILES
from earthcast.neural_experiments import _load_guarded_datasets


def _strict_json_load(path: Path) -> object:
    def _reject(val: str) -> None:
        raise ValueError(f"Invalid non-finite JSON token {val!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject)


def test_quick_synthetic_task10_pipeline_and_strict_json(tmp_path: Path) -> None:
    rep_dir = tmp_path / "reports_t10"
    art_dir = tmp_path / "artifacts_t10"
    res = run_advanced_neural_experiments(
        reports_dir=rep_dir,
        artifacts_dir=art_dir,
        quick=True,
        synthetic_only=True,
        skip_pytorch=False,
        seed=42,
        n_threads=1,
        require_canonical_paths=False,
    )
    assert res["holdout_2025_accessed"] is False
    assert res["figures_count"] == len(TASK10_FIGURE_FILES)

    for fname in TASK10_FIGURE_FILES:
        fpath = rep_dir / "figures" / fname
        assert fpath.exists() and fpath.stat().st_size > 1000, f"Missing/empty figure {fname}"

    for jname in (
        "experiment-config.json",
        "frozen-selection-manifest.json",
        "normalization-verification.json",
        "optimizer-verification.json",
        "scheduler-verification.json",
        "reference-verification.json",
        "checkpoint-resume-verification.json",
        "gradient-diagnostics.json",
        "activation-sparsity.json",
        "summer-rain-analysis.json",
        "uncertainty-analysis.json",
        "serialization-check.json",
    ):
        _strict_json_load(rep_dir / jname)

    sp = _strict_json_load(rep_dir / "activation-sparsity.json")
    assert isinstance(sp, dict)
    for m in sp["models"]:
        assert "zero_activation_fraction" in m
        assert "inactive_neuron_fraction" in m
        assert "persistent_inactive_fraction" in m

    rv = _strict_json_load(rep_dir / "checkpoint-resume-verification.json")
    assert isinstance(rv, dict)
    assert rv["loss_max_diff"] < 1e-11
    assert rv["pred_max_diff"] < 1e-11


def test_holdout_2025_pre_read_rejection_in_task10_pipeline(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="2025"):
        run_advanced_neural_experiments(
            reports_dir=tmp_path / "rep",
            artifacts_dir=tmp_path / "art",
            reg_val_path=tmp_path / "antalya_2025_holdout.parquet",
            quick=True,
            synthetic_only=False,
            require_canonical_paths=False,
        )


def test_2024_label_invariance_for_frozen_selection_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove 2024 targets cannot affect model/threshold/calibration selection or frozen manifest."""
    import earthcast.advanced_neural_experiments as ane

    base_ds = _load_guarded_datasets(
        reg_train_path=Path("unused"),
        reg_val_path=Path("unused"),
        reg_split_manifest_path=Path("unused"),
        cls_train_path=Path("unused"),
        cls_val_path=Path("unused"),
        cls_split_manifest_path=Path("unused"),
        feature_manifest_path=Path("unused"),
        quick=True,
        synthetic_only=True,
        seed=42,
        require_canonical_paths=False,
    )

    corrupted_ds = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in base_ds.items()}
    corrupted_ds["y_reg_eval"] = -999.0 * base_ds["y_reg_eval"] + 500.0
    corrupted_ds["y_cls_eval"] = 1 - base_ds["y_cls_eval"]

    monkeypatch.setattr(ane, "_load_guarded_datasets", lambda **kwargs: base_ds)
    rep_a = tmp_path / "rep_a"
    run_advanced_neural_experiments(
        reports_dir=rep_a,
        artifacts_dir=tmp_path / "art_a",
        quick=True,
        synthetic_only=True,
        skip_pytorch=True,
        seed=42,
        n_threads=1,
        require_canonical_paths=False,
    )

    monkeypatch.setattr(ane, "_load_guarded_datasets", lambda **kwargs: corrupted_ds)
    rep_b = tmp_path / "rep_b"
    run_advanced_neural_experiments(
        reports_dir=rep_b,
        artifacts_dir=tmp_path / "art_b",
        quick=True,
        synthetic_only=True,
        skip_pytorch=True,
        seed=42,
        n_threads=1,
        require_canonical_paths=False,
    )

    manifest_a = (rep_a / "frozen-selection-manifest.json").read_text(encoding="utf-8")
    manifest_b = (rep_b / "frozen-selection-manifest.json").read_text(encoding="utf-8")
    assert manifest_a == manifest_b


def test_task10_cli_entrypoint_smoke(tmp_path: Path) -> None:
    rep_dir = tmp_path / "cli_rep"
    art_dir = tmp_path / "cli_art"
    cmd = [
        str(Path(sys.executable).parent / "earthcast-train-regularized-mlp"),
        "--quick",
        "--synthetic-only",
        "--skip-pytorch",
        "--reports-dir",
        str(rep_dir),
        "--artifacts-dir",
        str(art_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert (rep_dir / "summary.md").exists()
    assert (rep_dir / "frozen-selection-manifest.json").exists()


def test_all_candidate_thresholds_frozen_before_eval(tmp_path: Path, monkeypatch) -> None:
    import earthcast.advanced_neural_experiments as ane

    manifest_written = False
    calls_after_manifest: list[str] = []
    orig_select_thr = ane._select_best_threshold_dev
    orig_write_json = ane._write_json

    def tracked_select_thr(*args, **kwargs):
        if manifest_written:
            calls_after_manifest.append("select_best_threshold_dev")
        return orig_select_thr(*args, **kwargs)

    def tracked_write_json(path: Path, payload):
        nonlocal manifest_written
        res = orig_write_json(path, payload)
        if Path(path).name == "frozen-selection-manifest.json":
            manifest_written = True
        return res

    monkeypatch.setattr(ane, "_select_best_threshold_dev", tracked_select_thr)
    monkeypatch.setattr(ane, "_write_json", tracked_write_json)

    rep_dir = tmp_path / "frozen_rep"
    run_advanced_neural_experiments(
        reports_dir=rep_dir,
        artifacts_dir=tmp_path / "frozen_art",
        quick=True,
        synthetic_only=True,
        skip_pytorch=True,
        seed=42,
        n_threads=1,
        require_canonical_paths=False,
    )

    assert manifest_written is True
    assert calls_after_manifest == []

    manifest = json.loads((rep_dir / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    for reg_entry in manifest["evaluated_regression_candidates"]:
        assert {"candidate_id", "configuration", "feature_ordering", "best_epoch", "decision_threshold", "calibration_state", "random_seed", "checkpoint_identity"}.issubset(reg_entry.keys())
    for cls_entry in manifest["evaluated_classification_candidates"]:
        assert {"candidate_id", "configuration", "feature_ordering", "best_epoch", "decision_threshold", "calibration_state", "random_seed", "checkpoint_identity"}.issubset(cls_entry.keys())
        assert isinstance(cls_entry["decision_threshold"], float)
        assert np.isfinite(cls_entry["decision_threshold"])


def test_report_based_targeted_figure_regeneration(tmp_path: Path) -> None:
    import hashlib
    import shutil
    import pandas as pd
    from earthcast.advanced_neural_visualization import AUDITED_TASK10_FIGURES, regenerate_task10_figures_from_reports

    src_reports = Path(__file__).resolve().parent.parent / "reports" / "modeling" / "task10"
    rep_copy = tmp_path / "rep"
    rep_copy.mkdir(parents=True)
    needed = (
        "ablation-regression.csv",
        "ablation-classification.csv",
        "activation-sparsity.json",
        "multitask-results.csv",
        "gradient-diagnostics.json",
        "checkpoint-resume-verification.json",
        "runtime-benchmark.csv",
    )
    for name in needed:
        shutil.copy2(src_reports / name, rep_copy / name)

    manifest = regenerate_task10_figures_from_reports(
        reports_dir=rep_copy,
        figures=["09", "10", "13", "14", "22", "27", "28"],
        write_manifest=True,
    )
    assert manifest["placeholder_values_used"] is False
    assert set(manifest["regenerated_figures"].keys()) == set(AUDITED_TASK10_FIGURES)
    assert (rep_copy / "figure-regeneration-manifest.json").exists()

    figs_created = sorted(p.name for p in (rep_copy / "figures").glob("*.png"))
    assert figs_created == sorted(AUDITED_TASK10_FIGURES)

    for fname, info in manifest["regenerated_figures"].items():
        actual_sha = hashlib.sha256((rep_copy / "figures" / fname).read_bytes()).hexdigest()
        assert info["sha256"] == actual_sha
        assert info["size_bytes"] > 1000

    # Reject missing required source file instead of using placeholders
    (rep_copy / "checkpoint-resume-verification.json").unlink()
    with pytest.raises(FileNotFoundError):
        regenerate_task10_figures_from_reports(reports_dir=rep_copy, figures=["27"], write_manifest=False)

    # Reject NaN numeric values in persisted report
    df_bad = pd.read_csv(rep_copy / "ablation-regression.csv")
    df_bad.loc[0, "dev_rmse"] = np.nan
    df_bad.to_csv(rep_copy / "ablation-regression.csv", index=False)
    with pytest.raises(ValueError, match="Non-finite"):
        regenerate_task10_figures_from_reports(reports_dir=rep_copy, figures=["09"], write_manifest=False)


