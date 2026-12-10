"""Deterministic pipeline, leakage-prevention, and invariance tests for Task 12 experiments."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from earthcast.models.spatial_cnn import StaticFeatureScaler, compute_receptive_field, extract_spatial_crop
from earthcast.regional.grid import RegionalGridConfig
from earthcast.spatial_experiments import main as spatial_cli_main, run_spatial_experiments
from earthcast.spatial_visualization import TASK12_FIGURE_FILES, regenerate_task12_figures_from_reports


def test_spatial_crop_static_scaling_and_receptive_field() -> None:
    grid = RegionalGridConfig()
    x = np.arange(81, dtype=np.float32).reshape(1, 1, 9, 9)
    for k in (1, 3, 5, 7, 9):
        c = extract_spatial_crop(x, k)
        assert c.shape == (1, 1, k, k)
        assert float(c[0, 0, k // 2, k // 2]) == 40.0

    with pytest.raises(ValueError, match="positive odd integer"):
        extract_spatial_crop(x, 4)

    lat2d, lon2d = grid.coordinate_mesh()
    elev = np.linspace(0.0, 1200.0, 81, dtype=np.float32).reshape(9, 9)
    st = np.stack([lat2d.astype(np.float32), lon2d.astype(np.float32), elev], axis=0)
    scaled = StaticFeatureScaler().fit(st, grid).transform(st)
    assert scaled.shape == (3, 9, 9)
    assert abs(float(scaled[0, 4, 4])) < 1e-6
    assert abs(float(scaled[1, 4, 4])) < 1e-6
    assert abs(float(np.mean(scaled[2]))) < 1e-5
    assert abs(float(np.std(scaled[2])) - 1.0) < 1e-4

    rf = compute_receptive_field([(3, 1, 1), (3, 1, 1), (3, 1, 2)])
    assert rf["receptive_field"] == 9


def test_synthetic_pipeline_cli_reports_and_figure_regeneration(tmp_path: Path) -> None:
    rep_dir = tmp_path / "reports"
    art_dir = tmp_path / "artifacts"
    rc = spatial_cli_main(
        [
            "--synthetic-only",
            "--quick",
            "--threads",
            "2",
            "--reports-dir",
            str(rep_dir),
            "--artifacts-dir",
            str(art_dir),
        ]
    )
    assert rc == 0

    required_files = [
        "experiment-config.json",
        "regional-preflight-report.json",
        "convolution-verification.json",
        "pooling-verification.json",
        "batchnorm2d-verification.json",
        "pytorch-reference-comparison.json",
        "synthetic-experiment-results.json",
        "receptive-field-analysis.json",
        "architecture-configurations.json",
        "hyperparameter-search-results.csv",
        "frozen-selection-manifest.json",
        "regression-leaderboard.csv",
        "classification-leaderboard.csv",
        "spatial-ablation-results.csv",
        "static-feature-ablation.csv",
        "aggregation-comparison.csv",
        "hybrid-model-results.csv",
        "training-history.csv",
        "spatial-explainability.json",
        "regime-error-analysis.json",
        "summer-rain-analysis.json",
        "calibration-results.csv",
        "uncertainty-analysis.json",
        "seed-stability.csv",
        "runtime-benchmark.csv",
        "serialization-verification.json",
        "summary.md",
    ]
    for fname in required_files:
        p = rep_dir / fname
        assert p.exists(), f"Missing report artifact: {fname}"
        if fname.endswith(".json"):
            raw = p.read_text(encoding="utf-8")
            assert "NaN" not in raw and "Infinity" not in raw

    conv_ver = json.loads((rep_dir / "convolution-verification.json").read_text(encoding="utf-8"))
    assert conv_ver["all_cases_passed"] is True
    pool_ver = json.loads((rep_dir / "pooling-verification.json").read_text(encoding="utf-8"))
    assert pool_ver["all_passed"] is True
    bn_ver = json.loads((rep_dir / "batchnorm2d-verification.json").read_text(encoding="utf-8"))
    assert bn_ver["all_passed"] is True
    pt_ver = json.loads((rep_dir / "pytorch-reference-comparison.json").read_text(encoding="utf-8"))
    assert pt_ver["all_passed"] is True
    ser_ver = json.loads((rep_dir / "serialization-verification.json").read_text(encoding="utf-8"))
    assert ser_ver["serialization_passed"] is True

    # Verify all 32 figures exist and report-based regeneration succeeds
    for fig_name in TASK12_FIGURE_FILES:
        fig_p = rep_dir / "figures" / fig_name
        assert fig_p.exists() and fig_p.stat().st_size > 1000, f"Invalid figure {fig_name}"

    regen = regenerate_task12_figures_from_reports(rep_dir, figures=["01_convolution_forward_operation.png", "18_temperature_model_leaderboard.png"])
    assert len(regen) == 2

    # Verify --eval-only cleanly re-evaluates saved frozen checkpoints
    ev_res = run_spatial_experiments(
        reports_dir=rep_dir,
        artifacts_dir=art_dir,
        quick=True,
        synthetic_only=True,
        eval_only=True,
        threads=2,
        seed=42,
    )
    assert ev_res["status"] == "completed"


def test_frozen_selection_invariant_to_2024_evaluation_labels(tmp_path: Path) -> None:
    """Mutating 2024 evaluation labels must NOT alter training, selection, thresholds, or checkpoints."""
    rep_a = tmp_path / "run_a_rep"
    art_a = tmp_path / "run_a_art"
    rep_b = tmp_path / "run_b_rep"
    art_b = tmp_path / "run_b_art"

    run_spatial_experiments(
        reports_dir=rep_a,
        artifacts_dir=art_a,
        quick=True,
        synthetic_only=True,
        threads=2,
        seed=42,
    )

    rng = np.random.default_rng(999)
    n_ev = 160
    mutated_eval = {
        "y_reg_eval": rng.normal(50.0, 20.0, size=n_ev),
        "y_cls_eval": rng.integers(0, 2, size=n_ev, dtype=np.int64),
    }
    run_spatial_experiments(
        reports_dir=rep_b,
        artifacts_dir=art_b,
        quick=True,
        synthetic_only=True,
        threads=2,
        seed=42,
        eval_labels_override=mutated_eval,
    )

    man_a = json.loads((rep_a / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    man_b = json.loads((rep_b / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    assert man_a == man_b
