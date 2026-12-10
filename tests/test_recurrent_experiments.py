"""End-to-end pipeline, frozen evaluation, invariance, and corruption rejection tests for Task 13."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from earthcast.recurrent_experiments import main as recurrent_cli_main, run_recurrent_experiments
from earthcast.recurrent_visualization import TASK13_FIGURE_FILES, regenerate_task13_figures_from_reports


def test_synthetic_recurrent_cli_reports_figures_eval_only_and_corruption(tmp_path: Path) -> None:
    rep_dir = tmp_path / "reports"
    art_dir = tmp_path / "artifacts"
    rc = recurrent_cli_main(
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

    required = [
        "experiment-config.json",
        "regional-preflight-report.json",
        "bptt-verification.json",
        "pytorch-reference-comparison.json",
        "truncated-bptt-analysis.json",
        "gradient-flow-diagnostics.json",
        "synthetic-experiment-results.json",
        "sequence-profiling.json",
        "temporal-representation-manifest.json",
        "architecture-configurations.json",
        "hyperparameter-search-results.csv",
        "training-history.csv",
        "frozen-selection-manifest.json",
        "regression-leaderboard.csv",
        "classification-leaderboard.csv",
        "lookback-ablation-results.csv",
        "architecture-comparison.csv",
        "aggregation-comparison.csv",
        "calibration-results.csv",
        "seed-stability.csv",
        "regime-error-analysis.json",
        "summer-rain-analysis.json",
        "diurnal-error-profile.json",
        "temporal-explainability.json",
        "gate-diagnostics.json",
        "uncertainty-analysis.json",
        "serialization-verification.json",
        "runtime-benchmark.csv",
        "summary.md",
    ]
    for fn in required:
        p = rep_dir / fn
        assert p.exists(), f"Missing report artifact: {fn}"
        if fn.endswith(".json"):
            txt = p.read_text(encoding="utf-8")
            assert "NaN" not in txt and "Infinity" not in txt

    bptt = json.loads((rep_dir / "bptt-verification.json").read_text(encoding="utf-8"))
    assert bptt["all_passed"] is True
    pt_p = json.loads((rep_dir / "pytorch-reference-comparison.json").read_text(encoding="utf-8"))
    assert pt_p["all_passed"] is True
    tbptt = json.loads((rep_dir / "truncated-bptt-analysis.json").read_text(encoding="utf-8"))
    assert tbptt["passed"] is True
    ser = json.loads((rep_dir / "serialization-verification.json").read_text(encoding="utf-8"))
    assert ser["serialization_passed"] is True

    # Verify all 34 figures exist and report-based regeneration succeeds
    for fig_fn in TASK13_FIGURE_FILES:
        fp = rep_dir / "figures" / fig_fn
        assert fp.exists() and fp.stat().st_size > 1000, f"Invalid figure {fig_fn}"
    regen = regenerate_task13_figures_from_reports(
        rep_dir, figures=["01_bptt_gradient_flow_diagram.png", "19_temperature_model_leaderboard.png"]
    )
    assert len(regen) == 2

    # Save baseline combined CSVs then run --eval-only and verify bit-identical evaluation parity
    reg_comb = pd.read_csv(rep_dir / "regression-leaderboard.csv")
    cls_comb = pd.read_csv(rep_dir / "classification-leaderboard.csv")
    cal_comb = pd.read_csv(rep_dir / "calibration-results.csv")
    seed_comb = pd.read_csv(rep_dir / "seed-stability.csv")

    ev_res = run_recurrent_experiments(
        reports_dir=rep_dir,
        artifacts_dir=art_dir,
        quick=True,
        synthetic_only=True,
        eval_only=True,
        threads=2,
        seed=42,
    )
    assert ev_res["status"] == "completed"
    for name_csv, df_orig in (
        ("regression-leaderboard.csv", reg_comb),
        ("classification-leaderboard.csv", cls_comb),
        ("calibration-results.csv", cal_comb),
        ("seed-stability.csv", seed_comb),
    ):
        df_ev = pd.read_csv(rep_dir / name_csv)
        assert list(df_orig.columns) == list(df_ev.columns)
        for col in df_orig.columns:
            if pd.api.types.is_numeric_dtype(df_orig[col]):
                np.testing.assert_allclose(
                    df_orig[col].to_numpy(dtype=np.float64),
                    df_ev[col].to_numpy(dtype=np.float64),
                    rtol=1e-6,
                    atol=1e-6,
                    equal_nan=True,
                )

    # Corrupt selected checkpoint and confirm eval_only rejects via SHA-256 verification
    man = json.loads((rep_dir / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    sel_cid = man["selected_recurrent_regression"]
    w_pt = art_dir / "candidates" / sel_cid / "model_state.pt"
    w_pt.write_bytes(w_pt.read_bytes()[:-4] + b"\xff\xff\xff\xff")
    with pytest.raises(ValueError, match="corruption"):
        run_recurrent_experiments(
            reports_dir=rep_dir,
            artifacts_dir=art_dir,
            quick=True,
            synthetic_only=True,
            eval_only=True,
            threads=2,
            seed=42,
        )


def test_frozen_selection_invariant_to_2024_evaluation_labels(tmp_path: Path) -> None:
    """Mutating 2024 evaluation labels must NOT change dev_only training, selection, thresholds, or checkpoints."""
    rep_a = tmp_path / "run_a_rep"
    art_a = tmp_path / "run_a_art"
    rep_b = tmp_path / "run_b_rep"
    art_b = tmp_path / "run_b_art"

    run_recurrent_experiments(
        reports_dir=rep_a,
        artifacts_dir=art_a,
        quick=True,
        synthetic_only=True,
        dev_only=True,
        threads=2,
        seed=42,
    )
    rng = np.random.default_rng(999)
    n_ev = 160
    run_recurrent_experiments(
        reports_dir=rep_b,
        artifacts_dir=art_b,
        quick=True,
        synthetic_only=True,
        dev_only=True,
        threads=2,
        seed=42,
        eval_labels_override={
            "y_reg_eval": rng.normal(40.0, 15.0, size=n_ev),
            "y_cls_eval": rng.integers(0, 2, size=n_ev, dtype=np.int64),
        },
    )

    man_a = json.loads((rep_a / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    man_b = json.loads((rep_b / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    assert man_a == man_b
