"""End-to-end leakage, frozen-selection, checkpoint-reload, and reproducibility tests for Task 09."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from earthcast.neural_experiments import main, run_neural_experiments
from earthcast.neural_visualization import TASK09_FIGURE_FILES

EXPECTED_REPORTS = (
    "summary.md",
    "experiment-config.json",
    "frozen-selection-manifest.json",
    "architecture-configurations.json",
    "backpropagation-verification.json",
    "pytorch-reference-comparison.json",
    "initialization-results.json",
    "synthetic-experiment-results.json",
    "hyperparameter-search-results.csv",
    "regression-leaderboard.csv",
    "classification-leaderboard.csv",
    "multitask-results.csv",
    "training-history.csv",
    "gradient-analysis.json",
    "seed-stability.csv",
    "regime-error-analysis.json",
    "runtime-benchmark.csv",
    "serialization-verification.json",
)


def _load_strict_json(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")

    def _bad(tok: str) -> None:
        raise ValueError(f"Non-standard JSON token {tok!r} in {path}")

    return json.loads(raw, parse_constant=_bad)


def test_neural_pipeline_synthetic_quick_reports_and_reload(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    artifacts_dir = tmp_path / "artifacts"

    res = run_neural_experiments(
        reports_dir=reports_dir,
        artifacts_dir=artifacts_dir,
        quick=True,
        synthetic_only=True,
        seed=42,
        n_threads=1,
        require_canonical_paths=False,
    )
    assert res["holdout_2025_accessed"] is False
    assert res["figures_count"] == len(TASK09_FIGURE_FILES) == 26

    for fname in EXPECTED_REPORTS:
        p = reports_dir / fname
        assert p.exists(), f"Missing Task 09 report: {fname}"
        assert p.stat().st_size > 0
        if fname.endswith(".json"):
            _load_strict_json(p)

    for fig_name in TASK09_FIGURE_FILES:
        fp = reports_dir / "figures" / fig_name
        assert fp.exists(), f"Missing Task 09 figure: {fig_name}"
        assert fp.stat().st_size > 1000

    ser = _load_strict_json(reports_dir / "serialization-verification.json")
    assert ser["regression_reload_max_abs_diff"] == 0.0
    assert ser["classification_reload_prob_max_abs_diff"] == 0.0
    assert ser["multitask_temp_reload_max_abs_diff"] == 0.0
    assert ser["multitask_rain_reload_max_abs_diff"] == 0.0

    bp = _load_strict_json(reports_dir / "backpropagation-verification.json")
    for row in bp["cases"]:
        assert row["autodiff_vs_manual_abs"] < 1e-12

    syn = _load_strict_json(reports_dir / "synthetic-experiment-results.json")
    assert syn["xor"]["mlp_acc"] == 1.0
    assert syn["divergent_run"]["diverged"] is True

    rt = pd.read_csv(reports_dir / "runtime-benchmark.csv")
    assert (rt["fit_duration_sec"] > 0.0).all()


def test_neural_pipeline_blocks_2025_holdout_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_calls = 0

    def _forbid(*_args, **_kwargs):
        nonlocal read_calls
        read_calls += 1
        raise AssertionError("pd.read_parquet must not be invoked when holdout path is passed.")

    monkeypatch.setattr(pd, "read_parquet", _forbid)

    fake_tr = tmp_path / "train_24h.parquet"
    fake_tr.write_text("x", encoding="utf-8")
    fake_holdout = tmp_path / "test_24h.parquet"
    fake_holdout.write_text("x", encoding="utf-8")

    with pytest.raises(ValueError, match="Held-out test dataset|cannot be loaded"):
        run_neural_experiments(
            reports_dir=tmp_path / "r",
            artifacts_dir=tmp_path / "a",
            reg_train_path=fake_tr,
            reg_val_path=fake_holdout,
            quick=True,
            synthetic_only=False,
            require_canonical_paths=False,
        )
    assert read_calls == 0


def test_neural_cli_smoke(tmp_path: Path) -> None:
    rc = main(
        [
            "--quick",
            "--synthetic-only",
            "--skip-pytorch",
            "--reports-dir",
            str(tmp_path / "cli_r"),
            "--artifacts-dir",
            str(tmp_path / "cli_a"),
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli_r" / "frozen-selection-manifest.json").exists()


def test_frozen_2023_selection_invariant_to_2024_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from earthcast import neural_experiments as ne

    orig_loader = ne._load_guarded_datasets

    def _corrupted_2024_loader(**kwargs):
        data = orig_loader(**kwargs)
        data["y_reg_eval"] = np.full_like(data["y_reg_eval"], 999.0)
        data["y_cls_eval"] = 1 - data["y_cls_eval"]
        return data

    r1 = tmp_path / "run1"
    run_neural_experiments(
        reports_dir=r1,
        artifacts_dir=tmp_path / "a1",
        quick=True,
        synthetic_only=True,
        skip_pytorch=True,
        seed=42,
        require_canonical_paths=False,
    )

    monkeypatch.setattr(ne, "_load_guarded_datasets", _corrupted_2024_loader)
    r2 = tmp_path / "run2"
    run_neural_experiments(
        reports_dir=r2,
        artifacts_dir=tmp_path / "a2",
        quick=True,
        synthetic_only=True,
        skip_pytorch=True,
        seed=42,
        require_canonical_paths=False,
    )

    m1 = _load_strict_json(r1 / "frozen-selection-manifest.json")
    m2 = _load_strict_json(r2 / "frozen-selection-manifest.json")
    assert m1["selected_regression"] == m2["selected_regression"]
    assert m1["selected_classification"] == m2["selected_classification"]
    assert m1["selected_multitask"] == m2["selected_multitask"]

