"""End-to-end verification tests for the Task 08 autodiff pipeline and holdout guards."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest

from earthcast.autodiff_experiments import main, run_autodiff_verification
from earthcast.autodiff_visualization import TASK08_FIGURE_FILES

EXPECTED_REPORT_FILES = (
    "summary.md",
    "experiment-config.json",
    "gradient-check-results.json",
    "pytorch-reference-comparison.json",
    "analytical-vs-autodiff-results.json",
    "regression-training-equivalence.csv",
    "classification-training-equivalence.csv",
    "numerical-stability-results.json",
    "optimizer-integration-results.json",
    "runtime-benchmark.csv",
    "memory-benchmark.csv",
    "supported-operations.json",
)


def _assert_valid_strict_json(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")

    def _reject_bad_const(token: str) -> None:
        raise ValueError(f"Non-standard JSON constant {token!r} in {path}")

    parsed = json.loads(raw, parse_constant=_reject_bad_const)
    assert isinstance(parsed, dict)
    return parsed


def test_autodiff_pipeline_synthetic_quick(tmp_path: Path) -> None:
    reports_dir = tmp_path / "reports"
    artifacts_dir = tmp_path / "artifacts"

    summary = run_autodiff_verification(
        reports_dir=reports_dir,
        artifacts_dir=artifacts_dir,
        quick=True,
        synthetic_only=True,
        seed=42,
        require_canonical_paths=False,
    )

    assert summary["holdout_2025_accessed"] is False
    assert summary["gradcheck_passed"] == summary["gradcheck_total"]
    assert summary["figures_count"] == len(TASK08_FIGURE_FILES) == 17

    for filename in EXPECTED_REPORT_FILES:
        file_path = reports_dir / filename
        assert file_path.exists(), f"Missing report {filename}"
        assert file_path.stat().st_size > 0
        if filename.endswith(".json"):
            _assert_valid_strict_json(file_path)

    for fig_name in TASK08_FIGURE_FILES:
        fig_path = reports_dir / "figures" / fig_name
        assert fig_path.exists(), f"Missing figure {fig_name}"
        assert fig_path.stat().st_size > 1000

    for graph_name in ("scalar", "branched", "linear_regression", "bce"):
        dot_path = reports_dir / "graph-examples" / f"{graph_name}.dot"
        json_path = reports_dir / "graph-examples" / f"{graph_name}.json"
        assert dot_path.exists() and "digraph" in dot_path.read_text(encoding="utf-8")
        assert json_path.exists()
        _assert_valid_strict_json(json_path)

    ana_json = _assert_valid_strict_json(reports_dir / "analytical-vs-autodiff-results.json")
    for row in ana_json["objectives"]:
        assert row["max_abs_diff"] < 1e-12

    reg_df = pd.read_csv(reports_dir / "regression-training-equivalence.csv")
    assert len(reg_df) == 6
    assert float(reg_df["param_max_abs_diff"].max()) < 1e-12

    cls_df = pd.read_csv(reports_dir / "classification-training-equivalence.csv")
    assert set(cls_df["variant"].unique()) == {"unweighted_mb256", "balanced_fullbatch"}
    # Balanced sample_weights normalization (1.0 +/- 2e-16) amplified by Adam's adaptive step stays < 1e-9.
    assert float(cls_df["param_max_abs_diff"].max()) < 1e-9

    rt_df = pd.read_csv(reports_dir / "runtime-benchmark.csv")
    assert not rt_df.empty
    assert (rt_df["median_ms"] > 0.0).all()
    assert all(math.isfinite(float(v)) for v in rt_df["median_ms"])

    mem_df = pd.read_csv(reports_dir / "memory-benchmark.csv")
    assert not mem_df.empty
    assert (mem_df["peak_traced_kb"] > 0.0).all()
    assert bool(mem_df["graph_released_after_del"].all())

    pt_json = _assert_valid_strict_json(reports_dir / "pytorch-reference-comparison.json")
    available_cases = [c for c in pt_json["cases"] if c.get("available")]
    if available_cases:
        assert all(c["passed"] for c in available_cases)


def test_autodiff_pipeline_blocks_2025_holdout_before_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_calls = 0

    def _forbid_read(*_args, **_kwargs):
        nonlocal read_calls
        read_calls += 1
        raise AssertionError("pd.read_parquet must not be called when holdout path is supplied.")

    monkeypatch.setattr(pd, "read_parquet", _forbid_read)

    fake_train = tmp_path / "train_24h.parquet"
    fake_train.write_text("dummy", encoding="utf-8")
    fake_holdout = tmp_path / "test_24h.parquet"
    fake_holdout.write_text("dummy", encoding="utf-8")

    with pytest.raises(ValueError, match="Held-out test dataset|cannot be loaded"):
        run_autodiff_verification(
            reports_dir=tmp_path / "reports",
            artifacts_dir=tmp_path / "artifacts",
            reg_train_path=fake_train,
            reg_val_path=fake_holdout,
            quick=True,
            synthetic_only=False,
            require_canonical_paths=False,
        )

    assert read_calls == 0


def test_autodiff_cli_smoke(tmp_path: Path) -> None:
    rc = main(
        [
            "--quick",
            "--synthetic-only",
            "--reports-dir",
            str(tmp_path / "cli_reports"),
            "--artifacts-dir",
            str(tmp_path / "cli_artifacts"),
        ]
    )
    assert rc == 0
    assert (tmp_path / "cli_reports" / "summary.md").exists()
    assert (tmp_path / "cli_artifacts" / "autodiff_verification_summary.json").exists()
