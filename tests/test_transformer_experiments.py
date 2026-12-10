"""End-to-end synthetic, eval-only isolation, label-invariance, and corruption tests for Task 14."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import Ridge

from earthcast.models.mlp import MLPClassifier, MLPRegressor
from earthcast import transformer_experiments as te
from earthcast.transformer_experiments import main, run_transformer_experiments
from earthcast.transformer_visualization import TASK14_FIGURE_FILES


def test_synthetic_transformer_end_to_end_dev_eval_only_isolation_and_regen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rep_dir = tmp_path / "reports"
    art_dir = tmp_path / "artifacts"

    # 1. Verify-only first
    v_res = run_transformer_experiments(reports_dir=rep_dir, artifacts_dir=art_dir, verify_only=True, quick=True, seed=42)
    assert v_res["mode"] == "verify_only"
    assert (rep_dir / "softmax-verification.json").exists()
    assert (rep_dir / "memory-benchmark.json").exists()
    assert len(v_res["figures"]) == 14

    # 2. Dev-only phase
    d_res = run_transformer_experiments(reports_dir=rep_dir, artifacts_dir=art_dir, dev_only=True, quick=True, synthetic_only=True, seed=42)
    assert d_res["mode"] == "dev_only"
    man_path = rep_dir / "frozen-selection-manifest.json"
    assert man_path.exists()
    assert (rep_dir / "development-provenance.json").exists()

    # 3. Strict zero-fit eval-only with mocked fit/optimizer functions raising on any accidental training!
    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Training, optimization, or fitting is strictly forbidden during eval_only!")

    monkeypatch.setattr(MLPRegressor, "fit", _forbid)
    monkeypatch.setattr(MLPClassifier, "fit", _forbid)
    monkeypatch.setattr(Ridge, "fit", _forbid)
    monkeypatch.setattr(LGBMRegressor, "fit", _forbid)
    monkeypatch.setattr(LGBMClassifier, "fit", _forbid)
    monkeypatch.setattr(torch.optim.AdamW, "step", _forbid)
    monkeypatch.setattr(te, "_train_or_resume_torch_candidate", _forbid)
    monkeypatch.setattr(te, "_run_phase_a_verification", _forbid)
    monkeypatch.setattr(te, "_fit_2023_platt_and_isotonic", _forbid)

    e_res = run_transformer_experiments(reports_dir=rep_dir, artifacts_dir=art_dir, eval_only=True, quick=True, synthetic_only=True, seed=42)
    assert e_res["mode"] == "eval_only"
    assert e_res["figures_count"] == 37
    for fn in TASK14_FIGURE_FILES:
        assert (rep_dir / "figures" / fn).exists(), f"Missing Task 14 figure {fn}"
    for rp in (
        "temperature-model-comparison.csv",
        "precipitation-model-comparison.csv",
        "matched-architecture-comparison.csv",
        "operating-point-analysis.csv",
        "weather-regime-errors.csv",
        "summer-rain-analysis.csv",
        "paired-bootstrap-comparisons.csv",
        "seed-stability-results.csv",
        "figure-payload.json",
    ):
        assert (rep_dir / rp).exists(), f"Missing report {rp}"

    # Incompatible CLI argument must fail closed in eval_only
    with pytest.raises(ValueError, match="Incompatible CLI args"):
        run_transformer_experiments(reports_dir=rep_dir, artifacts_dir=art_dir, eval_only=True, quick=False, synthetic_only=True, seed=42)

    # 4. Report-driven figure regeneration
    for p in (rep_dir / "figures").glob("*.png"):
        p.unlink()
    rc = main(["--regenerate-figures-from-reports", "--reports-dir", str(rep_dir), "--artifacts-dir", str(art_dir)])
    assert rc == 0
    assert len(list((rep_dir / "figures").glob("*.png"))) == 37


def test_frozen_selection_invariant_to_eval_labels_and_rejects_corruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rep_a, art_a = tmp_path / "rep_a", tmp_path / "art_a"
    rep_b, art_b = tmp_path / "rep_b", tmp_path / "art_b"

    run_transformer_experiments(reports_dir=rep_a, artifacts_dir=art_a, dev_only=True, quick=True, synthetic_only=True, seed=7)

    orig_load = te._load_task13_datasets

    def _flipped_eval_load(**kwargs: Any) -> dict[str, Any]:
        ds = orig_load(**kwargs)
        ds["y_reg_eval"] = ds["y_reg_eval"] + 42.5
        ds["y_cls_eval"] = 1 - ds["y_cls_eval"]
        return ds

    monkeypatch.setattr(te, "_load_task13_datasets", _flipped_eval_load)
    run_transformer_experiments(reports_dir=rep_b, artifacts_dir=art_b, dev_only=True, quick=True, synthetic_only=True, seed=7)
    monkeypatch.undo()

    m_a = json.loads((rep_a / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    m_b = json.loads((rep_b / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    for k in ("best_tr_reg_id", "best_hyb_reg_id", "best_tr_cls_id", "best_hyb_cls_id", "calibrator_bundle"):
        assert m_a[k] == m_b[k]
    for cid in m_a["candidates"]:
        assert m_a["candidates"][cid]["weights_sha256"] == m_b["candidates"][cid]["weights_sha256"]
        assert m_a["candidates"][cid]["metadata_sha256"] == m_b["candidates"][cid]["metadata_sha256"]

    # Test corruption rejection (weights byte edit, metadata edit, path escape)
    sel_cid = m_a["best_tr_reg_id"]
    w_file = art_a / sel_cid / "model_state.pt"
    orig_w = w_file.read_bytes()
    w_file.write_bytes(orig_w + b"corrupt")
    with pytest.raises(ValueError, match="SHA-256|corrupt|mismatch"):
        run_transformer_experiments(reports_dir=rep_a, artifacts_dir=art_a, eval_only=True, quick=True, synthetic_only=True, seed=7)
    w_file.write_bytes(orig_w)

    meta_file = art_a / sel_cid / "metadata.json"
    orig_meta = meta_file.read_text(encoding="utf-8")
    m_json = json.loads(orig_meta)
    m_json["target_definition"] = "tampered_target"
    meta_file.write_text(json.dumps(m_json), encoding="utf-8")
    with pytest.raises(ValueError, match="Metadata corruption|mismatch"):
        run_transformer_experiments(reports_dir=rep_a, artifacts_dir=art_a, eval_only=True, quick=True, synthetic_only=True, seed=7)
    meta_file.write_text(orig_meta, encoding="utf-8")

    man_file = rep_a / "frozen-selection-manifest.json"
    orig_man = man_file.read_text(encoding="utf-8")
    m_a_tamper = json.loads(orig_man)
    m_a_tamper["candidates"][sel_cid]["ckpt_rel"] = "../../outside_escape"
    man_file.write_text(json.dumps(m_a_tamper), encoding="utf-8")
    with pytest.raises(PermissionError, match="escapes permitted artifact directory"):
        run_transformer_experiments(reports_dir=rep_a, artifacts_dir=art_a, eval_only=True, quick=True, synthetic_only=True, seed=7)
    man_file.write_text(orig_man, encoding="utf-8")
