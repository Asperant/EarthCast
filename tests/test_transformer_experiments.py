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

from earthcast import transformer_experiments as te
from earthcast.models.mlp import MLPClassifier, MLPRegressor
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

    from earthcast.models.kmeans import KMeans
    from earthcast.models.pca import NumPyPCA
    from earthcast.preprocessing import Standardizer
    from earthcast.regional import temporal as rt_mod
    from earthcast.regional.normalization import RegionalChannelNormalizer

    monkeypatch.setattr(MLPRegressor, "fit", _forbid)
    monkeypatch.setattr(MLPClassifier, "fit", _forbid)
    monkeypatch.setattr(Ridge, "fit", _forbid)
    monkeypatch.setattr(LGBMRegressor, "fit", _forbid)
    monkeypatch.setattr(LGBMClassifier, "fit", _forbid)
    monkeypatch.setattr(torch.optim.AdamW, "step", _forbid)
    monkeypatch.setattr(Standardizer, "fit", _forbid)
    monkeypatch.setattr(NumPyPCA, "fit", _forbid)
    monkeypatch.setattr(KMeans, "fit", _forbid)
    monkeypatch.setattr(RegionalChannelNormalizer, "fit_from_array", _forbid)
    monkeypatch.setattr(rt_mod.SequenceFeatureScaler, "fit_hourly", _forbid)
    monkeypatch.setattr(rt_mod.TrainHourlySpatialPCA, "fit_transform_hourly", _forbid)
    monkeypatch.setattr(rt_mod, "build_regional_temporal_representations", _forbid)
    monkeypatch.setattr(te, "_train_or_resume_torch_candidate", _forbid)
    monkeypatch.setattr(te, "_run_phase_a_verification", _forbid)
    monkeypatch.setattr(te, "_fit_2023_platt_and_isotonic", _forbid)
    monkeypatch.setattr(te, "_fit_2023_operating_points", _forbid)
    monkeypatch.setattr(te, "_select_best_threshold_dev", _forbid)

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

    # Incompatible CLI argument (quick or seed) must fail closed in eval_only
    with pytest.raises(ValueError, match="Incompatible CLI args"):
        run_transformer_experiments(reports_dir=rep_dir, artifacts_dir=art_dir, eval_only=True, quick=False, synthetic_only=True, seed=42)
    with pytest.raises(ValueError, match="Incompatible CLI args"):
        run_transformer_experiments(reports_dir=rep_dir, artifacts_dir=art_dir, eval_only=True, quick=True, synthetic_only=True, seed=99)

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
    with pytest.raises(ValueError, match="Frozen manifest corruption"):
        run_transformer_experiments(reports_dir=rep_a, artifacts_dir=art_a, eval_only=True, quick=True, synthetic_only=True, seed=7)
    # Path escape rejection still fires fail-closed if manifest files were re-signed externally
    from earthcast.benchmark_registry import _sha256_file as _reg_sha256
    man_sha_file = rep_a / "frozen-selection-manifest.sha256"
    orig_man_sha = man_sha_file.read_text(encoding="utf-8")
    dev_prov_file = rep_a / "development-provenance.json"
    orig_dev_prov = dev_prov_file.read_text(encoding="utf-8")
    tamper_sha = _reg_sha256(man_file)
    man_sha_file.write_text(tamper_sha + "\n", encoding="utf-8")
    dp_j = json.loads(orig_dev_prov)
    dp_j["manifest_sha256"] = tamper_sha
    dev_prov_file.write_text(json.dumps(dp_j), encoding="utf-8")
    with pytest.raises(PermissionError, match="escapes permitted artifact directory"):
        run_transformer_experiments(reports_dir=rep_a, artifacts_dir=art_a, eval_only=True, quick=True, synthetic_only=True, seed=7)
    man_file.write_text(orig_man, encoding="utf-8")
    man_sha_file.write_text(orig_man_sha, encoding="utf-8")
    dev_prov_file.write_text(orig_dev_prov, encoding="utf-8")

    # Preprocessing state corruption, calibrator corruption, ref metadata corruption rejected
    for rel_target, pat in (
        ("preprocessing_state.json", "Preprocessing state corruption"),
        ("calibrator_bundle.json", "Calibrator bundle corruption"),
        ("refs/t140_reg_mlp.meta.json", "t140_reg_mlp metadata checksum mismatch"),
        ("refs/custom_np_tr_subset.meta.json", "custom_np_tr_subset metadata checksum mismatch"),
    ):
        tf = art_a / rel_target
        orig_t = tf.read_text(encoding="utf-8")
        tf.write_text(orig_t + " ", encoding="utf-8")
        with pytest.raises(ValueError, match=pat):
            run_transformer_experiments(reports_dir=rep_a, artifacts_dir=art_a, eval_only=True, quick=True, synthetic_only=True, seed=7)
        tf.write_text(orig_t, encoding="utf-8")

    # Infeasible low-FPR constraint must report infeasibility rather than falling back silently
    infeas = te._fit_2023_operating_points(
        y_dev=np.array([0, 0, 1, 1], dtype=np.int64),
        dev_prob=np.array([0.99, 0.99, 0.1, 0.1], dtype=np.float64),
        dev_dates=np.array(["2023-06-01T00:00:00Z", "2023-06-02T00:00:00Z", "2023-06-03T00:00:00Z", "2023-06-04T00:00:00Z"], dtype="datetime64[ns]").astype("O")
        if False else __import__("pandas").DatetimeIndex(["2023-06-01T00:00:00Z", "2023-06-02T00:00:00Z", "2023-06-03T00:00:00Z", "2023-06-04T00:00:00Z"]),
        global_thr_2023=0.5,
        cal_platt_thr_2023=0.5,
        cal_isotonic_thr_2023=0.5,
    )
    assert infeas["dev_low_fpr_2pct"]["feasible"] is False
    assert infeas["dev_low_fpr_2pct"]["threshold"] is None
    assert "no_candidate_below" in str(infeas["dev_low_fpr_2pct"]["infeasible_reason"])


def test_completed_run_index_strict_resume_and_runtime_provenance(tmp_path: Path) -> None:
    from earthcast.benchmark_registry import (
        COMPLETED_RUN_INDEX_FILENAME,
        save_completed_run_entry,
        verify_completed_run_entry,
    )

    art_dir = tmp_path / "artifacts"
    rng = np.random.default_rng(11)
    hourly = rng.normal(0.0, 1.0, size=(200, 11)).astype(np.float32)
    f_names = [f"f{i}" for i in range(11)]
    tr_pos = np.arange(30, 130, dtype=np.int64)
    dv_pos = np.arange(130, 170, dtype=np.int64)
    y_tr = rng.normal(0.0, 1.0, size=len(tr_pos)).astype(np.float64)
    y_dv = rng.normal(0.0, 1.0, size=len(dv_pos)).astype(np.float64)
    spec = te.TransformerCandidateSpec(
        "tiny_tr_test", "TinyTrans", "regression", "Transformer", "transformer", "center_11", 6,
        d_model=16, num_heads=2, num_layers=1, d_ff=32, batch_size=32, max_epochs=2, patience=2, residual_target=False,
    )
    base_meta = {
        "dataset_fingerprint": "syn_fp",
        "normalization_identity": "norm_fp",
        "normalizer_config_fingerprint": "norm_fp",
        "training_scope": "2015-2022_n100",
        "target_fingerprints": {"reg": "t1"},
        "origin_fingerprints": {"tr": "o1"},
        "train_sample_identity": "n100_a",
        "dev_sample_identity": "n40_b",
        "temporal_cache_fingerprint": "cache_fp",
        "git_commit": "commit_a",
        "training_source_sha256": "src_sha_a",
    }
    ckpt_dir = art_dir / spec.candidate_id
    out1 = te._train_or_resume_torch_candidate(
        spec, hourly_arr=hourly, feature_names=f_names, tr_pos=tr_pos, dv_pos=dv_pos,
        y_tr=y_tr, y_dev=y_dv, seed=42, ckpt_dir=ckpt_dir, base_metadata=base_meta, resume=False,
    )
    assert out1["resumed_from_checkpoint"] is False
    assert out1["original_fit_sec"] > 0.0
    assert out1["training_completed"] is True
    assert out1["original_training_source_commit"] == "commit_a"

    # Identical resume identity reuses checkpoint and preserves exact original_fit_sec
    out2 = te._train_or_resume_torch_candidate(
        spec, hourly_arr=hourly, feature_names=f_names, tr_pos=tr_pos, dv_pos=dv_pos,
        y_tr=y_tr, y_dev=y_dv, seed=42, ckpt_dir=ckpt_dir, base_metadata=base_meta, resume=True,
    )
    assert out2["resumed_from_checkpoint"] is True
    assert out2["original_fit_sec"] == pytest.approx(out1["original_fit_sec"])
    assert out2["resume_load_sec"] > 0.0

    # Source commit or dataset change must NOT silently reuse checkpoint under old identity
    changed_meta = {**base_meta, "git_commit": "commit_b", "training_source_sha256": "src_sha_b"}
    out3 = te._train_or_resume_torch_candidate(
        spec, hourly_arr=hourly, feature_names=f_names, tr_pos=tr_pos, dv_pos=dv_pos,
        y_tr=y_tr, y_dev=y_dv, seed=42, ckpt_dir=ckpt_dir, base_metadata=changed_meta, resume=True,
    )
    assert out3["resumed_from_checkpoint"] is False
    assert out3["original_training_source_commit"] == "commit_b"

    # Unrecoverable fit_sec stored cleanly as None (never 0.0) in verified migration entry
    idx_path = art_dir / COMPLETED_RUN_INDEX_FILENAME
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    entry = dict(idx_data["entries"][spec.candidate_id])
    entry["original_fit_sec"] = None
    entry["original_fit_sec_unavailable_reason"] = "historical_log_omitted_per_candidate_fit_sec"
    save_completed_run_entry(idx_path, spec.candidate_id, entry)
    out4 = te._train_or_resume_torch_candidate(
        spec, hourly_arr=hourly, feature_names=f_names, tr_pos=tr_pos, dv_pos=dv_pos,
        y_tr=y_tr, y_dev=y_dv, seed=42, ckpt_dir=ckpt_dir, base_metadata=changed_meta, resume=True,
    )
    assert out4["resumed_from_checkpoint"] is True
    assert out4["original_fit_sec"] is None
    assert out4["fit_sec"] is None
    assert out4["original_fit_sec_unavailable_reason"] == "historical_log_omitted_per_candidate_fit_sec"

    # Verify fail-closed rejection on zero original_fit_sec or source mismatch directly
    bad_entry = dict(entry, original_fit_sec=0.0, original_fit_sec_unavailable_reason=None)
    save_completed_run_entry(idx_path, spec.candidate_id, bad_entry)
    with pytest.raises(ValueError, match="zero/non-positive original_fit_sec"):
        verify_completed_run_entry(idx_path, spec.candidate_id, ckpt_dir, {**entry}, require_source_match=False)


def test_timestamp_bootstrap_empty_stratum_nulls_and_task14_registry() -> None:
    import pandas as pd

    from earthcast.benchmark_registry import load_historical_benchmark_registry
    from earthcast.ensemble_analysis import paired_block_bootstrap

    # 1. Timestamp-aware paired block bootstrap rejects non-contiguous samples & succeeds on contiguous 1h series
    rng = np.random.default_rng(7)
    y = rng.normal(15.0, 2.0, size=200)
    pa = y + rng.normal(0.0, 0.5, size=200)
    pb = y + rng.normal(0.0, 0.8, size=200)
    ts_ok = pd.date_range("2024-01-01T00:00:00Z", periods=200, freq="1h")
    res_ok = paired_block_bootstrap(y, pa, pb, metric="rmse", block_length=24, n_replicates=30, seed=42, timestamps=ts_ok)
    assert res_ok["timestamp_verified"] is True
    assert res_ok["contiguous_block_starts"] == 200 - 24 + 1

    ts_gap = pd.date_range("2024-01-01T00:00:00Z", periods=200, freq="6h")
    with pytest.raises(ValueError, match="non-contiguous"):
        paired_block_bootstrap(y, pa, pb, metric="rmse", block_length=24, n_replicates=10, seed=42, timestamps=ts_gap)

    # 2. Empty / single-class strata report null recall/FPR instead of 0.0
    frozen_ops = {
        "global_f1_thr_2023": 0.5,
        "dev_low_fpr_2pct": {"threshold": 0.6, "feasible": True, "infeasible_reason": None},
        "dev_jja_aware": {"threshold": 0.4, "feasible": True, "infeasible_reason": None},
    }
    eval_dates = pd.date_range("2024-07-01T00:00:00Z", periods=6, freq="1h")
    eval_reg = np.array([1, 1, 1, 2, 2, 2], dtype=np.int64)
    y_all_neg = np.zeros(6, dtype=np.int64)
    probs = np.array([0.1, 0.2, 0.8, 0.2, 0.3, 0.7], dtype=np.float64)
    op_rows = te._apply_frozen_operating_points(
        frozen_operating_points=frozen_ops, eval_dates=eval_dates, eval_regimes=eval_reg, y_eval=y_all_neg, eval_prob=probs
    )
    by_stratum = {r["stratum"]: r for r in op_rows}
    assert by_stratum["All-Year 2024"]["pos"] == 0
    assert by_stratum["All-Year 2024"]["global_recall"] is None
    assert by_stratum["All-Year 2024"]["op_policy_recall"] is None
    assert "no_positive_samples" in str(by_stratum["All-Year 2024"]["unavailable_reason"])

    # 3. Historical registry with include_task14=True parses persisted Task 14 CSV/manifest without duplicates
    reg13 = load_historical_benchmark_registry(include_task13=True, include_task14=False)
    reg14 = load_historical_benchmark_registry(include_task13=True, include_task14=True)
    t14_reg = [r for r in reg14["regression"] if r["original_task"] == "Task 14"]
    t14_cls = [r for r in reg14["classification"] if r["original_task"] == "Task 14"]
    assert len(t14_reg) >= 4 and len(t14_cls) >= 4
    assert len([r for r in reg13["regression"] if r["original_task"] == "Task 14"]) == 0
    assert "reports/modeling/task14/temperature-model-comparison.csv" in reg14["source_report_sha256"]
    assert len({r["model_id"] for r in reg14["regression"]}) == len(reg14["regression"])
    assert len({r["model_id"] for r in reg14["classification"]}) == len(reg14["classification"])
