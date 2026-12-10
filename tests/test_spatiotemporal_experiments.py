"""Tests for EarthCast Task 15 spatiotemporal data pipeline, frozen protocol, and end-to-end execution."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from earthcast import (
    classification_data,
    ensemble_experiments,
    neural_experiments,
    recurrent_experiments,
    spatiotemporal_experiments as st_exp,
    transformer_experiments as tr_exp,
)
from earthcast.benchmark_registry import verify_completed_run_entry
from earthcast.models import (
    MultiTaskSpatiotemporalNet,
    TorchMultiTaskSpatiotemporalNet,
    compute_multitask_gradient_diagnostics,
    fit_frozen_classification_ensemble,
    fit_frozen_regression_ensemble,
)
from earthcast.optimization import AdamW
from earthcast.regional.config import CANONICAL_DYNAMIC_CHANNELS
from earthcast.regional.spatiotemporal import (
    STATIC_FEATURE_NAMES,
    append_static_to_spatiotemporal_batch,
    build_or_load_spatiotemporal_hourly_cache,
    load_spatiotemporal_hourly_cache,
    save_spatiotemporal_hourly_cache,
    slice_spatiotemporal_windows,
)
from earthcast.regional.temporal import TrainHourlySpatialPCA
from earthcast.regional.windows import RegionalChannelNormalizer
from earthcast.spatiotemporal_visualization import TASK15_FIGURE_FILES


def test_causal_spatiotemporal_window_slicing_crop_and_orientation() -> None:
    """Verify exact `(B, T, C, H, W)` shape, zero future leakage, spatial crops, and unchanged static fields."""
    rng = np.random.default_rng(11)
    n_hours = 40
    weather = np.arange(n_hours * 11 * 9 * 9, dtype=np.float32).reshape(n_hours, 11, 9, 9)
    static_scaled = rng.normal(0.0, 1.0, size=(3, 9, 9)).astype(np.float32)

    origins = np.array([15, 25], dtype=np.int64)
    w_t6_c5 = slice_spatiotemporal_windows(weather, origins, lookback_hours=6, crop_size=5, static_scaled=static_scaled)
    assert w_t6_c5.shape == (2, 6, 14, 5, 5)
    assert w_t6_c5.dtype == np.float32
    # Last timestep in sequence MUST match origin hour t exactly; no t+1 appears anywhere
    np.testing.assert_allclose(w_t6_c5[0, -1, :11], weather[15, :, 2:7, 2:7])
    np.testing.assert_allclose(w_t6_c5[0, 0, :11], weather[10, :, 2:7, 2:7])
    np.testing.assert_allclose(w_t6_c5[1, -1, 11:], static_scaled[:, 2:7, 2:7])
    np.testing.assert_allclose(w_t6_c5[1, 0, 11:], static_scaled[:, 2:7, 2:7])

    # Center cell preserved in crop_size=1 and crop_size=3
    w_c1 = slice_spatiotemporal_windows(weather, origins, lookback_hours=6, crop_size=1, static_scaled=None)
    w_c3 = slice_spatiotemporal_windows(weather, origins, lookback_hours=6, crop_size=3, static_scaled=None)
    assert w_c1.shape == (2, 6, 11, 1, 1)
    assert w_c3.shape == (2, 6, 11, 3, 3)
    np.testing.assert_allclose(w_c1[:, :, :, 0, 0], weather[origins[:, None] + np.arange(-5, 1), :, 4, 4])
    np.testing.assert_allclose(w_c3[:, :, :, 1, 1], w_c1[:, :, :, 0, 0])

    # Geographic orientation preserved: north=row 0, south=row 8, west=col 0, east=col 8
    w_full = slice_spatiotemporal_windows(weather, np.array([15], dtype=np.int64), lookback_hours=1, crop_size=9)[0, 0]
    assert float(w_full[0, 0, 4]) < float(w_full[0, 8, 4])
    assert float(w_full[0, 4, 0]) < float(w_full[0, 4, 8])
    appended = append_static_to_spatiotemporal_batch(w_c3, static_scaled, crop_size=3)
    assert appended.shape == (2, 6, 14, 3, 3)

    # Out-of-bounds causal lookback is rejected
    with pytest.raises(ValueError, match="causal bounds"):
        slice_spatiotemporal_windows(weather, np.array([2], dtype=np.int64), lookback_hours=6)


def test_spatiotemporal_cache_corruption_and_eval_only_rejection(tmp_path: Path) -> None:
    """Verify full cache content checksums detect corruption and eval_only refuses missing cache rebuilds."""
    ts = pd.date_range("2020-01-01", periods=16, freq="1h", tz="UTC")
    ts_sha = hashlib.sha256(ts.asi8.tobytes()).hexdigest()
    w = np.ones((16, 11, 9, 9), dtype=np.float32)
    s = np.zeros((3, 9, 9), dtype=np.float32)
    payload = {
        "weather_std": w,
        "static_scaled": s,
        "timestamps": ts,
        "timestamps_sha256": ts_sha,
        "dataset_fingerprint": "ds_fp_1",
        "normalizer_config_fingerprint": "norm_fp_1",
        "static_scaler_fingerprint": "static_fp_1",
        "channel_names": list(CANONICAL_DYNAMIC_CHANNELS),
        "static_channel_names": list(STATIC_FEATURE_NAMES),
        "coordinate_orientation": {"north": "row_0", "south": "row_8", "west": "col_0", "east": "col_8"},
    }
    cache_dir = tmp_path / "st_cache"
    save_spatiotemporal_hourly_cache(cache_dir, payload)
    loaded = load_spatiotemporal_hourly_cache(
        cache_dir,
        expected_dataset_fingerprint="ds_fp_1",
        expected_normalizer_fingerprint="norm_fp_1",
        expected_static_fingerprint="static_fp_1",
        expected_timestamps_sha256=ts_sha,
    )
    assert loaded["weather_std"].shape == (16, 11, 9, 9)

    # Normalizer fingerprint mismatch rejects cache
    with pytest.raises(ValueError, match="normalizer_config_fingerprint mismatch"):
        load_spatiotemporal_hourly_cache(
            cache_dir,
            expected_dataset_fingerprint="ds_fp_1",
            expected_normalizer_fingerprint="different_norm_fp",
            expected_static_fingerprint="static_fp_1",
            expected_timestamps_sha256=ts_sha,
        )

    # Tampering weather_std.npy content MUST be detected via SHA-256
    arr = np.load(cache_dir / "weather_std.npy")
    arr[0, 0, 4, 4] += 1.0
    np.save(cache_dir / "weather_std.npy", arr)
    with pytest.raises(ValueError, match="weather_std.npy checksum mismatch"):
        load_spatiotemporal_hourly_cache(
            cache_dir,
            expected_dataset_fingerprint="ds_fp_1",
            expected_normalizer_fingerprint="norm_fp_1",
            expected_static_fingerprint="static_fp_1",
            expected_timestamps_sha256=ts_sha,
        )

    # Frozen eval_only must refuse rebuilding a missing cache
    with pytest.raises(RuntimeError, match="eval_only"):
        build_or_load_spatiotemporal_hourly_cache(
            zarr_path=tmp_path / "missing.zarr",
            normalizer=RegionalChannelNormalizer(mean_=np.zeros(11), std_=np.ones(11)),
            cache_dir=tmp_path / "missing_cache",
            eval_only=True,
        )


def test_multitask_gradient_diagnostics_and_frozen_ensembles() -> None:
    """Verify multi-task shared gradient norms/cosine similarity and frozen 2023 regression/classification ensembles."""
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 0.5, size=(4, 4, 3, 5, 5)).astype(np.float64)
    y_t = rng.normal(0.0, 1.0, size=(4, 1)).astype(np.float64)
    y_r = np.array([[1.0], [0.0], [1.0], [0.0]], dtype=np.float64)
    c_model = MultiTaskSpatiotemporalNet(in_channels=3, embed_dim=6, hidden_size=6, head_hidden_dim=6, seed=9)
    from earthcast.autodiff import Tensor
    pt_c, pr_c = c_model(Tensor(x, requires_grad=True))
    assert pt_c.shape == (4, 1) and pr_c.shape == (4, 1)

    # PyTorch multi-task gradient diagnostics + single optimization step
    tm = TorchMultiTaskSpatiotemporalNet(in_channels=3, embed_dim=6, hidden_size=6, head_hidden_dim=6, dropout_p=0.0)
    xt = torch.from_numpy(x.astype(np.float32))
    yt_t = torch.from_numpy(y_t.astype(np.float32))
    yr_t = torch.from_numpy(y_r.astype(np.float32))
    diag = compute_multitask_gradient_diagnostics(tm, xt, yt_t, yr_t)
    assert np.isfinite(diag["temp_shared_grad_norm"]) and diag["temp_shared_grad_norm"] > 0.0
    assert np.isfinite(diag["rain_shared_grad_norm"]) and diag["rain_shared_grad_norm"] > 0.0
    assert -1.000001 <= diag["shared_grad_cosine_similarity"] <= 1.000001

    opt = torch.optim.AdamW(tm.parameters(), lr=1e-2)
    t_out, r_out = tm(xt)
    loss0 = torch.nn.functional.mse_loss(t_out, yt_t) + torch.nn.functional.binary_cross_entropy_with_logits(r_out, yr_t)
    loss0.backward()
    opt.step()
    opt.zero_grad()

    # Frozen ensembles on synthetic dev arrays
    y_dev_reg = np.linspace(-2.0, 2.0, 60)
    preds = {"m1": y_dev_reg + 0.05 * np.sin(np.arange(60)), "m2": y_dev_reg + 0.6}
    reg_ens = fit_frozen_regression_ensemble(preds, y_dev_reg)
    assert reg_ens["constrained_weights"]["m1"] > reg_ens["constrained_weights"]["m2"]
    assert pytest.approx(sum(reg_ens["constrained_weights"].values()), abs=1e-6) == 1.0

    y_dev_cls = (np.arange(60) % 4 == 0).astype(np.int64)
    probs = {
        "m1": np.where(y_dev_cls == 1, 0.8, 0.15),
        "m2": np.where(y_dev_cls == 1, 0.55, 0.45),
    }
    cls_ens = fit_frozen_classification_ensemble(probs, y_dev_cls)
    assert cls_ens["constrained_weights"]["m1"] > cls_ens["constrained_weights"]["m2"]
    assert 0.0 <= cls_ens["weighted_prob_thr_2023"] <= 1.0


def test_task15_verify_dev_eval_regen_equivalence_and_tampering(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify full frozen pipeline: verify_only, dev->eval isolation, equivalence, label invariance, corruption, and resume."""
    rep_sep = tmp_path / "rep_sep"
    art_sep = tmp_path / "art_sep"
    rep_comb = tmp_path / "rep_comb"
    art_comb = tmp_path / "art_comb"

    # 1. Verify-only phase
    ver_res = st_exp.run_spatiotemporal_experiments(
        reports_dir=tmp_path / "rep_ver",
        artifacts_dir=tmp_path / "art_ver",
        synthetic_only=True,
        quick=True,
        verify_only=True,
        threads=1,
        seed=42,
    )
    assert ver_res["mode"] == "verify_only"
    assert (tmp_path / "rep_ver" / "pytorch-parity-verification.json").exists()
    assert (tmp_path / "rep_ver" / "synthetic-spatiotemporal-results.json").exists()

    # 2. Development phase only
    dev_res = st_exp.run_spatiotemporal_experiments(
        reports_dir=rep_sep,
        artifacts_dir=art_sep,
        synthetic_only=True,
        quick=True,
        dev_only=True,
        threads=1,
        seed=42,
    )
    assert dev_res["mode"] == "dev_only"
    assert (rep_sep / "frozen-selection-manifest.json").exists()
    assert (rep_sep / "frozen-selection-manifest.sha256").exists()
    assert not (rep_sep / "evaluation-provenance.json").exists()
    manifest_text_before = (rep_sep / "frozen-selection-manifest.json").read_text(encoding="utf-8")

    # 3. Frozen eval-only MUST NOT call any fitting, optimizer step, threshold tuning, calibration, or cache rebuild
    def _forbid(*args, **kwargs):
        raise AssertionError("Fitting/optimization/calibration/threshold selection is forbidden during eval_only!")

    from earthcast.models.kmeans import KMeans
    from earthcast.models.pca import NumPyPCA
    from earthcast.preprocessing import Standardizer
    from earthcast.regional import temporal as rt_mod

    monkeypatch.setattr(st_exp, "_train_or_resume_st_candidate", _forbid)
    monkeypatch.setattr(st_exp, "fit_frozen_regression_ensemble", _forbid)
    monkeypatch.setattr(st_exp, "fit_frozen_classification_ensemble", _forbid)
    monkeypatch.setattr(st_exp, "_fit_2023_platt_and_isotonic", _forbid)
    monkeypatch.setattr(tr_exp, "_fit_2023_operating_points", _forbid)
    monkeypatch.setattr(Standardizer, "fit", _forbid)
    monkeypatch.setattr(NumPyPCA, "fit", _forbid)
    monkeypatch.setattr(KMeans, "fit", _forbid)
    monkeypatch.setattr(rt_mod.SequenceFeatureScaler, "fit_hourly", _forbid)
    monkeypatch.setattr(TrainHourlySpatialPCA, "fit_transform_hourly", _forbid)
    monkeypatch.setattr(rt_mod, "build_regional_temporal_representations", _forbid)
    monkeypatch.setattr(RegionalChannelNormalizer, "fit_from_array", _forbid)
    monkeypatch.setattr(torch.optim.AdamW, "step", _forbid)
    monkeypatch.setattr(AdamW, "step", _forbid)

    eval_res = st_exp.run_spatiotemporal_experiments(
        reports_dir=rep_sep,
        artifacts_dir=art_sep,
        synthetic_only=True,
        quick=True,
        eval_only=True,
        threads=1,
        seed=42,
    )
    assert eval_res["mode"] == "eval_only"
    assert (rep_sep / "frozen-selection-manifest.json").read_text(encoding="utf-8") == manifest_text_before
    assert (rep_sep / "task16-candidate-inventory.json").exists()
    for fig_name in TASK15_FIGURE_FILES:
        assert (rep_sep / "figures" / fig_name).exists()

    # Reject incompatible CLI arguments against frozen manifest
    with pytest.raises(ValueError, match="Incompatible CLI args"):
        st_exp.run_spatiotemporal_experiments(reports_dir=rep_sep, artifacts_dir=art_sep, synthetic_only=True, quick=True, eval_only=True, seed=99)
    with pytest.raises(ValueError, match="Incompatible CLI args"):
        st_exp.run_spatiotemporal_experiments(reports_dir=rep_sep, artifacts_dir=art_sep, synthetic_only=True, quick=False, eval_only=True, seed=42)

    # Corrupt a checkpoint weight artifact -> MUST be rejected in eval_only
    cand_dirs = [p for p in art_sep.iterdir() if p.is_dir() and (p / "model_state.pt").exists()]
    assert cand_dirs
    target_pt = cand_dirs[0] / "model_state.pt"
    orig_bytes = target_pt.read_bytes()
    target_pt.write_bytes(orig_bytes + b"tampered")
    with pytest.raises(Exception):
        st_exp.run_spatiotemporal_experiments(reports_dir=rep_sep, artifacts_dir=art_sep, synthetic_only=True, quick=True, eval_only=True, threads=1, seed=42)
    target_pt.write_bytes(orig_bytes)

    # Corrupt frozen manifest without updating .sha256 -> MUST be rejected
    manifest_p = rep_sep / "frozen-selection-manifest.json"
    orig_manifest = manifest_p.read_text(encoding="utf-8")
    manifest_p.write_text(orig_manifest + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        st_exp.run_spatiotemporal_experiments(reports_dir=rep_sep, artifacts_dir=art_sep, synthetic_only=True, quick=True, eval_only=True, threads=1, seed=42)
    manifest_p.write_text(orig_manifest, encoding="utf-8")

    # Corrupt preprocessing_state.json -> MUST be rejected
    prep_p = art_sep / "preprocessing_state.json"
    orig_prep = prep_p.read_text(encoding="utf-8")
    prep_p.write_text(orig_prep + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        st_exp.run_spatiotemporal_experiments(reports_dir=rep_sep, artifacts_dir=art_sep, synthetic_only=True, quick=True, eval_only=True, threads=1, seed=42)
    prep_p.write_text(orig_prep, encoding="utf-8")

    # Corrupt calibrator_bundle.json -> MUST be rejected
    cal_p = art_sep / "calibrator_bundle.json"
    orig_cal = cal_p.read_text(encoding="utf-8")
    cal_p.write_text(orig_cal + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        st_exp.run_spatiotemporal_experiments(reports_dir=rep_sep, artifacts_dir=art_sep, synthetic_only=True, quick=True, eval_only=True, threads=1, seed=42)
    cal_p.write_text(orig_cal, encoding="utf-8")

    # 4. Regenerate figures cleanly from persisted reports without raw dataset/models
    for p in (rep_sep / "figures").glob("*.png"):
        p.unlink()
    regen_res = st_exp.run_spatiotemporal_experiments(reports_dir=rep_sep, regenerate_figures_from_reports=True)
    assert regen_res["figures_count"] == len(TASK15_FIGURE_FILES)
    for fig_name in TASK15_FIGURE_FILES:
        assert (rep_sep / "figures" / fig_name).exists()

    # 5. Undo monkeypatches and verify combined run matches separated dev + eval metrics identically
    monkeypatch.undo()
    comb_res = st_exp.run_spatiotemporal_experiments(
        reports_dir=rep_comb,
        artifacts_dir=art_comb,
        synthetic_only=True,
        quick=True,
        threads=1,
        seed=42,
    )
    assert comb_res["mode"] == "quick"
    assert comb_res["best_st_reg_id"] == eval_res["best_st_reg_id"]
    assert comb_res["best_st_cls_id"] == eval_res["best_st_cls_id"]
    assert comb_res["manifest"]["candidates"][comb_res["best_st_reg_id"]]["dev_2023_metric"] == pytest.approx(
        eval_res["manifest"]["candidates"][eval_res["best_st_reg_id"]]["dev_2023_metric"], abs=1e-6
    )
    assert comb_res["manifest"]["candidates"][comb_res["best_st_cls_id"]]["dev_2023_metric"] == pytest.approx(
        eval_res["manifest"]["candidates"][eval_res["best_st_cls_id"]]["dev_2023_metric"], abs=1e-6
    )
    assert (rep_comb / "temperature-model-comparison.csv").read_text() == (rep_sep / "temperature-model-comparison.csv").read_text()

    # 6. Eval-label perturbation cannot alter frozen-selection-manifest.json!
    orig_load = st_exp._load_spatiotemporal_datasets

    def _flipped_eval_labels(**kwargs):
        d = orig_load(**kwargs)
        d = dict(d)
        d["y_reg_eval"] = -d["y_reg_eval"] - 50.0
        d["y_cls_eval"] = 1 - d["y_cls_eval"]
        return d

    monkeypatch.setattr(st_exp, "_load_spatiotemporal_datasets", _flipped_eval_labels)
    rep_flip = tmp_path / "rep_flip"
    art_flip = tmp_path / "art_flip"
    st_exp.run_spatiotemporal_experiments(
        reports_dir=rep_flip,
        artifacts_dir=art_flip,
        synthetic_only=True,
        quick=True,
        dev_only=True,
        threads=1,
        seed=42,
    )
    m_sep = json.loads((rep_sep / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    m_flip = json.loads((rep_flip / "frozen-selection-manifest.json").read_text(encoding="utf-8"))
    assert m_sep["best_st_reg_id"] == m_flip["best_st_reg_id"]
    assert m_sep["best_st_cls_id"] == m_flip["best_st_cls_id"]
    assert m_sep["dev_operating_points"] == m_flip["dev_operating_points"]
    monkeypatch.undo()

    # 7. Strict resume via completed-run-index.json reuses completed candidate without refitting
    idx_path = art_comb / "completed-run-index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    assert len(idx_data["entries"]) >= 4
    first_key = next(iter(idx_data["entries"]))
    entry = idx_data["entries"][first_key]
    verified_entry = verify_completed_run_entry(idx_path, first_key, art_comb / str(first_key), entry)
    assert verified_entry["training_completed"] is True

    resumed_dev = st_exp.run_spatiotemporal_experiments(
        reports_dir=rep_comb,
        artifacts_dir=art_comb,
        synthetic_only=True,
        quick=True,
        dev_only=True,
        resume=True,
        threads=1,
        seed=42,
    )
    assert resumed_dev["manifest"]["candidates"][comb_res["best_st_reg_id"]]["resumed_from_checkpoint"] is True
    assert resumed_dev["manifest"]["candidates"][comb_res["best_st_reg_id"]]["dev_2023_metric"] == pytest.approx(
        comb_res["manifest"]["candidates"][comb_res["best_st_reg_id"]]["dev_2023_metric"], abs=1e-6
    )
