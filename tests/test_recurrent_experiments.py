"""End-to-end pipeline, frozen evaluation, invariance, and corruption rejection tests for Task 13."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from earthcast.recurrent_experiments import main as recurrent_cli_main
from earthcast.recurrent_experiments import run_recurrent_experiments
from earthcast.recurrent_visualization import TASK13_FIGURE_FILES, regenerate_recurrent_figures_from_reports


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
    regen = regenerate_recurrent_figures_from_reports(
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


def test_task13_review_hardening_guards_and_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify eval_only zero-fit guards, temporal cache corruption, strict checkpoint metadata, and registry."""
    import earthcast.recurrent_experiments as re_mod
    from earthcast.benchmark_registry import (
        compute_artifact_checksums,
        load_historical_benchmark_registry,
        load_verified_torch_artifact,
        resolve_permitted_artifact_path,
        save_verified_torch_artifact,
    )
    from earthcast.models.recurrent import TorchRecurrentNet
    from earthcast.regional.config import CANONICAL_DYNAMIC_CHANNELS
    from earthcast.regional.normalization import RegionalChannelNormalizer
    from earthcast.regional.temporal import (
        build_regional_temporal_representations,
        load_temporal_feature_cache,
        save_temporal_feature_cache,
    )

    # 1. Temporal feature cache full-NPZ checksum & normalizer invalidation
    ts = pd.date_range("2022-12-28T00:00:00Z", periods=240, freq="h", tz="UTC")
    rng = np.random.default_rng(11)
    raw = rng.normal(15.0, 2.0, size=(240, 11, 5, 5)).astype(np.float32)
    raw[:, 3] = np.abs(raw[:, 3])
    norm = RegionalChannelNormalizer().fit_from_array(raw, ts, dataset_fingerprint="fp_t14")
    rep = build_regional_temporal_representations(raw, ts, norm, dataset_fingerprint="fp_t14")
    c_dir = tmp_path / "tcache"
    npz_p = save_temporal_feature_cache(c_dir, rep)
    loaded = load_temporal_feature_cache(
        c_dir,
        expected_dataset_fingerprint="fp_t14",
        expected_normalizer_fingerprint=rep["channel_normalizer_fingerprint"],
    )
    assert loaded["npz_sha256"] == json.loads((c_dir / "metadata.json").read_text())["npz_sha256"]

    # Normalizer config change invalidates cache
    with pytest.raises(ValueError, match="normalizer"):
        load_temporal_feature_cache(
            c_dir,
            expected_dataset_fingerprint="fp_t14",
            expected_normalizer_fingerprint="wrong_norm_fp",
        )

    # Tamper a single float inside NPZ without updating metadata
    with np.load(npz_p, allow_pickle=False) as arc:
        mod = {k: np.array(arc[k], copy=True) for k in arc.files}
    mod["center_11"][100, 0] += 0.5
    np.savez(npz_p, **mod)
    with pytest.raises(ValueError, match="NPZ content corrupted"):
        load_temporal_feature_cache(c_dir, expected_dataset_fingerprint="fp_t14")

    # 2. Mandatory checkpoint metadata, path containment & metadata SHA-256 verification
    art_root = tmp_path / "artifacts"
    ckpt = art_root / "cand_a"
    mdl = TorchRecurrentNet(input_size=11, hidden_size=8, out_features=1, cell_type="gru", num_layers=1, aggregation="last_mean")
    w_sha = save_verified_torch_artifact(
        mdl,
        ckpt,
        metadata={
            "dataset_fingerprint": "fp_t14",
            "feature_ordering": list(CANONICAL_DYNAMIC_CHANNELS),
            "target_definition": "target_temperature_24h",
            "target_transformation": {"residual": False},
            "normalization_identity": "norm_v1",
            "training_scope": "2015_2022",
            "model_config": {"f_dim": 11},
            "architecture": "gru_L24_last_mean",
        },
    )
    sums = compute_artifact_checksums(ckpt)
    with pytest.raises(PermissionError, match="escapes"):
        resolve_permitted_artifact_path(tmp_path / "outside" / "cand", permitted_root=art_root)

    # Corrupt metadata file -> detected via metadata SHA-256
    (ckpt / "metadata.json").write_text((ckpt / "metadata.json").read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="Metadata corruption"):
        load_verified_torch_artifact(
            mdl, ckpt, expected_sha256=w_sha, expected_metadata_sha256=sums["metadata_sha256"], permitted_artifacts_root=art_root
        )

    # Strip mandatory feature_ordering field -> fail closed instead of skipping
    meta_dict = json.loads((ckpt / "metadata.json").read_text())
    del meta_dict["feature_ordering"]
    (ckpt / "metadata.json").write_text(json.dumps(meta_dict), encoding="utf-8")
    with pytest.raises(ValueError, match="Mandatory 'feature_ordering' missing"):
        load_verified_torch_artifact(
            mdl,
            ckpt,
            expected_sha256=w_sha,
            expected_feature_ordering=list(CANONICAL_DYNAMIC_CHANNELS),
            permitted_artifacts_root=art_root,
        )

    # 3. Task 13 eval_only must NEVER invoke fit / optimizer / threshold selection / Phase A, AND preserves empty strata
    rep_dir = tmp_path / "pipe_rep"
    art_dir = tmp_path / "pipe_art"
    run_recurrent_experiments(
        reports_dir=rep_dir,
        artifacts_dir=art_dir,
        quick=True,
        synthetic_only=True,
        dev_only=True,
        threads=2,
        seed=42,
    )

    def _forbid(*args, **kwargs):  # type: ignore[no-untyped-def]
        raise AssertionError("Training/fitting/selection helper called during eval_only!")

    monkeypatch.setattr(re_mod, "_run_phase_a_recurrent_verification", _forbid)
    monkeypatch.setattr(re_mod, "_train_torch_sequence_candidate", _forbid)
    monkeypatch.setattr(re_mod, "_fit_2023_platt_and_isotonic", _forbid)
    monkeypatch.setattr(re_mod, "_select_best_threshold_dev", _forbid)
    monkeypatch.setattr(re_mod.LSTMRegressor, "fit", _forbid)
    monkeypatch.setattr(re_mod.MLPRegressor, "fit", _forbid)
    monkeypatch.setattr(re_mod.MLPClassifier, "fit", _forbid)

    # Write minimal persisted Phase A JSONs? dev_only already persisted them!
    ev_out = run_recurrent_experiments(
        reports_dir=rep_dir,
        artifacts_dir=art_dir,
        quick=True,
        synthetic_only=True,
        eval_only=True,
        threads=2,
        seed=42,
    )
    assert ev_out["status"] == "completed"
    # Direct empty/single-class stratum verification (never substitute JJA for empty R2 / R2∩JJA)
    ev_ts_winter = pd.date_range("2024-01-01T00:00:00Z", periods=20, freq="h", tz="UTC")
    reg_emp, sum_emp = re_mod._compute_regime_and_summer_rain_analysis(
        regime_names={0: "R0", 1: "R1", 2: "R2", 3: "R3"},
        regime_labels=np.zeros(20, dtype=np.int64),  # zero R2 samples!
        eval_origins=ev_ts_winter,  # zero JJA months!
        y_reg=np.ones(20),
        y_cls=np.zeros(20, dtype=np.int64),  # single class!
        rec_reg_pred=np.ones(20),
        hyb_reg_pred=np.ones(20),
        rec_cls_prob=np.full(20, 0.2),
        hyb_cls_prob=np.full(20, 0.2),
        rec_cls_thr=0.5,
        hyb_cls_thr=0.5,
    )
    reg_map = {r["regime"]: r for r in reg_emp}
    assert reg_map["R2"]["count"] == 0 and reg_map["R2"]["unavailable_reason"] == "empty_stratum"
    assert reg_map["R0"]["unavailable_reason"] == "single_class" and reg_map["R0"]["rec_ap"] is None
    st_map = {r["stratum"]: r for r in sum_emp}
    assert st_map["All Year 2024"]["unavailable_reason"] == "single_class"
    assert st_map["JJA Summer"]["n"] == 0 and st_map["JJA Summer"]["unavailable_reason"] == "empty_stratum"
    assert st_map["R2 Regime"]["n"] == 0 and st_map["R2 Regime"]["unavailable_reason"] == "empty_stratum"
    assert st_map["R2 ∩ JJA"]["n"] == 0 and st_map["R2 ∩ JJA"]["unavailable_reason"] == "empty_stratum"

    # 4. Task 13 historical benchmark registry support
    if Path("reports/modeling/task13/regression-leaderboard.csv").exists():
        reg = load_historical_benchmark_registry(include_task13=True)
        t13_reg = [r for r in reg["regression"] if r["original_task"] == "Task 13"]
        assert len(t13_reg) >= 3
        assert any(r["dev_selected"] is True for r in t13_reg)

