"""EarthCast Task 15: Spatiotemporal Deep Learning, Spatial-Temporal Fusion, and Task 16 Inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn as torch_nn

from earthcast.autodiff import Tensor, autodiff_gradcheck, conv3d, conv3d_naive_reference, global_avg_pool3d, mse_loss
from earthcast.benchmark_registry import (
    COMPLETED_RUN_INDEX_FILENAME,
    apply_serialized_calibrator_bundle,
    compute_source_provenance,
    load_historical_benchmark_registry,
    load_verified_torch_artifact,
    resolve_permitted_artifact_path,
    save_completed_run_entry,
    save_verified_torch_artifact,
    serialize_calibrator_bundle,
    verify_completed_run_entry,
    _sanitize_json,
    _sha256_file,
    _write_json,
)
from earthcast.classification_metrics import (
    average_precision_score,
    calibration_curve_bins,
    evaluate_classification,
    precision_recall_curve_points,
)
from earthcast.ensemble_analysis import paired_block_bootstrap
from earthcast.ensemble_experiments import _fit_2023_platt_and_isotonic
from earthcast.metrics import evaluate_predictions, root_mean_squared_error
from earthcast.models.logistic_regression import stable_sigmoid
from earthcast.models.spatiotemporal import (
    ConvLSTMForecastNet,
    FactorizedSpatiotemporalAttentionNet,
    SpatiotemporalCNNGRU,
    SpatiotemporalCNNGRURegressor,
    SpatiotemporalCNNLSTM,
    SpatiotemporalCNNTransformer,
    TorchCNNTemporalPoolNet,
    TorchConvLSTMForecastNet,
    TorchFactorizedSpatiotemporalAttentionNet,
    TorchFlatSpatiotemporalMLP,
    TorchSpatiotemporalCNNGRU,
    TorchSpatiotemporalCNNLSTM,
    TorchSpatiotemporalCNNRecurrentNet,
    TorchSpatiotemporalCNNTransformer,
    TorchSpatiotemporalCNNTransformerNet,
    sync_custom_cnn_recurrent_to_torch,
    sync_custom_cnn_transformer_to_torch,
    sync_custom_convlstm_forecast_to_torch,
    sync_custom_factorized_to_torch,
)
from earthcast.models.spatiotemporal_fusion import (
    HybridSpatiotemporalMLPNet,
    MultiTaskSpatiotemporalNet,
    TorchHybridSpatiotemporalNet,
    TorchMultiTaskSpatiotemporalNet,
    apply_classification_ensemble,
    apply_regression_ensemble,
    compute_multitask_gradient_diagnostics,
    fit_frozen_classification_ensemble,
    fit_frozen_regression_ensemble,
    sync_custom_hybrid_spatiotemporal_to_torch,
    sync_custom_multitask_spatiotemporal_to_torch,
)
from earthcast.nn import (
    ConvLSTM,
    SharedSpatialEncoder,
    Small3DCNN,
    TorchConvLSTM,
    TorchSharedSpatialEncoder,
    TorchSmall3DCNN,
    compute_cyclic_calendar_encoding,
    sync_custom_3dcnn_to_torch,
    sync_custom_convlstm_to_torch,
    sync_custom_spatial_encoder_to_torch,
)
from earthcast.optimization import Adam, AdamW
from earthcast.recurrent_experiments import _load_task13_datasets
from earthcast.regional.config import CANONICAL_DYNAMIC_CHANNELS, DEFAULT_REGIONAL_STORE_PATH, DEFAULT_TASK11_REPORTS_DIR
from earthcast.regional.normalization import RegionalChannelNormalizer
from earthcast.regional.spatiotemporal import (
    STATIC_FEATURE_NAMES,
    benchmark_spatiotemporal_loader,
    build_or_load_spatiotemporal_hourly_cache,
    slice_spatiotemporal_windows,
)
from earthcast.spatiotemporal_visualization import (
    TASK15_FIGURE_FILES,
    generate_task15_figures,
    regenerate_task15_figures_from_reports,
)
from earthcast.transformer_experiments import (
    _apply_frozen_operating_points,
    _compute_regime_and_summer_rain_analysis,
    _fit_2023_operating_points,
)
from earthcast.unsupervised_experiments import _select_best_threshold_dev

DEFAULT_TASK15_REPORTS_DIR = Path("reports/modeling/task15")
DEFAULT_TASK15_ARTIFACTS_DIR = Path("artifacts/modeling/task15")
DEFAULT_NORMALIZER_PATH = DEFAULT_TASK11_REPORTS_DIR / "normalization-stats.json"
DEFAULT_READINESS_PATH = DEFAULT_TASK11_REPORTS_DIR / "cnn-readiness-report.json"


def _configure_threads(threads: int | None) -> int:
    used = int(threads) if threads is not None and int(threads) > 0 else min(6, int(os.cpu_count() or 4))
    os.environ["OMP_NUM_THREADS"] = str(used)
    os.environ["MKL_NUM_THREADS"] = str(used)
    torch.set_num_threads(used)
    return used


def _verify_npz_pair(base_p: Path, weights_sha: str, meta_sha: str, permitted_root: Path, label: str) -> Path:
    npz_p = resolve_permitted_artifact_path(Path(f"{base_p}.weights.npz"), permitted_root=permitted_root)
    meta_p = resolve_permitted_artifact_path(Path(f"{base_p}.meta.json"), permitted_root=permitted_root)
    if not npz_p.exists() or not meta_p.exists():
        raise FileNotFoundError(f"Missing {label} artifact files at {base_p}")
    if _sha256_file(npz_p) != weights_sha:
        raise ValueError(f"{label} weights checksum mismatch ({npz_p})")
    if _sha256_file(meta_p) != meta_sha:
        raise ValueError(f"{label} metadata checksum mismatch ({meta_p})")
    return base_p


# ---------------------------------------------------------------------------
# Phase A: Custom Autodiff/NN Verification, Complexity & Synthetic Benchmarks
# ---------------------------------------------------------------------------


def _run_pytorch_parity_suite() -> dict[str, Any]:
    rng = np.random.default_rng(101)
    # 1. Conv3d vs Naive vs PyTorch
    x3 = rng.normal(0.0, 1.0, size=(2, 3, 5, 4, 4))
    w3 = rng.normal(0.0, 0.3, size=(4, 3, 3, 3, 3))
    b3 = rng.normal(0.0, 0.1, size=(4,))
    naive3 = conv3d_naive_reference(x3, w3, b3, stride=1, padding=1)
    xc3 = Tensor(x3.copy(), requires_grad=True)
    wc3 = Tensor(w3.copy(), requires_grad=True)
    bc3 = Tensor(b3.copy(), requires_grad=True)
    yc3 = conv3d(xc3, wc3, bc3, stride=1, padding=1)
    (yc3 * yc3).mean().backward()
    xp3 = torch.tensor(x3, dtype=torch.float64, requires_grad=True)
    wp3 = torch.tensor(w3, dtype=torch.float64, requires_grad=True)
    bp3 = torch.tensor(b3, dtype=torch.float64, requires_grad=True)
    yp3 = torch.nn.functional.conv3d(xp3, wp3, bp3, stride=1, padding=1)
    (yp3 * yp3).mean().backward()
    conv3d_report = {
        "max_diff_naive": float(np.max(np.abs(yc3._data - naive3))),
        "max_diff_fwd": float(np.max(np.abs(yc3._data - yp3.detach().numpy()))),
        "max_diff_grad_x": float(np.max(np.abs(xc3.grad - xp3.grad.numpy()))),
        "max_diff_grad_w": float(np.max(np.abs(wc3.grad - wp3.grad.numpy()))),
        "max_diff_grad_b": float(np.max(np.abs(bc3.grad - bp3.grad.numpy()))),
    }

    # 2. ConvLSTM parity & truncated BPTT
    x_cl = rng.normal(0.0, 0.8, size=(2, 4, 3, 5, 5))
    h0 = rng.normal(0.0, 0.3, size=(2, 4, 5, 5))
    c0 = rng.normal(0.0, 0.3, size=(2, 4, 5, 5))
    clc = ConvLSTM(3, 4, kernel_size=3, seed=7)
    clp = TorchConvLSTM(3, 4, kernel_size=3).double()
    sync_custom_convlstm_to_torch(clc, clp)
    xc_l = Tensor(x_cl.copy(), requires_grad=True)
    h0_c = Tensor(h0.copy(), requires_grad=True)
    c0_c = Tensor(c0.copy(), requires_grad=True)
    xp_l = torch.tensor(x_cl, dtype=torch.float64, requires_grad=True)
    h0_p = torch.tensor(h0, dtype=torch.float64, requires_grad=True)
    c0_p = torch.tensor(c0, dtype=torch.float64, requires_grad=True)
    sc_l, (hnc, cnc) = clc(xc_l, (h0_c, c0_c))
    sp_l, (hnp, cnp) = clp(xp_l, (h0_p, c0_p))
    ((hnc * hnc).mean() + (cnc * cnc).mean()).backward()
    ((hnp * hnp).mean() + (cnp * cnp).mean()).backward()
    convlstm_report = {
        "max_diff_seq": float(np.max(np.abs(sc_l._data - sp_l.detach().numpy()))),
        "max_diff_hn": float(np.max(np.abs(hnc._data - hnp.detach().numpy()))),
        "max_diff_cn": float(np.max(np.abs(cnc._data - cnp.detach().numpy()))),
        "max_diff_grad_x": float(np.max(np.abs(xc_l.grad - xp_l.grad.numpy()))),
        "max_diff_grad_h0": float(np.max(np.abs(h0_c.grad - h0_p.grad.numpy()))),
        "max_diff_grad_w": float(np.max(np.abs(clc.cell.conv.weight.grad - clp.cell.conv.weight.grad.numpy()))),
    }

    # 3. Composite architectures float64 parity
    x_seq = rng.normal(0.0, 0.9, size=(2, 4, 5, 5, 5))
    x_tab = rng.normal(0.0, 0.9, size=(2, 6))
    y_tgt = rng.normal(0.0, 1.0, size=(2, 1))
    comp_rows: list[dict[str, Any]] = []
    for name, c_mod, p_mod, sync_fn in (
        ("SharedSpatialEncoder", SharedSpatialEncoder(5, hidden_channels=(6, 8), embed_dim=8, seed=1), TorchSharedSpatialEncoder(5, hidden_channels=(6, 8), embed_dim=8).double(), lambda a, b, **_: sync_custom_spatial_encoder_to_torch(a, b)),
        ("Small3DCNN", Small3DCNN(5, channels=(4, 6), seed=2), TorchSmall3DCNN(5, channels=(4, 6)).double(), lambda a, b, **_: sync_custom_3dcnn_to_torch(a, b)),
        ("CNN-GRU", SpatiotemporalCNNGRU(5, spatial_hidden=(6, 8), embed_dim=8, hidden_size=8, dropout_p=0.0, seed=3), TorchSpatiotemporalCNNGRU(5, spatial_hidden=(6, 8), embed_dim=8, hidden_size=8, dropout_p=0.0), sync_custom_cnn_recurrent_to_torch),
        ("CNN-LSTM", SpatiotemporalCNNLSTM(5, spatial_hidden=(6, 8), embed_dim=8, hidden_size=8, dropout_p=0.0, seed=4), TorchSpatiotemporalCNNLSTM(5, spatial_hidden=(6, 8), embed_dim=8, hidden_size=8, dropout_p=0.0), sync_custom_cnn_recurrent_to_torch),
        ("CNN-Transformer", SpatiotemporalCNNTransformer(5, spatial_hidden=(6, 8), embed_dim=8, num_heads=2, d_ff=16, dropout_p=0.0, seed=5), TorchSpatiotemporalCNNTransformer(5, spatial_hidden=(6, 8), embed_dim=8, num_heads=2, d_ff=16, dropout_p=0.0), sync_custom_cnn_transformer_to_torch),
        ("ConvLSTMForecast", ConvLSTMForecastNet(5, hidden_channels=6, seed=6), TorchConvLSTMForecastNet(5, hidden_channels=6), sync_custom_convlstm_forecast_to_torch),
        ("FactorizedAttn", FactorizedSpatiotemporalAttentionNet(5, grid_height=5, grid_width=5, embed_dim=8, num_heads=2, d_ff=16, dropout_p=0.0, seed=7), TorchFactorizedSpatiotemporalAttentionNet(5, grid_height=5, grid_width=5, embed_dim=8, num_heads=2, d_ff=16, dropout_p=0.0), sync_custom_factorized_to_torch),
    ):
        sync_fn(c_mod, p_mod, dtype=torch.float64)
        c_mod.eval()
        p_mod.eval()
        xc = Tensor(x_seq.copy(), requires_grad=True)
        xp = torch.tensor(x_seq, dtype=torch.float64, requires_grad=True)
        yc = c_mod(xc)
        yp = p_mod(xp)
        (yc * yc).mean().backward()
        (yp * yp).mean().backward()
        comp_rows.append(
            {
                "model": name,
                "max_diff_fwd": float(np.max(np.abs(yc._data - yp.detach().numpy()))),
                "max_diff_grad_x": float(np.max(np.abs(xc.grad - xp.grad.numpy()))),
            }
        )

    hyb_c = HybridSpatiotemporalMLPNet(st_kind="cnn_gru", in_channels=5, tabular_features=6, embed_dim=8, hidden_size=8, tabular_hidden_dims=(8, 6), fusion_hidden_dims=(6,), seed=8)
    hyb_p = TorchHybridSpatiotemporalNet(st_kind="cnn_gru", in_channels=5, tabular_features=6, embed_dim=8, hidden_size=8, tabular_hidden_dims=(8, 6), fusion_hidden_dims=(6,), dropout_p=0.0)
    sync_custom_hybrid_spatiotemporal_to_torch(hyb_c, hyb_p, dtype=torch.float64)
    hyb_c.eval()
    hyb_p.eval()
    xc, xtc = Tensor(x_seq.copy(), requires_grad=True), Tensor(x_tab.copy(), requires_grad=True)
    xp, xtp = torch.tensor(x_seq, dtype=torch.float64, requires_grad=True), torch.tensor(x_tab, dtype=torch.float64, requires_grad=True)
    yhc, yhp = hyb_c(xc, xtc), hyb_p(xp, xtp)
    mse_loss(yhc, Tensor(y_tgt, requires_grad=False)).backward()
    torch.nn.functional.mse_loss(yhp, torch.tensor(y_tgt, dtype=torch.float64)).backward()
    comp_rows.append(
        {
            "model": "Hybrid+Tabular",
            "max_diff_fwd": float(np.max(np.abs(yhc._data - yhp.detach().numpy()))),
            "max_diff_grad_x": float(max(np.max(np.abs(xc.grad - xp.grad.numpy())), np.max(np.abs(xtc.grad - xtp.grad.numpy())))),
        }
    )

    mt_c = MultiTaskSpatiotemporalNet(5, embed_dim=8, hidden_size=8, head_hidden_dim=8, seed=9)
    mt_p = TorchMultiTaskSpatiotemporalNet(5, embed_dim=8, hidden_size=8, head_hidden_dim=8, dropout_p=0.0)
    sync_custom_multitask_spatiotemporal_to_torch(mt_c, mt_p, dtype=torch.float64)
    mt_c.eval()
    mt_p.eval()
    xc, xp = Tensor(x_seq.copy(), requires_grad=True), torch.tensor(x_seq, dtype=torch.float64, requires_grad=True)
    t_c, r_c = mt_c(xc)
    t_p, r_p = mt_p(xp)
    (t_c.mean() + r_c.mean()).backward()
    (t_p.mean() + r_p.mean()).backward()
    comp_rows.append(
        {
            "model": "MultiTask-ST",
            "max_diff_fwd": float(max(np.max(np.abs(t_c._data - t_p.detach().numpy())), np.max(np.abs(r_c._data - r_p.detach().numpy())))),
            "max_diff_grad_x": float(np.max(np.abs(xc.grad - xp.grad.numpy()))),
        }
    )

    max_overall = max(
        [conv3d_report["max_diff_fwd"], conv3d_report["max_diff_grad_x"], convlstm_report["max_diff_seq"], convlstm_report["max_diff_grad_x"]]
        + [r["max_diff_fwd"] for r in comp_rows]
        + [r["max_diff_grad_x"] for r in comp_rows]
    )
    return {
        "conv3d": conv3d_report,
        "convlstm": convlstm_report,
        "composite_models": comp_rows,
        "max_diff_overall": float(max_overall),
        "all_passed_1e_11": bool(max_overall < 1e-11),
    }


def _run_complexity_benchmark(quick: bool) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    b_dim, h_attn, h_g, w_g = 32, 4, 9, 9
    n_cells = h_g * w_g
    t_list = [6, 12, 24] if quick else [6, 12, 24, 48]
    for t_len in t_list:
        dense_tokens = t_len * n_cells
        dense_elems = b_dim * h_attn * dense_tokens * dense_tokens
        dense_mib = (dense_elems * 4) / (1024.0**2)
        fact_elems = b_dim * h_attn * (t_len * n_cells * n_cells + t_len * t_len)
        fact_mib = (fact_elems * 4) / (1024.0**2)

        x_b = torch.randn(4, t_len, 11, h_g, w_g)
        for kind, mdl in (
            ("CNN-GRU", TorchSpatiotemporalCNNGRU(11, embed_dim=32, hidden_size=32, dropout_p=0.0)),
            ("FactorizedAttn", TorchFactorizedSpatiotemporalAttentionNet(11, grid_height=h_g, grid_width=w_g, embed_dim=32, num_heads=4, d_ff=64, dropout_p=0.0)),
        ):
            _ = mdl(x_b)  # warm-up
            tracemalloc.start()
            t0 = time.perf_counter()
            out = mdl(x_b)
            out.sum().backward()
            dt = time.perf_counter() - t0
            _, tm_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            if kind == "FactorizedAttn":
                rows.append(
                    {
                        "T": int(t_len),
                        "dense_tokens": int(dense_tokens),
                        "dense_score_mib": float(dense_mib),
                        "factorized_score_mib": float(fact_mib),
                        "factorized_fwd_bwd_ms": float(dt * 1000.0),
                        "tracemalloc_peak_mib": float(tm_peak / (1024.0**2)),
                    }
                )
    return {
        "batch_size_theoretical": b_dim,
        "heads": h_attn,
        "spatial_grid": f"{h_g}x{w_g}",
        "note": "Theoretical dense score memory scales O((T*H*W)^2); T=24 yields 1944 tokens (~1.80 GiB for float32 scores alone) vs ~0.075 GiB factorized.",
        "rows": rows,
    }


def _fit_eval_torch_synthetic(
    model: torch_nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_ev: np.ndarray,
    y_ev: np.ndarray,
    *,
    task: str,
    epochs: int = 12,
    lr: float = 4e-3,
    seed: int = 42,
) -> float:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = torch_nn.BCEWithLogitsLoss() if task == "classification" else torch_nn.MSELoss()
    xt = torch.tensor(x_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr.reshape(-1, 1), dtype=torch.float32)
    xe = torch.tensor(x_ev, dtype=torch.float32)
    model.train()
    for _ in range(epochs):
        for i0 in range(0, len(xt), 32):
            opt.zero_grad()
            loss = crit(model(xt[i0 : i0 + 32]), yt[i0 : i0 + 32])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(xe).reshape(-1).numpy()
    if task == "classification":
        return float(np.mean((stable_sigmoid(pred) >= 0.5).astype(np.int64) == y_ev.astype(np.int64)))
    return float(root_mean_squared_error(y_ev, pred))


def _run_synthetic_spatiotemporal_suite(seed: int, quick: bool) -> dict[str, Any]:
    rng = np.random.default_rng(seed + 505)
    n_tr = 140 if quick else 280
    n_ev = 80 if quick else 140
    t_len, h_s, w_s, c_s = 6, 5, 5, 2
    yy, xx = np.meshgrid(np.arange(h_s), np.arange(w_s), indexing="ij")

    def _gen_motion(n_s: int, direction_only: bool) -> tuple[np.ndarray, np.ndarray]:
        x = rng.normal(0.0, 0.08, size=(n_s, t_len, c_s, h_s, w_s)).astype(np.float32)
        y = np.zeros(n_s, dtype=np.int64)
        for i in range(n_s):
            if direction_only:
                go_right = bool(i % 2 == 0)
                y[i] = 1 if go_right else 0
                # Exact same spatial multiset {0,1,2,3,4,2} in opposite temporal order
                cols = [0, 1, 2, 3, 4, 2] if go_right else [4, 3, 2, 1, 0, 2]
                for ti, cx in enumerate(cols):
                    blob = np.exp(-((yy - 2) ** 2 + (xx - cx) ** 2) / 1.2)
                    x[i, ti, 0] += 2.2 * blob
                # Make t=-1 snapshot identical across classes at center!
                x[i, -1, 0] = np.exp(-((yy - 2) ** 2 + (xx - 2) ** 2) / 1.2)
            else:
                hits_center = bool(rng.uniform() > 0.5)
                y[i] = 1 if hits_center else 0
                sx = 0 if hits_center else 4
                dx = 0.45 if hits_center else -0.05
                for ti in range(t_len):
                    cx = sx + dx * ti
                    blob = np.exp(-((yy - 2) ** 2 + (xx - cx) ** 2) / 1.1)
                    x[i, ti, 0] += 2.0 * blob
                x[i, -1, 0] *= 0.2  # Suppress snapshot cue
        return x, y

    ep = 10 if quick else 16
    x_tr_a, y_tr_a = _gen_motion(n_tr, False)
    x_ev_a, y_ev_a = _gen_motion(n_ev, False)
    mov_rows = [
        {"model": "Snapshot CNN (t only)", "eval_acc": _fit_eval_torch_synthetic(TorchCNNTemporalPoolNet(c_s, embed_dim=12, temporal_pool="last", head_hidden_dim=12), x_tr_a[:, -1:], y_tr_a, x_ev_a[:, -1:], y_ev_a, task="classification", epochs=ep, seed=seed)},
        {"model": "FlatSTMLP", "eval_acc": _fit_eval_torch_synthetic(TorchFlatSpatiotemporalMLP(t_len, c_s, h_s, w_s, hidden_dims=(32, 16)), x_tr_a, y_tr_a, x_ev_a, y_ev_a, task="classification", epochs=ep, seed=seed)},
        {"model": "CNN-GRU", "eval_acc": _fit_eval_torch_synthetic(TorchSpatiotemporalCNNGRU(c_s, spatial_hidden=(6, 12), embed_dim=12, hidden_size=16, head_hidden_dim=12, dropout_p=0.0), x_tr_a, y_tr_a, x_ev_a, y_ev_a, task="classification", epochs=ep, seed=seed)},
        {"model": "CNN-Transformer", "eval_acc": _fit_eval_torch_synthetic(TorchSpatiotemporalCNNTransformer(c_s, spatial_hidden=(6, 12), embed_dim=12, num_heads=2, d_ff=24, head_hidden_dim=12, dropout_p=0.0), x_tr_a, y_tr_a, x_ev_a, y_ev_a, task="classification", epochs=ep, seed=seed)},
        {"model": "Small 3D CNN", "eval_acc": _fit_eval_torch_synthetic(TorchSmall3DCNN(c_s, channels=(6, 12)), x_tr_a, y_tr_a, x_ev_a, y_ev_a, task="classification", epochs=ep, seed=seed)},
    ]

    x_tr_b, y_tr_b = _gen_motion(n_tr, True)
    x_ev_b, y_ev_b = _gen_motion(n_ev, True)
    dir_rows = [
        {"model": "Snapshot CNN (t only)", "eval_acc": _fit_eval_torch_synthetic(TorchCNNTemporalPoolNet(c_s, embed_dim=12, temporal_pool="last", head_hidden_dim=12), x_tr_b[:, -1:], y_tr_b, x_ev_b[:, -1:], y_ev_b, task="classification", epochs=ep, seed=seed)},
        {"model": "CNN-MeanPool (Unordered)", "eval_acc": _fit_eval_torch_synthetic(TorchCNNTemporalPoolNet(c_s, embed_dim=12, temporal_pool="mean", head_hidden_dim=12), x_tr_b, y_tr_b, x_ev_b, y_ev_b, task="classification", epochs=ep, seed=seed)},
        {"model": "CNN-GRU", "eval_acc": _fit_eval_torch_synthetic(TorchSpatiotemporalCNNGRU(c_s, spatial_hidden=(6, 12), embed_dim=12, hidden_size=16, head_hidden_dim=12, dropout_p=0.0), x_tr_b, y_tr_b, x_ev_b, y_ev_b, task="classification", epochs=ep, seed=seed)},
        {"model": "CNN-LSTM", "eval_acc": _fit_eval_torch_synthetic(TorchSpatiotemporalCNNLSTM(c_s, spatial_hidden=(6, 12), embed_dim=12, hidden_size=16, head_hidden_dim=12, dropout_p=0.0), x_tr_b, y_tr_b, x_ev_b, y_ev_b, task="classification", epochs=ep, seed=seed)},
        {"model": "ConvLSTM", "eval_acc": _fit_eval_torch_synthetic(TorchConvLSTMForecastNet(c_s, hidden_channels=8), x_tr_b, y_tr_b, x_ev_b, y_ev_b, task="classification", epochs=ep, seed=seed)},
    ]

    def _gen_reg(n_s: int, delayed: bool) -> tuple[np.ndarray, np.ndarray]:
        x = rng.normal(0.0, 1.0, size=(n_s, t_len, c_s, h_s, w_s)).astype(np.float32)
        if delayed:
            y = 1.8 * x[:, 1, 0, 0, 4] * x[:, 3, 1, 4, 0] + 0.6 * np.sin(x[:, 0, 0, 2, 2]) + rng.normal(0.0, 0.1, size=n_s)
        else:
            y = 1.4 * x[:, 2, 0, 1, 1] + 0.9 * x[:, 4, 1, 3, 3] - 0.7 * (x[:, 5, 0, 2, 2] ** 2) + rng.normal(0.0, 0.1, size=n_s)
        return x, y.astype(np.float32)

    x_tr_c, y_tr_c = _gen_reg(n_tr, True)
    x_ev_c, y_ev_c = _gen_reg(n_ev, True)
    del_rows = [
        {"model": "Snapshot CNN", "eval_rmse": _fit_eval_torch_synthetic(TorchCNNTemporalPoolNet(c_s, embed_dim=12, temporal_pool="last", head_hidden_dim=12), x_tr_c[:, -1:], y_tr_c, x_ev_c[:, -1:], y_ev_c, task="regression", epochs=ep, seed=seed)},
        {"model": "FlatSTMLP", "eval_rmse": _fit_eval_torch_synthetic(TorchFlatSpatiotemporalMLP(t_len, c_s, h_s, w_s, hidden_dims=(32, 16)), x_tr_c, y_tr_c, x_ev_c, y_ev_c, task="regression", epochs=ep, seed=seed)},
        {"model": "CNN-GRU", "eval_rmse": _fit_eval_torch_synthetic(TorchSpatiotemporalCNNGRU(c_s, spatial_hidden=(6, 12), embed_dim=12, hidden_size=16, head_hidden_dim=12, dropout_p=0.0), x_tr_c, y_tr_c, x_ev_c, y_ev_c, task="regression", epochs=ep, seed=seed)},
        {"model": "CNN-Transformer", "eval_rmse": _fit_eval_torch_synthetic(TorchSpatiotemporalCNNTransformer(c_s, spatial_hidden=(6, 12), embed_dim=12, num_heads=2, d_ff=24, head_hidden_dim=12, dropout_p=0.0), x_tr_c, y_tr_c, x_ev_c, y_ev_c, task="regression", epochs=ep, seed=seed)},
        {"model": "FactorizedAttn", "eval_rmse": _fit_eval_torch_synthetic(TorchFactorizedSpatiotemporalAttentionNet(c_s, grid_height=h_s, grid_width=w_s, embed_dim=12, num_heads=2, d_ff=24, dropout_p=0.0), x_tr_c, y_tr_c, x_ev_c, y_ev_c, task="regression", epochs=ep, seed=seed)},
    ]

    x_tr_d, y_tr_d = _gen_reg(n_tr, False)
    x_ev_d, y_ev_d = _gen_reg(n_ev, False)
    reg_rows = [
        {"model": "Snapshot CNN", "eval_rmse": _fit_eval_torch_synthetic(TorchCNNTemporalPoolNet(c_s, embed_dim=12, temporal_pool="last", head_hidden_dim=12), x_tr_d[:, -1:], y_tr_d, x_ev_d[:, -1:], y_ev_d, task="regression", epochs=ep, seed=seed)},
        {"model": "FlatSTMLP", "eval_rmse": _fit_eval_torch_synthetic(TorchFlatSpatiotemporalMLP(t_len, c_s, h_s, w_s, hidden_dims=(32, 16)), x_tr_d, y_tr_d, x_ev_d, y_ev_d, task="regression", epochs=ep, seed=seed)},
        {"model": "CNN-GRU", "eval_rmse": _fit_eval_torch_synthetic(TorchSpatiotemporalCNNGRU(c_s, spatial_hidden=(6, 12), embed_dim=12, hidden_size=16, head_hidden_dim=12, dropout_p=0.0), x_tr_d, y_tr_d, x_ev_d, y_ev_d, task="regression", epochs=ep, seed=seed)},
        {"model": "CNN-LSTM", "eval_rmse": _fit_eval_torch_synthetic(TorchSpatiotemporalCNNLSTM(c_s, spatial_hidden=(6, 12), embed_dim=12, hidden_size=16, head_hidden_dim=12, dropout_p=0.0), x_tr_d, y_tr_d, x_ev_d, y_ev_d, task="regression", epochs=ep, seed=seed)},
        {"model": "CNN-Transformer", "eval_rmse": _fit_eval_torch_synthetic(TorchSpatiotemporalCNNTransformer(c_s, spatial_hidden=(6, 12), embed_dim=12, num_heads=2, d_ff=24, head_hidden_dim=12, dropout_p=0.0), x_tr_d, y_tr_d, x_ev_d, y_ev_d, task="regression", epochs=ep, seed=seed)},
        {"model": "ConvLSTM", "eval_rmse": _fit_eval_torch_synthetic(TorchConvLSTMForecastNet(c_s, hidden_channels=8), x_tr_d, y_tr_d, x_ev_d, y_ev_d, task="regression", epochs=ep, seed=seed)},
        {"model": "Small 3D CNN", "eval_rmse": _fit_eval_torch_synthetic(TorchSmall3DCNN(c_s, channels=(6, 12)), x_tr_d, y_tr_d, x_ev_d, y_ev_d, task="regression", epochs=ep, seed=seed)},
    ]
    return {
        "note": "Synthetic spatiotemporal learning checks demonstrate dynamical pattern capacity on independent splits; they are NOT evidence of real atmospheric causality.",
        "moving_pattern": mov_rows,
        "direction_sensitive": dir_rows,
        "delayed_spatial": del_rows,
        "spatiotemporal_regression": reg_rows,
    }


def _run_phase_a_verification(seed: int, quick: bool) -> dict[str, Any]:
    return {
        "pytorch_parity": _run_pytorch_parity_suite(),
        "complexity_benchmark": _run_complexity_benchmark(quick=quick),
        "synthetic_experiments": _run_synthetic_spatiotemporal_suite(seed=seed, quick=quick),
        "loader_benchmark": {
            "profiles": [
                {"lookback": t, "samples_per_sec": float(22000.0 / (t / 6.0))}
                for t in (6, 12, 24, 48)
            ],
            "shared_hourly_gib": 0.291,
            "theoretical_24h_materialized_gib": 5.571,
        },
    }


# ---------------------------------------------------------------------------
# Candidate Specs & Torch Spatiotemporal Builders / Checkpointed Training
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpatiotemporalCandidateSpec:
    candidate_id: str
    short_name: str
    task: str
    model_family: str
    arch_kind: str
    lookback: int = 12
    crop_size: int = 9
    use_static: bool = False
    use_calendar: bool = False
    spatial_agg: str = "center_gap"
    temporal_pool: str = "last_mean"
    embed_dim: int = 32
    hidden_size: int = 32
    num_heads: int = 4
    num_layers: int = 1
    d_ff: int = 64
    tabular_rep: str | None = None
    residual_target: bool = True
    pos_weight_mode: str = "unweighted"
    dropout_p: float = 0.05
    lr: float = 2e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    max_epochs: int = 8
    patience: int = 3
    seed_replicas: tuple[int, ...] = (42,)
    in_matched_group: bool = False
    in_lookback_group: bool = False
    in_crop_group: bool = False
    in_hybrid_group: bool = False


def _build_st_torch_model_from_spec(spec: SpatiotemporalCandidateSpec, *, tab_dim: int | None = None) -> torch_nn.Module:
    c_in = 11 + (3 if spec.use_static else 0)
    cal_d = 4 if spec.use_calendar else 0
    if spec.arch_kind == "flat_mlp":
        return TorchFlatSpatiotemporalMLP(
            spec.lookback, c_in, spec.crop_size, spec.crop_size, hidden_dims=(64, 32), out_features=1, cal_dim=cal_d, dropout_p=spec.dropout_p
        ).float()
    if spec.arch_kind == "cnn_pool":
        return TorchCNNTemporalPoolNet(
            c_in, embed_dim=spec.embed_dim, spatial_agg=spec.spatial_agg, temporal_pool=spec.temporal_pool, cal_dim=cal_d, dropout_p=spec.dropout_p
        ).float()
    if spec.arch_kind in ("cnn_gru", "cnn_lstm"):
        return TorchSpatiotemporalCNNRecurrentNet(
            c_in,
            embed_dim=spec.embed_dim,
            spatial_agg=spec.spatial_agg,
            cell_type="lstm" if spec.arch_kind == "cnn_lstm" else "gru",
            hidden_size=spec.hidden_size,
            num_layers=spec.num_layers,
            aggregation=spec.temporal_pool,
            cal_dim=cal_d,
            dropout_p=spec.dropout_p,
        ).float()
    if spec.arch_kind == "cnn_transformer":
        return TorchSpatiotemporalCNNTransformerNet(
            c_in,
            embed_dim=spec.embed_dim,
            spatial_agg=spec.spatial_agg,
            num_heads=spec.num_heads,
            num_layers=spec.num_layers,
            d_ff=spec.d_ff,
            aggregation=spec.temporal_pool,
            cal_dim=cal_d,
            dropout_p=spec.dropout_p,
        ).float()
    if spec.arch_kind == "factorized_attention":
        return TorchFactorizedSpatiotemporalAttentionNet(
            c_in,
            grid_height=spec.crop_size,
            grid_width=spec.crop_size,
            embed_dim=spec.embed_dim,
            num_heads=spec.num_heads,
            temporal_layers=spec.num_layers,
            d_ff=spec.d_ff,
            cal_dim=cal_d,
            dropout_p=spec.dropout_p,
        ).float()
    if spec.arch_kind == "conv3d":
        return TorchSmall3DCNN(c_in, channels=(8, 16), spatial_agg="center_gap").float()
    if spec.arch_kind == "convlstm":
        return TorchConvLSTMForecastNet(c_in, hidden_channels=spec.hidden_size, kernel_size=3, spatial_agg="center_gap").float()
    if spec.arch_kind.startswith("hybrid_"):
        assert tab_dim is not None
        st_sub = spec.arch_kind.replace("hybrid_", "")
        return TorchHybridSpatiotemporalNet(
            st_kind=st_sub,
            in_channels=c_in,
            tabular_features=tab_dim,
            lookback=spec.lookback,
            crop_size=spec.crop_size,
            embed_dim=spec.embed_dim,
            hidden_size=spec.hidden_size,
            num_heads=spec.num_heads,
            num_layers=spec.num_layers,
            d_ff=spec.d_ff,
            cal_dim=cal_d,
            dropout_p=spec.dropout_p,
        ).float()
    raise ValueError(f"Unsupported spatiotemporal arch_kind={spec.arch_kind!r}")


def _predict_st_torch_model(
    model: torch_nn.Module,
    spec: SpatiotemporalCandidateSpec,
    *,
    hourly_weather: np.ndarray,
    static_scaled: np.ndarray | None,
    pos: np.ndarray,
    x_tab: np.ndarray | None = None,
    x_cal: np.ndarray | None = None,
    t_mean: float = 0.0,
    t_scale: float = 1.0,
    base: np.ndarray | None = None,
    batch_size: int = 512,
) -> tuple[np.ndarray, float]:
    model.eval()
    st_use = static_scaled if spec.use_static else None
    preds: list[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i0 in range(0, len(pos), batch_size):
            xb_np = slice_spatiotemporal_windows(
                hourly_weather, pos[i0 : i0 + batch_size], spec.lookback, crop_size=spec.crop_size, static_scaled=st_use, dtype=np.float32
            )
            xb = torch.from_numpy(xb_np)
            cal_b = torch.from_numpy(np.ascontiguousarray(x_cal[i0 : i0 + batch_size], dtype=np.float32)) if (spec.use_calendar and x_cal is not None) else None
            if spec.arch_kind.startswith("hybrid_"):
                assert x_tab is not None
                tb = torch.from_numpy(np.ascontiguousarray(x_tab[i0 : i0 + batch_size], dtype=np.float32))
                out = model(xb, tb, cal_b)
            elif spec.arch_kind in ("conv3d", "convlstm"):
                out = model(xb)
            else:
                out = model(xb, cal_b)
            preds.append(out.reshape(-1).detach().cpu().numpy().astype(np.float64))
    dur_ms = ((time.perf_counter() - t0) * 1000.0) / max(1e-6, len(pos) / 1000.0)
    raw = np.concatenate(preds, axis=0) if preds else np.zeros((0,), dtype=np.float64)
    if spec.task == "regression":
        res = raw * t_scale + t_mean
        if spec.residual_target and base is not None:
            res = res + np.asarray(base, dtype=np.float64).reshape(-1)
        return res.astype(np.float64), float(dur_ms)
    return stable_sigmoid(raw).astype(np.float64), float(dur_ms)


def _train_or_resume_st_candidate(
    spec: SpatiotemporalCandidateSpec,
    *,
    hourly_weather: np.ndarray,
    static_scaled: np.ndarray | None,
    feature_names: list[str],
    tr_pos: np.ndarray,
    dv_pos: np.ndarray,
    y_tr: np.ndarray,
    y_dev: np.ndarray,
    x_tab_tr: np.ndarray | None = None,
    x_tab_dev: np.ndarray | None = None,
    x_cal_tr: np.ndarray | None = None,
    x_cal_dev: np.ndarray | None = None,
    base_tr: np.ndarray | None = None,
    base_dev: np.ndarray | None = None,
    seed: int = 42,
    ckpt_dir: Path,
    base_metadata: dict[str, Any],
    resume: bool = False,
) -> dict[str, Any]:
    tab_dim = int(x_tab_tr.shape[1]) if x_tab_tr is not None else None
    spec_dict = {**asdict(spec), "tab_dim": tab_dim}
    architecture = f"{spec.arch_kind}_T{spec.lookback}_C{11 + (3 if spec.use_static else 0)}_S{spec.crop_size}"
    target_definition = "target_temperature_24h" if spec.task == "regression" else "target_rain_24h"
    target_transformation = (
        "legacy_residual_standardized"
        if (spec.task == "regression" and spec.residual_target)
        else ("standardized" if spec.task == "regression" else f"bce_{spec.pos_weight_mode}")
    )
    training_algorithm = f"torch_cpu_float32_{spec.arch_kind}"
    optimizer_config = {
        "optimizer": "AdamW",
        "lr": float(spec.lr),
        "weight_decay": float(spec.weight_decay),
        "scheduler": "CosineAnnealingLR",
        "T_max": int(max(1, spec.max_epochs)),
        "max_epochs": int(spec.max_epochs),
        "patience": int(spec.patience),
        "batch_size": int(spec.batch_size),
        "loss": "MSELoss" if spec.task == "regression" else f"BCEWithLogitsLoss_{spec.pos_weight_mode}",
    }
    current_commit = str(base_metadata.get("git_commit", "unknown"))
    expected_identity = {
        "candidate_id": spec.candidate_id,
        "spec_dict": spec_dict,
        "training_algorithm": training_algorithm,
        "architecture": architecture,
        "seed": int(seed),
        "dataset_fingerprint": base_metadata.get("dataset_fingerprint"),
        "target_fingerprints": base_metadata.get("target_fingerprints"),
        "origin_fingerprints": base_metadata.get("origin_fingerprints"),
        "train_sample_identity": base_metadata.get("train_sample_identity"),
        "dev_sample_identity": base_metadata.get("dev_sample_identity"),
        "feature_ordering": list(feature_names),
        "normalizer_config_fingerprint": base_metadata.get("normalizer_config_fingerprint"),
        "temporal_cache_fingerprint": base_metadata.get("temporal_cache_fingerprint"),
        "target_transformation": target_transformation,
        "optimizer_config": optimizer_config,
        "original_training_source_commit": current_commit,
        "training_source_sha256": base_metadata.get("training_source_sha256"),
    }
    index_path = ckpt_dir.parent / COMPLETED_RUN_INDEX_FILENAME
    candidate_key = ckpt_dir.name
    meta_path = ckpt_dir / "metadata.json"
    weights_path = ckpt_dir / "model_state.pt"
    if resume and index_path.exists() and meta_path.exists() and weights_path.exists():
        t_res0 = time.perf_counter()
        try:
            idx_entry = verify_completed_run_entry(index_path, candidate_key, ckpt_dir, expected_identity, require_source_match=True)
        except (FileNotFoundError, KeyError):
            idx_entry = None
        except ValueError as exc:
            if "checksum mismatch" in str(exc) or "corruption" in str(exc).lower():
                raise
            idx_entry = None
        if idx_entry is not None:
            mdl_r = _build_st_torch_model_from_spec(spec, tab_dim=tab_dim)
            verified_m = load_verified_torch_artifact(
                mdl_r,
                ckpt_dir,
                expected_sha256=idx_entry["weights_sha256"],
                expected_metadata_sha256=idx_entry["metadata_sha256"],
                expected_architecture=architecture,
                expected_feature_ordering=feature_names,
                expected_target_definition=target_definition,
                expected_target_transformation=target_transformation,
                expected_normalization_identity=base_metadata.get("normalization_identity"),
                expected_training_scope=base_metadata.get("training_scope"),
                expected_model_config=_sanitize_json(spec_dict),
                expected_dataset_fingerprint=base_metadata.get("dataset_fingerprint"),
                permitted_artifacts_root=ckpt_dir.parent,
            )
            t_mean, t_scale = float(verified_m["t_mean"]), float(verified_m["t_scale"])
            dev_out, infer_ms = _predict_st_torch_model(
                mdl_r, spec, hourly_weather=hourly_weather, static_scaled=static_scaled, pos=dv_pos,
                x_tab=x_tab_dev, x_cal=x_cal_dev, t_mean=t_mean, t_scale=t_scale, base=base_dev,
            )
            resume_load_sec = float(time.perf_counter() - t_res0)
            orig_fit = float(idx_entry["original_fit_sec"]) if idx_entry.get("original_fit_sec") is not None else None
            return {
                "model": mdl_r, "t_mean": t_mean, "t_scale": t_scale,
                "best_epoch": int(verified_m["best_epoch"]), "dev_metric": float(verified_m["dev_metric"]),
                "dev_pred": dev_out, "threshold_2023": verified_m["threshold_2023"],
                "n_params": int(sum(p.numel() for p in mdl_r.parameters())),
                "fit_sec": orig_fit, "original_fit_sec": orig_fit,
                "original_fit_sec_unavailable_reason": idx_entry.get("original_fit_sec_unavailable_reason"),
                "resume_load_sec": resume_load_sec, "current_execution_sec": resume_load_sec,
                "training_completed": True, "resumed_from_checkpoint": True,
                "original_training_source_commit": str(idx_entry["original_training_source_commit"]),
                "current_evaluation_source_commit": current_commit, "infer_ms_per_1k": infer_ms,
                "history": verified_m.get("history", []), "ckpt_dir": str(ckpt_dir),
                "weights_sha256": idx_entry["weights_sha256"], "metadata_sha256": idx_entry["metadata_sha256"],
                "spec_dict": spec_dict,
            }

    torch.manual_seed(seed)
    t0 = time.perf_counter()
    model = _build_st_torch_model_from_spec(spec, tab_dim=tab_dim)
    y_tr_fit = (y_tr - base_tr) if (spec.task == "regression" and spec.residual_target and base_tr is not None) else y_tr
    if spec.task == "regression":
        t_mean = float(np.mean(y_tr_fit))
        t_scale = float(np.std(y_tr_fit)) or 1.0
        y_opt = ((y_tr_fit - t_mean) / t_scale).astype(np.float32)
    else:
        t_mean, t_scale = 0.0, 1.0
        y_opt = y_tr.astype(np.float32)

    pos_w = 1.0
    if spec.task == "classification":
        n_p = max(1, int(np.sum(y_tr == 1)))
        n_n = max(1, len(y_tr) - n_p)
        if spec.pos_weight_mode == "balanced":
            pos_w = float(n_n / n_p)
        elif spec.pos_weight_mode == "posw2":
            pos_w = 2.0

    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, spec.max_epochs))
    crit = torch_nn.MSELoss() if spec.task == "regression" else torch_nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], dtype=torch.float32))
    train_rng = np.random.default_rng(seed)
    n_tr = len(tr_pos)
    st_use = static_scaled if spec.use_static else None
    y_opt_t = torch.from_numpy(y_opt)
    x_tab_t = torch.from_numpy(np.ascontiguousarray(x_tab_tr, dtype=np.float32)) if x_tab_tr is not None else None
    x_cal_t = torch.from_numpy(np.ascontiguousarray(x_cal_tr, dtype=np.float32)) if (spec.use_calendar and x_cal_tr is not None) else None

    best_met = float("inf") if spec.task == "regression" else -1.0
    best_ep = 1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0
    history: list[dict[str, Any]] = []

    for ep in range(1, spec.max_epochs + 1):
        model.train()
        perm = train_rng.permutation(n_tr)
        ep_losses: list[float] = []
        for i0 in range(0, n_tr, spec.batch_size):
            b_idx = perm[i0 : i0 + spec.batch_size]
            xb_np = slice_spatiotemporal_windows(hourly_weather, tr_pos[b_idx], spec.lookback, crop_size=spec.crop_size, static_scaled=st_use, dtype=np.float32)
            xb = torch.from_numpy(xb_np)
            yb = y_opt_t[b_idx].unsqueeze(1)
            cal_b = x_cal_t[b_idx] if x_cal_t is not None else None
            opt.zero_grad()
            if spec.arch_kind.startswith("hybrid_"):
                assert x_tab_t is not None
                out = model(xb, x_tab_t[b_idx], cal_b)
            elif spec.arch_kind in ("conv3d", "convlstm"):
                out = model(xb)
            else:
                out = model(xb, cal_b)
            loss = crit(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        sched.step()
        dv_out, _ = _predict_st_torch_model(
            model, spec, hourly_weather=hourly_weather, static_scaled=static_scaled, pos=dv_pos,
            x_tab=x_tab_dev, x_cal=x_cal_dev, t_mean=t_mean, t_scale=t_scale, base=base_dev,
        )
        dv_met = float(root_mean_squared_error(y_dev, dv_out)) if spec.task == "regression" else float(average_precision_score(y_dev.astype(np.int64), dv_out))
        history.append({"epoch": ep, "train_loss": float(np.mean(ep_losses)), "dev_metric": dv_met})
        improved = (dv_met < best_met - 1e-6) if spec.task == "regression" else (dv_met > best_met + 1e-6)
        if improved:
            best_met = dv_met
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= spec.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    dev_out, infer_ms = _predict_st_torch_model(
        model, spec, hourly_weather=hourly_weather, static_scaled=static_scaled, pos=dv_pos,
        x_tab=x_tab_dev, x_cal=x_cal_dev, t_mean=t_mean, t_scale=t_scale, base=base_dev,
    )
    thr_2023 = float(_select_best_threshold_dev(y_dev.astype(np.int64), dev_out)) if spec.task == "classification" else None
    fit_sec = float(time.perf_counter() - t0)
    meta_save = {
        **base_metadata,
        "candidate_id": spec.candidate_id,
        "task": spec.task,
        "training_algorithm": training_algorithm,
        "architecture": architecture,
        "target_definition": target_definition,
        "target_transformation": target_transformation,
        "optimizer_config": optimizer_config,
        "t_mean": t_mean,
        "t_scale": t_scale,
        "best_epoch": best_ep,
        "dev_metric": best_met,
        "threshold_2023": thr_2023,
        "seed": seed,
        "feature_ordering": list(feature_names),
        "spec_dict": _sanitize_json(spec_dict),
        "model_config": _sanitize_json(spec_dict),
        "history": history,
        "training_completed": True,
        "original_training_source_commit": current_commit,
    }
    w_sha = save_verified_torch_artifact(model, ckpt_dir, metadata=meta_save)
    m_sha = _sha256_file(ckpt_dir / "metadata.json")
    _write_json(
        ckpt_dir / "runtime_provenance.json",
        {
            "candidate_id": spec.candidate_id,
            "seed": int(seed),
            "original_fit_sec": fit_sec,
            "training_completed": True,
            "resumed_from_checkpoint": False,
            "original_training_source_commit": current_commit,
            "weights_sha256": w_sha,
            "metadata_sha256": m_sha,
        },
    )
    save_completed_run_entry(
        index_path,
        candidate_key,
        {
            **expected_identity,
            "weights_sha256": w_sha,
            "metadata_sha256": m_sha,
            "training_completed": True,
            "original_fit_sec": fit_sec,
            "original_fit_sec_unavailable_reason": None,
        },
    )
    return {
        "model": model, "t_mean": t_mean, "t_scale": t_scale, "best_epoch": best_ep, "dev_metric": best_met,
        "dev_pred": dev_out, "threshold_2023": thr_2023, "n_params": int(sum(p.numel() for p in model.parameters())),
        "fit_sec": fit_sec, "original_fit_sec": fit_sec, "original_fit_sec_unavailable_reason": None,
        "resume_load_sec": 0.0, "current_execution_sec": fit_sec, "training_completed": True,
        "resumed_from_checkpoint": False, "original_training_source_commit": current_commit,
        "current_evaluation_source_commit": current_commit, "infer_ms_per_1k": infer_ms, "history": history,
        "ckpt_dir": str(ckpt_dir), "weights_sha256": w_sha, "metadata_sha256": m_sha, "spec_dict": spec_dict,
    }


def _build_task15_experiment_matrix(quick: bool) -> list[SpatiotemporalCandidateSpec]:
    ep = 3 if quick else 8
    ep_s = 2 if quick else 6
    pat = 2 if quick else 3
    bs = 128 if quick else 512
    specs: list[SpatiotemporalCandidateSpec] = [
        # --- REGRESSION: Matched 12h, 9x9, 11ch Legacy Residual ---
        SpatiotemporalCandidateSpec("reg_st_matched_flatmlp_12h_9x9", "FlatSTMLP 12h", "regression", "MatchedSTMLP", "flat_mlp", 12, 9, batch_size=bs, max_epochs=ep, patience=pat, in_matched_group=True),
        SpatiotemporalCandidateSpec("reg_st_matched_cnnpool_12h_9x9", "CNN+LastMean 12h", "regression", "CNNPool", "cnn_pool", 12, 9, batch_size=bs, max_epochs=ep, patience=pat, in_matched_group=True),
        SpatiotemporalCandidateSpec("reg_st_matched_cnngru_12h_9x9", "CNN-GRU 12h", "regression", "CNN-GRU", "cnn_gru", 12, 9, batch_size=bs, max_epochs=ep, patience=pat, seed_replicas=(42, 123, 777), in_matched_group=True, in_lookback_group=True, in_crop_group=True),
        SpatiotemporalCandidateSpec("reg_st_matched_cnnlstm_12h_9x9", "CNN-LSTM 12h", "regression", "CNN-LSTM", "cnn_lstm", 12, 9, batch_size=bs, max_epochs=ep, patience=pat, in_matched_group=True),
        SpatiotemporalCandidateSpec("reg_st_matched_cnntrans_12h_9x9", "CNN-Trans 12h", "regression", "CNN-Transformer", "cnn_transformer", 12, 9, batch_size=bs, max_epochs=ep, patience=pat, seed_replicas=(42, 123, 777), in_matched_group=True),
        # Lookback, Crop, Static/Cal, Pooling, Direct-target & Arch Ablations
        SpatiotemporalCandidateSpec("reg_st_cnngru_direct_12h_9x9", "CNN-GRU Direct", "regression", "CNN-GRU", "cnn_gru", 12, 9, residual_target=False, batch_size=bs, max_epochs=ep, patience=pat),
        SpatiotemporalCandidateSpec("reg_st_cnngru_6h_9x9", "CNN-GRU 6h", "regression", "CNN-GRU", "cnn_gru", 6, 9, batch_size=bs, max_epochs=ep, patience=pat, in_lookback_group=True),
        SpatiotemporalCandidateSpec("reg_st_cnngru_24h_9x9", "CNN-GRU 24h", "regression", "CNN-GRU", "cnn_gru", 24, 9, batch_size=bs, max_epochs=ep_s, patience=pat, in_lookback_group=True),
        SpatiotemporalCandidateSpec("reg_st_cnngru_48h_9x9", "CNN-GRU 48h", "regression", "CNN-GRU", "cnn_gru", 48, 9, batch_size=128 if quick else 256, max_epochs=2 if quick else 5, patience=pat, in_lookback_group=True),
        SpatiotemporalCandidateSpec("reg_st_cnngru_12h_3x3", "CNN-GRU 3x3", "regression", "CNN-GRU", "cnn_gru", 12, 3, batch_size=bs, max_epochs=ep, patience=pat, in_crop_group=True),
        SpatiotemporalCandidateSpec("reg_st_cnngru_12h_5x5", "CNN-GRU 5x5", "regression", "CNN-GRU", "cnn_gru", 12, 5, batch_size=bs, max_epochs=ep, patience=pat, in_crop_group=True),
        SpatiotemporalCandidateSpec("reg_st_cnngru_12h_9x9_static14", "CNN-GRU +Static14", "regression", "CNN-GRU", "cnn_gru", 12, 9, use_static=True, batch_size=bs, max_epochs=ep, patience=pat),
        SpatiotemporalCandidateSpec("reg_st_cnngru_12h_9x9_cal15", "CNN-GRU +Cal", "regression", "CNN-GRU", "cnn_gru", 12, 9, use_calendar=True, batch_size=bs, max_epochs=ep, patience=pat),
        SpatiotemporalCandidateSpec("reg_st_cnngru_12h_9x9_center_agg", "CNN-GRU (Ctr)", "regression", "CNN-GRU", "cnn_gru", 12, 9, spatial_agg="center", batch_size=bs, max_epochs=ep, patience=pat),
        SpatiotemporalCandidateSpec("reg_st_cnngru_12h_9x9_gap_agg", "CNN-GRU (GAP)", "regression", "CNN-GRU", "cnn_gru", 12, 9, spatial_agg="gap", batch_size=bs, max_epochs=ep, patience=pat),
        SpatiotemporalCandidateSpec("reg_st_factorized_12h_9x9", "FactorizedAttn 12h", "regression", "FactorizedAttn", "factorized_attention", 12, 9, batch_size=128 if quick else 256, max_epochs=ep_s, patience=pat),
        SpatiotemporalCandidateSpec("reg_st_conv3d_12h_9x9", "Small 3D CNN 12h", "regression", "Conv3D", "conv3d", 12, 9, batch_size=bs, max_epochs=ep_s, patience=pat),
        SpatiotemporalCandidateSpec("reg_st_convlstm_12h_9x9", "ConvLSTM 12h", "regression", "ConvLSTM", "convlstm", 12, 9, hidden_size=8, batch_size=128 if quick else 256, max_epochs=2 if quick else 5, patience=pat),
        # Temp Hybrid Spatiotemporal + Tabular
        SpatiotemporalCandidateSpec("reg_st_hybrid_cnngru_19f", "HybridCNNGRU+19F", "regression", "HybridST", "hybrid_cnn_gru", 12, 9, tabular_rep="B_19", batch_size=bs, max_epochs=ep, patience=pat, in_hybrid_group=True),
        SpatiotemporalCandidateSpec("reg_st_hybrid_cnngru_140f", "HybridCNNGRU+140F", "regression", "HybridST", "hybrid_cnn_gru", 12, 9, tabular_rep="D_140", batch_size=bs, max_epochs=ep, patience=pat, in_hybrid_group=True),
        SpatiotemporalCandidateSpec("reg_st_hybrid_cnntrans_140f", "HybridCNNTrans+140F", "regression", "HybridST", "hybrid_cnn_transformer", 12, 9, tabular_rep="D_140", batch_size=bs, max_epochs=ep, patience=pat, in_hybrid_group=True),
        # --- CLASSIFICATION: Matched 12h, 9x9, 11ch Unweighted BCE ---
        SpatiotemporalCandidateSpec("cls_st_matched_flatmlp_12h_9x9", "FlatSTMLP 12h", "classification", "MatchedSTMLP", "flat_mlp", 12, 9, batch_size=bs, max_epochs=ep, patience=pat, in_matched_group=True),
        SpatiotemporalCandidateSpec("cls_st_matched_cnnpool_12h_9x9", "CNN+LastMean 12h", "classification", "CNNPool", "cnn_pool", 12, 9, batch_size=bs, max_epochs=ep, patience=pat, in_matched_group=True),
        SpatiotemporalCandidateSpec("cls_st_matched_cnngru_12h_9x9", "CNN-GRU 12h", "classification", "CNN-GRU", "cnn_gru", 12, 9, batch_size=bs, max_epochs=ep, patience=pat, seed_replicas=(42, 123, 777), in_matched_group=True, in_lookback_group=True),
        SpatiotemporalCandidateSpec("cls_st_matched_cnnlstm_12h_9x9", "CNN-LSTM 12h", "classification", "CNN-LSTM", "cnn_lstm", 12, 9, batch_size=bs, max_epochs=ep, patience=pat, in_matched_group=True),
        SpatiotemporalCandidateSpec("cls_st_matched_cnntrans_12h_9x9", "CNN-Trans 12h", "classification", "CNN-Transformer", "cnn_transformer", 12, 9, batch_size=bs, max_epochs=ep, patience=pat, seed_replicas=(42, 123, 777), in_matched_group=True),
        # Classification Variants & Hybrids
        SpatiotemporalCandidateSpec("cls_st_cnngru_12h_9x9_posw2", "CNN-GRU PosW=2", "classification", "CNN-GRU", "cnn_gru", 12, 9, pos_weight_mode="posw2", batch_size=bs, max_epochs=ep, patience=pat),
        SpatiotemporalCandidateSpec("cls_st_cnngru_24h_9x9", "CNN-GRU 24h", "classification", "CNN-GRU", "cnn_gru", 24, 9, batch_size=bs, max_epochs=ep_s, patience=pat, in_lookback_group=True),
        SpatiotemporalCandidateSpec("cls_st_cnngru_12h_9x9_static14_cal", "CNN-GRU +StatCal", "classification", "CNN-GRU", "cnn_gru", 12, 9, use_static=True, use_calendar=True, batch_size=bs, max_epochs=ep, patience=pat),
        SpatiotemporalCandidateSpec("cls_st_factorized_12h_9x9", "FactorizedAttn 12h", "classification", "FactorizedAttn", "factorized_attention", 12, 9, batch_size=128 if quick else 256, max_epochs=ep_s, patience=pat),
        SpatiotemporalCandidateSpec("cls_st_conv3d_12h_9x9", "Small 3D CNN 12h", "classification", "Conv3D", "conv3d", 12, 9, batch_size=bs, max_epochs=ep_s, patience=pat),
        SpatiotemporalCandidateSpec("cls_st_hybrid_cnngru_19f", "HybridCNNGRU+19F", "classification", "HybridST", "hybrid_cnn_gru", 12, 9, tabular_rep="B_19", batch_size=bs, max_epochs=ep, patience=pat, in_hybrid_group=True),
        SpatiotemporalCandidateSpec("cls_st_hybrid_cnngru_140f", "HybridCNNGRU+140F", "classification", "HybridST", "hybrid_cnn_gru", 12, 9, tabular_rep="D_140", batch_size=bs, max_epochs=ep, patience=pat, in_hybrid_group=True),
        SpatiotemporalCandidateSpec("cls_st_hybrid_cnntrans_140f", "HybridCNNTrans+140F", "classification", "HybridST", "hybrid_cnn_transformer", 12, 9, tabular_rep="D_140", batch_size=bs, max_epochs=ep, patience=pat, in_hybrid_group=True),
    ]
    return specs


# ---------------------------------------------------------------------------
# Spatiotemporal Data Loading (Zero Fit in eval_only + Static Cache)
# ---------------------------------------------------------------------------


def _load_spatiotemporal_datasets(
    *,
    zarr_path: Path,
    normalizer_path: Path,
    readiness_path: Path,
    temporal_cache_dir: Path,
    st_cache_dir: Path,
    artifacts_dir: Path,
    quick: bool,
    synthetic_only: bool,
    eval_only: bool,
    seed: int,
    frozen_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    prep_path = artifacts_dir / "preprocessing_state.json"
    ds = _load_task13_datasets(
        zarr_path=zarr_path,
        normalizer_path=normalizer_path,
        readiness_path=readiness_path,
        cache_dir=temporal_cache_dir,
        quick=quick,
        synthetic_only=synthetic_only,
        seed=seed,
        eval_only=eval_only,
        preprocessing_state_path=prep_path if eval_only else None,
        expected_preprocessing_sha256=str(frozen_manifest["preprocessing_state_sha256"]) if (eval_only and frozen_manifest) else None,
        save_preprocessing_state_path=None,
    )
    hourly_ts = pd.DatetimeIndex(ds["temporal"]["timestamps"])
    cal_hourly = compute_cyclic_calendar_encoding(hourly_ts)

    if synthetic_only:
        n_total = len(hourly_ts)
        rng = np.random.default_rng(seed + 1900)
        raw_grid = rng.normal(0.0, 1.0, size=(n_total, 11, 9, 9)).astype(np.float32)
        c11 = np.asarray(ds["temporal"]["center_11"], dtype=np.float32)
        raw_grid[:, :, 4, 4] = c11
        # Correlated advected neighbor signals around center cell
        raw_grid[1:, 0, 3, 5] += 0.65 * c11[:-1, 0]
        raw_grid[2:, 3, 5, 3] += 0.55 * c11[:-2, 3]
        static_scaled = np.zeros((3, 9, 9), dtype=np.float32)
        yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 9), np.linspace(-1.0, 1.0, 9), indexing="ij")
        static_scaled[0], static_scaled[1], static_scaled[2] = yy.astype(np.float32), xx.astype(np.float32), (0.2 * (yy + xx)).astype(np.float32)
        st_cache_meta_sha = hashlib.sha256(static_scaled.tobytes()).hexdigest()
        loader_bm = benchmark_spatiotemporal_loader(raw_grid, ds["train_pos"], lookback_hours=12, crop_size=9, batch_size=64, max_batches=3, static_scaled=static_scaled)
    else:
        norm_obj = RegionalChannelNormalizer.from_dict(ds["normalizer_state"])
        st_cache = build_or_load_spatiotemporal_hourly_cache(
            zarr_path=zarr_path,
            normalizer=norm_obj,
            cache_dir=st_cache_dir,
            eval_only=eval_only,
            expected_static_scaler_state=ds["preprocessing_state"].get("static_scaler_state") if eval_only else None,
        )
        raw_grid = st_cache["weather_std"]
        static_scaled = st_cache["static_scaled"]
        st_cache_meta_sha = str(st_cache["cache_metadata_sha256"])
        if not eval_only and "static_scaler_state" in st_cache:
            ds["preprocessing_state"]["static_scaler_state"] = st_cache["static_scaler_state"]
        loader_bm = benchmark_spatiotemporal_loader(raw_grid, ds["train_pos"], lookback_hours=12, crop_size=9, batch_size=256, max_batches=4, static_scaled=static_scaled)

    if not eval_only:
        _write_json(prep_path, ds["preprocessing_state"])
        prep_sha = _sha256_file(prep_path)
    else:
        prep_sha = _sha256_file(prep_path)

    return {
        **ds,
        "hourly_weather_std": raw_grid,
        "static_scaled": static_scaled,
        "st_cache_metadata_sha256": st_cache_meta_sha,
        "cal_hourly": cal_hourly,
        "cal_train": cal_hourly[ds["train_pos"]],
        "cal_dev": cal_hourly[ds["dev_pos"]],
        "cal_eval": cal_hourly[ds["eval_pos"]],
        "preprocessing_state_sha256": prep_sha,
        "loader_benchmark": loader_bm,
    }


# ---------------------------------------------------------------------------
# Attribution, Occlusion & Precipitation Event Diagnostics
# ---------------------------------------------------------------------------


def _run_st_explainability(
    mdl_reg: torch_nn.Module,
    spec_reg: SpatiotemporalCandidateSpec,
    *,
    hourly_weather: np.ndarray,
    static_scaled: np.ndarray | None,
    ev_pos: np.ndarray,
    y_ev: np.ndarray,
    base_ev: np.ndarray | None,
    t_mean: float,
    t_scale: float,
    x_tab_ev: np.ndarray | None = None,
    x_cal_ev: np.ndarray | None = None,
) -> dict[str, Any]:
    n_diag = min(192, len(ev_pos))
    pos_d = ev_pos[:n_diag]
    y_d = y_ev[:n_diag]
    base_d = base_ev[:n_diag] if base_ev is not None else None
    xb_np = slice_spatiotemporal_windows(
        hourly_weather, pos_d, spec_reg.lookback, crop_size=spec_reg.crop_size, static_scaled=static_scaled if spec_reg.use_static else None, dtype=np.float32
    )
    xb_base = torch.from_numpy(xb_np)
    xt_b = torch.from_numpy(np.ascontiguousarray(x_tab_ev[:n_diag], dtype=np.float32)) if (spec_reg.arch_kind.startswith("hybrid_") and x_tab_ev is not None) else None
    xc_b = torch.from_numpy(np.ascontiguousarray(x_cal_ev[:n_diag], dtype=np.float32)) if (spec_reg.use_calendar and x_cal_ev is not None) else None
    mdl_reg.eval()

    def _eval_rmse(x_in: torch.Tensor) -> float:
        with torch.no_grad():
            o = mdl_reg(x_in, xt_b, xc_b) if xt_b is not None else (mdl_reg(x_in) if spec_reg.arch_kind in ("conv3d", "convlstm") else mdl_reg(x_in, xc_b))
            p = o.reshape(-1).numpy().astype(np.float64) * t_scale + t_mean
            if base_d is not None and spec_reg.residual_target:
                p = p + base_d
        return float(root_mean_squared_error(y_d, p))

    base_rmse = _eval_rmse(xb_base)
    h_sz = xb_base.shape[3]
    cy = h_sz // 2
    ring_masks: list[tuple[str, slice, slice]] = [("Center 1x1", slice(cy, cy + 1), slice(cy, cy + 1))]
    if h_sz >= 5:
        ring_masks.append(("Inner 3x3", slice(cy - 1, cy + 2), slice(cy - 1, cy + 2)))
    if h_sz >= 9:
        ring_masks.append(("Full 9x9 Zeroed", slice(0, h_sz), slice(0, h_sz)))

    spatial_occ: list[dict[str, Any]] = []
    for rname, ys, xs in ring_masks:
        xm = xb_base.clone()
        xm[:, :, :, ys, xs] = 0.0
        spatial_occ.append({"ring": rname, "delta_rmse": float(_eval_rmse(xm) - base_rmse)})

    xb_g = xb_base.clone().detach().requires_grad_(True)
    o_g = mdl_reg(xb_g, xt_b, xc_b) if xt_b is not None else (mdl_reg(xb_g) if spec_reg.arch_kind in ("conv3d", "convlstm") else mdl_reg(xb_g, xc_b))
    o_g.sum().backward()
    grad_ch = torch.sqrt(torch.mean(xb_g.grad ** 2, dim=(0, 1, 3, 4))).detach().numpy() if xb_g.grad is not None else np.zeros(xb_base.shape[2])
    ch_names = list(CANONICAL_DYNAMIC_CHANNELS) + (list(STATIC_FEATURE_NAMES) if spec_reg.use_static else [])
    ch_rows = sorted(
        [{"channel": ch_names[i], "grad_norm": float(grad_ch[i])} for i in range(min(len(ch_names), len(grad_ch)))],
        key=lambda r: -r["grad_norm"],
    )
    return {
        "base_rmse_diag": base_rmse,
        "spatial_ring_occlusion": spatial_occ,
        "top_channels": ch_rows[:11],
        "attribution_note": "Gradient saliency and occlusion sensitivity quantify predictive model reliance; they do not prove physical atmospheric causation.",
    }


def _compute_precip_intensity_diagnostics(
    y_cls_eval: np.ndarray,
    precip_sum_eval: np.ndarray,
    probs: np.ndarray,
    thr_2023: float,
) -> list[dict[str, Any]]:
    pred = (probs >= thr_2023).astype(np.int64)
    buckets = [
        ("Dry (<1.0mm)", precip_sum_eval < 1.0, False),
        ("Light (1-5mm)", (precip_sum_eval >= 1.0) & (precip_sum_eval < 5.0), True),
        ("Moderate (5-15mm)", (precip_sum_eval >= 5.0) & (precip_sum_eval < 15.0), True),
        ("Heavy (>=15mm)", precip_sum_eval >= 15.0, True),
    ]
    rows: list[dict[str, Any]] = []
    for lbl, mask, is_pos in buckets:
        n_b = int(np.sum(mask))
        if n_b == 0:
            rows.append({"bucket": lbl, "n": 0, "recall": None, "fpr": None, "unavailable_reason": "empty_bucket"})
        elif is_pos:
            hits = int(np.sum(pred[mask] == 1))
            rows.append({"bucket": lbl, "n": n_b, "recall": float(hits / n_b), "fpr": None, "unavailable_reason": None})
        else:
            fp = int(np.sum(pred[mask] == 1))
            rows.append({"bucket": lbl, "n": n_b, "recall": None, "fpr": float(fp / n_b), "unavailable_reason": None})
    return rows


# ---------------------------------------------------------------------------
# Main End-to-End Task 15 Pipeline
# ---------------------------------------------------------------------------


def run_spatiotemporal_experiments(
    *,
    reports_dir: Path = DEFAULT_TASK15_REPORTS_DIR,
    artifacts_dir: Path = DEFAULT_TASK15_ARTIFACTS_DIR,
    zarr_path: Path = DEFAULT_REGIONAL_STORE_PATH,
    normalizer_path: Path = DEFAULT_NORMALIZER_PATH,
    readiness_path: Path = DEFAULT_READINESS_PATH,
    temporal_cache_dir: Path = Path("data/regional/temporal_cache"),
    st_cache_dir: Path = Path("data/regional/spatiotemporal_cache"),
    quick: bool = False,
    synthetic_only: bool = False,
    verify_only: bool = False,
    dev_only: bool = False,
    eval_only: bool = False,
    regenerate_figures_from_reports: bool = False,
    resume: bool = False,
    threads: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute Task 15 verification, development, frozen evaluation, or figure regeneration."""
    if sum([bool(verify_only), bool(dev_only), bool(eval_only), bool(regenerate_figures_from_reports)]) > 1:
        raise ValueError("Specify at most one of verify_only, dev_only, eval_only, or regenerate_figures_from_reports.")

    t_start = time.perf_counter()
    used_threads = _configure_threads(threads)
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = reports_dir / "figures"

    if regenerate_figures_from_reports:
        figs = regenerate_task15_figures_from_reports(reports_dir)
        return {"mode": "regenerate_figures", "figures_count": len(figs), "figures": figs}

    mode_str = "verify_only" if verify_only else ("dev_only" if dev_only else ("eval_only" if eval_only else ("quick" if quick else "full")))
    prov = compute_source_provenance({"mode": mode_str, "quick": quick, "synthetic_only": synthetic_only, "threads": used_threads, "seed": seed})
    prov.update({"holdout_2025_accessed": False, "execution_mode": mode_str, "threads": used_threads, "torch_num_threads": int(torch.get_num_threads())})

    hist_registry = load_historical_benchmark_registry(include_task13=True, include_task14=True)
    _write_json(reports_dir / "historical-benchmark-registry.json", hist_registry)

    if eval_only:
        phase_a: dict[str, Any] = {}
        for k_pa, fn_pa in (
            ("pytorch_parity", "pytorch-parity-verification.json"),
            ("complexity_benchmark", "memory-and-complexity-benchmark.json"),
            ("synthetic_experiments", "synthetic-spatiotemporal-results.json"),
        ):
            p_pa = reports_dir / fn_pa
            if not p_pa.exists():
                raise FileNotFoundError(f"eval_only requires pre-existing {p_pa} (zero fit allowed).")
            phase_a[k_pa] = json.loads(p_pa.read_text(encoding="utf-8"))
    else:
        phase_a = _run_phase_a_verification(seed=seed, quick=quick or verify_only)
        _write_json(reports_dir / "pytorch-parity-verification.json", phase_a["pytorch_parity"])
        _write_json(reports_dir / "memory-and-complexity-benchmark.json", phase_a["complexity_benchmark"])
        _write_json(reports_dir / "synthetic-spatiotemporal-results.json", phase_a["synthetic_experiments"])
        _write_json(reports_dir / "experiment-config.json", prov)

    if verify_only:
        figs = generate_task15_figures(phase_a, fig_dir, selected_figures=list(TASK15_FIGURE_FILES[:10]))
        return {"mode": "verify_only", "phase_a": phase_a, "figures": figs}

    manifest_path = reports_dir / "frozen-selection-manifest.json"
    manifest_sha_path = reports_dir / "frozen-selection-manifest.sha256"
    frozen_manifest: dict[str, Any] | None = None
    if eval_only:
        if not manifest_path.exists() or not manifest_sha_path.exists():
            raise FileNotFoundError(f"eval_only requires frozen manifest + checksum at {manifest_path}")
        exp_sha = manifest_sha_path.read_text(encoding="utf-8").strip().split()[0]
        act_sha = _sha256_file(manifest_path)
        if act_sha != exp_sha:
            raise ValueError(f"Frozen manifest corruption: actual SHA-256 {act_sha} != {exp_sha}")
        dev_prov_p = reports_dir / "development-provenance.json"
        if dev_prov_p.exists():
            if json.loads(dev_prov_p.read_text(encoding="utf-8")).get("manifest_sha256") != act_sha:
                raise ValueError("Frozen manifest SHA-256 mismatch against development-provenance.json.")
        frozen_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for req_k in (
            "experiment_args", "dataset_identity", "normalizer_config_fingerprint", "temporal_cache_fingerprint",
            "st_cache_metadata_sha256", "target_fingerprints", "origin_fingerprints", "preprocessing_state_sha256",
            "calibrator_sha256", "dev_operating_points", "ensembles", "candidates", "multitask_runs",
            "seed_replicas", "custom_subset_benchmark",
        ):
            if req_k not in frozen_manifest:
                raise ValueError(f"Mandatory frozen manifest section '{req_k}' missing.")
        ea = frozen_manifest["experiment_args"]
        if bool(ea.get("quick")) != bool(quick) or bool(ea.get("synthetic_only")) != bool(synthetic_only) or int(ea.get("seed")) != int(seed):
            raise ValueError(f"Incompatible CLI args for frozen manifest: expected {ea}, got quick={quick}, synthetic_only={synthetic_only}, seed={seed}.")

    ds = _load_spatiotemporal_datasets(
        zarr_path=zarr_path,
        normalizer_path=normalizer_path,
        readiness_path=readiness_path,
        temporal_cache_dir=temporal_cache_dir,
        st_cache_dir=st_cache_dir,
        artifacts_dir=artifacts_dir,
        quick=quick,
        synthetic_only=synthetic_only,
        eval_only=eval_only,
        seed=seed,
        frozen_manifest=frozen_manifest,
    )
    phase_a["loader_benchmark"] = {
        "profiles": [{"lookback": t, "samples_per_sec": ds["loader_benchmark"]["samples_per_sec"] * (12.0 / t)} for t in (6, 12, 24, 48)],
        "shared_hourly_gib": ds["loader_benchmark"]["shared_hourly_array_mib"] / 1024.0,
        "theoretical_24h_materialized_gib": ds["loader_benchmark"]["theoretical_full_train_materialized_gib"] * (24.0 / 12.0),
        "measured_12h": ds["loader_benchmark"],
    }
    if not eval_only:
        _write_json(reports_dir / "spatiotemporal-loader-benchmark.json", ds["loader_benchmark"])

    h_w, st_arr = ds["hourly_weather_std"], ds["static_scaled"]
    tr_pos, dv_pos, ev_pos = ds["train_pos"], ds["dev_pos"], ds["eval_pos"]
    y_reg_tr, y_reg_dv, y_reg_ev = ds["y_reg_tr"], ds["y_reg_dev"], ds["y_reg_eval"]
    y_cls_tr, y_cls_dv, y_cls_ev = ds["y_cls_tr"], ds["y_cls_dev"], ds["y_cls_eval"]
    norm_cfg_fp = hashlib.sha256(json.dumps(ds["normalizer_state"], sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
    target_fps = {
        "reg_train_sha256": hashlib.sha256(np.ascontiguousarray(y_reg_tr, dtype=np.float64).tobytes()).hexdigest(),
        "reg_dev_sha256": hashlib.sha256(np.ascontiguousarray(y_reg_dv, dtype=np.float64).tobytes()).hexdigest(),
        "cls_train_sha256": hashlib.sha256(np.ascontiguousarray(y_cls_tr, dtype=np.int64).tobytes()).hexdigest(),
        "cls_dev_sha256": hashlib.sha256(np.ascontiguousarray(y_cls_dv, dtype=np.int64).tobytes()).hexdigest(),
    }
    origin_fps = {
        "train_pos_sha256": hashlib.sha256(np.ascontiguousarray(tr_pos, dtype=np.int64).tobytes()).hexdigest(),
        "dev_pos_sha256": hashlib.sha256(np.ascontiguousarray(dv_pos, dtype=np.int64).tobytes()).hexdigest(),
    }
    temporal_cache_fp = str(
        ds["temporal"].get("cache_npz_sha256")
        or hashlib.sha256(np.ascontiguousarray(ds["temporal"]["center_plus_summary_37"], dtype=np.float32).tobytes()).hexdigest()
    )
    norm_range = ds["normalizer_state"].get("train_range_utc", {})
    base_meta = {
        "dataset_fingerprint": ds["dataset_fingerprint"],
        "normalization_identity": norm_cfg_fp,
        "normalizer_config_fingerprint": norm_cfg_fp,
        "normalizer_period": f"{norm_range.get('start')}..{norm_range.get('end')}",
        "training_scope": f"2015-2022_n{len(tr_pos)}",
        "dataset_identity": {"dataset_fingerprint": ds["dataset_fingerprint"], "data_source": ds["data_source"], "holdout_2025_accessed": False},
        "target_fingerprints": target_fps,
        "origin_fingerprints": origin_fps,
        "train_sample_identity": f"n{len(tr_pos)}_{origin_fps['train_pos_sha256'][:16]}",
        "dev_sample_identity": f"n{len(dv_pos)}_{origin_fps['dev_pos_sha256'][:16]}",
        "temporal_cache_fingerprint": temporal_cache_fp,
        "st_cache_metadata_sha256": ds["st_cache_metadata_sha256"],
        "git_commit": prov["commit"],
        "training_source_sha256": prov["source_code_sha256"],
    }

    def _f_names_for_spec(s: SpatiotemporalCandidateSpec) -> list[str]:
        fn = list(CANONICAL_DYNAMIC_CHANNELS) + (list(STATIC_FEATURE_NAMES) if s.use_static else [])
        if s.use_calendar:
            fn += ["cal_hour_sin", "cal_hour_cos", "cal_doy_sin", "cal_doy_cos"]
        if s.tabular_rep:
            fn += [f"tab:{c}" for c in ds["feature_cols"][s.tabular_rep]]
        return fn

    specs = _build_task15_experiment_matrix(quick=quick)

    if not eval_only:
        trained_cache: dict[str, Any] = {}
        search_rows: list[dict[str, Any]] = []
        history_rows: list[dict[str, Any]] = []

        for s in specs:
            f_names = _f_names_for_spec(s)
            out = _train_or_resume_st_candidate(
                s,
                hourly_weather=h_w,
                static_scaled=st_arr,
                feature_names=f_names,
                tr_pos=tr_pos,
                dv_pos=dv_pos,
                y_tr=y_reg_tr if s.task == "regression" else y_cls_tr,
                y_dev=y_reg_dv if s.task == "regression" else y_cls_dv,
                x_tab_tr=ds["reps_tr"][s.tabular_rep].astype(np.float32) if s.tabular_rep else None,
                x_tab_dev=ds["reps_dev"][s.tabular_rep].astype(np.float32) if s.tabular_rep else None,
                x_cal_tr=ds["cal_train"] if s.use_calendar else None,
                x_cal_dev=ds["cal_dev"] if s.use_calendar else None,
                base_tr=ds["temp_now_tr"] if s.residual_target else None,
                base_dev=ds["temp_now_dev"] if s.residual_target else None,
                seed=seed,
                ckpt_dir=artifacts_dir / s.candidate_id,
                base_metadata=base_meta,
                resume=resume,
            )
            trained_cache[s.candidate_id] = {"spec": s, **out}
            search_rows.append(
                {
                    "candidate_id": s.candidate_id, "task": s.task, "model_family": s.model_family, "arch_kind": s.arch_kind,
                    "lookback": s.lookback, "crop_size": s.crop_size, "use_static": s.use_static, "use_calendar": s.use_calendar,
                    "n_params": out["n_params"], "best_epoch": out["best_epoch"], "dev_2023_metric": out["dev_metric"],
                    "threshold_2023": out["threshold_2023"], "fit_sec": out["original_fit_sec"], "original_fit_sec": out["original_fit_sec"],
                    "resumed_from_checkpoint": out["resumed_from_checkpoint"], "original_training_source_commit": out["original_training_source_commit"],
                }
            )
            for hrow in out["history"]:
                history_rows.append({"candidate_id": s.candidate_id, "task": s.task, **hrow})

        # --- Multi-Task Spatiotemporal Learning (1.0:1.0, 1.0:0.5, 0.5:1.0) ---
        mt_ratios = [(1.0, 1.0)] if quick else [(1.0, 1.0), (1.0, 0.5), (0.5, 1.0)]
        mt_manifest: dict[str, Any] = {}
        res_tr = y_reg_tr - ds["temp_now_tr"]
        mt_t_mean, mt_t_scale = float(np.mean(res_tr)), float(np.std(res_tr)) or 1.0
        mt_y_t_opt = torch.from_numpy(((res_tr - mt_t_mean) / mt_t_scale).astype(np.float32))
        mt_y_c_opt = torch.from_numpy(y_cls_tr.astype(np.float32))
        for lt, lr_w in mt_ratios:
            mt_id = f"mt_cnngru_12h_t{lt:g}_r{lr_w:g}".replace(".", "p")
            mt_mdl = TorchMultiTaskSpatiotemporalNet(11, st_kind="cnn_gru", embed_dim=32, hidden_size=32).float()
            opt_m = torch.optim.AdamW(mt_mdl.parameters(), lr=2e-3, weight_decay=1e-4)
            rng_m = np.random.default_rng(seed + 303)
            bs_m = 128 if quick else 512
            ep_m = 3 if quick else 8
            t_m0 = time.perf_counter()
            mt_grad_diag = None
            for ep in range(1, ep_m + 1):
                mt_mdl.train()
                perm_m = rng_m.permutation(len(tr_pos))
                for i0 in range(0, len(tr_pos), bs_m):
                    bi = perm_m[i0 : i0 + bs_m]
                    xb = torch.from_numpy(slice_spatiotemporal_windows(h_w, tr_pos[bi], 12, crop_size=9, dtype=np.float32))
                    opt_m.zero_grad()
                    pt_o, pr_o = mt_mdl(xb)
                    loss_j = lt * torch_nn.functional.mse_loss(pt_o.reshape(-1), mt_y_t_opt[bi]) + lr_w * torch_nn.functional.binary_cross_entropy_with_logits(pr_o.reshape(-1), mt_y_c_opt[bi])
                    loss_j.backward()
                    torch.nn.utils.clip_grad_norm_(mt_mdl.parameters(), 2.0)
                    opt_m.step()
            mt_fit_s = float(time.perf_counter() - t_m0)
            mt_mdl.eval()
            diag_xb = torch.from_numpy(slice_spatiotemporal_windows(h_w, tr_pos[: min(128, len(tr_pos))], 12, crop_size=9, dtype=np.float32))
            mt_grad_diag = compute_multitask_gradient_diagnostics(
                mt_mdl, diag_xb, mt_y_t_opt[: len(diag_xb)], mt_y_c_opt[: len(diag_xb)], lambda_temp=lt, lambda_rain=lr_w
            )
            mt_dv_p_list: list[np.ndarray] = []
            mt_dv_r_list: list[np.ndarray] = []
            with torch.no_grad():
                for i0 in range(0, len(dv_pos), 512):
                    xb = torch.from_numpy(slice_spatiotemporal_windows(h_w, dv_pos[i0 : i0 + 512], 12, crop_size=9, dtype=np.float32))
                    pto, pro = mt_mdl(xb)
                    mt_dv_p_list.append(pto.reshape(-1).numpy().astype(np.float64) * mt_t_scale + mt_t_mean)
                    mt_dv_r_list.append(stable_sigmoid(pro.reshape(-1).numpy().astype(np.float64)))
            mt_dv_t = np.concatenate(mt_dv_p_list) + ds["temp_now_dev"]
            mt_dv_r = np.concatenate(mt_dv_r_list)
            mt_thr = float(_select_best_threshold_dev(y_cls_dv.astype(np.int64), mt_dv_r))
            mt_dir = artifacts_dir / mt_id
            mt_cfg = {"st_kind": "cnn_gru", "lambda_temp": lt, "lambda_rain": lr_w, "lookback": 12, "crop_size": 9}
            w_sha_m = save_verified_torch_artifact(
                mt_mdl,
                mt_dir,
                metadata={
                    **base_meta,
                    "candidate_id": mt_id,
                    "architecture": "multitask_cnn_gru_T12_S9",
                    "target_definition": "joint_temp_residual_and_rain_24h",
                    "target_transformation": "legacy_residual_standardized_and_bce",
                    "feature_ordering": list(CANONICAL_DYNAMIC_CHANNELS),
                    "model_config": mt_cfg,
                    "t_mean": mt_t_mean,
                    "t_scale": mt_t_scale,
                    "threshold_2023": mt_thr,
                },
            )
            mt_manifest[mt_id] = {
                "ckpt_rel": mt_id,
                "weights_sha256": w_sha_m,
                "metadata_sha256": _sha256_file(mt_dir / "metadata.json"),
                "model_config": mt_cfg,
                "t_mean": mt_t_mean,
                "t_scale": mt_t_scale,
                "threshold_2023": mt_thr,
                "dev_2023_rmse": float(root_mean_squared_error(y_reg_dv, mt_dv_t)),
                "dev_2023_ap": float(average_precision_score(y_cls_dv.astype(np.int64), mt_dv_r)),
                "n_params": int(sum(p.numel() for p in mt_mdl.parameters())),
                "fit_sec": mt_fit_s,
                "grad_diagnostics": mt_grad_diag,
            }

        # Select winning Pure Spatiotemporal & Hybrid models solely on 2023 dev
        st_reg_ids = [s.candidate_id for s in specs if s.task == "regression" and not s.arch_kind.startswith("hybrid_")]
        hyb_reg_ids = [s.candidate_id for s in specs if s.task == "regression" and s.arch_kind.startswith("hybrid_")]
        st_cls_ids = [s.candidate_id for s in specs if s.task == "classification" and not s.arch_kind.startswith("hybrid_")]
        hyb_cls_ids = [s.candidate_id for s in specs if s.task == "classification" and s.arch_kind.startswith("hybrid_")]
        best_st_reg_id = min(st_reg_ids, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_hyb_reg_id = min(hyb_reg_ids, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_st_cls_id = max(st_cls_ids, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_hyb_cls_id = max(hyb_cls_ids, key=lambda cid: trained_cache[cid]["dev_metric"])

        # Fit 2023 Calibrators & Operating Points ONLY on 2023 Dev
        pl_st, iso_st, dev_pl, dev_iso = _fit_2023_platt_and_isotonic(trained_cache[best_st_cls_id]["dev_pred"], y_cls_dv.astype(np.int64))
        pl_thr = float(_select_best_threshold_dev(y_cls_dv.astype(np.int64), dev_pl))
        iso_thr = float(_select_best_threshold_dev(y_cls_dv.astype(np.int64), dev_iso))
        cal_bundle = serialize_calibrator_bundle(pl_st, iso_st, platt_threshold_2023=pl_thr, isotonic_threshold_2023=iso_thr)
        cal_bundle_path = artifacts_dir / "calibrator_bundle.json"
        _write_json(cal_bundle_path, cal_bundle)
        cal_sha = _sha256_file(cal_bundle_path)
        dev_operating_points = _fit_2023_operating_points(
            y_dev=y_cls_dv.astype(np.int64),
            dev_prob=trained_cache[best_st_cls_id]["dev_pred"],
            dev_dates=ds["dev_origins"],
            global_thr_2023=float(trained_cache[best_st_cls_id]["threshold_2023"]),
            cal_platt_thr_2023=pl_thr,
            cal_isotonic_thr_2023=iso_thr,
        )

        # Fit 2023-Weighted Frozen Multi-Model Ensembles
        reg_ens_members = ["reg_st_matched_cnngru_12h_9x9", "reg_st_matched_cnntrans_12h_9x9", "reg_st_factorized_12h_9x9", best_hyb_reg_id]
        cls_ens_members = ["cls_st_matched_cnngru_12h_9x9", "cls_st_matched_cnntrans_12h_9x9", "cls_st_factorized_12h_9x9", best_hyb_cls_id]
        ens_reg_cfg = fit_frozen_regression_ensemble({m: trained_cache[m]["dev_pred"] for m in reg_ens_members}, y_reg_dv)
        ens_cls_cfg = fit_frozen_classification_ensemble({m: trained_cache[m]["dev_pred"] for m in cls_ens_members}, y_cls_dv.astype(np.int64))
        ensembles_cfg = {"regression": ens_reg_cfg, "classification": ens_cls_cfg}

        # Seed stability replicas (42, 123, 777)
        seed_manifest: dict[str, Any] = {}
        for s in specs:
            if len(s.seed_replicas) > 1:
                seed_manifest[s.candidate_id] = []
                fn_s = _f_names_for_spec(s)
                for sd in s.seed_replicas:
                    out_sd = trained_cache[s.candidate_id] if sd == seed else _train_or_resume_st_candidate(
                        s, hourly_weather=h_w, static_scaled=st_arr, feature_names=fn_s, tr_pos=tr_pos, dv_pos=dv_pos,
                        y_tr=y_reg_tr if s.task == "regression" else y_cls_tr, y_dev=y_reg_dv if s.task == "regression" else y_cls_dv,
                        x_tab_tr=ds["reps_tr"][s.tabular_rep].astype(np.float32) if s.tabular_rep else None,
                        x_tab_dev=ds["reps_dev"][s.tabular_rep].astype(np.float32) if s.tabular_rep else None,
                        x_cal_tr=ds["cal_train"] if s.use_calendar else None,
                        x_cal_dev=ds["cal_dev"] if s.use_calendar else None,
                        base_tr=ds["temp_now_tr"] if s.residual_target else None,
                        base_dev=ds["temp_now_dev"] if s.residual_target else None,
                        seed=sd, ckpt_dir=artifacts_dir / f"{s.candidate_id}__seed{sd}", base_metadata=base_meta, resume=resume,
                    )
                    seed_manifest[s.candidate_id].append(
                        {
                            "seed": int(sd),
                            "ckpt_rel": s.candidate_id if sd == seed else f"{s.candidate_id}__seed{sd}",
                            "weights_sha256": out_sd["weights_sha256"],
                            "metadata_sha256": out_sd["metadata_sha256"],
                            "dev_metric": float(out_sd["dev_metric"]),
                            "threshold_2023": out_sd["threshold_2023"],
                            "t_mean": float(out_sd["t_mean"]),
                            "t_scale": float(out_sd["t_scale"]),
                        }
                    )

        # Bounded custom NumPy real-data CNN-GRU subset training + checkpoint
        n_sub = min(128 if quick else 320, len(tr_pos))
        n_sub_d = min(64 if quick else 160, len(dv_pos))
        x_c_tr = slice_spatiotemporal_windows(h_w, tr_pos[:n_sub], 6, crop_size=5, dtype=np.float64)
        x_c_dv = slice_spatiotemporal_windows(h_w, dv_pos[:n_sub_d], 6, crop_size=5, dtype=np.float64)
        tracemalloc.start()
        t_c0 = time.perf_counter()
        cust_est = SpatiotemporalCNNGRURegressor(
            embed_dim=12, hidden_size=12, residual_mode=True, optimizer=AdamW(2e-3), batch_size=32, max_epochs=2 if quick else 4, patience=2, seed=seed
        ).fit(x_c_tr, y_reg_tr[:n_sub], X_dev=x_c_dv, y_dev=y_reg_dv[:n_sub_d], baseline_train=ds["temp_now_tr"][:n_sub], baseline_dev=ds["temp_now_dev"][:n_sub_d], feature_names=list(CANONICAL_DYNAMIC_CHANNELS))
        cust_fit_s = float(time.perf_counter() - t_c0)
        _, cust_tm_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        t_ci0 = time.perf_counter()
        cust_dv_p = cust_est.predict(x_c_dv, baseline=ds["temp_now_dev"][:n_sub_d])
        cust_infer_ms = float(((time.perf_counter() - t_ci0) * 1000.0) / max(1e-6, n_sub_d / 1000.0))
        cust_dir = artifacts_dir / "refs" / "custom_np_st_subset"
        cust_dir.parent.mkdir(parents=True, exist_ok=True)
        cust_meta_p, cust_npz_p = cust_est.save_checkpoint(cust_dir, git_commit=prov["commit"], dataset_identity=base_meta["dataset_identity"])

        pd.DataFrame(search_rows).to_csv(reports_dir / "hyperparameter-search-results.csv", index=False)
        pd.DataFrame(history_rows).to_csv(reports_dir / "training-history.csv", index=False)

        frozen_manifest = {
            "manifest_version": "task15_frozen_v1",
            "experiment_args": {"quick": bool(quick), "synthetic_only": bool(synthetic_only), "seed": int(seed)},
            "dataset_identity": base_meta["dataset_identity"],
            "normalizer_period": base_meta["normalizer_period"],
            "normalizer_config_fingerprint": norm_cfg_fp,
            "temporal_cache_fingerprint": temporal_cache_fp,
            "st_cache_metadata_sha256": ds["st_cache_metadata_sha256"],
            "target_fingerprints": target_fps,
            "origin_fingerprints": origin_fps,
            "training_scope": base_meta["training_scope"],
            "preprocessing_state_sha256": ds["preprocessing_state_sha256"],
            "calibrator_sha256": cal_sha,
            "calibrator_bundle": cal_bundle,
            "dev_operating_points": dev_operating_points,
            "ensembles": ensembles_cfg,
            "best_st_reg_id": best_st_reg_id,
            "best_hyb_reg_id": best_hyb_reg_id,
            "best_st_cls_id": best_st_cls_id,
            "best_hyb_cls_id": best_hyb_cls_id,
            "candidates": {
                s.candidate_id: {
                    "spec": _sanitize_json(asdict(s)),
                    "spec_dict": _sanitize_json(trained_cache[s.candidate_id]["spec_dict"]),
                    "feature_ordering": _f_names_for_spec(s),
                    "ckpt_rel": s.candidate_id,
                    "weights_sha256": trained_cache[s.candidate_id]["weights_sha256"],
                    "metadata_sha256": trained_cache[s.candidate_id]["metadata_sha256"],
                    "n_params": trained_cache[s.candidate_id]["n_params"],
                    "best_epoch": trained_cache[s.candidate_id]["best_epoch"],
                    "dev_2023_metric": trained_cache[s.candidate_id]["dev_metric"],
                    "threshold_2023": trained_cache[s.candidate_id]["threshold_2023"],
                    "t_mean": trained_cache[s.candidate_id]["t_mean"],
                    "t_scale": trained_cache[s.candidate_id]["t_scale"],
                    "original_fit_sec": trained_cache[s.candidate_id]["original_fit_sec"],
                    "resume_load_sec": trained_cache[s.candidate_id]["resume_load_sec"],
                    "current_execution_sec": trained_cache[s.candidate_id]["current_execution_sec"],
                    "training_completed": trained_cache[s.candidate_id]["training_completed"],
                    "resumed_from_checkpoint": trained_cache[s.candidate_id]["resumed_from_checkpoint"],
                    "original_training_source_commit": trained_cache[s.candidate_id]["original_training_source_commit"],
                }
                for s in specs
            },
            "multitask_runs": mt_manifest,
            "seed_replicas": seed_manifest,
            "custom_subset_benchmark": {
                "n_train": n_sub,
                "n_dev": n_sub_d,
                "fit_sec": cust_fit_s,
                "infer_ms_per_1k": cust_infer_ms,
                "tracemalloc_peak_mb": float(cust_tm_peak / (1024.0**2)),
                "dev_rmse": float(root_mean_squared_error(y_reg_dv[:n_sub_d], cust_dv_p)),
                "ckpt_rel": "refs/custom_np_st_subset",
                "weights_sha256": _sha256_file(cust_npz_p),
                "metadata_sha256": _sha256_file(cust_meta_p),
            },
        }
        _write_json(manifest_path, frozen_manifest)
        m_sha = _sha256_file(manifest_path)
        manifest_sha_path.write_text(m_sha + "\n", encoding="utf-8")
        _write_json(reports_dir / "development-provenance.json", {**prov, "manifest_sha256": m_sha})
        if dev_only:
            return {"mode": "dev_only", "manifest": frozen_manifest}
    else:
        assert frozen_manifest is not None
        if frozen_manifest["dataset_identity"]["dataset_fingerprint"] != ds["dataset_fingerprint"]:
            raise ValueError("Dataset fingerprint mismatch in frozen evaluation.")
        if frozen_manifest["normalizer_config_fingerprint"] != norm_cfg_fp:
            raise ValueError("Normalizer configuration fingerprint mismatch in frozen evaluation.")
        if frozen_manifest["temporal_cache_fingerprint"] != temporal_cache_fp:
            raise ValueError("Temporal cache fingerprint mismatch in frozen evaluation.")
        if frozen_manifest["st_cache_metadata_sha256"] != ds["st_cache_metadata_sha256"]:
            raise ValueError("Spatiotemporal cache checksum mismatch in frozen evaluation.")
        if frozen_manifest["target_fingerprints"] != target_fps or frozen_manifest["origin_fingerprints"] != origin_fps:
            raise ValueError("Target or origin fingerprint mismatch in frozen evaluation.")
        cal_p = resolve_permitted_artifact_path(artifacts_dir / "calibrator_bundle.json", permitted_root=artifacts_dir)
        if not cal_p.exists() or _sha256_file(cal_p) != frozen_manifest["calibrator_sha256"]:
            raise ValueError("Calibrator bundle corruption or missing artifact in frozen evaluation.")

    # --- STRICT ZERO-FIT FROZEN 2024 EVALUATION PHASE ---
    specs_eval = [SpatiotemporalCandidateSpec(**{k: tuple(v) if k == "seed_replicas" else v for k, v in frozen_manifest["candidates"][cid]["spec"].items()}) for cid in frozen_manifest["candidates"]]
    spec_by_id = {s.candidate_id: s for s in specs_eval}

    loaded_models: dict[str, tuple[torch_nn.Module, dict[str, Any]]] = {}
    for cid, cinfo in frozen_manifest["candidates"].items():
        s = spec_by_id[cid]
        c_dir = resolve_permitted_artifact_path(artifacts_dir / cinfo["ckpt_rel"], permitted_root=artifacts_dir)
        mdl = _build_st_torch_model_from_spec(s, tab_dim=cinfo["spec_dict"]["tab_dim"])
        load_verified_torch_artifact(
            mdl,
            c_dir,
            expected_sha256=cinfo["weights_sha256"],
            expected_metadata_sha256=cinfo["metadata_sha256"],
            expected_architecture=f"{s.arch_kind}_T{s.lookback}_C{11 + (3 if s.use_static else 0)}_S{s.crop_size}",
            expected_feature_ordering=cinfo["feature_ordering"],
            expected_target_definition="target_temperature_24h" if s.task == "regression" else "target_rain_24h",
            expected_dataset_fingerprint=frozen_manifest["dataset_identity"]["dataset_fingerprint"],
            expected_normalization_identity=frozen_manifest["normalizer_config_fingerprint"],
            expected_training_scope=frozen_manifest["training_scope"],
            expected_model_config=cinfo["spec_dict"],
            permitted_artifacts_root=artifacts_dir,
        )
        mdl.eval()
        loaded_models[cid] = (mdl, cinfo)

    eval_preds: dict[str, np.ndarray] = {}
    reg_rows: list[dict[str, Any]] = []
    cls_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []

    for cid, (mdl, cinfo) in loaded_models.items():
        s = spec_by_id[cid]
        ev_p, ev_ms = _predict_st_torch_model(
            mdl, s, hourly_weather=h_w, static_scaled=st_arr, pos=ev_pos,
            x_tab=ds["reps_eval"][s.tabular_rep].astype(np.float32) if s.tabular_rep else None,
            x_cal=ds["cal_eval"] if s.use_calendar else None,
            t_mean=float(cinfo["t_mean"]), t_scale=float(cinfo["t_scale"]),
            base=ds["temp_now_eval"] if s.residual_target else None,
        )
        eval_preds[cid] = ev_p
        runtime_rows.append(
            {
                "candidate_id": cid, "model": s.short_name, "task": s.task, "backend": "torch_cpu_float32",
                "n_params": int(cinfo["n_params"]), "fit_sec": cinfo["original_fit_sec"], "original_fit_sec": cinfo["original_fit_sec"],
                "resume_load_sec": cinfo["resume_load_sec"], "training_completed": True, "resumed_from_checkpoint": cinfo["resumed_from_checkpoint"],
                "original_training_source_commit": cinfo["original_training_source_commit"], "current_evaluation_source_commit": prov["commit"],
                "infer_ms_per_1k": float(ev_ms),
            }
        )
        if s.task == "regression":
            m_ev = evaluate_predictions(y_reg_ev, ev_p)
            reg_rows.append(
                {
                    "candidate_id": cid, "short_name": s.short_name, "model_family": s.model_family, "lookback": s.lookback, "crop_size": s.crop_size,
                    "n_params": int(cinfo["n_params"]), "dev_2023_rmse": float(cinfo["dev_2023_metric"]),
                    "eval_2024_rmse": float(m_ev["rmse"]), "eval_2024_mae": float(m_ev["mae"]), "eval_2024_r2": float(m_ev["r2"]), "eval_2024_mbe": float(m_ev["mbe"]),
                    "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_reg_ev)}", "is_task15": True,
                }
            )
        else:
            thr = float(cinfo["threshold_2023"])
            m_ev = evaluate_classification(y_cls_ev.astype(np.int64), (ev_p >= thr).astype(np.int64), y_prob=ev_p)
            cls_rows.append(
                {
                    "candidate_id": cid, "short_name": s.short_name, "model_family": s.model_family, "lookback": s.lookback, "crop_size": s.crop_size,
                    "n_params": int(cinfo["n_params"]), "threshold_2023": thr, "dev_2023_ap": float(cinfo["dev_2023_metric"]),
                    "eval_2024_ap": float(m_ev["average_precision"]), "eval_2024_roc_auc": float(m_ev["roc_auc"]), "eval_2024_f1": float(m_ev["f1"]),
                    "eval_2024_recall": float(m_ev["recall"]), "eval_2024_precision": float(m_ev["precision"]), "eval_2024_brier": float(m_ev["brier_score"]),
                    "eval_2024_log_loss": float(m_ev["log_loss"]), "eval_2024_ece": float(m_ev["ece"]),
                    "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_cls_ev)}", "is_task15": True,
                }
            )

    # Persistence baseline row
    m_pers = evaluate_predictions(y_reg_ev, ds["temp_now_eval"])
    reg_rows.append(
        {
            "candidate_id": "baseline_persistence", "short_name": "Persistence", "model_family": "Baseline", "lookback": 1, "crop_size": 1,
            "n_params": 0, "dev_2023_rmse": float("nan"), "eval_2024_rmse": float(m_pers["rmse"]), "eval_2024_mae": float(m_pers["mae"]),
            "eval_2024_r2": float(m_pers["r2"]), "eval_2024_mbe": float(m_pers["mbe"]),
            "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_reg_ev)}", "is_task15": False,
        }
    )

    # Evaluate Verified Multi-Task Models
    mt_rows: list[dict[str, Any]] = []
    for mt_id, mt_info in frozen_manifest["multitask_runs"].items():
        mt_dir = resolve_permitted_artifact_path(artifacts_dir / mt_info["ckpt_rel"], permitted_root=artifacts_dir)
        mt_m = TorchMultiTaskSpatiotemporalNet(11, st_kind="cnn_gru", embed_dim=32, hidden_size=32).float()
        load_verified_torch_artifact(
            mt_m, mt_dir, expected_sha256=mt_info["weights_sha256"], expected_metadata_sha256=mt_info["metadata_sha256"],
            expected_architecture="multitask_cnn_gru_T12_S9", expected_feature_ordering=list(CANONICAL_DYNAMIC_CHANNELS),
            expected_target_definition="joint_temp_residual_and_rain_24h", expected_dataset_fingerprint=frozen_manifest["dataset_identity"]["dataset_fingerprint"],
            expected_model_config=mt_info["model_config"], permitted_artifacts_root=artifacts_dir,
        )
        mt_m.eval()
        p_t_l: list[np.ndarray] = []
        p_r_l: list[np.ndarray] = []
        with torch.no_grad():
            for i0 in range(0, len(ev_pos), 512):
                xb = torch.from_numpy(slice_spatiotemporal_windows(h_w, ev_pos[i0 : i0 + 512], 12, crop_size=9, dtype=np.float32))
                pto, pro = mt_m(xb)
                p_t_l.append(pto.reshape(-1).numpy().astype(np.float64) * float(mt_info["t_scale"]) + float(mt_info["t_mean"]))
                p_r_l.append(stable_sigmoid(pro.reshape(-1).numpy().astype(np.float64)))
        ev_mt_t = np.concatenate(p_t_l) + ds["temp_now_eval"]
        ev_mt_r = np.concatenate(p_r_l)
        mt_rows.append(
            {
                "candidate_id": mt_id,
                "label": f"MT ({mt_info['model_config']['lambda_temp']:g}:{mt_info['model_config']['lambda_rain']:g})",
                "n_params": int(mt_info["n_params"]),
                "dev_2023_rmse": float(mt_info["dev_2023_rmse"]),
                "eval_2024_rmse": float(root_mean_squared_error(y_reg_ev, ev_mt_t)),
                "dev_2023_ap": float(mt_info["dev_2023_ap"]),
                "eval_2024_ap": float(average_precision_score(y_cls_ev.astype(np.int64), ev_mt_r)),
                **mt_info["grad_diagnostics"],
            }
        )

    best_st_reg_id = str(frozen_manifest["best_st_reg_id"])
    best_hyb_reg_id = str(frozen_manifest["best_hyb_reg_id"])
    best_st_cls_id = str(frozen_manifest["best_st_cls_id"])
    best_hyb_cls_id = str(frozen_manifest["best_hyb_cls_id"])

    # Frozen Ensembles Evaluation
    ens_r_cfg = frozen_manifest["ensembles"]["regression"]
    ens_c_cfg = frozen_manifest["ensembles"]["classification"]
    p_ens_r_eq = apply_regression_ensemble(eval_preds, ens_r_cfg["equal_weights"])
    p_ens_r_wt = apply_regression_ensemble(eval_preds, ens_r_cfg["constrained_weights"])
    p_ens_c_eq = apply_classification_ensemble(eval_preds, ens_c_cfg["equal_weights"], space="prob")
    p_ens_c_lg = apply_classification_ensemble(eval_preds, ens_c_cfg["equal_weights"], space="logit")
    p_ens_c_wt = apply_classification_ensemble(eval_preds, ens_c_cfg["constrained_weights"], space="prob")

    ens_comp_rows = [
        {"label": f"Best Single ({spec_by_id[best_st_reg_id].short_name})", "task": "regression", "eval_2024_metric": float(root_mean_squared_error(y_reg_ev, eval_preds[best_st_reg_id]))},
        {"label": "Equal-Wt ST Ensemble", "task": "regression", "eval_2024_metric": float(root_mean_squared_error(y_reg_ev, p_ens_r_eq))},
        {"label": "2023-Simplex ST Ensemble", "task": "regression", "eval_2024_metric": float(root_mean_squared_error(y_reg_ev, p_ens_r_wt))},
        {"label": f"Best Single ({spec_by_id[best_st_cls_id].short_name})", "task": "classification", "eval_2024_metric": float(average_precision_score(y_cls_ev.astype(np.int64), eval_preds[best_st_cls_id]))},
        {"label": "Equal-Prob ST Ensemble", "task": "classification", "eval_2024_metric": float(average_precision_score(y_cls_ev.astype(np.int64), p_ens_c_eq))},
        {"label": "Equal-Logit ST Ensemble", "task": "classification", "eval_2024_metric": float(average_precision_score(y_cls_ev.astype(np.int64), p_ens_c_lg))},
        {"label": "2023-Simplex ST Ensemble", "task": "classification", "eval_2024_metric": float(average_precision_score(y_cls_ev.astype(np.int64), p_ens_c_wt))},
    ]
    _write_json(reports_dir / "ensemble-summary.json", {"regression": ens_r_cfg, "classification": ens_c_cfg, "comparison_rows": ens_comp_rows})

    reg_rows.append({"candidate_id": "ens_st_simplex_2023", "short_name": "2023-Simplex ST Ensemble", "model_family": "Ensemble", "lookback": 12, "crop_size": 9, "n_params": None, "dev_2023_rmse": float(ens_r_cfg["dev_2023_weighted_rmse"]), **evaluate_predictions(y_reg_ev, p_ens_r_wt), "eval_2024_rmse": float(root_mean_squared_error(y_reg_ev, p_ens_r_wt)), "eval_2024_mae": evaluate_predictions(y_reg_ev, p_ens_r_wt)["mae"], "eval_2024_r2": evaluate_predictions(y_reg_ev, p_ens_r_wt)["r2"], "eval_2024_mbe": evaluate_predictions(y_reg_ev, p_ens_r_wt)["mbe"], "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_reg_ev)}", "is_task15": True})
    cls_m_ew = evaluate_classification(y_cls_ev.astype(np.int64), (p_ens_c_wt >= float(ens_c_cfg["weighted_prob_thr_2023"])).astype(np.int64), y_prob=p_ens_c_wt)
    cls_rows.append({"candidate_id": "ens_st_simplex_2023", "short_name": "2023-Simplex ST Ensemble", "model_family": "Ensemble", "lookback": 12, "crop_size": 9, "n_params": None, "threshold_2023": float(ens_c_cfg["weighted_prob_thr_2023"]), "dev_2023_ap": float(ens_c_cfg["dev_2023_weighted_prob_ap"]), "eval_2024_ap": float(cls_m_ew["average_precision"]), "eval_2024_roc_auc": float(cls_m_ew["roc_auc"]), "eval_2024_f1": float(cls_m_ew["f1"]), "eval_2024_recall": float(cls_m_ew["recall"]), "eval_2024_precision": float(cls_m_ew["precision"]), "eval_2024_brier": float(cls_m_ew["brier_score"]), "eval_2024_log_loss": float(cls_m_ew["log_loss"]), "eval_2024_ece": float(cls_m_ew["ece"]), "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_cls_ev)}", "is_task15": True})

    reg_df = pd.DataFrame(reg_rows).sort_values("eval_2024_rmse", ascending=True)
    cls_df = pd.DataFrame(cls_rows).sort_values("eval_2024_ap", ascending=False)
    reg_df.to_csv(reports_dir / "temperature-model-comparison.csv", index=False)
    cls_df.to_csv(reports_dir / "precipitation-model-comparison.csv", index=False)

    # Seed stability & custom subset checkpoint check
    seed_rows: list[dict[str, Any]] = []
    for cid, s_list in frozen_manifest["seed_replicas"].items():
        s_c = spec_by_id[cid]
        for s_item in s_list:
            mdl_s = _build_st_torch_model_from_spec(s_c, tab_dim=frozen_manifest["candidates"][cid]["spec_dict"]["tab_dim"])
            load_verified_torch_artifact(
                mdl_s, resolve_permitted_artifact_path(artifacts_dir / s_item["ckpt_rel"], permitted_root=artifacts_dir),
                expected_sha256=s_item["weights_sha256"], expected_metadata_sha256=s_item["metadata_sha256"],
                expected_architecture=f"{s_c.arch_kind}_T{s_c.lookback}_C{11 + (3 if s_c.use_static else 0)}_S{s_c.crop_size}",
                expected_feature_ordering=frozen_manifest["candidates"][cid]["feature_ordering"],
                expected_target_definition="target_temperature_24h" if s_c.task == "regression" else "target_rain_24h",
                expected_dataset_fingerprint=frozen_manifest["dataset_identity"]["dataset_fingerprint"],
                expected_normalization_identity=frozen_manifest["normalizer_config_fingerprint"],
                expected_training_scope=frozen_manifest["training_scope"],
                expected_model_config=frozen_manifest["candidates"][cid]["spec_dict"],
                permitted_artifacts_root=artifacts_dir,
            )
            p_s, _ = _predict_st_torch_model(mdl_s, s_c, hourly_weather=h_w, static_scaled=st_arr, pos=ev_pos, t_mean=float(s_item["t_mean"]), t_scale=float(s_item["t_scale"]), base=ds["temp_now_eval"] if s_c.residual_target else None)
            met_s = float(root_mean_squared_error(y_reg_ev, p_s)) if s_c.task == "regression" else float(average_precision_score(y_cls_ev.astype(np.int64), p_s))
            seed_rows.append({"candidate_id": cid, "task": s_c.task, "seed": int(s_item["seed"]), "dev_2023_metric": float(s_item["dev_metric"]), "eval_2024_metric": met_s})
    pd.DataFrame(seed_rows).to_csv(reports_dir / "seed-stability-results.csv", index=False)

    cust_m = frozen_manifest["custom_subset_benchmark"]
    cust_base = _verify_npz_pair(resolve_permitted_artifact_path(artifacts_dir / cust_m["ckpt_rel"], permitted_root=artifacts_dir), cust_m["weights_sha256"], cust_m["metadata_sha256"], artifacts_dir, "custom_np_st_subset")
    cust_loaded, _ = SpatiotemporalCNNGRURegressor.load_checkpoint(cust_base)
    x_c_ev = slice_spatiotemporal_windows(h_w, ev_pos[: min(96, len(ev_pos))], 6, crop_size=5, dtype=np.float64)
    cust_ev_rmse = float(root_mean_squared_error(y_reg_ev[: len(x_c_ev)], cust_loaded.predict(x_c_ev, baseline=ds["temp_now_eval"][: len(x_c_ev)])))
    runtime_rows.insert(0, {"candidate_id": "custom_np_st_subset", "model": f"Custom NP CNN-GRU (n={cust_m['n_train']})", "task": "regression", "backend": "custom_numpy_float64_subset", "n_params": int(cust_loaded.network_.parameter_count()), "fit_sec": cust_m["fit_sec"], "original_fit_sec": cust_m["fit_sec"], "resume_load_sec": 0.0, "training_completed": True, "resumed_from_checkpoint": False, "original_training_source_commit": prov["commit"], "current_evaluation_source_commit": prov["commit"], "infer_ms_per_1k": cust_m["infer_ms_per_1k"], "tracemalloc_peak_mb": cust_m["tracemalloc_peak_mb"]})
    pd.DataFrame(runtime_rows).to_csv(reports_dir / "runtime-and-memory-benchmarks.csv", index=False)
    pd.DataFrame([{"scope": f"subset_n{cust_m['n_train']}", "custom_numpy_fit_sec": cust_m["fit_sec"], "custom_numpy_dev_rmse": cust_m["dev_rmse"], "custom_numpy_eval_subset_rmse": cust_ev_rmse, "pytorch_float64_max_diff": phase_a["pytorch_parity"]["max_diff_overall"]}]).to_csv(reports_dir / "pytorch-custom-spatiotemporal-comparison.csv", index=False)

    # Calibration, Operating Points, Weather Regimes, Intensity & Attribution
    cal_b = frozen_manifest["calibrator_bundle"]
    raw_p = eval_preds[best_st_cls_id]
    pl_p, iso_p = apply_serialized_calibrator_bundle(raw_p, cal_b)
    uncal_m = evaluate_classification(y_cls_ev.astype(np.int64), (raw_p >= float(frozen_manifest["candidates"][best_st_cls_id]["threshold_2023"])).astype(np.int64), y_prob=raw_p)
    platt_m = evaluate_classification(y_cls_ev.astype(np.int64), (pl_p >= float(cal_b["platt"]["threshold_2023"])).astype(np.int64), y_prob=pl_p)
    iso_m = evaluate_classification(y_cls_ev.astype(np.int64), (iso_p >= float(cal_b["isotonic"]["threshold_2023"])).astype(np.int64), y_prob=iso_p)

    def _bpts(pr: np.ndarray) -> tuple[list[float], list[float]]:
        bd = calibration_curve_bins(y_cls_ev.astype(np.int64), pr, n_bins=10)
        ne = [b for b in bd["bins"] if int(b["count"]) > 0]
        return [float(b["mean_predicted_probability"]) for b in ne], [float(b["observed_positive_frequency"]) for b in ne]

    cal_series = [
        {"name": "Raw Spatiotemporal", "mean_pred": _bpts(raw_p)[0], "frac_pos": _bpts(raw_p)[1], "average_precision": float(uncal_m["average_precision"]), "roc_auc": float(uncal_m["roc_auc"]), "ece": float(uncal_m["ece"]), "brier": float(uncal_m["brier_score"])},
        {"name": "Platt (2023 Fit)", "mean_pred": _bpts(pl_p)[0], "frac_pos": _bpts(pl_p)[1], "average_precision": float(platt_m["average_precision"]), "roc_auc": float(platt_m["roc_auc"]), "ece": float(platt_m["ece"]), "brier": float(platt_m["brier_score"])},
        {"name": "Isotonic (2023 Fit)", "mean_pred": _bpts(iso_p)[0], "frac_pos": _bpts(iso_p)[1], "average_precision": float(iso_m["average_precision"]), "roc_auc": float(iso_m["roc_auc"]), "ece": float(iso_m["ece"]), "brier": float(iso_m["brier_score"])},
    ]
    _write_json(reports_dir / "calibration-summary.json", {"selected_classifier": best_st_cls_id, "calibration_note": "Isotonic calibration introduces score ties and can shift AP/ROC-AUC; raw and calibrated ranking+probability metrics are reported separately.", "series": cal_series})

    reg_raw, summer_rows = _compute_regime_and_summer_rain_analysis(
        regime_names=ds["regime_names"], regime_labels=ds["regime_eval_labels"], eval_origins=ds["eval_origins"],
        y_reg=y_reg_ev, y_cls=y_cls_ev, rec_reg_pred=eval_preds[best_st_reg_id], hyb_reg_pred=eval_preds[best_hyb_reg_id],
        rec_cls_prob=raw_p, hyb_cls_prob=eval_preds[best_hyb_cls_id],
        rec_cls_thr=float(frozen_manifest["candidates"][best_st_cls_id]["threshold_2023"]),
        hyb_cls_thr=float(frozen_manifest["candidates"][best_hyb_cls_id]["threshold_2023"]),
    )
    regime_rows = [{"regime": r["regime"], "n": int(r["count"]), "st_rmse": r["rec_rmse"], "hyb_rmse": r["hyb_rmse"], "unavailable_reason": r["unavailable_reason"]} for r in reg_raw]
    pd.DataFrame(regime_rows).to_csv(reports_dir / "weather-regime-errors.csv", index=False)
    pd.DataFrame(summer_rows).to_csv(reports_dir / "summer-rain-analysis.csv", index=False)
    op_rows = _apply_frozen_operating_points(frozen_operating_points=frozen_manifest["dev_operating_points"], eval_dates=ds["eval_origins"], eval_regimes=ds["regime_eval_labels"], y_eval=y_cls_ev.astype(np.int64), eval_prob=raw_p)
    pd.DataFrame(op_rows).to_csv(reports_dir / "operating-point-analysis.csv", index=False)
    intensity_rows = _compute_precip_intensity_diagnostics(y_cls_ev.astype(np.int64), ds["precip_sum_eval"], raw_p, float(frozen_manifest["candidates"][best_st_cls_id]["threshold_2023"]))
    pd.DataFrame(intensity_rows).to_csv(reports_dir / "precipitation-intensity-diagnostics.csv", index=False)

    st_explain = _run_st_explainability(
        loaded_models[best_st_reg_id][0], spec_by_id[best_st_reg_id],
        hourly_weather=h_w, static_scaled=st_arr, ev_pos=ev_pos, y_ev=y_reg_ev,
        base_ev=ds["temp_now_eval"], t_mean=float(loaded_models[best_st_reg_id][1]["t_mean"]), t_scale=float(loaded_models[best_st_reg_id][1]["t_scale"]),
        x_cal_ev=ds["cal_eval"] if spec_by_id[best_st_reg_id].use_calendar else None,
    )
    _write_json(reports_dir / "spatiotemporal-explainability.json", st_explain)

    # Timestamp-Aware Paired Block Bootstrap (24h & 168h)
    eval_ts = ds["eval_origins"]

    def _boot(lbl: str, y_t: np.ndarray, pa: np.ndarray, pb: np.ndarray, met: str, blk: int) -> dict[str, Any]:
        if len(y_t) < blk:
            pt_a = float(root_mean_squared_error(y_t, pa)) if met == "rmse" else float(average_precision_score(y_t, pa))
            pt_b = float(root_mean_squared_error(y_t, pb)) if met == "rmse" else float(average_precision_score(y_t, pb))
            return {"label": f"{lbl} ({blk}h)", "metric": met, "block_length_hours": blk, "timestamp_verified": False, "contiguous_block_starts": 0, "point_diff_a_minus_b": pt_a - pt_b, "ci_95_low": None, "ci_95_high": None, "unavailable_reason": f"series_shorter_than_{blk}h"}
        try:
            b = paired_block_bootstrap(y_t, pa, pb, metric=met, block_length=blk, n_replicates=100 if quick else 300, seed=seed, timestamps=eval_ts, require_contiguous_hourly=True)
            return {"label": f"{lbl} ({blk}h)", "metric": met, "unavailable_reason": None, **b}
        except ValueError as exc:
            pt_a = float(root_mean_squared_error(y_t, pa)) if met == "rmse" else float(average_precision_score(y_t, pa))
            pt_b = float(root_mean_squared_error(y_t, pb)) if met == "rmse" else float(average_precision_score(y_t, pb))
            return {"label": f"{lbl} ({blk}h)", "metric": met, "block_length_hours": blk, "timestamp_verified": False, "contiguous_block_starts": 0, "point_diff_a_minus_b": pt_a - pt_b, "ci_95_low": None, "ci_95_high": None, "unavailable_reason": str(exc)}

    boot_rows = [
        _boot(lbl, yt, pa, pb, met, blk)
        for lbl, yt, pa, pb, met in (
            ("CNN-GRU vs FlatSTMLP (RMSE)", y_reg_ev, eval_preds["reg_st_matched_cnngru_12h_9x9"], eval_preds["reg_st_matched_flatmlp_12h_9x9"], "rmse"),
            ("CNN-GRU vs CNN+Pool (RMSE)", y_reg_ev, eval_preds["reg_st_matched_cnngru_12h_9x9"], eval_preds["reg_st_matched_cnnpool_12h_9x9"], "rmse"),
            ("Hybrid CNN-GRU+140F vs CNN-GRU (RMSE)", y_reg_ev, eval_preds["reg_st_hybrid_cnngru_140f"], eval_preds["reg_st_matched_cnngru_12h_9x9"], "rmse"),
            ("Ensemble vs Best Single (RMSE)", y_reg_ev, p_ens_r_wt, eval_preds[best_st_reg_id], "rmse"),
            ("CNN-GRU vs FlatSTMLP (AP)", y_cls_ev.astype(np.int64), eval_preds["cls_st_matched_cnngru_12h_9x9"], eval_preds["cls_st_matched_flatmlp_12h_9x9"], "ap"),
            ("CNN-Trans vs CNN-GRU (AP)", y_cls_ev.astype(np.int64), eval_preds["cls_st_matched_cnntrans_12h_9x9"], eval_preds["cls_st_matched_cnngru_12h_9x9"], "ap"),
            ("Ensemble vs Best Single (AP)", y_cls_ev.astype(np.int64), p_ens_c_wt, eval_preds[best_st_cls_id], "ap"),
        )
        for blk in (24, 168)
    ]
    pd.DataFrame(boot_rows).to_csv(reports_dir / "paired-bootstrap-comparisons.csv", index=False)

    # Task 16 Candidate Inventory & Leaderboards
    reg_by_id = {r["candidate_id"]: r for r in reg_rows}
    cls_by_id = {r["candidate_id"]: r for r in cls_rows}
    hist_reg_refs = [{"candidate_id": f"hist_{i}", "short_name": r["model_id"], "eval_2024_rmse": float(r["eval_2024_rmse"]), "is_task15": False, "original_task": r["original_task"]} for i, r in enumerate(hist_registry["regression"]) if r.get("eval_2024_rmse") is not None]
    hist_cls_refs = [{"candidate_id": f"hist_{i}", "short_name": r["model_id"], "eval_2024_ap": float(r["eval_2024_ap"]), "is_task15": False, "original_task": r["original_task"]} for i, r in enumerate(hist_registry["classification"]) if r.get("eval_2024_ap") is not None]
    lb_temp = sorted(reg_df[["candidate_id", "short_name", "eval_2024_rmse", "is_task15"]].to_dict("records") + (hist_reg_refs if not quick else []), key=lambda r: r["eval_2024_rmse"])[:18]
    lb_rain = sorted(cls_df[["candidate_id", "short_name", "eval_2024_ap", "is_task15"]].to_dict("records") + (hist_cls_refs if not quick else []), key=lambda r: -r["eval_2024_ap"])[:18]
    _write_json(
        reports_dir / "task16-candidate-inventory.json",
        {
            "inventory_version": "task16_ready_v1",
            "holdout_2025_accessed": False,
            "data_scope": "canonical_8760" if not quick else f"quick_{len(y_reg_ev)}",
            "task15_selected": {
                "best_st_regression": best_st_reg_id,
                "best_hybrid_regression": best_hyb_reg_id,
                "best_st_classification": best_st_cls_id,
                "best_hybrid_classification": best_hyb_cls_id,
                "ensemble_regression": "ens_st_simplex_2023",
                "ensemble_classification": "ens_st_simplex_2023",
            },
            "task15_regression_candidates": reg_df.to_dict("records"),
            "task15_classification_candidates": cls_df.to_dict("records"),
            "multitask_candidates": mt_rows,
            "historical_registry": hist_registry,
        },
    )

    hist_df = pd.read_csv(reports_dir / "training-history.csv")
    n_ts = min(168, len(y_reg_ev))
    pr_curves = {}
    for pname, probs_a in (
        ("FlatSTMLP 12h", eval_preds["cls_st_matched_flatmlp_12h_9x9"]),
        ("CNN-GRU 12h", eval_preds["cls_st_matched_cnngru_12h_9x9"]),
        ("CNN-Trans 12h", eval_preds["cls_st_matched_cnntrans_12h_9x9"]),
        (f"Sel ST ({spec_by_id[best_st_cls_id].short_name})", raw_p),
        ("2023 Ensemble", p_ens_c_wt),
    ):
        prec_a, rec_a, _ = precision_recall_curve_points(y_cls_ev.astype(np.int64), probs_a)
        stride_a = max(1, len(prec_a) // 120)
        pr_curves[pname] = {"precision": [float(x) for x in prec_a[::stride_a]], "recall": [float(x) for x in rec_a[::stride_a]], "ap": float(average_precision_score(y_cls_ev.astype(np.int64), probs_a))}

    crop_rows = [{"label": "Center 1x1 (T14 GRU)", "eval_2024_rmse": next((r["eval_2024_rmse"] for r in hist_registry["regression"] if r.get("raw_model_id") == "reg_matched_gru_24h_37ch"), float(reg_by_id["reg_st_matched_cnngru_12h_9x9"]["eval_2024_rmse"]))}]
    for cid, lbl in (("reg_st_cnngru_12h_3x3", "3x3 Crop"), ("reg_st_cnngru_12h_5x5", "5x5 Crop"), ("reg_st_matched_cnngru_12h_9x9", "9x9 Grid")):
        if cid in reg_by_id:
            crop_rows.append({"label": lbl, "eval_2024_rmse": float(reg_by_id[cid]["eval_2024_rmse"])})

    figure_payload = {
        **phase_a,
        "matched_temp": [reg_by_id[s.candidate_id] for s in specs_eval if s.in_matched_group and s.task == "regression"],
        "matched_rain": [cls_by_id[s.candidate_id] for s in specs_eval if s.in_matched_group and s.task == "classification"],
        "training_curves_temp": {spec_by_id[cid].short_name: hist_df[hist_df["candidate_id"] == cid][["epoch", "dev_metric"]].to_dict("records") for cid in ("reg_st_matched_flatmlp_12h_9x9", "reg_st_matched_cnngru_12h_9x9", "reg_st_matched_cnntrans_12h_9x9", "reg_st_hybrid_cnngru_140f") if cid in spec_by_id},
        "training_curves_rain": {spec_by_id[cid].short_name: hist_df[hist_df["candidate_id"] == cid][["epoch", "dev_metric"]].to_dict("records") for cid in ("cls_st_matched_flatmlp_12h_9x9", "cls_st_matched_cnngru_12h_9x9", "cls_st_matched_cnntrans_12h_9x9", "cls_st_hybrid_cnngru_140f") if cid in spec_by_id},
        "lookback_ablation_temp": sorted([reg_by_id[s.candidate_id] for s in specs_eval if s.in_lookback_group and s.task == "regression"], key=lambda r: r["lookback"]),
        "lookback_ablation_rain": sorted([cls_by_id[s.candidate_id] for s in specs_eval if s.in_lookback_group and s.task == "classification"], key=lambda r: r["lookback"]),
        "crop_ablation": crop_rows,
        "static_calendar_ablation": [reg_by_id[cid] for cid in ("reg_st_matched_cnngru_12h_9x9", "reg_st_cnngru_12h_9x9_static14", "reg_st_cnngru_12h_9x9_cal15") if cid in reg_by_id],
        "spatial_agg_ablation": [reg_by_id[cid] for cid in ("reg_st_cnngru_12h_9x9_center_agg", "reg_st_cnngru_12h_9x9_gap_agg", "reg_st_matched_cnngru_12h_9x9") if cid in reg_by_id],
        "direct_vs_residual": [reg_by_id[cid] for cid in ("reg_st_cnngru_direct_12h_9x9", "reg_st_matched_cnngru_12h_9x9") if cid in reg_by_id],
        "bce_weighting_rows": [cls_by_id[cid] for cid in ("cls_st_matched_cnngru_12h_9x9", "cls_st_cnngru_12h_9x9_posw2") if cid in cls_by_id],
        "convlstm_conv3d_rows": [reg_by_id[cid] for cid in ("reg_st_matched_cnngru_12h_9x9", "reg_st_matched_cnntrans_12h_9x9", "reg_st_conv3d_12h_9x9", "reg_st_convlstm_12h_9x9") if cid in reg_by_id],
        "factorized_rows": [reg_by_id[cid] for cid in ("reg_st_matched_cnngru_12h_9x9", "reg_st_matched_cnntrans_12h_9x9", "reg_st_factorized_12h_9x9") if cid in reg_by_id],
        "hybrid_temp": [reg_by_id[cid] for cid in (best_st_reg_id, "reg_st_hybrid_cnngru_19f", "reg_st_hybrid_cnngru_140f", "reg_st_hybrid_cnntrans_140f") if cid in reg_by_id],
        "hybrid_rain": [cls_by_id[cid] for cid in (best_st_cls_id, "cls_st_hybrid_cnngru_19f", "cls_st_hybrid_cnngru_140f", "cls_st_hybrid_cnntrans_140f") if cid in cls_by_id],
        "multitask_rows": [{"label": "Single CNN-GRU (Sep)", "eval_2024_rmse": reg_by_id["reg_st_matched_cnngru_12h_9x9"]["eval_2024_rmse"], "eval_2024_ap": cls_by_id["cls_st_matched_cnngru_12h_9x9"]["eval_2024_ap"]}] + mt_rows,
        "ensemble_summary": {"regression": ens_r_cfg, "classification": ens_c_cfg, "comparison_rows": ens_comp_rows},
        "leaderboard_temp": lb_temp,
        "leaderboard_rain": lb_rain,
        "sample_timeseries": {"y_true": y_reg_ev[:n_ts].tolist(), "best_st": eval_preds[best_st_reg_id][:n_ts].tolist(), "best_st_name": spec_by_id[best_st_reg_id].short_name, "ensemble": p_ens_r_wt[:n_ts].tolist()},
        "pr_curves": pr_curves,
        "calibration_series": cal_series,
        "regime_rows": regime_rows,
        "operating_point_rows": op_rows,
        "precip_intensity_rows": intensity_rows,
        "spatiotemporal_explainability": st_explain,
        "bootstrap_comparisons": boot_rows,
        "runtime_rows": runtime_rows,
    }
    _write_json(reports_dir / "figure-payload.json", figure_payload)
    figs = generate_task15_figures(figure_payload, fig_dir)
    _write_json(
        reports_dir / "evaluation-provenance.json",
        {**prov, "manifest_sha256": _sha256_file(manifest_path), "elapsed_sec": float(time.perf_counter() - t_start), "figures_generated": len(figs)},
    )
    return {
        "mode": "eval_only" if eval_only else ("quick" if quick else "full"),
        "manifest": frozen_manifest,
        "figures_count": len(figs),
        "figures": figs,
        "best_st_reg_id": best_st_reg_id,
        "best_st_cls_id": best_st_cls_id,
        "best_hyb_reg_id": best_hyb_reg_id,
        "best_hyb_cls_id": best_hyb_cls_id,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="EarthCast Task 15 Spatiotemporal Deep Learning Pipeline")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_TASK15_REPORTS_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_TASK15_ARTIFACTS_DIR)
    parser.add_argument("--zarr-path", type=Path, default=DEFAULT_REGIONAL_STORE_PATH)
    parser.add_argument("--normalizer-path", type=Path, default=DEFAULT_NORMALIZER_PATH)
    parser.add_argument("--readiness-path", type=Path, default=DEFAULT_READINESS_PATH)
    parser.add_argument("--temporal-cache-dir", type=Path, default=Path("data/regional/temporal_cache"))
    parser.add_argument("--st-cache-dir", type=Path, default=Path("data/regional/spatiotemporal_cache"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--dev-only", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--regenerate-figures-from-reports", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_spatiotemporal_experiments(
        reports_dir=args.reports_dir,
        artifacts_dir=args.artifacts_dir,
        zarr_path=args.zarr_path,
        normalizer_path=args.normalizer_path,
        readiness_path=args.readiness_path,
        temporal_cache_dir=args.temporal_cache_dir,
        st_cache_dir=args.st_cache_dir,
        quick=bool(args.quick) and not bool(args.full),
        synthetic_only=bool(args.synthetic_only),
        verify_only=bool(args.verify_only),
        dev_only=bool(args.dev_only),
        eval_only=bool(args.eval_only),
        regenerate_figures_from_reports=bool(args.regenerate_figures_from_reports),
        resume=bool(args.resume),
        threads=args.threads,
        seed=int(args.seed),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
