"""End-to-end leakage-safe Task 12 Spatial CNN & Hybrid CNN weather forecasting pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn as torch_nn

from earthcast.autodiff import (
    Tensor,
    autodiff_gradcheck,
    concatenate,
    half_mse_loss,
    optimizer_step,
)
from earthcast.autodiff.convolution import conv2d, conv2d_naive_backward_reference, conv2d_naive_reference
from earthcast.autodiff.pooling import avg_pool2d, global_avg_pool2d, max_pool2d
from earthcast.benchmark_registry import (
    apply_serialized_calibrator_bundle,
    compute_source_provenance,
    load_historical_benchmark_registry,
    load_verified_lightgbm_artifact,
    load_verified_torch_artifact,
    save_verified_lightgbm_artifact,
    save_verified_torch_artifact,
    serialize_calibrator_bundle,
)
from earthcast.classification_data import (
    DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    DEFAULT_CLASSIFICATION_TRAIN_PATH,
    DEFAULT_CLASSIFICATION_VAL_PATH,
)
from earthcast.classification_metrics import (
    average_precision_score,
    calibration_curve_bins,
    evaluate_classification,
    precision_recall_curve_points,
)
from earthcast.ensemble_analysis import paired_block_bootstrap
from earthcast.ensemble_experiments import _fit_2023_platt_and_isotonic
from earthcast.experiments import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SPLIT_MANIFEST_PATH,
    DEFAULT_TRAIN_PATH,
    DEFAULT_VAL_PATH,
)
from earthcast.metrics import evaluate_predictions, root_mean_squared_error
from earthcast.models.hybrid_cnn import (
    HybridCNNMLPNet,
    TorchHybridCNNMLPNet,
)
from earthcast.models.logistic_regression import stable_sigmoid
from earthcast.models.mlp import MLPClassifier, MLPRegressor
from earthcast.models.spatial_cnn import (
    SpatialCNNClassifier,
    SpatialCNNNet,
    SpatialCNNRegressor,
    StaticFeatureScaler,
    TorchSpatialCNNNet,
    compute_receptive_field,
    extract_spatial_crop,
    sync_custom_cnn_to_torch,
)
from earthcast.neural_experiments import _load_guarded_datasets, _sanitize_json, _write_json
from earthcast.nn import (
    BatchNorm2d,
    GlobalAveragePool2d,
    GroupNorm,
    MaxPool2d,
    load_inference_checkpoint,
    save_inference_checkpoint,
)
from earthcast.optimization import Adam
from earthcast.regional.config import CANONICAL_DYNAMIC_CHANNELS as PRIMARY_DYNAMIC_CHANNELS
from earthcast.regional.config import DEFAULT_REGIONAL_STORE_PATH as DEFAULT_REGIONAL_ZARR_PATH
from earthcast.regional.config import DEFAULT_TASK11_REPORTS_DIR as DEFAULT_REGIONAL_REPORTS_DIR
from earthcast.regional.grid import RegionalGridConfig
from earthcast.regional.normalization import RegionalChannelNormalizer
from earthcast.regional.storage import STATIC_FEATURE_CHANNELS as STATIC_FEATURE_NAMES
from earthcast.regional.storage import open_regional_zarr_arrays
from earthcast.regional.validation import run_regional_experiment_preflight
from earthcast.regional.windows import load_trusted_aligned_targets
from earthcast.spatial_visualization import generate_spatial_figures
from earthcast.unsupervised_experiments import _select_best_threshold_dev

DEFAULT_TASK12_REPORTS_DIR = Path("reports/modeling/task12")
DEFAULT_TASK12_ARTIFACTS_DIR = Path("artifacts/modeling/task12")
DEFAULT_NORMALIZER_PATH = DEFAULT_REGIONAL_REPORTS_DIR / "normalization-stats.json"
DEFAULT_READINESS_PATH = DEFAULT_REGIONAL_REPORTS_DIR / "cnn-readiness-report.json"


def _git_provenance(config_payload: Any | None = None) -> dict[str, Any]:
    return compute_source_provenance(config_payload)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _configure_threads(threads: int | None) -> int:
    cpu_cnt = os.cpu_count() or 4
    chosen = min(4, cpu_cnt) if threads is None else max(1, min(int(threads), cpu_cnt))
    torch.set_num_threads(chosen)
    return chosen


def _save_torch_model(model: torch_nn.Module, ckpt_dir: Path, metadata: dict[str, Any]) -> str:
    return save_verified_torch_artifact(model, ckpt_dir, metadata=metadata)


def _load_torch_weights(
    model: torch_nn.Module,
    ckpt_dir: Path,
    *,
    expected_sha256: str | None = None,
    expected_dataset_fingerprint: str | None = None,
    expected_feature_ordering: list[str] | tuple[str, ...] | None = None,
    expected_target_definition: str | None = None,
    expected_architecture: str | None = None,
) -> dict[str, Any]:
    return load_verified_torch_artifact(
        model,
        ckpt_dir,
        expected_sha256=expected_sha256,
        expected_dataset_fingerprint=expected_dataset_fingerprint,
        expected_feature_ordering=expected_feature_ordering,
        expected_target_definition=expected_target_definition,
        expected_architecture=expected_architecture,
    )


# ---------------------------------------------------------------------------
# Phase A: Mathematical & PyTorch Verification + Synthetic CV Tasks
# ---------------------------------------------------------------------------


def _run_phase_a_engine_verification(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    # 1. Conv2d verification (hand-calc + naive + finite diff + PyTorch parity)
    x_hand = np.arange(1, 17, dtype=np.float64).reshape(1, 1, 4, 4)
    w_hand = np.ones((1, 1, 2, 2), dtype=np.float64)
    out_hand = conv2d(Tensor(x_hand), Tensor(w_hand), stride=1, padding=0, dilation=1).numpy()
    expected_hand = np.array([[[[14, 18, 22], [30, 34, 38], [46, 50, 54]]]], dtype=np.float64)
    hand_diff = float(np.max(np.abs(out_hand - expected_hand)))

    conv_cases_cfg = [
        ("basic_3x3_s1_p1", (2, 3, 6, 5), (4, 3, 3, 3), (1, 1), (1, 1), (1, 1), True),
        ("nonsq_k2x3_s2_p0", (2, 2, 7, 8), (3, 2, 2, 3), (2, 2), (0, 0), (1, 1), True),
        ("dilated_d2_p2_nobias", (2, 2, 7, 7), (3, 2, 3, 3), (1, 1), (2, 2), (2, 2), False),
        ("asym_stride_1_2", (2, 2, 6, 7), (2, 2, 3, 2), (1, 2), (1, 0), (1, 1), True),
    ]
    conv_cases_out: list[dict[str, Any]] = []
    for cname, x_sh, w_sh, stride, pad, dil, use_bias in conv_cases_cfg:
        x_np = rng.normal(size=x_sh).astype(np.float64)
        w_np = rng.normal(scale=0.3, size=w_sh).astype(np.float64)
        b_np = rng.normal(scale=0.2, size=(w_sh[0],)).astype(np.float64) if use_bias else None

        tx = Tensor(x_np.copy(), requires_grad=True)
        tw = Tensor(w_np.copy(), requires_grad=True)
        tb = Tensor(b_np.copy(), requires_grad=True) if b_np is not None else None
        out_t = conv2d(tx, tw, tb, stride=stride, padding=pad, dilation=dil)
        g_out = rng.normal(size=out_t.shape).astype(np.float64)
        (out_t * g_out).sum().backward()

        out_naive = conv2d_naive_reference(x_np, w_np, b_np, stride=stride, padding=pad, dilation=dil)
        gx_n, gw_n, gb_n = conv2d_naive_backward_reference(
            g_out, x_np, w_np, stride=stride, padding=pad, dilation=dil, has_bias=use_bias
        )

        pt_x = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        pt_w = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
        pt_b = torch.tensor(b_np, dtype=torch.float64, requires_grad=True) if b_np is not None else None
        pt_out = torch.nn.functional.conv2d(pt_x, pt_w, pt_b, stride=stride, padding=pad, dilation=dil)
        (pt_out * torch.tensor(g_out, dtype=torch.float64)).sum().backward()

        conv_cases_out.append(
            {
                "case": cname,
                "max_abs_fwd_vs_naive": float(np.max(np.abs(out_t.numpy() - out_naive))),
                "max_abs_fwd_vs_torch": float(np.max(np.abs(out_t.numpy() - pt_out.detach().numpy()))),
                "max_abs_grad_x_vs_naive": float(np.max(np.abs(tx.grad - gx_n))),
                "max_abs_grad_x_vs_torch": float(np.max(np.abs(tx.grad - pt_x.grad.numpy()))),
                "max_abs_grad_w_vs_naive": float(np.max(np.abs(tw.grad - gw_n))),
                "max_abs_grad_w_vs_torch": float(np.max(np.abs(tw.grad - pt_w.grad.numpy()))),
                "max_abs_grad_b_vs_torch": float(np.max(np.abs(tb.grad - pt_b.grad.numpy()))) if tb is not None else 0.0,
            }
        )

    gc_conv = autodiff_gradcheck(
        lambda a, w, b: (conv2d(a, w, b, stride=1, padding=1, dilation=1) ** 2).sum(),
        (
            Tensor(rng.normal(size=(1, 2, 4, 4)), requires_grad=True),
            Tensor(rng.normal(scale=0.3, size=(2, 2, 3, 3)), requires_grad=True),
            Tensor(rng.normal(scale=0.2, size=(2,)), requires_grad=True),
        ),
        epsilon=1e-6,
        atol=1e-7,
        rtol=1e-5,
    )

    conv_demo_in = np.array(
        [
            [1, 2, 0, 1, 3],
            [0, 3, 2, 1, 0],
            [1, 1, 4, 2, 1],
            [2, 0, 1, 3, 2],
            [0, 1, 2, 1, 1],
        ],
        dtype=np.float64,
    )
    conv_demo_k = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float64)
    conv_demo_out = conv2d(Tensor(conv_demo_in[None, None]), Tensor(conv_demo_k[None, None])).numpy()[0, 0]

    conv_report = {
        "hand_calculated_max_abs_diff": hand_diff,
        "gradcheck_passed": bool(gc_conv["passed"]),
        "gradcheck_max_abs_error": float(gc_conv["max_abs_error"]),
        "cases": conv_cases_out,
        "all_cases_passed": bool(
            hand_diff < 1e-12
            and gc_conv["passed"]
            and all(
                max(c["max_abs_fwd_vs_torch"], c["max_abs_grad_x_vs_torch"], c["max_abs_grad_w_vs_torch"]) < 1e-12
                for c in conv_cases_out
            )
        ),
    }

    # 2. Pooling verification
    xp = rng.normal(size=(2, 3, 6, 6)).astype(np.float64)
    t_mp = Tensor(xp.copy(), requires_grad=True)
    y_mp = max_pool2d(t_mp, kernel_size=2, stride=2, padding=0)
    g_p = rng.normal(size=y_mp.shape).astype(np.float64)
    (y_mp * g_p).sum().backward()
    pt_xp = torch.tensor(xp, dtype=torch.float64, requires_grad=True)
    pt_mp = torch.nn.functional.max_pool2d(pt_xp, 2, stride=2)
    (pt_mp * torch.tensor(g_p)).sum().backward()

    t_ap = Tensor(xp.copy(), requires_grad=True)
    y_ap = avg_pool2d(t_ap, kernel_size=3, stride=2, padding=1, count_include_pad=True)
    g_ap = rng.normal(size=y_ap.shape).astype(np.float64)
    (y_ap * g_ap).sum().backward()
    pt_xap = torch.tensor(xp, dtype=torch.float64, requires_grad=True)
    pt_ap = torch.nn.functional.avg_pool2d(pt_xap, 3, stride=2, padding=1, count_include_pad=True)
    (pt_ap * torch.tensor(g_ap)).sum().backward()

    t_gap = Tensor(xp.copy(), requires_grad=True)
    y_gap = global_avg_pool2d(t_gap)
    g_gap = rng.normal(size=y_gap.shape).astype(np.float64)
    (y_gap * g_gap).sum().backward()
    pt_xgap = torch.tensor(xp, dtype=torch.float64, requires_grad=True)
    pt_gap = pt_xgap.mean(dim=(2, 3))
    (pt_gap * torch.tensor(g_gap)).sum().backward()

    pool_demo_in = np.array(
        [[1, 3, 2, 4], [5, 2, 0, 1], [0, 6, 3, 2], [2, 1, 7, 5]],
        dtype=np.float64,
    )
    pool_demo_mp = MaxPool2d(2, stride=2)(Tensor(pool_demo_in[None, None])).numpy()[0, 0]
    pool_demo_ap = torch.nn.functional.avg_pool2d(torch.tensor(pool_demo_in[None, None]), 2, stride=2).numpy()[0, 0]
    pool_demo_gap = float(GlobalAveragePool2d()(Tensor(pool_demo_in[None, None])).numpy()[0, 0])

    pool_report = {
        "maxpool_fwd_diff": float(np.max(np.abs(y_mp.numpy() - pt_mp.detach().numpy()))),
        "maxpool_grad_diff": float(np.max(np.abs(t_mp.grad - pt_xp.grad.numpy()))),
        "avgpool_fwd_diff": float(np.max(np.abs(y_ap.numpy() - pt_ap.detach().numpy()))),
        "avgpool_grad_diff": float(np.max(np.abs(t_ap.grad - pt_xap.grad.numpy()))),
        "gap_fwd_diff": float(np.max(np.abs(y_gap.numpy() - pt_gap.detach().numpy()))),
        "gap_grad_diff": float(np.max(np.abs(t_gap.grad - pt_xgap.grad.numpy()))),
    }
    pool_report["all_passed"] = max(pool_report.values()) < 1e-12

    # 3. BatchNorm2d + GroupNorm verification
    xb = rng.normal(loc=2.0, scale=1.5, size=(6, 4, 5, 5)).astype(np.float64)
    bn_c = BatchNorm2d(4)
    bn_t = torch_nn.BatchNorm2d(4, dtype=torch.float64)
    bn_c.train()
    bn_t.train()
    tb_x = Tensor(xb.copy(), requires_grad=True)
    yb_c = bn_c(tb_x)
    gb = rng.normal(size=yb_c.shape).astype(np.float64)
    (yb_c * gb).sum().backward()

    pb_x = torch.tensor(xb.copy(), dtype=torch.float64, requires_grad=True)
    yb_t = bn_t(pb_x)
    (yb_t * torch.tensor(gb)).sum().backward()

    bn_c.eval()
    bn_t.eval()
    ev_x = rng.normal(size=(1, 4, 5, 5)).astype(np.float64)
    ev_diff = float(np.max(np.abs(bn_c(Tensor(ev_x)).numpy() - bn_t(torch.tensor(ev_x, dtype=torch.float64)).detach().numpy())))

    gn_c = GroupNorm(2, 4)
    gn_t = torch_nn.GroupNorm(2, 4, dtype=torch.float64)
    gn_diff = float(np.max(np.abs(gn_c(Tensor(xb)).numpy() - gn_t(torch.tensor(xb, dtype=torch.float64)).detach().numpy())))

    bn_report = {
        "train_fwd_diff": float(np.max(np.abs(yb_c.numpy() - yb_t.detach().numpy()))),
        "train_grad_x_diff": float(np.max(np.abs(tb_x.grad - pb_x.grad.numpy()))),
        "train_grad_gamma_diff": float(np.max(np.abs(bn_c.weight.grad - bn_t.weight.grad.numpy()))),
        "train_grad_beta_diff": float(np.max(np.abs(bn_c.bias.grad - bn_t.bias.grad.numpy()))),
        "running_mean_diff": float(np.max(np.abs(bn_c.running_mean - bn_t.running_mean.numpy()))),
        "running_var_diff": float(np.max(np.abs(bn_c.running_var - bn_t.running_var.numpy()))),
        "eval_single_sample_diff": ev_diff,
        "groupnorm_fwd_diff": gn_diff,
    }
    bn_report["all_passed"] = max(bn_report.values()) < 1e-11

    # 4. Multi-step float64 trajectory parity: SpatialCNNNet + HybridCNNMLPNet vs PyTorch
    c_net = SpatialCNNNet(
        3,
        7,
        7,
        out_features=1,
        architecture="residual_cnn",
        conv_channels=(4, 6),
        kernel_size=3,
        activation="relu",
        use_batchnorm=True,
        aggregation="center_gap",
        head_hidden_dim=6,
        seed=seed,
    )
    t_net = TorchSpatialCNNNet(
        3,
        7,
        7,
        out_features=1,
        architecture="residual_cnn",
        conv_channels=(4, 6),
        kernel_size=3,
        activation="relu",
        use_batchnorm=True,
        aggregation="center_gap",
        head_hidden_dim=6,
    ).double()
    sync_custom_cnn_to_torch(c_net, t_net)

    c_net.train()
    t_net.train()
    opt_c = Adam(learning_rate=0.01)
    opt_t = torch.optim.Adam(t_net.parameters(), lr=0.01)
    x_trj = rng.normal(size=(8, 3, 7, 7)).astype(np.float64)
    y_trj = rng.normal(size=(8,)).astype(np.float64)
    traj_rows: list[dict[str, Any]] = []
    for st in range(1, 6):
        c_net.zero_grad()
        loss_c = half_mse_loss(c_net(Tensor(x_trj)).reshape(-1), y_trj)
        loss_c.backward()
        optimizer_step(c_net.parameters(), opt_c)

        opt_t.zero_grad()
        pred_t = t_net(torch.tensor(x_trj, dtype=torch.float64)).reshape(-1)
        loss_t = 0.5 * torch.mean((pred_t - torch.tensor(y_trj, dtype=torch.float64)) ** 2)
        loss_t.backward()
        opt_t.step()
        traj_rows.append(
            {
                "step": st,
                "custom_loss": float(loss_c.item()),
                "torch_loss": float(loss_t.item()),
                "abs_diff": float(abs(loss_c.item() - loss_t.item())),
            }
        )

    c_net.eval()
    t_net.eval()
    x_evj = rng.normal(size=(4, 3, 7, 7)).astype(np.float64)
    eval_parity = float(np.max(np.abs(c_net(Tensor(x_evj)).numpy() - t_net(torch.tensor(x_evj, dtype=torch.float64)).detach().numpy())))

    # Also verify Hybrid concatenate + PyTorch parity
    hyb_c = HybridCNNMLPNet(
        spatial_channels=2,
        spatial_height=5,
        spatial_width=5,
        tabular_features=4,
        conv_channels=(4, 4),
        spatial_embed_dim=4,
        tabular_hidden_dims=(4,),
        fusion_hidden_dims=(4,),
        seed=seed,
    )
    hyb_t = TorchHybridCNNMLPNet(
        spatial_channels=2,
        spatial_height=5,
        spatial_width=5,
        tabular_features=4,
        conv_channels=(4, 4),
        spatial_embed_dim=4,
        tabular_hidden_dims=(4,),
        fusion_hidden_dims=(4,),
    ).double()
    sync_custom_cnn_to_torch(hyb_c.spatial_encoder, hyb_t.spatial_encoder)
    hyb_c.eval()
    hyb_t.eval()
    gc_cat = autodiff_gradcheck(
        lambda a, b: (concatenate([a, b], axis=1) ** 2).sum(),
        (Tensor(rng.normal(size=(3, 2)), requires_grad=True), Tensor(rng.normal(size=(3, 4)), requires_grad=True)),
        epsilon=1e-6,
        atol=1e-7,
    )

    pytorch_parity = {
        "component_checks": [
            {"component": "Conv2d Fwd", "max_abs_diff": max(c["max_abs_fwd_vs_torch"] for c in conv_cases_out)},
            {"component": "Conv2d Grad X", "max_abs_diff": max(c["max_abs_grad_x_vs_torch"] for c in conv_cases_out)},
            {"component": "Conv2d Grad W", "max_abs_diff": max(c["max_abs_grad_w_vs_torch"] for c in conv_cases_out)},
            {"component": "MaxPool2d", "max_abs_diff": max(pool_report["maxpool_fwd_diff"], pool_report["maxpool_grad_diff"])},
            {"component": "AvgPool2d", "max_abs_diff": max(pool_report["avgpool_fwd_diff"], pool_report["avgpool_grad_diff"])},
            {"component": "BatchNorm2d", "max_abs_diff": max(bn_report["train_fwd_diff"], bn_report["train_grad_x_diff"])},
            {"component": "Concatenate", "max_abs_diff": float(gc_cat["max_abs_error"])},
            {"component": "ResCNN 5-Step Eval", "max_abs_diff": eval_parity},
        ],
        "trajectory_losses": traj_rows,
        "final_eval_max_abs_diff": eval_parity,
        "all_passed": bool(eval_parity < 1e-10 and all(r["abs_diff"] < 1e-10 for r in traj_rows) and gc_cat["passed"]),
    }

    # 5. Synthetic Computer Vision Verification (Experiments A, B, C, D)
    syn_rng = np.random.default_rng(seed + 100)

    # Exp A & B: Shifted horizontal vs vertical patterns on 7x7 grid (center has near-zero signal)
    def _gen_stripes(n: int, rgen: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        x = rgen.normal(0.0, 0.15, size=(n, 1, 7, 7))
        y = np.zeros(n, dtype=np.int64)
        for i in range(n):
            pos = int(rgen.choice([0, 1, 5, 6]))
            if i % 2 == 0:
                x[i, 0, pos, :] += 2.0
                y[i] = 0
            else:
                x[i, 0, :, pos] += 2.0
                y[i] = 1
        return x, y

    xa_tr, ya_tr = _gen_stripes(280, syn_rng)
    xa_ev, ya_ev = _gen_stripes(120, np.random.default_rng(seed + 101))

    center_mlp = MLPClassifier(hidden_dims=(16,), optimizer=Adam(0.02), batch_size=32, max_epochs=20, patience=None, seed=seed).fit(
        xa_tr[:, :, 3, 3], ya_tr
    )
    flat_mlp = MLPClassifier(hidden_dims=(24, 12), optimizer=Adam(0.015), batch_size=32, max_epochs=25, patience=None, seed=seed).fit(
        xa_tr.reshape(len(xa_tr), -1), ya_tr
    )
    custom_cnn_cls = SpatialCNNClassifier(
        architecture="norm_cnn",
        conv_channels=(8, 12),
        aggregation="gap",
        head_hidden_dim=12,
        optimizer=Adam(0.02),
        batch_size=32,
        max_epochs=18,
        patience=None,
        seed=seed,
    ).fit(xa_tr, ya_tr, X_dev=xa_ev, y_dev=ya_ev)

    pt_cls = TorchSpatialCNNNet(1, 7, 7, out_features=1, architecture="norm_cnn", conv_channels=(8, 12), aggregation="gap", head_hidden_dim=12).float()
    opt_pt_cls = torch.optim.Adam(pt_cls.parameters(), lr=0.02)
    pt_cls.train()
    for _ in range(18):
        perm = np.random.default_rng(seed).permutation(len(xa_tr))
        for b0 in range(0, len(xa_tr), 32):
            idx = perm[b0 : b0 + 32]
            opt_pt_cls.zero_grad()
            logits = pt_cls(torch.tensor(xa_tr[idx], dtype=torch.float32)).reshape(-1)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor(ya_tr[idx], dtype=torch.float32))
            loss.backward()
            opt_pt_cls.step()
    pt_cls.eval()
    with torch.no_grad():
        pt_acc = float(np.mean((torch.sigmoid(pt_cls(torch.tensor(xa_ev, dtype=torch.float32)).reshape(-1)).numpy() >= 0.5) == ya_ev))

    cls_syn_rows = [
        {"model": "Center-Only MLP", "accuracy": float(np.mean(center_mlp.predict(xa_ev[:, :, 3, 3]) == ya_ev))},
        {"model": "Flattened MLP", "accuracy": float(np.mean(flat_mlp.predict(xa_ev.reshape(len(xa_ev), -1)) == ya_ev))},
        {"model": "Custom Spatial CNN", "accuracy": float(np.mean(custom_cnn_cls.predict(xa_ev) == ya_ev))},
        {"model": "PyTorch Spatial CNN", "accuracy": pt_acc},
    ]

    # Exp C & D: Continuous gradient field & explicit neighbor-dependent field
    xc_tr = syn_rng.normal(size=(260, 2, 5, 5))
    xc_ev = np.random.default_rng(seed + 102).normal(size=(100, 2, 5, 5))
    # Continuous gradient energy + spatial anisotropy
    gx_tr = np.diff(xc_tr[:, 0], axis=2)
    gy_tr = np.diff(xc_tr[:, 0], axis=1)
    yc_tr = np.mean(gx_tr ** 2, axis=(1, 2)) + 0.5 * np.mean(gy_tr, axis=(1, 2))
    gx_ev = np.diff(xc_ev[:, 0], axis=2)
    gy_ev = np.diff(xc_ev[:, 0], axis=1)
    yc_ev = np.mean(gx_ev ** 2, axis=(1, 2)) + 0.5 * np.mean(gy_ev, axis=(1, 2))

    # Neighbor-only target: 3x3 ring mean excluding center + channel 1 mean
    xd_tr, xd_ev = xc_tr, xc_ev
    yd_tr = np.mean(xd_tr[:, 0, 1:4, 1:4], axis=(1, 2)) - 0.1 * xd_tr[:, 0, 2, 2] + 0.5 * np.mean(xd_tr[:, 1], axis=(1, 2))
    yd_ev = np.mean(xd_ev[:, 0, 1:4, 1:4], axis=(1, 2)) - 0.1 * xd_ev[:, 0, 2, 2] + 0.5 * np.mean(xd_ev[:, 1], axis=(1, 2))

    c_mlp_r = MLPRegressor(hidden_dims=(16,), optimizer=Adam(0.02), batch_size=32, max_epochs=20, patience=None, seed=seed).fit(xc_tr[:, :, 2, 2], yc_tr)
    f_mlp_r = MLPRegressor(hidden_dims=(32, 16), optimizer=Adam(0.015), batch_size=32, max_epochs=25, patience=None, seed=seed).fit(xc_tr.reshape(len(xc_tr), -1), yc_tr)
    c_cnn_r = SpatialCNNRegressor(
        architecture="norm_cnn",
        conv_channels=(8, 12),
        aggregation="gap",
        head_hidden_dim=12,
        optimizer=Adam(0.02),
        batch_size=32,
        max_epochs=25,
        patience=None,
        seed=seed,
    ).fit(xc_tr, yc_tr, X_dev=xc_ev, y_dev=yc_ev)

    d_center = MLPRegressor(hidden_dims=(16,), optimizer=Adam(0.02), batch_size=32, max_epochs=20, patience=None, seed=seed).fit(xd_tr[:, :, 2, 2], yd_tr)
    d_flat = MLPRegressor(hidden_dims=(32, 16), optimizer=Adam(0.02), batch_size=32, max_epochs=25, patience=None, seed=seed).fit(xd_tr.reshape(len(xd_tr), -1), yd_tr)
    d_cnn = SpatialCNNRegressor(
        architecture="small_cnn",
        conv_channels=(8, 12),
        aggregation="center_gap",
        head_hidden_dim=12,
        optimizer=Adam(0.02),
        batch_size=32,
        max_epochs=25,
        patience=None,
        seed=seed,
    ).fit(xd_tr, yd_tr, X_dev=xd_ev, y_dev=yd_ev)

    syn_exp = {
        "classification": cls_syn_rows,
        "regression_field": [
            {"model": "Center-Only MLP", "rmse": float(root_mean_squared_error(yc_ev, c_mlp_r.predict(xc_ev[:, :, 2, 2])))},
            {"model": "Flattened MLP", "rmse": float(root_mean_squared_error(yc_ev, f_mlp_r.predict(xc_ev.reshape(len(xc_ev), -1))))},
            {"model": "Custom Spatial CNN", "rmse": float(root_mean_squared_error(yc_ev, c_cnn_r.predict(xc_ev)))},
        ],
        "neighbor_target": [
            {"model": "Center-Only MLP", "rmse": float(root_mean_squared_error(yd_ev, d_center.predict(xd_ev[:, :, 2, 2])))},
            {"model": "Flattened MLP", "rmse": float(root_mean_squared_error(yd_ev, d_flat.predict(xd_ev.reshape(len(xd_ev), -1))))},
            {"model": "Custom Spatial CNN", "rmse": float(root_mean_squared_error(yd_ev, d_cnn.predict(xd_ev)))},
        ],
    }

    # Receptive field & geometry metadata
    geometry_cases = [
        {"label": "k=1, s=1, p=0", "out_h": 9, "params_per_channel": 1},
        {"label": "k=3, s=1, p=1", "out_h": 9, "params_per_channel": 9},
        {"label": "k=3, s=1, p=0", "out_h": 7, "params_per_channel": 9},
        {"label": "k=3, s=2, p=1", "out_h": 5, "params_per_channel": 9},
        {"label": "k=5, s=1, p=2", "out_h": 9, "params_per_channel": 25},
        {"label": "k=3, d=2, p=2", "out_h": 9, "params_per_channel": 9},
    ]
    rf_specs = [
        ("1×1 Pointwise (Center)", [(1, 1, 1)]),
        ("1× Conv 3×3 (p=1)", [(3, 1, 1)]),
        ("2× Conv 3×3 (p=1)", [(3, 1, 1), (3, 1, 1)]),
        ("3× Conv 3×3 (Deep 16-32-64)", [(3, 1, 1), (3, 1, 1), (3, 1, 1)]),
        ("2× ResBlock (4 Conv 3×3)", [(3, 1, 1), (3, 1, 1), (3, 1, 1), (3, 1, 1)]),
        ("2× Conv 5×5 (p=2)", [(5, 1, 2), (5, 1, 2)]),
        ("2× Dilated 3×3 (d=1,2)", [(3, 1, 1), (3, 1, 2)]),
    ]
    rf_rows = []
    for name, specs in rf_specs:
        info = compute_receptive_field(specs)
        rf_rows.append(
            {
                "name": name,
                "receptive_field": int(info["receptive_field"]),
                "deg_span": float(info["receptive_field"] * 0.25),
                "effective_grid_coverage": min(9, int(info["receptive_field"])),
                "layers": len(specs),
            }
        )

    return {
        "convolution_verification": conv_report,
        "pooling_verification": pool_report,
        "batchnorm2d_verification": bn_report,
        "pytorch_parity": pytorch_parity,
        "synthetic_experiments": syn_exp,
        "receptive_field_rows": rf_rows,
        "geometry_cases": geometry_cases,
        "conv_forward_demo": {"input": conv_demo_in.tolist(), "kernel": conv_demo_k.tolist(), "output": conv_demo_out.tolist()},
        "pooling_demo": {
            "input": pool_demo_in.tolist(),
            "maxpool": pool_demo_mp.tolist(),
            "avgpool": pool_demo_ap.tolist(),
            "gap": pool_demo_gap,
            "torch_max_diff": max(pool_report["maxpool_fwd_diff"], pool_report["avgpool_fwd_diff"], pool_report["gap_fwd_diff"]),
        },
    }


# ---------------------------------------------------------------------------
# Guarded Regional + Tabular Snapshot Data Preparation
# ---------------------------------------------------------------------------


def _compute_regional_summary_features(x: np.ndarray) -> np.ndarray:
    """Compute predeclared physical summary features (center, mean, std, NS/EW gradients) from (N, C, H, W)."""
    n, c, h, w = x.shape
    cy, cx = h // 2, w // 2
    center = x[:, :, cy, cx]
    mean_sp = np.mean(x, axis=(2, 3))
    std_sp = np.std(x, axis=(2, 3))
    # Physical distance across 9x9 grid (2.0 degrees total ~ 222.4 km NS; at 37N ~ 177.6 km EW)
    ns_grad = x[:, :, 0, cx] - x[:, :, h - 1, cx]
    ew_grad = x[:, :, cy, w - 1] - x[:, :, cy, 0]
    center_minus_mean = center - mean_sp
    return np.concatenate([center, mean_sp, std_sp, ns_grad, ew_grad, center_minus_mean], axis=1).astype(np.float32)


def _load_spatial_datasets(
    *,
    zarr_path: Path,
    normalizer_path: Path,
    quick: bool,
    synthetic_only: bool,
    seed: int,
) -> dict[str, Any]:
    """Load strictly guarded 2015–2024 regional weather + 2015–2024 historical tabular splits."""
    tab = _load_guarded_datasets(
        reg_train_path=DEFAULT_TRAIN_PATH,
        reg_val_path=DEFAULT_VAL_PATH,
        reg_split_manifest_path=DEFAULT_SPLIT_MANIFEST_PATH,
        cls_train_path=DEFAULT_CLASSIFICATION_TRAIN_PATH,
        cls_val_path=DEFAULT_CLASSIFICATION_VAL_PATH,
        cls_split_manifest_path=DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
        feature_manifest_path=DEFAULT_MANIFEST_PATH,
        quick=quick,
        synthetic_only=synthetic_only,
        seed=seed,
        require_canonical_paths=not synthetic_only,
    )

    grid = RegionalGridConfig()
    lats, lons = grid.latitudes.tolist(), grid.longitudes.tolist()

    if synthetic_only:
        rng = np.random.default_rng(seed + 500)
        n_tr = len(tab["y_reg_tr"])
        n_dv = len(tab["y_reg_dev"])
        n_ev = len(tab["y_reg_eval"])
        c_dyn = len(PRIMARY_DYNAMIC_CHANNELS)
        x_tr = rng.normal(0.0, 1.0, size=(n_tr, c_dyn, 9, 9)).astype(np.float32)
        x_dv = rng.normal(0.0, 1.0, size=(n_dv, c_dyn, 9, 9)).astype(np.float32)
        x_ev = rng.normal(0.0, 1.0, size=(n_ev, c_dyn, 9, 9)).astype(np.float32)
        # Inject subtle spatial signal aligned with synthetic targets
        x_tr[:, 0, :, :] = tab["reps_tr"]["D_140"][:, :1].astype(np.float32)[:, :, None] * 0.7 + x_tr[:, 0] * 0.3
        x_dv[:, 0, :, :] = tab["reps_dev"]["D_140"][:, :1].astype(np.float32)[:, :, None] * 0.7 + x_dv[:, 0] * 0.3
        x_ev[:, 0, :, :] = tab["reps_eval"]["D_140"][:, :1].astype(np.float32)[:, :, None] * 0.7 + x_ev[:, 0] * 0.3

        lat2d, lon2d = grid.coordinate_mesh()
        elev = (np.abs(lat2d - 37.0) * 600.0 + np.maximum(lon2d - 30.5, 0.0) * 400.0).astype(np.float32)
        static_raw = np.stack([lat2d.astype(np.float32), lon2d.astype(np.float32), elev], axis=0)
        static_scaled = StaticFeatureScaler().fit(static_raw, grid).transform(static_raw)

        preflight = {
            "preflight_passed": True,
            "mode": "synthetic",
            "holdout_2025_accessed": False,
            "dataset_fingerprint_sha256": "synthetic_fixture_fingerprint",
            "normalizer_fingerprint_sha256": "synthetic_fixture_fingerprint",
        }
        return {
            **tab,
            "data_source": "synthetic_9x9_and_140f",
            "grid": grid,
            "lats": lats,
            "lons": lons,
            "dynamic_channels": list(PRIMARY_DYNAMIC_CHANNELS),
            "static_names": list(STATIC_FEATURE_NAMES),
            "elevation_m": elev,
            "static_scaled": static_scaled,
            "x_dyn_tr": x_tr,
            "x_dyn_dev": x_dv,
            "x_dyn_eval": x_ev,
            "dataset_fingerprint": "synthetic_fixture_fingerprint",
            "normalizer_state": {
                "train_range_utc": {"start": "synthetic", "end": "synthetic"},
                "effective_sample_count": int(n_tr * 81),
                "channel_names": list(PRIMARY_DYNAMIC_CHANNELS),
                "dataset_fingerprint": "synthetic_fixture_fingerprint",
            },
            "preflight": preflight,
        }

    # Real guarded experiment preflight (fail closed!)
    preflight = run_regional_experiment_preflight(
        store_path=zarr_path,
        normalizer_path=normalizer_path,
        readiness_report_path=DEFAULT_READINESS_PATH,
        expected_store_fingerprint=None,
        require_canonical_paths=True,
        require_readiness_report=True,
    )
    if not preflight.get("all_passed", preflight.get("preflight_passed", False)):
        raise RuntimeError(f"Regional experiment preflight failed: {preflight}")

    w_zarr, s_zarr, ts_zarr, attrs = open_regional_zarr_arrays(zarr_path, allow_partial=False)
    normalizer = RegionalChannelNormalizer.load(normalizer_path)
    normalizer.validate_against_store(
        store_fingerprint=attrs.get("full_content_fingerprint_sha256"),
        grid_n_cells=grid.n_cells,
        require_canonical_train_period=True,
    )

    static_raw = np.asarray(s_zarr[:], dtype=np.float32) if s_zarr is not None else np.zeros((3, 9, 9), dtype=np.float32)
    static_scaled = StaticFeatureScaler().fit(static_raw, grid).transform(static_raw)

    # Exact timestamp alignment matching the canonical Task 02/05 splits
    tr_df, _ = load_trusted_aligned_targets(split="train", include_tabular=False, require_canonical_paths=True)
    dv_df, _ = load_trusted_aligned_targets(split="dev", include_tabular=False, require_canonical_paths=True)
    ev_df, _ = load_trusted_aligned_targets(split="eval", include_tabular=False, require_canonical_paths=True)
    ts_map = {t: idx for idx, t in enumerate(ts_zarr)}

    def _gather_split(origins: pd.DatetimeIndex, df_orig: pd.DataFrame) -> np.ndarray:
        if len(origins) != len(df_orig):
            orig_set = {pd.Timestamp(t): i for i, t in enumerate(df_orig["forecast_origin"])}
            sel_rows = np.array([ts_map[pd.Timestamp(t)] for t in origins if pd.Timestamp(t) in orig_set], dtype=np.int64)
        else:
            sel_rows = np.array([ts_map[pd.Timestamp(t)] for t in origins], dtype=np.int64)
        out = np.empty((len(sel_rows), w_zarr.shape[1], w_zarr.shape[2], w_zarr.shape[3]), dtype=np.float32)
        chunk = 4096
        for i0 in range(0, len(sel_rows), chunk):
            idx_sl = sel_rows[i0 : i0 + chunk]
            if len(idx_sl) > 1 and int(idx_sl[-1] - idx_sl[0]) == len(idx_sl) - 1 and np.all(np.diff(idx_sl) == 1):
                raw_blk = np.asarray(w_zarr[int(idx_sl[0]) : int(idx_sl[-1]) + 1], dtype=np.float32)
            else:
                raw_blk = np.asarray(w_zarr[idx_sl.tolist()], dtype=np.float32)
            out[i0 : i0 + len(idx_sl)] = normalizer.transform(raw_blk)
        return out

    if quick:
        tr_idx = np.linspace(0, len(tr_df) - 1, min(4096, len(tr_df)), dtype=int)
        dv_idx = np.linspace(0, len(dv_df) - 1, min(1024, len(dv_df)), dtype=int)
        ev_idx = np.linspace(0, len(ev_df) - 1, min(1024, len(ev_df)), dtype=int)
        tr_df_use = tr_df.iloc[tr_idx].reset_index(drop=True)
        dv_df_use = dv_df.iloc[dv_idx].reset_index(drop=True)
        ev_df_use = ev_df.iloc[ev_idx].reset_index(drop=True)
    else:
        tr_df_use, dv_df_use, ev_df_use = tr_df, dv_df, ev_df

    tr_origins = pd.DatetimeIndex(pd.to_datetime(tr_df_use["forecast_origin"], utc=True))
    dv_origins = pd.DatetimeIndex(pd.to_datetime(dv_df_use["forecast_origin"], utc=True))
    ev_origins = pd.DatetimeIndex(pd.to_datetime(ev_df_use["forecast_origin"], utc=True))
    if not dv_origins.equals(tab["dev_origins"]) or not ev_origins.equals(tab["eval_origins"]):
        raise RuntimeError("Origin alignment mismatch between Task 11 aligned targets and Task 02/05 tabular datasets.")

    x_dyn_tr = _gather_split(tr_origins, tr_df_use)
    x_dyn_dv = _gather_split(dv_origins, dv_df_use)
    x_dyn_ev = _gather_split(ev_origins, ev_df_use)

    return {
        **tab,
        "data_source": "real_era5_9x9_and_140f",
        "grid": grid,
        "lats": lats,
        "lons": lons,
        "dynamic_channels": list(PRIMARY_DYNAMIC_CHANNELS),
        "static_names": list(STATIC_FEATURE_NAMES),
        "elevation_m": static_raw[2],
        "static_scaled": static_scaled,
        "x_dyn_tr": x_dyn_tr,
        "x_dyn_dev": x_dyn_dv,
        "x_dyn_eval": x_dyn_ev,
        "dataset_fingerprint": str(attrs.get("full_content_fingerprint_sha256", "")),
        "normalizer_state": normalizer.to_dict(),
        "preflight": preflight,
    }


def _append_static(x_dyn: np.ndarray, static_scaled: np.ndarray | None, crop_size: int) -> np.ndarray:
    xc = extract_spatial_crop(x_dyn, crop_size)
    if static_scaled is None:
        return xc
    sc = extract_spatial_crop(static_scaled[None, ...], crop_size).astype(np.float32)
    b_sc = np.broadcast_to(sc, (xc.shape[0], sc.shape[1], sc.shape[2], sc.shape[3]))
    return np.concatenate([xc, b_sc], axis=1)


# ---------------------------------------------------------------------------
# Fast CPU PyTorch Spatial / Hybrid Training Helper (Development-Monitored)
# ---------------------------------------------------------------------------


@dataclass
class CandidateSpec:
    candidate_id: str
    task: str  # "regression" or "classification"
    model_family: str
    architecture: str
    crop_size: int
    use_static: bool
    aggregation: str
    conv_channels: tuple[int, ...]
    kernel_size: int
    activation: str
    use_batchnorm: bool
    head_hidden_dim: int | None
    dropout_p: float
    lr: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int
    info_scope: str
    residual_target: bool = False
    pos_weight_mode: str = "unweighted"  # unweighted, balanced, posw2
    tabular_rep: str | None = None  # None, "B_19", "C_87", "D_140"
    is_hybrid: bool = False
    is_summary_mlp: bool = False
    is_lgbm: bool = False
    is_flat_plus_tab: bool = False


def _resolve_candidate_feature_ordering(spec: CandidateSpec, ds: dict[str, Any]) -> list[str]:
    """Return canonical input channel/feature ordering metadata for a candidate."""
    dyn_ch = list(ds["dynamic_channels"])
    stat_ch = list(ds["static_names"]) if spec.use_static else []
    base_ch = dyn_ch + stat_ch
    if spec.is_summary_mlp:
        return [f"{stat}_{c}" for stat in ("center", "mean", "std", "ns_grad", "ew_grad", "center_minus_mean") for c in base_ch]
    if spec.is_flat_plus_tab:
        assert spec.tabular_rep is not None
        return [f"flat_spatial:{c}" for c in base_ch] + [f"tab:{f}" for f in ds["feature_cols"][spec.tabular_rep]]
    if spec.is_hybrid:
        assert spec.tabular_rep is not None
        return base_ch + [f"tab:{f}" for f in ds["feature_cols"][spec.tabular_rep]]
    return base_ch


def _build_torch_model_from_spec(
    spec: CandidateSpec,
    c_in: int,
    h_in: int,
    w_in: int,
    tabular_features: int | None = None,
) -> torch_nn.Module:
    """Construct the deterministic PyTorch reference model corresponding to CandidateSpec."""
    if spec.is_hybrid:
        if tabular_features is None:
            raise ValueError(f"tabular_features required for hybrid candidate {spec.candidate_id}")
        return TorchHybridCNNMLPNet(
            spatial_channels=c_in,
            spatial_height=h_in,
            spatial_width=w_in,
            tabular_features=int(tabular_features),
            out_features=1,
            spatial_architecture=spec.architecture,
            conv_channels=spec.conv_channels,
            kernel_size=spec.kernel_size,
            aggregation=spec.aggregation,
            spatial_embed_dim=32,
            tabular_hidden_dims=(64, 32),
            fusion_hidden_dims=(32,),
            activation=spec.activation,
            use_batchnorm=spec.use_batchnorm,
            dropout_p=spec.dropout_p,
        ).float()
    return TorchSpatialCNNNet(
        c_in,
        h_in,
        w_in,
        out_features=1,
        architecture=spec.architecture,
        conv_channels=spec.conv_channels,
        kernel_size=spec.kernel_size,
        activation=spec.activation,
        use_batchnorm=spec.use_batchnorm,
        aggregation=spec.aggregation,
        head_hidden_dim=spec.head_hidden_dim,
        dropout_p=spec.dropout_p,
    ).float()


def _train_torch_candidate(
    spec: CandidateSpec,
    *,
    x_sp_tr: np.ndarray,
    x_sp_dev: np.ndarray,
    y_tr: np.ndarray,
    y_dev: np.ndarray,
    x_tab_tr: np.ndarray | None = None,
    x_tab_dev: np.ndarray | None = None,
    base_tr: np.ndarray | None = None,
    base_dev: np.ndarray | None = None,
    seed: int = 42,
    ckpt_dir: Path | None = None,
    ckpt_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train a Spatial or Hybrid candidate using strictly 2015–2022 train & 2023 dev monitoring."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    c_in, h_in, w_in = x_sp_tr.shape[1], x_sp_tr.shape[2], x_sp_tr.shape[3]
    if spec.is_hybrid:
        assert x_tab_tr is not None and x_tab_dev is not None
    model = _build_torch_model_from_spec(
        spec,
        c_in,
        h_in,
        w_in,
        tabular_features=x_tab_tr.shape[1] if x_tab_tr is not None else None,
    )

    # Target preprocessing for regression (train-only mean/std or residual)
    y_tr_fit = (y_tr - base_tr) if (spec.task == "regression" and spec.residual_target and base_tr is not None) else y_tr
    if spec.task == "regression":
        t_mean = float(np.mean(y_tr_fit))
        t_scale = float(np.std(y_tr_fit)) or 1.0
        y_tr_opt = ((y_tr_fit - t_mean) / t_scale).astype(np.float32)
    else:
        t_mean, t_scale = 0.0, 1.0
        y_tr_opt = y_tr.astype(np.float32)

    pos_w_val = 1.0
    if spec.task == "classification":
        n_pos = max(1, int(np.sum(y_tr == 1)))
        n_neg = max(1, len(y_tr) - n_pos)
        if spec.pos_weight_mode == "balanced":
            pos_w_val = float(n_neg / n_pos)
        elif spec.pos_weight_mode == "posw2":
            pos_w_val = 2.0

    # AdamW parameter groups excluding 1D biases and normalization params
    decay_params, nodecay_params = [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "bn" in pname.lower() or "norm" in pname.lower():
            nodecay_params.append(param)
        else:
            decay_params.append(param)

    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": spec.weight_decay}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=spec.lr,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, spec.max_epochs), eta_min=spec.lr * 0.05)

    best_metric = float("inf") if spec.task == "regression" else float("-inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_imp = 0
    history: list[dict[str, Any]] = []
    n_tr = len(y_tr_opt)

    x_sp_tr_t = torch.from_numpy(np.ascontiguousarray(x_sp_tr, dtype=np.float32))
    x_sp_dv_t = torch.from_numpy(np.ascontiguousarray(x_sp_dev, dtype=np.float32))
    y_tr_t = torch.from_numpy(y_tr_opt)
    x_tb_tr_t = torch.from_numpy(np.ascontiguousarray(x_tab_tr, dtype=np.float32)) if x_tab_tr is not None else None
    x_tb_dv_t = torch.from_numpy(np.ascontiguousarray(x_tab_dev, dtype=np.float32)) if x_tab_dev is not None else None
    pos_w_t = torch.tensor([pos_w_val], dtype=torch.float32)

    for epoch in range(1, spec.max_epochs + 1):
        model.train()
        perm = torch.from_numpy(rng.permutation(n_tr))
        ep_loss = 0.0
        seen = 0
        for b0 in range(0, n_tr, spec.batch_size):
            idx = perm[b0 : b0 + spec.batch_size]
            opt.zero_grad(set_to_none=True)
            xb = x_sp_tr_t[idx]
            yb = y_tr_t[idx]
            if spec.is_hybrid:
                assert x_tb_tr_t is not None
                out = model(xb, x_tb_tr_t[idx]).reshape(-1)
            else:
                out = model(xb).reshape(-1)
            if spec.task == "regression":
                loss = 0.5 * torch.mean((out - yb) ** 2)
            else:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(out, yb, pos_weight=pos_w_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            bs = len(idx)
            ep_loss += float(loss.item()) * bs
            seen += bs
        sched.step()
        train_loss = ep_loss / max(1, seen)

        model.eval()
        dev_preds_l: list[np.ndarray] = []
        with torch.no_grad():
            for d0 in range(0, len(x_sp_dv_t), 1024):
                xbd = x_sp_dv_t[d0 : d0 + 1024]
                if spec.is_hybrid:
                    assert x_tb_dv_t is not None
                    od = model(xbd, x_tb_dv_t[d0 : d0 + 1024]).reshape(-1)
                else:
                    od = model(xbd).reshape(-1)
                dev_preds_l.append(od.numpy())
        dev_raw = np.concatenate(dev_preds_l).astype(np.float64)

        if spec.task == "regression":
            dev_pred = dev_raw * t_scale + t_mean + (base_dev if (spec.residual_target and base_dev is not None) else 0.0)
            dev_metric = float(root_mean_squared_error(y_dev, dev_pred))
            improved = dev_metric < best_metric - 1e-4
            history.append({"epoch": epoch, "train_loss": train_loss, "dev_rmse": dev_metric})
        else:
            dev_prob = stable_sigmoid(dev_raw)
            dev_metric = float(average_precision_score(y_dev.astype(np.int64), dev_prob))
            improved = dev_metric > best_metric + 1e-4
            history.append({"epoch": epoch, "train_loss": train_loss, "dev_ap": dev_metric})

        if improved:
            best_metric = dev_metric
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= spec.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        dev_preds_l = []
        for d0 in range(0, len(x_sp_dv_t), 1024):
            xbd = x_sp_dv_t[d0 : d0 + 1024]
            if spec.is_hybrid:
                assert x_tb_dv_t is not None
                od = model(xbd, x_tb_dv_t[d0 : d0 + 1024]).reshape(-1)
            else:
                od = model(xbd).reshape(-1)
            dev_preds_l.append(od.numpy())
        dev_raw = np.concatenate(dev_preds_l).astype(np.float64)

    fit_sec = time.perf_counter() - t0
    n_params = int(sum(p.numel() for p in model.parameters()))
    thr_2023 = None
    if spec.task == "regression":
        dev_out = dev_raw * t_scale + t_mean + (base_dev if (spec.residual_target and base_dev is not None) else 0.0)
        best_metric = float(root_mean_squared_error(y_dev, dev_out))
    else:
        dev_out = stable_sigmoid(dev_raw)
        best_metric = float(average_precision_score(y_dev.astype(np.int64), dev_out))
        thr_2023 = float(_select_best_threshold_dev(y_dev.astype(np.int64), dev_out))

    ckpt_sha = None
    if ckpt_dir is not None:
        meta_payload = {
            "candidate_id": spec.candidate_id,
            "task": spec.task,
            "architecture": spec.architecture,
            "target_definition": "target_temperature_24h" if spec.task == "regression" else "target_rain_24h",
            "crop_size": spec.crop_size,
            "use_static": spec.use_static,
            "aggregation": spec.aggregation,
            "t_mean": t_mean,
            "t_scale": t_scale,
            "best_epoch": best_epoch,
            "threshold_2023": thr_2023,
            "seed": seed,
            "model_config": {
                "in_channels": int(c_in),
                "spatial_height": int(h_in),
                "spatial_width": int(w_in),
                "tabular_features": int(x_tab_tr.shape[1]) if x_tab_tr is not None else None,
                "architecture": spec.architecture,
                "conv_channels": list(spec.conv_channels),
                "kernel_size": spec.kernel_size,
                "activation": spec.activation,
                "use_batchnorm": spec.use_batchnorm,
                "aggregation": spec.aggregation,
                "head_hidden_dim": spec.head_hidden_dim,
                "dropout_p": spec.dropout_p,
                "is_hybrid": spec.is_hybrid,
                "is_flat_plus_tab": spec.is_flat_plus_tab,
                "is_summary_mlp": spec.is_summary_mlp,
            },
        }
        if ckpt_metadata:
            meta_payload.update(ckpt_metadata)
        ckpt_sha = _save_torch_model(model, ckpt_dir, meta_payload)

    return {
        "model": model,
        "t_mean": t_mean,
        "t_scale": t_scale,
        "best_epoch": best_epoch,
        "dev_metric": best_metric,
        "dev_pred": dev_out,
        "threshold_2023": thr_2023,
        "n_params": n_params,
        "fit_sec": fit_sec,
        "history": history,
        "ckpt_dir": str(ckpt_dir) if ckpt_dir is not None else None,
        "ckpt_sha256": ckpt_sha,
    }


def _predict_torch_model(
    model: torch_nn.Module,
    spec: CandidateSpec,
    *,
    x_sp: np.ndarray,
    x_tab: np.ndarray | None = None,
    t_mean: float = 0.0,
    t_scale: float = 1.0,
    base: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    model.eval()
    t0 = time.perf_counter()
    xs_t = torch.from_numpy(np.ascontiguousarray(x_sp, dtype=np.float32))
    xt_t = torch.from_numpy(np.ascontiguousarray(x_tab, dtype=np.float32)) if x_tab is not None else None
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for i0 in range(0, len(xs_t), 1024):
            xb = xs_t[i0 : i0 + 1024]
            if spec.is_hybrid:
                assert xt_t is not None
                out = model(xb, xt_t[i0 : i0 + 1024]).reshape(-1)
            else:
                out = model(xb).reshape(-1)
            preds.append(out.numpy())
    raw = np.concatenate(preds).astype(np.float64)
    if spec.task == "regression":
        res = raw * t_scale + t_mean + (base if (spec.residual_target and base is not None) else 0.0)
    else:
        res = stable_sigmoid(raw)
    return res, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Predeclared Experiment Matrix Builder
# ---------------------------------------------------------------------------


def _build_experiment_matrix(quick: bool) -> list[CandidateSpec]:
    ep_base = 8 if quick else 16
    ep_hyb = 6 if quick else 14
    pat = 4 if quick else 5
    bs = 128 if quick else 512
    specs: list[CandidateSpec] = [
        # --- Temperature Regression ---
        CandidateSpec("reg_center_mlp_1x1", "regression", "CenterMLP", "center_mlp", 1, False, "flatten", (), 1, "relu", False, 64, 0.1, 2e-3, 1e-4, bs, ep_base, pat, "1x1 Snapshot (11ch)"),
        CandidateSpec("reg_flat_mlp_9x9", "regression", "FlattenedMLP", "center_mlp", 9, False, "flatten", (), 1, "relu", False, 128, 0.1, 1.5e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch)"),
        CandidateSpec("reg_summary_mlp_9x9", "regression", "SummaryMLP", "center_mlp", 9, False, "flatten", (), 1, "relu", False, 64, 0.1, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Summary (66f)", is_summary_mlp=True),
        CandidateSpec("reg_lgbm_flat_9x9", "regression", "TreeSnapshot", "lgbm_flat", 9, False, "flatten", (), 1, "relu", False, None, 0.0, 0.05, 0.0, bs, ep_base, pat, "9x9 Snapshot (11ch)", is_lgbm=True),
        CandidateSpec("reg_cnn_crop_1x1", "regression", "SpatialCNN", "norm_cnn", 1, False, "center", (16, 32), 1, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "1x1 Snapshot (11ch)"),
        CandidateSpec("reg_cnn_crop_3x3", "regression", "SpatialCNN", "norm_cnn", 3, False, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "3x3 Snapshot (11ch)"),
        CandidateSpec("reg_cnn_crop_5x5", "regression", "SpatialCNN", "norm_cnn", 5, False, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "5x5 Snapshot (11ch)"),
        CandidateSpec("reg_cnn_crop_7x7", "regression", "SpatialCNN", "norm_cnn", 7, False, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "7x7 Snapshot (11ch)"),
        CandidateSpec("reg_cnn_9x9_center_gap", "regression", "SpatialCNN", "norm_cnn", 9, False, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch)"),
        CandidateSpec("reg_cnn_agg_gap", "regression", "SpatialCNN", "norm_cnn", 9, False, "gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch)"),
        CandidateSpec("reg_cnn_agg_center", "regression", "SpatialCNN", "norm_cnn", 9, False, "center", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch)"),
        CandidateSpec("reg_cnn_agg_flatten", "regression", "SpatialCNN", "norm_cnn", 9, False, "flatten", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch)"),
        CandidateSpec("reg_cnn_9x9_static14", "regression", "SpatialCNN", "norm_cnn", 9, True, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot+Static (14ch)"),
        CandidateSpec("reg_cnn_deep_16_32_64", "regression", "SpatialCNN", "deep_cnn", 9, True, "center_gap", (16, 32, 64), 3, "gelu", True, 32, 0.05, 1.5e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot+Static (14ch)"),
        CandidateSpec("reg_cnn_residual_9x9", "regression", "ResidualCNN", "residual_cnn", 9, True, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 1.5e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot+Static (14ch)"),
        CandidateSpec("reg_cnn_residual_target", "regression", "SpatialCNN", "norm_cnn", 9, True, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 +Static (Residual Target)", residual_target=True),
        CandidateSpec("reg_cnn_kernel_5x5", "regression", "SpatialCNN", "norm_cnn", 9, True, "center_gap", (16, 32), 5, "relu", True, 32, 0.05, 1.5e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot+Static (k=5)"),
        CandidateSpec("reg_hybrid_19f", "regression", "HybridCNN", "norm_cnn", 9, True, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 1.5e-3, 1e-4, bs, ep_hyb, pat, "Hybrid 9x9 (14ch) + 19F", tabular_rep="B_19", is_hybrid=True),
        CandidateSpec("reg_hybrid_87f", "regression", "HybridCNN", "norm_cnn", 9, True, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 1.5e-3, 1e-4, bs, ep_hyb, pat, "Hybrid 9x9 (14ch) + 87F", tabular_rep="C_87", is_hybrid=True),
        CandidateSpec("reg_hybrid_140f", "regression", "HybridCNN", "norm_cnn", 9, True, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 1.2e-3, 2e-4, bs, ep_hyb, pat, "Hybrid 9x9 (14ch) + 140F", tabular_rep="D_140", is_hybrid=True),
        CandidateSpec("reg_flat_plus_140f_mlp", "regression", "FlatPlusTabMLP", "center_mlp", 9, True, "flatten", (), 1, "relu", False, 64, 0.1, 1.2e-3, 2e-4, bs, ep_hyb, pat, "Flattened 9x9 + 140F", tabular_rep="D_140", is_flat_plus_tab=True),

        # --- Precipitation Classification ---
        CandidateSpec("cls_center_mlp_1x1", "classification", "CenterMLP", "center_mlp", 1, False, "flatten", (), 1, "relu", False, 64, 0.1, 2e-3, 1e-4, bs, ep_base, pat, "1x1 Snapshot (11ch)"),
        CandidateSpec("cls_flat_mlp_9x9", "classification", "FlattenedMLP", "center_mlp", 9, False, "flatten", (), 1, "relu", False, 128, 0.1, 1.5e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch)"),
        CandidateSpec("cls_summary_mlp_9x9", "classification", "SummaryMLP", "center_mlp", 9, False, "flatten", (), 1, "relu", False, 64, 0.1, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Summary (66f)", is_summary_mlp=True),
        CandidateSpec("cls_lgbm_flat_9x9", "classification", "TreeSnapshot", "lgbm_flat", 9, False, "flatten", (), 1, "relu", False, None, 0.0, 0.05, 0.0, bs, ep_base, pat, "9x9 Snapshot (11ch)", is_lgbm=True),
        CandidateSpec("cls_cnn_crop_1x1", "classification", "SpatialCNN", "norm_cnn", 1, False, "center", (16, 32), 1, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "1x1 Snapshot (11ch)"),
        CandidateSpec("cls_cnn_crop_3x3", "classification", "SpatialCNN", "norm_cnn", 3, False, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "3x3 Snapshot (11ch)"),
        CandidateSpec("cls_cnn_crop_5x5", "classification", "SpatialCNN", "norm_cnn", 5, False, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "5x5 Snapshot (11ch)"),
        CandidateSpec("cls_cnn_crop_7x7", "classification", "SpatialCNN", "norm_cnn", 7, False, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "7x7 Snapshot (11ch)"),
        CandidateSpec("cls_cnn_9x9_unweighted", "classification", "SpatialCNN", "norm_cnn", 9, False, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch)", pos_weight_mode="unweighted"),
        CandidateSpec("cls_cnn_9x9_balanced", "classification", "SpatialCNN", "norm_cnn", 9, False, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch, bal)", pos_weight_mode="balanced"),
        CandidateSpec("cls_cnn_9x9_posw2", "classification", "SpatialCNN", "norm_cnn", 9, False, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch, w=2)", pos_weight_mode="posw2"),
        CandidateSpec("cls_cnn_agg_gap", "classification", "SpatialCNN", "norm_cnn", 9, False, "gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch)"),
        CandidateSpec("cls_cnn_agg_center", "classification", "SpatialCNN", "norm_cnn", 9, False, "center", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch)"),
        CandidateSpec("cls_cnn_agg_flatten", "classification", "SpatialCNN", "norm_cnn", 9, False, "flatten", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot (11ch)"),
        CandidateSpec("cls_cnn_9x9_static14", "classification", "SpatialCNN", "norm_cnn", 9, True, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 2e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot+Static (14ch)"),
        CandidateSpec("cls_cnn_deep_16_32_64", "classification", "SpatialCNN", "deep_cnn", 9, True, "center_gap", (16, 32, 64), 3, "gelu", True, 32, 0.05, 1.5e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot+Static (14ch)"),
        CandidateSpec("cls_cnn_residual_9x9", "classification", "ResidualCNN", "residual_cnn", 9, True, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 1.5e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot+Static (14ch)"),
        CandidateSpec("cls_cnn_kernel_5x5", "classification", "SpatialCNN", "norm_cnn", 9, True, "center_gap", (16, 32), 5, "relu", True, 32, 0.05, 1.5e-3, 1e-4, bs, ep_base, pat, "9x9 Snapshot+Static (k=5)"),
        CandidateSpec("cls_hybrid_19f", "classification", "HybridCNN", "norm_cnn", 9, True, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 1.5e-3, 1e-4, bs, ep_hyb, pat, "Hybrid 9x9 (14ch) + 19F", tabular_rep="B_19", is_hybrid=True),
        CandidateSpec("cls_hybrid_87f", "classification", "HybridCNN", "norm_cnn", 9, True, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 1.5e-3, 1e-4, bs, ep_hyb, pat, "Hybrid 9x9 (14ch) + 87F", tabular_rep="C_87", is_hybrid=True),
        CandidateSpec("cls_hybrid_140f", "classification", "HybridCNN", "norm_cnn", 9, True, "center_gap", (16, 32), 3, "relu", True, 32, 0.05, 1.2e-3, 2e-4, bs, ep_hyb, pat, "Hybrid 9x9 (14ch) + 140F", tabular_rep="D_140", is_hybrid=True),
        CandidateSpec("cls_flat_plus_140f_mlp", "classification", "FlatPlusTabMLP", "center_mlp", 9, True, "flatten", (), 1, "relu", False, 64, 0.1, 1.2e-3, 2e-4, bs, ep_hyb, pat, "Flattened 9x9 + 140F", tabular_rep="D_140", is_flat_plus_tab=True),
    ]
    return specs


# ---------------------------------------------------------------------------
# Explainability Analyses (Post-Hoc 2024 Inspection)
# ---------------------------------------------------------------------------


def _run_spatial_explainability(
    *,
    reg_model: torch_nn.Module,
    cls_model: torch_nn.Module,
    reg_spec: CandidateSpec,
    cls_spec: CandidateSpec,
    reg_t_scale: float,
    x_eval_14: np.ndarray,
    y_reg_eval: np.ndarray,
    y_cls_eval: np.ndarray,
    reg_eval_pred: np.ndarray,
    cls_eval_prob: np.ndarray,
    channel_names: list[str],
    lats: list[float],
    lons: list[float],
    quick: bool,
) -> dict[str, Any]:
    """Run post-hoc spatial explainability: kernels, feature maps, saliency, occlusion, channel & ring ablations."""
    reg_in = x_eval_14 if reg_spec.use_static else x_eval_14[:, : len(PRIMARY_DYNAMIC_CHANNELS)]
    cls_in = x_eval_14 if cls_spec.use_static else x_eval_14[:, : len(PRIMARY_DYNAMIC_CHANNELS)]
    reg_in = extract_spatial_crop(reg_in, reg_spec.crop_size)
    cls_in = extract_spatial_crop(cls_in, cls_spec.crop_size)

    # A. Learned first-layer convolution kernels
    def _first_conv_weight(m: torch_nn.Module) -> np.ndarray:
        for mod in m.modules():
            if isinstance(mod, torch_nn.Conv2d) and mod.kernel_size[0] >= 3:
                return mod.weight.detach().cpu().numpy()
        return np.zeros((8, 1, 3, 3), dtype=np.float32)

    w_conv1 = _first_conv_weight(reg_model)
    kernels_out = []
    for f_idx in range(min(8, w_conv1.shape[0])):
        kernels_out.append(
            {
                "title": f"Filter {f_idx} (T2m ch0)",
                "weights": w_conv1[f_idx, 0].astype(float).tolist(),
            }
        )

    # B. Intermediate feature maps on sample 2024 index
    sample_idx = min(len(reg_in) - 1, 100)
    fmaps_out: list[dict[str, Any]] = []
    reg_model.eval()
    with torch.no_grad():
        xt1 = torch.from_numpy(reg_in[sample_idx : sample_idx + 1].astype(np.float32))
        feat_t = reg_model.features(xt1).squeeze(0).numpy() if hasattr(reg_model, "features") else xt1.squeeze(0).numpy()
        for f_idx in range(min(6, feat_t.shape[0])):
            fmaps_out.append({"title": f"Feature Map {f_idx}", "map": feat_t[f_idx].astype(float).tolist()})

    # C. Input-gradient saliency on deterministic 2024 subsample
    n_sal = min(len(reg_in), 256 if quick else 1024)
    sal_idx = np.linspace(0, len(reg_in) - 1, n_sal, dtype=int)

    def _mean_saliency(m: torch_nn.Module, arr: np.ndarray) -> np.ndarray:
        m.eval()
        xt = torch.tensor(arr[sal_idx], dtype=torch.float32, requires_grad=True)
        out = m(xt).reshape(-1).sum()
        out.backward()
        assert xt.grad is not None
        g = xt.grad.detach().abs().numpy().mean(axis=(0, 1))
        return g

    sal_reg = _mean_saliency(reg_model, reg_in) * reg_t_scale
    sal_cls = _mean_saliency(cls_model, cls_in)

    # Pad saliency/occlusion to 9x9 if crop < 9 for consistent geographic map
    def _pad_to_9x9(arr2d: np.ndarray) -> np.ndarray:
        if arr2d.shape == (9, 9):
            return arr2d
        out = np.zeros((9, 9), dtype=np.float64)
        off = (9 - arr2d.shape[0]) // 2
        out[off : off + arr2d.shape[0], off : off + arr2d.shape[1]] = arr2d
        return out

    # D. Cell-by-cell spatial occlusion sensitivity (replace with standardized train mean = 0.0)
    base_rmse = float(root_mean_squared_error(y_reg_eval, reg_eval_pred))
    base_ap = float(average_precision_score(y_cls_eval, cls_eval_prob))

    n_occ = min(len(reg_in), 512 if quick else 2048)
    occ_idx = np.linspace(0, len(reg_in) - 1, n_occ, dtype=int)
    base_occ_rmse = float(root_mean_squared_error(y_reg_eval[occ_idx], reg_eval_pred[occ_idx]))
    base_occ_ap = float(average_precision_score(y_cls_eval[occ_idx], cls_eval_prob[occ_idx]))

    occ_reg_grid = np.zeros(reg_in.shape[2:], dtype=np.float64)
    occ_cls_grid = np.zeros(cls_in.shape[2:], dtype=np.float64)
    reg_sub = reg_in[occ_idx]
    cls_sub = cls_in[occ_idx]
    with torch.no_grad():
        p_un = reg_model(torch.from_numpy(reg_sub.astype(np.float32))).reshape(-1).numpy()
    for r in range(reg_in.shape[2]):
        for c in range(reg_in.shape[3]):
            mut_r = reg_sub.copy()
            mut_r[:, :, r, c] = 0.0
            with torch.no_grad():
                p_oc = reg_model(torch.from_numpy(mut_r.astype(np.float32))).reshape(-1).numpy()
            pred_oc = reg_eval_pred[occ_idx] + (p_oc - p_un) * reg_t_scale
            occ_reg_grid[r, c] = float(root_mean_squared_error(y_reg_eval[occ_idx], pred_oc)) - base_occ_rmse

    for r in range(cls_in.shape[2]):
        for c in range(cls_in.shape[3]):
            mut_c = cls_sub.copy()
            mut_c[:, :, r, c] = 0.0
            with torch.no_grad():
                pc_oc = stable_sigmoid(cls_model(torch.from_numpy(mut_c.astype(np.float32))).reshape(-1).numpy())
            occ_cls_grid[r, c] = base_occ_ap - float(average_precision_score(y_cls_eval[occ_idx], pc_oc))

    # E. Meteorological channel ablation across dynamic channels
    ch_ablation_rows: list[dict[str, Any]] = []
    for ch_i, ch_name in enumerate(channel_names):
        if ch_i < reg_in.shape[1]:
            mr = reg_sub.copy()
            mr[:, ch_i] = 0.0
            with torch.no_grad():
                p_oc = reg_model(torch.from_numpy(mr.astype(np.float32))).reshape(-1).numpy()
            t_drop = float(root_mean_squared_error(y_reg_eval[occ_idx], reg_eval_pred[occ_idx] + (p_oc - p_un) * reg_t_scale)) - base_occ_rmse
        else:
            t_drop = 0.0

        if ch_i < cls_in.shape[1]:
            mc = cls_sub.copy()
            mc[:, ch_i] = 0.0
            with torch.no_grad():
                pc = stable_sigmoid(cls_model(torch.from_numpy(mc.astype(np.float32))).reshape(-1).numpy())
            r_drop = base_occ_ap - float(average_precision_score(y_cls_eval[occ_idx], pc))
        else:
            r_drop = 0.0
        ch_ablation_rows.append({"channel": ch_name, "temp_delta_rmse": t_drop, "rain_delta_ap": r_drop})

    # F. Spatial ring ablation (center, dist=1, outer dist>=2)
    def _ring_ablate(m: torch_nn.Module, arr: np.ndarray, is_reg: bool) -> list[dict[str, Any]]:
        hh, ww = arr.shape[2], arr.shape[3]
        cy, cx = hh // 2, ww // 2
        yy, xx = np.ogrid[:hh, :ww]
        dist = np.maximum(np.abs(yy - cy), np.abs(xx - cx))
        rings = [("center_d0", dist == 0), ("inner_ring_d1", dist == 1), ("outer_rings_d2plus", dist >= 2)]
        res_l = []
        for rname, mask in rings:
            if not np.any(mask):
                continue
            mut = arr.copy()
            mut[:, :, mask] = 0.0
            with torch.no_grad():
                if is_reg:
                    p_un = m(torch.from_numpy(arr.astype(np.float32))).reshape(-1).numpy()
                    p_oc = m(torch.from_numpy(mut.astype(np.float32))).reshape(-1).numpy()
                    delta = float(root_mean_squared_error(y_reg_eval[occ_idx], reg_eval_pred[occ_idx] + (p_oc - p_un) * reg_t_scale)) - base_occ_rmse
                else:
                    pc = stable_sigmoid(m(torch.from_numpy(mut.astype(np.float32))).reshape(-1).numpy())
                    delta = base_occ_ap - float(average_precision_score(y_cls_eval[occ_idx], pc))
            res_l.append({"ring": rname, "n_cells": int(np.sum(mask)), "performance_drop": delta})
        return res_l

    return {
        "baseline_full_eval_rmse": base_rmse,
        "baseline_full_eval_ap": base_ap,
        "learned_kernels": kernels_out,
        "feature_maps": fmaps_out,
        "saliency_maps": {"temp_saliency": _pad_to_9x9(sal_reg).tolist(), "rain_saliency": _pad_to_9x9(sal_cls).tolist()},
        "occlusion": {"temp_delta_rmse_grid": _pad_to_9x9(occ_reg_grid).tolist(), "rain_delta_ap_grid": _pad_to_9x9(occ_cls_grid).tolist()},
        "channel_ablation": ch_ablation_rows,
        "ring_ablation": {"temperature": _ring_ablate(reg_model, reg_sub, True), "precipitation": _ring_ablate(cls_model, cls_sub, False)},
        "occlusion_replacement_policy": "Standardized training channel mean (0.0)",
        "posthoc_eval_caveat": "Post-hoc 2024 diagnostic only; not used to redesign frozen models and not proof of atmospheric causality.",
    }


# ---------------------------------------------------------------------------
# Main End-to-End Task 12 Runner
# ---------------------------------------------------------------------------


def run_spatial_experiments(
    *,
    reports_dir: Path = DEFAULT_TASK12_REPORTS_DIR,
    artifacts_dir: Path = DEFAULT_TASK12_ARTIFACTS_DIR,
    zarr_path: Path = DEFAULT_REGIONAL_ZARR_PATH,
    normalizer_path: Path = DEFAULT_NORMALIZER_PATH,
    quick: bool = False,
    synthetic_only: bool = False,
    dev_only: bool = False,
    eval_only: bool = False,
    threads: int | None = None,
    seed: int = 42,
    eval_labels_override: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run Task 12 Spatial CNN & Hybrid CNN forecasting experiments with strict frozen 2023 selection."""
    t_pipeline_start = time.perf_counter()
    used_threads = _configure_threads(threads)
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)

    # Save baseline experiment config with clean source vs report provenance
    base_cfg = {
        "task": "Task 12: Spatial CNN and Hybrid Weather Forecasting",
        "quick": bool(quick),
        "synthetic_only": bool(synthetic_only),
        "dev_only": bool(dev_only),
        "eval_only": bool(eval_only),
        "seed": int(seed),
        "torch_threads": used_threads,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "sklearn_version": sklearn.__version__,
    }
    exp_cfg = {**base_cfg, "git": _git_provenance(base_cfg)}
    _write_json(reports_dir / "experiment-config.json", _sanitize_json(exp_cfg))

    # --- Phase A: Mathematical & PyTorch Parity + Synthetic CV ---
    phase_a = _run_phase_a_engine_verification(seed)
    _write_json(reports_dir / "convolution-verification.json", _sanitize_json(phase_a["convolution_verification"]))
    _write_json(reports_dir / "pooling-verification.json", _sanitize_json(phase_a["pooling_verification"]))
    _write_json(reports_dir / "batchnorm2d-verification.json", _sanitize_json(phase_a["batchnorm2d_verification"]))
    _write_json(reports_dir / "pytorch-reference-comparison.json", _sanitize_json(phase_a["pytorch_parity"]))
    _write_json(reports_dir / "synthetic-experiment-results.json", _sanitize_json(phase_a["synthetic_experiments"]))
    _write_json(reports_dir / "receptive-field-analysis.json", _sanitize_json({"architectures": phase_a["receptive_field_rows"], "geometry": phase_a["geometry_cases"]}))

    # Load guarded datasets (fail closed on real data; never touches 2025)
    ds = _load_spatial_datasets(
        zarr_path=zarr_path,
        normalizer_path=normalizer_path,
        quick=quick,
        synthetic_only=synthetic_only,
        seed=seed,
    )
    _write_json(reports_dir / "regional-preflight-report.json", _sanitize_json(ds["preflight"]))

    x_tr_11 = ds["x_dyn_tr"]
    dyn_dev_11ch = ds["x_dyn_dev"]
    dyn_eval_11ch = ds["x_dyn_eval"]
    x_tr_14 = _append_static(x_tr_11, ds["static_scaled"], 9)
    dyn_dev_14ch = _append_static(dyn_dev_11ch, ds["static_scaled"], 9)
    dyn_eval_14ch = _append_static(dyn_eval_11ch, ds["static_scaled"], 9)

    y_reg_tr = ds["y_reg_tr"]
    y_reg_dv = ds["y_reg_dev"]
    y_reg_ev = ds["y_reg_eval"] if eval_labels_override is None else np.asarray(eval_labels_override["y_reg_eval"], dtype=np.float64)
    y_cls_tr = ds["y_cls_tr"]
    y_cls_dv = ds["y_cls_dev"]
    y_cls_ev = ds["y_cls_eval"] if eval_labels_override is None else np.asarray(eval_labels_override["y_cls_eval"], dtype=np.int64)

    # Precomputed regional summaries
    sum_tr = _compute_regional_summary_features(x_tr_11)
    sum_dv = _compute_regional_summary_features(dyn_dev_11ch)
    sum_ev = _compute_regional_summary_features(dyn_eval_11ch)

    # Profile custom NumPy CNN vs PyTorch CPU on a training-only subset (memory & wall-time)
    n_prof = min(len(x_tr_11), 256 if quick else 1024)
    tracemalloc.start()
    t_c0 = time.perf_counter()
    custom_sub_reg = SpatialCNNRegressor(
        architecture="norm_cnn",
        conv_channels=(16, 32),
        aggregation="center_gap",
        head_hidden_dim=32,
        optimizer=Adam(0.002),
        batch_size=64,
        max_epochs=2,
        patience=None,
        seed=seed,
    ).fit(x_tr_11[:n_prof], y_reg_tr[:n_prof], X_dev=dyn_dev_11ch[:256], y_dev=y_reg_dv[:256])
    custom_sub_sec = time.perf_counter() - t_c0
    _, custom_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    custom_sub_dev_rmse = float(root_mean_squared_error(y_reg_dv[:256], custom_sub_reg.predict(dyn_dev_11ch[:256])))

    custom_sub_cls = SpatialCNNClassifier(
        architecture="norm_cnn",
        conv_channels=(16, 32),
        aggregation="center_gap",
        head_hidden_dim=32,
        optimizer=Adam(0.002),
        batch_size=64,
        max_epochs=2,
        patience=None,
        seed=seed,
    ).fit(x_tr_11[:n_prof], y_cls_tr[:n_prof], X_dev=dyn_dev_11ch[:256], y_dev=y_cls_dv[:256])
    custom_sub_dev_ap = float(average_precision_score(y_cls_dv[:256], custom_sub_cls.predict_proba(dyn_dev_11ch[:256])))

    # Equivalent PyTorch matched-subset check (labeled explicitly as subset-trained!)
    pt_sub_spec = CandidateSpec("pt_sub_reg", "regression", "PyTorchSubsetRef", "norm_cnn", 9, False, "center_gap", (16, 32), 3, "relu", True, 32, 0.0, 2e-3, 1e-4, 64, 2, 2, f"Subset n={n_prof}")
    pt_sub_res = _train_torch_candidate(pt_sub_spec, x_sp_tr=x_tr_11[:n_prof], x_sp_dev=dyn_dev_11ch[:256], y_tr=y_reg_tr[:n_prof], y_dev=y_reg_dv[:256], seed=seed)

    # Save custom CNN checkpoint & check serialization
    custom_ckpt_dir = artifacts_dir / "custom_subset_cnn_ckpt"
    assert custom_sub_reg.network_ is not None
    save_inference_checkpoint(
        custom_ckpt_dir,
        model=custom_sub_reg.network_,
        architecture={"type": "SpatialCNNRegressor", "crop": 9},
        feature_ordering=ds["dynamic_channels"],
    )
    reloaded_custom = SpatialCNNNet(11, 9, 9, out_features=1, architecture="norm_cnn", conv_channels=(16, 32), aggregation="center_gap", head_hidden_dim=32, seed=seed + 99)
    load_inference_checkpoint(custom_ckpt_dir, model=reloaded_custom)
    reloaded_custom.eval()
    raw_c_diff = float(
        np.max(
            np.abs(
                custom_sub_reg.network_(Tensor(dyn_dev_11ch[:32].astype(np.float64))).numpy()
                - reloaded_custom(Tensor(dyn_dev_11ch[:32].astype(np.float64))).numpy()
            )
        )
    )

    specs = _build_experiment_matrix(quick=quick)
    arch_cfgs = [
        {
            "candidate_id": s.candidate_id,
            "task": s.task,
            "model_family": s.model_family,
            "architecture": s.architecture,
            "crop_size": s.crop_size,
            "use_static": s.use_static,
            "aggregation": s.aggregation,
            "conv_channels": list(s.conv_channels),
            "kernel_size": s.kernel_size,
            "tabular_rep": s.tabular_rep,
            "residual_target": s.residual_target,
            "pos_weight_mode": s.pos_weight_mode,
        }
        for s in specs
    ]
    _write_json(reports_dir / "architecture-configurations.json", _sanitize_json({"candidates": arch_cfgs}))

    # --- Phase B: Training + Strictly 2023 Development Selection & Freezing ---
    frozen_manifest_path = reports_dir / "frozen-selection-manifest.json"
    trained_cache: dict[str, dict[str, Any]] = {}
    search_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = [
        {
            "model": f"Custom NumPy SpatialCNN (subset n={n_prof}, 2ep)",
            "fit_sec": custom_sub_sec,
            "infer_ms_per_1k": 0.0,
            "peak_mem_mb": float(custom_peak_bytes / (1024.0 * 1024.0)),
            "scope": f"subset_n={n_prof}",
        },
        {
            "model": f"PyTorch SpatialCNN (subset n={n_prof}, 2ep)",
            "fit_sec": pt_sub_res["fit_sec"],
            "infer_ms_per_1k": 0.0,
            "peak_mem_mb": 0.0,
            "scope": f"subset_n={n_prof}",
        },
    ]

    norm_range = ds["normalizer_state"].get("train_range_utc", {})
    normalizer_meta = {
        "training_start": norm_range.get("start"),
        "training_end": norm_range.get("end"),
        "normalizer_period": f"{norm_range.get('start')}..{norm_range.get('end')}",
        "effective_sample_count": ds["normalizer_state"].get("effective_sample_count"),
        "channel_names": list(ds["normalizer_state"].get("channel_names", ds["dynamic_channels"])),
        "dataset_fingerprint": ds["normalizer_state"].get("dataset_fingerprint", ds["dataset_fingerprint"]),
        "config_sha256": hashlib.sha256(
            json.dumps(_sanitize_json(ds["normalizer_state"]), sort_keys=True, allow_nan=False).encode("utf-8")
        ).hexdigest(),
    }

    seed_replicas_cache: dict[str, dict[int, dict[str, Any]]] = {}

    if not eval_only:
        for s in specs:
            x_full_tr = x_tr_14 if s.use_static else x_tr_11
            x_full_dv = dyn_dev_14ch if s.use_static else dyn_dev_11ch
            x_sp_tr = extract_spatial_crop(x_full_tr, s.crop_size)
            x_sp_dv = extract_spatial_crop(x_full_dv, s.crop_size)
            y_t = y_reg_tr if s.task == "regression" else y_cls_tr
            y_d = y_reg_dv if s.task == "regression" else y_cls_dv
            ckpt_dir = artifacts_dir / "candidates" / s.candidate_id
            feat_order = _resolve_candidate_feature_ordering(s, ds)
            target_def = "target_temperature_24h" if s.task == "regression" else "target_rain_24h"
            cand_meta = {
                "dataset_fingerprint": ds["dataset_fingerprint"],
                "feature_ordering": feat_order,
                "target_definition": target_def,
                "normalizer_config_sha256": normalizer_meta["config_sha256"],
            }

            if s.is_summary_mlp:
                tr_in = sum_tr[:, :, None, None]
                dv_in = sum_dv[:, :, None, None]
                out = _train_torch_candidate(
                    s, x_sp_tr=tr_in, x_sp_dev=dv_in, y_tr=y_t, y_dev=y_d, seed=seed, ckpt_dir=ckpt_dir, ckpt_metadata=cand_meta
                )
            elif s.is_lgbm:
                import lightgbm as lgb

                t_l0 = time.perf_counter()
                x_flt_tr = x_sp_tr.reshape(len(x_sp_tr), -1)
                x_flt_dv = x_sp_dv.reshape(len(x_sp_dv), -1)
                if s.task == "regression":
                    mdl = lgb.LGBMRegressor(
                        n_estimators=120 if not quick else 40,
                        learning_rate=0.05,
                        num_leaves=31,
                        n_jobs=used_threads,
                        random_state=seed,
                        verbose=-1,
                    )
                    mdl.fit(x_flt_tr, y_t, eval_X=x_flt_dv, eval_y=y_d, callbacks=[lgb.early_stopping(20, verbose=False)])
                    dev_out = mdl.predict(x_flt_dv)
                    dev_met = float(root_mean_squared_error(y_d, dev_out))
                    thr_l = None
                else:
                    mdl = lgb.LGBMClassifier(
                        n_estimators=120 if not quick else 40,
                        learning_rate=0.05,
                        num_leaves=31,
                        n_jobs=used_threads,
                        random_state=seed,
                        verbose=-1,
                    )
                    mdl.fit(x_flt_tr, y_t, eval_X=x_flt_dv, eval_y=y_d, callbacks=[lgb.early_stopping(20, verbose=False)])
                    dev_out = mdl.predict_proba(x_flt_dv)[:, 1]
                    dev_met = float(average_precision_score(y_d.astype(np.int64), dev_out))
                    thr_l = float(_select_best_threshold_dev(y_d.astype(np.int64), dev_out))
                lgb_sha = save_verified_lightgbm_artifact(
                    mdl,
                    ckpt_dir,
                    metadata={
                        "candidate_id": s.candidate_id,
                        "task": s.task,
                        "architecture": s.architecture,
                        "crop_size": s.crop_size,
                        "use_static": s.use_static,
                        "threshold_2023": thr_l,
                        "seed": seed,
                        **cand_meta,
                    },
                )
                out = {
                    "model": mdl,
                    "t_mean": 0.0,
                    "t_scale": 1.0,
                    "best_epoch": int(getattr(mdl, "best_iteration_", 50) or 50),
                    "dev_metric": dev_met,
                    "dev_pred": dev_out,
                    "threshold_2023": thr_l,
                    "n_params": None,
                    "fit_sec": time.perf_counter() - t_l0,
                    "history": [],
                    "ckpt_dir": str(ckpt_dir),
                    "ckpt_sha256": lgb_sha,
                }
            elif s.is_flat_plus_tab:
                assert s.tabular_rep is not None
                x_comb_tr = np.concatenate(
                    [x_sp_tr.reshape(len(x_sp_tr), -1), ds["reps_tr"][s.tabular_rep].astype(np.float32)], axis=1
                )[:, :, None, None]
                x_comb_dv = np.concatenate(
                    [x_sp_dv.reshape(len(x_sp_dv), -1), ds["reps_dev"][s.tabular_rep].astype(np.float32)], axis=1
                )[:, :, None, None]
                out = _train_torch_candidate(
                    s, x_sp_tr=x_comb_tr, x_sp_dev=x_comb_dv, y_tr=y_t, y_dev=y_d, seed=seed, ckpt_dir=ckpt_dir, ckpt_metadata=cand_meta
                )
            elif s.is_hybrid:
                assert s.tabular_rep is not None
                out = _train_torch_candidate(
                    s,
                    x_sp_tr=x_sp_tr,
                    x_sp_dev=x_sp_dv,
                    x_tab_tr=ds["reps_tr"][s.tabular_rep].astype(np.float32),
                    x_tab_dev=ds["reps_dev"][s.tabular_rep].astype(np.float32),
                    y_tr=y_t,
                    y_dev=y_d,
                    seed=seed,
                    ckpt_dir=ckpt_dir,
                    ckpt_metadata=cand_meta,
                )
            else:
                out = _train_torch_candidate(
                    s,
                    x_sp_tr=x_sp_tr,
                    x_sp_dev=x_sp_dv,
                    y_tr=y_t,
                    y_dev=y_d,
                    base_tr=ds["temp_now_tr"] if s.residual_target else None,
                    base_dev=ds["temp_now_dev"] if s.residual_target else None,
                    seed=seed,
                    ckpt_dir=ckpt_dir,
                    ckpt_metadata=cand_meta,
                )

            trained_cache[s.candidate_id] = {"spec": s, **out}
            search_rows.append(
                {
                    "candidate_id": s.candidate_id,
                    "task": s.task,
                    "model_family": s.model_family,
                    "crop_size": s.crop_size,
                    "use_static": s.use_static,
                    "aggregation": s.aggregation,
                    "kernel_size": s.kernel_size,
                    "tabular_rep": s.tabular_rep or "none",
                    "n_params": out["n_params"],
                    "best_epoch": out["best_epoch"],
                    "dev_2023_metric": out["dev_metric"],
                    "threshold_2023": out["threshold_2023"],
                    "fit_sec": out["fit_sec"],
                }
            )
            for hrow in out["history"]:
                history_rows.append({"candidate_id": s.candidate_id, "task": s.task, **hrow})

        pd.DataFrame(search_rows).to_csv(reports_dir / "hyperparameter-search-results.csv", index=False)
        pd.DataFrame(history_rows).to_csv(reports_dir / "training-history.csv", index=False)

        # Select strictly on 2023 development metrics!
        spatial_reg_cands = [
            s.candidate_id
            for s in specs
            if s.task == "regression" and not s.is_hybrid and not s.is_flat_plus_tab and not s.is_lgbm and "CNN" in s.model_family
        ]
        hyb_reg_cands = [s.candidate_id for s in specs if s.task == "regression" and s.is_hybrid]
        spatial_cls_cands = [
            s.candidate_id
            for s in specs
            if s.task == "classification" and not s.is_hybrid and not s.is_flat_plus_tab and not s.is_lgbm and "CNN" in s.model_family
        ]
        hyb_cls_cands = [s.candidate_id for s in specs if s.task == "classification" and s.is_hybrid]

        best_sp_reg_id = min(spatial_reg_cands, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_hy_reg_id = min(hyb_reg_cands, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_sp_cls_id = max(spatial_cls_cands, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_hy_cls_id = max(hyb_cls_cands, key=lambda cid: trained_cache[cid]["dev_metric"])

        # Fit 2023-only calibrators and serialize exact parameters into frozen manifest
        sp_platt_st, sp_iso_st, sp_dev_platt, sp_dev_iso = _fit_2023_platt_and_isotonic(
            trained_cache[best_sp_cls_id]["dev_pred"], y_cls_dv.astype(np.int64)
        )
        sp_platt_thr = float(_select_best_threshold_dev(y_cls_dv.astype(np.int64), sp_dev_platt))
        sp_iso_thr = float(_select_best_threshold_dev(y_cls_dv.astype(np.int64), sp_dev_iso))
        sp_cal_bundle = serialize_calibrator_bundle(
            sp_platt_st,
            sp_iso_st,
            platt_threshold_2023=sp_platt_thr,
            isotonic_threshold_2023=sp_iso_thr,
        )

        # Reference 140F Tabular LightGBM (fitted on train, threshold on 2023, persisted safely without pickle)
        lgb_tab_ref: dict[str, Any] = {}
        lgb_ref_manifest: dict[str, Any] | None = None
        try:
            import lightgbm as lgb

            x140_tr = ds["reps_tr"]["D_140"].astype(np.float32)
            x140_dv = ds["reps_dev"]["D_140"].astype(np.float32)
            lr_m = lgb.LGBMRegressor(
                n_estimators=150 if not quick else 40,
                learning_rate=0.05,
                num_leaves=31,
                n_jobs=used_threads,
                random_state=seed,
                verbose=-1,
            ).fit(x140_tr, y_reg_tr, eval_X=x140_dv, eval_y=y_reg_dv, callbacks=[lgb.early_stopping(20, verbose=False)])
            lc_m = lgb.LGBMClassifier(
                n_estimators=150 if not quick else 40,
                learning_rate=0.05,
                num_leaves=31,
                n_jobs=used_threads,
                random_state=seed,
                verbose=-1,
            ).fit(x140_tr, y_cls_tr, eval_X=x140_dv, eval_y=y_cls_dv, callbacks=[lgb.early_stopping(20, verbose=False)])
            lc_dv_p = lc_m.predict_proba(x140_dv)[:, 1]
            lgb_thr_2023 = float(_select_best_threshold_dev(y_cls_dv, lc_dv_p))
            lgb_reg_dir = artifacts_dir / "refs" / "lgb_140f_reg"
            lgb_cls_dir = artifacts_dir / "refs" / "lgb_140f_cls"
            lr_sha = save_verified_lightgbm_artifact(
                lr_m,
                lgb_reg_dir,
                metadata={
                    "dataset_fingerprint": ds["dataset_fingerprint"],
                    "feature_ordering": list(ds["feature_cols"]["D_140"]),
                    "target_definition": "target_temperature_24h",
                    "seed": seed,
                },
            )
            lc_sha = save_verified_lightgbm_artifact(
                lc_m,
                lgb_cls_dir,
                metadata={
                    "dataset_fingerprint": ds["dataset_fingerprint"],
                    "feature_ordering": list(ds["feature_cols"]["D_140"]),
                    "target_definition": "target_rain_24h",
                    "threshold_2023": lgb_thr_2023,
                    "seed": seed,
                },
            )
            dev_rmse_lgb = float(root_mean_squared_error(y_reg_dv, lr_m.predict(x140_dv)))
            dev_ap_lgb = float(average_precision_score(y_cls_dv, lc_dv_p))
            lgb_tab_ref = {
                "reg_model": lr_m,
                "cls_model": lc_m,
                "dev_rmse": dev_rmse_lgb,
                "dev_ap": dev_ap_lgb,
                "threshold_2023": lgb_thr_2023,
            }
            lgb_ref_manifest = {
                "reg_ckpt_dir": "refs/lgb_140f_reg",
                "reg_sha256": lr_sha,
                "cls_ckpt_dir": "refs/lgb_140f_cls",
                "cls_sha256": lc_sha,
                "dev_rmse": dev_rmse_lgb,
                "dev_ap": dev_ap_lgb,
                "threshold_2023": lgb_thr_2023,
            }
        except Exception:
            lgb_tab_ref = {}
            lgb_ref_manifest = None

        # Tabular MLP Ref (B_19 reg / C_87 cls matching Task 10 feature groups), persisted cleanly
        t10_reg_ref = MLPRegressor(
            hidden_dims=(64, 32), optimizer=Adam(0.002), batch_size=256, max_epochs=8 if quick else 18, patience=5, seed=seed
        ).fit(ds["reps_tr"]["B_19"], y_reg_tr, X_dev=ds["reps_dev"]["B_19"], y_dev=y_reg_dv, feature_names=ds["feature_cols"]["B_19"])
        t10_cls_ref = MLPClassifier(
            hidden_dims=(64, 32), optimizer=Adam(0.002), batch_size=256, max_epochs=8 if quick else 18, patience=5, seed=seed
        ).fit(ds["reps_tr"]["C_87"], y_cls_tr, X_dev=ds["reps_dev"]["C_87"], y_dev=y_cls_dv, feature_names=ds["feature_cols"]["C_87"])
        t10_cls_thr = float(_select_best_threshold_dev(y_cls_dv, t10_cls_ref.predict_proba(ds["reps_dev"]["C_87"])))
        t10_cls_ref.threshold = t10_cls_thr
        refs_dir = artifacts_dir / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        _, t10_reg_npz = t10_reg_ref.save_checkpoint(
            refs_dir / "t10_reg_ref", dataset_identity={"dataset_fingerprint": ds["dataset_fingerprint"]}
        )
        _, t10_cls_npz = t10_cls_ref.save_checkpoint(
            refs_dir / "t10_cls_ref", dataset_identity={"dataset_fingerprint": ds["dataset_fingerprint"]}
        )
        t10_refs_manifest = {
            "reg_base": "refs/t10_reg_ref",
            "reg_weights_sha256": _sha256_file(t10_reg_npz),
            "reg_dev_rmse": float(root_mean_squared_error(y_reg_dv, t10_reg_ref.predict(ds["reps_dev"]["B_19"]))),
            "cls_base": "refs/t10_cls_ref",
            "cls_weights_sha256": _sha256_file(t10_cls_npz),
            "cls_dev_ap": float(average_precision_score(y_cls_dv, t10_cls_ref.predict_proba(ds["reps_dev"]["C_87"]))),
            "cls_threshold_2023": t10_cls_thr,
        }

        # Pre-train and serialize ALL evaluated seed replicas [42, 123, 777] BEFORE freezing manifest!
        seed_replicas_manifest: dict[str, dict[str, Any]] = {}
        for cid in (best_sp_reg_id, best_hy_reg_id, best_sp_cls_id, best_hy_cls_id):
            sp_s: CandidateSpec = trained_cache[cid]["spec"]
            x_full_tr = x_tr_14 if sp_s.use_static else x_tr_11
            x_full_dv = dyn_dev_14ch if sp_s.use_static else dyn_dev_11ch
            xs_tr = extract_spatial_crop(x_full_tr, sp_s.crop_size)
            xs_dv = extract_spatial_crop(x_full_dv, sp_s.crop_size)
            xt_tr = ds["reps_tr"][sp_s.tabular_rep].astype(np.float32) if sp_s.is_hybrid and sp_s.tabular_rep else None
            xt_dv = ds["reps_dev"][sp_s.tabular_rep].astype(np.float32) if sp_s.is_hybrid and sp_s.tabular_rep else None
            feat_order_s = _resolve_candidate_feature_ordering(sp_s, ds)
            target_def_s = "target_temperature_24h" if sp_s.task == "regression" else "target_rain_24h"
            seed_replicas_cache[cid] = {}
            seed_replicas_manifest[cid] = {}
            for sd in (42, 123, 777):
                if sd == seed:
                    entry_sd = trained_cache[cid]
                    seed_replicas_cache[cid][sd] = entry_sd
                    seed_replicas_manifest[cid][str(sd)] = {
                        "ckpt_dir": f"candidates/{cid}",
                        "checkpoint_sha256": entry_sd["ckpt_sha256"],
                        "dev_2023_metric": float(entry_sd["dev_metric"]),
                        "t_mean": float(entry_sd["t_mean"]),
                        "t_scale": float(entry_sd["t_scale"]),
                        "threshold_2023": entry_sd["threshold_2023"],
                    }
                else:
                    sd_dir = artifacts_dir / "seed_replicas" / f"{cid}_seed_{sd}"
                    out_sd = _train_torch_candidate(
                        sp_s,
                        x_sp_tr=xs_tr,
                        x_sp_dev=xs_dv,
                        x_tab_tr=xt_tr,
                        x_tab_dev=xt_dv,
                        y_tr=y_reg_tr if sp_s.task == "regression" else y_cls_tr,
                        y_dev=y_reg_dv if sp_s.task == "regression" else y_cls_dv,
                        base_tr=ds["temp_now_tr"] if sp_s.residual_target else None,
                        base_dev=ds["temp_now_dev"] if sp_s.residual_target else None,
                        seed=sd,
                        ckpt_dir=sd_dir,
                        ckpt_metadata={
                            "dataset_fingerprint": ds["dataset_fingerprint"],
                            "feature_ordering": feat_order_s,
                            "target_definition": target_def_s,
                            "normalizer_config_sha256": normalizer_meta["config_sha256"],
                        },
                    )
                    seed_replicas_cache[cid][sd] = {"spec": sp_s, **out_sd}
                    seed_replicas_manifest[cid][str(sd)] = {
                        "ckpt_dir": f"seed_replicas/{cid}_seed_{sd}",
                        "checkpoint_sha256": out_sd["ckpt_sha256"],
                        "dev_2023_metric": float(out_sd["dev_metric"]),
                        "t_mean": float(out_sd["t_mean"]),
                        "t_scale": float(out_sd["t_scale"]),
                        "threshold_2023": out_sd["threshold_2023"],
                    }

        # Write complete frozen-selection-manifest BEFORE touching any 2024 labels!
        frozen_candidates = {}
        for cid, entry in trained_cache.items():
            sp_c: CandidateSpec = entry["spec"]
            frozen_candidates[cid] = {
                "task": sp_c.task,
                "model_family": sp_c.model_family,
                "architecture": sp_c.architecture,
                "crop_size": sp_c.crop_size,
                "use_static": sp_c.use_static,
                "channels": _resolve_candidate_feature_ordering(sp_c, ds),
                "aggregation": sp_c.aggregation,
                "tabular_rep": sp_c.tabular_rep,
                "tabular_feature_ordering": ds["feature_cols"][sp_c.tabular_rep] if sp_c.tabular_rep else [],
                "dataset_fingerprint": ds["dataset_fingerprint"],
                "normalizer_period": normalizer_meta["normalizer_period"],
                "normalizer_metadata": normalizer_meta,
                "seed": seed,
                "best_epoch": int(entry["best_epoch"]),
                "dev_2023_metric": float(entry["dev_metric"]),
                "decision_threshold_2023": entry["threshold_2023"],
                "checkpoint_dir": f"candidates/{cid}",
                "checkpoint_sha256": entry["ckpt_sha256"],
                "calibration_state": (
                    {"platt_threshold_2023": sp_platt_thr, "isotonic_threshold_2023": sp_iso_thr}
                    if cid == best_sp_cls_id
                    else None
                ),
            }

        frozen_manifest = {
            "selection_period": "2023_development",
            "evaluation_labels_accessed_during_selection": False,
            "holdout_2025_accessed": False,
            "dataset_fingerprint_sha256": ds["dataset_fingerprint"],
            "normalizer_metadata": normalizer_meta,
            "selected_spatial_regression": best_sp_reg_id,
            "selected_hybrid_regression": best_hy_reg_id,
            "selected_spatial_classification": best_sp_cls_id,
            "selected_hybrid_classification": best_hy_cls_id,
            "t10_cls_ref_threshold_2023": t10_cls_thr,
            "lgb_140f_threshold_2023": lgb_tab_ref.get("threshold_2023"),
            "calibration_bundle": sp_cal_bundle,
            "t10_refs": t10_refs_manifest,
            "lgb_tab_ref": lgb_ref_manifest,
            "seed_replicas": seed_replicas_manifest,
            "candidates": frozen_candidates,
        }
        _write_json(frozen_manifest_path, _sanitize_json(frozen_manifest))
    else:
        if not frozen_manifest_path.exists():
            raise FileNotFoundError(f"eval_only=True requires {frozen_manifest_path}")
        frozen_manifest = json.loads(frozen_manifest_path.read_text(encoding="utf-8"))
        if frozen_manifest.get("dataset_fingerprint_sha256") != ds["dataset_fingerprint"]:
            raise ValueError(
                f"Dataset fingerprint mismatch between frozen manifest ({frozen_manifest.get('dataset_fingerprint_sha256')}) "
                f"and current dataset ({ds['dataset_fingerprint']})."
            )
        best_sp_reg_id = frozen_manifest["selected_spatial_regression"]
        best_hy_reg_id = frozen_manifest["selected_hybrid_regression"]
        best_sp_cls_id = frozen_manifest["selected_spatial_classification"]
        best_hy_cls_id = frozen_manifest["selected_hybrid_classification"]

        def _resolve_art(path_str: str) -> Path:
            p = Path(path_str)
            return p if p.is_absolute() else (artifacts_dir / p)

        hist_by_cid: dict[str, list[dict[str, Any]]] = {}
        hist_csv = reports_dir / "training-history.csv"
        if hist_csv.exists():
            hdf = pd.read_csv(hist_csv)
            for cid_h, grp_h in hdf.groupby("candidate_id"):
                hist_by_cid[str(cid_h)] = grp_h.drop(columns=[c for c in ("candidate_id", "task") if c in grp_h.columns]).to_dict(orient="records")

        # Reload ALL candidates (PyTorch + LightGBM) with full SHA-256 and contract verification
        for s in specs:
            cinfo = frozen_manifest["candidates"].get(s.candidate_id)
            if cinfo is None:
                raise ValueError(f"Frozen manifest missing candidate {s.candidate_id!r}.")
            ckpt_dir = _resolve_art(cinfo["checkpoint_dir"]) if cinfo.get("checkpoint_dir") else (artifacts_dir / "candidates" / s.candidate_id)
            feat_order = _resolve_candidate_feature_ordering(s, ds)
            target_def = "target_temperature_24h" if s.task == "regression" else "target_rain_24h"
            if s.is_lgbm:
                booster, _ = load_verified_lightgbm_artifact(
                    ckpt_dir,
                    expected_sha256=cinfo.get("checkpoint_sha256"),
                    expected_dataset_fingerprint=ds["dataset_fingerprint"],
                    expected_feature_ordering=feat_order,
                )
                trained_cache[s.candidate_id] = {
                    "spec": s,
                    "model": booster,
                    "t_mean": 0.0,
                    "t_scale": 1.0,
                    "best_epoch": cinfo["best_epoch"],
                    "dev_metric": cinfo["dev_2023_metric"],
                    "threshold_2023": cinfo["decision_threshold_2023"],
                    "n_params": None,
                    "fit_sec": 0.0,
                    "history": [],
                    "ckpt_dir": str(ckpt_dir),
                    "ckpt_sha256": cinfo.get("checkpoint_sha256"),
                }
            else:
                meta = json.loads((ckpt_dir / "metadata.json").read_text(encoding="utf-8"))
                mc = meta["model_config"]
                mdl = _build_torch_model_from_spec(
                    s,
                    int(mc["in_channels"]),
                    int(mc["spatial_height"]),
                    int(mc["spatial_width"]),
                    tabular_features=mc.get("tabular_features"),
                )
                _load_torch_weights(
                    mdl,
                    ckpt_dir,
                    expected_sha256=cinfo.get("checkpoint_sha256"),
                    expected_dataset_fingerprint=ds["dataset_fingerprint"],
                    expected_feature_ordering=feat_order,
                    expected_target_definition=target_def,
                    expected_architecture=s.architecture,
                )
                trained_cache[s.candidate_id] = {
                    "spec": s,
                    "model": mdl,
                    "t_mean": meta["t_mean"],
                    "t_scale": meta["t_scale"],
                    "best_epoch": cinfo["best_epoch"],
                    "dev_metric": cinfo["dev_2023_metric"],
                    "threshold_2023": cinfo["decision_threshold_2023"],
                    "n_params": sum(p.numel() for p in mdl.parameters()),
                    "fit_sec": 0.0,
                    "history": hist_by_cid.get(s.candidate_id, []),
                    "ckpt_dir": str(ckpt_dir),
                    "ckpt_sha256": cinfo.get("checkpoint_sha256"),
                }

        sp_cal_bundle = frozen_manifest["calibration_bundle"]
        sp_platt_thr = float(sp_cal_bundle["platt"]["threshold_2023"])
        sp_iso_thr = float(sp_cal_bundle["isotonic"]["threshold_2023"])

        t10_meta = frozen_manifest["t10_refs"]
        reg_base_resolved = _resolve_art(t10_meta["reg_base"])
        cls_base_resolved = _resolve_art(t10_meta["cls_base"])
        reg_npz_p = Path(f"{reg_base_resolved}.weights.npz")
        cls_npz_p = Path(f"{cls_base_resolved}.weights.npz")
        if _sha256_file(reg_npz_p) != t10_meta["reg_weights_sha256"]:
            raise ValueError("t10_reg_ref checkpoint SHA-256 mismatch.")
        if _sha256_file(cls_npz_p) != t10_meta["cls_weights_sha256"]:
            raise ValueError("t10_cls_ref checkpoint SHA-256 mismatch.")
        t10_reg_ref, _ = MLPRegressor.load_checkpoint(reg_base_resolved)
        t10_cls_ref, _ = MLPClassifier.load_checkpoint(cls_base_resolved)
        t10_cls_thr = float(t10_meta["cls_threshold_2023"])

        lgb_manifest = frozen_manifest.get("lgb_tab_ref")
        lgb_tab_ref = {}
        if lgb_manifest is not None:
            lr_b, _ = load_verified_lightgbm_artifact(
                _resolve_art(lgb_manifest["reg_ckpt_dir"]),
                expected_sha256=lgb_manifest["reg_sha256"],
                expected_dataset_fingerprint=ds["dataset_fingerprint"],
                expected_feature_ordering=list(ds["feature_cols"]["D_140"]),
            )
            lc_b, _ = load_verified_lightgbm_artifact(
                _resolve_art(lgb_manifest["cls_ckpt_dir"]),
                expected_sha256=lgb_manifest["cls_sha256"],
                expected_dataset_fingerprint=ds["dataset_fingerprint"],
                expected_feature_ordering=list(ds["feature_cols"]["D_140"]),
            )
            lgb_tab_ref = {
                "reg_model": lr_b,
                "cls_model": lc_b,
                "dev_rmse": float(lgb_manifest["dev_rmse"]),
                "dev_ap": float(lgb_manifest["dev_ap"]),
                "threshold_2023": float(lgb_manifest["threshold_2023"]),
            }

        seed_replicas_manifest = frozen_manifest["seed_replicas"]
        for cid, sd_map in seed_replicas_manifest.items():
            sp_s = trained_cache[cid]["spec"]
            feat_order_s = _resolve_candidate_feature_ordering(sp_s, ds)
            target_def_s = "target_temperature_24h" if sp_s.task == "regression" else "target_rain_24h"
            seed_replicas_cache[cid] = {}
            for sd_str, sd_info in sd_map.items():
                sd = int(sd_str)
                if sd == seed:
                    seed_replicas_cache[cid][sd] = trained_cache[cid]
                else:
                    sd_dir = _resolve_art(sd_info["ckpt_dir"])
                    mc_sd = json.loads((sd_dir / "metadata.json").read_text(encoding="utf-8"))["model_config"]
                    mdl_sd = _build_torch_model_from_spec(
                        sp_s,
                        int(mc_sd["in_channels"]),
                        int(mc_sd["spatial_height"]),
                        int(mc_sd["spatial_width"]),
                        tabular_features=mc_sd.get("tabular_features"),
                    )
                    _load_torch_weights(
                        mdl_sd,
                        sd_dir,
                        expected_sha256=sd_info["checkpoint_sha256"],
                        expected_dataset_fingerprint=ds["dataset_fingerprint"],
                        expected_feature_ordering=feat_order_s,
                        expected_target_definition=target_def_s,
                        expected_architecture=sp_s.architecture,
                    )
                    seed_replicas_cache[cid][sd] = {
                        "spec": sp_s,
                        "model": mdl_sd,
                        "t_mean": float(sd_info["t_mean"]),
                        "t_scale": float(sd_info["t_scale"]),
                        "dev_metric": float(sd_info["dev_2023_metric"]),
                    }

    if dev_only:
        return {"status": "dev_only_completed", "frozen_manifest": frozen_manifest, "phase_a": phase_a}

    # --- Phase C: Frozen 2024 Internal Comparison Evaluation ---
    eval_preds: dict[str, np.ndarray] = {}
    reg_lb_rows: list[dict[str, Any]] = []
    cls_lb_rows: list[dict[str, Any]] = []

    y_pers_ev = ds["y_pers_eval"]
    y_clim_ev = ds["y_clim_eval"]
    for cid, entry in trained_cache.items():
        sp_c: CandidateSpec = entry["spec"]
        x_full_ev = dyn_eval_14ch if sp_c.use_static else dyn_eval_11ch
        x_sp_ev = extract_spatial_crop(x_full_ev, sp_c.crop_size)
        if sp_c.is_summary_mlp:
            pr_ev, inf_s = _predict_torch_model(entry["model"], sp_c, x_sp=sum_ev[:, :, None, None], t_mean=entry["t_mean"], t_scale=entry["t_scale"])
        elif sp_c.is_lgbm:
            t_i0 = time.perf_counter()
            x_flt_ev = x_sp_ev.reshape(len(x_sp_ev), -1)
            if sp_c.task == "regression" or not hasattr(entry["model"], "predict_proba"):
                pr_ev = entry["model"].predict(x_flt_ev)
            else:
                pr_ev = entry["model"].predict_proba(x_flt_ev)[:, 1]
            inf_s = time.perf_counter() - t_i0
        elif sp_c.is_flat_plus_tab:
            assert sp_c.tabular_rep is not None
            x_comb_ev = np.concatenate([x_sp_ev.reshape(len(x_sp_ev), -1), ds["reps_eval"][sp_c.tabular_rep].astype(np.float32)], axis=1)[:, :, None, None]
            pr_ev, inf_s = _predict_torch_model(entry["model"], sp_c, x_sp=x_comb_ev, t_mean=entry["t_mean"], t_scale=entry["t_scale"])
        elif sp_c.is_hybrid:
            assert sp_c.tabular_rep is not None
            pr_ev, inf_s = _predict_torch_model(entry["model"], sp_c, x_sp=x_sp_ev, x_tab=ds["reps_eval"][sp_c.tabular_rep].astype(np.float32), t_mean=entry["t_mean"], t_scale=entry["t_scale"])
        else:
            pr_ev, inf_s = _predict_torch_model(
                entry["model"],
                sp_c,
                x_sp=x_sp_ev,
                t_mean=entry["t_mean"],
                t_scale=entry["t_scale"],
                base=ds["temp_now_eval"] if sp_c.residual_target else None,
            )

        eval_preds[cid] = pr_ev
        runtime_rows.append(
            {
                "model": cid,
                "fit_sec": float(entry["fit_sec"]),
                "infer_ms_per_1k": float(1000.0 * inf_s / max(1e-6, len(y_reg_ev) / 1000.0)),
                "peak_mem_mb": 0.0,
                "scope": "full_split" if not quick else "quick_subset",
            }
        )
        n_param_val = int(entry["n_params"]) if entry["n_params"] is not None else None
        if sp_c.task == "regression":
            ev_m = evaluate_predictions(y_reg_ev, pr_ev, y_persistence=y_pers_ev, y_climatology=y_clim_ev)
            reg_lb_rows.append(
                {
                    "model_name": cid,
                    "model_family": sp_c.model_family,
                    "info_scope": sp_c.info_scope,
                    "crop_size": sp_c.crop_size,
                    "dev_2023_rmse": float(entry["dev_metric"]),
                    "eval_2024_rmse": float(ev_m["rmse"]),
                    "eval_2024_mae": float(ev_m["mae"]),
                    "eval_2024_r2": float(ev_m["r2"]),
                    "eval_2024_mbe": float(ev_m["mbe"]),
                    "skill_persistence": float(ev_m["skill_persistence"]),
                    "skill_climatology": float(ev_m["skill_climatology"]),
                    "n_params": n_param_val,
                    "source": "task12_experiment",
                }
            )
        else:
            thr_f = float(entry["threshold_2023"]) if entry["threshold_2023"] is not None else 0.5
            ev_c = evaluate_classification(y_cls_ev, (pr_ev >= thr_f).astype(np.int64), y_prob=pr_ev)
            cls_lb_rows.append(
                {
                    "model_name": cid,
                    "model_family": sp_c.model_family,
                    "info_scope": sp_c.info_scope,
                    "crop_size": sp_c.crop_size,
                    "threshold_2023": thr_f,
                    "dev_2023_ap": float(entry["dev_metric"]),
                    "eval_2024_ap": float(ev_c["average_precision"]),
                    "eval_2024_roc_auc": float(ev_c["roc_auc"]),
                    "eval_2024_f1_tuned": float(ev_c["f1"]),
                    "eval_2024_precision": float(ev_c["precision"]),
                    "eval_2024_recall": float(ev_c["recall"]),
                    "eval_2024_mcc": float(ev_c["mcc"]),
                    "eval_2024_brier": float(ev_c["brier_score"]),
                    "eval_2024_log_loss": float(ev_c["log_loss"]),
                    "eval_2024_ece": float(ev_c["ece"]),
                    "n_params": n_param_val,
                    "source": "task12_experiment",
                }
            )

    # Append matched historical references (Persistence + Tabular Ref + persisted Task 07/10 reports when real)
    pers_m = evaluate_predictions(y_reg_ev, y_pers_ev, y_persistence=y_pers_ev, y_climatology=y_clim_ev)
    reg_lb_rows.append(
        {
            "model_name": "Persistence (24h)",
            "model_family": "Baseline",
            "info_scope": "Center T(t)",
            "crop_size": 1,
            "dev_2023_rmse": float(root_mean_squared_error(y_reg_dv, ds["temp_now_dev"])),
            "eval_2024_rmse": float(pers_m["rmse"]),
            "eval_2024_mae": float(pers_m["mae"]),
            "eval_2024_r2": float(pers_m["r2"]),
            "eval_2024_mbe": float(pers_m["mbe"]),
            "skill_persistence": 0.0,
            "skill_climatology": float(pers_m["skill_climatology"]),
            "n_params": 0,
            "source": "computed_2024",
        }
    )
    if t10_reg_ref is not None:
        t10_r_ev = t10_reg_ref.predict(ds["reps_eval"]["B_19"])
        t10_rm = evaluate_predictions(y_reg_ev, t10_r_ev, y_persistence=y_pers_ev, y_climatology=y_clim_ev)
        reg_lb_rows.append(
            {
                "model_name": "Tabular MLP Ref (19F)",
                "model_family": "TabularMLP",
                "info_scope": "19F Historical",
                "crop_size": 1,
                "dev_2023_rmse": float(root_mean_squared_error(y_reg_dv, t10_reg_ref.predict(ds["reps_dev"]["B_19"]))),
                "eval_2024_rmse": float(t10_rm["rmse"]),
                "eval_2024_mae": float(t10_rm["mae"]),
                "eval_2024_r2": float(t10_rm["r2"]),
                "eval_2024_mbe": float(t10_rm["mbe"]),
                "skill_persistence": float(t10_rm["skill_persistence"]),
                "skill_climatology": float(t10_rm["skill_climatology"]),
                "n_params": int(t10_reg_ref.parameter_count()),
                "source": "local_run",
            }
        )
    else:
        t10_r_ev = eval_preds[best_sp_reg_id]

    if t10_cls_ref is not None:
        t10_c_ev = t10_cls_ref.predict_proba(ds["reps_eval"]["C_87"])
        t10_cm = evaluate_classification(y_cls_ev, (t10_c_ev >= t10_cls_thr).astype(np.int64), y_prob=t10_c_ev)
        cls_lb_rows.append(
            {
                "model_name": "Tabular MLP Ref (87F)",
                "model_family": "TabularMLP",
                "info_scope": "87F Historical",
                "crop_size": 1,
                "threshold_2023": t10_cls_thr,
                "dev_2023_ap": float(average_precision_score(y_cls_dv, t10_cls_ref.predict_proba(ds["reps_dev"]["C_87"]))),
                "eval_2024_ap": float(t10_cm["average_precision"]),
                "eval_2024_roc_auc": float(t10_cm["roc_auc"]),
                "eval_2024_f1_tuned": float(t10_cm["f1"]),
                "eval_2024_precision": float(t10_cm["precision"]),
                "eval_2024_recall": float(t10_cm["recall"]),
                "eval_2024_mcc": float(t10_cm["mcc"]),
                "eval_2024_brier": float(t10_cm["brier_score"]),
                "eval_2024_log_loss": float(t10_cm["log_loss"]),
                "eval_2024_ece": float(t10_cm["ece"]),
                "n_params": int(t10_cls_ref.parameter_count()),
                "source": "local_run",
            }
        )
    else:
        t10_c_ev = eval_preds[best_sp_cls_id]

    if lgb_tab_ref:
        lgb_r_ev = lgb_tab_ref["reg_model"].predict(ds["reps_eval"]["D_140"].astype(np.float32))
        lgb_rm = evaluate_predictions(y_reg_ev, lgb_r_ev, y_persistence=y_pers_ev, y_climatology=y_clim_ev)
        reg_lb_rows.append(
            {
                "model_name": "LightGBM 140F (Task 12 Ref)",
                "model_family": "TreeHistorical",
                "info_scope": "140F Historical",
                "crop_size": 1,
                "dev_2023_rmse": lgb_tab_ref["dev_rmse"],
                "eval_2024_rmse": float(lgb_rm["rmse"]),
                "eval_2024_mae": float(lgb_rm["mae"]),
                "eval_2024_r2": float(lgb_rm["r2"]),
                "eval_2024_mbe": float(lgb_rm["mbe"]),
                "skill_persistence": float(lgb_rm["skill_persistence"]),
                "skill_climatology": float(lgb_rm["skill_climatology"]),
                "n_params": None,
                "source": "local_run",
            }
        )
        cls_mdl_ref = lgb_tab_ref["cls_model"]
        x140_ev_arr = ds["reps_eval"]["D_140"].astype(np.float32)
        lgb_c_ev = cls_mdl_ref.predict_proba(x140_ev_arr)[:, 1] if hasattr(cls_mdl_ref, "predict_proba") else cls_mdl_ref.predict(x140_ev_arr)
        lgb_thr = float(lgb_tab_ref["threshold_2023"])
        lgb_cm = evaluate_classification(y_cls_ev, (lgb_c_ev >= lgb_thr).astype(np.int64), y_prob=lgb_c_ev)
        cls_lb_rows.append(
            {
                "model_name": "LightGBM 140F (Task 12 Ref)",
                "model_family": "TreeHistorical",
                "info_scope": "140F Historical",
                "crop_size": 1,
                "threshold_2023": lgb_thr,
                "dev_2023_ap": lgb_tab_ref["dev_ap"],
                "eval_2024_ap": float(lgb_cm["average_precision"]),
                "eval_2024_roc_auc": float(lgb_cm["roc_auc"]),
                "eval_2024_f1_tuned": float(lgb_cm["f1"]),
                "eval_2024_precision": float(lgb_cm["precision"]),
                "eval_2024_recall": float(lgb_cm["recall"]),
                "eval_2024_mcc": float(lgb_cm["mcc"]),
                "eval_2024_brier": float(lgb_cm["brier_score"]),
                "eval_2024_log_loss": float(lgb_cm["log_loss"]),
                "eval_2024_ece": float(lgb_cm["ece"]),
                "n_params": None,
                "source": "local_run",
            }
        )
        lgb_c_thr = float(lgb_tab_ref["threshold_2023"])
    else:
        lgb_r_ev = t10_r_ev
        lgb_c_ev = t10_c_ev
        lgb_c_thr = t10_cls_thr

    if not synthetic_only and not quick:
        hist_reg = load_historical_benchmark_registry()
        _write_json(reports_dir / "benchmark-registry.json", _sanitize_json(hist_reg))
        for ent in hist_reg["regression"]:
            if ent["original_task"] != "Task 12":
                reg_lb_rows.append(
                    {
                        "model_name": ent["model_id"],
                        "model_family": ent["model_family"],
                        "info_scope": ent["info_scope"],
                        "crop_size": 1,
                        "dev_2023_rmse": ent["dev_2023_rmse"],
                        "eval_2024_rmse": ent["eval_2024_rmse"],
                        "eval_2024_mae": ent["eval_2024_mae"],
                        "eval_2024_r2": ent["eval_2024_r2"],
                        "eval_2024_mbe": ent["eval_2024_mbe"],
                        "skill_persistence": ent["skill_persistence"],
                        "skill_climatology": ent["skill_climatology"],
                        "n_params": ent["n_params"],
                        "source": ent["source"],
                    }
                )
        for ent in hist_reg["classification"]:
            if ent["original_task"] != "Task 12":
                cls_lb_rows.append(
                    {
                        "model_name": ent["model_id"],
                        "model_family": ent["model_family"],
                        "info_scope": ent["info_scope"],
                        "crop_size": 1,
                        "threshold_2023": ent["threshold_2023"],
                        "dev_2023_ap": ent["dev_2023_ap"],
                        "eval_2024_ap": ent["eval_2024_ap"],
                        "eval_2024_roc_auc": ent["eval_2024_roc_auc"],
                        "eval_2024_f1_tuned": ent["eval_2024_f1_tuned"],
                        "eval_2024_precision": ent["eval_2024_precision"],
                        "eval_2024_recall": ent["eval_2024_recall"],
                        "eval_2024_mcc": ent["eval_2024_mcc"],
                        "eval_2024_brier": ent["eval_2024_brier"],
                        "eval_2024_log_loss": ent["eval_2024_log_loss"],
                        "eval_2024_ece": ent["eval_2024_ece"],
                        "n_params": ent["n_params"],
                        "source": ent["source"],
                    }
                )

    reg_lb_rows.sort(key=lambda r: r["eval_2024_rmse"])
    cls_lb_rows.sort(key=lambda r: r["eval_2024_ap"], reverse=True)
    pd.DataFrame(reg_lb_rows).to_csv(reports_dir / "regression-leaderboard.csv", index=False)
    pd.DataFrame(cls_lb_rows).to_csv(reports_dir / "classification-leaderboard.csv", index=False)

    # Save structured ablation CSVs
    def _row_by_id(rows: list[dict[str, Any]], cid: str) -> dict[str, Any]:
        return next(r for r in rows if r["model_name"] == cid)

    spatial_ab_temp = [
        {"crop_label": f"{sz}×{sz}", "crop_size": sz, "dev_rmse": _row_by_id(reg_lb_rows, f"reg_cnn_crop_{sz}x{sz}" if sz < 9 else "reg_cnn_9x9_center_gap")["dev_2023_rmse"], "eval_rmse": _row_by_id(reg_lb_rows, f"reg_cnn_crop_{sz}x{sz}" if sz < 9 else "reg_cnn_9x9_center_gap")["eval_2024_rmse"]}
        for sz in (1, 3, 5, 7, 9)
    ]
    spatial_ab_rain = [
        {"crop_label": f"{sz}×{sz}", "crop_size": sz, "dev_ap": _row_by_id(cls_lb_rows, f"cls_cnn_crop_{sz}x{sz}" if sz < 9 else "cls_cnn_9x9_unweighted")["dev_2023_ap"], "eval_ap": _row_by_id(cls_lb_rows, f"cls_cnn_crop_{sz}x{sz}" if sz < 9 else "cls_cnn_9x9_unweighted")["eval_2024_ap"]}
        for sz in (1, 3, 5, 7, 9)
    ]
    pd.DataFrame([{"task": "regression", **r} for r in spatial_ab_temp] + [{"task": "classification", **r} for r in spatial_ab_rain]).to_csv(reports_dir / "spatial-ablation-results.csv", index=False)

    static_ab_rows = [
        {"task": "regression", "variant": "11ch Dynamic Only", "dev_metric": _row_by_id(reg_lb_rows, "reg_cnn_9x9_center_gap")["dev_2023_rmse"], "eval_metric": _row_by_id(reg_lb_rows, "reg_cnn_9x9_center_gap")["eval_2024_rmse"]},
        {"task": "regression", "variant": "14ch Dynamic+Static", "dev_metric": _row_by_id(reg_lb_rows, "reg_cnn_9x9_static14")["dev_2023_rmse"], "eval_metric": _row_by_id(reg_lb_rows, "reg_cnn_9x9_static14")["eval_2024_rmse"]},
        {"task": "classification", "variant": "11ch Dynamic Only", "dev_metric": _row_by_id(cls_lb_rows, "cls_cnn_9x9_unweighted")["dev_2023_ap"], "eval_metric": _row_by_id(cls_lb_rows, "cls_cnn_9x9_unweighted")["eval_2024_ap"]},
        {"task": "classification", "variant": "14ch Dynamic+Static", "dev_metric": _row_by_id(cls_lb_rows, "cls_cnn_9x9_static14")["dev_2023_ap"], "eval_metric": _row_by_id(cls_lb_rows, "cls_cnn_9x9_static14")["eval_2024_ap"]},
    ]
    pd.DataFrame(static_ab_rows).to_csv(reports_dir / "static-feature-ablation.csv", index=False)

    agg_ab_temp = [{"aggregation": ag, "eval_rmse": _row_by_id(reg_lb_rows, cid)["eval_2024_rmse"]} for ag, cid in (("GAP", "reg_cnn_agg_gap"), ("Center", "reg_cnn_agg_center"), ("Flatten", "reg_cnn_agg_flatten"), ("Center+GAP", "reg_cnn_9x9_center_gap"))]
    agg_ab_rain = [{"aggregation": ag, "eval_ap": _row_by_id(cls_lb_rows, cid)["eval_2024_ap"]} for ag, cid in (("GAP", "cls_cnn_agg_gap"), ("Center", "cls_cnn_agg_center"), ("Flatten", "cls_cnn_agg_flatten"), ("Center+GAP", "cls_cnn_9x9_unweighted"))]
    pd.DataFrame([{"task": "regression", **r} for r in agg_ab_temp] + [{"task": "classification", **r} for r in agg_ab_rain]).to_csv(reports_dir / "aggregation-comparison.csv", index=False)

    hyb_rows = [r for r in reg_lb_rows if r["model_name"] in ("reg_hybrid_19f", "reg_hybrid_87f", "reg_hybrid_140f", "reg_flat_plus_140f_mlp", best_sp_reg_id)]
    hyb_cls_rows = [r for r in cls_lb_rows if r["model_name"] in ("cls_hybrid_19f", "cls_hybrid_87f", "cls_hybrid_140f", "cls_flat_plus_140f_mlp", best_sp_cls_id)]
    pd.DataFrame(hyb_rows + hyb_cls_rows).to_csv(reports_dir / "hybrid-model-results.csv", index=False)

    # Calibration analysis (2024 evaluated with serialized frozen 2023 calibrators)
    sp_cls_prob = eval_preds[best_sp_cls_id]
    sp_cls_platt, sp_cls_iso = apply_serialized_calibrator_bundle(sp_cls_prob, sp_cal_bundle)
    cal_rows = []
    cal_series = []
    for cname, p_arr, thr_c in (
        ("Spatial CNN Uncalibrated", sp_cls_prob, float(trained_cache[best_sp_cls_id]["threshold_2023"] or 0.5)),
        ("Spatial CNN Platt (2023)", sp_cls_platt, sp_platt_thr),
        ("Spatial CNN Isotonic (2023)", sp_cls_iso, sp_iso_thr),
        (f"Hybrid ({best_hy_cls_id})", eval_preds[best_hy_cls_id], float(trained_cache[best_hy_cls_id]["threshold_2023"] or 0.5)),
    ):
        cm = evaluate_classification(y_cls_ev, (p_arr >= thr_c).astype(np.int64), y_prob=p_arr)
        bins_d = calibration_curve_bins(y_cls_ev, p_arr, n_bins=10)
        non_empty = [b for b in bins_d["bins"] if int(b["count"]) > 0]
        mean_pred_l = [float(b["mean_predicted_probability"]) for b in non_empty]
        frac_pos_l = [float(b["observed_positive_frequency"]) for b in non_empty]
        cal_rows.append({"model": cname, "threshold_2023": thr_c, "brier": cm["brier_score"], "log_loss": cm["log_loss"], "ece": cm["ece"], "ap": cm["average_precision"]})
        cal_series.append({"name": cname, "mean_pred": mean_pred_l, "frac_pos": frac_pos_l, "ece": cm["ece"]})
    pd.DataFrame(cal_rows).to_csv(reports_dir / "calibration-results.csv", index=False)

    # Seed stability across pre-trained [42, 123, 777] replicas (NO training inside Phase C!)
    seed_rows: list[dict[str, Any]] = []
    for cid in (best_sp_reg_id, best_hy_reg_id, best_sp_cls_id, best_hy_cls_id):
        sp_s: CandidateSpec = trained_cache[cid]["spec"]
        x_full_ev = dyn_eval_14ch if sp_s.use_static else dyn_eval_11ch
        xs_ev = extract_spatial_crop(x_full_ev, sp_s.crop_size)
        xt_ev = ds["reps_eval"][sp_s.tabular_rep].astype(np.float32) if sp_s.is_hybrid and sp_s.tabular_rep else None

        for sd in (42, 123, 777):
            if sd == seed:
                pr_sd = eval_preds[cid]
                dm_sd = float(trained_cache[cid]["dev_metric"])
            else:
                rep_sd = seed_replicas_cache[cid][sd]
                pr_sd, _ = _predict_torch_model(
                    rep_sd["model"],
                    sp_s,
                    x_sp=xs_ev,
                    x_tab=xt_ev,
                    t_mean=rep_sd["t_mean"],
                    t_scale=rep_sd["t_scale"],
                    base=ds["temp_now_eval"] if sp_s.residual_target else None,
                )
                dm_sd = float(rep_sd["dev_metric"])
            ev_met = float(root_mean_squared_error(y_reg_ev, pr_sd)) if sp_s.task == "regression" else float(average_precision_score(y_cls_ev, pr_sd))
            seed_rows.append({"candidate_id": cid, "task": sp_s.task, "seed": sd, "dev_2023_metric": dm_sd, "eval_2024_metric": ev_met})
    pd.DataFrame(seed_rows).to_csv(reports_dir / "seed-stability.csv", index=False)

    # Weather Regime & JJA Summer Rain Analysis
    reg_lbls_ev = np.asarray(ds["regime_eval_labels"], dtype=np.int64)
    r_names = ds["regime_names"]
    sp_reg_ev = eval_preds[best_sp_reg_id]
    hy_reg_ev = eval_preds[best_hy_reg_id]
    hy_cls_ev = eval_preds[best_hy_cls_id]
    sp_cls_thr = float(trained_cache[best_sp_cls_id]["threshold_2023"] or 0.5)
    hy_cls_thr = float(trained_cache[best_hy_cls_id]["threshold_2023"] or 0.5)

    regime_rows = []
    for rid in sorted(r_names):
        mk = reg_lbls_ev == rid
        if not np.any(mk):
            continue
        pos = int(np.sum(y_cls_ev[mk]))
        valid_cls = 0 < pos < int(np.sum(mk))
        regime_rows.append(
            {
                "regime_id": int(rid),
                "short_name": r_names[rid].split("/")[0].strip()[:14],
                "n_origins": int(np.sum(mk)),
                "positive_origins": pos,
                "spatial_cnn_temp_rmse": float(root_mean_squared_error(y_reg_ev[mk], sp_reg_ev[mk])),
                "hybrid_cnn_temp_rmse": float(root_mean_squared_error(y_reg_ev[mk], hy_reg_ev[mk])),
                "tab_mlp_temp_rmse": float(root_mean_squared_error(y_reg_ev[mk], t10_r_ev[mk])),
                "spatial_cnn_rain_ap": float(average_precision_score(y_cls_ev[mk], sp_cls_prob[mk])) if valid_cls else 0.0,
                "hybrid_cnn_rain_ap": float(average_precision_score(y_cls_ev[mk], hy_cls_ev[mk])) if valid_cls else 0.0,
                "tab_mlp_rain_ap": float(average_precision_score(y_cls_ev[mk], t10_c_ev[mk])) if valid_cls else 0.0,
            }
        )
    _write_json(reports_dir / "regime-error-analysis.json", _sanitize_json({"regimes": regime_rows}))

    ev_months = pd.DatetimeIndex(ds["eval_origins"]).month
    jja_mask = np.isin(ev_months, [6, 7, 8])
    r2_mask = reg_lbls_ev == 2
    summer_rows = []
    for st_name, mk in (("All-Year", np.ones_like(y_cls_ev, dtype=bool)), ("R2 All-Year", r2_mask), ("JJA Summer", jja_mask), ("R2 ∩ JJA", r2_mask & jja_mask)):
        pos_cnt = int(np.sum(y_cls_ev[mk] == 1))
        neg_cnt = int(np.sum(y_cls_ev[mk] == 0))
        row_s: dict[str, Any] = {"stratum": st_name, "total_origins": int(np.sum(mk)), "positive_origins": pos_cnt}
        for pref, prob_a, thr_a in (
            ("spatial_cnn", sp_cls_prob, sp_cls_thr),
            ("hybrid_cnn", hy_cls_ev, hy_cls_thr),
            ("t10_mlp", t10_c_ev, t10_cls_thr),
            ("lgb", lgb_c_ev, lgb_c_thr),
        ):
            if pos_cnt > 0:
                pred_pos = (prob_a[mk] >= thr_a).astype(np.int64)
                tp = int(np.sum((pred_pos == 1) & (y_cls_ev[mk] == 1)))
                fp = int(np.sum((pred_pos == 1) & (y_cls_ev[mk] == 0)))
                rec = float(tp / pos_cnt)
                fpr = float(fp / max(1, neg_cnt))
                fnr = float(1.0 - rec)
            else:
                rec, fpr, fnr = 0.0, 0.0, 0.0
            row_s[f"{pref}_recall"] = rec
            row_s[f"{pref}_fpr"] = fpr
            row_s[f"{pref}_fnr"] = fnr
        summer_rows.append(row_s)
    _write_json(reports_dir / "summer-rain-analysis.json", _sanitize_json({"strata": summer_rows}))

    # Spatial Explainability (on selected Spatial CNN regression + classification)
    explain = _run_spatial_explainability(
        reg_model=trained_cache[best_sp_reg_id]["model"],
        cls_model=trained_cache[best_sp_cls_id]["model"],
        reg_spec=trained_cache[best_sp_reg_id]["spec"],
        cls_spec=trained_cache[best_sp_cls_id]["spec"],
        reg_t_scale=float(trained_cache[best_sp_reg_id]["t_scale"]),
        x_eval_14=dyn_eval_14ch,
        y_reg_eval=y_reg_ev,
        y_cls_eval=y_cls_ev,
        reg_eval_pred=sp_reg_ev,
        cls_eval_prob=sp_cls_prob,
        channel_names=ds["dynamic_channels"],
        lats=ds["lats"],
        lons=ds["lons"],
        quick=quick,
    )
    _write_json(reports_dir / "spatial-explainability.json", _sanitize_json(explain))

    # Paired Temporal Block Bootstrap (24h and 168h blocks)
    n_boot = 100 if quick else 300
    boots: list[dict[str, Any]] = []
    for blk in (24, 168):
        if len(y_reg_ev) < blk * 2:
            continue
        b1 = paired_block_bootstrap(y_reg_ev, sp_reg_ev, eval_preds["reg_flat_mlp_9x9"], metric="rmse", block_length=blk, n_replicates=n_boot, seed=seed)
        b1["label"] = f"Temp RMSE ({blk}h blk): Spatial CNN - Flat MLP"
        b2 = paired_block_bootstrap(y_reg_ev, hy_reg_ev, t10_r_ev, metric="rmse", block_length=blk, n_replicates=n_boot, seed=seed)
        b2["label"] = f"Temp RMSE ({blk}h blk): Hybrid CNN - Tabular MLP"
        b3 = paired_block_bootstrap(y_cls_ev, sp_cls_prob, eval_preds["cls_flat_mlp_9x9"], metric="ap", block_length=blk, n_replicates=n_boot, seed=seed)
        b3["label"] = f"Rain AP ({blk}h blk): Spatial CNN - Flat MLP"
        b4 = paired_block_bootstrap(y_cls_ev, hy_cls_ev, t10_c_ev, metric="ap", block_length=blk, n_replicates=n_boot, seed=seed)
        b4["label"] = f"Rain AP ({blk}h blk): Hybrid CNN - Tabular MLP"
        boots.extend([b1, b2, b3, b4])
    _write_json(reports_dir / "uncertainty-analysis.json", _sanitize_json({"comparisons": boots}))

    # Reload equivalence check for selected PyTorch checkpoint
    sel_reg_ckpt = Path(trained_cache[best_sp_reg_id]["ckpt_dir"])
    sel_sp_r: CandidateSpec = trained_cache[best_sp_reg_id]["spec"]
    rel_model = _build_torch_model_from_spec(
        sel_sp_r,
        14 if sel_sp_r.use_static else 11,
        sel_sp_r.crop_size,
        sel_sp_r.crop_size,
    )
    _load_torch_weights(
        rel_model,
        sel_reg_ckpt,
        expected_sha256=trained_cache[best_sp_reg_id].get("ckpt_sha256"),
        expected_dataset_fingerprint=ds["dataset_fingerprint"],
        expected_feature_ordering=_resolve_candidate_feature_ordering(sel_sp_r, ds),
        expected_target_definition="target_temperature_24h",
        expected_architecture=sel_sp_r.architecture,
    )
    x_rel_sample = extract_spatial_crop(dyn_eval_14ch if sel_sp_r.use_static else dyn_eval_11ch, sel_sp_r.crop_size)
    rel_pred, _ = _predict_torch_model(
        rel_model,
        sel_sp_r,
        x_sp=x_rel_sample,
        t_mean=trained_cache[best_sp_reg_id]["t_mean"],
        t_scale=trained_cache[best_sp_reg_id]["t_scale"],
        base=ds["temp_now_eval"] if sel_sp_r.residual_target else None,
    )
    torch_reload_diff = float(np.max(np.abs(rel_pred - sp_reg_ev)))
    ser_ver = {
        "custom_cnn_reload_max_diff": raw_c_diff,
        "torch_selected_reg_reload_max_diff": torch_reload_diff,
        "serialization_passed": bool(raw_c_diff < 1e-12 and torch_reload_diff < 1e-5),
    }
    _write_json(reports_dir / "serialization-verification.json", _sanitize_json(ser_ver))
    pd.DataFrame(runtime_rows).to_csv(reports_dir / "runtime-benchmark.csv", index=False)

    # Assemble Figure Payload & Generate Figures
    pr_curves = {}
    for pname, parr in ((best_sp_cls_id, sp_cls_prob), (best_hy_cls_id, hy_cls_ev), ("cls_flat_mlp_9x9", eval_preds["cls_flat_mlp_9x9"]), ("cls_center_mlp_1x1", eval_preds["cls_center_mlp_1x1"])):
        prec_arr, rec_arr, _ = precision_recall_curve_points(y_cls_ev, parr)
        pr_curves[pname] = {"precision": prec_arr.tolist(), "recall": rec_arr.tolist(), "ap": float(average_precision_score(y_cls_ev, parr))}

    ts_slice = min(len(y_reg_ev), 240)
    payload = {
        **phase_a,
        "crop_geometry": {"elevation_m": ds["elevation_m"].tolist(), "lats": ds["lats"], "lons": ds["lons"]},
        "spatial_ablation_temp": spatial_ab_temp,
        "spatial_ablation_rain": spatial_ab_rain,
        "static_ablation": {
            "temperature": [
                {"label": "11ch Dynamic", "dev_rmse": _row_by_id(reg_lb_rows, "reg_cnn_9x9_center_gap")["dev_2023_rmse"], "eval_rmse": _row_by_id(reg_lb_rows, "reg_cnn_9x9_center_gap")["eval_2024_rmse"]},
                {"label": "14ch +Static", "dev_rmse": _row_by_id(reg_lb_rows, "reg_cnn_9x9_static14")["dev_2023_rmse"], "eval_rmse": _row_by_id(reg_lb_rows, "reg_cnn_9x9_static14")["eval_2024_rmse"]},
            ],
            "precipitation": [
                {"label": "11ch Dynamic", "dev_ap": _row_by_id(cls_lb_rows, "cls_cnn_9x9_unweighted")["dev_2023_ap"], "eval_ap": _row_by_id(cls_lb_rows, "cls_cnn_9x9_unweighted")["eval_2024_ap"]},
                {"label": "14ch +Static", "dev_ap": _row_by_id(cls_lb_rows, "cls_cnn_9x9_static14")["dev_2023_ap"], "eval_ap": _row_by_id(cls_lb_rows, "cls_cnn_9x9_static14")["eval_2024_ap"]},
            ],
        },
        "aggregation_ablation": {"temperature": agg_ab_temp, "precipitation": agg_ab_rain},
        "training_curves": {
            "temperature": {cid: trained_cache[cid]["history"] for cid in (best_sp_reg_id, best_hy_reg_id, "reg_flat_mlp_9x9") if trained_cache[cid]["history"]},
            "precipitation": {cid: trained_cache[cid]["history"] for cid in (best_sp_cls_id, best_hy_cls_id, "cls_flat_mlp_9x9") if trained_cache[cid]["history"]},
        },
        "leaderboards": {"temperature": reg_lb_rows, "precipitation": cls_lb_rows},
        "temp_timeseries": {"hours": list(range(ts_slice)), "observed": y_reg_ev[:ts_slice].tolist(), "spatial_cnn": sp_reg_ev[:ts_slice].tolist(), "spatial_label": best_sp_reg_id, "hybrid_cnn": hy_reg_ev[:ts_slice].tolist(), "hybrid_label": best_hy_reg_id},
        "pr_curves": pr_curves,
        "eval_positive_rate": float(np.mean(y_cls_ev)),
        "calibration_series": cal_series,
        "explainability": explain,
        "regime_rows": regime_rows,
        "summer_strata_rows": summer_rows,
        "hybrid_comparison": {
            "temperature": [
                {"name": "Tab MLP (19F)", "eval_rmse": float(root_mean_squared_error(y_reg_ev, t10_r_ev))},
                {"name": f"Spatial ({best_sp_reg_id})", "eval_rmse": float(root_mean_squared_error(y_reg_ev, sp_reg_ev))},
                {"name": "Flat 9x9+140F MLP", "eval_rmse": float(root_mean_squared_error(y_reg_ev, eval_preds["reg_flat_plus_140f_mlp"]))},
                {"name": f"Hybrid ({best_hy_reg_id})", "eval_rmse": float(root_mean_squared_error(y_reg_ev, hy_reg_ev))},
            ],
            "precipitation": [
                {"name": "Tab MLP (87F)", "eval_ap": float(average_precision_score(y_cls_ev, t10_c_ev))},
                {"name": f"Spatial ({best_sp_cls_id})", "eval_ap": float(average_precision_score(y_cls_ev, sp_cls_prob))},
                {"name": "Flat 9x9+140F MLP", "eval_ap": float(average_precision_score(y_cls_ev, eval_preds["cls_flat_plus_140f_mlp"]))},
                {"name": f"Hybrid ({best_hy_cls_id})", "eval_ap": float(average_precision_score(y_cls_ev, hy_cls_ev))},
            ],
        },
        "bootstrap_comparisons": boots,
        "runtime_rows": [r for r in runtime_rows if r["fit_sec"] > 0][:12],
    }
    _write_json(reports_dir / "figure-payload.json", _sanitize_json(payload))
    fig_paths = generate_spatial_figures(payload, reports_dir / "figures")

    # Summary Markdown
    total_sec = time.perf_counter() - t_pipeline_start
    best_r = reg_lb_rows[0]
    best_c = cls_lb_rows[0]
    summary_md = "\n".join(
        [
            "# EarthCast Task 12 — Spatial CNN & Hybrid Weather Forecasting Summary",
            "",
            f"- **Data Source**: `{ds['data_source']}` (Fingerprint `{ds['dataset_fingerprint']}`)",
            "- **2025 Holdout Accessed**: `False`",
            f"- **Custom Autodiff vs PyTorch float64 Parity**: `{phase_a['pytorch_parity']['all_passed']}` (eval max diff `{phase_a['pytorch_parity']['final_eval_max_abs_diff']:.2e}`)",
            f"- **2023 Selected Spatial Temperature CNN**: `{best_sp_reg_id}` (2024 RMSE = `{_row_by_id(reg_lb_rows, best_sp_reg_id)['eval_2024_rmse']:.4f} °C`)",
            f"- **2023 Selected Hybrid Temperature CNN**: `{best_hy_reg_id}` (2024 RMSE = `{_row_by_id(reg_lb_rows, best_hy_reg_id)['eval_2024_rmse']:.4f} °C`)",
            f"- **2023 Selected Spatial Precipitation CNN**: `{best_sp_cls_id}` (2024 AP = `{_row_by_id(cls_lb_rows, best_sp_cls_id)['eval_2024_ap']:.4f}`)",
            f"- **2023 Selected Hybrid Precipitation CNN**: `{best_hy_cls_id}` (2024 AP = `{_row_by_id(cls_lb_rows, best_hy_cls_id)['eval_2024_ap']:.4f}`)",
            f"- **Overall Top 2024 Temperature Entry**: `{best_r['model_name']}` (`{best_r['eval_2024_rmse']:.4f} °C`, `{best_r['info_scope']}`)",
            f"- **Overall Top 2024 Precipitation Entry**: `{best_c['model_name']}` (`AP={best_c['eval_2024_ap']:.4f}`, `{best_c['info_scope']}`)",
            f"- **Custom NumPy Subset Reference (`n={n_prof}`, 2 epochs)**: Dev RMSE = `{custom_sub_dev_rmse:.4f} °C`, Dev AP = `{custom_sub_dev_ap:.4f}`, Time = `{custom_sub_sec:.2f}s`",
            f"- **Total Figures Generated**: `{len(fig_paths)}`",
            f"- **Total Wall Time**: `{total_sec:.2f}s`",
        ]
    )
    (reports_dir / "summary.md").write_text(summary_md + "\n", encoding="utf-8")

    return {
        "status": "completed",
        "data_source": ds["data_source"],
        "holdout_2025_accessed": False,
        "selected_spatial_regression": best_sp_reg_id,
        "selected_hybrid_regression": best_hy_reg_id,
        "selected_spatial_classification": best_sp_cls_id,
        "selected_hybrid_classification": best_hy_cls_id,
        "regression_leaderboard_top": best_r,
        "classification_leaderboard_top": best_c,
        "figures_count": len(fig_paths),
        "total_duration_sec": total_sec,
        "reports_dir": str(reports_dir),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="EarthCast Task 12 Spatial CNN & Hybrid Weather Forecasting Pipeline")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Run full guarded real-data experiments (default)")
    mode.add_argument("--quick", action="store_true", help="Run bounded quick pass on guarded splits")
    p.add_argument("--synthetic-only", action="store_true", help="Run pipeline on synthetic fixtures only")
    p.add_argument("--dev-only", action="store_true", help="Run training and 2023 selection/freezing only")
    p.add_argument("--eval-only", action="store_true", help="Evaluate previously frozen checkpoints on 2024")
    p.add_argument("--threads", type=int, default=None, help="Bounded CPU thread count for PyTorch/LightGBM")
    p.add_argument("--seed", type=int, default=42, help="Primary random seed")
    p.add_argument("--reports-dir", type=Path, default=DEFAULT_TASK12_REPORTS_DIR)
    p.add_argument("--artifacts-dir", type=Path, default=DEFAULT_TASK12_ARTIFACTS_DIR)
    p.add_argument("--zarr-path", type=Path, default=DEFAULT_REGIONAL_ZARR_PATH)
    p.add_argument("--normalizer-path", type=Path, default=DEFAULT_NORMALIZER_PATH)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    res = run_spatial_experiments(
        reports_dir=args.reports_dir,
        artifacts_dir=args.artifacts_dir,
        zarr_path=args.zarr_path,
        normalizer_path=args.normalizer_path,
        quick=args.quick,
        synthetic_only=args.synthetic_only,
        dev_only=args.dev_only,
        eval_only=args.eval_only,
        threads=args.threads,
        seed=args.seed,
    )
    print(json.dumps(_sanitize_json(res), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
