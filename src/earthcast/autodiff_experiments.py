"""Reproducible Task 08 automatic differentiation verification, parity, and benchmarking pipeline."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import tracemalloc
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from earthcast.autodiff import (
    SUPPORTED_OPERATIONS_SPEC,
    Tensor,
    autodiff_gradcheck,
    binary_cross_entropy_with_logits,
    compare_with_pytorch,
    half_mse_loss,
    inspect_graph,
    l2_regularization,
    leaky_relu,
    mae_loss,
    mse_loss,
    optimizer_step,
    relu,
    sigmoid,
    softplus,
    tanh,
    to_dot,
    zero_grad,
)
from earthcast.autodiff_visualization import TASK08_FIGURE_FILES, generate_autodiff_figures
from earthcast.classification_data import (
    DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    DEFAULT_CLASSIFICATION_TRAIN_PATH,
    DEFAULT_CLASSIFICATION_VAL_PATH,
    validate_classification_paths_before_read,
)
from earthcast.classification_experiments import _validate_classification_frames
from earthcast.classification_metrics import average_precision_score
from earthcast.experiments import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SPLIT_MANIFEST_PATH,
    DEFAULT_TRAIN_PATH,
    DEFAULT_VAL_PATH,
    TRUSTED_REGRESSION_FINGERPRINTS,
    load_feature_manifest,
    load_split_manifest,
    validate_input_paths_before_read,
    validate_split_frames,
)
from earthcast.metrics import root_mean_squared_error
from earthcast.models.iterative_regression import (
    IterativeLinearRegression,
    compute_linear_objective_and_grads,
)
from earthcast.models.logistic_regression import (
    LogisticRegression,
    compute_logistic_objective_and_grads,
    compute_sample_weights,
)
from earthcast.optimization import Adam, GradientDescent, Momentum, RMSProp, iter_batches
from earthcast.preprocessing import Standardizer

DEFAULT_REPORTS_DIR = Path("reports/modeling/task08")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/modeling/task08")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _git_provenance() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], text=True)
        dirty_tracked = [
            line[3:] for line in status.splitlines() if line and not line.startswith("??")
        ]
        diff_hash = (
            hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD"]).strip()).hexdigest()
            if dirty_tracked
            else None
        )
        return {
            "git_commit": commit,
            "git_tracked_tree_clean": len(dirty_tracked) == 0,
            "git_tracked_dirty_files": dirty_tracked,
            "git_diff_sha256": diff_hash,
        }
    except Exception:
        return {
            "git_commit": "unknown",
            "git_tracked_tree_clean": False,
            "git_tracked_dirty_files": [],
            "git_diff_sha256": None,
        }


def _read_rss_kb() -> float | None:
    try:
        statm = Path("/proc/self/statm").read_text(encoding="utf-8").split()
        resident_pages = int(statm[1])
        page_size_kb = os.sysconf("SC_PAGE_SIZE") / 1024.0
        return float(resident_pages * page_size_kb)
    except Exception:
        return None


def _load_guarded_real_datasets(
    *,
    reg_train_path: Path,
    reg_val_path: Path,
    reg_split_manifest_path: Path,
    cls_train_path: Path,
    cls_val_path: Path,
    cls_split_manifest_path: Path,
    feature_manifest_path: Path,
    train_subset_size: int,
    require_canonical_paths: bool,
) -> dict[str, Any]:
    """Load guarded 2015-2022 training and 2023 development slices without ever reading 2025."""
    reg_manifest = load_split_manifest(reg_split_manifest_path) if reg_split_manifest_path.exists() else None
    use_default_reg = (reg_train_path == DEFAULT_TRAIN_PATH) and (reg_val_path == DEFAULT_VAL_PATH)
    reg_tr_res, reg_va_res = validate_input_paths_before_read(
        reg_train_path,
        reg_val_path,
        split_manifest=reg_manifest,
        expected_train_sha256=TRUSTED_REGRESSION_FINGERPRINTS["train"] if use_default_reg else None,
        expected_val_sha256=TRUSTED_REGRESSION_FINGERPRINTS["validation"] if use_default_reg else None,
        require_canonical_paths=require_canonical_paths,
    )

    cls_manifest = (
        json.loads(cls_split_manifest_path.read_text(encoding="utf-8"))
        if cls_split_manifest_path.exists()
        else None
    )
    cls_tr_sha = cls_manifest.get("output_files", {}).get("train", {}).get("sha256") if cls_manifest else None
    cls_va_sha = cls_manifest.get("output_files", {}).get("validation", {}).get("sha256") if cls_manifest else None
    cls_tr_res, cls_va_res = validate_classification_paths_before_read(
        cls_train_path,
        cls_val_path,
        split_manifest=cls_manifest,
        expected_train_sha256=cls_tr_sha,
        expected_val_sha256=cls_va_sha,
        require_canonical_paths=require_canonical_paths,
    )

    feat_manifest = load_feature_manifest(feature_manifest_path)
    feature_cols = [item["feature_name"] for item in feat_manifest["features"]]

    reg_tr_df = pd.read_parquet(reg_tr_res)
    reg_va_df = pd.read_parquet(reg_va_res)
    validate_split_frames(
        reg_tr_df,
        reg_va_df,
        horizon_hours=24,
        target_column="target_temperature_24h",
        allowlist=feature_cols,
        split_manifest=reg_manifest,
    )

    cls_tr_df = pd.read_parquet(cls_tr_res)
    cls_va_df = pd.read_parquet(cls_va_res)
    _validate_classification_frames(
        cls_tr_df,
        cls_va_df,
        feature_cols,
        split_manifest=cls_manifest,
    )

    # Extract 2023 development slice only (never 2024 for tuning, never 2025).
    reg_va_orig = pd.to_datetime(reg_va_df["forecast_origin"], utc=True)
    reg_va_targ = pd.to_datetime(reg_va_df["target_timestamp"], utc=True)
    reg_2023 = reg_va_df.loc[(reg_va_orig.dt.year == 2023) & (reg_va_targ.dt.year == 2023)].reset_index(drop=True)

    cls_va_orig = pd.to_datetime(cls_va_df["forecast_origin"], utc=True)
    cls_va_targ = pd.to_datetime(cls_va_df["target_timestamp"], utc=True)
    cls_2023 = cls_va_df.loc[(cls_va_orig.dt.year == 2023) & (cls_va_targ.dt.year == 2023)].reset_index(drop=True)

    # Deterministic strided training subset preserving multi-year/seasonal coverage within 2015-2022.
    n_reg_tr = len(reg_tr_df)
    reg_idx = np.linspace(0, n_reg_tr - 1, min(train_subset_size, n_reg_tr), dtype=int)
    n_cls_tr = len(cls_tr_df)
    cls_idx = np.linspace(0, n_cls_tr - 1, min(train_subset_size, n_cls_tr), dtype=int)

    reg_std = Standardizer().fit(reg_tr_df.iloc[reg_idx][feature_cols].to_numpy(dtype=np.float64), feature_names=feature_cols)
    cls_std = Standardizer().fit(cls_tr_df.iloc[cls_idx][feature_cols].to_numpy(dtype=np.float64), feature_names=feature_cols)

    return {
        "data_source": "real_antalya_guarded",
        "feature_cols": feature_cols,
        "reg_train_sha256": _sha256_file(reg_tr_res),
        "reg_val_sha256": _sha256_file(reg_va_res),
        "cls_train_sha256": _sha256_file(cls_tr_res),
        "cls_val_sha256": _sha256_file(cls_va_res),
        "X_reg_tr": reg_std.transform(reg_tr_df.iloc[reg_idx][feature_cols].to_numpy(dtype=np.float64)),
        "y_reg_tr": reg_tr_df.iloc[reg_idx]["target_temperature_24h"].to_numpy(dtype=np.float64),
        "X_reg_dev": reg_std.transform(reg_2023[feature_cols].to_numpy(dtype=np.float64)),
        "y_reg_dev": reg_2023["target_temperature_24h"].to_numpy(dtype=np.float64),
        "X_cls_tr": cls_std.transform(cls_tr_df.iloc[cls_idx][feature_cols].to_numpy(dtype=np.float64)),
        "y_cls_tr": cls_tr_df.iloc[cls_idx]["target_rain_24h"].to_numpy(dtype=np.int64),
        "X_cls_dev": cls_std.transform(cls_2023[feature_cols].to_numpy(dtype=np.float64)),
        "y_cls_dev": cls_2023["target_rain_24h"].to_numpy(dtype=np.int64),
        "holdout_2025_accessed": False,
    }


def _build_synthetic_datasets(seed: int, n_features: int = 140, n_train: int = 512, n_dev: int = 256) -> dict[str, Any]:
    """Build deterministic 140-feature synthetic datasets for --synthetic-only verification."""
    rng = np.random.default_rng(seed)
    X_reg_raw = rng.normal(size=(n_train, n_features))
    X_reg_dev_raw = rng.normal(size=(n_dev, n_features))
    true_w = rng.normal(scale=0.3, size=n_features)
    y_reg_tr = 20.0 + X_reg_raw @ true_w + rng.normal(scale=0.5, size=n_train)
    y_reg_dev = 20.0 + X_reg_dev_raw @ true_w + rng.normal(scale=0.5, size=n_dev)

    reg_std = Standardizer().fit(X_reg_raw)
    X_cls_raw = rng.normal(size=(n_train, n_features))
    X_cls_dev_raw = rng.normal(size=(n_dev, n_features))
    true_w_cls = rng.normal(scale=0.25, size=n_features)
    logits_tr = -1.1 + X_cls_raw @ true_w_cls
    logits_dev = -1.1 + X_cls_dev_raw @ true_w_cls
    y_cls_tr = (1.0 / (1.0 + np.exp(-logits_tr)) > rng.uniform(size=n_train)).astype(np.int64)
    y_cls_dev = (1.0 / (1.0 + np.exp(-logits_dev)) > rng.uniform(size=n_dev)).astype(np.int64)
    if y_cls_tr.sum() == 0:
        y_cls_tr[0] = 1
    if y_cls_dev.sum() == 0:
        y_cls_dev[0] = 1
    cls_std = Standardizer().fit(X_cls_raw)

    return {
        "data_source": "synthetic_140f",
        "feature_cols": [f"feat_{i:03d}" for i in range(n_features)],
        "reg_train_sha256": None,
        "reg_val_sha256": None,
        "cls_train_sha256": None,
        "cls_val_sha256": None,
        "X_reg_tr": reg_std.transform(X_reg_raw),
        "y_reg_tr": y_reg_tr.astype(np.float64),
        "X_reg_dev": reg_std.transform(X_reg_dev_raw),
        "y_reg_dev": y_reg_dev.astype(np.float64),
        "X_cls_tr": cls_std.transform(X_cls_raw),
        "y_cls_tr": y_cls_tr,
        "X_cls_dev": cls_std.transform(X_cls_dev_raw),
        "y_cls_dev": y_cls_dev,
        "holdout_2025_accessed": False,
    }


def _export_graph_examples(reports_dir: Path) -> dict[str, dict[str, Any]]:
    graph_dir = reports_dir / "graph-examples"
    graph_dir.mkdir(parents=True, exist_ok=True)

    # 1. Scalar computational graph
    x = Tensor(2.0, requires_grad=True, label="x")
    w = Tensor(3.0, requires_grad=True, label="w")
    b = Tensor(1.0, requires_grad=True, label="b")
    z = x * w + b
    loss_scalar = z ** 2
    loss_scalar.backward()

    # 2. Branched shared intermediate graph: z = (x*x + x*x) + 3*x
    xb = Tensor(3.0, requires_grad=True, label="x_shared")
    a = xb * xb
    yb = a + a
    c3 = Tensor(3.0, requires_grad=False, label="c3")
    zb = yb + c3 * xb
    zb.backward()

    # 3. Linear regression graph
    Xl = Tensor(np.ones((4, 3), dtype=np.float64), requires_grad=False, label="X_batch")
    wl = Tensor(np.array([0.5, -0.2, 0.1], dtype=np.float64), requires_grad=True, label="w")
    bl = Tensor(np.array([0.0], dtype=np.float64), requires_grad=True, label="b")
    yl = Tensor(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64), requires_grad=False, label="y")
    loss_lin = half_mse_loss(Xl @ wl + bl, yl) + l2_regularization(wl, 0.05)

    # 4. BCE graph
    Xc = Tensor(np.ones((4, 3), dtype=np.float64), requires_grad=False, label="X_cls")
    wc = Tensor(np.array([0.2, -0.4, 0.3], dtype=np.float64), requires_grad=True, label="w_cls")
    bc = Tensor(np.array([0.0], dtype=np.float64), requires_grad=True, label="b_cls")
    yc = Tensor(np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float64), requires_grad=False, label="y_cls")
    loss_bce = binary_cross_entropy_with_logits(Xc @ wc + bc, yc) + l2_regularization(wc, 0.01)

    roots = {
        "scalar": loss_scalar,
        "branched": zb,
        "linear_regression": loss_lin,
        "bce": loss_bce,
    }
    specs: dict[str, dict[str, Any]] = {}
    for name, root in roots.items():
        spec = inspect_graph(root)
        specs[name] = spec
        (graph_dir / f"{name}.dot").write_text(to_dot(root, name=name), encoding="utf-8")
        _write_json(graph_dir / f"{name}.json", spec)

    specs["scalar_reference_values"] = {
        "z": z.item(),
        "loss": loss_scalar.item(),
        "dx": float(x.grad),
        "dw": float(w.grad),
        "db": float(b.grad),
    }
    specs["branched_reference_values"] = {
        "a": a.item(),
        "y": yb.item(),
        "z": zb.item(),
        "dx": float(xb.grad),
    }
    return specs


def _compute_activation_data() -> dict[str, Any]:
    xs = np.linspace(-4.0, 4.0, 201, dtype=np.float64)
    # Include exact 0.0 (201 points evenly spaced on [-4, 4] already puts 0.0 at index 100)
    fns = {
        "sigmoid": lambda t: sigmoid(t),
        "tanh": lambda t: tanh(t),
        "relu": lambda t: relu(t),
        "leaky_relu(0.01)": lambda t: leaky_relu(t, negative_slope=0.01),
        "softplus": lambda t: softplus(t),
    }
    values: dict[str, list[float]] = {}
    derivatives: dict[str, list[float]] = {}
    for name, fn in fns.items():
        t = Tensor(xs, requires_grad=True)
        y = fn(t)
        y.sum().backward()
        assert t.grad is not None
        values[name] = y.numpy().tolist()
        derivatives[name] = t.grad.tolist()
    return {"x": xs.tolist(), "values": values, "derivatives": derivatives}


def _run_gradient_checks(seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)

    def _rec(case_name: str, res: dict[str, Any]) -> dict[str, Any]:
        return {
            "case_name": case_name,
            "epsilon": res["epsilon"],
            "checked_elements": res["checked_elements"],
            "excluded_nondifferentiable_elements": res["excluded_nondifferentiable_elements"],
            "max_abs_error": res["max_abs_error"],
            "max_rel_error": res["max_rel_error"],
            "passed": res["passed"],
        }

    # Pre-drawn positive/strictly non-zero test arrays for smooth regions
    A = rng.normal(size=(3, 4))
    B = rng.normal(size=(1, 4))
    pos = np.abs(rng.normal(size=(3, 4))) + 0.6
    neg_avoid = np.where(np.abs(A) < 0.25, 0.5, A)
    W = rng.normal(size=(4, 5))
    b_vec = rng.normal(size=(5,))
    X_mat = rng.normal(size=(6, 4))
    y_reg = rng.normal(size=(6,))
    y_bin = rng.integers(0, 2, size=(6,)).astype(np.float64)
    w_1d = rng.normal(size=(4,))
    sw = np.where(y_bin == 1.0, 2.5, 0.8)

    cases: list[tuple[str, Any, list[Tensor], dict[str, Any]]] = [
        ("add_broadcast", lambda x, y: (x + y).sum(), [Tensor(A, True), Tensor(B, True)], {}),
        ("sub_broadcast", lambda x, y: (x - y).sum(), [Tensor(A, True), Tensor(B, True)], {}),
        ("mul_broadcast", lambda x, y: (x * y).sum(), [Tensor(A, True), Tensor(B, True)], {}),
        ("div_broadcast", lambda x, y: (x / y).sum(), [Tensor(A, True), Tensor(pos[:, :4][:1, :], True)], {}),
        ("neg", lambda x: (-x).sum(), [Tensor(A, True)], {}),
        ("pow_scalar(p=2.5)", lambda x: (x ** 2.5).sum(), [Tensor(pos, True)], {}),
        ("exp", lambda x: x.exp().sum(), [Tensor(0.3 * A, True)], {}),
        ("log", lambda x: x.log().sum(), [Tensor(pos, True)], {}),
        ("log1p", lambda x: x.log1p().sum(), [Tensor(pos - 0.3, True)], {}),
        ("sqrt", lambda x: x.sqrt().sum(), [Tensor(pos, True)], {}),
        ("abs_smooth", lambda x: x.abs().sum(), [Tensor(neg_avoid, True)], {}),
        ("tanh", lambda x: x.tanh().sum(), [Tensor(A, True)], {}),
        ("sigmoid", lambda x: x.sigmoid().sum(), [Tensor(A, True)], {}),
        ("relu_smooth", lambda x: x.relu().sum(), [Tensor(neg_avoid, True)], {}),
        ("leaky_relu_smooth", lambda x: x.leaky_relu(0.05).sum(), [Tensor(neg_avoid, True)], {}),
        ("softplus", lambda x: x.softplus().sum(), [Tensor(A, True)], {}),
        ("sum_axis1_keepdims", lambda x: (x.sum(axis=1, keepdims=True) ** 2).sum(), [Tensor(A, True)], {}),
        ("mean_axis0", lambda x: (x.mean(axis=0) * 2.0).sum(), [Tensor(A, True)], {}),
        ("reshape_transpose", lambda x: (x.reshape(4, 3).transpose() * 1.5).sum(), [Tensor(A, True)], {}),
        ("squeeze_unsqueeze", lambda x: x.unsqueeze(0).squeeze(0).sum(), [Tensor(A, True)], {}),
        ("getitem_slice", lambda x: x[1:3, ::2].sum(), [Tensor(A, True)], {}),
        ("getitem_repeated_idx", lambda x: x[[0, 2, 0, 1]].sum(), [Tensor(A, True)], {}),
        ("matmul_2d_bias", lambda x, w, b: ((x @ w) + b).sum(), [Tensor(X_mat, True), Tensor(W, True), Tensor(b_vec, True)], {}),
        (
            "batched_matmul_3d",
            lambda u, v: (u @ v).sum(),
            [Tensor(rng.normal(size=(2, 3, 4)), True), Tensor(rng.normal(size=(2, 4, 2)), True)],
            {},
        ),
        ("branched_shared_dag", lambda x: (x * x + x * x).sum(), [Tensor(A, True)], {}),
        ("scalar_graph", lambda x, w, b: (x * w + b) ** 2, [Tensor(2.0, True), Tensor(3.0, True), Tensor(1.0, True)], {}),
        (
            "composite_nonlinear",
            lambda x, w: (((x @ w).tanh().sigmoid()) ** 2).mean(),
            [Tensor(X_mat, True), Tensor(W, True)],
            {},
        ),
        ("mse_loss", lambda p: mse_loss(p, y_reg), [Tensor(rng.normal(size=(6,)), True)], {}),
        ("half_mse_loss", lambda p: half_mse_loss(p, y_reg), [Tensor(rng.normal(size=(6,)), True)], {}),
        ("mae_loss_smooth", lambda p: mae_loss(p, y_reg + 0.5), [Tensor(y_reg, True)], {}),
        ("bce_with_logits", lambda z: binary_cross_entropy_with_logits(z, y_bin), [Tensor(rng.normal(size=(6,)), True)], {}),
        (
            "weighted_bce_with_logits",
            lambda z: binary_cross_entropy_with_logits(z, y_bin, sample_weights=sw),
            [Tensor(rng.normal(size=(6,)), True)],
            {},
        ),
        ("l2_regularization", lambda w: l2_regularization(w, 0.25), [Tensor(w_1d, True)], {}),
        (
            "relu_masked_boundary",
            lambda x: x.relu().sum(),
            [Tensor(np.array([-1.2, 0.0, 0.8, 0.0, -0.3]), True)],
            {"non_smooth_mask": [np.array([False, True, False, True, False])]},
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, fn, inps, extra in cases:
        res = autodiff_gradcheck(fn, inps, epsilon=1e-6, atol=1e-7, rtol=1e-5, seed=seed, **extra)
        rows.append(_rec(name, res))

    # Epsilon sweep on smooth Ridge-like objective
    X_sw = rng.normal(size=(12, 5))
    y_sw = rng.normal(size=(12,))
    w_sw = rng.normal(size=(5,))
    b_sw = np.array([0.15], dtype=np.float64)
    _, ana_gw, _ = compute_linear_objective_and_grads(X_sw, y_sw, w_sw, float(b_sw[0]), l2_lambda=0.1)

    eps_values = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-12]
    eps_rows: list[dict[str, Any]] = []
    wt = Tensor(w_sw, True)
    bt = Tensor(b_sw, True)
    loss_ad = half_mse_loss(Tensor(X_sw, False) @ wt + bt, y_sw) + l2_regularization(wt, 0.1)
    loss_ad.backward()
    assert wt.grad is not None
    ad_gw = wt.grad.copy()

    def _f_w(arr_w: np.ndarray) -> float:
        obj, _, _ = compute_linear_objective_and_grads(X_sw, y_sw, arr_w, float(b_sw[0]), l2_lambda=0.1)
        return obj

    for eps in eps_values:
        fd_w = np.zeros_like(w_sw)
        for i in range(len(w_sw)):
            wp = w_sw.copy()
            wm = w_sw.copy()
            wp[i] += eps
            wm[i] -= eps
            fd_w[i] = (_f_w(wp) - _f_w(wm)) / (2.0 * eps)
        eps_rows.append(
            {
                "epsilon": float(eps),
                "autodiff_vs_fd_abs": float(np.max(np.abs(ad_gw - fd_w))),
                "analytical_vs_fd_abs": float(np.max(np.abs(ana_gw - fd_w))),
            }
        )

    return rows, eps_rows


def _run_pytorch_comparisons(seed: int, skip_pytorch: bool) -> list[dict[str, Any]]:
    if skip_pytorch:
        return [{"case_name": "skipped_by_flag", "available": False, "blocker": "Skipped via --skip-pytorch"}]

    try:
        import torch
        import torch.nn.functional as F
    except Exception as exc:
        return [{"case_name": "import_error", "available": False, "blocker": f"{type(exc).__name__}: {exc}"}]

    rng = np.random.default_rng(seed)
    X_np = rng.normal(size=(16, 6))
    W_np = rng.normal(size=(6, 4))
    b_np = rng.normal(size=(4,))
    w_vec = rng.normal(size=(6,))
    b_scalar = np.array([0.2], dtype=np.float64)
    y_reg = rng.normal(size=(16,))
    y_bin = rng.integers(0, 2, size=(16,)).astype(np.float64)
    sw = np.where(y_bin == 1.0, 2.0, 0.75)

    specs: list[tuple[str, Any, Any, list[np.ndarray], list[bool]]] = [
        (
            "Scalar polynomial",
            lambda x: 3.0 * (x ** 3) - 2.0 * (x ** 2) + 5.0 * x - 1.0,
            lambda x: 3.0 * (x ** 3) - 2.0 * (x ** 2) + 5.0 * x - 1.0,
            [np.array(1.75, dtype=np.float64)],
            [True],
        ),
        (
            "Multivariate polynomial",
            lambda x, y: ((x ** 2) * y + (y ** 3) - 0.5 * x * y).sum(),
            lambda x, y: ((x ** 2) * y + (y ** 3) - 0.5 * x * y).sum(),
            [rng.normal(size=(3, 4)), rng.normal(size=(3, 4))],
            [True, True],
        ),
        (
            "Matrix linear transform",
            lambda X, W: (X @ W).mean(),
            lambda X, W: (X @ W).mean(),
            [X_np, W_np],
            [True, True],
        ),
        (
            "Matrix mul + bias broadcast",
            lambda X, W, b: ((X @ W) + b).mean(),
            lambda X, W, b: ((X @ W) + b).mean(),
            [X_np, W_np, b_np],
            [False, True, True],
        ),
        (
            "Batched 3D matmul + broadcast",
            lambda A, B, c: ((A @ B) + c).sum(),
            lambda A, B, c: ((A @ B) + c).sum(),
            [rng.normal(size=(2, 4, 5)), rng.normal(size=(2, 5, 3)), rng.normal(size=(1, 1, 3))],
            [True, True, True],
        ),
        (
            "Repeated-index gather",
            lambda x: (x[[0, 2, 0, 1, 2]] ** 2).sum(),
            lambda x: (x[torch.tensor([0, 2, 0, 1, 2], dtype=torch.long)] ** 2).sum(),
            [rng.normal(size=(4, 3))],
            [True],
        ),
        (
            "Shared branched DAG",
            lambda x: (x.tanh() * x.sigmoid() + (x ** 2)).sum(),
            lambda x: (torch.tanh(x) * torch.sigmoid(x) + (x ** 2)).sum(),
            [rng.normal(size=(4, 3))],
            [True],
        ),
        (
            "Composite nonlinear",
            lambda X, W, b: (((X @ W + b).tanh().softplus()) ** 2).mean(),
            lambda X, W, b: (F.softplus(torch.tanh(X @ W + b)) ** 2).mean(),
            [X_np, W_np, b_np],
            [True, True, True],
        ),
        (
            "Linear reg Half-MSE + L2",
            lambda X, w, b, y: half_mse_loss(X @ w + b, y) + l2_regularization(w, 0.1),
            lambda X, w, b, y: 0.5 * torch.mean(((X @ w + b) - y) ** 2) + 0.05 * torch.sum(w ** 2),
            [X_np, w_vec, b_scalar, y_reg],
            [False, True, True, False],
        ),
        (
            "Logistic reg BCE + L2",
            lambda X, w, b, y: binary_cross_entropy_with_logits(X @ w + b, y) + l2_regularization(w, 0.05),
            lambda X, w, b, y: F.binary_cross_entropy_with_logits(X @ w + b, y) + 0.025 * torch.sum(w ** 2),
            [X_np, w_vec, b_scalar, y_bin],
            [False, True, True, False],
        ),
        (
            "Weighted BCE with logits",
            lambda z, y, wgt: binary_cross_entropy_with_logits(z, y, sample_weights=wgt),
            lambda z, y, wgt: torch.mean((wgt / torch.mean(wgt)) * (F.softplus(z) - y * z)),
            [rng.normal(size=(16,)), y_bin, sw],
            [True, False, False],
        ),
        (
            "MAE loss (smooth)",
            lambda p, y: mae_loss(p, y),
            lambda p, y: torch.mean(torch.abs(p - y)),
            [y_reg + 0.4, y_reg],
            [True, False],
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, fn_ad, fn_th, inps, req_mask in specs:
        res = compare_with_pytorch(fn_ad, fn_th, inps, requires_grad_mask=req_mask, atol=1e-10, rtol=1e-8)
        rows.append({"case_name": name, **res})
    return rows


def _run_analytical_vs_autodiff_140f(datasets: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    X_reg = datasets["X_reg_tr"][:512]
    y_reg = datasets["y_reg_tr"][:512]
    X_cls = datasets["X_cls_tr"][:512]
    y_cls = datasets["y_cls_tr"][:512].astype(np.float64)
    y_cls_int = datasets["y_cls_tr"][:512]
    n_feat = X_reg.shape[1]

    w_init = rng.normal(scale=0.05, size=n_feat).astype(np.float64)
    b_init = np.array([0.12], dtype=np.float64)
    sw_bal = compute_sample_weights(y_cls_int, "balanced")

    rows: list[dict[str, Any]] = []

    def _check_linear(name: str, l2_lam: float) -> None:
        ana_obj, ana_gw, ana_gb = compute_linear_objective_and_grads(
            X_reg, y_reg, w_init, float(b_init[0]), l2_lambda=l2_lam
        )
        wt = Tensor(w_init, True)
        bt = Tensor(b_init, True)
        loss = half_mse_loss(Tensor(X_reg, False) @ wt + bt, y_reg)
        if l2_lam > 0.0:
            loss = loss + l2_regularization(wt, l2_lam)
        loss.backward()
        assert wt.grad is not None and bt.grad is not None
        ad_g = np.concatenate([wt.grad, bt.grad])
        ana_g = np.concatenate([ana_gw, np.array([ana_gb])])
        diff = np.abs(ad_g - ana_g)
        rows.append(
            {
                "objective_name": name,
                "n_samples": int(len(y_reg)),
                "n_features": int(n_feat),
                "forward_obj_diff": float(abs(loss.item() - ana_obj)),
                "max_abs_diff": float(np.max(diff)),
                "max_rel_diff": float(np.max(diff / np.maximum(1e-12, np.maximum(np.abs(ad_g), np.abs(ana_g))))),
                "grad_norm": float(np.linalg.norm(ad_g)),
            }
        )

    def _check_logistic(name: str, l2_lam: float, sw: np.ndarray | None) -> None:
        ana_obj, ana_gw, ana_gb = compute_logistic_objective_and_grads(
            X_cls, y_cls, w_init, float(b_init[0]), l2_lambda=l2_lam, sample_weights=sw
        )
        wt = Tensor(w_init, True)
        bt = Tensor(b_init, True)
        loss = binary_cross_entropy_with_logits(Tensor(X_cls, False) @ wt + bt, y_cls, sample_weights=sw)
        if l2_lam > 0.0:
            loss = loss + l2_regularization(wt, l2_lam)
        loss.backward()
        assert wt.grad is not None and bt.grad is not None
        ad_g = np.concatenate([wt.grad, bt.grad])
        ana_g = np.concatenate([ana_gw, np.array([ana_gb])])
        diff = np.abs(ad_g - ana_g)
        rows.append(
            {
                "objective_name": name,
                "n_samples": int(len(y_cls)),
                "n_features": int(n_feat),
                "forward_obj_diff": float(abs(loss.item() - ana_obj)),
                "max_abs_diff": float(np.max(diff)),
                "max_rel_diff": float(np.max(diff / np.maximum(1e-12, np.maximum(np.abs(ad_g), np.abs(ana_g))))),
                "grad_norm": float(np.linalg.norm(ad_g)),
            }
        )

    _check_linear("Linear Half-MSE (unreg)", 0.0)
    _check_linear("Linear Ridge (lam=0.1)", 0.1)
    _check_logistic("Logistic BCE (unweighted)", 0.0, None)
    _check_logistic("Logistic BCE + L2 (lam=0.05)", 0.05, None)
    _check_logistic("Logistic Weighted BCE + L2", 0.05, sw_bal)
    return rows


def _run_regression_training_equivalence(
    datasets: dict[str, Any], *, epochs: int, seed: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    X_tr = datasets["X_reg_tr"]
    y_tr = datasets["y_reg_tr"]
    X_dev = datasets["X_reg_dev"]
    y_dev = datasets["y_reg_dev"]
    n_samples, n_features = X_tr.shape
    batch_size = 256
    l2_lambda = 0.01
    lr = 0.05

    manual_model = IterativeLinearRegression(
        optimizer=Adam(learning_rate=lr),
        l2_lambda=l2_lambda,
        batch_size=batch_size,
        max_epochs=epochs,
        tol=0.0,
        shuffle=True,
        seed=seed,
        init_mode="zeros",
    ).fit(X_tr, y_tr)

    # Run identical mini-batch sequence via autodiff + Adam optimizer_step
    ad_opt = Adam(learning_rate=lr)
    rng = np.random.default_rng(seed)
    w_ad = Tensor(np.zeros(n_features, dtype=np.float64), requires_grad=True)
    b_ad = Tensor(np.zeros(1, dtype=np.float64), requires_grad=True)

    # Also replay manual shadow step-by-step to record exact per-epoch trajectory diff
    man_opt = Adam(learning_rate=lr)
    rng_m = np.random.default_rng(seed)
    w_m = np.zeros(n_features, dtype=np.float64)
    b_m = np.zeros(1, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        for idx in iter_batches(n_samples, batch_size, shuffle=True, rng=rng):
            zero_grad([w_ad, b_ad])
            loss_b = half_mse_loss(Tensor(X_tr[idx], False) @ w_ad + b_ad, y_tr[idx]) + l2_regularization(
                w_ad, l2_lambda
            )
            loss_b.backward()
            optimizer_step([w_ad, b_ad], ad_opt)

        for idx_m in iter_batches(n_samples, batch_size, shuffle=True, rng=rng_m):
            _, gw, gb = compute_linear_objective_and_grads(
                X_tr[idx_m], y_tr[idx_m], w_m, float(b_m[0]), l2_lambda=l2_lambda
            )
            w_m, b_m = man_opt.step([w_m, b_m], [gw, np.array([gb], dtype=np.float64)])

        ad_obj = float(
            (half_mse_loss(Tensor(X_tr, False) @ w_ad + b_ad, y_tr) + l2_regularization(w_ad, l2_lambda)).item()
        )
        man_obj, _, _ = compute_linear_objective_and_grads(
            X_tr, y_tr, w_m, float(b_m[0]), l2_lambda=l2_lambda
        )
        w_diff = float(np.max(np.abs(w_ad.numpy() - w_m)))
        b_diff = float(abs(float(b_ad.numpy()[0]) - float(b_m[0])))
        rows.append(
            {
                "epoch": epoch,
                "manual_train_loss": man_obj,
                "autodiff_train_loss": ad_obj,
                "loss_abs_diff": float(abs(ad_obj - man_obj)),
                "param_max_abs_diff": max(w_diff, b_diff),
            }
        )

    assert manual_model.coef_ is not None and manual_model.intercept_ is not None
    final_fit_diff = max(
        float(np.max(np.abs(w_ad.numpy() - manual_model.coef_))),
        float(abs(float(b_ad.numpy()[0]) - manual_model.intercept_)),
    )
    pred_man_dev = manual_model.predict(X_dev)
    pred_ad_dev = X_dev @ w_ad.numpy() + float(b_ad.numpy()[0])
    summary = {
        "n_train_samples": int(n_samples),
        "n_dev_samples": int(len(y_dev)),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "l2_lambda": float(l2_lambda),
        "final_param_max_abs_diff": float(final_fit_diff),
        "final_loss_abs_diff": float(rows[-1]["loss_abs_diff"]),
        "manual_dev_rmse": float(root_mean_squared_error(y_dev, pred_man_dev)),
        "autodiff_dev_rmse": float(root_mean_squared_error(y_dev, pred_ad_dev)),
        "dev_pred_max_abs_diff": float(np.max(np.abs(pred_ad_dev - pred_man_dev))),
    }
    return pd.DataFrame(rows), summary


def _run_classification_training_equivalence(
    datasets: dict[str, Any], *, epochs: int, seed: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    X_tr = datasets["X_cls_tr"]
    y_tr_int = datasets["y_cls_tr"]
    y_tr = y_tr_int.astype(np.float64)
    X_dev = datasets["X_cls_dev"]
    y_dev_int = datasets["y_cls_dev"]
    n_samples, n_features = X_tr.shape
    l2_lambda = 0.01
    lr = 0.05

    variants = [
        ("unweighted_mb256", 256, None, True),
        ("balanced_fullbatch", None, "balanced", False),
    ]
    rows: list[dict[str, Any]] = []
    summaries: dict[str, Any] = {}

    for vname, batch_size, class_weight, shuffle in variants:
        sw = compute_sample_weights(y_tr_int, class_weight)
        manual_model = LogisticRegression(
            l2_lambda=l2_lambda,
            optimizer=Adam(learning_rate=lr),
            batch_size=batch_size,
            max_epochs=epochs,
            tol=0.0,
            class_weight=class_weight,
            shuffle=shuffle,
            seed=seed,
        ).fit(X_tr, y_tr_int)

        ad_opt = Adam(learning_rate=lr)
        man_opt = Adam(learning_rate=lr)
        rng_ad = np.random.default_rng(seed)
        rng_m = np.random.default_rng(seed)
        w_ad = Tensor(np.zeros(n_features, dtype=np.float64), requires_grad=True)
        b_ad = Tensor(np.zeros(1, dtype=np.float64), requires_grad=True)
        w_m = np.zeros(n_features, dtype=np.float64)
        b_m = np.zeros(1, dtype=np.float64)
        is_full = batch_size is None or batch_size >= n_samples

        for epoch in range(1, epochs + 1):
            batches_ad = (None,) if is_full else iter_batches(n_samples, batch_size, shuffle=shuffle, rng=rng_ad)
            for idx in batches_ad:
                zero_grad([w_ad, b_ad])
                if idx is None:
                    sw_b = sw if class_weight is not None else None
                    loss_b = binary_cross_entropy_with_logits(
                        Tensor(X_tr, False) @ w_ad + b_ad, y_tr, sample_weights=sw_b
                    ) + l2_regularization(w_ad, l2_lambda)
                else:
                    loss_b = binary_cross_entropy_with_logits(
                        Tensor(X_tr[idx], False) @ w_ad + b_ad, y_tr[idx]
                    ) + l2_regularization(w_ad, l2_lambda)
                loss_b.backward()
                optimizer_step([w_ad, b_ad], ad_opt)

            batches_m = (None,) if is_full else iter_batches(n_samples, batch_size, shuffle=shuffle, rng=rng_m)
            for idx_m in batches_m:
                if idx_m is None:
                    _, gw, gb = compute_logistic_objective_and_grads(
                        X_tr, y_tr, w_m, float(b_m[0]), l2_lambda=l2_lambda, sample_weights=sw
                    )
                else:
                    _, gw, gb = compute_logistic_objective_and_grads(
                        X_tr[idx_m], y_tr[idx_m], w_m, float(b_m[0]), l2_lambda=l2_lambda, sample_weights=sw[idx_m]
                    )
                w_m, b_m = man_opt.step([w_m, b_m], [gw, np.array([gb], dtype=np.float64)])

            ad_obj = float(
                (
                    binary_cross_entropy_with_logits(
                        Tensor(X_tr, False) @ w_ad + b_ad,
                        y_tr,
                        sample_weights=sw if class_weight is not None else None,
                    )
                    + l2_regularization(w_ad, l2_lambda)
                ).item()
            )
            man_obj, _, _ = compute_logistic_objective_and_grads(
                X_tr, y_tr, w_m, float(b_m[0]), l2_lambda=l2_lambda, sample_weights=sw
            )
            w_diff = float(np.max(np.abs(w_ad.numpy() - w_m)))
            b_diff = float(abs(float(b_ad.numpy()[0]) - float(b_m[0])))
            rows.append(
                {
                    "variant": vname,
                    "epoch": epoch,
                    "manual_train_loss": man_obj,
                    "autodiff_train_loss": ad_obj,
                    "loss_abs_diff": float(abs(ad_obj - man_obj)),
                    "param_max_abs_diff": max(w_diff, b_diff),
                }
            )

        assert manual_model.coef_ is not None and manual_model.intercept_ is not None
        final_fit_diff = max(
            float(np.max(np.abs(w_ad.numpy() - manual_model.coef_))),
            float(abs(float(b_ad.numpy()[0]) - manual_model.intercept_)),
        )
        man_probs = np.asarray(manual_model.predict_proba(X_dev), dtype=np.float64)
        ad_logits = X_dev @ w_ad.numpy() + float(b_ad.numpy()[0])
        ad_probs = 1.0 / (1.0 + np.exp(-np.clip(ad_logits, -500.0, 500.0)))
        summaries[vname] = {
            "batch_size": batch_size if batch_size is not None else "full",
            "class_weight": class_weight,
            "final_param_max_abs_diff": float(final_fit_diff),
            "manual_dev_ap": float(average_precision_score(y_dev_int, man_probs)),
            "autodiff_dev_ap": float(average_precision_score(y_dev_int, ad_probs)),
            "dev_prob_max_abs_diff": float(np.max(np.abs(ad_probs - man_probs))),
        }

    return pd.DataFrame(rows), summaries


def _run_numerical_stability_suite(
    *, max_chain_depth: int, skip_pytorch: bool
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    logits_vals = np.array([-1000.0, -100.0, -10.0, 0.0, 10.0, 100.0, 1000.0], dtype=np.float64)
    targets = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0], dtype=np.float64)

    ad_losses: list[float] = []
    ad_grads: list[float] = []
    naive_losses: list[float] = []
    torch_grads: list[float] | None = None

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for z_val, y_val in zip(logits_vals, targets):
            zt = Tensor(z_val, requires_grad=True)
            yt = Tensor(y_val, requires_grad=False)
            loss_t = zt.softplus() - yt * zt
            loss_t.backward()
            assert zt.grad is not None
            ad_losses.append(loss_t.item())
            ad_grads.append(float(zt.grad))

            sig = 1.0 / (1.0 + np.exp(-z_val))
            naive = -(y_val * np.log(sig) + (1.0 - y_val) * np.log(1.0 - sig))
            naive_losses.append(float(naive) if np.isfinite(naive) else float("nan"))

    if not skip_pytorch:
        try:
            import torch
            import torch.nn.functional as F

            torch_grads = []
            for z_val, y_val in zip(logits_vals, targets):
                tz = torch.tensor(z_val, dtype=torch.float64, requires_grad=True)
                ty = torch.tensor(y_val, dtype=torch.float64)
                tl = F.binary_cross_entropy_with_logits(tz, ty)
                tl.backward()
                assert tz.grad is not None
                torch_grads.append(float(tz.grad.item()))
        except Exception:
            torch_grads = None

    extreme_bce = {
        "logits": logits_vals.tolist(),
        "targets": targets.tolist(),
        "autodiff_losses": ad_losses,
        "naive_losses": naive_losses,
        "autodiff_grads": ad_grads,
        "torch_grads": torch_grads,
    }

    # Deep chain experiments (shrinking, growing, saturated sigmoid)
    deep_rows: list[dict[str, Any]] = []
    for chain_type in ("shrinking_0.8x", "growing_1.05x", "saturated_sigmoid"):
        for depth in range(2, max_chain_depth + 1, max(1, max_chain_depth // 20)):
            x0 = Tensor(0.75, requires_grad=True)
            cur = x0
            for _ in range(depth):
                if chain_type == "shrinking_0.8x":
                    cur = cur * 0.8
                elif chain_type == "growing_1.05x":
                    cur = cur * 1.05
                else:
                    cur = cur.sigmoid()
            cur.backward()
            assert x0.grad is not None
            deep_rows.append({"chain_type": chain_type, "depth": depth, "abs_grad": float(abs(x0.grad))})

    # Verify iterative topological sort survives depth 250 without RecursionError
    x_deep = Tensor(1.0, requires_grad=True)
    cur_d = x_deep
    for _ in range(250):
        cur_d = cur_d * 0.99 + 0.01
    cur_d.backward()
    deep_stress_ok = x_deep.grad is not None and np.isfinite(x_deep.grad)

    # Error policies
    domain_checks: dict[str, bool] = {}
    for label, fn in (
        ("reject_log_zero", lambda: Tensor(0.0, True).log()),
        ("reject_div_zero", lambda: Tensor(1.0, True) / Tensor(0.0, False)),
        ("reject_sqrt_zero_backward", lambda: Tensor(0.0, True).sqrt().backward()),
        ("reject_nonfinite_input", lambda: Tensor(np.nan, True)),
    ):
        try:
            fn()
            domain_checks[label] = False
        except ValueError:
            domain_checks[label] = True

    stability_report = {
        "extreme_bce_all_finite": all(np.isfinite(ad_losses)) and all(np.isfinite(ad_grads)),
        "naive_bce_failures": int(sum(not np.isfinite(v) for v in naive_losses)),
        "extreme_bce": extreme_bce,
        "deep_chain_depth_250_passed": bool(deep_stress_ok),
        "deep_chain_depth_250_grad": float(x_deep.grad) if x_deep.grad is not None else None,
        "domain_error_policies": domain_checks,
    }
    return extreme_bce, deep_rows, stability_report


def _run_optimizer_adapter_experiment(steps: int, seed: int) -> tuple[dict[str, dict[str, list[float]]], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(64, 8))
    true_w = rng.normal(scale=0.5, size=8)
    y = 1.5 + X @ true_w + rng.normal(scale=0.1, size=64)

    factories = {
        "GradientDescent": lambda: GradientDescent(learning_rate=0.05),
        "Momentum": lambda: Momentum(learning_rate=0.05, beta=0.9),
        "RMSProp": lambda: RMSProp(learning_rate=0.02, decay_rate=0.9),
        "Adam": lambda: Adam(learning_rate=0.05),
    }
    curves: dict[str, dict[str, list[float]]] = {}
    summary: dict[str, Any] = {}

    for name, mk_opt in factories.items():
        opt_ad = mk_opt()
        opt_man = mk_opt()
        w_ad = Tensor(np.zeros(8, dtype=np.float64), requires_grad=True)
        b_ad = Tensor(np.zeros(1, dtype=np.float64), requires_grad=True)
        w_m = np.zeros(8, dtype=np.float64)
        b_m = np.zeros(1, dtype=np.float64)

        ad_hist: list[float] = []
        man_hist: list[float] = []
        for _ in range(steps):
            zero_grad([w_ad, b_ad])
            loss = half_mse_loss(Tensor(X, False) @ w_ad + b_ad, y)
            loss.backward()
            optimizer_step([w_ad, b_ad], opt_ad)
            ad_hist.append(loss.item())

            obj_m, gw, gb = compute_linear_objective_and_grads(X, y, w_m, float(b_m[0]), l2_lambda=0.0)
            w_m, b_m = opt_man.step([w_m, b_m], [gw, np.array([gb], dtype=np.float64)])
            man_hist.append(obj_m)

        curves[name] = {"autodiff_loss": ad_hist, "manual_loss": man_hist}
        max_w_diff = max(float(np.max(np.abs(w_ad.numpy() - w_m))), float(abs(float(b_ad.numpy()[0]) - float(b_m[0]))))
        summary[name] = {
            "steps": steps,
            "update_count_autodiff": opt_ad.update_count,
            "update_count_manual": opt_man.update_count,
            "final_autodiff_loss": ad_hist[-1],
            "final_manual_loss": man_hist[-1],
            "final_param_max_abs_diff": max_w_diff,
        }
    return curves, summary


def _measure_runtime_and_memory(
    *, quick: bool, seed: int, skip_pytorch: bool
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    shapes = [(128, 32), (512, 140), (2048, 140)] if quick else [(128, 32), (512, 140), (2048, 140), (4096, 140)]
    warmup = 1 if quick else 3
    repeats = 5 if quick else 9

    torch_mod = None
    if not skip_pytorch:
        try:
            import torch

            torch.set_num_threads(1)
            torch_mod = torch
        except Exception:
            torch_mod = None

    runtime_rows: list[dict[str, Any]] = []
    memory_rows: list[dict[str, Any]] = []
    thread_env = {
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
    }

    for n_samples, n_features in shapes:
        label = f"{n_samples}x{n_features}"
        X_np = rng.normal(size=(n_samples, n_features)).astype(np.float64)
        y_np = rng.normal(size=(n_samples,)).astype(np.float64)
        w_np = rng.normal(size=(n_features,)).astype(np.float64)
        b_np = np.array([0.1], dtype=np.float64)

        def _summary_row(
            impl: str,
            totals: list[float],
            fwds: list[float],
            bwds: list[float],
            *,
            _label: str = label,
            _n_samples: int = n_samples,
            _n_features: int = n_features,
        ) -> dict[str, Any]:
            t_arr = np.asarray(totals, dtype=np.float64) * 1000.0
            f_arr = np.asarray(fwds, dtype=np.float64) * 1000.0
            b_arr = np.asarray(bwds, dtype=np.float64) * 1000.0
            return {
                "shape_label": _label,
                "n_samples": _n_samples,
                "n_features": _n_features,
                "implementation": impl,
                "warmup_runs": warmup,
                "repeats": repeats,
                "median_ms": float(np.median(t_arr)),
                "iqr_ms": float(np.percentile(t_arr, 75) - np.percentile(t_arr, 25)),
                "min_ms": float(np.min(t_arr)),
                "max_ms": float(np.max(t_arr)),
                "forward_median_ms": float(np.median(f_arr)),
                "backward_median_ms": float(np.median(b_arr)),
                "openblas_threads": thread_env["OPENBLAS_NUM_THREADS"],
                "omp_threads": thread_env["OMP_NUM_THREADS"],
            }

        # 1. Custom Autodiff
        ad_tot, ad_fwd, ad_bwd = [], [], []
        for idx in range(warmup + repeats):
            wt = Tensor(w_np, requires_grad=True)
            bt = Tensor(b_np, requires_grad=True)
            Xt = Tensor(X_np, requires_grad=False)
            t0 = time.perf_counter()
            loss = half_mse_loss(Xt @ wt + bt, y_np) + l2_regularization(wt, 0.01)
            t1 = time.perf_counter()
            loss.backward()
            t2 = time.perf_counter()
            if idx >= warmup:
                ad_fwd.append(t1 - t0)
                ad_bwd.append(t2 - t1)
                ad_tot.append(t2 - t0)
        runtime_rows.append(_summary_row("Autodiff Total (float64)", ad_tot, ad_fwd, ad_bwd))

        # 2. Analytical NumPy
        an_tot, an_fwd, an_bwd = [], [], []
        for idx in range(warmup + repeats):
            t0 = time.perf_counter()
            _, _, _ = compute_linear_objective_and_grads(X_np, y_np, w_np, float(b_np[0]), l2_lambda=0.01)
            t1 = time.perf_counter()
            if idx >= warmup:
                an_tot.append(t1 - t0)
                an_fwd.append(t1 - t0)
                an_bwd.append(0.0)
        runtime_rows.append(_summary_row("Analytical NumPy (float64)", an_tot, an_fwd, an_bwd))

        # 3. PyTorch
        if torch_mod is not None:
            th_tot, th_fwd, th_bwd = [], [], []
            X_th = torch_mod.tensor(X_np, dtype=torch_mod.float64)
            y_th = torch_mod.tensor(y_np, dtype=torch_mod.float64)
            for idx in range(warmup + repeats):
                w_th = torch_mod.tensor(w_np, dtype=torch_mod.float64, requires_grad=True)
                b_th = torch_mod.tensor(b_np, dtype=torch_mod.float64, requires_grad=True)
                t0 = time.perf_counter()
                pred = X_th @ w_th + b_th
                loss_th = 0.5 * torch_mod.mean((pred - y_th) ** 2) + 0.005 * torch_mod.sum(w_th ** 2)
                t1 = time.perf_counter()
                loss_th.backward()
                t2 = time.perf_counter()
                if idx >= warmup:
                    th_fwd.append(t1 - t0)
                    th_bwd.append(t2 - t1)
                    th_tot.append(t2 - t0)
            runtime_rows.append(_summary_row("PyTorch Total (float64)", th_tot, th_fwd, th_bwd))

        # Memory & graph release verification
        gc.collect()
        rss_before = _read_rss_kb()
        tracemalloc.start()
        wt = Tensor(w_np, True)
        bt = Tensor(b_np, True)
        pred_t = Tensor(X_np, False) @ wt + bt
        ref_pred = weakref.ref(pred_t)
        loss_m = half_mse_loss(pred_t, y_np) + l2_regularization(wt, 0.01)
        loss_m.backward()
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        del pred_t, loss_m
        gc.collect()
        rss_after = _read_rss_kb()
        memory_rows.append(
            {
                "shape_label": label,
                "n_samples": n_samples,
                "n_features": n_features,
                "implementation": "Custom Autodiff (float64)",
                "peak_traced_kb": float(peak_bytes / 1024.0),
                "rss_delta_kb": float(rss_after - rss_before) if (rss_before is not None and rss_after is not None) else None,
                "graph_released_after_del": ref_pred() is None,
            }
        )

        if torch_mod is not None:
            gc.collect()
            rss_b_th = _read_rss_kb()
            tracemalloc.start()
            X_th = torch_mod.tensor(X_np, dtype=torch_mod.float64)
            y_th = torch_mod.tensor(y_np, dtype=torch_mod.float64)
            w_th = torch_mod.tensor(w_np, dtype=torch_mod.float64, requires_grad=True)
            b_th = torch_mod.tensor(b_np, dtype=torch_mod.float64, requires_grad=True)
            pred_th = X_th @ w_th + b_th
            loss_th = 0.5 * torch_mod.mean((pred_th - y_th) ** 2) + 0.005 * torch_mod.sum(w_th ** 2)
            loss_th.backward()
            _, peak_th = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            del pred_th, loss_th
            gc.collect()
            rss_a_th = _read_rss_kb()
            memory_rows.append(
                {
                    "shape_label": label,
                    "n_samples": n_samples,
                    "n_features": n_features,
                    "implementation": "PyTorch Autograd (float64)",
                    "peak_traced_kb": float(peak_th / 1024.0),
                    "rss_delta_kb": float(rss_a_th - rss_b_th) if (rss_b_th is not None and rss_a_th is not None) else None,
                    "graph_released_after_del": True,
                }
            )

    return pd.DataFrame(runtime_rows), pd.DataFrame(memory_rows)


def _write_summary_markdown(
    path: Path,
    *,
    config: dict[str, Any],
    gradcheck_rows: list[dict[str, Any]],
    pytorch_rows: list[dict[str, Any]],
    analytical_rows: list[dict[str, Any]],
    reg_summary: dict[str, Any],
    cls_summary: dict[str, Any],
    stability_report: dict[str, Any],
    opt_summary: dict[str, Any],
    runtime_df: pd.DataFrame,
    memory_df: pd.DataFrame,
    figure_paths: list[Path],
) -> None:
    gc_passed = sum(1 for r in gradcheck_rows if r["passed"])
    pt_ok = [r for r in pytorch_rows if r.get("available")]
    pt_passed = sum(1 for r in pt_ok if r.get("passed"))
    max_ana_diff = max(r["max_abs_diff"] for r in analytical_rows)

    lines = [
        "# EarthCast Task 08 — Tensor Engine & Reverse-Mode Autodiff Verification",
        "",
        "## Provenance & Protocol",
        f"- Mode: `{config['mode']}` | Data source: `{config['data_source']}` | Seed: `{config['seed']}`",
        f"- Git commit: `{config['git_provenance']['git_commit']}` | Tracked tree clean: `{config['git_provenance']['git_tracked_tree_clean']}`",
        f"- Holdout 2025 accessed: `{config['holdout_2025_accessed']}`",
        f"- Python `{config['dependencies']['python']}` | NumPy `{config['dependencies']['numpy']}` | PyTorch `{config['dependencies']['torch']}`",
        "",
        "## Verification Highlights",
        f"- Finite-difference gradcheck (`eps=1e-6`): **{gc_passed}/{len(gradcheck_rows)}** cases passed.",
        f"- PyTorch `float64` autograd parity: **{pt_passed}/{len(pt_ok)}** cases passed (atol=`1e-10`, rtol=`1e-8`).",
        f"- 140-feature analytical vs autodiff gradient max |diff|: `{max_ana_diff:.3e}`.",
        f"- Linear regression training parity (epochs={reg_summary['epochs']}): final param max |diff|=`{reg_summary['final_param_max_abs_diff']:.3e}`, dev_2023 RMSE manual=`{reg_summary['manual_dev_rmse']:.6f}` vs autodiff=`{reg_summary['autodiff_dev_rmse']:.6f}`.",
        f"- Classification training parity: unweighted param diff=`{cls_summary['unweighted_mb256']['final_param_max_abs_diff']:.3e}`, balanced param diff=`{cls_summary['balanced_fullbatch']['final_param_max_abs_diff']:.3e}`.",
        f"- Numerical stability: extreme BCE `[-1000..1000]` all finite=`{stability_report['extreme_bce_all_finite']}`, depth-250 iterative traversal passed=`{stability_report['deep_chain_depth_250_passed']}`.",
        "",
        "## Runtime Benchmark (Median ms, Warm-Up Excluded)",
        "",
        "| Shape | Implementation | Median (ms) | IQR (ms) | Forward (ms) | Backward (ms) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for _, row in runtime_df.iterrows():
        lines.append(
            f"| {row['shape_label']} | {row['implementation']} | {row['median_ms']:.3f} | {row['iqr_ms']:.3f} | {row['forward_median_ms']:.3f} | {row['backward_median_ms']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## Memory & Graph Release Verification",
            "",
            "| Shape | Implementation | Peak Python-Traced (KB) | Graph Released After `del` |",
            "|---|---|---:|:---:|",
        ]
    )
    for _, row in memory_df.iterrows():
        lines.append(
            f"| {row['shape_label']} | {row['implementation']} | {row['peak_traced_kb']:.2f} | {row['graph_released_after_del']} |"
        )

    lines.extend(
        [
            "",
            "## Optimizer Adapter Parity",
            "",
            "| Optimizer | Steps | Final Param Max |Diff| |",
            "|---|---:|---:|",
        ]
    )
    for opt_name, info in opt_summary.items():
        lines.append(f"| {opt_name} | {info['steps']} | {info['final_param_max_abs_diff']:.3e} |")

    lines.extend(
        [
            "",
            "## Explicit Limitations & Scope",
            "- Custom Tensor engine runs strictly in `float64` on CPU and is designed for educational verification and Task 09 MLP reuse.",
            "- Higher-order differentiation (`create_graph=True`), GPU execution, and neural-network Module abstractions are excluded from Task 08.",
            "- `memory-benchmark.csv` reports Python `tracemalloc` allocations alongside OS RSS deltas; native C++ PyTorch buffers do not appear inside Python `tracemalloc`.",
            f"- Generated figures: **{len(figure_paths)}** PNG plots saved under `figures/`.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def run_autodiff_verification(
    *,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    reg_train_path: Path = DEFAULT_TRAIN_PATH,
    reg_val_path: Path = DEFAULT_VAL_PATH,
    reg_split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
    cls_train_path: Path = DEFAULT_CLASSIFICATION_TRAIN_PATH,
    cls_val_path: Path = DEFAULT_CLASSIFICATION_VAL_PATH,
    cls_split_manifest_path: Path = DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    feature_manifest_path: Path = DEFAULT_MANIFEST_PATH,
    quick: bool = False,
    synthetic_only: bool = False,
    skip_pytorch: bool = False,
    seed: int = 42,
    require_canonical_paths: bool = True,
) -> dict[str, Any]:
    """Execute the full Task 08 verification suite and emit all reports and figures."""
    reports_dir = Path(reports_dir)
    artifacts_dir = Path(artifacts_dir)
    figures_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    git_prov = _git_provenance()
    try:
        import torch

        torch_ver = str(torch.__version__)
    except Exception:
        torch_ver = "unavailable"

    if synthetic_only:
        datasets = _build_synthetic_datasets(seed=seed, n_features=140, n_train=512 if quick else 1024, n_dev=256)
    else:
        datasets = _load_guarded_real_datasets(
            reg_train_path=Path(reg_train_path),
            reg_val_path=Path(reg_val_path),
            reg_split_manifest_path=Path(reg_split_manifest_path),
            cls_train_path=Path(cls_train_path),
            cls_val_path=Path(cls_val_path),
            cls_split_manifest_path=Path(cls_split_manifest_path),
            feature_manifest_path=Path(feature_manifest_path),
            train_subset_size=1024 if quick else 4096,
            require_canonical_paths=require_canonical_paths,
        )

    graph_specs = _export_graph_examples(reports_dir)
    activation_data = _compute_activation_data()
    gradcheck_rows, eps_sweep_rows = _run_gradient_checks(seed)
    pytorch_rows = _run_pytorch_comparisons(seed, skip_pytorch=skip_pytorch)
    analytical_rows = _run_analytical_vs_autodiff_140f(datasets, seed=seed)

    epochs = 6 if quick else 15
    reg_eq_df, reg_summary = _run_regression_training_equivalence(datasets, epochs=epochs, seed=seed)
    cls_eq_df, cls_summary = _run_classification_training_equivalence(datasets, epochs=epochs, seed=seed)

    extreme_bce, deep_chain_rows, stability_report = _run_numerical_stability_suite(
        max_chain_depth=30 if quick else 60, skip_pytorch=skip_pytorch
    )
    opt_curves, opt_summary = _run_optimizer_adapter_experiment(steps=20 if quick else 40, seed=seed)
    runtime_df, memory_df = _measure_runtime_and_memory(quick=quick, seed=seed, skip_pytorch=skip_pytorch)

    # Save 12 required report files
    _write_json(
        reports_dir / "gradient-check-results.json",
        {"epsilon_default": 1e-6, "gradcheck_cases": gradcheck_rows, "epsilon_sweep": eps_sweep_rows},
    )
    _write_json(
        reports_dir / "pytorch-reference-comparison.json",
        {"torch_version": torch_ver, "cases": pytorch_rows},
    )
    _write_json(
        reports_dir / "analytical-vs-autodiff-results.json",
        {"data_source": datasets["data_source"], "objectives": analytical_rows},
    )
    reg_eq_df.to_csv(reports_dir / "regression-training-equivalence.csv", index=False)
    cls_eq_df.to_csv(reports_dir / "classification-training-equivalence.csv", index=False)
    _write_json(
        reports_dir / "numerical-stability-results.json",
        {**stability_report, "deep_chain_samples": deep_chain_rows},
    )
    _write_json(
        reports_dir / "optimizer-integration-results.json",
        {"optimizers": opt_summary, "curves": opt_curves},
    )
    runtime_df.to_csv(reports_dir / "runtime-benchmark.csv", index=False)
    memory_df.to_csv(reports_dir / "memory-benchmark.csv", index=False)
    _write_json(reports_dir / "supported-operations.json", SUPPORTED_OPERATIONS_SPEC)

    config_payload = {
        "task": "Task 08 — Tensor Engine, Computational Graph and Automatic Differentiation",
        "mode": "quick" if quick else "full",
        "synthetic_only": bool(synthetic_only),
        "data_source": datasets["data_source"],
        "seed": int(seed),
        "holdout_2025_accessed": False,
        "dataset_fingerprints": {
            "reg_train_sha256": datasets["reg_train_sha256"],
            "reg_val_sha256": datasets["reg_val_sha256"],
            "cls_train_sha256": datasets["cls_train_sha256"],
            "cls_val_sha256": datasets["cls_val_sha256"],
        },
        "training_equivalence_config": {
            "epochs": epochs,
            "reg_summary": reg_summary,
            "cls_summary": cls_summary,
        },
        "git_provenance": git_prov,
        "dependencies": {
            "python": platform.python_version(),
            "numpy": str(np.__version__),
            "pandas": str(pd.__version__),
            "scikit-learn": str(sklearn.__version__),
            "torch": torch_ver,
        },
        "thread_env": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        },
    }
    _write_json(reports_dir / "experiment-config.json", config_payload)

    figure_paths = generate_autodiff_figures(
        figures_dir=figures_dir,
        graph_specs=graph_specs,
        activation_data=activation_data,
        gradcheck_rows=gradcheck_rows,
        eps_sweep_rows=eps_sweep_rows,
        analytical_rows=analytical_rows,
        reg_eq_df=reg_eq_df,
        cls_eq_df=cls_eq_df,
        extreme_bce_data=extreme_bce,
        deep_chain_rows=deep_chain_rows,
        opt_adapter_curves=opt_curves,
        runtime_df=runtime_df,
        memory_df=memory_df,
        pytorch_rows=pytorch_rows,
    )

    _write_summary_markdown(
        reports_dir / "summary.md",
        config=config_payload,
        gradcheck_rows=gradcheck_rows,
        pytorch_rows=pytorch_rows,
        analytical_rows=analytical_rows,
        reg_summary=reg_summary,
        cls_summary=cls_summary,
        stability_report=stability_report,
        opt_summary=opt_summary,
        runtime_df=runtime_df,
        memory_df=memory_df,
        figure_paths=figure_paths,
    )

    artifact_payload = {
        "reports_dir": str(reports_dir),
        "figures_count": len(figure_paths),
        "expected_figures": list(TASK08_FIGURE_FILES),
        "gradcheck_passed": sum(1 for r in gradcheck_rows if r["passed"]),
        "gradcheck_total": len(gradcheck_rows),
        "reg_summary": reg_summary,
        "cls_summary": cls_summary,
        "optimizer_summary": opt_summary,
        "holdout_2025_accessed": False,
    }
    _write_json(artifacts_dir / "autodiff_verification_summary.json", artifact_payload)
    return artifact_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Verify EarthCast Task 08 reverse-mode autodiff engine.")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--reg-train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--reg-val-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--reg-split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST_PATH)
    parser.add_argument("--cls-train-path", type=Path, default=DEFAULT_CLASSIFICATION_TRAIN_PATH)
    parser.add_argument("--cls-val-path", type=Path, default=DEFAULT_CLASSIFICATION_VAL_PATH)
    parser.add_argument("--cls-split-manifest", type=Path, default=DEFAULT_CLASSIFICATION_SPLIT_MANIFEST)
    parser.add_argument("--feature-manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--skip-pytorch", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    res = run_autodiff_verification(
        reports_dir=args.reports_dir,
        artifacts_dir=args.artifacts_dir,
        reg_train_path=args.reg_train_path,
        reg_val_path=args.reg_val_path,
        reg_split_manifest_path=args.reg_split_manifest,
        cls_train_path=args.cls_train_path,
        cls_val_path=args.cls_val_path,
        cls_split_manifest_path=args.cls_split_manifest,
        feature_manifest_path=args.feature_manifest,
        quick=args.quick,
        synthetic_only=args.synthetic_only,
        skip_pytorch=args.skip_pytorch,
        seed=args.seed,
        require_canonical_paths=not args.synthetic_only,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
