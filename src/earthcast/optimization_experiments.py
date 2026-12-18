"""Reproducible Task 04 optimization engine and regularized linear modeling pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Lasso as SklearnLasso
from sklearn.linear_model import Ridge as SklearnRidge

from earthcast.experiments import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SPLIT_MANIFEST_PATH,
    DEFAULT_TRAIN_PATH,
    DEFAULT_VAL_PATH,
    build_feature_groups,
    load_feature_manifest,
    load_split_manifest,
    validate_input_paths_before_read,
    validate_split_frames,
)
from earthcast.metrics import evaluate_predictions
from earthcast.models.baselines import ClimatologyModel, PersistenceModel
from earthcast.models.iterative_regression import (
    IterativeLinearRegression,
    compute_gradient_lipschitz_constant,
    compute_linear_objective_and_grads,
)
from earthcast.models.linear_regression import NumPyLinearRegression
from earthcast.models.regularized_regression import LassoRegression, RidgeRegression
from earthcast.optimization import (
    Adam,
    GradientDescent,
    Momentum,
    RMSProp,
    finite_difference_gradient_check,
)
from earthcast.optimization_visualization import generate_optimization_figures
from earthcast.preprocessing import Standardizer

DEFAULT_TASK04_OUTPUT_DIR = Path("reports/modeling/task04")
DEFAULT_TASK04_ARTIFACTS_DIR = Path("artifacts/modeling/task04")

LR_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
LAMBDA_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
BATCH_SIZES = (1, 32, 128, 512, 2048, None)
SEEDS = (42, 123, 777)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        val = float(value)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _sanitize_json(value.tolist())
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    sanitized = _sanitize_json(payload)
    path.write_text(json.dumps(sanitized, indent=2, allow_nan=False), encoding="utf-8")


def _run_gradient_checks() -> dict[str, Any]:
    """Run central finite-difference gradient verification on deterministic synthetic problems."""
    rng = np.random.default_rng(101)
    cases: list[dict[str, Any]] = []

    for label, n_samples, n_features, l2_lambda in (
        ("unregularized_1d", 25, 1, 0.0),
        ("unregularized_5d", 40, 5, 0.0),
        ("unregularized_12d", 50, 12, 0.0),
        ("ridge_5d_lam_0.1", 40, 5, 0.1),
        ("ridge_12d_lam_1.0", 50, 12, 1.0),
    ):
        X = rng.normal(size=(n_samples, n_features))
        y = rng.normal(loc=18.0, scale=4.0, size=n_samples)
        w = rng.normal(scale=0.5, size=n_features)
        b = 2.5

        _, grad_w, grad_b = compute_linear_objective_and_grads(X, y, w, b, l2_lambda=l2_lambda)
        result = finite_difference_gradient_check(
            lambda p, _X=X, _y=y, _l2=l2_lambda: compute_linear_objective_and_grads(
                _X, _y, p[0], float(p[1][0]), l2_lambda=_l2
            )[0],
            [w, np.array([b], dtype=np.float64)],
            [grad_w, np.array([grad_b], dtype=np.float64)],
            epsilon=1e-6,
        )
        passed = result["max_abs_error"] < 1e-7 and result["max_rel_error"] < 1e-6
        cases.append(
            {
                "case": label,
                "n_samples": n_samples,
                "n_features": n_features,
                "l2_lambda": l2_lambda,
                "l1_lambda": 0.0,
                "checked_elements": result["checked_elements"],
                "excluded_nondifferentiable_elements": result["excluded_nondifferentiable_elements"],
                "max_abs_error": result["max_abs_error"],
                "max_rel_error": result["max_rel_error"],
                "passed": passed,
            }
        )

    # L1 smooth point check (strictly non-zero weights)
    X_l1 = rng.normal(size=(40, 5))
    y_l1 = rng.normal(loc=15.0, scale=3.0, size=40)
    l1_alpha = 0.25
    w_smooth = np.array([0.8, -1.2, 0.4, -0.6, 1.1], dtype=np.float64)
    b_l1 = 1.5
    _, gw_loss, gb_loss = compute_linear_objective_and_grads(X_l1, y_l1, w_smooth, b_l1)
    gw_l1 = gw_loss + l1_alpha * np.sign(w_smooth)
    l1_smooth = finite_difference_gradient_check(
        lambda p: (
            compute_linear_objective_and_grads(X_l1, y_l1, p[0], float(p[1][0]))[0]
            + l1_alpha * float(np.sum(np.abs(p[0])))
        ),
        [w_smooth, np.array([b_l1], dtype=np.float64)],
        [gw_l1, np.array([gb_loss], dtype=np.float64)],
        epsilon=1e-6,
        non_smooth_mask=[np.abs(w_smooth) <= 1e-6, np.array([False])],
    )
    cases.append(
        {
            "case": "lasso_smooth_nonzero_weights",
            "n_samples": 40,
            "n_features": 5,
            "l2_lambda": 0.0,
            "l1_lambda": l1_alpha,
            "checked_elements": l1_smooth["checked_elements"],
            "excluded_nondifferentiable_elements": l1_smooth["excluded_nondifferentiable_elements"],
            "max_abs_error": l1_smooth["max_abs_error"],
            "max_rel_error": l1_smooth["max_rel_error"],
            "passed": l1_smooth["max_abs_error"] < 1e-7 and l1_smooth["max_rel_error"] < 1e-6,
        }
    )

    # L1 non-differentiable kink check (w[0] == 0.0, w[2] == 0.0)
    w_kink = np.array([0.0, -0.9, 0.0, 0.7, -0.3], dtype=np.float64)
    _, gw_kink_loss, gb_kink_loss = compute_linear_objective_and_grads(X_l1, y_l1, w_kink, b_l1)
    gw_kink_sub = gw_kink_loss + l1_alpha * np.sign(w_kink)
    kink_mask = np.abs(w_kink) <= 1e-6
    l1_kink = finite_difference_gradient_check(
        lambda p: (
            compute_linear_objective_and_grads(X_l1, y_l1, p[0], float(p[1][0]))[0]
            + l1_alpha * float(np.sum(np.abs(p[0])))
        ),
        [w_kink, np.array([b_l1], dtype=np.float64)],
        [gw_kink_sub, np.array([gb_kink_loss], dtype=np.float64)],
        epsilon=1e-6,
        non_smooth_mask=[kink_mask, np.array([False])],
    )
    cases.append(
        {
            "case": "lasso_kink_zero_weights_excluded",
            "n_samples": 40,
            "n_features": 5,
            "l2_lambda": 0.0,
            "l1_lambda": l1_alpha,
            "checked_elements": l1_kink["checked_elements"],
            "excluded_nondifferentiable_elements": l1_kink["excluded_nondifferentiable_elements"],
            "max_abs_error": l1_kink["max_abs_error"],
            "max_rel_error": l1_kink["max_rel_error"],
            "note": "Zero-valued L1 coordinates are non-differentiable and excluded from ordinary derivative checks.",
            "passed": (
                l1_kink["excluded_nondifferentiable_elements"] == 2
                and l1_kink["max_abs_error"] < 1e-7
            ),
        }
    )

    return {
        "all_passed": all(c["passed"] for c in cases),
        "cases": cases,
    }


def _downsample_history(records: list[dict[str, Any]], max_points: int = 80) -> list[dict[str, Any]]:
    if len(records) <= max_points:
        return records
    idx = np.unique(np.linspace(0, len(records) - 1, num=max_points, dtype=int))
    return [records[int(i)] for i in idx]


def _make_synthetic_problem(seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_train, n_val, p = 2000, 500, 5
    X_tr = rng.normal(size=(n_train, p))
    X_va = rng.normal(size=(n_val, p))
    true_w = np.array([2.5, -1.8, 0.9, 1.2, -0.5], dtype=np.float64)
    true_b = 15.0
    y_tr = X_tr @ true_w + true_b + rng.normal(scale=0.3, size=n_train)
    y_va = X_va @ true_w + true_b + rng.normal(scale=0.3, size=n_val)
    return {
        "key": "synthetic_well_conditioned",
        "X_train": X_tr,
        "y_train": y_tr,
        "X_val": X_va,
        "y_val": y_va,
    }


def _build_optimizer(label: str, lr: float):
    if label in ("Batch GD", "SGD", "Mini-Batch GD"):
        return GradientDescent(learning_rate=lr)
    if label == "Momentum":
        return Momentum(learning_rate=lr, beta=0.9)
    if label == "RMSProp":
        return RMSProp(learning_rate=lr, decay_rate=0.9, epsilon=1e-8)
    if label == "Adam":
        return Adam(learning_rate=lr, beta1=0.9, beta2=0.999, epsilon=1e-8)
    raise ValueError(f"Unknown optimizer label: {label}")


def _evaluate_iterative_run(
    *,
    problem_key: str,
    optimizer_label: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    ols_model: NumPyLinearRegression,
    ols_obj: float,
    ols_val_pred: np.ndarray,
    y_val_pers: np.ndarray | None,
    y_val_clim: np.ndarray | None,
    lr: float,
    batch_size: int | None,
    max_epochs: int,
    max_updates: int | None = None,
    max_examples: int | None = None,
    seed: int = 42,
    checkpoint_every_updates: int | None = None,
) -> tuple[dict[str, Any], IterativeLinearRegression]:
    opt = _build_optimizer(optimizer_label, lr)
    model = IterativeLinearRegression(
        optimizer=opt,
        batch_size=batch_size,
        max_epochs=max_epochs,
        max_updates=max_updates,
        max_examples=max_examples,
        tol=1e-8,
        shuffle=batch_size is not None,
        seed=seed,
        init_mode="zeros",
        checkpoint_every_updates=checkpoint_every_updates,
    )
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    duration = time.perf_counter() - t0

    if model.diverged_ or model.coef_ is None or model.intercept_ is None:
        row = {
            "problem_key": problem_key,
            "optimizer_label": optimizer_label,
            "learning_rate": lr,
            "batch_size": "full" if batch_size is None else int(batch_size),
            "seed": seed,
            "status": "diverged",
            "convergence_reason": model.convergence_reason_,
            "converged": False,
            "diverged": True,
            "epochs_completed": model.epochs_completed_,
            "updates_completed": model.updates_completed_,
            "examples_processed": model.examples_processed_,
            "wall_clock_sec": duration,
            "final_objective": None,
            "ols_objective": ols_obj,
            "objective_gap": None,
            "final_grad_norm": None,
            "final_param_norm": None,
            "train_rmse": None,
            "val_rmse": None,
            "val_mae": None,
            "val_r2": None,
            "val_mbe": None,
            "skill_persistence": None,
            "skill_climatology": None,
            "val_pred_rmse_diff_vs_ols": None,
        }
        return row, model

    tr_pred = model.predict(X_train)
    va_pred = model.predict(X_val)
    tr_met = evaluate_predictions(y_train, tr_pred)
    va_met = evaluate_predictions(
        y_val, va_pred, y_persistence=y_val_pers, y_climatology=y_val_clim
    )
    final_obj = float(model.objective_history_[-1])
    pred_diff_rmse = float(np.sqrt(np.mean((va_pred - ols_val_pred) ** 2)))

    row = {
        "problem_key": problem_key,
        "optimizer_label": optimizer_label,
        "learning_rate": lr,
        "batch_size": "full" if batch_size is None else int(batch_size),
        "seed": seed,
        "status": "converged" if model.converged_ else "budget_exhausted",
        "convergence_reason": model.convergence_reason_,
        "converged": model.converged_,
        "diverged": False,
        "epochs_completed": model.epochs_completed_,
        "updates_completed": model.updates_completed_,
        "examples_processed": model.examples_processed_,
        "wall_clock_sec": duration,
        "final_objective": final_obj,
        "ols_objective": ols_obj,
        "objective_gap": abs(final_obj - ols_obj),
        "final_grad_norm": float(model.grad_norm_history_[-1]),
        "final_param_norm": float(model.param_norm_history_[-1]),
        "train_rmse": tr_met["rmse"],
        "val_rmse": va_met["rmse"],
        "val_mae": va_met["mae"],
        "val_r2": va_met["r2"],
        "val_mbe": va_met["mbe"],
        "skill_persistence": va_met.get("skill_persistence"),
        "skill_climatology": va_met.get("skill_climatology"),
        "val_pred_rmse_diff_vs_ols": pred_diff_rmse,
    }
    return row, model


def _write_task04_summary(
    output_path: Path,
    *,
    config: dict[str, Any],
    grad_checks: dict[str, Any],
    opt_df: pd.DataFrame,
    lr_df: pd.DataFrame,
    batch_df: pd.DataFrame,
    reg_df: pd.DataFrame,
    leaderboard_df: pd.DataFrame,
    scale_summary: list[dict[str, Any]],
) -> None:
    best_t4 = leaderboard_df.loc[
        (leaderboard_df["source_task"] == "Task 04") & (leaderboard_df["status"] != "diverged")
    ].sort_values("rmse").iloc[0]
    ols_e = leaderboard_df.loc[leaderboard_df["model_label"] == "Task 03 NumPy OLS (Group E)"].iloc[0]
    ridge_best = reg_df.loc[reg_df["model_type"] == "Ridge"].sort_values("val_rmse").iloc[0]
    lasso_best = reg_df.loc[reg_df["model_type"] == "Lasso"].sort_values("val_rmse").iloc[0]
    div_count = int(lr_df["diverged"].sum())

    lines = [
        "# EarthCast Task 04 — Optimization Engine and Regularized Linear Models Report",
        "",
        "## Experimental Protocol",
        "",
        "- **Task**: 24 h ahead 2 m temperature forecasting (`target_temperature_24h`) using chronological splits (`train`: 2015–2022, `validation`: 2023–2024).",
        "- **Holdout Test Split (2025)**: Strictly untouched and blocked by pre-read path, symlink, manifest, and year guards.",
        f"- **Gradient Checks**: {len(grad_checks['cases'])} synthetic cases checked via central finite differences (`all_passed={grad_checks['all_passed']}`).",
        f"- **Seed**: `{config['seed']}` (batch-size stochastic runs additionally evaluated over seeds `{config['seeds_tested']}`).",
        "",
        "## Task 03 vs Task 04 Validation Leaderboard",
        "",
        "| Model | Source | Group | Status | Val RMSE (°C) | Val MAE (°C) | Val R² | Val MBE (°C) | Skill vs Pers | Skill vs Clim |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in leaderboard_df.loc[leaderboard_df["status"] != "diverged"].sort_values("rmse").iterrows():
        lines.append(
            f"| {row['model_label']} | {row['source_task']} | `{row['feature_group']}` | `{row['status']}` | "
            f"{row['rmse']:.6f} | {row['mae']:.6f} | {row['r2']:.6f} | {row['mbe']:+.6f} | "
            f"{row['skill_persistence']:+.6f} | {row['skill_climatology']:+.6f} |"
        )

    lines.extend(
        [
            "",
            "## Key Measured Findings",
            "",
            f"- **Best Task 04 Validation Model**: `{best_t4['model_label']}` (`status={best_t4['status']}`) achieved Validation RMSE = **{best_t4['rmse']:.6f} °C**, MAE = **{best_t4['mae']:.6f} °C**, R² = **{best_t4['r2']:.6f}** (vs Task 03 NumPy OLS Group E RMSE = **{ols_e['rmse']:.6f} °C**).",
            f"- **Best Ridge Model**: `{ridge_best['feature_group']}` at `lambda={ridge_best['lambda']:g}` (`converged={ridge_best['converged']}`) -> Validation RMSE = **{ridge_best['val_rmse']:.6f} °C**, L2 norm = `{ridge_best['l2_norm']:.4f}`, condition number = `{ridge_best['condition_number']:.2f}`.",
            f"- **Best Lasso Model**: `{lasso_best['feature_group']}` at `lambda={lasso_best['lambda']:g}` (`converged={lasso_best['converged']}`, `reason={lasso_best['convergence_reason']}`) -> Validation RMSE = **{lasso_best['val_rmse']:.6f} °C**, non-zero weights = `{int(lasso_best['n_nonzero'])} / {int(lasso_best['n_features'])}`.",
            f"- **Learning-Rate Stability & Divergence**: `{div_count}` runs diverged cleanly and were halted without replacement across the learning-rate grid (exceeding `2 / L` for Batch GD or destabilizing Adam).",
            "- **Standardization**: Train-only standardization reduces Group D/E Lipschitz constants by orders of magnitude, enabling larger stable step sizes and dramatically faster convergence.",
            "",
            "## Standardization Comparison Summary (Group D)",
            "",
        ]
    )
    for item in scale_summary:
        lines.append(
            f"- `{item['label']}` (lr=`{item['learning_rate']:g}`, 2/L=`{item['two_over_L']:.3e}`): "
            f"status=`{item['status']}`, final_obj=`{item['final_objective']}`, val_rmse=`{item['val_rmse']}`"
        )

    lines.extend(
        [
            "",
            "## Scientific Limitations",
            "",
            "- All models remain linear in the 140 engineered features; nonlinear radiative and convective dynamics remain unmodeled.",
            "- Repeated validation comparisons on 2023–2024 do not constitute an independent final generalization test; 2025 holdout remains sealed.",
            "- Lasso-selected predictors reflect predictive correlation under collinearity, not causal physical drivers.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_optimization_experiments(
    *,
    train_path: Path = DEFAULT_TRAIN_PATH,
    val_path: Path = DEFAULT_VAL_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    split_manifest_path: Path | None = None,
    output_dir: Path = DEFAULT_TASK04_OUTPUT_DIR,
    artifacts_dir: Path = DEFAULT_TASK04_ARTIFACTS_DIR,
    horizon_hours: int = 24,
    seed: int = 42,
    quick: bool = False,
    generate_figures: bool = True,
    forbidden_years: tuple[int, ...] = (2025,),
    expected_train_sha256: str | None = None,
    expected_val_sha256: str | None = None,
) -> dict[str, Any]:
    """Execute Task 04 gradient checks, optimizer benchmarks, regularization sweeps, and reporting."""
    split_manifest = (
        load_split_manifest(split_manifest_path) if split_manifest_path is not None else None
    )
    from earthcast.experiments import TRUSTED_REGRESSION_FINGERPRINTS

    resolved_train_sha = (
        expected_train_sha256
        if expected_train_sha256 is not None
        else (TRUSTED_REGRESSION_FINGERPRINTS["train"] if split_manifest is not None else None)
    )
    resolved_val_sha = (
        expected_val_sha256
        if expected_val_sha256 is not None
        else (TRUSTED_REGRESSION_FINGERPRINTS["validation"] if split_manifest is not None else None)
    )
    train_resolved, val_resolved = validate_input_paths_before_read(
        train_path,
        val_path,
        split_manifest=split_manifest,
        expected_train_sha256=resolved_train_sha,
        expected_val_sha256=resolved_val_sha,
        require_canonical_paths=split_manifest is not None,
    )

    manifest = load_feature_manifest(manifest_path)
    manifest_horizon = int(manifest["target"]["forecast_horizon_hours"])
    if horizon_hours != manifest_horizon:
        raise ValueError(
            f"Requested horizon ({horizon_hours}h) differs from manifest ({manifest_horizon}h)."
        )
    target_column = str(manifest["target"]["name"])
    allowlist = [item["feature_name"] for item in manifest["features"]]
    all_groups = {g.key: g for g in build_feature_groups(manifest)}

    train_df = pd.read_parquet(train_resolved)
    val_df = pd.read_parquet(val_resolved)
    validate_split_frames(
        train_df,
        val_df,
        horizon_hours=horizon_hours,
        target_column=target_column,
        allowlist=allowlist,
        split_manifest=split_manifest,
        forbidden_years=forbidden_years,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    y_train = train_df[target_column].to_numpy(dtype=np.float64)
    y_val = val_df[target_column].to_numpy(dtype=np.float64)
    train_target_ts = pd.DatetimeIndex(pd.to_datetime(train_df["target_timestamp"], utc=True))
    val_target_ts = pd.DatetimeIndex(pd.to_datetime(val_df["target_timestamp"], utc=True))
    n_train = len(y_train)

    # Task 03 Baselines for skill score & leaderboard reference
    pers_model = PersistenceModel(horizon_hours=horizon_hours).fit(
        train_df[["forecast_origin", "target_timestamp", "temperature_2m"]]
    )
    y_val_pers = pers_model.predict(val_df[["forecast_origin", "target_timestamp", "temperature_2m"]])
    clim_model = ClimatologyModel(horizon_hours=horizon_hours, target_value_column=target_column).fit(
        train_target_ts, y_train
    )
    y_val_clim = clim_model.predict(val_target_ts)
    pers_metrics = evaluate_predictions(y_val, y_val_pers, y_persistence=y_val_pers, y_climatology=y_val_clim)
    clim_metrics = evaluate_predictions(y_val, y_val_clim, y_persistence=y_val_pers, y_climatology=y_val_clim)

    # 1. Gradient Checks
    grad_checks = _run_gradient_checks()

    # Prepare primary problem datasets (synthetic + A, D, E)
    problems: dict[str, dict[str, Any]] = {}
    synth = _make_synthetic_problem(seed=seed)
    problems[synth["key"]] = {**synth, "feature_names": [f"x{i}" for i in range(5)], "is_era5": False}

    for gkey in ("A_temperature_only", "D_historical_temperature", "E_full_features"):
        cols = list(all_groups[gkey].features)
        scaler = Standardizer().fit(train_df[cols].to_numpy(dtype=np.float64), feature_names=cols)
        X_tr_std = scaler.transform(train_df[cols].to_numpy(dtype=np.float64))
        X_va_std = scaler.transform(val_df[cols].to_numpy(dtype=np.float64))
        problems[gkey] = {
            "key": gkey,
            "X_train_raw": train_df[cols].to_numpy(dtype=np.float64),
            "X_val_raw": val_df[cols].to_numpy(dtype=np.float64),
            "X_train": X_tr_std,
            "y_train": y_train,
            "X_val": X_va_std,
            "y_val": y_val,
            "scaler": scaler,
            "feature_names": cols,
            "is_era5": True,
        }

    # Analytical OLS Reference on every problem
    ols_refs: dict[str, dict[str, Any]] = {}
    lipschitz_info: dict[str, dict[str, float]] = {}
    for pkey, pdata in problems.items():
        ols = NumPyLinearRegression(fit_intercept=True).fit(pdata["X_train"], pdata["y_train"])
        ols_val_pred = ols.predict(pdata["X_val"])
        ols_tr_pred = ols.predict(pdata["X_train"])
        ols_obj, _, _ = compute_linear_objective_and_grads(
            pdata["X_train"], pdata["y_train"], ols.coef_, float(ols.intercept_)
        )
        L_val = compute_gradient_lipschitz_constant(pdata["X_train"])
        lipschitz_info[pkey] = {"lipschitz_L": L_val, "two_over_L": 2.0 / L_val}
        ols_refs[pkey] = {
            "model": ols,
            "ols_objective": ols_obj,
            "val_pred": ols_val_pred,
            "train_rmse": float(np.sqrt(np.mean((ols_tr_pred - pdata["y_train"]) ** 2))),
            "val_metrics": evaluate_predictions(
                pdata["y_val"],
                ols_val_pred,
                y_persistence=y_val_pers if pdata["is_era5"] else None,
                y_climatology=y_val_clim if pdata["is_era5"] else None,
            ),
            "l2_norm": float(np.linalg.norm(ols.coef_)),
            "l1_norm": float(np.sum(np.abs(ols.coef_))),
        }

    # Computational Budgets
    full_epochs = 10 if quick else 40
    bgd_epochs = 15 if quick else 80
    sgd_max_examples = min(n_train, 5000 if quick else n_train)
    mb_batch = min(512, max(16, n_train // 4))
    reg_iter_epochs = 8 if quick else 25
    lasso_max_iter = 300 if quick else 5000

    # 2. Optimizer Convergence Comparison
    opt_rows: list[dict[str, Any]] = []
    curves_by_group: dict[str, list[dict[str, Any]]] = {}
    best_iterative_models: dict[str, IterativeLinearRegression] = {}

    for pkey, pdata in problems.items():
        L_val = lipschitz_info[pkey]["lipschitz_L"]
        safe_bgd_lr = min(0.1, 1.2 / L_val)
        n_p = len(pdata["y_train"])
        local_mb = min(mb_batch, max(8, n_p // 4))
        local_sgd_cap = min(n_p, sgd_max_examples) if pdata["is_era5"] else min(2000, n_p * 2)

        configs = [
            ("Batch GD", safe_bgd_lr, None, bgd_epochs, None, None),
            ("SGD", 0.001, 1, 5, None, local_sgd_cap),
            ("Mini-Batch GD", 0.01, local_mb, full_epochs, None, None),
            ("Momentum", 0.005, local_mb, full_epochs, None, None),
            ("RMSProp", 0.005, local_mb, full_epochs, None, None),
            ("Adam", 0.02, local_mb, full_epochs, None, None),
        ]
        group_curves: list[dict[str, Any]] = []
        for opt_label, lr, bsize, m_ep, m_upd, m_ex in configs:
            chk_every = max(1, (local_sgd_cap // 25)) if opt_label == "SGD" else max(1, (n_p // local_mb) // 2) if bsize is not None else 1
            row, model = _evaluate_iterative_run(
                problem_key=pkey,
                optimizer_label=opt_label,
                X_train=pdata["X_train"],
                y_train=pdata["y_train"],
                X_val=pdata["X_val"],
                y_val=pdata["y_val"],
                ols_model=ols_refs[pkey]["model"],
                ols_obj=ols_refs[pkey]["ols_objective"],
                ols_val_pred=ols_refs[pkey]["val_pred"],
                y_val_pers=y_val_pers if pdata["is_era5"] else None,
                y_val_clim=y_val_clim if pdata["is_era5"] else None,
                lr=lr,
                batch_size=bsize,
                max_epochs=m_ep,
                max_updates=m_upd,
                max_examples=m_ex,
                seed=seed,
                checkpoint_every_updates=chk_every,
            )
            opt_rows.append(row)
            epoch_hist = [
                {
                    "epoch": int(e),
                    "objective": float(o) if np.isfinite(o) else None,
                    "grad_norm": float(g) if np.isfinite(g) else None,
                }
                for e, o, g in zip(
                    model.epoch_history_, model.objective_history_, model.grad_norm_history_
                )
            ]
            group_curves.append(
                {
                    "optimizer_label": opt_label,
                    "epoch_history": _downsample_history(epoch_hist, 60),
                    "checkpoints": _downsample_history(model.checkpoint_history_, 60),
                    "diverged": model.diverged_,
                }
            )
            if pkey == "E_full_features" and opt_label == "Adam":
                best_iterative_models["E_adam"] = model
            if pkey == "D_historical_temperature" and opt_label == "Adam":
                best_iterative_models["D_adam"] = model
        curves_by_group[pkey] = group_curves

    opt_df = pd.DataFrame(opt_rows)

    # 3. Learning-Rate Grid & Controlled Synthetic Divergence
    lr_rows: list[dict[str, Any]] = []
    lr_div_curves: list[dict[str, Any]] = []
    e_data = problems["E_full_features"]
    for opt_label, bsize, m_ep in (
        ("Batch GD", None, 10 if quick else 30),
        ("Adam (batch=512)", min(512, max(8, n_train // 4)), 6 if quick else 15),
    ):
        base_opt = "Batch GD" if opt_label == "Batch GD" else "Adam"
        for lr in LR_GRID:
            row, model = _evaluate_iterative_run(
                problem_key="E_full_features",
                optimizer_label=base_opt,
                X_train=e_data["X_train"],
                y_train=e_data["y_train"],
                X_val=e_data["X_val"],
                y_val=e_data["y_val"],
                ols_model=ols_refs["E_full_features"]["model"],
                ols_obj=ols_refs["E_full_features"]["ols_objective"],
                ols_val_pred=ols_refs["E_full_features"]["val_pred"],
                y_val_pers=y_val_pers,
                y_val_clim=y_val_clim,
                lr=lr,
                batch_size=bsize,
                max_epochs=m_ep,
                seed=seed,
            )
            row["optimizer_label"] = opt_label
            lr_rows.append(row)
            if opt_label == "Batch GD" and lr in (1e-5, 1e-2, 1e-1):
                lr_div_curves.append(
                    {
                        "label": "Group E Batch GD",
                        "learning_rate": lr,
                        "diverged": model.diverged_,
                        "epochs_completed": model.epochs_completed_,
                        "epoch_history": _downsample_history(
                            [
                                {"epoch": e, "objective": o}
                                for e, o in zip(model.epoch_history_, model.objective_history_)
                            ],
                            40,
                        ),
                    }
                )

    # Controlled synthetic divergence example (> 2 / L_synth)
    L_synth = lipschitz_info[synth["key"]]["lipschitz_L"]
    synth_div_lr = 2.5 / L_synth
    synth_row, synth_div_model = _evaluate_iterative_run(
        problem_key=synth["key"],
        optimizer_label="Batch GD",
        X_train=problems[synth["key"]]["X_train"],
        y_train=problems[synth["key"]]["y_train"],
        X_val=problems[synth["key"]]["X_val"],
        y_val=problems[synth["key"]]["y_val"],
        ols_model=ols_refs[synth["key"]]["model"],
        ols_obj=ols_refs[synth["key"]]["ols_objective"],
        ols_val_pred=ols_refs[synth["key"]]["val_pred"],
        y_val_pers=None,
        y_val_clim=None,
        lr=synth_div_lr,
        batch_size=None,
        max_epochs=40,
        seed=seed,
    )
    synth_row["optimizer_label"] = "Batch GD (Synthetic > 2/L)"
    lr_rows.append(synth_row)
    lr_div_curves.append(
        {
            "label": "Synthetic Batch GD (> 2/L)",
            "learning_rate": synth_div_lr,
            "diverged": synth_div_model.diverged_,
            "epochs_completed": synth_div_model.epochs_completed_,
            "epoch_history": [
                {"epoch": e, "objective": o}
                for e, o in zip(synth_div_model.epoch_history_, synth_div_model.objective_history_)
            ],
        }
    )
    lr_df = pd.DataFrame(lr_rows)

    # 4. Batch-Size and Multi-Seed Experiments (Group D, Mini-Batch GD)
    d_data = problems["D_historical_temperature"]
    batch_raw_rows: list[dict[str, Any]] = []
    batch_summary_rows: list[dict[str, Any]] = []
    for bsize in BATCH_SIZES:
        b_label = "Full batch" if bsize is None else str(bsize)
        seeds_to_run = (seed,) if bsize is None else SEEDS
        b_lr = 0.001 if bsize == 1 else (0.01 if bsize is not None else min(0.05, 1.2 / lipschitz_info["D_historical_temperature"]["lipschitz_L"]))
        b_cap = min(n_train, 5000 if quick else 35000) if bsize == 1 else None
        b_epochs = 5 if bsize == 1 else (10 if quick else 20)
        if bsize is None:
            b_epochs = 15 if quick else 60
        run_metrics: list[dict[str, Any]] = []
        for s_val in seeds_to_run:
            row, _ = _evaluate_iterative_run(
                problem_key="D_historical_temperature",
                optimizer_label="Mini-Batch GD" if bsize not in (1, None) else ("SGD" if bsize == 1 else "Batch GD"),
                X_train=d_data["X_train"],
                y_train=d_data["y_train"],
                X_val=d_data["X_val"],
                y_val=d_data["y_val"],
                ols_model=ols_refs["D_historical_temperature"]["model"],
                ols_obj=ols_refs["D_historical_temperature"]["ols_objective"],
                ols_val_pred=ols_refs["D_historical_temperature"]["val_pred"],
                y_val_pers=y_val_pers,
                y_val_clim=y_val_clim,
                lr=b_lr,
                batch_size=bsize,
                max_epochs=b_epochs,
                max_examples=b_cap,
                seed=s_val,
            )
            row["batch_label"] = b_label
            batch_raw_rows.append(row)
            run_metrics.append(row)
        rmses = [r["val_rmse"] for r in run_metrics if r["val_rmse"] is not None]
        times = [r["wall_clock_sec"] for r in run_metrics]
        objs = [r["final_objective"] for r in run_metrics if r["final_objective"] is not None]
        batch_summary_rows.append(
            {
                "batch_label": b_label,
                "n_seeds": len(seeds_to_run),
                "learning_rate": b_lr,
                "mean_val_rmse": float(np.mean(rmses)) if rmses else None,
                "std_val_rmse": float(np.std(rmses, ddof=0)) if len(rmses) > 1 else 0.0,
                "mean_train_sec": float(np.mean(times)),
                "mean_final_objective": float(np.mean(objs)) if objs else None,
            }
        )
    batch_df = pd.DataFrame(batch_summary_rows)

    # 5. Standardization Experiment (Unscaled vs Train-Only Standardized on Group D)
    L_d_raw = compute_gradient_lipschitz_constant(d_data["X_train_raw"])
    L_d_std = lipschitz_info["D_historical_temperature"]["lipschitz_L"]
    safe_unscaled_lr = 0.5 / L_d_raw
    scale_configs = [
        ("Standardized (lr=1e-3)", d_data["X_train"], d_data["X_val"], 1e-3, 2.0 / L_d_std),
        ("Unscaled (common lr=1e-3)", d_data["X_train_raw"], d_data["X_val_raw"], 1e-3, 2.0 / L_d_raw),
        ("Unscaled (tuned safe lr)", d_data["X_train_raw"], d_data["X_val_raw"], safe_unscaled_lr, 2.0 / L_d_raw),
    ]
    scale_curves: list[dict[str, Any]] = []
    scale_summary: list[dict[str, Any]] = []
    for s_label, Xtr_s, Xva_s, s_lr, two_over_l in scale_configs:
        row, model = _evaluate_iterative_run(
            problem_key="D_historical_temperature",
            optimizer_label="Batch GD",
            X_train=Xtr_s,
            y_train=y_train,
            X_val=Xva_s,
            y_val=y_val,
            ols_model=ols_refs["D_historical_temperature"]["model"],
            ols_obj=ols_refs["D_historical_temperature"]["ols_objective"],
            ols_val_pred=ols_refs["D_historical_temperature"]["val_pred"],
            y_val_pers=y_val_pers,
            y_val_clim=y_val_clim,
            lr=s_lr,
            batch_size=None,
            max_epochs=15 if quick else 40,
            seed=seed,
        )
        scale_summary.append(
            {
                "label": s_label,
                "learning_rate": s_lr,
                "two_over_L": two_over_l,
                "status": row["status"],
                "final_objective": row["final_objective"],
                "val_rmse": row["val_rmse"],
                "init_grad_norm": float(model.grad_norm_history_[0]),
            }
        )
        scale_curves.append(
            {
                "label": s_label,
                "diverged": model.diverged_,
                "epoch_history": [
                    {"epoch": e, "objective": o}
                    for e, o in zip(model.epoch_history_, model.objective_history_)
                ],
            }
        )

    # 6. Regularization Experiments (Ridge & Lasso across Group D and Group E)
    reg_rows: list[dict[str, Any]] = []
    ridge_coefs_e: list[np.ndarray] = []
    lasso_coefs_e: list[np.ndarray] = []
    best_ridge_e: RidgeRegression | None = None
    best_ridge_e_rmse = float("inf")
    best_lasso_e: LassoRegression | None = None
    best_lasso_e_rmse = float("inf")

    for gkey in ("D_historical_temperature", "E_full_features"):
        gdata = problems[gkey]
        Xtr = gdata["X_train"]
        Xva = gdata["X_val"]
        n_f = Xtr.shape[1]

        for lam in LAMBDA_GRID:
            # Analytical Ridge vs sklearn
            ridge = RidgeRegression(alpha=lam, solver="analytical").fit(Xtr, y_train, feature_names=gdata["feature_names"])
            sk_ridge = SklearnRidge(alpha=float(len(y_train)) * lam, solver="svd").fit(Xtr, y_train)
            tr_pred = ridge.predict(Xtr)
            va_pred = ridge.predict(Xva)
            tr_m = evaluate_predictions(y_train, tr_pred)
            va_m = evaluate_predictions(y_val, va_pred, y_persistence=y_val_pers, y_climatology=y_val_clim)
            sk_pred_diff = float(np.max(np.abs(va_pred - sk_ridge.predict(Xva))))

            reg_rows.append(
                {
                    "model_type": "Ridge",
                    "solver": "analytical_svd",
                    "feature_group": gkey,
                    "n_features": n_f,
                    "lambda": lam,
                    "sklearn_alpha": float(len(y_train)) * lam,
                    "train_rmse": tr_m["rmse"],
                    "val_rmse": va_m["rmse"],
                    "val_mae": va_m["mae"],
                    "val_r2": va_m["r2"],
                    "val_mbe": va_m["mbe"],
                    "skill_persistence": va_m["skill_persistence"],
                    "skill_climatology": va_m["skill_climatology"],
                    "l1_norm": float(np.sum(np.abs(ridge.coef_))),
                    "l2_norm": float(np.linalg.norm(ridge.coef_)),
                    "n_nonzero": int(np.sum(ridge.coef_ != 0.0)),
                    "effective_df": ridge.effective_df_,
                    "condition_number": ridge.effective_condition_number_,
                    "objective": ridge.objective_value(Xtr, y_train),
                    "converged": ridge.converged_,
                    "convergence_reason": ridge.convergence_reason_,
                    "train_duration_sec": ridge.fit_duration_sec_,
                    "sklearn_max_val_pred_diff": sk_pred_diff,
                }
            )
            if gkey == "E_full_features":
                ridge_coefs_e.append(ridge.coef_.copy())
                if va_m["rmse"] < best_ridge_e_rmse:
                    best_ridge_e_rmse = va_m["rmse"]
                    best_ridge_e = ridge

            # Iterative Ridge check on representative lambdas
            if gkey == "E_full_features" and lam in (1e-3, 1e-2, 1e-1):
                iridge = RidgeRegression(
                    alpha=lam,
                    solver="iterative",
                    optimizer=Adam(learning_rate=0.05),
                    batch_size=min(512, max(8, n_train // 4)),
                    max_epochs=reg_iter_epochs,
                    seed=seed,
                ).fit(Xtr, y_train)
                itr_m = evaluate_predictions(y_train, iridge.predict(Xtr))
                iva_m = evaluate_predictions(y_val, iridge.predict(Xva), y_persistence=y_val_pers, y_climatology=y_val_clim)
                reg_rows.append(
                    {
                        "model_type": "Ridge",
                        "solver": "iterative_adam",
                        "feature_group": gkey,
                        "n_features": n_f,
                        "lambda": lam,
                        "sklearn_alpha": float(len(y_train)) * lam,
                        "train_rmse": itr_m["rmse"],
                        "val_rmse": iva_m["rmse"],
                        "val_mae": iva_m["mae"],
                        "val_r2": iva_m["r2"],
                        "val_mbe": iva_m["mbe"],
                        "skill_persistence": iva_m["skill_persistence"],
                        "skill_climatology": iva_m["skill_climatology"],
                        "l1_norm": float(np.sum(np.abs(iridge.coef_))),
                        "l2_norm": float(np.linalg.norm(iridge.coef_)),
                        "n_nonzero": int(np.sum(iridge.coef_ != 0.0)),
                        "effective_df": None,
                        "condition_number": None,
                        "objective": iridge.objective_value(Xtr, y_train),
                        "converged": iridge.converged_,
                        "convergence_reason": iridge.convergence_reason_,
                        "train_duration_sec": iridge.fit_duration_sec_,
                        "sklearn_max_val_pred_diff": float(np.max(np.abs(iridge.predict(Xva) - sk_ridge.predict(Xva)))),
                    }
                )

            # Lasso vs sklearn
            lasso = LassoRegression(alpha=lam, max_iter=lasso_max_iter, tol=1e-6).fit(
                Xtr, y_train, feature_names=gdata["feature_names"]
            )
            sk_lasso = SklearnLasso(alpha=lam, max_iter=max(5000, lasso_max_iter * 2), tol=1e-6).fit(Xtr, y_train)
            ltr_pred = lasso.predict(Xtr)
            lva_pred = lasso.predict(Xva)
            ltr_m = evaluate_predictions(y_train, ltr_pred)
            lva_m = evaluate_predictions(y_val, lva_pred, y_persistence=y_val_pers, y_climatology=y_val_clim)
            sk_l_obj = float(
                0.5 * np.mean((sk_lasso.predict(Xtr) - y_train) ** 2)
                + lam * np.sum(np.abs(sk_lasso.coef_))
            )
            np_l_obj = lasso.objective_value(Xtr, y_train)

            reg_rows.append(
                {
                    "model_type": "Lasso",
                    "solver": "coordinate_descent",
                    "feature_group": gkey,
                    "n_features": n_f,
                    "lambda": lam,
                    "sklearn_alpha": lam,
                    "train_rmse": ltr_m["rmse"],
                    "val_rmse": lva_m["rmse"],
                    "val_mae": lva_m["mae"],
                    "val_r2": lva_m["r2"],
                    "val_mbe": lva_m["mbe"],
                    "skill_persistence": lva_m["skill_persistence"],
                    "skill_climatology": lva_m["skill_climatology"],
                    "l1_norm": float(np.sum(np.abs(lasso.coef_))),
                    "l2_norm": float(np.linalg.norm(lasso.coef_)),
                    "n_nonzero": int(np.sum(lasso.coef_ != 0.0)),
                    "effective_df": None,
                    "condition_number": None,
                    "objective": np_l_obj,
                    "converged": lasso.converged_,
                    "convergence_reason": lasso.convergence_reason_,
                    "train_duration_sec": lasso.fit_duration_sec_,
                    "sklearn_max_val_pred_diff": float(np.max(np.abs(lva_pred - sk_lasso.predict(Xva)))),
                    "sklearn_abs_obj_diff": abs(np_l_obj - sk_l_obj),
                    "sklearn_n_nonzero": int(np.sum(sk_lasso.coef_ != 0.0)),
                }
            )
            if gkey == "E_full_features":
                lasso_coefs_e.append(lasso.coef_.copy())
                if lva_m["rmse"] < best_lasso_e_rmse:
                    best_lasso_e_rmse = lva_m["rmse"]
                    best_lasso_e = lasso

    reg_df = pd.DataFrame(reg_rows)

    # Save representative local models and verify reload prediction consistency
    reload_verification: dict[str, float] = {}
    assert best_ridge_e is not None and best_lasso_e is not None
    adam_e = best_iterative_models["E_adam"]
    for m_key, m_obj, cls_ref in (
        ("adam_E", adam_e, IterativeLinearRegression),
        ("best_ridge_E", best_ridge_e, RidgeRegression),
        ("best_lasso_E", best_lasso_e, LassoRegression),
    ):
        saved = m_obj.save(artifacts_dir / f"{m_key}.json")
        reloaded = cls_ref.load(saved)
        diff = float(np.max(np.abs(m_obj.predict(e_data["X_val"]) - reloaded.predict(e_data["X_val"]))))
        reload_verification[m_key] = diff

    # Build unified Task 03 + Task 04 Validation Leaderboard
    leaderboard_rows: list[dict[str, Any]] = [
        {
            "model_label": "Task 03 Persistence",
            "source_task": "Task 03",
            "feature_group": "none",
            "n_features": 1,
            "status": "baseline",
            **{k: pers_metrics[k] for k in ("mae", "mse", "rmse", "r2", "mbe", "skill_persistence", "skill_climatology")},
        },
        {
            "model_label": "Task 03 Climatology",
            "source_task": "Task 03",
            "feature_group": "calendar_month_hour",
            "n_features": 2,
            "status": "baseline",
            **{k: clim_metrics[k] for k in ("mae", "mse", "rmse", "r2", "mbe", "skill_persistence", "skill_climatology")},
        },
    ]
    for gkey, label in (
        ("A_temperature_only", "Task 03 NumPy OLS (Group A)"),
        ("D_historical_temperature", "Task 03 NumPy OLS (Group D)"),
        ("E_full_features", "Task 03 NumPy OLS (Group E)"),
    ):
        vm = ols_refs[gkey]["val_metrics"]
        leaderboard_rows.append(
            {
                "model_label": label,
                "source_task": "Task 03",
                "feature_group": gkey,
                "n_features": problems[gkey]["X_train"].shape[1],
                "status": "analytical",
                **{k: vm[k] for k in ("mae", "mse", "rmse", "r2", "mbe", "skill_persistence", "skill_climatology")},
            }
        )

    # Best iterative OLS on D & E
    for gkey, short in (("D_historical_temperature", "Group D"), ("E_full_features", "Group E")):
        sub_opt = opt_df.loc[(opt_df["problem_key"] == gkey) & (~opt_df["diverged"])].sort_values("val_rmse").iloc[0]
        m_adam = best_iterative_models["D_adam"] if gkey == "D_historical_temperature" else best_iterative_models["E_adam"]
        # Use best converged optimizer metrics from opt_df
        best_opt_row = sub_opt
        leaderboard_rows.append(
            {
                "model_label": f"Task 04 Iterative OLS ({best_opt_row['optimizer_label']}, {short})",
                "source_task": "Task 04",
                "feature_group": gkey,
                "n_features": problems[gkey]["X_train"].shape[1],
                "status": str(best_opt_row["status"]),
                "mae": float(best_opt_row["val_mae"]),
                "mse": float(best_opt_row["val_rmse"]) ** 2,
                "rmse": float(best_opt_row["val_rmse"]),
                "r2": float(best_opt_row["val_r2"]),
                "mbe": float(best_opt_row["val_mbe"]),
                "skill_persistence": float(best_opt_row["skill_persistence"]),
                "skill_climatology": float(best_opt_row["skill_climatology"]),
            }
        )
        del m_adam

    # Best Ridge & Best Lasso for D & E
    for gkey, short in (("D_historical_temperature", "Group D"), ("E_full_features", "Group E")):
        for mtype in ("Ridge", "Lasso"):
            best_r = reg_df.loc[
                (reg_df["feature_group"] == gkey) & (reg_df["model_type"] == mtype)
            ].sort_values("val_rmse").iloc[0]
            leaderboard_rows.append(
                {
                    "model_label": f"Task 04 {mtype} (λ={best_r['lambda']:g}, {short})",
                    "source_task": "Task 04",
                    "feature_group": gkey,
                    "n_features": int(best_r["n_features"]),
                    "status": "converged" if best_r["converged"] else "max_iter",
                    "mae": float(best_r["val_mae"]),
                    "mse": float(best_r["val_rmse"]) ** 2,
                    "rmse": float(best_r["val_rmse"]),
                    "r2": float(best_r["val_r2"]),
                    "mbe": float(best_r["val_mbe"]),
                    "skill_persistence": float(best_r["skill_persistence"]),
                    "skill_climatology": float(best_r["skill_climatology"]),
                }
            )

    leaderboard_df = pd.DataFrame(leaderboard_rows)

    # Generate 15 Figures
    generated_figures: list[str] = []
    if generate_figures:
        ols_plot_refs = {
            gkey: {
                "val_rmse": ols_refs[gkey]["val_metrics"]["rmse"],
                "l2_norm": ols_refs[gkey]["l2_norm"],
                "l1_norm": ols_refs[gkey]["l1_norm"],
            }
            for gkey in ("D_historical_temperature", "E_full_features")
        }
        generated_figures = generate_optimization_figures(
            figures_dir=output_dir / "figures",
            curves_by_group=curves_by_group,
            ols_objectives={k: v["ols_objective"] for k, v in ols_refs.items()},
            lr_df=lr_df,
            lipschitz_2_over_l={k: v["two_over_L"] for k, v in lipschitz_info.items()},
            lr_divergence_curves=lr_div_curves,
            batch_df=batch_df,
            scale_curves=scale_curves,
            ols_obj_d=ols_refs["D_historical_temperature"]["ols_objective"],
            comparison_df=opt_df,
            reg_df=reg_df.loc[reg_df["solver"] != "iterative_adam"],
            ols_refs=ols_plot_refs,
            ridge_path_data={
                "alphas": np.array(LAMBDA_GRID, dtype=np.float64),
                "coef_matrix": np.vstack(ridge_coefs_e),
                "feature_names": problems["E_full_features"]["feature_names"],
            },
            lasso_path_data={
                "alphas": np.array(LAMBDA_GRID, dtype=np.float64),
                "coef_matrix": np.vstack(lasso_coefs_e),
                "feature_names": problems["E_full_features"]["feature_names"],
            },
            leaderboard_df=leaderboard_df,
        )

    # Save Tracked Reports
    experiment_config = {
        "task": "Task 04 — Optimization Engine and Regularized Linear Models",
        "git_commit": _git_head_commit(),
        "horizon_hours": horizon_hours,
        "target_column": target_column,
        "seed": seed,
        "seeds_tested": list(SEEDS),
        "quick_mode": quick,
        "datasets": {
            "train_path": str(train_path),
            "train_sha256": _sha256_file(train_resolved),
            "validation_path": str(val_path),
            "validation_sha256": _sha256_file(val_resolved),
            "feature_manifest_path": str(manifest_path),
            "feature_manifest_sha256": _sha256_file(manifest_path),
            "test_set_accessed": False,
        },
        "grids": {
            "learning_rate_grid": list(LR_GRID),
            "lambda_grid": list(LAMBDA_GRID),
            "batch_sizes": ["full" if b is None else int(b) for b in BATCH_SIZES],
        },
        "budgets": {
            "full_epochs": full_epochs,
            "batch_gd_epochs": bgd_epochs,
            "sgd_max_examples": sgd_max_examples,
            "lasso_max_iter": lasso_max_iter,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }

    convergence_diagnostics = {
        "lipschitz_constants": lipschitz_info,
        "standardization_experiment": scale_summary,
        "curves_summary": curves_by_group,
        "batch_size_raw_runs": batch_raw_rows,
        "reload_verification_max_abs_diff": reload_verification,
    }

    best_t4 = leaderboard_df.loc[leaderboard_df["source_task"] == "Task 04"].sort_values("rmse").iloc[0].to_dict()
    metrics_payload = {
        "best_task04_model": best_t4,
        "task03_references": {
            "persistence": pers_metrics,
            "climatology": clim_metrics,
            "ols_E_full_features": ols_refs["E_full_features"]["val_metrics"],
        },
        "reload_verification_max_abs_diff": reload_verification,
        "generated_figures": generated_figures,
    }

    leaderboard_df.to_csv(output_dir / "leaderboard.csv", index=False)
    opt_df.to_csv(output_dir / "optimizer-comparison.csv", index=False)
    lr_df.to_csv(output_dir / "learning-rate-results.csv", index=False)
    batch_df.to_csv(output_dir / "batch-size-results.csv", index=False)
    reg_df.to_csv(output_dir / "regularization-results.csv", index=False)

    _write_json(output_dir / "experiment-config.json", experiment_config)
    _write_json(output_dir / "gradient-check-results.json", grad_checks)
    _write_json(output_dir / "convergence-diagnostics.json", convergence_diagnostics)
    _write_json(output_dir / "metrics.json", metrics_payload)

    _write_task04_summary(
        output_dir / "summary.md",
        config=experiment_config,
        grad_checks=grad_checks,
        opt_df=opt_df,
        lr_df=lr_df,
        batch_df=batch_df,
        reg_df=reg_df,
        leaderboard_df=leaderboard_df,
        scale_summary=scale_summary,
    )

    return {
        "leaderboard": leaderboard_df,
        "optimizer_comparison": opt_df,
        "learning_rate_results": lr_df,
        "batch_size_results": batch_df,
        "regularization_results": reg_df,
        "gradient_checks": grad_checks,
        "metrics": metrics_payload,
        "output_dir": str(output_dir),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Task 04 optimization engine and regularized linear regression experiments."
    )
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH)
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH)
    parser.add_argument("--feature-manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST_PATH)
    parser.add_argument("--horizon-hours", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_TASK04_OUTPUT_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_TASK04_ARTIFACTS_DIR)
    parser.add_argument("--quick", action="store_true", help="Run reduced CPU budget for smoke verification.")
    parser.add_argument("--skip-figures", action="store_true", help="Skip PNG generation.")
    return parser


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    try:
        res = run_optimization_experiments(
            train_path=args.train_path,
            val_path=args.val_path,
            manifest_path=args.feature_manifest,
            split_manifest_path=args.split_manifest,
            output_dir=args.output_dir,
            artifacts_dir=args.artifacts_dir,
            horizon_hours=args.horizon_hours,
            seed=args.seed,
            quick=args.quick,
            generate_figures=not args.skip_figures,
        )
    except (FileNotFoundError, ValueError) as exc:
        logging.error("%s", exc)
        return 1

    best = res["metrics"]["best_task04_model"]
    logging.info(
        "Best Task 04 model: %s | Val RMSE=%.6f °C, MAE=%.6f °C, R2=%.6f",
        best["model_label"],
        best["rmse"],
        best["mae"],
        best["r2"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
