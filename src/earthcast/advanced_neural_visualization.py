"""Reproducible Matplotlib visualizations for EarthCast Task 10 advanced neural training."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from earthcast.neural_visualization import COLORS

TASK10_FIGURE_FILES: tuple[str, ...] = (
    "01_dropout_train_eval_behavior.png",
    "02_batchnorm_and_layernorm_verification.png",
    "03_activation_functions_comparison.png",
    "04_residual_connection_gradient_flow.png",
    "05_adamw_vs_adam_l2_comparison.png",
    "06_learning_rate_schedules.png",
    "07_gradient_clipping_stability.png",
    "08_synthetic_overfitting_regularization.png",
    "09_temperature_regularization_ablation.png",
    "10_precipitation_regularization_ablation.png",
    "11_temperature_training_and_early_stopping.png",
    "12_precipitation_training_and_early_stopping.png",
    "13_generalization_gap_comparison.png",
    "14_activation_sparsity_diagnostics.png",
    "15_gradient_norm_trajectories.png",
    "16_learning_curves_sample_size.png",
    "17_temperature_model_leaderboard.png",
    "18_precipitation_model_leaderboard.png",
    "19_temperature_actual_vs_predicted_and_residuals.png",
    "20_precipitation_pr_and_roc_curves.png",
    "21_probability_calibration_and_brier.png",
    "22_multitask_regularized_and_gradient_alignment.png",
    "23_weather_regime_error_comparison.png",
    "24_summer_rain_and_r2_analysis.png",
    "25_paired_bootstrap_uncertainty.png",
    "26_seed_stability_comparison.png",
    "27_checkpoint_and_resume_equivalence.png",
    "28_training_cost_vs_performance.png",
)

AUDITED_TASK10_FIGURES: tuple[str, ...] = (
    "09_temperature_regularization_ablation.png",
    "10_precipitation_regularization_ablation.png",
    "13_generalization_gap_comparison.png",
    "14_activation_sparsity_diagnostics.png",
    "22_multitask_regularized_and_gradient_alignment.png",
    "27_checkpoint_and_resume_equivalence.png",
    "28_training_cost_vs_performance.png",
)


def _apply_plot_style() -> None:
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "font.size": 9,
        }
    )


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _render_fig_ablation(
    rows: list[dict[str, Any]],
    out_path: Path,
    metric_key: str,
    title: str,
    col_dev: str,
    col_ev: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    y_pos = np.arange(len(rows))
    h = 0.36
    dev_vals = [float(r[f"dev_{metric_key}"]) for r in rows]
    ev_vals = [float(r[f"eval_{metric_key}"]) for r in rows]
    labels = [f"{r['candidate_id']} {'*' if bool(r['selected']) else ''}".strip() for r in rows]
    ax.barh(y_pos - h / 2, dev_vals, height=h, color=col_dev, alpha=0.85, label="2023 Dev (Selection)")
    ax.barh(y_pos + h / 2, ev_vals, height=h, color=col_ev, alpha=0.92, label="2024 Frozen Comparison")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE (°C, lower is better)" if metric_key == "rmse" else "Average Precision (higher is better)")
    ax.set_title(title, pad=24)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8.5)
    _save(fig, out_path)
    return out_path


def _render_fig_13(gg: dict[str, list[dict[str, Any]]], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    for ax, sub, title, ylabel in (
        (axes[0], gg["regression"], "Temperature Generalization Gap (Eval - Train RMSE)", "RMSE (°C)"),
        (axes[1], gg["classification"], "Precipitation Generalization Gap (Train - Eval AP)", "AP"),
    ):
        x = np.arange(len(sub))
        w = 0.27
        vals_all = [float(r["train"]) for r in sub] + [float(r["dev"]) for r in sub] + [float(r["eval"]) for r in sub]
        ax.bar(x - w, [float(r["train"]) for r in sub], width=w, color=COLORS["slate"], label="2015–2022 Train")
        ax.bar(x, [float(r["dev"]) for r in sub], width=w, color=COLORS["teal"], label="2023 Dev")
        ax.bar(x + w, [float(r["eval"]) for r in sub], width=w, color=COLORS["navy"], label="2024 Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels([r["label"] for r in sub], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, max(vals_all) * 1.18)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center")
    fig.suptitle("Train vs 2023 Dev vs 2024 Frozen Comparison Generalization", fontweight="bold")
    _save(fig, out_path)
    return out_path


def _render_fig_14(sp: dict[str, Any], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    models_sp = sp["models"]
    x_sp = np.arange(len(models_sp))
    w = 0.27
    axes[0].bar(x_sp - w, [float(m["zero_activation_fraction"]) for m in models_sp], width=w, color=COLORS["orange"], label="zero_activation_fraction")
    axes[0].bar(x_sp, [float(m["inactive_neuron_fraction"]) for m in models_sp], width=w, color=COLORS["red"], label="inactive_neuron_fraction (sample)")
    axes[0].bar(x_sp + w, [float(m["persistent_inactive_fraction"]) for m in models_sp], width=w, color=COLORS["purple"], label="persistent_inactive (multi-epoch)")
    axes[0].set_xticks(x_sp)
    axes[0].set_xticklabels([m["label"] for m in models_sp], rotation=18, ha="right", fontsize=8)
    axes[0].set_ylabel("Fraction")
    axes[0].set_title("Activation Sparsity vs Sample-Level Neuron Inactivity")
    axes[0].legend(frameon=False, fontsize=7.5)

    for tr_item, col in zip(sp["persistent_traces"], (COLORS["red"], COLORS["blue"], COLORS["green"])):
        paired = sorted(zip(tr_item["epochs"], tr_item["inactive_fractions"]))
        axes[1].plot([p[0] for p in paired], [p[1] for p in paired], "o-", color=col, label=tr_item["label"])
    axes[1].set_xlabel("Checkpoint Epoch")
    axes[1].set_ylabel("Sample Inactive Neuron Fraction")
    axes[1].set_title("Diagnostic Sample Inactivity Over Training")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Task 10 Activation Diagnostics (Zero Fraction vs Inactive Neuron Fraction)", fontweight="bold")
    _save(fig, out_path)
    return out_path


def _render_fig_22(mt: dict[str, Any], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    mt_rows = mt["rows"]
    x_mt = np.arange(len(mt_rows))
    ax2 = axes[0].twinx()
    b1 = axes[0].bar(x_mt - 0.18, [float(r["eval_temp_rmse"]) for r in mt_rows], width=0.34, color=COLORS["blue"], label="Temp RMSE (°C)")
    b2 = ax2.bar(x_mt + 0.18, [float(r["eval_rain_ap"]) for r in mt_rows], width=0.34, color=COLORS["teal"], label="Rain AP")
    axes[0].set_xticks(x_mt)
    axes[0].set_xticklabels([r["label"] for r in mt_rows], rotation=18, ha="right", fontsize=8)
    axes[0].set_ylabel("2024 Temp RMSE (°C)", color=COLORS["blue"])
    ax2.set_ylabel("2024 Rain AP", color=COLORS["teal"])
    axes[0].set_title("Single-Task vs Multi-Task Performance", pad=22)
    axes[0].legend([b1, b2], ["Temp RMSE (°C)", "Rain AP"], frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2)

    ep_mt = np.asarray(mt["alignment_trace"]["epochs"], dtype=np.int64)
    axes[1].plot(ep_mt, mt["alignment_trace"]["cosine_similarity"], "o-", color=COLORS["purple"], label="cos(g_temp, g_rain)")
    axes[1].axhline(0.0, color=COLORS["slate"], linestyle="--")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Shared-Trunk Gradient Cosine Similarity")
    axes[1].set_title("Multi-Task Shared Gradient Alignment")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Task 10 Multi-Task Learning and Shared-Trunk Gradient Alignment", fontweight="bold")
    _save(fig, out_path)
    return out_path


def _render_fig_27(rv: dict[str, Any], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ep_rv = np.arange(1, len(rv["uninterrupted_dev_loss"]) + 1)
    axes[0].plot(ep_rv, rv["uninterrupted_dev_loss"], "o-", color=COLORS["navy"], label="Uninterrupted fit")
    axes[0].plot(ep_rv, rv["resumed_dev_loss"], "x--", color=COLORS["green"], markersize=7, label="Resumed mid-run (ckpt)")
    axes[0].axvline(rv["split_epoch"], color=COLORS["slate"], linestyle=":", label=f"Checkpoint split (ep={rv['split_epoch']})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Dev Loss")
    axes[0].set_title("Dropout + BatchNorm1d + AdamW + StepLR Resume")
    axes[0].legend(frameon=False, fontsize=8)

    items_diff = [
        ("Resume loss max diff", float(rv["loss_max_diff"]), max(float(rv["loss_max_diff"]), 1e-17)),
        ("Resume pred max diff", float(rv["pred_max_diff"]), max(float(rv["pred_max_diff"]), 1e-17)),
        ("Reg ckpt reload diff", float(rv["reg_reload_max_diff"]), max(float(rv["reg_reload_max_diff"]), 1e-17)),
        ("Cls ckpt reload diff", float(rv["cls_reload_max_diff"]), max(float(rv["cls_reload_max_diff"]), 1e-17)),
    ]
    axes[1].bar(range(len(items_diff)), [v for _, _, v in items_diff], bottom=1e-18, color=COLORS["teal"])
    axes[1].set_xticks(range(len(items_diff)))
    axes[1].set_xticklabels([k for k, _, _ in items_diff], rotation=15, ha="right", fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_ylim(1e-18, 1e-9)
    for idx_d, (_, raw_v, plot_v) in enumerate(items_diff):
        axes[1].text(idx_d, plot_v * 1.8, "exact 0.0" if raw_v == 0.0 else f"{raw_v:.1e}", ha="center", va="bottom", fontsize=7.5)
    axes[1].set_ylabel("Max Abs Difference (log)")
    axes[1].set_title("Save/Load & Resume Bitwise/Float64 Equivalence")
    fig.suptitle("Checkpoint Integrity and Resumable Training Equivalence", fontweight="bold")
    _save(fig, out_path)
    return out_path


def _render_fig_28(rt: dict[str, list[dict[str, Any]]], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    for r in rt["regression"]:
        axes[0].scatter(float(r["fit_seconds"]), float(r["eval_metric"]), s=70, label=r["label"])
        axes[0].annotate(r["short_label"], (float(r["fit_seconds"]), float(r["eval_metric"])), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    axes[0].set_xscale("log")
    axes[0].margins(x=0.22, y=0.15)
    axes[0].set_xlabel("Measured Fit Duration (s, log)")
    axes[0].set_ylabel("2024 Comparison RMSE (°C)")
    axes[0].set_title("Temperature Cost vs Accuracy")

    for r in rt["classification"]:
        axes[1].scatter(float(r["fit_seconds"]), float(r["eval_metric"]), s=70, label=r["label"])
        axes[1].annotate(r["short_label"], (float(r["fit_seconds"]), float(r["eval_metric"])), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    axes[1].set_xscale("log")
    axes[1].margins(x=0.22, y=0.15)
    axes[1].set_xlabel("Measured Fit Duration (s, log)")
    axes[1].set_ylabel("2024 Comparison AP")
    axes[1].set_title("Precipitation Cost vs Accuracy")
    fig.suptitle("Measured CPU Training Cost vs 2024 Predictive Performance", fontweight="bold")
    _save(fig, out_path)
    return out_path


def generate_advanced_neural_figures(payload: dict[str, Any], figures_dir: Path) -> list[str]:
    """Render all Task 10 Matplotlib figures and return generated file paths."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _apply_plot_style()
    generated: list[str] = []

    def _finish(fig: plt.Figure, name: str) -> None:
        out = figures_dir / name
        _save(fig, out)
        generated.append(str(out))

    # 01 Dropout behavior
    dp = payload["synthetic"]["dropout_demo"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ps = np.asarray(dp["ps"], dtype=np.float64)
    axes[0].plot(ps, dp["expected_drop_fraction"], "--", color=COLORS["slate"], label="Target drop p")
    axes[0].plot(ps, dp["empirical_drop_fraction"], "o-", color=COLORS["blue"], label="Observed drop fraction")
    axes[0].set_xlabel("Dropout probability p")
    axes[0].set_ylabel("Dropped element fraction")
    axes[0].set_title("Empirical Dropout Mask Rate")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].plot(ps, dp["train_mean"], "o-", color=COLORS["teal"], label="E[train(x)] (inverted scale)")
    axes[1].plot(ps, dp["eval_mean"], "s--", color=COLORS["orange"], label="eval(x) mean")
    axes[1].set_xlabel("Dropout probability p")
    axes[1].set_ylabel("Mean activation magnitude")
    axes[1].set_title("Inverted Dropout Magnitude Preservation")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Task 10 Dropout Train vs Evaluation Verification", fontweight="bold")
    _finish(fig, "01_dropout_train_eval_behavior.png")

    # 02 BatchNorm1d & LayerNorm verification
    nv = payload["verification"]["normalization"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    bn_keys = ["forward_max_diff", "dx_max_diff", "dgamma_max_diff", "dbeta_max_diff", "running_mean_max_diff", "running_var_max_diff"]
    ln_keys = ["forward_max_diff", "dx_max_diff", "dgamma_max_diff", "dbeta_max_diff"]
    bn_vals = [max(float(nv["batchnorm"][k]), 1e-17) for k in bn_keys]
    ln_vals = [max(float(nv["layernorm"][k]), 1e-17) for k in ln_keys]
    axes[0].bar(range(len(bn_keys)), bn_vals, color=COLORS["blue"], alpha=0.88, label="BatchNorm1d")
    axes[0].set_xticks(range(len(bn_keys)))
    axes[0].set_xticklabels(["fwd", "dX", "dgamma", "dbeta", "run_mean", "run_var"], rotation=20)
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-17, 1e-9)
    axes[0].axhline(1e-12, color=COLORS["red"], linestyle="--", linewidth=1.0, label="tol=1e-12")
    axes[0].set_ylabel("Max |EarthCast - PyTorch| (log)")
    axes[0].set_title("BatchNorm1d float64 Parity")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].bar(range(len(ln_keys)), ln_vals, color=COLORS["teal"], alpha=0.88, label="LayerNorm 2D")
    axes[1].set_xticks(range(len(ln_keys)))
    axes[1].set_xticklabels(["fwd", "dX", "dgamma", "dbeta"])
    axes[1].set_yscale("log")
    axes[1].set_ylim(1e-17, 1e-9)
    axes[1].axhline(1e-12, color=COLORS["red"], linestyle="--", linewidth=1.0, label="tol=1e-12")
    axes[1].set_title("LayerNorm float64 Parity")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Normalization Layer Exactness Against PyTorch (float64)", fontweight="bold")
    _finish(fig, "02_batchnorm_and_layernorm_verification.png")

    # 03 Activation functions comparison
    act_d = payload["synthetic"]["activations"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    xg = np.asarray(act_d["x_grid"], dtype=np.float64)
    pal = [COLORS["blue"], COLORS["teal"], COLORS["orange"], COLORS["purple"], COLORS["green"]]
    for (name, ys), col in zip(act_d["values"].items(), pal):
        axes[0].plot(xg, ys, label=name, color=col, linewidth=1.8)
        axes[1].plot(xg, act_d["derivatives"][name], label=name, color=col, linewidth=1.8)
    axes[0].set_title("Activation Output f(x)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("f(x)")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_title("Analytical / Autodiff Derivative f'(x)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("f'(x)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Modern Activation Functions (Including SiLU and Tanh-Approx GELU)", fontweight="bold")
    _finish(fig, "03_activation_functions_comparison.png")

    # 04 Residual connection gradient flow
    res_d = payload["synthetic"]["residual_flow"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    layers_x = np.arange(len(res_d["plain_grad_norms"])) + 1
    axes[0].plot(layers_x, res_d["plain_grad_norms"], "o-", color=COLORS["red"], label="Plain Deep MLP (6 blocks)")
    axes[0].plot(layers_x, res_d["residual_post_grad_norms"], "s-", color=COLORS["blue"], label="Residual Post-LN")
    axes[0].plot(layers_x, res_d["residual_pre_grad_norms"], "^-", color=COLORS["green"], label="Residual Pre-LN")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Block Index (1=earliest)")
    axes[0].set_ylabel("Initial Input-Projection Grad Norm (log)")
    axes[0].set_title("Gradient Flow Across Deep Blocks")
    axes[0].legend(frameon=False, fontsize=8)

    ep_x = np.arange(1, len(res_d["plain_loss"]) + 1)
    axes[1].plot(ep_x, res_d["plain_loss"], color=COLORS["red"], label="Plain Deep MLP")
    axes[1].plot(ep_x, res_d["residual_post_loss"], color=COLORS["blue"], label="Residual Post-LN")
    axes[1].plot(ep_x, res_d["residual_pre_loss"], color=COLORS["green"], label="Residual Pre-LN")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Synthetic Training Loss")
    axes[1].set_title("Deep Synthetic Optimization Trajectory")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Residual Connections vs Plain Deep Network Gradient Flow", fontweight="bold")
    _finish(fig, "04_residual_connection_gradient_flow.png")

    # 05 AdamW vs Adam+L2
    aw_d = payload["synthetic"]["adamw_demo"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    steps_aw = np.arange(1, len(aw_d["adamw_norm"]) + 1)
    axes[0].plot(steps_aw, aw_d["adamw_norm"], "o-", color=COLORS["green"], label="AdamW (decoupled decay)")
    axes[0].plot(steps_aw, aw_d["adam_l2_norm"], "s--", color=COLORS["orange"], label="Adam + coupled L2 grad")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("||W||_2")
    axes[0].set_title("Ill-Conditioned Coordinate Decay Behavior")
    axes[0].legend(frameon=False, fontsize=8)

    pt_diffs_aw = np.maximum(np.asarray(aw_d["pytorch_max_diff"], dtype=np.float64), 1e-17)
    axes[1].plot(steps_aw, pt_diffs_aw, "o-", color=COLORS["navy"], label="Max |EarthCast - torch AdamW|")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Max Absolute Diff (log)")
    axes[1].set_title("Multi-Step AdamW PyTorch Parity (float64)")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Decoupled Weight Decay (AdamW) Verification", fontweight="bold")
    _finish(fig, "05_adamw_vs_adam_l2_comparison.png")

    # 06 Learning rate schedules
    sch_d = payload["synthetic"]["scheduler_demo"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    sch_pal = [COLORS["slate"], COLORS["blue"], COLORS["teal"], COLORS["purple"], COLORS["green"], COLORS["orange"]]
    for (label, vals), col in zip(sch_d["lr_curves"].items(), sch_pal):
        axes[0].plot(np.arange(1, len(vals) + 1), vals, label=label, color=col, linewidth=1.8)
    axes[0].set_xlabel("Step / Epoch")
    axes[0].set_ylabel("Learning Rate")
    axes[0].set_title("Scheduler LR Trajectories")
    axes[0].legend(frameon=False, fontsize=7.5)

    for (label, vals), col in zip(sch_d["synthetic_eval_mse"].items(), sch_pal):
        axes[1].plot(np.arange(1, len(vals) + 1), vals, label=label, color=col, linewidth=1.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Synthetic Eval MSE")
    axes[1].set_title("Synthetic Convergence Under LR Schedules")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Learning Rate Schedulers Comparison", fontweight="bold")
    _finish(fig, "06_learning_rate_schedules.png")

    # 07 Gradient clipping stability
    clip_d = payload["synthetic"]["clipping_demo"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ep_c = np.arange(1, len(clip_d["unclipped_loss"]) + 1)
    axes[0].plot(ep_c, clip_d["unclipped_loss"], "o--", color=COLORS["red"], label="Unclipped (lr=0.18)")
    axes[0].plot(ep_c, clip_d["clipped_loss"], "s-", color=COLORS["green"], label=f"Clipped (max_norm={clip_d['max_norm']})")
    axes[0].plot(ep_c, clip_d["overclipped_loss"], "^:", color=COLORS["orange"], label=f"Over-clipped (max_norm={clip_d['tight_norm']})")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (log)")
    axes[0].set_title("High-LR Stability vs Over-Clipping Slowdown")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].plot(ep_c, clip_d["clipped_pre_norm"], "--", color=COLORS["slate"], label="Pre-clip grad norm")
    axes[1].plot(ep_c, clip_d["clipped_post_norm"], "-", color=COLORS["blue"], label="Post-clip grad norm")
    axes[1].axhline(clip_d["max_norm"], color=COLORS["red"], linestyle=":", label="Threshold")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Global Gradient Norm (log)")
    axes[1].set_title("Pre- vs Post-Clipping Gradient Norms")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Global Gradient Norm Clipping Dynamics", fontweight="bold")
    _finish(fig, "07_gradient_clipping_stability.png")

    # 08 Synthetic overfitting regularization
    ov = payload["synthetic"]["overfitting_demo"]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    names_ov = [r["name"] for r in ov["rows"]]
    x_ov = np.arange(len(names_ov))
    w = 0.36
    ax.bar(x_ov - w / 2, [r["train_mse"] for r in ov["rows"]], width=w, color=COLORS["slate"], label="Noisy Train MSE")
    ax.bar(x_ov + w / 2, [r["test_mse"] for r in ov["rows"]], width=w, color=COLORS["teal"], label="Clean Synthetic Eval MSE")
    ax.set_xticks(x_ov)
    ax.set_xticklabels(names_ov, rotation=15, ha="right")
    ax.set_ylabel("Mean Squared Error")
    ax.set_title("Synthetic Overfitting Study: Unregularized vs Dropout vs L2 vs AdamW")
    ax.legend(frameon=False)
    _finish(fig, "08_synthetic_overfitting_regularization.png")

    # 09 & 10 Ablations
    for key, fname, metric_key, title, col_dev, col_ev in (
        ("regression_ablation", "09_temperature_regularization_ablation.png", "rmse", "Temperature Regression Regularization Ablation (RMSE, °C)", COLORS["blue"], COLORS["navy"]),
        ("classification_ablation", "10_precipitation_regularization_ablation.png", "average_precision", "Precipitation Classification Regularization Ablation (AP)", COLORS["teal"], COLORS["green"]),
    ):
        generated.append(str(_render_fig_ablation(payload[key], figures_dir / fname, metric_key, title, col_dev, col_ev)))

    # 11 & 12 Training and early stopping curves
    for key, fname, title, metric_label in (
        ("temp_curves", "11_temperature_training_and_early_stopping.png", "Temperature Training Loss & 2023 Early Stopping Curves", "2023 Dev RMSE (°C)"),
        ("rain_curves", "12_precipitation_training_and_early_stopping.png", "Precipitation Training Loss & 2023 Early Stopping Curves", "2023 Dev AP"),
    ):
        cd = payload[key]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
        for item, col in zip((cd["task09_ref"], cd["task10_selected"]), (COLORS["orange"], COLORS["blue"])):
            ep = np.arange(1, len(item["train_loss"]) + 1)
            axes[0].plot(ep, item["train_loss"], "--", color=col, alpha=0.75, label=f"{item['label']} train")
            axes[0].plot(ep, item["dev_loss"], "-", color=col, label=f"{item['label']} dev")
            axes[1].plot(ep, item["dev_metric"], "o-", markersize=3, color=col, label=f"{item['label']} (best ep={item['best_epoch']})")
            axes[1].axvline(item["best_epoch"], color=col, linestyle=":", alpha=0.7)
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Training Objective Loss")
        axes[0].set_title("Train vs 2023 Dev Loss")
        axes[0].legend(frameon=False, fontsize=7.5)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel(metric_label)
        axes[1].set_title("2023 Development Selection Metric")
        axes[1].legend(frameon=False, fontsize=7.5)
        fig.suptitle(title, fontweight="bold")
        _finish(fig, fname)

    # 13 Generalization gap comparison
    generated.append(str(_render_fig_13(payload["generalization_gaps"], figures_dir / "13_generalization_gap_comparison.png")))

    # 14 Activation sparsity diagnostics (strict zero_activation_fraction vs inactive_neuron_fraction)
    generated.append(str(_render_fig_14(payload["activation_sparsity"], figures_dir / "14_activation_sparsity_diagnostics.png")))

    # 15 Gradient norm & LR trajectories
    gt = payload["gradient_trajectories"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for item, col_pre, col_post in (
        (gt["temp_selected"], COLORS["orange"], COLORS["blue"]),
        (gt["rain_selected"], COLORS["red"], COLORS["teal"]),
    ):
        ep = np.arange(1, len(item["pre_clip_grad_norm"]) + 1)
        axes[0].plot(ep, item["pre_clip_grad_norm"], "--", color=col_pre, alpha=0.8, label=f"{item['label']} pre-clip")
        axes[0].plot(ep, item["post_clip_grad_norm"], "-", color=col_post, label=f"{item['label']} post-clip")
        axes[1].plot(ep, item["lr"], "o-", markersize=3, color=col_post, label=f"{item['label']} LR")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Mean Batch Global Grad Norm (log)")
    axes[0].set_title("Pre- vs Post-Clipping Gradient Norms")
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Learning Rate")
    axes[1].set_title("Effective Learning Rate Across Epochs")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Selected Models Gradient Norms and Learning-Rate Schedules", fontweight="bold")
    _finish(fig, "15_gradient_norm_trajectories.png")

    # 16 Learning curves by sample size
    lc = payload["learning_curves"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    ns = lc["sample_counts"]
    lc_cols = [COLORS["slate"], COLORS["orange"], COLORS["red"], COLORS["blue"]]
    for (mname, vals), col in zip(lc["regression_rmse"].items(), lc_cols):
        axes[0].plot(ns, vals, "o-", color=col, linewidth=1.8, label=mname)
    axes[0].set_xlabel("Chronological Training Window Samples (2015–EndYear)")
    axes[0].set_ylabel("Fixed 2023 Dev RMSE (°C)")
    axes[0].set_title("Temperature Learning Curves")
    axes[0].legend(frameon=False, fontsize=8)

    for (mname, vals), col in zip(lc["classification_ap"].items(), lc_cols):
        axes[1].plot(ns, vals, "s-", color=col, linewidth=1.8, label=mname)
    axes[1].set_xlabel("Chronological Training Window Samples (2015–EndYear)")
    axes[1].set_ylabel("Fixed 2023 Dev Average Precision")
    axes[1].set_title("Precipitation Learning Curves")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Chronological Sample-Size Learning Curves (Evaluated on Fixed 2023 Dev)", fontweight="bold")
    _finish(fig, "16_learning_curves_sample_size.png")

    # 17 & 18 Leaderboards
    for key, fname, metric_k, xlabel, title in (
        ("regression_leaderboard", "17_temperature_model_leaderboard.png", "rmse", "2024 Comparison RMSE (°C)", "Temperature Forecasting Leaderboard (2024 Internal Comparison)"),
        ("classification_leaderboard", "18_precipitation_model_leaderboard.png", "average_precision", "2024 Comparison Average Precision", "Precipitation Forecasting Leaderboard (2024 Internal Comparison)"),
    ):
        rows = sorted(payload[key], key=lambda r: float(r[metric_k]), reverse=(metric_k == "average_precision"))
        fig, ax = plt.subplots(figsize=(10.5, max(4.3, 0.36 * len(rows) + 1.2)))
        y_pos = np.arange(len(rows))
        bar_cols = [
            COLORS["green"] if "Task 10" in str(r["model_family"]) else (COLORS["orange"] if "Task 09" in str(r["model_family"]) else COLORS["slate"])
            for r in rows
        ]
        vals = [float(r[metric_k]) for r in rows]
        ax.barh(y_pos, vals, color=bar_cols, alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([r["model_name"] for r in rows], fontsize=8)
        ax.invert_yaxis()
        for idx, v in enumerate(vals):
            ax.text(v, idx, f" {v:.4f}", va="center", fontsize=7.5)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        _finish(fig, fname)

    # 19 Temperature actual vs predicted & residuals
    tp = payload["temp_predictions_sample"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    yt = np.asarray(tp["y_true"], dtype=np.float64)
    yp9 = np.asarray(tp["y_pred_t09"], dtype=np.float64)
    yp10 = np.asarray(tp["y_pred_t10"], dtype=np.float64)
    axes[0].scatter(yt, yp10, s=10, alpha=0.45, color=COLORS["blue"], label="Task 10 Selected MLP")
    lo, hi = float(min(yt.min(), yp10.min())), float(max(yt.max(), yp10.max()))
    axes[0].plot([lo, hi], [lo, hi], "--", color=COLORS["navy"], label="Identity y = y_hat")
    axes[0].set_xlabel("Actual 2024 Temperature +24h (°C)")
    axes[0].set_ylabel("Predicted Temperature (°C)")
    axes[0].set_title("2024 Actual vs Predicted (Subsampled Points)")
    axes[0].legend(frameon=False, fontsize=8)

    axes[1].hist(yp9 - yt, bins=28, alpha=0.5, color=COLORS["orange"], label="Task 09 Ref Residual", density=True)
    axes[1].hist(yp10 - yt, bins=28, alpha=0.55, color=COLORS["blue"], label="Task 10 Selected Residual", density=True)
    axes[1].axvline(0.0, color=COLORS["navy"], linestyle="--")
    axes[1].set_xlabel("Prediction Error (Pred - Actual, °C)")
    axes[1].set_ylabel("Density")
    axes[1].set_title("2024 Forecast Error Distribution")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Task 10 Temperature Prediction Quality on 2024 Comparison", fontweight="bold")
    _finish(fig, "19_temperature_actual_vs_predicted_and_residuals.png")

    # 20 PR & ROC curves
    curves = payload["rain_curves_2024"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for item, col in zip(curves, (COLORS["slate"], COLORS["purple"], COLORS["orange"], COLORS["green"])):
        axes[0].plot(item["pr_recall"], item["pr_precision"], color=col, linewidth=1.7, label=f"{item['label']} (AP={item['ap']:.4f})")
        axes[1].plot(item["roc_fpr"], item["roc_tpr"], color=col, linewidth=1.7, label=f"{item['label']} (AUC={item['roc_auc']:.4f})")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_title("2024 Precision-Recall Curves")
    axes[0].legend(frameon=False, fontsize=7.5)
    axes[1].plot([0, 1], [0, 1], "--", color=COLORS["light"])
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_title("2024 ROC Curves")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Precipitation Classification Discrimination on 2024 Comparison", fontweight="bold")
    _finish(fig, "20_precipitation_pr_and_roc_curves.png")

    # 21 Calibration & Brier
    cal = payload["calibration_plot"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    axes[0].plot([0, 1], [0, 1], "--", color=COLORS["slate"], label="Perfect calibration")
    for item, col in zip(cal["reliability_series"], (COLORS["blue"], COLORS["teal"], COLORS["purple"], COLORS["orange"])):
        axes[0].plot(item["bin_conf"], item["bin_acc"], "o-", color=col, label=f"{item['label']} (ECE={item['ece']:.4f})")
    axes[0].set_xlabel("Mean Predicted Probability")
    axes[0].set_ylabel("Empirical Positive Frequency")
    axes[0].set_title("2024 Reliability Diagram (2023-Fitted Calibrators)")
    axes[0].legend(frameon=False, fontsize=7.5)

    names_cal = [r["label"] for r in cal["summary_rows"]]
    x_cal = np.arange(len(names_cal))
    w = 0.36
    axes[1].bar(x_cal - w / 2, [r["brier"] for r in cal["summary_rows"]], width=w, color=COLORS["blue"], label="Brier Score")
    axes[1].bar(x_cal + w / 2, [r["log_loss"] for r in cal["summary_rows"]], width=w, color=COLORS["orange"], label="Log Loss")
    axes[1].set_xticks(x_cal)
    axes[1].set_xticklabels(names_cal, rotation=18, ha="right", fontsize=8)
    axes[1].set_ylabel("Loss (lower is better)")
    axes[1].set_title("Proper Scoring Rules Before vs After Calibration")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Probability Calibration Evaluation (2024 Frozen Comparison)", fontweight="bold")
    _finish(fig, "21_probability_calibration_and_brier.png")

    # 22 Multi-task & gradient alignment
    generated.append(str(_render_fig_22(payload["multitask"], figures_dir / "22_multitask_regularized_and_gradient_alignment.png")))

    # 23 Weather regime error comparison
    reg_d = payload["regime_errors"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.5))
    rids = [f"R{r['regime_id']} ({r['short_name']})" for r in reg_d["rows"]]
    x_r = np.arange(len(rids))
    w = 0.27
    axes[0].bar(x_r - w, [r["t09_temp_rmse"] for r in reg_d["rows"]], width=w, color=COLORS["orange"], label="Task 09 MLP")
    axes[0].bar(x_r, [r["t10_temp_rmse"] for r in reg_d["rows"]], width=w, color=COLORS["blue"], label="Task 10 Selected MLP")
    axes[0].bar(x_r + w, [r["lgb_temp_rmse"] for r in reg_d["rows"]], width=w, color=COLORS["slate"], label="LightGBM Ref")
    axes[0].set_xticks(x_r)
    axes[0].set_xticklabels(rids, rotation=16, ha="right", fontsize=8)
    axes[0].set_ylabel("2024 Regime RMSE (°C)")
    axes[0].set_title("Temperature Error Across K=4 Weather Regimes")
    axes[0].legend(frameon=False, fontsize=7.5)

    axes[1].bar(x_r - w, [r["t09_rain_ap"] for r in reg_d["rows"]], width=w, color=COLORS["orange"], label="Task 09 MLP")
    axes[1].bar(x_r, [r["t10_rain_ap"] for r in reg_d["rows"]], width=w, color=COLORS["teal"], label="Task 10 Selected MLP")
    axes[1].bar(x_r + w, [r["lgb_rain_ap"] for r in reg_d["rows"]], width=w, color=COLORS["slate"], label="LightGBM Ref")
    axes[1].set_xticks(x_r)
    axes[1].set_xticklabels(rids, rotation=16, ha="right", fontsize=8)
    axes[1].set_ylabel("2024 Regime AP")
    axes[1].set_title("Precipitation AP Across K=4 Weather Regimes")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.suptitle("Weather Regime-Stratified Evaluation (2024 Comparison)", fontweight="bold")
    _finish(fig, "23_weather_regime_error_comparison.png")

    # 24 Summer rain & R2 analysis (explicit separate denominators)
    sr = payload["summer_rain_analysis"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    strata = sr["strata_rows"]
    x_s = np.arange(len(strata))
    w = 0.27
    axes[0].bar(x_s - w, [r["t09_fnr"] for r in strata], width=w, color=COLORS["orange"], label="Task 09 MLP FNR")
    axes[0].bar(x_s, [r["t10_fnr"] for r in strata], width=w, color=COLORS["red"], label="Task 10 Selected MLP FNR")
    axes[0].bar(x_s + w, [r["lgb_fnr"] for r in strata], width=w, color=COLORS["slate"], label="LightGBM Ref FNR")
    axes[0].set_xticks(x_s)
    axes[0].set_xticklabels([f"{r['stratum']}\n(pos={r['positive_origins']})" for r in strata], fontsize=8)
    axes[0].set_ylabel("False Negative Rate (FN / stratum positives)")
    axes[0].set_title("Missed Rain Origin Rate (Separate Denominators)")
    axes[0].legend(frameon=False, fontsize=7.5)

    axes[1].bar(x_s - w, [r["t09_recall"] for r in strata], width=w, color=COLORS["orange"], label="Task 09 MLP Recall")
    axes[1].bar(x_s, [r["t10_recall"] for r in strata], width=w, color=COLORS["teal"], label="Task 10 Selected MLP Recall")
    axes[1].bar(x_s + w, [r["lgb_recall"] for r in strata], width=w, color=COLORS["green"], label="LightGBM Ref Recall")
    axes[1].set_xticks(x_s)
    axes[1].set_xticklabels([f"{r['stratum']}\n(n={r['total_origins']})" for r in strata], fontsize=8)
    axes[1].set_ylabel("Positive Origin Recall")
    axes[1].set_title("Stratum-Specific Detection Rate (2024 Origins)")
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.suptitle("R2 Regime and JJA Summer Rain Detection Analysis (Overlapping 24h Origins)", fontweight="bold")
    _finish(fig, "24_summer_rain_and_r2_analysis.png")

    # 25 Paired block bootstrap uncertainty
    boot = payload["bootstrap_comparisons"]
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    y_b = np.arange(len(boot))
    means = [float(b["delta_mean"]) for b in boot]
    lo_err = [float(b["delta_mean"] - b["ci_low"]) for b in boot]
    hi_err = [float(b["ci_high"] - b["delta_mean"]) for b in boot]
    cols_b = [COLORS["teal"] if "AP" in b["metric"] else COLORS["blue"] for b in boot]
    ax.errorbar(means, y_b, xerr=[lo_err, hi_err], fmt="o", color=COLORS["navy"], ecolor=COLORS["slate"], capsize=4)
    ax.scatter(means, y_b, c=cols_b, s=45, zorder=5)
    ax.axvline(0.0, color=COLORS["red"], linestyle="--", linewidth=1.1)
    ax.set_yticks(y_b)
    ax.set_yticklabels([b["label"] for b in boot], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Block-Bootstrap Mean Difference (95% CI, 168h Blocks)")
    ax.set_title("2024 Paired Block-Bootstrap Statistical Uncertainty")
    _finish(fig, "25_paired_bootstrap_uncertainty.png")

    # 26 Seed stability
    sd = payload["seed_stability"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    axes[0].bar(
        ["Task 09 Temp Ref", "Task 10 Temp Sel"],
        [sd["t09_reg_mean"], sd["t10_reg_mean"]],
        yerr=[sd["t09_reg_std"], sd["t10_reg_std"]],
        color=[COLORS["orange"], COLORS["blue"]],
        capsize=5,
        alpha=0.88,
    )
    axes[0].set_ylabel("2024 RMSE (°C, mean ± std)")
    axes[0].set_title("Temperature Seed Stability (42, 123, 777)")

    axes[1].bar(
        ["Task 09 Rain Ref", "Task 10 Rain Sel"],
        [sd["t09_cls_mean"], sd["t10_cls_mean"]],
        yerr=[sd["t09_cls_std"], sd["t10_cls_std"]],
        color=[COLORS["orange"], COLORS["teal"]],
        capsize=5,
        alpha=0.88,
    )
    axes[1].set_ylabel("2024 AP (mean ± std)")
    axes[1].set_title("Precipitation Seed Stability (42, 123, 777)")
    fig.suptitle("Multi-Seed Variance Comparison (Task 09 Reference vs Task 10 Regularized)", fontweight="bold")
    _finish(fig, "26_seed_stability_comparison.png")

    # 27 Checkpoint & resume equivalence
    generated.append(str(_render_fig_27(payload["verification"]["checkpoint_resume"], figures_dir / "27_checkpoint_and_resume_equivalence.png")))

    # 28 Runtime vs performance
    generated.append(str(_render_fig_28(payload["runtime_rows"], figures_dir / "28_training_cost_vs_performance.png")))

    return generated


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_figure_targets(figures: Sequence[str] | None) -> list[str]:
    if not figures:
        return list(AUDITED_TASK10_FIGURES)
    resolved: list[str] = []
    by_prefix = {f[:2]: f for f in TASK10_FIGURE_FILES}
    by_name = {f: f for f in TASK10_FIGURE_FILES}
    for raw in figures:
        token = str(raw).strip()
        if token.lower() == "audited":
            for f in AUDITED_TASK10_FIGURES:
                if f not in resolved:
                    resolved.append(f)
            continue
        if token in by_name:
            target = by_name[token]
        elif token.zfill(2) in by_prefix:
            target = by_prefix[token.zfill(2)]
        else:
            raise ValueError(f"Unsupported Task 10 figure identifier: {raw!r}")
        if target not in resolved:
            resolved.append(target)
    supported = set(AUDITED_TASK10_FIGURES)
    unsupported = [f for f in resolved if f not in supported]
    if unsupported:
        raise ValueError(
            "Report-only regeneration supports the audited subset with complete persisted source data "
            f"{AUDITED_TASK10_FIGURES}; unsupported without re-running experiments: {unsupported}"
        )
    return resolved


def _require_finite_df_columns(df: pd.DataFrame, required_cols: Sequence[str], src_name: str) -> None:
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing} in {src_name}")
    if df.empty:
        raise ValueError(f"Persisted report {src_name} is empty")
    for col in required_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            vals = df[col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)):
                raise ValueError(f"Non-finite numeric values found in {src_name} column {col}")


def _build_runtime_split_from_reports(reports_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], list[Path]]:
    rt_path = reports_dir / "runtime-benchmark.csv"
    reg_path = reports_dir / "ablation-regression.csv"
    cls_path = reports_dir / "ablation-classification.csv"
    for p in (rt_path, reg_path, cls_path):
        if not p.exists():
            raise FileNotFoundError(f"Required persisted report not found: {p}")
    rt_df = pd.read_csv(rt_path)
    reg_df = pd.read_csv(reg_path)
    cls_df = pd.read_csv(cls_path)
    _require_finite_df_columns(rt_df, ("label", "short_label", "fit_seconds", "eval_metric", "n_eval"), rt_path.name)
    _require_finite_df_columns(reg_df, ("eval_rmse",), reg_path.name)
    _require_finite_df_columns(cls_df, ("eval_average_precision",), cls_path.name)

    rows = rt_df.to_dict(orient="records")
    rain_start = next((idx for idx, r in enumerate(rows) if "rain" in str(r["label"]).lower() or "rain" in str(r["short_label"]).lower()), None)
    if rain_start is None or rain_start == 0:
        raise ValueError("Unable to unambiguously separate regression vs classification rows in runtime-benchmark.csv")
    reg_rows = rows[:rain_start]
    cls_rows = rows[rain_start:]

    # Cross-verify Custom Engine rows against ablation-regression.csv and ablation-classification.csv
    reg_metrics = reg_df["eval_rmse"].to_numpy(dtype=np.float64)
    cls_metrics = cls_df["eval_average_precision"].to_numpy(dtype=np.float64)
    for r in reg_rows:
        if "pytorch" not in str(r["label"]).lower():
            if not np.any(np.isclose(reg_metrics, float(r["eval_metric"]), rtol=0.0, atol=1e-9)):
                raise ValueError(f"Inconsistent runtime-benchmark regression metric {r['eval_metric']} vs ablation-regression.csv")
    for r in cls_rows:
        if "pytorch" not in str(r["label"]).lower():
            if not np.any(np.isclose(cls_metrics, float(r["eval_metric"]), rtol=0.0, atol=1e-9)):
                raise ValueError(f"Inconsistent runtime-benchmark classification metric {r['eval_metric']} vs ablation-classification.csv")
    return {"regression": reg_rows, "classification": cls_rows}, [rt_path, reg_path, cls_path]


def regenerate_advanced_neural_figures(
    reports_dir: Path,
    figures: Sequence[str] | None = None,
    figures_dir: Path | None = None,
    write_manifest: bool = True,
) -> dict[str, Any]:
    """Regenerate selected Task 10 figures directly from persisted reports with zero placeholders.

    Verifies required persisted reports exist, validates data finiteness and cross-file
    consistency, renders only the requested figures, and records exact provenance.
    """
    targets = _resolve_figure_targets(figures)
    out_dir = figures_dir if figures_dir is not None else (reports_dir / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    _apply_plot_style()

    source_files_used: dict[str, str] = {}
    consistency_checks: dict[str, Any] = {}
    regenerated: dict[str, dict[str, Any]] = {}

    def _track_source(path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Required persisted report missing: {path}")
        source_files_used[path.name] = _sha256_file(path)

    for fname in targets:
        out_path = out_dir / fname
        if fname == "09_temperature_regularization_ablation.png":
            p_reg = reports_dir / "ablation-regression.csv"
            _track_source(p_reg)
            df = pd.read_csv(p_reg)
            _require_finite_df_columns(df, ("candidate_id", "dev_rmse", "eval_rmse", "selected"), p_reg.name)
            rows = df.to_dict(orient="records")
            _render_fig_ablation(rows, out_path, "rmse", "Temperature Regression Regularization Ablation (RMSE, °C)", COLORS["blue"], COLORS["navy"])
            consistency_checks[fname] = {
                "n_candidates": len(rows),
                "selected_candidate": next((r["candidate_id"] for r in rows if bool(r["selected"])), None),
                "min_dev_rmse": float(df["dev_rmse"].min()),
                "min_eval_rmse": float(df["eval_rmse"].min()),
            }
        elif fname == "10_precipitation_regularization_ablation.png":
            p_cls = reports_dir / "ablation-classification.csv"
            _track_source(p_cls)
            df = pd.read_csv(p_cls)
            _require_finite_df_columns(df, ("candidate_id", "dev_average_precision", "eval_average_precision", "selected"), p_cls.name)
            rows = df.to_dict(orient="records")
            _render_fig_ablation(rows, out_path, "average_precision", "Precipitation Classification Regularization Ablation (AP)", COLORS["teal"], COLORS["green"])
            consistency_checks[fname] = {
                "n_candidates": len(rows),
                "selected_candidate": next((r["candidate_id"] for r in rows if bool(r["selected"])), None),
                "max_dev_ap": float(df["dev_average_precision"].max()),
                "max_eval_ap": float(df["eval_average_precision"].max()),
            }
        elif fname == "13_generalization_gap_comparison.png":
            p_reg = reports_dir / "ablation-regression.csv"
            p_cls = reports_dir / "ablation-classification.csv"
            _track_source(p_reg)
            _track_source(p_cls)
            df_reg = pd.read_csv(p_reg)
            df_cls = pd.read_csv(p_cls)
            _require_finite_df_columns(df_reg, ("candidate_id", "train_rmse", "dev_rmse", "eval_rmse", "selected"), p_reg.name)
            _require_finite_df_columns(df_cls, ("candidate_id", "train_average_precision", "dev_average_precision", "eval_average_precision", "selected"), p_cls.name)
            reg_rows = df_reg.to_dict(orient="records")
            cls_rows = df_cls.to_dict(orient="records")
            sel_reg = next((r for r in reg_rows if bool(r["selected"])), reg_rows[0])
            sel_cls = next((r for r in cls_rows if bool(r["selected"])), cls_rows[0])
            reg_sub = reg_rows[:6] + ([sel_reg] if sel_reg["candidate_id"] not in {x["candidate_id"] for x in reg_rows[:6]} else [])
            cls_sub = cls_rows[:6] + ([sel_cls] if sel_cls["candidate_id"] not in {x["candidate_id"] for x in cls_rows[:6]} else [])
            gg = {
                "regression": [{"label": str(r["candidate_id"]).replace("t10_reg_", ""), "train": float(r["train_rmse"]), "dev": float(r["dev_rmse"]), "eval": float(r["eval_rmse"])} for r in reg_sub],
                "classification": [{"label": str(r["candidate_id"]).replace("t10_cls_", ""), "train": float(r["train_average_precision"]), "dev": float(r["dev_average_precision"]), "eval": float(r["eval_average_precision"])} for r in cls_sub],
            }
            _render_fig_13(gg, out_path)
            consistency_checks[fname] = {
                "regression_plotted_candidates": [x["label"] for x in gg["regression"]],
                "classification_plotted_candidates": [x["label"] for x in gg["classification"]],
            }
        elif fname == "14_activation_sparsity_diagnostics.png":
            p_sp = reports_dir / "activation-sparsity.json"
            _track_source(p_sp)
            sp = json.loads(p_sp.read_text(encoding="utf-8"))
            if not sp.get("models") or not sp.get("persistent_traces"):
                raise ValueError("Invalid activation-sparsity.json payload")
            _render_fig_14(sp, out_path)
            consistency_checks[fname] = {
                "models": [m["label"] for m in sp["models"]],
                "n_traces": len(sp["persistent_traces"]),
            }
        elif fname == "22_multitask_regularized_and_gradient_alignment.png":
            p_mt = reports_dir / "multitask-results.csv"
            p_gd = reports_dir / "gradient-diagnostics.json"
            _track_source(p_mt)
            _track_source(p_gd)
            df_mt = pd.read_csv(p_mt)
            _require_finite_df_columns(df_mt, ("label", "eval_temp_rmse", "eval_rain_ap"), p_mt.name)
            gd = json.loads(p_gd.read_text(encoding="utf-8"))
            align = gd.get("multitask_alignment")
            if not align or not align.get("epochs") or not align.get("cosine_similarity"):
                raise ValueError("Missing multitask_alignment in gradient-diagnostics.json")
            mt_payload = {
                "rows": df_mt.to_dict(orient="records"),
                "alignment_trace": align,
            }
            _render_fig_22(mt_payload, out_path)
            consistency_checks[fname] = {
                "models": [str(r["label"]) for r in mt_payload["rows"]],
                "alignment_epochs": [int(e) for e in align["epochs"]],
            }
        elif fname == "27_checkpoint_and_resume_equivalence.png":
            p_rv = reports_dir / "checkpoint-resume-verification.json"
            _track_source(p_rv)
            rv = json.loads(p_rv.read_text(encoding="utf-8"))
            for key in ("split_epoch", "uninterrupted_dev_loss", "resumed_dev_loss", "loss_max_diff", "pred_max_diff", "reg_reload_max_diff", "cls_reload_max_diff"):
                if key not in rv:
                    raise ValueError(f"Missing key {key!r} in checkpoint-resume-verification.json")
            _render_fig_27(rv, out_path)
            consistency_checks[fname] = {
                "split_epoch": int(rv["split_epoch"]),
                "loss_max_diff": float(rv["loss_max_diff"]),
                "pred_max_diff": float(rv["pred_max_diff"]),
            }
        elif fname == "28_training_cost_vs_performance.png":
            rt_payload, rt_paths = _build_runtime_split_from_reports(reports_dir)
            for rp in rt_paths:
                _track_source(rp)
            _render_fig_28(rt_payload, out_path)
            consistency_checks[fname] = {
                "regression_labels": [str(r["label"]) for r in rt_payload["regression"]],
                "classification_labels": [str(r["label"]) for r in rt_payload["classification"]],
            }
        regenerated[fname] = {
            "path": str(out_path),
            "sha256": _sha256_file(out_path),
            "size_bytes": int(out_path.stat().st_size),
        }

    manifest = {
        "reports_dir": str(reports_dir),
        "figures_dir": str(out_dir),
        "placeholder_values_used": False,
        "target_figures": targets,
        "source_files_sha256": source_files_used,
        "regenerated_figures": regenerated,
        "consistency_checks": consistency_checks,
    }
    if write_manifest:
        (reports_dir / "figure-regeneration-manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
    return manifest

