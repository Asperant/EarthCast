"""Reproducible Matplotlib visualizations for EarthCast Task 10 advanced neural training."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_task10_figures(payload: dict[str, Any], figures_dir: Path) -> list[str]:
    """Render all Task 10 Matplotlib figures and return generated file paths."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "font.size": 9,
        }
    )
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
        rows = payload[key]
        fig, ax = plt.subplots(figsize=(11.5, 5.2))
        y_pos = np.arange(len(rows))
        h = 0.36
        dev_vals = [float(r[f"dev_{metric_key}"]) for r in rows]
        ev_vals = [float(r[f"eval_{metric_key}"]) for r in rows]
        labels = [f"{r['candidate_id']} {'*' if r['selected'] else ''}".strip() for r in rows]
        ax.barh(y_pos - h / 2, dev_vals, height=h, color=col_dev, alpha=0.85, label="2023 Dev (Selection)")
        ax.barh(y_pos + h / 2, ev_vals, height=h, color=col_ev, alpha=0.92, label="2024 Frozen Comparison")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("RMSE (°C, lower is better)" if metric_key == "rmse" else "Average Precision (higher is better)")
        ax.set_title(title, pad=24)
        ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 1.01), ncol=2, fontsize=8.5)
        _finish(fig, fname)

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
    gg = payload["generalization_gaps"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    for ax, sub, title, ylabel in (
        (axes[0], gg["regression"], "Temperature Generalization Gap (Eval - Train RMSE)", "RMSE (°C)"),
        (axes[1], gg["classification"], "Precipitation Generalization Gap (Train - Eval AP)", "AP"),
    ):
        x = np.arange(len(sub))
        w = 0.27
        vals_all = [r["train"] for r in sub] + [r["dev"] for r in sub] + [r["eval"] for r in sub]
        ax.bar(x - w, [r["train"] for r in sub], width=w, color=COLORS["slate"], label="2015–2022 Train")
        ax.bar(x, [r["dev"] for r in sub], width=w, color=COLORS["teal"], label="2023 Dev")
        ax.bar(x + w, [r["eval"] for r in sub], width=w, color=COLORS["navy"], label="2024 Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels([r["label"] for r in sub], rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0.0, max(vals_all) * 1.18)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center")
    fig.suptitle("Train vs 2023 Dev vs 2024 Frozen Comparison Generalization", fontweight="bold")
    _finish(fig, "13_generalization_gap_comparison.png")

    # 14 Activation sparsity diagnostics (strict zero_activation_fraction vs inactive_neuron_fraction)
    sp = payload["activation_sparsity"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    models_sp = sp["models"]
    x_sp = np.arange(len(models_sp))
    w = 0.27
    axes[0].bar(x_sp - w, [m["zero_activation_fraction"] for m in models_sp], width=w, color=COLORS["orange"], label="zero_activation_fraction")
    axes[0].bar(x_sp, [m["inactive_neuron_fraction"] for m in models_sp], width=w, color=COLORS["red"], label="inactive_neuron_fraction (sample)")
    axes[0].bar(x_sp + w, [m["persistent_inactive_fraction"] for m in models_sp], width=w, color=COLORS["purple"], label="persistent_inactive (multi-epoch)")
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
    _finish(fig, "14_activation_sparsity_diagnostics.png")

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
    mt = payload["multitask"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    mt_rows = mt["rows"]
    x_mt = np.arange(len(mt_rows))
    ax2 = axes[0].twinx()
    b1 = axes[0].bar(x_mt - 0.18, [r["eval_temp_rmse"] for r in mt_rows], width=0.34, color=COLORS["blue"], label="Temp RMSE (°C)")
    b2 = ax2.bar(x_mt + 0.18, [r["eval_rain_ap"] for r in mt_rows], width=0.34, color=COLORS["teal"], label="Rain AP")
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
    _finish(fig, "22_multitask_regularized_and_gradient_alignment.png")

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
    rv = payload["verification"]["checkpoint_resume"]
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
    _finish(fig, "27_checkpoint_and_resume_equivalence.png")

    # 28 Runtime vs performance
    rt = payload["runtime_rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    for r in rt["regression"]:
        axes[0].scatter(r["fit_seconds"], r["eval_metric"], s=70, label=r["label"])
        axes[0].annotate(r["short_label"], (r["fit_seconds"], r["eval_metric"]), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    axes[0].set_xscale("log")
    axes[0].margins(x=0.22, y=0.15)
    axes[0].set_xlabel("Measured Fit Duration (s, log)")
    axes[0].set_ylabel("2024 Comparison RMSE (°C)")
    axes[0].set_title("Temperature Cost vs Accuracy")

    for r in rt["classification"]:
        axes[1].scatter(r["fit_seconds"], r["eval_metric"], s=70, label=r["label"])
        axes[1].annotate(r["short_label"], (r["fit_seconds"], r["eval_metric"]), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    axes[1].set_xscale("log")
    axes[1].margins(x=0.22, y=0.15)
    axes[1].set_xlabel("Measured Fit Duration (s, log)")
    axes[1].set_ylabel("2024 Comparison AP")
    axes[1].set_title("Precipitation Cost vs Accuracy")
    fig.suptitle("Measured CPU Training Cost vs 2024 Predictive Performance", fontweight="bold")
    _finish(fig, "28_training_cost_vs_performance.png")

    return generated
