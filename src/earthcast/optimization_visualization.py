"""Reproducible Matplotlib visualization suite for Task 04 optimization & regularization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {
    "navy": "#183153",
    "blue": "#276FBF",
    "teal": "#2A9D8F",
    "orange": "#E76F51",
    "gold": "#E9C46A",
    "purple": "#6B46C1",
    "red": "#DC2626",
    "slate": "#64748B",
}

OPTIMIZER_COLORS = {
    "Batch GD": COLORS["navy"],
    "SGD": COLORS["orange"],
    "Mini-Batch GD": COLORS["blue"],
    "Momentum": COLORS["purple"],
    "RMSProp": COLORS["gold"],
    "Adam": COLORS["teal"],
}

TASK04_FIGURE_FILES = (
    "01_optimizer_convergence_by_epoch.png",
    "02_optimizer_convergence_by_updates.png",
    "03_optimizer_convergence_by_time.png",
    "04_learning_rate_comparison.png",
    "05_learning_rate_divergence.png",
    "06_batch_size_comparison.png",
    "07_gradient_norm_history.png",
    "08_scaled_vs_unscaled_convergence.png",
    "09_analytical_vs_iterative_solution.png",
    "10_ridge_regularization_path.png",
    "11_lasso_regularization_path.png",
    "12_regularization_validation_error.png",
    "13_coefficient_norm_comparison.png",
    "14_lasso_feature_sparsity.png",
    "15_task04_model_leaderboard.png",
)


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_optimizer_convergence_by_epoch(
    curves_by_group: dict[str, list[dict[str, Any]]],
    ols_objectives: dict[str, float],
    output_path: Path,
) -> None:
    groups = [g for g in ("D_historical_temperature", "E_full_features") if g in curves_by_group]
    fig, axes = plt.subplots(1, len(groups), figsize=(12.2, 4.8), sharey=False)
    if len(groups) == 1:
        axes = [axes]
    for ax, group_key in zip(axes, groups):
        ols_obj = ols_objectives[group_key]
        for entry in curves_by_group[group_key]:
            hist = entry["epoch_history"]
            epochs = [h["epoch"] for h in hist if h["objective"] is not None]
            objs = [h["objective"] for h in hist if h["objective"] is not None]
            color = OPTIMIZER_COLORS.get(entry["optimizer_label"], COLORS["slate"])
            ax.semilogy(epochs, objs, linewidth=1.8, label=entry["optimizer_label"], color=color)
        ax.axhline(ols_obj, color=COLORS["red"], linestyle="--", linewidth=1.3, label=f"OLS Optimum ({ols_obj:.4f})")
        ax.set_title(f"{group_key}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training Objective J(w, b) [°C² / 2]")
        ax.legend(loc="upper right")
    fig.suptitle("Optimizer Convergence by Epoch (Log Objective Scale)", y=1.02, fontweight="bold")
    fig.tight_layout()
    _save(fig, output_path)


def plot_optimizer_convergence_by_updates(
    curves_e: list[dict[str, Any]],
    ols_obj_e: float,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for entry in curves_e:
        pts = [p for p in entry["checkpoints"] if p["objective"] is not None and p["updates"] > 0]
        if not pts:
            continue
        updates = [p["updates"] for p in pts]
        gap = [max(1e-8, p["objective"] - ols_obj_e) for p in pts]
        color = OPTIMIZER_COLORS.get(entry["optimizer_label"], COLORS["slate"])
        ax.loglog(updates, gap, marker="o", markersize=3.5, linewidth=1.8, color=color, label=entry["optimizer_label"])
    ax.set_xlabel("Parameter Updates (log scale)")
    ax.set_ylabel("Objective Gap J - J_OLS (°C² / 2, log scale)")
    ax.set_title("Experiment E (140 Features): Objective Gap vs Parameter Updates")
    ax.legend(loc="upper right")
    _save(fig, output_path)


def plot_optimizer_convergence_by_time(
    curves_e: list[dict[str, Any]],
    ols_obj_e: float,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for entry in curves_e:
        pts = [p for p in entry["checkpoints"] if p["objective"] is not None]
        times = [p["elapsed_sec"] for p in pts]
        objs = [p["objective"] for p in pts]
        color = OPTIMIZER_COLORS.get(entry["optimizer_label"], COLORS["slate"])
        ax.semilogy(times, objs, linewidth=1.8, color=color, label=entry["optimizer_label"])
    ax.axhline(ols_obj_e, color=COLORS["red"], linestyle="--", linewidth=1.3, label=f"OLS Optimum ({ols_obj_e:.4f})")
    ax.set_xlabel("Wall-Clock Training Time (s)")
    ax.set_ylabel("Training Objective J(w, b) [°C² / 2]")
    ax.set_title("Experiment E (140 Features): Training Objective vs Wall-Clock Time")
    ax.legend(loc="upper right")
    _save(fig, output_path)


def plot_learning_rate_comparison(
    lr_df: pd.DataFrame,
    lipschitz_2_over_l: dict[str, float],
    output_path: Path,
) -> None:
    subset = lr_df.loc[lr_df["problem_key"] == "E_full_features"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for opt_name, color in (("Batch GD", COLORS["navy"]), ("Adam (batch=512)", COLORS["teal"])):
        sub = subset.loc[subset["optimizer_label"] == opt_name].sort_values("learning_rate")
        conv = sub.loc[~sub["diverged"]]
        div = sub.loc[sub["diverged"]]
        axes[0].semilogx(conv["learning_rate"], conv["final_objective"], marker="o", linewidth=1.8, color=color, label=f"{opt_name} (converged/stable)")
        axes[1].semilogx(conv["learning_rate"], conv["val_rmse"], marker="o", linewidth=1.8, color=color, label=f"{opt_name} (stable)")
        if not div.empty:
            y_top_0 = float(conv["final_objective"].max()) * 1.15 if not conv.empty else 200.0
            y_top_1 = float(conv["val_rmse"].max()) * 1.05 if not conv.empty else 20.0
            axes[0].scatter(div["learning_rate"], [y_top_0] * len(div), marker="x", s=80, color=COLORS["red"], zorder=5, label=f"{opt_name} diverged (marked at top)")
            axes[1].scatter(div["learning_rate"], [y_top_1] * len(div), marker="x", s=80, color=COLORS["red"], zorder=5, label=f"{opt_name} diverged (marked at top)")

    limit = lipschitz_2_over_l.get("E_full_features")
    if limit is not None:
        for ax in axes:
            ax.axvline(limit, color=COLORS["orange"], linestyle="--", linewidth=1.2, label=f"GD stability 2/L = {limit:.4f}")

    axes[0].set_xlabel("Learning Rate (log scale)")
    axes[0].set_ylabel("Final Training Objective (°C² / 2)")
    axes[0].set_title("Final Training Objective vs Learning Rate (Group E)")
    axes[0].legend(loc="upper left", fontsize=8)

    axes[1].set_xlabel("Learning Rate (log scale)")
    axes[1].set_ylabel("Validation RMSE (°C)")
    axes[1].set_title("Validation RMSE vs Learning Rate (Group E)")
    axes[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    _save(fig, output_path)


def plot_learning_rate_divergence(
    lr_curves: list[dict[str, Any]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    palette = [COLORS["slate"], COLORS["blue"], COLORS["teal"], COLORS["orange"], COLORS["red"]]
    for idx, item in enumerate(lr_curves):
        hist = item["epoch_history"]
        epochs = [h["epoch"] for h in hist if h["objective"] is not None]
        objs = [h["objective"] for h in hist if h["objective"] is not None]
        suffix = f" [DIVERGED at epoch {item['epochs_completed']}]" if item["diverged"] else ""
        ax.semilogy(
            epochs,
            objs,
            marker="o" if item["diverged"] else None,
            markersize=4,
            linewidth=1.8,
            color=palette[idx % len(palette)],
            label=f"{item['label']} (lr={item['learning_rate']:g}){suffix}",
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Objective J(w, b) [log scale]")
    ax.set_title("Learning Rate Regimes: Slow, Stable, Oscillatory, and Divergent Trajectories")
    ax.legend(loc="upper right")
    _save(fig, output_path)


def plot_batch_size_comparison(batch_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = batch_df["batch_label"].tolist()
    x = np.arange(len(labels))

    axes[0].bar(
        x,
        batch_df["mean_val_rmse"],
        yerr=batch_df["std_val_rmse"].fillna(0.0),
        capsize=4,
        color=COLORS["blue"],
        alpha=0.88,
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Validation RMSE (°C, mean ± std)")
    axes[0].set_title("Validation RMSE Across Batch Sizes (Group D, Mini-Batch GD)")

    axes[1].bar(x, batch_df["mean_train_sec"], color=COLORS["teal"], alpha=0.88)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_ylabel("Wall-Clock Training Time (s)")
    axes[1].set_title("Training Duration Across Batch Sizes")
    fig.tight_layout()
    _save(fig, output_path)


def plot_gradient_norm_history(
    curves_e: list[dict[str, Any]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    for entry in curves_e:
        pts = [p for p in entry["epoch_history"] if p["grad_norm"] is not None]
        epochs = [p["epoch"] for p in pts]
        gnorms = [max(1e-12, p["grad_norm"]) for p in pts]
        color = OPTIMIZER_COLORS.get(entry["optimizer_label"], COLORS["slate"])
        ax.semilogy(epochs, gnorms, linewidth=1.8, color=color, label=entry["optimizer_label"])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Full-Batch Gradient L2 Norm ||∇J||₂ (log scale)")
    ax.set_title("Experiment E (140 Features): Gradient Norm Trajectory by Optimizer")
    ax.legend(loc="upper right")
    _save(fig, output_path)


def plot_scaled_vs_unscaled_convergence(
    scale_curves: list[dict[str, Any]],
    ols_obj: float,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    styles = [
        (COLORS["teal"], "-"),
        (COLORS["red"], "--"),
        (COLORS["orange"], "-."),
    ]
    for idx, item in enumerate(scale_curves):
        hist = item["epoch_history"]
        epochs = [h["epoch"] for h in hist if h["objective"] is not None]
        objs = [h["objective"] for h in hist if h["objective"] is not None]
        color, ls = styles[idx % len(styles)]
        suffix = " [DIVERGED]" if item["diverged"] else ""
        ax.semilogy(epochs, objs, color=color, linestyle=ls, linewidth=1.9, label=f"{item['label']}{suffix}")
    ax.axhline(ols_obj, color=COLORS["navy"], linestyle=":", linewidth=1.3, label=f"OLS Optimum ({ols_obj:.4f})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Objective J(w, b) [log scale]")
    ax.set_title("Group D (35 Features): Train-Only Standardized vs Unscaled Gradient Descent")
    ax.legend(loc="upper right")
    _save(fig, output_path)


def plot_analytical_vs_iterative_solution(
    comparison_df: pd.DataFrame,
    output_path: Path,
) -> None:
    groups = comparison_df["problem_key"].unique().tolist()
    optimizers = comparison_df["optimizer_label"].unique().tolist()
    x = np.arange(len(groups))
    width = 0.8 / max(1, len(optimizers))

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    for idx, opt in enumerate(optimizers):
        sub = comparison_df.loc[comparison_df["optimizer_label"] == opt].set_index("problem_key").reindex(groups)
        offset = (idx - (len(optimizers) - 1) / 2.0) * width
        color = OPTIMIZER_COLORS.get(opt, COLORS["slate"])
        axes[0].bar(x + offset, np.maximum(1e-12, sub["objective_gap"]), width, color=color, label=opt)
        axes[1].bar(x + offset, np.maximum(1e-12, sub["val_pred_rmse_diff_vs_ols"]), width, color=color, label=opt)

    for ax in axes:
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(groups, rotation=15, ha="right")
    axes[0].set_ylabel("|J_iter - J_OLS| (°C² / 2, log scale)")
    axes[0].set_title("Objective Gap vs Analytical OLS Optimum")
    axes[1].set_ylabel("RMS Prediction Diff vs Analytical OLS (°C, log scale)")
    axes[1].set_title("Validation Prediction Difference vs Analytical OLS")
    axes[1].legend(loc="upper left", ncol=2, fontsize=8)
    fig.tight_layout()
    _save(fig, output_path)


def _plot_reg_path(
    alphas: np.ndarray,
    coef_matrix: np.ndarray,
    feature_names: list[str],
    title: str,
    output_path: Path,
    top_k: int = 10,
) -> None:
    max_abs = np.max(np.abs(coef_matrix), axis=0)
    top_idx = np.argsort(max_abs)[::-1][:top_k]

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    for j in top_idx:
        ax.semilogx(alphas, coef_matrix[:, j], marker="o", markersize=3.5, linewidth=1.6, label=feature_names[j])
    ax.axhline(0.0, color=COLORS["navy"], linestyle="--", linewidth=0.9)
    ax.set_xlabel("Regularization Strength λ (log scale)")
    ax.set_ylabel("Standardized Weight w_j (°C / std)")
    ax.set_title(title)
    ax.legend(loc="upper right", ncol=2, fontsize=7.8)
    _save(fig, output_path)


def plot_regularization_validation_error(
    reg_df: pd.DataFrame,
    ols_refs: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    groups = ["D_historical_temperature", "E_full_features"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    for ax, grp in zip(axes, groups):
        sub = reg_df.loc[reg_df["feature_group"] == grp].sort_values("lambda")
        ridge = sub.loc[sub["model_type"] == "Ridge"]
        lasso = sub.loc[sub["model_type"] == "Lasso"]
        ax.semilogx(ridge["lambda"], ridge["val_rmse"], marker="o", linewidth=1.8, color=COLORS["blue"], label="Ridge Val RMSE")
        ax.semilogx(ridge["lambda"], ridge["train_rmse"], linestyle="--", linewidth=1.3, color=COLORS["blue"], alpha=0.65, label="Ridge Train RMSE")
        ax.semilogx(lasso["lambda"], lasso["val_rmse"], marker="s", linewidth=1.8, color=COLORS["teal"], label="Lasso Val RMSE")
        ax.semilogx(lasso["lambda"], lasso["train_rmse"], linestyle="--", linewidth=1.3, color=COLORS["teal"], alpha=0.65, label="Lasso Train RMSE")
        ax.axhline(ols_refs[grp]["val_rmse"], color=COLORS["orange"], linestyle=":", linewidth=1.4, label=f"Task 03 OLS Val ({ols_refs[grp]['val_rmse']:.4f})")
        ax.set_xlabel("Regularization Strength λ (log scale)")
        ax.set_ylabel("RMSE (°C)")
        ax.set_title(f"{grp}")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Ridge vs Lasso Regularization Curves (Train & Validation RMSE)", y=1.02, fontweight="bold")
    fig.tight_layout()
    _save(fig, output_path)


def plot_coefficient_norm_comparison(
    reg_df: pd.DataFrame,
    ols_refs: dict[str, dict[str, float]],
    output_path: Path,
) -> None:
    sub = reg_df.loc[reg_df["feature_group"] == "E_full_features"].sort_values("lambda")
    ridge = sub.loc[sub["model_type"] == "Ridge"]
    lasso = sub.loc[sub["model_type"] == "Lasso"]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    axes[0].loglog(ridge["lambda"], ridge["l2_norm"], marker="o", linewidth=1.8, color=COLORS["blue"], label="Ridge ||w||₂")
    axes[0].loglog(lasso["lambda"], np.maximum(1e-6, lasso["l2_norm"]), marker="s", linewidth=1.8, color=COLORS["teal"], label="Lasso ||w||₂")
    axes[0].axhline(ols_refs["E_full_features"]["l2_norm"], color=COLORS["orange"], linestyle="--", linewidth=1.3, label=f"OLS ||w||₂ ({ols_refs['E_full_features']['l2_norm']:.2f})")
    axes[0].set_xlabel("Regularization Strength λ (log scale)")
    axes[0].set_ylabel("Coefficient L2 Norm ||w||₂")
    axes[0].set_title("Group E: Coefficient L2 Norm Shrinkage")
    axes[0].legend(loc="lower left")

    axes[1].loglog(ridge["lambda"], ridge["l1_norm"], marker="o", linewidth=1.8, color=COLORS["blue"], label="Ridge ||w||₁")
    axes[1].loglog(lasso["lambda"], np.maximum(1e-6, lasso["l1_norm"]), marker="s", linewidth=1.8, color=COLORS["teal"], label="Lasso ||w||₁")
    axes[1].axhline(ols_refs["E_full_features"]["l1_norm"], color=COLORS["orange"], linestyle="--", linewidth=1.3, label=f"OLS ||w||₁ ({ols_refs['E_full_features']['l1_norm']:.2f})")
    axes[1].set_xlabel("Regularization Strength λ (log scale)")
    axes[1].set_ylabel("Coefficient L1 Norm ||w||₁")
    axes[1].set_title("Group E: Coefficient L1 Norm Shrinkage")
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    _save(fig, output_path)


def plot_lasso_feature_sparsity(reg_df: pd.DataFrame, output_path: Path) -> None:
    lasso = reg_df.loc[reg_df["model_type"] == "Lasso"].sort_values("lambda")
    fig, ax1 = plt.subplots(figsize=(10.5, 5.0))
    for grp, color in (("D_historical_temperature", COLORS["blue"]), ("E_full_features", COLORS["teal"])):
        sub = lasso.loc[lasso["feature_group"] == grp]
        ax1.semilogx(sub["lambda"], sub["n_nonzero"], marker="o", linewidth=1.8, color=color, label=f"{grp}: Non-Zero Features")
    ax1.set_xlabel("Lasso Regularization Strength λ (log scale)")
    ax1.set_ylabel("Non-Zero Coefficient Count")
    ax1.set_title("Lasso Sparsity vs Regularization Strength")

    ax2 = ax1.twinx()
    sub_e = lasso.loc[lasso["feature_group"] == "E_full_features"]
    ax2.semilogx(sub_e["lambda"], sub_e["val_rmse"], marker="^", linestyle="--", linewidth=1.5, color=COLORS["orange"], label="Group E Val RMSE (°C)")
    ax2.set_ylabel("Validation RMSE (°C)")
    ax2.grid(False)

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="center left")
    _save(fig, output_path)


def plot_task04_leaderboard(leaderboard_df: pd.DataFrame, output_path: Path) -> None:
    subset = leaderboard_df.loc[leaderboard_df["status"] != "diverged"].sort_values("rmse", ascending=True)
    labels = [f"{r['model_label']}" for _, r in subset.iterrows()]
    values = subset["rmse"].to_numpy(dtype=float)
    colors = [
        COLORS["teal"]
        if i == 0
        else (COLORS["orange"] if r["source_task"] == "Task 03" else COLORS["blue"])
        for i, (_, r) in enumerate(subset.iterrows())
    ]
    fig, ax = plt.subplots(figsize=(10.8, 5.6))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=colors, height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Validation RMSE (°C)")
    ax.set_title("Task 03 & Task 04 Validation RMSE Leaderboard (2023-2024)")
    x_max = float(np.max(values)) * 1.15
    ax.set_xlim(0, x_max)
    for bar, val in zip(bars, values):
        ax.text(val + x_max * 0.01, bar.get_y() + bar.get_height() / 2.0, f"{val:.4f} °C", va="center", fontsize=8.5, color=COLORS["navy"])
    _save(fig, output_path)


def generate_optimization_figures(
    *,
    figures_dir: Path,
    curves_by_group: dict[str, list[dict[str, Any]]],
    ols_objectives: dict[str, float],
    lr_df: pd.DataFrame,
    lipschitz_2_over_l: dict[str, float],
    lr_divergence_curves: list[dict[str, Any]],
    batch_df: pd.DataFrame,
    scale_curves: list[dict[str, Any]],
    ols_obj_d: float,
    comparison_df: pd.DataFrame,
    reg_df: pd.DataFrame,
    ols_refs: dict[str, dict[str, float]],
    ridge_path_data: dict[str, Any],
    lasso_path_data: dict[str, Any],
    leaderboard_df: pd.DataFrame,
) -> list[str]:
    """Generate all 15 Task 04 figures and return their filenames."""
    _apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    plot_optimizer_convergence_by_epoch(
        curves_by_group, ols_objectives, figures_dir / "01_optimizer_convergence_by_epoch.png"
    )
    plot_optimizer_convergence_by_updates(
        curves_by_group["E_full_features"],
        ols_objectives["E_full_features"],
        figures_dir / "02_optimizer_convergence_by_updates.png",
    )
    plot_optimizer_convergence_by_time(
        curves_by_group["E_full_features"],
        ols_objectives["E_full_features"],
        figures_dir / "03_optimizer_convergence_by_time.png",
    )
    plot_learning_rate_comparison(
        lr_df, lipschitz_2_over_l, figures_dir / "04_learning_rate_comparison.png"
    )
    plot_learning_rate_divergence(
        lr_divergence_curves, figures_dir / "05_learning_rate_divergence.png"
    )
    plot_batch_size_comparison(
        batch_df, figures_dir / "06_batch_size_comparison.png"
    )
    plot_gradient_norm_history(
        curves_by_group["E_full_features"], figures_dir / "07_gradient_norm_history.png"
    )
    plot_scaled_vs_unscaled_convergence(
        scale_curves, ols_obj_d, figures_dir / "08_scaled_vs_unscaled_convergence.png"
    )
    plot_analytical_vs_iterative_solution(
        comparison_df, figures_dir / "09_analytical_vs_iterative_solution.png"
    )
    _plot_reg_path(
        ridge_path_data["alphas"],
        ridge_path_data["coef_matrix"],
        ridge_path_data["feature_names"],
        "Group E (140 Features): Top-10 Ridge Coefficient Regularization Path",
        figures_dir / "10_ridge_regularization_path.png",
    )
    _plot_reg_path(
        lasso_path_data["alphas"],
        lasso_path_data["coef_matrix"],
        lasso_path_data["feature_names"],
        "Group E (140 Features): Top-10 Lasso Coefficient Regularization Path",
        figures_dir / "11_lasso_regularization_path.png",
    )
    plot_regularization_validation_error(
        reg_df, ols_refs, figures_dir / "12_regularization_validation_error.png"
    )
    plot_coefficient_norm_comparison(
        reg_df, ols_refs, figures_dir / "13_coefficient_norm_comparison.png"
    )
    plot_lasso_feature_sparsity(
        reg_df, figures_dir / "14_lasso_feature_sparsity.png"
    )
    plot_task04_leaderboard(
        leaderboard_df, figures_dir / "15_task04_model_leaderboard.png"
    )
    return list(TASK04_FIGURE_FILES)
