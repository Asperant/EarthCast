"""Reproducible Matplotlib visualizations for EarthCast Task 09 neural networks and MLPs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

COLORS = {
    "navy": "#1B365D",
    "teal": "#008080",
    "orange": "#D95F02",
    "blue": "#2B6CB0",
    "green": "#2E7D32",
    "red": "#C62828",
    "purple": "#6A1B9A",
    "slate": "#4A5568",
    "light": "#EDF2F7",
}

TASK09_FIGURE_FILES: tuple[str, ...] = (
    "01_mlp_architecture.png",
    "02_xor_decision_boundary.png",
    "03_nonlinear_function_approximation.png",
    "04_weight_initialization_comparison.png",
    "05_activation_distributions.png",
    "06_layer_gradient_norms.png",
    "07_manual_vs_autodiff_backpropagation.png",
    "08_pytorch_training_equivalence.png",
    "09_temperature_training_curves.png",
    "10_precipitation_training_curves.png",
    "11_architecture_comparison.png",
    "12_temperature_model_leaderboard.png",
    "13_temperature_actual_vs_predicted.png",
    "14_temperature_forecast_timeseries.png",
    "15_precipitation_model_leaderboard.png",
    "16_precipitation_pr_curves.png",
    "17_precipitation_roc_curves.png",
    "18_precipitation_confusion_matrices.png",
    "19_probability_calibration.png",
    "20_multitask_architecture.png",
    "21_multitask_learning_comparison.png",
    "22_weather_regime_errors.png",
    "23_summer_rain_detection.png",
    "24_parameter_count_vs_performance.png",
    "25_custom_vs_pytorch_runtime.png",
    "26_seed_stability.png",
)


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    facecolor: str,
    edgecolor: str = COLORS["navy"],
    fontsize: float = 8.5,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.6,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0,
        y + h / 2.0,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#1A202C",
        fontweight="medium",
    )


def generate_task09_figures(
    *,
    figures_dir: Path,
    arch_diagram_spec: dict[str, Any],
    xor_data: dict[str, Any],
    nonlinear_data: dict[str, Any],
    init_rows: list[dict[str, Any]],
    activation_diag: dict[str, Any],
    layer_grad_norms: dict[str, dict[str, float]],
    backprop_rows: list[dict[str, Any]],
    pytorch_traj: dict[str, Any],
    reg_history: dict[str, Any],
    cls_history: dict[str, Any],
    search_df: pd.DataFrame,
    reg_leaderboard_df: pd.DataFrame,
    cls_leaderboard_df: pd.DataFrame,
    reg_eval_y: np.ndarray,
    reg_eval_pred: np.ndarray,
    reg_eval_origins: list[str],
    pr_curves: dict[str, dict[str, Any]],
    roc_curves: dict[str, dict[str, Any]],
    cls_confusion_data: dict[str, np.ndarray],
    calibration_curves: dict[str, dict[str, Any]],
    multitask_df: pd.DataFrame,
    regime_error_rows: list[dict[str, Any]],
    summer_rain_rows: list[dict[str, Any]],
    runtime_df: pd.DataFrame,
    seed_df: pd.DataFrame,
) -> list[Path]:
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    def _p(name: str) -> Path:
        p = figures_dir / name
        generated.append(p)
        return p

    # 01 MLP Architecture Diagram
    fig, ax = plt.subplots(figsize=(11.2, 4.2))
    dims = arch_diagram_spec.get("example_dims", [140, 128, 64, 32, 1])
    total_p = arch_diagram_spec.get("example_param_count", 28417)
    n_nodes = len(dims)
    xs = np.linspace(0.06, 0.84, n_nodes)
    for i, (xp, d) in enumerate(zip(xs, dims)):
        role = "Input\nFeatures" if i == 0 else ("Output\nHead" if i == n_nodes - 1 else f"Hidden {i}\n+ ReLU")
        col = "#DCEEFB" if i == 0 else ("#FDEBD0" if i == n_nodes - 1 else "#D4EFDF")
        _draw_box(ax, xp, 0.30, 0.11, 0.40, f"{role}\n({d})", facecolor=col, fontsize=8.8)
        if i < n_nodes - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.01, 0.50),
                xytext=(xp + 0.12, 0.50),
                arrowprops=dict(arrowstyle="->", color=COLORS["slate"], lw=1.6),
            )
            p_step = dims[i] * dims[i + 1] + dims[i + 1]
            ax.text((xp + 0.11 + xs[i + 1]) / 2.0, 0.55, f"W{i+1}: {dims[i]}x{dims[i+1]}\n+{dims[i+1]} ({p_step:,})", ha="center", va="bottom", fontsize=7.5, color=COLORS["slate"])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(f"01. Custom EarthCast MLP Architecture ({' -> '.join(map(str, dims))}, Total Params = {total_p:,})", fontsize=11)
    _save(fig, _p("01_mlp_architecture.png"))

    # 02 XOR Decision Boundary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.4))
    gx, gy = np.asarray(xor_data["grid_x"]), np.asarray(xor_data["grid_y"])
    z_lin = np.asarray(xor_data["linear_probs"])
    z_mlp = np.asarray(xor_data["mlp_probs"])
    pts = np.asarray(xor_data["points"])
    lbls = np.asarray(xor_data["labels"])
    for ax, zz, ttl, acc in (
        (ax1, z_lin, "Linear Logistic Classifier (No Hidden Layer)", xor_data["linear_acc"]),
        (ax2, z_mlp, "2-Layer MLP (8 Tanh Hidden Units)", xor_data["mlp_acc"]),
    ):
        cs = ax.contourf(gx, gy, zz, levels=np.linspace(0, 1, 21), cmap="RdYlBu_r", alpha=0.8)
        ax.contour(gx, gy, zz, levels=[0.5], colors=["#111111"], linewidths=1.5, linestyles="--")
        for c_val, mk, col in ((0, "o", COLORS["navy"]), (1, "^", COLORS["red"])):
            m = lbls == c_val
            ax.scatter(pts[m, 0], pts[m, 1], marker=mk, s=90, color=col, edgecolor="white", linewidth=1.2, label=f"Class {c_val}")
        ax.set_title(f"{ttl}\nXOR Acc = {acc:.2%}", fontsize=9.5)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.legend(fontsize=8.0, loc="upper right")
        fig.colorbar(cs, ax=ax, shrink=0.85)
    _save(fig, _p("02_xor_decision_boundary.png"))

    # 03 Nonlinear Function Approximation
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    x_grid = np.asarray(nonlinear_data["x"])
    ax.plot(x_grid, nonlinear_data["y_true"], color="#111111", linewidth=2.4, label="True: sin(x) + 0.25 x^2")
    ax.plot(x_grid, nonlinear_data["y_linear"], linestyle="--", color=COLORS["red"], linewidth=1.8, label=f"Linear (RMSE={nonlinear_data['rmse_linear']:.4f})")
    ax.plot(x_grid, nonlinear_data["y_shallow"], linestyle="-.", color=COLORS["teal"], linewidth=1.9, label=f"Shallow MLP (16) (RMSE={nonlinear_data['rmse_shallow']:.4f})")
    ax.plot(x_grid, nonlinear_data["y_deep"], color=COLORS["blue"], linewidth=2.0, label=f"Deeper MLP (32,16) (RMSE={nonlinear_data['rmse_deep']:.4f})")
    ax.set_xlabel("Input x")
    ax.set_ylabel("Target y")
    ax.set_title("Synthetic Nonlinear Regression Approximation (Eval Grid)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    _save(fig, _p("03_nonlinear_function_approximation.png"))

    # 04 Weight Initialization Comparison
    init_df = pd.DataFrame(init_rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    for act, sub in init_df.groupby("activation"):
        x_i = np.arange(len(sub))
        if act == "relu":
            ax1.bar(x_i, np.maximum(1e-12, sub["first_layer_grad_norm"]), color=COLORS["navy"])
            ax1.set_xticks(x_i, sub["init_method"], rotation=22, ha="right", fontsize=8.2)
            ax1.set_yscale("log")
            ax1.set_ylabel("Initial Layer-1 Grad Norm (Log)")
            ax1.set_title("ReLU Depth-4 Initial Gradient Norm by Init")
            ax1.grid(axis="y", alpha=0.25)
        else:
            ax2.bar(x_i, np.maximum(1e-12, sub["first_layer_grad_norm"]), color=COLORS["teal"])
            ax2.set_xticks(x_i, sub["init_method"], rotation=22, ha="right", fontsize=8.2)
            ax2.set_yscale("log")
            ax2.set_ylabel("Initial Layer-1 Grad Norm (Log)")
            ax2.set_title(f"{act.capitalize()} Depth-4 Initial Gradient Norm by Init")
            ax2.grid(axis="y", alpha=0.25)
    _save(fig, _p("04_weight_initialization_comparison.png"))

    # 05 Activation Distributions
    layers_diag = [l for l in activation_diag.get("layers", []) if l["layer_type"] != "Linear"]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    if layers_diag:
        labels_d = [f"L{l['layer_index']} ({l['layer_type']})" for l in layers_diag]
        x_d = np.arange(len(layers_diag))
        means = [l["mean"] for l in layers_diag]
        stds = [l["std"] for l in layers_diag]
        zero_frac = [
            l.get("zero_activation_fraction")
            if l.get("zero_activation_fraction") is not None
            else (l.get("saturated_fraction") or 0.0)
            for l in layers_diag
        ]
        inact_frac = [l.get("inactive_neuron_fraction") for l in layers_diag]
        ax.bar(x_d - 0.18, means, width=0.35, color=COLORS["blue"], label="Mean Activation")
        ax.bar(x_d + 0.18, stds, width=0.35, color=COLORS["teal"], label="Activation Std")
        ax2_twin = ax.twinx()
        ax2_twin.plot(x_d, zero_frac, marker="o", color=COLORS["orange"], linewidth=2.0, label="Zero Activation / Saturated Frac")
        if any(v is not None for v in inact_frac):
            clean_inact = [0.0 if v is None else float(v) for v in inact_frac]
            ax2_twin.plot(x_d, clean_inact, marker="s", linestyle="--", color=COLORS["red"], linewidth=1.8, label="Sample-Inactive Neuron Frac")
        ax2_twin.set_ylabel("Zero / Inactive / Saturated Frac", color=COLORS["orange"])
        top_twin = max(zero_frac + [0.0 if v is None else float(v) for v in inact_frac])
        ax2_twin.set_ylim(0, max(0.5, top_twin * 1.35))
        y_hi = max(max(means), max(stds))
        y_lo = min(0.0, min(means))
        span = max(1e-6, y_hi - y_lo)
        ax.set_ylim(y_lo - 0.03 * span, y_hi + 0.30 * span)
        ax.set_xticks(x_d, labels_d, fontsize=8.8)
        ax.set_ylabel("Activation Mean / Std")
        ax.set_title("Hidden Layer Activation Statistics (Selected Temp MLP, Dev 2023)")
        ax.legend(loc="upper left", fontsize=8.2)
        ax2_twin.legend(loc="upper right", fontsize=8.2)
        ax.grid(axis="y", alpha=0.25)
    _save(fig, _p("05_activation_distributions.png"))

    # 06 Layer Gradient Norms
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    for model_lbl, gmap in layer_grad_norms.items():
        names_g = [k for k in gmap.keys() if k.endswith(".weight")]
        vals_g = [max(1e-12, gmap[k]) for k in names_g]
        if names_g:
            ax.plot(np.arange(len(names_g)), vals_g, marker="o", linewidth=2.0, label=model_lbl)
            ax.set_xticks(np.arange(len(names_g)), names_g, rotation=18, ha="right", fontsize=8.2)
    ax.set_yscale("log")
    ax.set_ylabel("Weight Gradient L2 Norm (Log Scale)")
    ax.set_title("Per-Layer Weight Gradient Norms at Initial Training Batch")
    ax.legend(fontsize=8.5)
    ax.grid(True, which="both", alpha=0.25)
    _save(fig, _p("06_layer_gradient_norms.png"))

    # 07 Manual vs Autodiff Backpropagation
    bp_df = pd.DataFrame(backprop_rows)
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    x_bp = np.arange(len(bp_df))
    ax.barh(x_bp - 0.17, np.maximum(1e-16, bp_df["autodiff_vs_manual_abs"]), height=0.34, color=COLORS["navy"], label="|Autodiff - Manual Backprop|")
    ax.barh(x_bp + 0.17, np.maximum(1e-16, bp_df["autodiff_vs_pytorch_abs"]), height=0.34, color=COLORS["orange"], label="|Autodiff - PyTorch float64|")
    ax.axvline(1e-12, color=COLORS["red"], linestyle="--", linewidth=1.1, label="Tolerance 1e-12")
    ax.set_xscale("log")
    ax.set_yticks(x_bp, bp_df["param_label"], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel("Max Absolute Gradient Difference (Log Scale)")
    ax.set_title("Backpropagation Parity: Manual Chain Rule vs Autodiff vs PyTorch")
    ax.legend(fontsize=8.2)
    ax.grid(axis="x", alpha=0.25)
    _save(fig, _p("07_manual_vs_autodiff_backpropagation.png"))

    # 08 PyTorch Training Equivalence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    ep_pt = pytorch_traj["step"]
    ax1.plot(ep_pt, pytorch_traj["autodiff_loss"], marker="o", color=COLORS["navy"], linewidth=2.2, label="Custom MLP (float64)")
    ax1.plot(ep_pt, pytorch_traj["pytorch_loss"], marker="x", linestyle="--", color=COLORS["orange"], linewidth=2.0, label="PyTorch MLP (float64)")
    ax1.set_xlabel("Optimization Step")
    ax1.set_ylabel("Training Half-MSE Loss")
    ax1.set_title("Controlled Trajectory Parity (Identical Init & Adam)")
    ax1.legend(fontsize=8.5)
    ax1.grid(alpha=0.25)
    ax2.semilogy(ep_pt, np.maximum(1e-16, pytorch_traj["param_max_abs_diff"]), marker="s", color=COLORS["teal"], linewidth=2.0, label="Max |W_AD - W_PyTorch|")
    ax2.set_xlabel("Optimization Step")
    ax2.set_ylabel("Max Absolute Weight Diff (Log)")
    ax2.set_title("Step-by-Step Parameter Parity")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, which="both", alpha=0.25)
    _save(fig, _p("08_pytorch_training_equivalence.png"))

    # 09 Temperature Training Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    ep_r = reg_history["epoch"]
    ax1.plot(ep_r, reg_history["train_loss"], marker="o", markersize=4, color=COLORS["navy"], label="Train Loss (Scaled Half-MSE)")
    if any(v is not None for v in reg_history["dev_loss"]):
        ax1.plot(ep_r, reg_history["dev_loss"], marker="s", markersize=4, color=COLORS["orange"], label="2023 Dev Loss (Scaled Half-MSE)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Scaled Half-MSE Loss")
    ax1.set_title("Selected Temp MLP Loss Trajectory")
    ax1.legend(fontsize=8.2)
    ax1.grid(alpha=0.25)
    if any(v is not None for v in reg_history["dev_metric"]):
        ax2.plot(ep_r, reg_history["dev_metric"], marker="o", markersize=4, color=COLORS["teal"], label="2023 Dev RMSE (deg C)")
        best_e = reg_history.get("best_epoch", ep_r[-1])
        ax2.axvline(best_e, color=COLORS["red"], linestyle="--", label=f"Best Epoch = {best_e}")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("2023 Dev RMSE (deg C)")
    ax2.set_title("Early Stopping Monitoring (2023 Dev RMSE)")
    ax2.legend(fontsize=8.2)
    ax2.grid(alpha=0.25)
    _save(fig, _p("09_temperature_training_curves.png"))

    # 10 Precipitation Training Curves
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    ep_c = cls_history["epoch"]
    ax1.plot(ep_c, cls_history["train_loss"], marker="o", markersize=4, color=COLORS["navy"], label="Train BCE Loss")
    if any(v is not None for v in cls_history["dev_loss"]):
        ax1.plot(ep_c, cls_history["dev_loss"], marker="s", markersize=4, color=COLORS["orange"], label="2023 Dev BCE Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Binary Cross-Entropy Loss")
    ax1.set_title("Selected Rain MLP Loss Trajectory")
    ax1.legend(fontsize=8.2)
    ax1.grid(alpha=0.25)
    if any(v is not None for v in cls_history["dev_metric"]):
        ax2.plot(ep_c, cls_history["dev_metric"], marker="o", markersize=4, color=COLORS["green"], label="2023 Dev Average Precision")
        best_ec = cls_history.get("best_epoch", ep_c[-1])
        ax2.axvline(best_ec, color=COLORS["red"], linestyle="--", label=f"Best Epoch = {best_ec}")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("2023 Dev Average Precision")
    ax2.set_title("Early Stopping Monitoring (2023 Dev AP)")
    ax2.legend(fontsize=8.2)
    ax2.grid(alpha=0.25)
    _save(fig, _p("10_precipitation_training_curves.png"))

    # 11 Architecture Comparison (2023 Dev Selection)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    reg_s = search_df[(search_df["task"] == "regression") & (search_df["converged"] == True)].sort_values("dev_2023_primary")
    cls_s = search_df[(search_df["task"] == "classification") & (search_df["converged"] == True)].sort_values("dev_2023_primary", ascending=False)
    if not reg_s.empty:
        yr = np.arange(len(reg_s))
        ax1.barh(yr, reg_s["dev_2023_primary"], color=COLORS["blue"])
        ax1.set_yticks(yr, reg_s["config_id"], fontsize=8.0)
        ax1.invert_yaxis()
        ax1.set_xlabel("2023 Dev RMSE (deg C)")
        ax1.set_title("Temp Candidates (2023 Dev Selection)")
        ax1.grid(axis="x", alpha=0.25)
    if not cls_s.empty:
        yc = np.arange(len(cls_s))
        ax2.barh(yc, cls_s["dev_2023_primary"], color=COLORS["teal"])
        ax2.set_yticks(yc, cls_s["config_id"], fontsize=8.0)
        ax2.invert_yaxis()
        ax2.set_xlabel("2023 Dev Average Precision")
        ax2.set_title("Rain Candidates (2023 Dev Selection)")
        ax2.grid(axis="x", alpha=0.25)
    _save(fig, _p("11_architecture_comparison.png"))

    # 12 Temperature Model Leaderboard (2024 Eval)
    reg_lb = reg_leaderboard_df.sort_values("eval_2024_rmse")
    fig, ax = plt.subplots(figsize=(10.2, max(4.5, 0.42 * len(reg_lb) + 1.2)))
    y_l = np.arange(len(reg_lb))
    cols_r = [COLORS["orange"] if "MLP" in str(m) or "MultiTask" in str(m) else COLORS["navy"] for m in reg_lb["model_label"]]
    ax.barh(y_l, reg_lb["eval_2024_rmse"], color=cols_r)
    for idx_b, val_b in enumerate(reg_lb["eval_2024_rmse"]):
        ax.text(val_b + 0.02, idx_b, f"{val_b:.4f}", va="center", fontsize=8.0)
    ax.set_yticks(y_l, reg_lb["model_label"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("2024 Internal Comparison RMSE (deg C)")
    ax.set_title("24h Temperature Forecast Leaderboard (Frozen 2024 Comparison)")
    ax.grid(axis="x", alpha=0.25)
    _save(fig, _p("12_temperature_model_leaderboard.png"))

    # 13 Temperature Actual vs Predicted (2024 Eval)
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    step_s = max(1, len(reg_eval_y) // 2500)
    ax.scatter(reg_eval_y[::step_s], reg_eval_pred[::step_s], s=8, alpha=0.35, color=COLORS["blue"])
    lo = float(min(np.min(reg_eval_y), np.min(reg_eval_pred)))
    hi = float(max(np.max(reg_eval_y), np.max(reg_eval_pred)))
    ax.plot([lo, hi], [lo, hi], color=COLORS["red"], linestyle="--", linewidth=1.6, label="Ideal y = y_hat")
    ax.set_xlabel("Observed 24h Temperature (deg C)")
    ax.set_ylabel("Predicted 24h Temperature (deg C)")
    ax.set_title("Selected Temperature MLP: Actual vs Predicted (2024 Eval)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    _save(fig, _p("13_temperature_actual_vs_predicted.png"))

    # 14 Temperature Forecast Timeseries (14-day window in 2024)
    fig, ax = plt.subplots(figsize=(11.2, 4.5))
    win = min(336, len(reg_eval_y))
    x_ts = np.arange(win)
    ax.plot(x_ts, reg_eval_y[:win], color=COLORS["navy"], linewidth=1.7, label="Observed 24h Temp")
    ax.plot(x_ts, reg_eval_pred[:win], color=COLORS["orange"], linestyle="--", linewidth=1.5, label="Selected MLP Pred")
    ax.set_xlabel(f"Hourly Forecast Origin Index (Window Start: {reg_eval_origins[0] if reg_eval_origins else 'eval'})")
    ax.set_ylabel("Temperature (deg C)")
    ax.set_title("24h Temperature Forecast Window (2024 Eval Slice)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    _save(fig, _p("14_temperature_forecast_timeseries.png"))

    # 15 Precipitation Model Leaderboard (2024 Eval)
    cls_lb = cls_leaderboard_df.sort_values("eval_2024_pr_auc", ascending=False)
    fig, ax = plt.subplots(figsize=(10.2, max(4.5, 0.42 * len(cls_lb) + 1.2)))
    y_c = np.arange(len(cls_lb))
    cols_c = [COLORS["teal"] if "MLP" in str(m) or "MultiTask" in str(m) else COLORS["navy"] for m in cls_lb["model_label"]]
    ax.barh(y_c, cls_lb["eval_2024_pr_auc"], color=cols_c)
    for idx_b, val_b in enumerate(cls_lb["eval_2024_pr_auc"]):
        ax.text(val_b + 0.008, idx_b, f"{val_b:.4f}", va="center", fontsize=8.0)
    ax.set_xlim(0, 1.0)
    ax.set_yticks(y_c, cls_lb["model_label"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("2024 Internal Comparison Average Precision (PR-AUC)")
    ax.set_title("24h Rain Event Leaderboard (Frozen 2024 Comparison)")
    ax.grid(axis="x", alpha=0.25)
    _save(fig, _p("15_precipitation_model_leaderboard.png"))

    # 16 Precision-Recall Curves (2024 Eval)
    fig, ax = plt.subplots(figsize=(7.6, 5.6))
    for name, curve in pr_curves.items():
        ax.plot(curve["recall"], curve["precision"], linewidth=2.0, label=f"{name} (AP={curve['ap']:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves (2024 Eval)")
    ax.legend(fontsize=8.2)
    ax.grid(alpha=0.25)
    _save(fig, _p("16_precipitation_pr_curves.png"))

    # 17 ROC Curves (2024 Eval)
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    for name, curve in roc_curves.items():
        ax.plot(curve["fpr"], curve["tpr"], linewidth=2.0, label=f"{name} (AUC={curve['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["slate"], linewidth=1.2)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (2024 Eval)")
    ax.legend(fontsize=8.2)
    ax.grid(alpha=0.25)
    _save(fig, _p("17_precipitation_roc_curves.png"))

    # 18 Confusion Matrices (Default 0.5 vs Frozen 2023 Tuned Threshold)
    fig, axes = plt.subplots(1, len(cls_confusion_data), figsize=(5.2 * max(1, len(cls_confusion_data)), 4.4))
    if len(cls_confusion_data) == 1:
        axes = [axes]
    for ax, (title_cm, cm) in zip(axes, cls_confusion_data.items()):
        im = ax.imshow(cm, cmap="Blues")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, f"{int(cm[r, c]):,}", ha="center", va="center", color="white" if cm[r, c] > cm.max() / 2 else "#111111", fontsize=11)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.set_title(title_cm, fontsize=9.5)
        fig.colorbar(im, ax=ax, shrink=0.8)
    _save(fig, _p("18_precipitation_confusion_matrices.png"))

    # 19 Probability Calibration (2024 Eval)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["slate"], label="Perfect Calibration")
    for name, cal in calibration_curves.items():
        ax.plot(cal["mean_predicted"], cal["fraction_positives"], marker="o", linewidth=1.9, label=f"{name} (ECE={cal['ece']:.4f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Frequency")
    ax.set_title("Rain Probability Reliability Diagram (2024 Eval)")
    ax.legend(fontsize=8.2)
    ax.grid(alpha=0.25)
    _save(fig, _p("19_probability_calibration.png"))

    # 20 Multi-Task Architecture Diagram
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    _draw_box(ax, 0.05, 0.36, 0.16, 0.28, "Input Features\n(140F Std)", "#DCEEFB")
    _draw_box(ax, 0.29, 0.32, 0.24, 0.36, "Shared Trunk\nLinear + ReLU Stack\n(Shared Params)", "#D4EFDF")
    _draw_box(ax, 0.65, 0.58, 0.26, 0.24, "Temperature Head\nLinear(h, 1)\nHalf-MSE Loss", "#FDEBD0")
    _draw_box(ax, 0.65, 0.16, 0.26, 0.24, "Precipitation Head\nLinear(h, 1)\nBCE-with-Logits", "#E8DAEF")
    ax.annotate("", xy=(0.28, 0.50), xytext=(0.22, 0.50), arrowprops=dict(arrowstyle="->", lw=1.8, color=COLORS["slate"]))
    ax.annotate("", xy=(0.64, 0.70), xytext=(0.54, 0.56), arrowprops=dict(arrowstyle="->", lw=1.8, color=COLORS["slate"]))
    ax.annotate("", xy=(0.64, 0.28), xytext=(0.54, 0.44), arrowprops=dict(arrowstyle="->", lw=1.8, color=COLORS["slate"]))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("20. Shared-Trunk Multi-Task Neural Weather Architecture", fontsize=11)
    _save(fig, _p("20_multitask_architecture.png"))

    # 21 Multi-Task Learning Comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    x_mt = np.arange(len(multitask_df))
    ax1.bar(x_mt, multitask_df["eval_2024_temp_rmse"], color=[COLORS["navy"] if "Single" in str(m) else COLORS["orange"] for m in multitask_df["model_label"]])
    ax1.set_xticks(x_mt, multitask_df["model_label"], rotation=18, ha="right", fontsize=8.0)
    ax1.set_ylabel("2024 Temp RMSE (deg C)")
    ax1.set_title("Temperature: Single-Task vs Multi-Task")
    ax1.grid(axis="y", alpha=0.25)
    ax2.bar(x_mt, multitask_df["eval_2024_rain_ap"], color=[COLORS["teal"] if "Single" in str(m) else COLORS["purple"] for m in multitask_df["model_label"]])
    ax2.set_xticks(x_mt, multitask_df["model_label"], rotation=18, ha="right", fontsize=8.0)
    ax2.set_ylabel("2024 Rain Average Precision")
    ax2.set_title("Precipitation: Single-Task vs Multi-Task")
    ax2.grid(axis="y", alpha=0.25)
    _save(fig, _p("21_multitask_learning_comparison.png"))

    # 22 Weather Regime Errors (2024 Eval)
    reg_err_df = pd.DataFrame(regime_error_rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    if not reg_err_df.empty:
        x_rg = np.arange(len(reg_err_df))
        ax1.bar(x_rg, reg_err_df["temp_rmse"], color=COLORS["blue"])
        ax1.set_xticks(x_rg, reg_err_df["regime_label"], rotation=15, ha="right", fontsize=8.2)
        ax1.set_ylabel("2024 Temp RMSE (deg C)")
        ax1.set_title("Selected Temp MLP RMSE by Weather Regime")
        ax1.grid(axis="y", alpha=0.25)
        ax2.bar(x_rg, reg_err_df["rain_ap"], color=COLORS["teal"])
        ax2.set_xticks(x_rg, reg_err_df["regime_label"], rotation=15, ha="right", fontsize=8.2)
        ax2.set_ylabel("2024 Rain Average Precision")
        ax2.set_title("Selected Rain MLP AP by Weather Regime")
        ax2.grid(axis="y", alpha=0.25)
    _save(fig, _p("22_weather_regime_errors.png"))

    # 23 Summer Rain Detection (All-Year R2, JJA, R2 ∩ JJA)
    sr_df = pd.DataFrame(summer_rain_rows)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    if not sr_df.empty:
        x_sr = np.arange(len(sr_df))
        ax1.bar(x_sr, sr_df["ap"], color=COLORS["teal"])
        ax1.set_xticks(x_sr, sr_df["scope_label"], rotation=14, ha="right", fontsize=8.2)
        ax1.set_ylabel("Average Precision (2024)")
        ax1.set_title("Summer & Dry-Regime Rain Detection AP")
        ax1.grid(axis="y", alpha=0.25)
        ax2.bar(x_sr, sr_df["fnr"], color=COLORS["red"])
        ax2.set_xticks(x_sr, sr_df["scope_label"], rotation=14, ha="right", fontsize=8.2)
        ax2.set_ylabel("False Negative Rate (Tuned Thr)")
        ax2.set_title("Summer & Dry-Regime FNR (2024)")
        ax2.grid(axis="y", alpha=0.25)
    _save(fig, _p("23_summer_rain_detection.png"))

    # 24 Parameter Count vs Performance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.5))
    if not reg_s.empty:
        ax1.scatter(reg_s["param_count"], reg_s["dev_2023_primary"], s=65, color=COLORS["navy"])
        for _, r in reg_s.iterrows():
            ax1.annotate(r["config_id"], (r["param_count"], r["dev_2023_primary"]), fontsize=7.0, xytext=(4, 2), textcoords="offset points")
        ax1.set_xscale("log")
        ax1.set_xlabel("Parameter Count (Log)")
        ax1.set_ylabel("2023 Dev RMSE (deg C)")
        ax1.set_title("Temp Capacity vs 2023 Dev RMSE")
        ax1.grid(True, which="both", alpha=0.25)
    if not cls_s.empty:
        ax2.scatter(cls_s["param_count"], cls_s["dev_2023_primary"], s=65, color=COLORS["teal"])
        for _, r in cls_s.iterrows():
            ax2.annotate(r["config_id"], (r["param_count"], r["dev_2023_primary"]), fontsize=7.0, xytext=(4, 2), textcoords="offset points")
        ax2.set_xscale("log")
        ax2.set_xlabel("Parameter Count (Log)")
        ax2.set_ylabel("2023 Dev AP")
        ax2.set_title("Rain Capacity vs 2023 Dev AP")
        ax2.grid(True, which="both", alpha=0.25)
    _save(fig, _p("24_parameter_count_vs_performance.png"))

    # 25 Custom vs PyTorch Runtime
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.6))
    if not runtime_df.empty:
        x_rt = np.arange(len(runtime_df))
        ax1.bar(x_rt, runtime_df["fit_duration_sec"], color=COLORS["navy"])
        ax1.set_xticks(x_rt, runtime_df["label"], rotation=18, ha="right", fontsize=8.0)
        ax1.set_ylabel("Training Time (s)")
        ax1.set_title("Practical Training Runtime (Selected Architectures)")
        ax1.grid(axis="y", alpha=0.25)
        ax2.bar(x_rt, runtime_df["infer_duration_sec"] * 1000.0, color=COLORS["orange"])
        ax2.set_xticks(x_rt, runtime_df["label"], rotation=18, ha="right", fontsize=8.0)
        ax2.set_ylabel("Inference Time (ms)")
        ax2.set_title("Evaluation Inference Latency")
        ax2.grid(axis="y", alpha=0.25)
    _save(fig, _p("25_custom_vs_pytorch_runtime.png"))

    # 26 Seed Stability
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.5))
    reg_sd = seed_df[seed_df["task"] == "regression"]
    cls_sd = seed_df[seed_df["task"] == "classification"]
    if not reg_sd.empty:
        x_sr1 = np.arange(len(reg_sd))
        ax1.bar(x_sr1 - 0.18, reg_sd["dev_2023_primary"], width=0.35, color=COLORS["blue"], label="2023 Dev RMSE")
        ax1.bar(x_sr1 + 0.18, reg_sd["eval_2024_primary"], width=0.35, color=COLORS["orange"], label="2024 Eval RMSE")
        ax1.set_xticks(x_sr1, [f"Seed {s}" for s in reg_sd["seed"]])
        ax1.set_ylabel("RMSE (deg C)")
        ax1.set_ylim(0.0, float(max(reg_sd["dev_2023_primary"].max(), reg_sd["eval_2024_primary"].max())) * 1.24)
        ax1.set_title(f"Temp Seed Stability (2024 std={reg_sd['eval_2024_primary'].std(ddof=0):.4f})")
        ax1.legend(loc="upper right", fontsize=8.2)
        ax1.grid(axis="y", alpha=0.25)
    if not cls_sd.empty:
        x_sc1 = np.arange(len(cls_sd))
        ax2.bar(x_sc1 - 0.18, cls_sd["dev_2023_primary"], width=0.35, color=COLORS["teal"], label="2023 Dev AP")
        ax2.bar(x_sc1 + 0.18, cls_sd["eval_2024_primary"], width=0.35, color=COLORS["green"], label="2024 Eval AP")
        ax2.set_xticks(x_sc1, [f"Seed {s}" for s in cls_sd["seed"]])
        ax2.set_ylabel("Average Precision")
        ax2.set_ylim(0.0, float(max(cls_sd["dev_2023_primary"].max(), cls_sd["eval_2024_primary"].max())) * 1.24)
        ax2.set_title(f"Rain Seed Stability (2024 std={cls_sd['eval_2024_primary'].std(ddof=0):.4f})")
        ax2.legend(loc="upper right", fontsize=8.2)
        ax2.grid(axis="y", alpha=0.25)
    _save(fig, _p("26_seed_stability.png"))

    return generated
