"""Reproducible visualizations for Task 12 Spatial CNN and Hybrid forecasting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

TASK12_FIGURE_FILES: tuple[str, ...] = (
    "01_convolution_forward_operation.png",
    "02_convolution_backward_verification.png",
    "03_kernel_stride_padding_geometry.png",
    "04_receptive_field_comparison.png",
    "05_pooling_operation_comparison.png",
    "06_synthetic_spatial_classification.png",
    "07_synthetic_spatial_regression.png",
    "08_custom_vs_pytorch_gradient_agreement.png",
    "09_cnn_architecture.png",
    "10_hybrid_cnn_mlp_architecture.png",
    "11_spatial_crop_geometry.png",
    "12_temperature_spatial_ablation.png",
    "13_precipitation_spatial_ablation.png",
    "14_static_feature_ablation.png",
    "15_spatial_aggregation_comparison.png",
    "16_temperature_cnn_training_curves.png",
    "17_precipitation_cnn_training_curves.png",
    "18_temperature_model_leaderboard.png",
    "19_precipitation_model_leaderboard.png",
    "20_temperature_forecast_timeseries.png",
    "21_precipitation_pr_curves.png",
    "22_probability_calibration.png",
    "23_learned_convolution_kernels.png",
    "24_intermediate_feature_maps.png",
    "25_spatial_saliency_maps.png",
    "26_spatial_occlusion_sensitivity.png",
    "27_meteorological_channel_ablation.png",
    "28_weather_regime_errors.png",
    "29_summer_rain_detection.png",
    "30_hybrid_model_comparison.png",
    "31_paired_metric_uncertainty.png",
    "32_training_and_inference_cost.png",
)


def _save(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _imshow_geo(
    ax: plt.Axes,
    grid_2d: np.ndarray,
    *,
    cmap: str = "viridis",
    title: str = "",
    cbar_label: str = "",
    vmin: float | None = None,
    vmax: float | None = None,
    annotate: bool = False,
    fmt: str = ".2f",
    lats: list[float] | None = None,
    lons: list[float] | None = None,
) -> None:
    arr = np.asarray(grid_2d, dtype=np.float64)
    im = ax.imshow(arr, cmap=cmap, origin="upper", vmin=vmin, vmax=vmax, aspect="equal")
    h, w = arr.shape
    if lats is not None and len(lats) == h and lons is not None and len(lons) == w:
        ax.set_xticks(np.arange(w))
        ax.set_xticklabels([f"{x:.2f}" for x in lons], rotation=45, ha="right", fontsize=7)
        ax.set_yticks(np.arange(h))
        ax.set_yticklabels([f"{y:.2f}" for y in lats], fontsize=7)
        ax.set_xlabel("Longitude (°E)", fontsize=8)
        ax.set_ylabel("Latitude (°N)", fontsize=8)
    else:
        ax.set_xticks(np.arange(w))
        ax.set_yticks(np.arange(h))
    # Highlight center cell (Antalya reference)
    cy, cx = h // 2, w // 2
    ax.add_patch(Rectangle((cx - 0.5, cy - 0.5), 1.0, 1.0, fill=False, edgecolor="#111111", linewidth=1.6, linestyle="--"))
    if annotate and h <= 9 and w <= 9:
        mid = np.nanmean(arr) if (vmin is None or vmax is None) else 0.5 * (vmin + vmax)
        for r in range(h):
            for c in range(w):
                val = arr[r, c]
                ax.text(
                    c,
                    r,
                    format(val, fmt),
                    ha="center",
                    va="center",
                    fontsize=6,
                    color="white" if val > mid and cmap in ("viridis", "magma", "inferno", "Blues") else "#111111",
                )
    if title:
        ax.set_title(title, fontsize=9.5, pad=6)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if cbar_label:
        cbar.set_label(cbar_label, fontsize=8)


def _draw_box(ax: plt.Axes, x: float, y: float, w: float, h: float, label: str, fc: str = "#e8f0fe", ec: str = "#1a73e8") -> None:
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02", facecolor=fc, edgecolor=ec, linewidth=1.4)
    ax.add_patch(box)
    ax.text(x + w / 2.0, y + h / 2.0, label, ha="center", va="center", fontsize=8.5, color="#111111")


def generate_spatial_figures(payload: dict[str, Any], figures_dir: Path) -> list[str]:
    """Generate the complete reproducible Task 12 visualization suite from measured artifacts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    plt.rcParams.update({"axes.grid": False, "font.size": 9})

    # 01: Convolution forward operation (input patch, kernel, output feature map)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    cf = payload["conv_forward_demo"]
    _imshow_geo(axes[0], cf["input"], cmap="coolwarm", title="Input Field (5×5)", cbar_label="Value", annotate=True, fmt=".1f")
    _imshow_geo(axes[1], cf["kernel"], cmap="PuOr", title="3×3 Cross-Correlation Kernel", cbar_label="Weight", annotate=True, fmt=".1f")
    _imshow_geo(axes[2], cf["output"], cmap="viridis", title="Output Feature Map (3×3)", cbar_label="Response", annotate=True, fmt=".1f")
    fig.suptitle("2D Cross-Correlation Forward Operation (Verified vs Naive Reference)", fontsize=11, y=1.02)
    generated.append(_save(fig, figures_dir / "01_convolution_forward_operation.png"))

    # 02: Convolution backward verification (custom autodiff vs naive & torch float64 max errors)
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    cb = payload["convolution_verification"]["cases"]
    labels = [c["case"] for c in cb]
    errs_x = [max(float(c["max_abs_grad_x_vs_torch"]), 1e-16) for c in cb]
    errs_w = [max(float(c["max_abs_grad_w_vs_torch"]), 1e-16) for c in cb]
    x_idx = np.arange(len(labels))
    ax.bar(x_idx - 0.18, errs_x, width=0.35, label="Input Gradient |∂L/∂X|", color="#1a73e8")
    ax.bar(x_idx + 0.18, errs_w, width=0.35, label="Kernel Gradient |∂L/∂W|", color="#e37400")
    ax.axhline(1e-12, color="#188038", linestyle="--", linewidth=1.2, label="1e-12 Parity Tolerance")
    ax.set_yscale("log")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Max Absolute Diff vs PyTorch (float64)")
    ax.set_title("Conv2d Backward Gradient Verification Across Stride/Padding/Dilation")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    generated.append(_save(fig, figures_dir / "02_convolution_backward_verification.png"))

    # 03: Kernel, stride, padding geometry
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    geom = payload["geometry_cases"]
    g_lbls = [g["label"] for g in geom]
    h_outs = [int(g["out_h"]) for g in geom]
    params = [int(g["params_per_channel"]) for g in geom]
    ax.bar(np.arange(len(g_lbls)), h_outs, color="#34a853", alpha=0.85)
    for i, (ho, pr) in enumerate(zip(h_outs, params)):
        ax.text(i, ho + 0.15, f"{ho}×{ho}\n({pr} wts)", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylim(0, max(h_outs) + 2.2)
    ax.set_xticks(np.arange(len(g_lbls)))
    ax.set_xticklabels(g_lbls, rotation=18, ha="right", fontsize=8)
    ax.set_ylabel("Output Spatial Height (pixels on 9×9 input)")
    ax.set_title("Kernel Size, Stride, Padding & Dilation Output Geometry")
    ax.grid(axis="y", alpha=0.3)
    generated.append(_save(fig, figures_dir / "03_kernel_stride_padding_geometry.png"))

    # 04: Receptive field comparison
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    rf = payload["receptive_field_rows"]
    rf_names = [r["name"] for r in rf]
    rf_vals = [int(r["receptive_field"]) for r in rf]
    deg_vals = [float(r["deg_span"]) for r in rf]
    bars = ax.barh(np.arange(len(rf_names)), rf_vals, color="#4285f4")
    ax.axvline(9, color="#d93025", linestyle="--", linewidth=1.2, label="9×9 Regional Grid Extent (2.00°)")
    for b, rv, dv in zip(bars, rf_vals, deg_vals):
        ax.text(rv + 0.15, b.get_y() + b.get_height() / 2.0, f"{rv}×{rv} ({dv:.2f}°)", va="center", fontsize=8)
    ax.set_yticks(np.arange(len(rf_names)))
    ax.set_yticklabels(rf_names, fontsize=8)
    ax.set_xlim(0, max(rf_vals + [9]) + 3.0)
    ax.set_xlabel("Theoretical Receptive Field Width (grid cells, 0.25°/cell)")
    ax.set_title("Theoretical Receptive Field vs Regional Grid Coverage")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    generated.append(_save(fig, figures_dir / "04_receptive_field_comparison.png"))

    # 05: Pooling operation comparison
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    pdemo = payload["pooling_demo"]
    _imshow_geo(axes[0], pdemo["input"], cmap="YlGnBu", title="Input Activation (4×4)", cbar_label="Val", annotate=True, fmt=".1f")
    _imshow_geo(axes[1], pdemo["maxpool"], cmap="YlGnBu", title="MaxPool2d(2×2, s=2) -> (2×2)", cbar_label="Val", annotate=True, fmt=".1f")
    _imshow_geo(axes[2], pdemo["avgpool"], cmap="YlGnBu", title="AvgPool2d(2×2, s=2) -> (2×2)", cbar_label="Val", annotate=True, fmt=".2f")
    fig.suptitle(f"Spatial Pooling Operations (GlobalAvgPool = {pdemo['gap']:.3f}; Torch Diff <= {pdemo['torch_max_diff']:.1e})", fontsize=10.5, y=1.02)
    generated.append(_save(fig, figures_dir / "05_pooling_operation_comparison.png"))

    # 06: Synthetic spatial classification (horizontal vs vertical & shifted patterns)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    sc_res = payload["synthetic_experiments"]["classification"]
    names_c = [r["model"] for r in sc_res]
    accs_c = [float(r["accuracy"]) * 100.0 for r in sc_res]
    axes[0].bar(np.arange(len(names_c)), accs_c, color=["#9aa0a6", "#fbbc04", "#1a73e8", "#188038"][: len(names_c)])
    for i, a in enumerate(accs_c):
        axes[0].text(i, a + 1.5, f"{a:.1f}%", ha="center", fontsize=8)
    axes[0].set_ylim(0, 112)
    axes[0].set_xticks(np.arange(len(names_c)))
    axes[0].set_xticklabels(names_c, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylabel("Evaluation Accuracy (%)")
    axes[0].set_title("Synthetic Exp A & B: Shifted Pattern Classification")
    axes[0].grid(axis="y", alpha=0.3)

    sh_res = payload["synthetic_experiments"]["neighbor_target"]
    names_n = [r["model"] for r in sh_res]
    rmses_n = [float(r["rmse"]) for r in sh_res]
    axes[1].bar(np.arange(len(names_n)), rmses_n, color=["#ea4335", "#fbbc04", "#1a73e8", "#188038"][: len(names_n)])
    for i, r_val in enumerate(rmses_n):
        axes[1].text(i, r_val + 0.02, f"{r_val:.3f}", ha="center", fontsize=8)
    axes[1].set_xticks(np.arange(len(names_n)))
    axes[1].set_xticklabels(names_n, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylabel("Evaluation RMSE")
    axes[1].set_title("Synthetic Exp D: Neighbor-Dependent Field Prediction")
    axes[1].grid(axis="y", alpha=0.3)
    generated.append(_save(fig, figures_dir / "06_synthetic_spatial_classification.png"))

    # 07: Synthetic spatial regression
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    sr_res = payload["synthetic_experiments"]["regression_field"]
    names_sr = [r["model"] for r in sr_res]
    rmses_sr = [float(r["rmse"]) for r in sr_res]
    ax.bar(np.arange(len(names_sr)), rmses_sr, color="#4285f4")
    for i, v in enumerate(rmses_sr):
        ax.text(i, v + 0.015, f"{v:.4f}", ha="center", fontsize=8)
    ax.set_xticks(np.arange(len(names_sr)))
    ax.set_xticklabels(names_sr, rotation=15, ha="right", fontsize=8)
    ax.set_ylabel("Evaluation RMSE (synthetic field units)")
    ax.set_title("Synthetic Exp C: Continuous Spatial Gradient Field Regression")
    ax.grid(axis="y", alpha=0.3)
    generated.append(_save(fig, figures_dir / "07_synthetic_spatial_regression.png"))

    # 08: Custom vs PyTorch gradient & trajectory agreement
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    pt_cmp = payload["pytorch_parity"]
    comp_labels = [x["component"] for x in pt_cmp["component_checks"]]
    comp_errs = [max(float(x["max_abs_diff"]), 1e-16) for x in pt_cmp["component_checks"]]
    axes[0].bar(np.arange(len(comp_labels)), comp_errs, color="#1a73e8")
    axes[0].axhline(1e-10, color="#188038", linestyle="--", label="1e-10 Tolerance")
    axes[0].set_yscale("log")
    axes[0].set_xticks(np.arange(len(comp_labels)))
    axes[0].set_xticklabels(comp_labels, rotation=22, ha="right", fontsize=7.5)
    axes[0].set_ylabel("Max Abs Diff (float64)")
    axes[0].set_title("Custom NumPy vs PyTorch Component Parity")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    traj = pt_cmp["trajectory_losses"]
    steps = [t["step"] for t in traj]
    axes[1].plot(steps, [t["custom_loss"] for t in traj], "o-", label="Custom Autodiff Engine", color="#1a73e8")
    axes[1].plot(steps, [t["torch_loss"] for t in traj], "x--", label="PyTorch Reference (float64)", color="#e37400")
    axes[1].set_xlabel("Adam Step")
    axes[1].set_ylabel("Training Loss")
    axes[1].set_title("Multi-Step Optimization Trajectory Parity")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    generated.append(_save(fig, figures_dir / "08_custom_vs_pytorch_gradient_agreement.png"))

    # 09: CNN architecture diagram
    fig, ax = plt.subplots(figsize=(10.5, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.2)
    ax.axis("off")
    _draw_box(ax, 0.2, 0.65, 1.45, 0.9, "Regional Input\n(B, C, H, W)\nC=11 or 14", "#e8f0fe", "#1a73e8")
    _draw_box(ax, 2.0, 0.65, 1.65, 0.9, "Conv2d + BN + Act\n3×3, pad=1\nC -> 16", "#e6f4ea", "#188038")
    _draw_box(ax, 4.0, 0.65, 1.65, 0.9, "Conv2d + BN + Act\n(or SpatialResBlock)\n16 -> 32", "#e6f4ea", "#188038")
    _draw_box(ax, 6.0, 0.65, 1.6, 0.9, "Spatial Aggregator\nCenter / GAP /\nCenter+GAP / Flat", "#fef7e0", "#f9ab00")
    _draw_box(ax, 7.95, 0.65, 1.75, 0.9, "Linear + Head\nTemp (°C) or\nRain Logit (24h)", "#fce8e6", "#d93025")
    for x0, x1 in ((1.65, 2.0), (3.65, 4.0), (5.65, 6.0), (7.6, 7.95)):
        ax.annotate("", xy=(x1, 1.1), xytext=(x0, 1.1), arrowprops=dict(arrowstyle="->", lw=1.6, color="#3c4043"))
    ax.set_title("EarthCast Spatial CNN Architecture (24h Weather Forecasting)", fontsize=10.5)
    generated.append(_save(fig, figures_dir / "09_cnn_architecture.png"))

    # 10: Hybrid CNN + MLP architecture diagram
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    _draw_box(ax, 0.2, 2.2, 1.8, 0.9, "Regional Snapshot\n(B, C, H, W)\nOrigin t", "#e8f0fe", "#1a73e8")
    _draw_box(ax, 2.4, 2.2, 2.2, 0.9, "Spatial CNN Encoder\nConv2d + BN + Agg\n-> z_spatial", "#e6f4ea", "#188038")
    _draw_box(ax, 0.2, 0.5, 1.8, 0.9, "Historical Tabular\n(B, F) [19F/87F/140F]\nOrigin t", "#f3e8fd", "#9334e6")
    _draw_box(ax, 2.4, 0.5, 2.2, 0.9, "Tabular MLP Encoder\nDense + Act + Dropout\n-> z_tabular", "#f3e8fd", "#9334e6")
    _draw_box(ax, 5.1, 1.35, 1.85, 0.9, "Concatenate\n[z_spatial, z_tabular]\naxis=1", "#fef7e0", "#f9ab00")
    _draw_box(ax, 7.45, 1.35, 2.2, 0.9, "Fusion MLP Head\n24h Temp (°C) or\n24h Rain Probability", "#fce8e6", "#d93025")
    ax.annotate("", xy=(2.4, 2.65), xytext=(2.0, 2.65), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(2.4, 0.95), xytext=(2.0, 0.95), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(5.1, 1.95), xytext=(4.6, 2.65), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(5.1, 1.65), xytext=(4.6, 0.95), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.annotate("", xy=(7.45, 1.8), xytext=(6.95, 1.8), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_title("Hybrid Spatial CNN + Historical Tabular MLP Fusion Architecture", fontsize=10.5)
    generated.append(_save(fig, figures_dir / "10_hybrid_cnn_mlp_architecture.png"))

    # 11: Spatial crop geometry on 9x9 Antalya ERA5 grid
    fig, ax = plt.subplots(figsize=(6.2, 5.8))
    cg = payload["crop_geometry"]
    _imshow_geo(
        ax,
        cg["elevation_m"],
        cmap="terrain",
        title="9×9 Regional Grid & Centered Crop Geometry (Antalya Center [4,4])",
        cbar_label="ERA5 Surface Elevation (m)",
        lats=cg["lats"],
        lons=cg["lons"],
    )
    colors_c = {1: "#d93025", 3: "#e37400", 5: "#f9ab00", 7: "#1a73e8", 9: "#188038"}
    for sz in (9, 7, 5, 3, 1):
        half = sz // 2
        cx, cy = 4, 4
        ax.add_patch(
            Rectangle(
                (cx - half - 0.5, cy - half - 0.5),
                sz,
                sz,
                fill=False,
                edgecolor=colors_c[sz],
                linewidth=2.0 if sz in (1, 9) else 1.5,
                label=f"{sz}×{sz} ({sz * 0.25:.2f}°)",
            )
        )
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.9)
    generated.append(_save(fig, figures_dir / "11_spatial_crop_geometry.png"))

    # 12: Temperature spatial ablation (crop sizes, Dev 2023 vs Eval 2024)
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ta = payload["spatial_ablation_temp"]
    x_c = np.arange(len(ta))
    ax.plot(x_c, [r["dev_rmse"] for r in ta], "o-", label="Dev 2023 RMSE (Selection)", color="#1a73e8", linewidth=2)
    ax.plot(x_c, [r["eval_rmse"] for r in ta], "s--", label="Eval 2024 RMSE (Frozen)", color="#e37400", linewidth=2)
    for i, r in enumerate(ta):
        ax.text(i, r["eval_rmse"] + 0.018, f"{r['eval_rmse']:.3f}", ha="center", fontsize=7.5, color="#b06000")
    ax.margins(y=0.18)
    ax.set_xticks(x_c)
    ax.set_xticklabels([r["crop_label"] for r in ta], fontsize=8.5)
    ax.set_ylabel("Temperature 24h RMSE (°C)")
    ax.set_title("Temperature Spatial Crop Ablation (Matched Spatial Snapshot Inputs)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    generated.append(_save(fig, figures_dir / "12_temperature_spatial_ablation.png"))

    # 13: Precipitation spatial ablation (crop sizes, Dev 2023 vs Eval 2024)
    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    pa = payload["spatial_ablation_rain"]
    x_p = np.arange(len(pa))
    ax.plot(x_p, [r["dev_ap"] for r in pa], "o-", label="Dev 2023 AP (Selection)", color="#188038", linewidth=2)
    ax.plot(x_p, [r["eval_ap"] for r in pa], "s--", label="Eval 2024 AP (Frozen)", color="#9334e6", linewidth=2)
    for i, r in enumerate(pa):
        ax.text(i, r["eval_ap"] + 0.004, f"{r['eval_ap']:.3f}", ha="center", fontsize=7.5, color="#681da8")
    ax.margins(y=0.18)
    ax.set_xticks(x_p)
    ax.set_xticklabels([r["crop_label"] for r in pa], fontsize=8.5)
    ax.set_ylabel("Precipitation 24h Average Precision (AP)")
    ax.set_title("Precipitation Spatial Crop Ablation (Matched Spatial Snapshot Inputs)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    generated.append(_save(fig, figures_dir / "13_precipitation_spatial_ablation.png"))

    # 14: Static feature ablation (11 dynamic vs 14 dynamic+static)
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    sa = payload["static_ablation"]
    s_lbls = [r["label"] for r in sa["temperature"]]
    axes[0].bar(np.arange(len(s_lbls)) - 0.17, [r["dev_rmse"] for r in sa["temperature"]], width=0.34, label="Dev 2023", color="#1a73e8")
    axes[0].bar(np.arange(len(s_lbls)) + 0.17, [r["eval_rmse"] for r in sa["temperature"]], width=0.34, label="Eval 2024", color="#e37400")
    axes[0].set_xticks(np.arange(len(s_lbls)))
    axes[0].set_xticklabels(s_lbls, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylabel("Temperature RMSE (°C)")
    axes[0].set_title("Temperature: Dynamic (11ch) vs +Static (14ch)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    p_lbls = [r["label"] for r in sa["precipitation"]]
    axes[1].bar(np.arange(len(p_lbls)) - 0.17, [r["dev_ap"] for r in sa["precipitation"]], width=0.34, label="Dev 2023", color="#188038")
    axes[1].bar(np.arange(len(p_lbls)) + 0.17, [r["eval_ap"] for r in sa["precipitation"]], width=0.34, label="Eval 2024", color="#9334e6")
    axes[1].set_xticks(np.arange(len(p_lbls)))
    axes[1].set_xticklabels(p_lbls, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylabel("Precipitation AP")
    axes[1].set_title("Precipitation: Dynamic (11ch) vs +Static (14ch)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    generated.append(_save(fig, figures_dir / "14_static_feature_ablation.png"))

    # 15: Spatial aggregation comparison
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.0))
    agg = payload["aggregation_ablation"]
    ag_t = [r["aggregation"] for r in agg["temperature"]]
    axes[0].bar(np.arange(len(ag_t)), [r["eval_rmse"] for r in agg["temperature"]], color="#4285f4")
    for i, r in enumerate(agg["temperature"]):
        axes[0].text(i, r["eval_rmse"] + 0.015, f"{r['eval_rmse']:.3f}", ha="center", fontsize=8)
    axes[0].set_xticks(np.arange(len(ag_t)))
    axes[0].set_xticklabels(ag_t, fontsize=8.5)
    axes[0].set_ylabel("Eval 2024 RMSE (°C)")
    axes[0].set_title("Temperature CNN Spatial Aggregation Comparison")
    axes[0].grid(axis="y", alpha=0.3)

    ag_p = [r["aggregation"] for r in agg["precipitation"]]
    axes[1].bar(np.arange(len(ag_p)), [r["eval_ap"] for r in agg["precipitation"]], color="#34a853")
    for i, r in enumerate(agg["precipitation"]):
        axes[1].text(i, r["eval_ap"] + 0.005, f"{r['eval_ap']:.3f}", ha="center", fontsize=8)
    axes[1].set_xticks(np.arange(len(ag_p)))
    axes[1].set_xticklabels(ag_p, fontsize=8.5)
    axes[1].set_ylabel("Eval 2024 AP")
    axes[1].set_title("Precipitation CNN Spatial Aggregation Comparison")
    axes[1].grid(axis="y", alpha=0.3)
    generated.append(_save(fig, figures_dir / "15_spatial_aggregation_comparison.png"))

    # 16: Temperature CNN training curves
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for name, hist in payload["training_curves"]["temperature"].items():
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["train_loss"] for h in hist], label=name)
        axes[1].plot(ep, [h["dev_rmse"] for h in hist], label=name)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train Loss")
    axes[0].set_title("Temperature Models: Training Loss")
    if payload["training_curves"]["temperature"]:
        axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dev 2023 RMSE (°C)")
    axes[1].set_title("Temperature Models: 2023 Development RMSE")
    if payload["training_curves"]["temperature"]:
        axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3)
    generated.append(_save(fig, figures_dir / "16_temperature_cnn_training_curves.png"))

    # 17: Precipitation CNN training curves
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for name, hist in payload["training_curves"]["precipitation"].items():
        ep = [h["epoch"] for h in hist]
        axes[0].plot(ep, [h["train_loss"] for h in hist], label=name)
        axes[1].plot(ep, [h["dev_ap"] for h in hist], label=name)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Train BCE Loss")
    axes[0].set_title("Precipitation Models: Training Loss")
    if payload["training_curves"]["precipitation"]:
        axes[0].legend(fontsize=7.5)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dev 2023 Average Precision")
    axes[1].set_title("Precipitation Models: 2023 Development AP")
    if payload["training_curves"]["precipitation"]:
        axes[1].legend(fontsize=7.5)
    axes[1].grid(alpha=0.3)
    generated.append(_save(fig, figures_dir / "17_precipitation_cnn_training_curves.png"))

    # 18: Temperature 2024 model leaderboard
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    tlb = payload["leaderboards"]["temperature"][:14]
    y_t = np.arange(len(tlb))
    c_t = ["#188038" if "Hybrid" in r["model_family"] else ("#1a73e8" if "CNN" in r["model_family"] else "#70757a") for r in tlb]
    ax.barh(y_t, [r["eval_2024_rmse"] for r in tlb], color=c_t)
    for i, r in enumerate(tlb):
        ax.text(r["eval_2024_rmse"] + 0.02, i, f"{r['eval_2024_rmse']:.4f}°C [{r['info_scope']}]", va="center", fontsize=7.5)
    ax.set_yticks(y_t)
    ax.set_yticklabels([r["model_name"] for r in tlb], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(r["eval_2024_rmse"] for r in tlb) * 1.24)
    ax.set_xlabel("2024 Internal Comparison RMSE (°C) — Lower is Better")
    ax.set_title("2024 Temperature Forecasting Leaderboard (Spatial Snapshot vs Historical vs Hybrid)")
    ax.grid(axis="x", alpha=0.3)
    generated.append(_save(fig, figures_dir / "18_temperature_model_leaderboard.png"))

    # 19: Precipitation 2024 model leaderboard
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    plb = payload["leaderboards"]["precipitation"][:14]
    y_p = np.arange(len(plb))
    c_p = ["#188038" if "Hybrid" in r["model_family"] else ("#1a73e8" if "CNN" in r["model_family"] else "#70757a") for r in plb]
    ax.barh(y_p, [r["eval_2024_ap"] for r in plb], color=c_p)
    for i, r in enumerate(plb):
        ax.text(r["eval_2024_ap"] + 0.006, i, f"{r['eval_2024_ap']:.4f} [{r['info_scope']}]", va="center", fontsize=7.5)
    ax.set_yticks(y_p)
    ax.set_yticklabels([r["model_name"] for r in plb], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, min(1.08, max(r["eval_2024_ap"] for r in plb) * 1.18))
    ax.set_xlabel("2024 Internal Comparison Average Precision — Higher is Better")
    ax.set_title("2024 Precipitation Forecasting Leaderboard (Spatial Snapshot vs Historical vs Hybrid)")
    ax.grid(axis="x", alpha=0.3)
    generated.append(_save(fig, figures_dir / "19_precipitation_model_leaderboard.png"))

    # 20: Temperature forecast timeseries window (2024 comparison slice)
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ts_d = payload["temp_timeseries"]
    ax.plot(ts_d["hours"], ts_d["observed"], label="Observed Target T(t+24h)", color="#111111", linewidth=1.6)
    ax.plot(ts_d["hours"], ts_d["spatial_cnn"], label=ts_d["spatial_label"], color="#1a73e8", alpha=0.9)
    ax.plot(ts_d["hours"], ts_d["hybrid_cnn"], label=ts_d["hybrid_label"], color="#188038", linestyle="--", alpha=0.9)
    ax.set_xlabel("2024 Comparison Window Hour Index")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("2024 Sample 10-Day Temperature Forecast Comparison")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    generated.append(_save(fig, figures_dir / "20_temperature_forecast_timeseries.png"))

    # 21: Precipitation Precision-Recall curves (2024)
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    for name, curve in payload["pr_curves"].items():
        ax.plot(curve["recall"], curve["precision"], label=f"{name} (AP={curve['ap']:.4f})", linewidth=1.8)
    ax.axhline(payload["eval_positive_rate"], color="#70757a", linestyle=":", label=f"Prevalence ({payload['eval_positive_rate']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("2024 Precipitation Precision-Recall Curves")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    generated.append(_save(fig, figures_dir / "21_precipitation_pr_curves.png"))

    # 22: Probability calibration (2024 with 2023-fitted calibrators)
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    for series in payload["calibration_series"]:
        ax.plot(series["mean_pred"], series["frac_pos"], "o-", label=f"{series['name']} (ECE={series['ece']:.4f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Fraction")
    ax.set_title("2024 Precipitation Probability Calibration (2023-Fitted Calibrators)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    generated.append(_save(fig, figures_dir / "22_probability_calibration.png"))

    # 23: Learned first-layer convolution kernels
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 5.6), gridspec_kw={"wspace": 0.48, "hspace": 0.38})
    kernels = payload["explainability"]["learned_kernels"]
    for idx, ax in enumerate(axes.ravel()):
        if idx < len(kernels):
            _imshow_geo(ax, kernels[idx]["weights"], cmap="RdBu_r", title=kernels[idx]["title"], annotate=True, fmt=".2f")
        else:
            ax.axis("off")
    fig.suptitle("Sample Learned First-Layer 3×3 Convolution Kernels (Selected Spatial CNN)", fontsize=10.5, y=0.98)
    generated.append(_save(fig, figures_dir / "23_learned_convolution_kernels.png"))

    # 24: Intermediate feature maps
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.0), gridspec_kw={"wspace": 0.35, "hspace": 0.35})
    fmaps = payload["explainability"]["feature_maps"]
    for idx, ax in enumerate(axes.ravel()):
        if idx < len(fmaps):
            _imshow_geo(ax, fmaps[idx]["map"], cmap="viridis", title=fmaps[idx]["title"])
        else:
            ax.axis("off")
    fig.suptitle("Intermediate Spatial Feature Maps on Sample 2024 Atmospheric Snapshot", fontsize=10.5, y=0.98)
    generated.append(_save(fig, figures_dir / "24_intermediate_feature_maps.png"))

    # 25: Input-gradient spatial saliency maps
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"wspace": 0.44})
    sal = payload["explainability"]["saliency_maps"]
    _imshow_geo(
        axes[0],
        sal["temp_saliency"],
        cmap="magma",
        title="Temperature CNN Mean |∂ŷ/∂X| Saliency (2024)",
        cbar_label="Mean Abs Input Gradient",
        lats=cg["lats"],
        lons=cg["lons"],
    )
    _imshow_geo(
        axes[1],
        sal["rain_saliency"],
        cmap="magma",
        title="Precipitation CNN Mean |∂logit/∂X| Saliency (2024)",
        cbar_label="Mean Abs Input Gradient",
        lats=cg["lats"],
        lons=cg["lons"],
    )
    generated.append(_save(fig, figures_dir / "25_spatial_saliency_maps.png"))

    # 26: Spatial occlusion sensitivity (cell-wise & ring ablation)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.7), gridspec_kw={"wspace": 0.44})
    occ = payload["explainability"]["occlusion"]
    _imshow_geo(
        axes[0],
        occ["temp_delta_rmse_grid"],
        cmap="Reds",
        title="Temperature CNN Cell Occlusion (ΔRMSE °C)",
        cbar_label="RMSE Increase (°C)",
        lats=cg["lats"],
        lons=cg["lons"],
    )
    _imshow_geo(
        axes[1],
        occ["rain_delta_ap_grid"],
        cmap="Blues",
        title="Precipitation CNN Cell Occlusion (AP Drop)",
        cbar_label="AP Decrease",
        lats=cg["lats"],
        lons=cg["lons"],
    )
    generated.append(_save(fig, figures_dir / "26_spatial_occlusion_sensitivity.png"))

    # 27: Meteorological channel ablation & spatial ring ablation
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    cha = payload["explainability"]["channel_ablation"]
    ch_names = [r["channel"] for r in cha]
    y_ch = np.arange(len(ch_names))
    axes[0].barh(y_ch, [r["temp_delta_rmse"] for r in cha], color="#e37400")
    axes[0].set_yticks(y_ch)
    axes[0].set_yticklabels(ch_names, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("RMSE Increase When Channel Replaced With Train Mean (°C)")
    axes[0].set_title("Channel Ablation: Temperature CNN (2024)")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(y_ch, [r["rain_delta_ap"] for r in cha], color="#1a73e8")
    axes[1].set_yticks(y_ch)
    axes[1].set_yticklabels(ch_names, fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("AP Decrease When Channel Replaced With Train Mean")
    axes[1].set_title("Channel Ablation: Precipitation CNN (2024)")
    axes[1].grid(axis="x", alpha=0.3)
    generated.append(_save(fig, figures_dir / "27_meteorological_channel_ablation.png"))

    # 28: Weather regime errors (Task 06 K=4 regimes on 2024)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    reg_rows = payload["regime_rows"]
    r_lbls = [r["short_name"] for r in reg_rows]
    xr = np.arange(len(r_lbls))
    w_bar = 0.25
    axes[0].bar(xr - w_bar, [r["spatial_cnn_temp_rmse"] for r in reg_rows], width=w_bar, label="Spatial CNN", color="#1a73e8")
    axes[0].bar(xr, [r["hybrid_cnn_temp_rmse"] for r in reg_rows], width=w_bar, label="Hybrid CNN+MLP", color="#188038")
    axes[0].bar(xr + w_bar, [r["tab_mlp_temp_rmse"] for r in reg_rows], width=w_bar, label="Tabular MLP Ref", color="#70757a")
    axes[0].set_xticks(xr)
    axes[0].set_xticklabels(r_lbls, rotation=15, ha="right", fontsize=8)
    axes[0].set_ylabel("Temperature RMSE (°C)")
    axes[0].set_title("2024 Temperature RMSE by Task 06 Weather Regime")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(xr - w_bar, [r["spatial_cnn_rain_ap"] for r in reg_rows], width=w_bar, label="Spatial CNN", color="#1a73e8")
    axes[1].bar(xr, [r["hybrid_cnn_rain_ap"] for r in reg_rows], width=w_bar, label="Hybrid CNN+MLP", color="#188038")
    axes[1].bar(xr + w_bar, [r["tab_mlp_rain_ap"] for r in reg_rows], width=w_bar, label="Tabular MLP Ref", color="#70757a")
    axes[1].set_xticks(xr)
    axes[1].set_xticklabels(r_lbls, rotation=15, ha="right", fontsize=8)
    axes[1].set_ylabel("Precipitation Average Precision")
    axes[1].set_title("2024 Precipitation AP by Task 06 Weather Regime")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    generated.append(_save(fig, figures_dir / "28_weather_regime_errors.png"))

    # 29: Summer rain detection (All-Year, R2 All-Year, JJA Summer, R2 ∩ JJA)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    sum_rows = payload["summer_strata_rows"]
    s_names = [r["stratum"] for r in sum_rows]
    xs = np.arange(len(s_names))
    bw = 0.22
    ax.bar(xs - 1.5 * bw, [r["spatial_cnn_recall"] * 100 for r in sum_rows], width=bw, label="Spatial CNN", color="#1a73e8")
    ax.bar(xs - 0.5 * bw, [r["hybrid_cnn_recall"] * 100 for r in sum_rows], width=bw, label="Hybrid CNN+MLP", color="#188038")
    ax.bar(xs + 0.5 * bw, [r["t10_mlp_recall"] * 100 for r in sum_rows], width=bw, label="Tabular MLP Ref", color="#f9ab00")
    ax.bar(xs + 1.5 * bw, [r["lgb_recall"] * 100 for r in sum_rows], width=bw, label="LightGBM Snapshot/Tab Ref", color="#70757a")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['stratum']}\n(n+={r['positive_origins']})" for r in sum_rows], fontsize=8)
    ax.set_ylabel("2024 Recall (%) at Frozen 2023 Threshold")
    ax.set_title("Summer (JJA) and R2 Convective Precipitation Recall Analysis")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    generated.append(_save(fig, figures_dir / "29_summer_rain_detection.png"))

    # 30: Hybrid model comparison (Tabular MLP vs Spatial CNN vs Flattened+Tab vs Hybrid CNN+MLP)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    hyb_t = payload["hybrid_comparison"]["temperature"]
    ht_lbl = [r["name"] for r in hyb_t]
    axes[0].bar(np.arange(len(ht_lbl)), [r["eval_rmse"] for r in hyb_t], color=["#70757a", "#1a73e8", "#e37400", "#188038"][: len(ht_lbl)])
    for i, r in enumerate(hyb_t):
        axes[0].text(i, r["eval_rmse"] + 0.015, f"{r['eval_rmse']:.4f}", ha="center", fontsize=8)
    axes[0].set_xticks(np.arange(len(ht_lbl)))
    axes[0].set_xticklabels(ht_lbl, rotation=16, ha="right", fontsize=8)
    axes[0].set_ylabel("Eval 2024 RMSE (°C)")
    axes[0].set_title("Temperature: Tabular vs Spatial vs Hybrid Fusion")
    axes[0].grid(axis="y", alpha=0.3)

    hyb_p = payload["hybrid_comparison"]["precipitation"]
    hp_lbl = [r["name"] for r in hyb_p]
    axes[1].bar(np.arange(len(hp_lbl)), [r["eval_ap"] for r in hyb_p], color=["#70757a", "#1a73e8", "#e37400", "#188038"][: len(hp_lbl)])
    for i, r in enumerate(hyb_p):
        axes[1].text(i, r["eval_ap"] + 0.005, f"{r['eval_ap']:.4f}", ha="center", fontsize=8)
    axes[1].set_xticks(np.arange(len(hp_lbl)))
    axes[1].set_xticklabels(hp_lbl, rotation=16, ha="right", fontsize=8)
    axes[1].set_ylabel("Eval 2024 AP")
    axes[1].set_title("Precipitation: Tabular vs Spatial vs Hybrid Fusion")
    axes[1].grid(axis="y", alpha=0.3)
    generated.append(_save(fig, figures_dir / "30_hybrid_model_comparison.png"))

    # 31: Paired temporal block bootstrap uncertainty
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    boots = payload["bootstrap_comparisons"]
    yb = np.arange(len(boots))
    means = [float(b["bootstrap_mean_diff"]) for b in boots]
    lo = [float(b["bootstrap_mean_diff"] - b["ci_95_low"]) for b in boots]
    hi = [float(b["ci_95_high"] - b["bootstrap_mean_diff"]) for b in boots]
    ax.errorbar(means, yb, xerr=[lo, hi], fmt="o", color="#1a73e8", ecolor="#1a73e8", elinewidth=2, capsize=4)
    ax.axvline(0.0, color="#d93025", linestyle="--", linewidth=1.2)
    ax.set_yticks(yb)
    ax.set_yticklabels([b["label"] for b in boots], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Metric Difference (Model A - Model B) with 95% Block Bootstrap CI")
    ax.set_title("2024 Paired Temporal Block Bootstrap Uncertainty (24h & 168h Blocks)")
    ax.grid(axis="x", alpha=0.3)
    generated.append(_save(fig, figures_dir / "31_paired_metric_uncertainty.png"))

    # 32: Training and inference computational cost
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4), sharey=True, gridspec_kw={"wspace": 0.10})
    rt = payload["runtime_rows"]
    r_lbls = [r["model"] for r in rt]
    yr = np.arange(len(r_lbls))
    axes[0].barh(yr, [r["fit_sec"] for r in rt], color="#4285f4")
    axes[0].set_yticks(yr)
    axes[0].set_yticklabels(r_lbls, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Training Wall Time (s)")
    axes[0].set_title("Measured Training Cost (CPU)")
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(yr, [r["infer_ms_per_1k"] for r in rt], color="#34a853")
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    axes[1].set_xlabel("Inference Time (ms per 1,000 samples)")
    axes[1].set_title("Measured Inference Cost (no_grad)")
    axes[1].grid(axis="x", alpha=0.3)
    generated.append(_save(fig, figures_dir / "32_training_and_inference_cost.png"))

    return generated


def regenerate_spatial_figures_from_reports(reports_dir: Path, figures: list[str] | None = None) -> list[str]:
    """Regenerate Task 12 figures directly from persisted figure payload metadata."""
    payload_path = reports_dir / "figure-payload.json"
    if not payload_path.exists():
        raise FileNotFoundError(f"Task 12 figure payload missing at {payload_path}")
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    all_paths = generate_spatial_figures(payload, reports_dir / "figures")
    if figures:
        wanted = set(figures)
        return [p for p in all_paths if Path(p).name in wanted]
    return all_paths
