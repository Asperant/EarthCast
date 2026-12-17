"""Report-driven visualization suite (38 figures) for EarthCast Task 15 Spatiotemporal Deep Learning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASK15_FIGURE_FILES: tuple[str, ...] = (
    # Phase A: Engine, Verification & Complexity (1..10)
    "01_spatiotemporal_architecture_diagram.png",
    "02_conv3d_pytorch_naive_parity.png",
    "03_convlstm_pytorch_and_tbptt_parity.png",
    "04_shared_spatial_encoder_parity.png",
    "05_factorized_vs_dense_attention_memory.png",
    "06_spatiotemporal_loader_throughput.png",
    "07_synthetic_moving_pattern_learning.png",
    "08_synthetic_direction_sensitivity.png",
    "09_synthetic_delayed_spatial_interaction.png",
    "10_synthetic_spatiotemporal_regression.png",
    # Phase B & C: Matched Architecture & Ablations (11..22)
    "11_matched_spatiotemporal_temperature_rmse.png",
    "12_matched_spatiotemporal_precipitation_ap.png",
    "13_spatiotemporal_training_curves_temp.png",
    "14_spatiotemporal_training_curves_rain.png",
    "15_lookback_ablation_spatiotemporal.png",
    "16_spatial_crop_ablation_temp_and_rain.png",
    "17_static_and_calendar_ablation.png",
    "18_spatial_pooling_mode_ablation.png",
    "19_direct_vs_residual_temperature.png",
    "20_bce_weighting_precipitation.png",
    "21_convlstm_and_conv3d_benchmark.png",
    "22_factorized_attention_vs_cnn_temporal.png",
    # Hybrid, Multi-Task, Ensembles & Leaderboards (23..30)
    "23_hybrid_spatiotemporal_tabular_temp.png",
    "24_hybrid_spatiotemporal_tabular_rain.png",
    "25_multitask_temperature_vs_single_task.png",
    "26_multitask_precipitation_vs_single_task.png",
    "27_multitask_gradient_norms_and_cosine.png",
    "28_frozen_ensemble_weights_and_gains.png",
    "29_unified_temperature_leaderboard_task03_to_15.png",
    "30_unified_precipitation_leaderboard_task05_to_15.png",
    # Diagnostics, Bootstrap, Error Analysis & Runtime (31..38)
    "31_2024_temperature_forecast_timeseries.png",
    "32_2024_precipitation_pr_curves.png",
    "33_probability_calibration_reliability.png",
    "34_weather_regime_and_jja_operating_points.png",
    "35_precipitation_event_intensity_diagnostics.png",
    "36_spatiotemporal_occlusion_and_channel_saliency.png",
    "37_paired_block_bootstrap_24h_168h.png",
    "38_seed_stability_and_runtime_benchmarks.png",
)


def _save(fig: matplotlib.figure.Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def generate_spatiotemporal_figures(
    payload: dict[str, Any],
    fig_dir: Path,
    *,
    selected_figures: list[str] | None = None,
) -> list[str]:
    """Generate selected or all 38 Task 15 publication-grade figures strictly from serialized payload."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(selected_figures) if selected_figures is not None else set(TASK15_FIGURE_FILES)
    generated: list[str] = []

    def _want(idx: int) -> bool:
        return TASK15_FIGURE_FILES[idx] in wanted

    # 1: Architecture diagram overview
    if _want(0):
        fig, ax = plt.subplots(figsize=(10.5, 4.4))
        ax.axis("off")
        boxes = [
            (0.03, 0.52, 0.17, 0.32, "Hourly Grid Cache\n(B, T, C, H, W)\nC=11 or 14 static", "#ebf8ff", "#2b6cb0"),
            (0.24, 0.52, 0.19, 0.32, "Shared Spatial Encoder\nConv2d + GN + GELU\nCenter + GAP -> E", "#e6fffa", "#2c7a7b"),
            (0.47, 0.52, 0.21, 0.32, "Temporal Encoder\nGRU / LSTM / Trans\n(+Cyclic Calendar)", "#faf5ff", "#6b46c1"),
            (0.24, 0.10, 0.44, 0.26, "Optional Tabular Branch (19F / 140F MLP)\n+ Factorized Space-Time Attn / Conv3D / ConvLSTM", "#fffaf0", "#c05621"),
            (0.73, 0.32, 0.24, 0.42, "Prediction / Multi-Task Head\n24h Temp Residual (C)\n24h Rain >= 1.0mm Logit\n+ 2023 Frozen Ensemble", "#fff5f5", "#c53030"),
        ]
        for x, y, w, h, txt, fc, ec in boxes:
            rect = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=1.8)
            ax.add_patch(rect)
            ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1a202c")
        for x0, y0, x1, y1 in ((0.20, 0.68, 0.24, 0.68), (0.43, 0.68, 0.47, 0.68), (0.68, 0.64, 0.73, 0.56), (0.68, 0.23, 0.73, 0.44)):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.8, color="#2d3748"))
        ax.set_title("EarthCast Task 15 Spatiotemporal Deep Learning & Hybrid Fusion Architecture", fontsize=11.5, fontweight="bold")
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[0]))

    # 2: Conv3d parity
    if _want(1):
        c3 = payload["pytorch_parity"]["conv3d"]
        labels = ["Forward vs Naive", "Forward vs PyTorch", "Grad Input vs PyTorch", "Grad Weight vs PyTorch", "Grad Bias vs PyTorch"]
        vals = [max(1e-16, float(c3[k])) for k in ("max_diff_naive", "max_diff_fwd", "max_diff_grad_x", "max_diff_grad_w", "max_diff_grad_b")]
        fig, ax = plt.subplots(figsize=(8.2, 4.0))
        ax.bar(labels, vals, color="#2b6cb0")
        ax.set_yscale("log")
        ax.axhline(1e-11, color="#c53030", linestyle="--", label="Tolerance (1e-11)")
        ax.set_ylabel("Max Abs Error (float64)")
        ax.set_title("Custom Conv3D Forward & Backward Parity (Log Scale)")
        ax.tick_params(axis="x", rotation=18)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[1]))

    # 3: ConvLSTM parity & TBPTT
    if _want(2):
        cl = payload["pytorch_parity"]["convlstm"]
        labels = ["Seq Out Diff", "Final H Diff", "Final C Diff", "Grad X Diff", "Grad H0 Diff", "Grad W Diff"]
        vals = [max(1e-16, float(cl[k])) for k in ("max_diff_seq", "max_diff_hn", "max_diff_cn", "max_diff_grad_x", "max_diff_grad_h0", "max_diff_grad_w")]
        fig, ax = plt.subplots(figsize=(8.2, 4.0))
        ax.bar(labels, vals, color="#2c7a7b")
        ax.set_yscale("log")
        ax.axhline(1e-11, color="#c53030", linestyle="--", label="Tolerance (1e-11)")
        ax.set_ylabel("Max Abs Error (float64)")
        ax.set_title("Custom ConvLSTM Forward & BPTT Parity vs torch.nn.Conv2d Reference")
        ax.tick_params(axis="x", rotation=18)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[2]))

    # 4: SharedSpatialEncoder & composite models parity
    if _want(3):
        mod_p = payload["pytorch_parity"]["composite_models"]
        names = [r["model"] for r in mod_p]
        fwd = [max(1e-16, float(r["max_diff_fwd"])) for r in mod_p]
        gx = [max(1e-16, float(r["max_diff_grad_x"])) for r in mod_p]
        x = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        ax.bar(x - 0.18, fwd, 0.35, label="Forward Diff", color="#2b6cb0")
        ax.bar(x + 0.18, gx, 0.35, label="Input Grad Diff", color="#dd6b20")
        ax.set_yscale("log")
        ax.axhline(1e-11, color="#c53030", linestyle="--", label="1e-11 Bound")
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=20, fontsize=8.5)
        ax.set_ylabel("Max Abs Error (float64)")
        ax.set_title("Composite Spatiotemporal Models Float64 PyTorch Parity")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[3]))

    # 5: Factorized vs Dense Attention Memory
    if _want(4):
        comp = payload["complexity_benchmark"]["rows"]
        t_vals = [int(r["T"]) for r in comp]
        dense_mib = [float(r["dense_score_mib"]) for r in comp]
        fact_mib = [float(r["factorized_score_mib"]) for r in comp]
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        ax.plot(t_vals, dense_mib, marker="o", linewidth=2.0, color="#c53030", label="Dense (T*H*W)^2 Attention Scores")
        ax.plot(t_vals, fact_mib, marker="s", linewidth=2.0, color="#2b6cb0", label="Factorized Space + Time Attention Scores")
        ax.set_yscale("log")
        ax.set_xlabel("Lookback Length T (H=W=9, B=32, H_attn=4, float32)")
        ax.set_ylabel("Attention Score Memory (MiB, Log)")
        ax.set_title("Dense O((THW)^2) vs Factorized O(T(HW)^2 + T^2) Attention Memory")
        ax.legend()
        ax.grid(True, alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[4]))

    # 6: Spatiotemporal DataLoader throughput & memory
    if _want(5):
        ld = payload["loader_benchmark"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
        labels = ["T=6, 9x9", "T=12, 9x9", "T=24, 9x9", "T=48, 9x9"]
        sps = [float(r["samples_per_sec"]) for r in ld["profiles"]]
        ax1.bar(labels, sps, color="#2b6cb0")
        ax1.set_ylabel("Throughput (samples/sec)")
        ax1.set_title("Lazy Spatiotemporal Slicer Throughput")
        ax1.grid(axis="y", alpha=0.3)
        mem_names = ["Hourly Cache\n(in RAM)", "24h Materialized\n(Theoretical)"]
        mem_vals = [float(ld["shared_hourly_gib"]), float(ld["theoretical_24h_materialized_gib"])]
        ax2.bar(mem_names, mem_vals, color=["#2f855a", "#c53030"])
        ax2.set_ylabel("Storage (GiB, float32)")
        ax2.set_title("Shared Hourly Array vs Materialized 24h Dataset")
        ax2.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[5]))

    # 7..10: Synthetic Spatiotemporal Experiments A-D
    syn = payload["synthetic_experiments"]
    for _idx_s, (fig_i, key, metric_k, title, ylab, _asc) in enumerate([
        (6, "moving_pattern", "eval_acc", "Exp A: Moving Spatial Pattern Prediction (Independent Eval)", "Accuracy", False),
        (7, "direction_sensitive", "eval_acc", "Exp B: Direction-Sensitive Spatial Motion Classification", "Accuracy", False),
        (8, "delayed_spatial", "eval_rmse", "Exp C: Delayed Cross-Grid Spatial Interaction Regression", "Eval RMSE (lower better)", True),
        (9, "spatiotemporal_regression", "eval_rmse", "Exp D: Continuous Advected Wave Spatiotemporal Regression", "Eval RMSE (lower better)", True),
    ]):
        if _want(fig_i):
            rows = syn[key]
            mnames = [r["model"] for r in rows]
            vals = [float(r[metric_k]) for r in rows]
            fig, ax = plt.subplots(figsize=(8.6, 4.0))
            cols = ["#718096" if "Snapshot" in m or "MLP" in m or "Summary" in m else "#2b6cb0" for m in mnames]
            ax.barh(np.arange(len(mnames)), vals, color=cols)
            ax.set_yticks(np.arange(len(mnames)))
            ax.set_yticklabels(mnames, fontsize=8.8)
            ax.set_xlabel(ylab)
            ax.set_title(title)
            ax.grid(axis="x", alpha=0.3)
            generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[fig_i]))

    # Skip Phase B/C charts during verify_only
    if "matched_temp" not in payload:
        return generated

    # 11: Matched 12h 9x9 Temperature RMSE
    if _want(10):
        mt = payload["matched_temp"]
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        names = [r["short_name"] for r in mt]
        vals = [float(r["eval_2024_rmse"]) for r in mt]
        ax.barh(np.arange(len(names)), vals, color=["#718096" if "MLP" in n or "Pool" in n else "#2b6cb0" for n in names])
        ax.set_yticks(np.arange(len(names)))
        ax.set_yticklabels(names, fontsize=8.8)
        ax.set_xlabel("2024 Comparison RMSE (deg C)")
        ax.set_title("Matched Input Comparison (T=12h, 9x9, 11ch, Legacy Residual Target)")
        ax.grid(axis="x", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[10]))

    # 12: Matched 12h 9x9 Precipitation AP
    if _want(11):
        mc = payload["matched_rain"]
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        names = [r["short_name"] for r in mc]
        vals = [float(r["eval_2024_ap"]) for r in mc]
        ax.barh(np.arange(len(names)), vals, color=["#718096" if "MLP" in n or "Pool" in n else "#2c7a7b" for n in names])
        ax.set_yticks(np.arange(len(names)))
        ax.set_yticklabels(names, fontsize=8.8)
        ax.set_xlabel("2024 Comparison Average Precision (AP)")
        ax.set_title("Matched Input Comparison (T=12h, 9x9, 11ch, Unweighted BCE)")
        ax.grid(axis="x", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[11]))

    # 13 & 14: Training curves
    for fig_i, key, ttl, ylab in (
        (12, "training_curves_temp", "2023 Development Validation RMSE Across Epochs", "2023 Dev RMSE (deg C)"),
        (13, "training_curves_rain", "2023 Development Validation AP Across Epochs", "2023 Dev Average Precision"),
    ):
        if _want(fig_i):
            curves = payload[key]
            fig, ax = plt.subplots(figsize=(8.4, 4.2))
            for lbl, pts in curves.items():
                if pts:
                    ax.plot([p["epoch"] for p in pts], [p["dev_metric"] for p in pts], marker="o", label=lbl)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylab)
            ax.set_title(ttl)
            ax.legend(fontsize=8.2)
            ax.grid(True, alpha=0.3)
            generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[fig_i]))

    # 15: Lookback ablation
    if _want(14):
        lb_r = payload["lookback_ablation_temp"]
        lb_c = payload["lookback_ablation_rain"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
        ax1.plot([r["lookback"] for r in lb_r], [r["dev_2023_rmse"] for r in lb_r], marker="o", label="2023 Dev")
        ax1.plot([r["lookback"] for r in lb_r], [r["eval_2024_rmse"] for r in lb_r], marker="s", label="2024 Eval")
        ax1.set_xlabel("Lookback Hours T (9x9 CNN-GRU)")
        ax1.set_ylabel("Temperature RMSE (deg C)")
        ax1.set_title("Lookback Window Ablation (Temperature)")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        if lb_c:
            ax2.plot([r["lookback"] for r in lb_c], [r["dev_2023_ap"] for r in lb_c], marker="o", label="2023 Dev")
            ax2.plot([r["lookback"] for r in lb_c], [r["eval_2024_ap"] for r in lb_c], marker="s", label="2024 Eval")
        ax2.set_xlabel("Lookback Hours T (9x9 CNN-GRU)")
        ax2.set_ylabel("Precipitation AP")
        ax2.set_title("Lookback Window Comparison (Precipitation)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[14]))

    # 16: Spatial crop ablation
    if _want(15):
        cr = payload["crop_ablation"]
        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        crops = [str(r["label"]) for r in cr]
        vals = [float(r["eval_2024_rmse"]) for r in cr]
        ax.plot(crops, vals, marker="o", linewidth=2.0, color="#2b6cb0")
        ax.set_xlabel("Spatial Crop Grid Size (Fixed T=12h)")
        ax.set_ylabel("2024 Temperature RMSE (deg C)")
        ax.set_title("Spatial Coverage Ablation (Center 1x1 vs 3x3 vs 5x5 vs 9x9)")
        ax.grid(True, alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[15]))

    # 17: Static & Calendar ablation
    if _want(16):
        sc_rows = payload["static_calendar_ablation"]
        fig, ax = plt.subplots(figsize=(8.2, 4.0))
        ax.bar([r["short_name"] for r in sc_rows], [float(r["eval_2024_rmse"]) for r in sc_rows], color="#2c7a7b")
        ax.set_ylabel("2024 RMSE (deg C)")
        ax.set_title("Static Fields (+3ch) and Cyclic Calendar (+4ch) Ablations")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[16]))

    # 18: Spatial pooling mode ablation
    if _want(17):
        sp_rows = payload["spatial_agg_ablation"]
        fig, ax = plt.subplots(figsize=(7.6, 3.8))
        ax.bar([r["short_name"] for r in sp_rows], [float(r["eval_2024_rmse"]) for r in sp_rows], color="#6b46c1")
        ax.set_ylabel("2024 RMSE (deg C)")
        ax.set_title("Spatial Readout Comparison (Center vs GAP vs Center+GAP)")
        ax.grid(axis="y", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[17]))

    # 19: Direct vs Residual target
    if _want(18):
        dr = payload["direct_vs_residual"]
        fig, ax = plt.subplots(figsize=(7.2, 3.8))
        ax.bar([r["short_name"] for r in dr], [float(r["eval_2024_rmse"]) for r in dr], color=["#dd6b20", "#2b6cb0"])
        ax.set_ylabel("2024 RMSE (deg C)")
        ax.set_title("Temperature Formulation: Direct Prediction vs Legacy Residual")
        ax.grid(axis="y", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[18]))

    # 20: BCE weighting
    if _want(19):
        bw = payload["bce_weighting_rows"]
        fig, ax = plt.subplots(figsize=(7.8, 3.9))
        x = np.arange(len(bw))
        ax.bar(x - 0.18, [float(r["eval_2024_ap"]) for r in bw], 0.35, label="AP", color="#2c7a7b")
        ax.bar(x + 0.18, [float(r["eval_2024_f1"]) for r in bw], 0.35, label="F1", color="#dd6b20")
        ax.set_xticks(x)
        ax.set_xticklabels([r["short_name"] for r in bw])
        ax.set_ylabel("2024 Score")
        ax.set_title("Precipitation Classification BCE Weighting Comparison")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[19]))

    # 21: ConvLSTM and Conv3D benchmark
    if _want(20):
        c3_rows = payload["convlstm_conv3d_rows"]
        fig, ax = plt.subplots(figsize=(8.6, 4.0))
        ax.barh([r["short_name"] for r in c3_rows], [float(r["eval_2024_rmse"]) for r in c3_rows], color="#2b6cb0")
        ax.set_xlabel("2024 Temperature RMSE (deg C)")
        ax.set_title("3D CNN, ConvLSTM, CNN-GRU & CNN-Transformer Temperature Comparison")
        ax.grid(axis="x", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[20]))

    # 22: Factorized Attention vs CNN-Temporal
    if _want(21):
        fa = payload["factorized_rows"]
        fig, ax = plt.subplots(figsize=(8.6, 4.0))
        ax.barh([r["short_name"] for r in fa], [float(r["eval_2024_rmse"]) for r in fa], color="#6b46c1")
        ax.set_xlabel("2024 Temperature RMSE (deg C)")
        ax.set_title("Factorized Space-Time Attention vs Shared CNN-Temporal Encoders")
        ax.grid(axis="x", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[21]))

    # 23 & 24: Hybrid Spatial-Temporal-Tabular
    for fig_i, key, mcol, ttl, xlab in (
        (22, "hybrid_temp", "eval_2024_rmse", "Hybrid Spatiotemporal + Tabular Fusion (Temperature RMSE)", "2024 RMSE (deg C)"),
        (23, "hybrid_rain", "eval_2024_ap", "Hybrid Spatiotemporal + Tabular Fusion (Precipitation AP)", "2024 Average Precision"),
    ):
        if _want(fig_i):
            rows = payload[key]
            fig, ax = plt.subplots(figsize=(8.8, 4.1))
            ax.barh([r["short_name"] for r in rows], [float(r[mcol]) for r in rows], color="#c05621")
            ax.set_xlabel(xlab)
            ax.set_title(ttl)
            ax.grid(axis="x", alpha=0.3)
            generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[fig_i]))

    # 25, 26, 27: Multi-Task Comparisons & Gradient Diagnostics
    mt_rows = payload["multitask_rows"]
    if _want(24):
        fig, ax = plt.subplots(figsize=(8.5, 4.0))
        ax.bar([r["label"] for r in mt_rows], [float(r["eval_2024_rmse"]) for r in mt_rows], color="#2b6cb0")
        ax.set_ylabel("2024 Temperature RMSE (deg C)")
        ax.set_title("Multi-Task Joint Loss Ratios vs Single-Task Spatiotemporal Temperature")
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[24]))
    if _want(25):
        fig, ax = plt.subplots(figsize=(8.5, 4.0))
        ax.bar([r["label"] for r in mt_rows], [float(r["eval_2024_ap"]) for r in mt_rows], color="#2c7a7b")
        ax.set_ylabel("2024 Precipitation AP")
        ax.set_title("Multi-Task Joint Loss Ratios vs Single-Task Spatiotemporal Precipitation")
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[25]))
    if _want(26):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
        mt_only = [r for r in mt_rows if r.get("temp_shared_grad_norm") is not None]
        labels_m = [r["label"] for r in mt_only]
        x = np.arange(len(labels_m))
        ax1.bar(x - 0.18, [float(r["temp_shared_grad_norm"]) for r in mt_only], 0.35, label="Temp Grad Norm", color="#dd6b20")
        ax1.bar(x + 0.18, [float(r["rain_shared_grad_norm"]) for r in mt_only], 0.35, label="Rain Grad Norm", color="#2c7a7b")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels_m, rotation=15, fontsize=8.3)
        ax1.set_ylabel("Shared Encoder Grad L2 Norm")
        ax1.set_title("Task Gradient Magnitudes")
        ax1.legend()
        ax1.grid(axis="y", alpha=0.3)
        ax2.bar(labels_m, [float(r["shared_grad_cosine_similarity"]) for r in mt_only], color="#6b46c1")
        ax2.axhline(0.0, color="#c53030", linestyle="--")
        ax2.set_ylabel("Shared Gradient Cosine Similarity")
        ax2.set_title("Cross-Task Gradient Alignment")
        ax2.tick_params(axis="x", rotation=15)
        ax2.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[26]))

    # 28: Frozen Ensemble Weights & Gains
    if _want(27):
        ens = payload["ensemble_summary"]
        w_dict = ens["regression"]["constrained_weights"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
        ax1.barh(list(w_dict.keys()), list(w_dict.values()), color="#2b6cb0")
        ax1.set_xlabel("Frozen 2023 Simplex Weight")
        ax1.set_title("2023-Fitted Regression Ensemble Weights")
        ax1.grid(axis="x", alpha=0.3)
        comp_rows = ens["comparison_rows"]
        ax2.bar([r["label"] for r in comp_rows if r["task"] == "regression"], [float(r["eval_2024_metric"]) for r in comp_rows if r["task"] == "regression"], color="#2f855a")
        ax2.set_ylabel("2024 RMSE (deg C)")
        ax2.set_title("Frozen Ensembles vs Best Single Model")
        ax2.tick_params(axis="x", rotation=18)
        ax2.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[27]))

    # 29 & 30: Unified Leaderboards (Task 03–15)
    for fig_i, key, col, ttl, xlab, _c_hex in (
        (28, "leaderboard_temp", "eval_2024_rmse", "2024 Temperature RMSE Unified Leaderboard (Tasks 07–15)", "2024 RMSE (deg C)", "#2b6cb0"),
        (29, "leaderboard_rain", "eval_2024_ap", "2024 Precipitation AP Unified Leaderboard (Tasks 05–15)", "2024 Average Precision", "#2c7a7b"),
    ):
        if _want(fig_i):
            lb = payload[key]
            fig, ax = plt.subplots(figsize=(10.0, max(4.5, 0.34 * len(lb))))
            y = np.arange(len(lb))
            cols = ["#2b6cb0" if r.get("is_task15") else "#718096" for r in lb]
            ax.barh(y, [float(r[col]) for r in lb], color=cols)
            ax.set_yticks(y)
            ax.set_yticklabels([r["short_name"] for r in lb], fontsize=8.2)
            ax.set_xlabel(xlab)
            ax.set_title(ttl)
            ax.grid(axis="x", alpha=0.3)
            generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[fig_i]))

    # 31: 2024 Temperature forecast timeseries slice
    if _want(30):
        ts = payload["sample_timeseries"]
        fig, ax = plt.subplots(figsize=(10.2, 4.0))
        hx = np.arange(len(ts["y_true"]))
        ax.plot(hx, ts["y_true"], label="Observed T+24h", color="#1a202c", linewidth=1.8)
        ax.plot(hx, ts["best_st"], label=ts["best_st_name"], color="#2b6cb0", alpha=0.9)
        ax.plot(hx, ts["ensemble"], label="Frozen Ensemble", color="#c53030", linestyle="--", alpha=0.9)
        ax.set_xlabel("Sample Hours (2024 Comparison Slice)")
        ax.set_ylabel("Temperature (deg C)")
        ax.set_title("2024 Temperature Trajectory Forecast Sample")
        ax.legend()
        ax.grid(True, alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[30]))

    # 32: PR curves
    if _want(31):
        prs = payload["pr_curves"]
        fig, ax = plt.subplots(figsize=(7.6, 4.6))
        for name, d in prs.items():
            ax.plot(d["recall"], d["precision"], label=f"{name} (AP={d['ap']:.4f})", linewidth=1.8)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("2024 Precision-Recall Curves Across Spatiotemporal Models")
        ax.legend(fontsize=8.3)
        ax.grid(True, alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[31]))

    # 33: Calibration reliability
    if _want(32):
        cal = payload["calibration_series"]
        fig, ax = plt.subplots(figsize=(6.8, 5.2))
        ax.plot([0, 1], [0, 1], linestyle="--", color="#718096", label="Perfect Calibration")
        for s in cal:
            ax.plot(s["mean_pred"], s["frac_pos"], marker="o", label=f"{s['name']} (ECE={s['ece']:.4f}, AP={s['average_precision']:.4f})")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Rain Frequency")
        ax.set_title("2024 Probability Calibration (Raw vs Frozen 2023 Platt/Isotonic)")
        ax.legend(fontsize=8.2)
        ax.grid(True, alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[32]))

    # 34: Weather regime & JJA operating points
    if _want(33):
        reg = payload["regime_rows"]
        op = payload["operating_point_rows"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
        valid_r = [r for r in reg if r.get("st_rmse") is not None]
        if valid_r:
            x = np.arange(len(valid_r))
            ax1.bar(x - 0.18, [float(r["st_rmse"]) for r in valid_r], 0.35, label="Selected ST", color="#2b6cb0")
            ax1.bar(x + 0.18, [float(r["hyb_rmse"]) for r in valid_r], 0.35, label="Selected Hybrid", color="#c05621")
            ax1.set_xticks(x)
            ax1.set_xticklabels([r["regime"] for r in valid_r], rotation=18, fontsize=8.0)
        ax1.set_ylabel("2024 RMSE (deg C)")
        ax1.set_title("Weather Regime Error Breakdown")
        ax1.legend()
        ax1.grid(axis="y", alpha=0.3)
        valid_o = [r for r in op if r.get("global_recall") is not None]
        if valid_o:
            x2 = np.arange(len(valid_o))
            ax2.bar(x2 - 0.18, [float(r["global_recall"]) for r in valid_o], 0.35, label="Global F1 Thr Recall", color="#2c7a7b")
            op_vals = [float(r["op_policy_recall"]) if r.get("op_policy_recall") is not None else 0.0 for r in valid_o]
            ax2.bar(x2 + 0.18, op_vals, 0.35, label="Policy Thr Recall", color="#dd6b20")
            ax2.set_xticks(x2)
            ax2.set_xticklabels([r["stratum"] for r in valid_o], rotation=18, fontsize=8.0)
        ax2.set_ylabel("Recall")
        ax2.set_title("Stratum & Summer (JJA) Operating Points")
        ax2.legend()
        ax2.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[33]))

    # 35: Precipitation event intensity diagnostics
    if _want(34):
        ev = payload["precip_intensity_rows"]
        fig, ax = plt.subplots(figsize=(8.2, 4.0))
        valid_e = [r for r in ev if r.get("recall") is not None]
        if valid_e:
            ax.bar([r["bucket"] for r in valid_e], [float(r["recall"]) for r in valid_e], color="#2c7a7b")
        ax.set_ylabel("2024 Recall at Frozen 2023 Threshold")
        ax.set_title("Precipitation Hit Rate by 24h Accumulated Rain Intensity Bucket")
        ax.grid(axis="y", alpha=0.3)
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[34]))

    # 36: Spatiotemporal occlusion & channel saliency
    if _want(35):
        att = payload["spatiotemporal_explainability"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
        sp_occ = att["spatial_ring_occlusion"]
        ax1.bar([r["ring"] for r in sp_occ], [float(r["delta_rmse"]) for r in sp_occ], color="#2b6cb0")
        ax1.set_ylabel("Delta RMSE When Masked")
        ax1.set_title("Spatial Annulus Occlusion Sensitivity (2024 Dev/Eval Sample)")
        ax1.grid(axis="y", alpha=0.3)
        ch_sal = att["top_channels"]
        ax2.barh([r["channel"] for r in ch_sal], [float(r["grad_norm"]) for r in ch_sal], color="#dd6b20")
        ax2.set_xlabel("Input Gradient L2 Norm")
        ax2.set_title("Channel Saliency Attribution (Note: Association != Causality)")
        ax2.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[35]))

    # 37: Paired block bootstrap (24h & 168h)
    if _want(36):
        boots = [b for b in payload["bootstrap_comparisons"] if b.get("ci_95_low") is not None and b.get("ci_95_high") is not None]
        if not boots:
            boots = [{"label": "No contiguous blocks", "point_diff_a_minus_b": 0.0, "ci_95_low": 0.0, "ci_95_high": 0.0}]
        y = np.arange(len(boots))
        pts = [float(b["point_diff_a_minus_b"]) for b in boots]
        lo = [float(b["point_diff_a_minus_b"]) - float(b["ci_95_low"]) for b in boots]
        hi = [float(b["ci_95_high"]) - float(b["point_diff_a_minus_b"]) for b in boots]
        fig, ax = plt.subplots(figsize=(10.5, max(4.2, 0.42 * len(boots))))
        ax.errorbar(pts, y, xerr=[lo, hi], fmt="o", color="#2b6cb0", ecolor="#1a365d", capsize=4)
        ax.axvline(0.0, color="#c53030", linestyle="--", linewidth=1.2)
        ax.set_yticks(y)
        ax.set_yticklabels([b["label"] for b in boots], fontsize=8.0)
        ax.set_xlabel("Paired Difference (A - B) with 95% Timestamped Block Bootstrap CI")
        ax.set_title("2024 Paired Temporal Block Bootstrap (24h & 168h Contiguous Blocks)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[36]))

    # 38: Seed stability & runtime benchmarks
    if _want(37):
        rt = payload["runtime_rows"][:14]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, max(4.2, 0.36 * len(rt))))
        y = np.arange(len(rt))
        fit_vals = [float(r["original_fit_sec"]) if (r.get("original_fit_sec") is not None and np.isfinite(float(r["original_fit_sec"]))) else 0.0 for r in rt]
        ax1.barh(y, fit_vals, color="#2b6cb0")
        ax1.set_yticks(y)
        ax1.set_yticklabels([r["model"] for r in rt], fontsize=8.0)
        ax1.set_xlabel("Training Wall Time (s)")
        ax1.set_title("Measured Training Runtime")
        ax1.grid(axis="x", alpha=0.3)
        ax2.barh(y, [float(r["infer_ms_per_1k"] or 0.0) for r in rt], color="#dd6b20")
        ax2.set_yticks(y)
        ax2.set_yticklabels(["" for _ in rt])
        ax2.set_xlabel("Eval Inference (ms per 1,000 samples)")
        ax2.set_title("CPU Inference Latency")
        ax2.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK15_FIGURE_FILES[37]))

    return generated


def regenerate_spatiotemporal_figures_from_reports(reports_dir: Path) -> list[str]:
    """Regenerate all 38 Task 15 figures strictly from persisted figure-payload.json without training."""
    payload_path = reports_dir / "figure-payload.json"
    if not payload_path.exists():
        raise FileNotFoundError(f"Cannot regenerate figures: missing {payload_path}")
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    return generate_spatiotemporal_figures(payload, reports_dir / "figures")
