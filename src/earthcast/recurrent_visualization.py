"""Reproducible visualizations for Task 13 Recurrent, LSTM, GRU, and Temporal Weather Forecasting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

TASK13_FIGURE_FILES: tuple[str, ...] = (
    "01_bptt_gradient_flow_diagram.png",
    "02_custom_vs_pytorch_recurrent_parity.png",
    "03_rnn_lstm_gru_gate_diagrams.png",
    "04_vanishing_exploding_gradients_by_length.png",
    "05_gradient_norm_by_timestep_and_init.png",
    "06_truncated_vs_full_bptt_comparison.png",
    "07_synthetic_order_sensitivity_and_delay.png",
    "08_synthetic_nonlinear_ar_and_periodic.png",
    "09_recurrent_architecture_overview.png",
    "10_hybrid_recurrent_mlp_architecture.png",
    "11_temporal_sequence_window_example.png",
    "12_temperature_lookback_ablation.png",
    "13_precipitation_lookback_ablation.png",
    "14_rnn_lstm_gru_architecture_comparison.png",
    "15_temporal_aggregation_comparison.png",
    "16_center_vs_regional_summary_sequence.png",
    "17_temperature_recurrent_training_curves.png",
    "18_precipitation_recurrent_training_curves.png",
    "19_temperature_model_leaderboard.png",
    "20_precipitation_model_leaderboard.png",
    "21_temperature_forecast_timeseries.png",
    "22_precipitation_pr_curves.png",
    "23_probability_calibration_reliability.png",
    "24_temporal_lag_saliency_profile.png",
    "25_temporal_occlusion_sensitivity.png",
    "26_variable_channel_permutation_ablation.png",
    "27_lstm_gru_gate_distributions.png",
    "28_diurnal_phase_and_lag_patterns.png",
    "29_weather_regime_errors.png",
    "30_summer_rain_detection.png",
    "31_hybrid_temporal_tabular_comparison.png",
    "32_paired_metric_uncertainty_bootstrap.png",
    "33_seed_stability_comparison.png",
    "34_training_inference_runtime_cost.png",
)


def _save(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _draw_box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, fc: str, ec: str = "#222222", fs: int = 8) -> None:
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=fc, edgecolor=ec, linewidth=1.3)
    ax.add_patch(box)
    ax.text(x + w / 2.0, y + h / 2.0, text, ha="center", va="center", fontsize=fs, fontweight="bold", color="#111111")


def _plot_fig_01(payload: dict[str, Any], fig_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    xs = [1.0, 3.2, 5.4, 7.6]
    labels = ["t - 3", "t - 2", "t - 1", "t (Origin)"]
    for idx, (xv, lb) in enumerate(zip(xs, labels)):
        _draw_box(ax, xv, 0.35, 1.35, 0.7, f"Input\nx[{lb}]", "#dce8f5")
        _draw_box(ax, xv, 1.75, 1.35, 0.85, f"Cell\nh_{idx+1}", "#fde6cc")
        ax.annotate("", xy=(xv + 0.675, 1.75), xytext=(xv + 0.675, 1.05), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#1f4e79"})
        if idx < 3:
            # Forward state arrow
            ax.annotate("", xy=(xs[idx + 1], 2.28), xytext=(xv + 1.35, 2.28), arrowprops={"arrowstyle": "->", "lw": 1.8, "color": "#2f5597"})
            # Reverse BPTT gradient arrow
            ax.annotate("", xy=(xv + 1.35, 1.98), xytext=(xs[idx + 1], 1.98), arrowprops={"arrowstyle": "->", "lw": 1.6, "ls": "--", "color": "#c0392b"})
    _draw_box(ax, 7.6, 3.05, 1.35, 0.65, "Loss / Head\ny_hat(t+24h)", "#e2f0d9")
    ax.annotate("", xy=(8.275, 3.05), xytext=(8.275, 2.60), arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#2e7d32"})
    ax.text(4.8, 3.65, "Unrolled Computational Graph & Backpropagation Through Time (BPTT)", ha="center", fontsize=11, fontweight="bold")
    ax.text(4.8, 2.75, "Solid blue: forward hidden state   |   Dashed red: shared-weight BPTT gradients", ha="center", fontsize=9, color="#333333")
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[0])


def _plot_fig_02(payload: dict[str, Any], fig_dir: Path) -> str:
    pt = payload["pytorch_parity"]
    rows = pt["checks"]
    labels = [r["name"] for r in rows]
    fwd = [max(1e-17, float(r["fwd_max_diff"])) for r in rows]
    bwd = [max(1e-17, float(r["grad_max_diff"])) for r in rows]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    ax.bar(x - 0.18, fwd, width=0.35, label="Forward Max |Diff|", color="#2b6cb0")
    ax.bar(x + 0.18, bwd, width=0.35, label="Gradient Max |Diff|", color="#dd6b20")
    ax.axhline(1e-12, color="#c53030", linestyle="--", linewidth=1.2, label="float64 Strict Threshold (1e-12)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Absolute Difference (log scale)")
    ax.set_title("Custom NumPy Autodiff vs PyTorch Reference Parity (float64)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[1])


def _plot_fig_03(payload: dict[str, Any], fig_dir: Path) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    panels = [
        ("Vanilla RNN", [("x_t, h_{t-1}", "#dce8f5"), ("tanh(W_x x_t + W_h h + b)", "#fde6cc"), ("h_t", "#e2f0d9")]),
        ("LSTM (i, f, g, o)", [("x_t, h_{t-1}, c_{t-1}", "#dce8f5"), ("Forget f_t / Input i_t\nCand g_t / Output o_t", "#fce4d6"), ("c_t = f*c + i*g\nh_t = o*tanh(c_t)", "#e2f0d9")]),
        ("GRU (r, z, n)", [("x_t, h_{t-1}", "#dce8f5"), ("Reset r_t / Update z_t\nNew n_t (r * Wh)", "#fff2cc"), ("h_t = (1-z)*n + z*h", "#e2f0d9")]),
    ]
    for ax, (title, steps) in zip(axes, panels):
        ax.set_xlim(0, 4)
        ax.set_ylim(0, 4.2)
        ax.axis("off")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ys = [0.4, 1.7, 3.0]
        for idx, (y0, (txt, col)) in enumerate(zip(ys, steps)):
            _draw_box(ax, 0.35, y0, 3.3, 0.82, txt, col, fs=8)
            if idx < 2:
                ax.annotate("", xy=(2.0, ys[idx + 1]), xytext=(2.0, y0 + 0.82), arrowprops={"arrowstyle": "->", "lw": 1.5})
    fig.suptitle("EarthCast Custom Recurrent Cell Formulations (Batch-First Semantics)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[2])


def _plot_fig_04(payload: dict[str, Any], fig_dir: Path) -> str:
    gf = payload["gradient_flow"]
    lengths = gf["lengths"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    for key, lbl, col in (
        ("rnn_xavier", "Vanilla RNN (Xavier)", "#c53030"),
        ("rnn_orth", "Vanilla RNN (Orthogonal)", "#dd6b20"),
        ("lstm", "LSTM (Orth + ForgetBias=1)", "#2b6cb0"),
        ("gru", "GRU (Orthogonal)", "#2f855a"),
    ):
        vals = [max(1e-12, float(v)) for v in gf["series"][key]["earliest_to_latest_ratio"]]
        ax1.plot(lengths, vals, marker="o", linewidth=2.0, label=lbl, color=col)
        hnorm = [float(v) for v in gf["series"][key]["final_h_norm"]]
        ax2.plot(lengths, hnorm, marker="s", linewidth=2.0, label=lbl, color=col)
    ax1.set_yscale("log")
    ax1.set_title("Earliest / Latest Timestep Input Gradient Ratio")
    ax1.set_xlabel("Sequence Length L (hours)")
    ax1.set_ylabel("||dL/dx_0|| / ||dL/dx_{L-1}||")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.set_title("Final Hidden-State Norm ||h_n|| vs Horizon Length")
    ax2.set_xlabel("Sequence Length L (hours)")
    ax2.set_ylabel("||h_n|| (mean Frobenius norm)")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[3])


def _plot_fig_05(payload: dict[str, Any], fig_dir: Path) -> str:
    prof = payload["gradient_flow"]["timestep_profile_72h"]
    ts = np.arange(len(prof["rnn_orth"]))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, lbl, col in (
        ("rnn_xavier", "RNN Xavier (L=72)", "#c53030"),
        ("rnn_orth", "RNN Orthogonal (L=72)", "#dd6b20"),
        ("lstm", "LSTM (L=72)", "#2b6cb0"),
        ("gru", "GRU (L=72)", "#2f855a"),
    ):
        ax.plot(ts, [max(1e-12, float(v)) for v in prof[k]], label=lbl, color=col, linewidth=1.8)
    ax.set_yscale("log")
    ax.set_xlabel("Timestep t (0 = oldest, 71 = forecast origin)")
    ax.set_ylabel("Input Gradient Norm ||dL/dx_t||")
    ax.set_title("Backpropagated Gradient Norm Across 72-Hour Sequence")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[4])


def _plot_fig_06(payload: dict[str, Any], fig_dir: Path) -> str:
    tb = payload["truncated_bptt_diag"]
    ts = np.arange(len(tb["full_grad_x"]))
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    ax.plot(ts, [max(1e-15, float(v)) for v in tb["full_grad_x"]], marker="o", label="Full BPTT (exact horizon)", color="#2b6cb0")
    ax.plot(ts, [max(1e-15, float(v)) for v in tb["tbptt_grad_x"]], marker="s", linestyle="--", label=f"Truncated BPTT (k={tb['truncate_steps']})", color="#c53030")
    ax.axvline(len(ts) - tb["truncate_steps"] - 0.5, color="#444444", linestyle=":", label="Truncation Detach Boundary")
    ax.set_yscale("log")
    ax.set_xlabel("Timestep t")
    ax.set_ylabel("Input Gradient Norm ||dL/dx_t||")
    ax.set_title("Truncated vs Full BPTT Gradient Cutoff (Forward States Identical)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[5])


def _plot_fig_07(payload: dict[str, Any], fig_dir: Path) -> str:
    syn = payload["synthetic_experiments"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ord_rows = syn["order_classification"]
    names = [r["model"] for r in ord_rows]
    accs = [float(r["eval_accuracy"]) * 100.0 for r in ord_rows]
    ax1.bar(names, accs, color=["#718096", "#dd6b20", "#2b6cb0", "#2f855a"])
    ax1.axhline(50.0, color="#c53030", linestyle="--", linewidth=1.0, label="Chance (50%)")
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Evaluation Accuracy (%)")
    ax1.set_title("Exp A: Order-Sensitive Sequence Classification")
    ax1.tick_params(axis="x", rotation=18)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    del_rows = syn["delayed_retrieval"]
    delays = [r["delay"] for r in del_rows]
    for m_k, lbl, col in (("mlp", "Flattened MLP", "#718096"), ("rnn", "Vanilla RNN", "#dd6b20"), ("lstm", "LSTM", "#2b6cb0"), ("gru", "GRU", "#2f855a")):
        ax2.plot(delays, [float(r[f"{m_k}_rmse"]) for r in del_rows], marker="o", linewidth=2.0, label=lbl, color=col)
    ax2.set_xlabel("Signal Delay (steps back from origin)")
    ax2.set_ylabel("Evaluation RMSE")
    ax2.set_title("Exp B & E: Delayed Information Retrieval Across Gaps")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[6])


def _plot_fig_08(payload: dict[str, Any], fig_dir: Path) -> str:
    syn = payload["synthetic_experiments"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, title in (
        (ax1, "nonlinear_ar", "Exp C: Nonlinear Autoregressive RMSE"),
        (ax2, "periodic_wave", "Exp D: Periodic Diurnal+Synoptic Wave RMSE"),
    ):
        rows = syn[key]
        ms = [r["model"] for r in rows]
        vals = [float(r["eval_rmse"]) for r in rows]
        ax.barh(ms, vals, color="#2b6cb0")
        ax.invert_yaxis()
        ax.set_xlabel("Evaluation RMSE (lower is better)")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[7])


def _plot_fig_09(payload: dict[str, Any], fig_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")
    stages = [
        (0.3, "Causal Sequence\nX[t-L+1 : t+1]\n(B, L, F)", "#dce8f5"),
        (2.7, "Recurrent Encoder\nRNN / LSTM / GRU\n(1-2 layers, Orth)", "#fce4d6"),
        (5.2, "Temporal Pool\nLast / Mean /\nLast+Mean + LN", "#fff2cc"),
        (7.7, "Prediction Head\nDense -> 1 logit/degC\n(t + 24h)", "#e2f0d9"),
    ]
    for i, (xv, txt, col) in enumerate(stages):
        _draw_box(ax, xv, 0.75, 2.0, 1.35, txt, col, fs=8.5)
        if i < len(stages) - 1:
            ax.annotate("", xy=(stages[i + 1][0], 1.42), xytext=(xv + 2.0, 1.42), arrowprops={"arrowstyle": "->", "lw": 1.8})
    ax.set_title("Sequence-to-One Recurrent Weather Forecasting Architecture", fontsize=11, fontweight="bold")
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[8])


def _plot_fig_10(payload: dict[str, Any], fig_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    _draw_box(ax, 0.3, 2.45, 2.2, 1.0, "Temporal Seq\n(B, L, 11 or 37)", "#dce8f5")
    _draw_box(ax, 3.1, 2.45, 2.2, 1.0, "GRU/LSTM Branch\n-> z_seq (32D)", "#fce4d6")
    _draw_box(ax, 0.3, 0.55, 2.2, 1.0, "Historical Tabular\n(B, 19F/87F/140F)", "#e8eef5")
    _draw_box(ax, 3.1, 0.55, 2.2, 1.0, "Tabular MLP Branch\n-> z_tab (32D)", "#fff2cc")
    _draw_box(ax, 6.0, 1.5, 1.6, 1.0, "Concat\n[z_seq, z_tab]\n(64D)", "#ead1dc")
    _draw_box(ax, 8.1, 1.5, 1.6, 1.0, "Fusion Head\nT(t+24h) or\nRain Logit", "#e2f0d9")
    ax.annotate("", xy=(3.1, 2.95), xytext=(2.5, 2.95), arrowprops={"arrowstyle": "->", "lw": 1.6})
    ax.annotate("", xy=(3.1, 1.05), xytext=(2.5, 1.05), arrowprops={"arrowstyle": "->", "lw": 1.6})
    ax.annotate("", xy=(6.0, 2.2), xytext=(5.3, 2.95), arrowprops={"arrowstyle": "->", "lw": 1.6})
    ax.annotate("", xy=(6.0, 1.8), xytext=(5.3, 1.05), arrowprops={"arrowstyle": "->", "lw": 1.6})
    ax.annotate("", xy=(8.1, 2.0), xytext=(7.6, 2.0), arrowprops={"arrowstyle": "->", "lw": 1.6})
    ax.set_title("Hybrid Temporal Recurrent + Tabular MLP Architecture", fontsize=11, fontweight="bold")
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[9])


def _plot_fig_11(payload: dict[str, Any], fig_dir: Path) -> str:
    demo = payload["sequence_demo"]
    lags = np.asarray(demo["lags"], dtype=np.int64)
    fig, ax = plt.subplots(figsize=(10, 4.0))
    ax.plot(lags, demo["temp_z"], marker="o", markersize=3.5, label="Center temp_2m (z)", color="#c53030", linewidth=1.8)
    ax.plot(lags, demo["mslp_z"], marker="s", markersize=3.5, label="Center mslp (z)", color="#2b6cb0", linewidth=1.6)
    ax.bar(lags, demo["precip_z"], alpha=0.35, color="#2f855a", label="Regional precip_mean (z)")
    ax.axvline(0, color="#111111", linestyle="--", linewidth=1.3, label="Forecast Origin t (no t+1..t+24 leakage)")
    ax.set_xlabel("Relative Lag (hours from forecast origin t)")
    ax.set_ylabel("Train-Standardized Value")
    ax.set_title("Example Causal 72-Hour Meteorological Sequence Window")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[10])


def _plot_lookback(rows: list[dict[str, Any]], metric_dev: str, metric_eval: str, ylabel: str, title: str, out_p: Path) -> str:
    ls = [int(r["lookback"]) for r in rows]
    dv = [float(r[metric_dev]) for r in rows]
    ev = [float(r[metric_eval]) for r in rows]
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    ax.plot(range(len(ls)), dv, marker="o", linewidth=2.0, label="2023 Development", color="#2b6cb0")
    ax.plot(range(len(ls)), ev, marker="s", linewidth=2.0, label="2024 Internal Comparison", color="#dd6b20")
    ax.set_xticks(range(len(ls)))
    ax.set_xticklabels([f"{L}h" for L in ls])
    ax.set_xlabel("Causal Lookback Window Length L (hours)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    return _save(fig, out_p)


def _plot_fig_14(payload: dict[str, Any], fig_dir: Path) -> str:
    comp = payload["family_comparison"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    r_rows = comp["temperature"]
    x = np.arange(len(r_rows))
    ax1.bar(x - 0.18, [r["dev_rmse"] for r in r_rows], width=0.35, label="2023 Dev", color="#2b6cb0")
    ax1.bar(x + 0.18, [r["eval_rmse"] for r in r_rows], width=0.35, label="2024 Eval", color="#dd6b20")
    ax1.set_xticks(x)
    ax1.set_xticklabels([r["name"] for r in r_rows], rotation=22, ha="right", fontsize=8)
    ax1.set_ylabel("Temperature RMSE (°C)")
    ax1.set_title("Matched-Info Temperature Family Comparison")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    c_rows = comp["precipitation"]
    x2 = np.arange(len(c_rows))
    ax2.bar(x2 - 0.18, [r["dev_ap"] for r in c_rows], width=0.35, label="2023 Dev", color="#2f855a")
    ax2.bar(x2 + 0.18, [r["eval_ap"] for r in c_rows], width=0.35, label="2024 Eval", color="#805ad5")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([r["name"] for r in c_rows], rotation=22, ha="right", fontsize=8)
    ax2.set_ylabel("Precipitation Average Precision")
    ax2.set_title("Matched-Info Precipitation Family Comparison")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[13])


def _plot_fig_15(payload: dict[str, Any], fig_dir: Path) -> str:
    agg = payload["aggregation_ablation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.0))
    t_rows = agg["temperature"]
    ax1.bar([r["aggregation"] for r in t_rows], [r["eval_rmse"] for r in t_rows], color="#2b6cb0")
    ax1.set_ylabel("2024 Temp RMSE (°C)")
    ax1.set_title("Temporal Aggregation: Temperature")
    ax1.grid(axis="y", alpha=0.3)
    p_rows = agg["precipitation"]
    ax2.bar([r["aggregation"] for r in p_rows], [r["eval_ap"] for r in p_rows], color="#2f855a")
    ax2.set_ylabel("2024 Rain AP")
    ax2.set_title("Temporal Aggregation: Precipitation")
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[14])


def _plot_fig_16(payload: dict[str, Any], fig_dir: Path) -> str:
    rep = payload["representation_comparison"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ax1.bar([r["label"] for r in rep["temperature"]], [r["eval_rmse"] for r in rep["temperature"]], color=["#718096", "#2b6cb0", "#2c5282", "#3182ce"])
    ax1.tick_params(axis="x", rotation=18)
    ax1.set_ylabel("2024 Temp RMSE (°C)")
    ax1.set_title("Temporal Representation Comparison (Temperature)")
    ax1.grid(axis="y", alpha=0.3)
    ax2.bar([r["label"] for r in rep["precipitation"]], [r["eval_ap"] for r in rep["precipitation"]], color=["#718096", "#2f855a", "#276749", "#48bb78"])
    ax2.tick_params(axis="x", rotation=18)
    ax2.set_ylabel("2024 Rain AP")
    ax2.set_title("Temporal Representation Comparison (Precipitation)")
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[15])


def _plot_training_curves(curves: dict[str, list[dict[str, Any]]], metric_key: str, ylabel: str, title: str, out_p: Path) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for cid, hist in curves.items():
        eps = [h["epoch"] for h in hist]
        ax1.plot(eps, [h["train_loss"] for h in hist], linestyle="-", label=f"{cid} (tr)")
        ax1.plot(eps, [h["dev_loss"] for h in hist], linestyle="--", label=f"{cid} (dv)")
        ax2.plot(eps, [h[metric_key] for h in hist], marker="o", markersize=3.5, label=cid)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title(f"{title} — Train vs 2023 Dev Loss")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=7)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel(ylabel)
    ax2.set_title(f"{title} — 2023 Dev Metric Trajectory")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.5)
    fig.tight_layout()
    return _save(fig, out_p)


def _plot_leaderboard(rows: list[dict[str, Any]], metric: str, xlabel: str, title: str, out_p: Path, *, highlight_prefixes: tuple[str, ...]) -> str:
    top = rows[:14]
    names = [r["model_name"] for r in top]
    vals = [float(r[metric]) for r in top]
    cols = ["#dd6b20" if any(n.startswith(p) for p in highlight_prefixes) else "#4a5568" for n in names]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.barh(np.arange(len(names)), vals, color=cols)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return _save(fig, out_p)


def _plot_fig_21(payload: dict[str, Any], fig_dir: Path) -> str:
    ts = payload["temp_timeseries"]
    hrs = ts["hours"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(hrs, ts["observed"], color="#111111", linewidth=1.8, label="Observed T(t+24h)")
    ax.plot(hrs, ts["recurrent"], color="#2b6cb0", linewidth=1.5, linestyle="-", label=f"Selected Recurrent ({ts['recurrent_label']})")
    ax.plot(hrs, ts["hybrid"], color="#dd6b20", linewidth=1.4, linestyle="--", label=f"Selected Hybrid ({ts['hybrid_label']})")
    ax.set_xlabel("2024 Forecast Hour Index")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("2024 Internal Comparison Sample Temperature Forecast Trajectory")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[20])


def _plot_fig_22(payload: dict[str, Any], fig_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for name, curve in payload["pr_curves"].items():
        ax.plot(curve["recall"], curve["precision"], linewidth=1.9, label=f"{name} (AP={curve['ap']:.4f})")
    ax.axhline(float(payload["eval_positive_rate"]), color="#555555", linestyle=":", label=f"Prevalence ({payload['eval_positive_rate']:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("2024 Precipitation Precision-Recall Curves")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[21])


def _plot_fig_23(payload: dict[str, Any], fig_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect Calibration")
    for s in payload["calibration_series"]:
        ax.plot(s["mean_pred"], s["frac_pos"], marker="o", linewidth=1.8, label=f"{s['name']} (ECE={s['ece']:.4f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Frequency")
    ax.set_title("2024 Probability Calibration (2023-Fitted Calibrators)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, fig_dir / TASK13_FIGURE_FILES[22])


def _plot_fig_24_25_26(payload: dict[str, Any], fig_dir: Path) -> list[str]:
    exp = payload["explainability"]
    paths = []

    # 24: Lag saliency
    fig, ax = plt.subplots(figsize=(9.5, 4.0))
    lags = exp["lags"]
    ax.plot(lags, exp["temp_lag_saliency"], marker="o", linewidth=1.8, label="Temperature Saliency", color="#c53030")
    ax.plot(lags, exp["rain_lag_saliency"], marker="s", linewidth=1.8, label="Precipitation Saliency", color="#2b6cb0")
    ax.set_xlabel("Relative Lag (hours)")
    ax.set_ylabel("Mean |dPrediction / dx_t|")
    ax.set_title("Post-Hoc Temporal Input-Gradient Saliency Profile by Lag")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    paths.append(_save(fig, fig_dir / TASK13_FIGURE_FILES[23]))

    # 25: Window occlusion by lag band
    bands = exp["occlusion_bands"]
    labels = [b["band"] for b in bands]
    np.arange(len(labels))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    ax1.bar(labels, [b["delta_rmse"] for b in bands], color="#dd6b20")
    ax1.set_ylabel("RMSE Increase (+°C)")
    ax1.set_title("Lag-Band Occlusion Sensitivity (Temperature)")
    ax1.tick_params(axis="x", rotation=18)
    ax1.grid(axis="y", alpha=0.3)
    ax2.bar(labels, [-float(b["delta_ap"]) for b in bands], color="#2b6cb0")
    ax2.set_ylabel("AP Drop (-ΔAP)")
    ax2.set_title("Lag-Band Occlusion Sensitivity (Precipitation)")
    ax2.tick_params(axis="x", rotation=18)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    paths.append(_save(fig, fig_dir / TASK13_FIGURE_FILES[24]))

    # 26: Channel permutation ablation
    ch_rows = exp["channel_ablation"][:12]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ax1.barh([r["channel"] for r in ch_rows], [r["delta_rmse"] for r in ch_rows], color="#dd6b20")
    ax1.invert_yaxis()
    ax1.set_xlabel("RMSE Degradation (+°C)")
    ax1.set_title("Top Channel Sequence Ablations (Temp)")
    ax1.grid(axis="x", alpha=0.3)
    ax2.barh([r["channel"] for r in ch_rows], [-float(r["delta_ap"]) for r in ch_rows], color="#2b6cb0")
    ax2.invert_yaxis()
    ax2.set_xlabel("AP Drop (-ΔAP)")
    ax2.set_title("Top Channel Sequence Ablations (Rain)")
    ax2.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    paths.append(_save(fig, fig_dir / TASK13_FIGURE_FILES[25]))
    return paths


def _plot_fig_27_28(payload: dict[str, Any], fig_dir: Path) -> list[str]:
    paths = []
    # 27: LSTM / GRU gate means across time
    gd = payload["gate_diagnostics"]
    lags = gd["lags"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.1))
    ax1.plot(lags, gd["lstm_input_gate_mean"], label="Input gate (i_t)", color="#2f855a")
    ax1.plot(lags, gd["lstm_forget_gate_mean"], label="Forget gate (f_t)", color="#2b6cb0")
    ax1.plot(lags, gd["lstm_output_gate_mean"], label="Output gate (o_t)", color="#dd6b20")
    ax1.set_title("LSTM Mean Gate Activations Across Lookback Window")
    ax1.set_xlabel("Lag (hours)")
    ax1.set_ylabel("Mean Gate Value")
    ax1.set_ylim(0, 1)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(lags, gd["gru_reset_gate_mean"], label="Reset gate (r_t)", color="#805ad5")
    ax2.plot(lags, gd["gru_update_gate_mean"], label="Update gate (z_t)", color="#c53030")
    ax2.set_title("GRU Mean Gate Activations Across Lookback Window")
    ax2.set_xlabel("Lag (hours)")
    ax2.set_ylabel("Mean Gate Value")
    ax2.set_ylim(0, 1)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    paths.append(_save(fig, fig_dir / TASK13_FIGURE_FILES[26]))

    # 28: Diurnal error profile by UTC hour
    diu = payload["diurnal_profile"]
    hrs = diu["hours_utc"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.1))
    ax1.plot(hrs, diu["rec_temp_rmse"], marker="o", label="Selected Recurrent", color="#2b6cb0")
    ax1.plot(hrs, diu["hyb_temp_rmse"], marker="s", label="Selected Hybrid", color="#dd6b20")
    ax1.set_xlabel("Origin Hour (UTC)")
    ax1.set_ylabel("2024 Temp RMSE (°C)")
    ax1.set_title("Diurnal Cycle of 24h Temperature Forecast Error")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(hrs, diu["obs_rain_rate"], marker="o", label="Observed Rain Rate", color="#111111")
    ax2.plot(hrs, diu["rec_rain_prob"], marker="s", label="Recurrent Mean Prob", color="#2f855a")
    ax2.set_xlabel("Origin Hour (UTC)")
    ax2.set_ylabel("Positive Probability / Frequency")
    ax2.set_title("Diurnal Cycle of Precipitation Frequency vs Predicted Probability")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    paths.append(_save(fig, fig_dir / TASK13_FIGURE_FILES[27]))
    return paths


def _plot_fig_29_30_31_32_33_34(payload: dict[str, Any], fig_dir: Path) -> list[str]:
    paths = []
    # 29: Weather regime errors
    reg_rows = payload["regime_rows"]
    names = [r["regime"] for r in reg_rows]
    x = np.arange(len(names))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ax1.bar(x - 0.18, [r["rec_rmse"] or 0.0 for r in reg_rows], width=0.35, label="Recurrent", color="#2b6cb0")
    ax1.bar(x + 0.18, [r["hyb_rmse"] or 0.0 for r in reg_rows], width=0.35, label="Hybrid", color="#dd6b20")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax1.set_ylabel("RMSE (°C)")
    ax1.set_title("Temperature RMSE by Task 06 Weather Regime (2024)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.bar(x - 0.18, [r["rec_ap"] or 0.0 for r in reg_rows], width=0.35, label="Recurrent", color="#2f855a")
    ax2.bar(x + 0.18, [r["hyb_ap"] or 0.0 for r in reg_rows], width=0.35, label="Hybrid", color="#805ad5")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=18, ha="right", fontsize=8.5)
    ax2.set_ylabel("Average Precision")
    ax2.set_title("Precipitation AP by Task 06 Weather Regime (2024)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    paths.append(_save(fig, fig_dir / TASK13_FIGURE_FILES[28]))

    # 30: Summer rain detection
    s_rows = payload["summer_strata_rows"]
    s_names = [r["stratum"] for r in s_rows]
    xs = np.arange(len(s_names))
    fig, ax = plt.subplots(figsize=(9.0, 4.2))
    ax.bar(xs - 0.25, [r["rec_ap"] or 0.0 for r in s_rows], width=0.25, label="Selected Recurrent AP", color="#2b6cb0")
    ax.bar(xs, [r["hyb_ap"] or 0.0 for r in s_rows], width=0.25, label="Selected Hybrid AP", color="#dd6b20")
    ax.bar(xs + 0.25, [r["rec_recall"] or 0.0 for r in s_rows], width=0.25, label="Recurrent Recall", color="#2f855a")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_names, rotation=15, ha="right")
    ax.set_ylabel("Score")
    ax.set_title("JJA & R2 Summer Rain Detection (2024 Comparison)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    paths.append(_save(fig, fig_dir / TASK13_FIGURE_FILES[29]))

    # 31: Hybrid comparison
    hy = payload["hybrid_comparison"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ax1.barh([r["name"] for r in hy["temperature"]], [r["eval_rmse"] for r in hy["temperature"]], color="#2b6cb0")
    ax1.invert_yaxis()
    ax1.set_xlabel("2024 Temp RMSE (°C)")
    ax1.set_title("Temporal vs Tabular vs Hybrid (Temp)")
    ax1.grid(axis="x", alpha=0.3)
    ax2.barh([r["name"] for r in hy["precipitation"]], [r["eval_ap"] for r in hy["precipitation"]], color="#2f855a")
    ax2.invert_yaxis()
    ax2.set_xlabel("2024 Rain AP")
    ax2.set_title("Temporal vs Tabular vs Hybrid (Rain)")
    ax2.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    paths.append(_save(fig, fig_dir / TASK13_FIGURE_FILES[30]))

    # 32: Paired bootstrap uncertainty
    boots = payload["bootstrap_comparisons"]
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    y_pos = np.arange(len(boots))
    diffs = [float(b.get("point_diff", b["bootstrap_mean_diff"])) for b in boots]
    lo = [max(0.0, float(b.get("point_diff", b["bootstrap_mean_diff"])) - float(b["ci_95_low"])) for b in boots]
    hi = [max(0.0, float(b["ci_95_high"]) - float(b.get("point_diff", b["bootstrap_mean_diff"]))) for b in boots]
    ax.errorbar(diffs, y_pos, xerr=[lo, hi], fmt="o", color="#2b6cb0", ecolor="#1a365d", capsize=4, linewidth=1.8)
    ax.axvline(0.0, color="#c53030", linestyle="--", linewidth=1.2)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([b["label"] for b in boots], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Observed Paired Difference with 95% Block Bootstrap CI")
    ax.set_title("24h & 168h Paired Temporal Block Bootstrap Intervals (2024)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    paths.append(_save(fig, fig_dir / TASK13_FIGURE_FILES[31]))

    # 33: Seed stability
    s_stab = payload["seed_stability_summary"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    tr = [r for r in s_stab if r["task"] == "regression"]
    cl = [r for r in s_stab if r["task"] == "classification"]
    if tr:
        ax1.bar([r["candidate_id"] for r in tr], [r["eval_mean"] for r in tr], yerr=[r["eval_std"] for r in tr], capsize=5, color="#2b6cb0")
        ax1.set_ylabel("2024 RMSE (°C ± 1σ)")
        ax1.set_title("Multi-Seed Stability (Temperature, Seeds 42/123/777)")
        ax1.tick_params(axis="x", rotation=18)
        ax1.grid(axis="y", alpha=0.3)
    if cl:
        ax2.bar([r["candidate_id"] for r in cl], [r["eval_mean"] for r in cl], yerr=[r["eval_std"] for r in cl], capsize=5, color="#2f855a")
        ax2.set_ylabel("2024 AP (± 1σ)")
        ax2.set_title("Multi-Seed Stability (Precipitation, Seeds 42/123/777)")
        ax2.tick_params(axis="x", rotation=18)
        ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    paths.append(_save(fig, fig_dir / TASK13_FIGURE_FILES[32]))

    # 34: Training & inference runtime cost
    r_rows = payload["runtime_rows"][:10]
    fig, ax = plt.subplots(figsize=(9.8, 4.4))
    ax.barh([r["model"] for r in r_rows], [r["fit_sec"] for r in r_rows], color="#805ad5")
    ax.invert_yaxis()
    ax.set_xlabel("Training Wall Time (seconds)")
    ax.set_title("Model Fit Wall-Time Comparison (CPU Threads Controlled)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    paths.append(_save(fig, fig_dir / TASK13_FIGURE_FILES[33]))
    return paths


def generate_recurrent_figures(
    payload: dict[str, Any],
    fig_dir: Path,
    *,
    selected_figures: list[str] | None = None,
) -> list[str]:
    """Generate all 34 Task 13 figures or a targeted subset directly from verified payload."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    builders: dict[str, Any] = {
        TASK13_FIGURE_FILES[0]: lambda: _plot_fig_01(payload, fig_dir),
        TASK13_FIGURE_FILES[1]: lambda: _plot_fig_02(payload, fig_dir),
        TASK13_FIGURE_FILES[2]: lambda: _plot_fig_03(payload, fig_dir),
        TASK13_FIGURE_FILES[3]: lambda: _plot_fig_04(payload, fig_dir),
        TASK13_FIGURE_FILES[4]: lambda: _plot_fig_05(payload, fig_dir),
        TASK13_FIGURE_FILES[5]: lambda: _plot_fig_06(payload, fig_dir),
        TASK13_FIGURE_FILES[6]: lambda: _plot_fig_07(payload, fig_dir),
        TASK13_FIGURE_FILES[7]: lambda: _plot_fig_08(payload, fig_dir),
        TASK13_FIGURE_FILES[8]: lambda: _plot_fig_09(payload, fig_dir),
        TASK13_FIGURE_FILES[9]: lambda: _plot_fig_10(payload, fig_dir),
        TASK13_FIGURE_FILES[10]: lambda: _plot_fig_11(payload, fig_dir),
        TASK13_FIGURE_FILES[11]: lambda: _plot_lookback(
            payload["lookback_ablation_temp"],
            "dev_rmse",
            "eval_rmse",
            "Temperature RMSE (°C)",
            "Causal Lookback Horizon L Ablation (GRU, Temperature)",
            fig_dir / TASK13_FIGURE_FILES[11],
        ),
        TASK13_FIGURE_FILES[12]: lambda: _plot_lookback(
            payload["lookback_ablation_rain"],
            "dev_ap",
            "eval_ap",
            "Precipitation Average Precision",
            "Causal Lookback Horizon L Ablation (GRU, Precipitation)",
            fig_dir / TASK13_FIGURE_FILES[12],
        ),
        TASK13_FIGURE_FILES[13]: lambda: _plot_fig_14(payload, fig_dir),
        TASK13_FIGURE_FILES[14]: lambda: _plot_fig_15(payload, fig_dir),
        TASK13_FIGURE_FILES[15]: lambda: _plot_fig_16(payload, fig_dir),
        TASK13_FIGURE_FILES[16]: lambda: _plot_training_curves(
            payload["training_curves"]["temperature"],
            "dev_metric",
            "2023 RMSE (°C)",
            "Temperature Recurrent Models",
            fig_dir / TASK13_FIGURE_FILES[16],
        ),
        TASK13_FIGURE_FILES[17]: lambda: _plot_training_curves(
            payload["training_curves"]["precipitation"],
            "dev_metric",
            "2023 Average Precision",
            "Precipitation Recurrent Models",
            fig_dir / TASK13_FIGURE_FILES[17],
        ),
        TASK13_FIGURE_FILES[18]: lambda: _plot_leaderboard(
            payload["leaderboards"]["temperature"],
            "eval_2024_rmse",
            "2024 Internal Comparison RMSE (°C)",
            "2024 Temperature Leaderboard (Recurrent, Hybrid & References)",
            fig_dir / TASK13_FIGURE_FILES[18],
            highlight_prefixes=("reg_",),
        ),
        TASK13_FIGURE_FILES[19]: lambda: _plot_leaderboard(
            payload["leaderboards"]["precipitation"],
            "eval_2024_ap",
            "2024 Internal Comparison Average Precision",
            "2024 Precipitation Leaderboard (Recurrent, Hybrid & References)",
            fig_dir / TASK13_FIGURE_FILES[19],
            highlight_prefixes=("cls_",),
        ),
        TASK13_FIGURE_FILES[20]: lambda: _plot_fig_21(payload, fig_dir),
        TASK13_FIGURE_FILES[21]: lambda: _plot_fig_22(payload, fig_dir),
        TASK13_FIGURE_FILES[22]: lambda: _plot_fig_23(payload, fig_dir),
    }

    target_set = set(selected_figures) if selected_figures is not None else set(TASK13_FIGURE_FILES)
    generated: list[str] = []
    for name in TASK13_FIGURE_FILES[:23]:
        if name in target_set:
            generated.append(builders[name]())

    if any(n in target_set for n in TASK13_FIGURE_FILES[23:26]):
        p24_26 = _plot_fig_24_25_26(payload, fig_dir)
        generated.extend([p for p in p24_26 if Path(p).name in target_set])
    if any(n in target_set for n in TASK13_FIGURE_FILES[26:28]):
        p27_28 = _plot_fig_27_28(payload, fig_dir)
        generated.extend([p for p in p27_28 if Path(p).name in target_set])
    if any(n in target_set for n in TASK13_FIGURE_FILES[28:34]):
        p29_34 = _plot_fig_29_30_31_32_33_34(payload, fig_dir)
        generated.extend([p for p in p29_34 if Path(p).name in target_set])
    return generated


def regenerate_recurrent_figures_from_reports(
    reports_dir: Path,
    *,
    figures: list[str] | None = None,
) -> list[str]:
    """Regenerate selected or all Task 13 figures strictly from persisted figure-payload.json."""
    payload_path = reports_dir / "figure-payload.json"
    if not payload_path.exists():
        raise FileNotFoundError(f"Persisted figure payload not found at {payload_path}")
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    out = generate_recurrent_figures(payload, reports_dir / "figures", selected_figures=figures)
    prov_path = reports_dir / "figure-regeneration-provenance.json"
    prov = {
        "source_payload": str(payload_path),
        "regenerated_figures": [Path(p).name for p in out],
        "count": len(out),
    }
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return out
