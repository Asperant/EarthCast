"""Publication-quality report-driven visualizations for EarthCast Task 14 (37 figures)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TASK14_FIGURE_FILES: tuple[str, ...] = (
    "01_scaled_dot_product_attention.png",
    "02_softmax_numerical_stability.png",
    "03_attention_gradient_verification.png",
    "04_multihead_attention_geometry.png",
    "05_attention_mask_comparison.png",
    "06_sinusoidal_positional_encoding.png",
    "07_transformer_encoder_architecture.png",
    "08_transformer_decoder_architecture.png",
    "09_pytorch_reference_agreement.png",
    "10_synthetic_content_retrieval.png",
    "11_delayed_memory_comparison.png",
    "12_positional_encoding_ablation.png",
    "13_recurrent_vs_attention_gradient_flow.png",
    "14_attention_complexity_scaling.png",
    "15_temperature_lookback_ablation.png",
    "16_precipitation_lookback_ablation.png",
    "17_attention_head_ablation.png",
    "18_encoder_depth_comparison.png",
    "19_matched_architecture_comparison.png",
    "20_temperature_training_curves.png",
    "21_precipitation_training_curves.png",
    "22_temperature_model_leaderboard.png",
    "23_precipitation_model_leaderboard.png",
    "24_temperature_forecast_timeseries.png",
    "25_precipitation_pr_curves.png",
    "26_probability_calibration.png",
    "27_attention_head_heatmaps.png",
    "28_attention_entropy.png",
    "29_attention_vs_gradient_sensitivity.png",
    "30_temporal_occlusion_analysis.png",
    "31_gru_attention_comparison.png",
    "32_transformer_hybrid_comparison.png",
    "33_weather_regime_errors.png",
    "34_summer_rain_detection.png",
    "35_seed_stability.png",
    "36_paired_metric_uncertainty.png",
    "37_training_inference_memory_cost.png",
)


def _save(fig: Any, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def _plot_arch_diagram(title: str, boxes: list[tuple[str, str]], subtitle: str, out_path: Path) -> str:
    fig, ax = plt.subplots(figsize=(10.8, 3.2))
    ax.axis("off")
    n = len(boxes)
    xs = np.linspace(0.08, 0.92, n)
    for i, (x, (lbl, col)) in enumerate(zip(xs, boxes)):
        ax.text(
            x,
            0.52,
            lbl,
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.45", "facecolor": col, "edgecolor": "#2d3748", "linewidth": 1.1},
            transform=ax.transAxes,
        )
        if i < n - 1:
            ax.annotate(
                "",
                xy=(xs[i + 1] - 0.055, 0.52),
                xytext=(x + 0.055, 0.52),
                xycoords="axes fraction",
                arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#2d3748"},
            )
    ax.text(0.5, 0.90, title, ha="center", va="center", fontsize=11.5, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.14, subtitle, ha="center", va="center", fontsize=8.8, color="#4a5568", transform=ax.transAxes)
    return _save(fig, out_path)


def _plot_group_bar(
    labels: list[str],
    series: list[tuple[str, list[float], str]],
    ylabel: str,
    title: str,
    out_path: Path,
    *,
    rotation: int = 20,
) -> str:
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    x = np.arange(len(labels))
    m = len(series)
    w = min(0.75 / max(1, m), 0.36)
    offsets = (np.arange(m) - (m - 1) / 2.0) * w
    for off, (name, vals, col) in zip(offsets, series):
        ax.bar(x + off, [0.0 if v is None else float(v) for v in vals], width=w, label=name, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=rotation, ha="right" if rotation else "center", fontsize=8.5)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return _save(fig, out_path)


def _plot_leaderboard(
    rows: list[dict[str, Any]],
    metric_key: str,
    xlabel: str,
    title: str,
    out_path: Path,
    *,
    highlight_prefixes: tuple[str, ...],
    max_rows: int = 16,
) -> str:
    sub = [r for r in rows if r.get(metric_key) is not None][:max_rows]
    sub = list(reversed(sub))
    names = [str(r["model_name"]) for r in sub]
    vals = [float(r[metric_key]) for r in sub]
    cols = ["#dd6b20" if any(n.startswith(p) for p in highlight_prefixes) else "#4a5568" for n in names]
    fig, ax = plt.subplots(figsize=(9.8, max(4.2, 0.34 * len(sub))))
    ax.barh(np.arange(len(sub)), vals, color=cols, height=0.68)
    ax.set_yticks(np.arange(len(sub)))
    ax.set_yticklabels(names, fontsize=8.4)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return _save(fig, out_path)


def generate_transformer_figures(
    payload: dict[str, Any],
    fig_dir: Path,
    *,
    selected_figures: list[str] | None = None,
) -> list[str]:
    """Render selected or all 37 Task 14 figures strictly from verified quantitative payloads."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    target_set = set(selected_figures) if selected_figures is not None else set(TASK14_FIGURE_FILES)
    generated: list[str] = []

    def _want(idx: int) -> bool:
        return TASK14_FIGURE_FILES[idx] in target_set

    # 01: Scaled dot-product attention sample heatmap
    if _want(0):
        mat = np.asarray(payload["attention_diagnostics"]["sample_head_matrix"], dtype=np.float64)
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        im = ax.imshow(mat, cmap="viridis", aspect="auto", vmin=0.0)
        fig.colorbar(im, ax=ax, label="Attention Weight")
        ax.set_xlabel("Key Timestep Index (Historical)")
        ax.set_ylabel("Query Timestep Index")
        ax.set_title("Scaled Dot-Product Attention Weights Sample (2024 Diagnostic)")
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[0]))

    # 02: Softmax numerical stability & mask invariance
    if _want(1):
        sm = payload["softmax_verification"]
        labels = ["Normal Logits", "Shift +1000", "Shift -1000", "Masked Weights=0", "LogSoftmax Diff"]
        errs = [
            max(1e-16, float(sm["pytorch_fwd_max_diff"])),
            max(1e-16, float(sm["shift_pos_1000_max_diff"])),
            max(1e-16, float(sm["shift_neg_1000_max_diff"])),
            max(1e-16, float(sm["masked_excluded_prob_max"])),
            max(1e-16, float(sm["log_softmax_fwd_max_diff"])),
        ]
        fig, ax = plt.subplots(figsize=(8.6, 4.1))
        ax.bar(np.arange(len(labels)), errs, color="#2b6cb0")
        ax.axhline(1e-12, color="#c53030", linestyle="--", label="float64 Tolerance (1e-12)")
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
        ax.set_ylabel("Absolute Error / Residual (log)")
        ax.set_title("Numerically Stable Softmax & Masking Verification (float64)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[1]))

    # 03: Attention gradient verification (Q, K, V, FD)
    if _want(2):
        av = payload["attention_verification"]
        labels = ["dOut vs PyTorch", "dQ vs PyTorch", "dK vs PyTorch", "dV vs PyTorch", "Finite Diff Max"]
        vals = [
            max(1e-16, float(av["sdpa_fwd_max_diff"])),
            max(1e-16, float(av["grad_q_max_diff"])),
            max(1e-16, float(av["grad_k_max_diff"])),
            max(1e-16, float(av["grad_v_max_diff"])),
            max(1e-16, float(av["finite_diff_max_diff"])),
        ]
        fig, ax = plt.subplots(figsize=(8.6, 4.1))
        ax.bar(np.arange(len(labels)), vals, color="#2f855a")
        ax.axhline(1e-7, color="#c53030", linestyle="--", label="FD Tolerance (1e-7)")
        ax.set_yscale("log")
        ax.set_xticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, rotation=16, ha="right", fontsize=8.5)
        ax.set_ylabel("Max Absolute Diff (log scale)")
        ax.set_title("Scaled Dot-Product Attention VJP & Finite-Difference Agreement")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[2]))

    # 04: Multi-head attention geometry diagram
    if _want(3):
        generated.append(
            _plot_arch_diagram(
                "Multi-Head Attention Head Split & Concatenation Geometry",
                [
                    ("X (B, L, d_model)", "#ebf8ff"),
                    ("W_Q, W_K, W_V\nProjections", "#bee3f8"),
                    ("Reshape & Swap\n(B, H, L, d_k)", "#fefcbf"),
                    ("Scaled Dot-Prod\n+ Mask & Softmax", "#c6f6d5"),
                    ("Concat & W_O\n(B, L, d_model)", "#fed7d7"),
                ],
                "h_dim = d_model / H; boolean masks True=allowed, False=excluded",
                fig_dir / TASK14_FIGURE_FILES[3],
            )
        )

    # 05: Attention mask comparison (bidirectional vs causal heatmaps)
    if _want(4):
        mv = payload["attention_mask_verification"]
        bi = np.asarray(mv["bidirectional_weights"], dtype=np.float64)
        ca = np.asarray(mv["causal_weights"], dtype=np.float64)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0))
        ax1.imshow(bi, cmap="Blues", vmin=0.0, vmax=max(0.5, float(ca.max())))
        ax1.set_title("Bidirectional Historical Window (Allowed)")
        ax1.set_xlabel("Key Index")
        ax1.set_ylabel("Query Index")
        im2 = ax2.imshow(ca, cmap="Blues", vmin=0.0, vmax=max(0.5, float(ca.max())))
        ax2.set_title("Causal Mask (Upper Triangle Zeroed)")
        ax2.set_xlabel("Key Index")
        ax2.set_ylabel("Query Index")
        fig.colorbar(im2, ax=[ax1, ax2], shrink=0.85, label="Attention Weight")
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[4]))

    # 06: Sinusoidal positional encoding table (forecast-relative -L+1 .. 0)
    if _want(5):
        pe_mat = np.asarray(payload["transformer_verification"]["sinusoidal_pe_preview"], dtype=np.float64)
        fig, ax = plt.subplots(figsize=(8.8, 4.1))
        im = ax.imshow(pe_mat.T, cmap="RdBu_r", aspect="auto", vmin=-1.0, vmax=1.0)
        fig.colorbar(im, ax=ax, label="PE Value")
        ax.set_xlabel("Forecast-Relative Position Index (-L+1 .. 0)")
        ax.set_ylabel("Embedding Dimension (0..d_model-1)")
        ax.set_title("Sinusoidal Positional Encoding (Origin Index Aligned at Lag 0)")
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[5]))

    # 07: Transformer encoder architecture diagram
    if _want(6):
        generated.append(
            _plot_arch_diagram(
                "EarthCast Temporal Transformer Encoder Architecture (Pre-Norm)",
                [
                    ("Seq (B, L, F)\nX[t-L+1:t+1]", "#ebf8ff"),
                    ("Linear + PE\n(B, L, d_model)", "#bee3f8"),
                    ("N x (LN -> MHA\n+ Residual)", "#fefcbf"),
                    ("N x (LN -> GELU\nFFN + Residual)", "#c6f6d5"),
                    ("Pooling -> Norm\n-> Dense Head", "#fed7d7"),
                ],
                "All inputs <= origin t; bidirectional historical self-attention introduces zero future leakage",
                fig_dir / TASK14_FIGURE_FILES[6],
            )
        )

    # 08: Transformer decoder architecture diagram
    if _want(7):
        generated.append(
            _plot_arch_diagram(
                "Transformer Decoder Block (Causal Self-Attention + Cross-Attention)",
                [
                    ("Decoder Query\n(Shifted Target)", "#ebf8ff"),
                    ("Causal Masked\nSelf-Attention", "#bee3f8"),
                    ("Encoder-Decoder\nCross-Attention", "#fefcbf"),
                    ("GELU FFN +\nResidual Norms", "#c6f6d5"),
                    ("Output Logits /\nPredictions", "#fed7d7"),
                ],
                "Used for synthetic seq2seq retrieval & cross-attention verification (not autoregressive multi-horizon)",
                fig_dir / TASK14_FIGURE_FILES[7],
            )
        )

    # 09: PyTorch float64 agreement across components & 5-step AdamW
    if _want(8):
        pcomp = payload["pytorch_reference_comparison"]
        checks = pcomp["checks"]
        labels = [c["name"] for c in checks]
        fwd = [max(1e-16, float(c["fwd_max_diff"])) for c in checks]
        bwd = [max(1e-16, float(c["grad_max_diff"])) for c in checks]
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(10.2, 4.3))
        ax.bar(x - 0.18, fwd, width=0.35, label="Forward Max |Diff|", color="#2b6cb0")
        ax.bar(x + 0.18, bwd, width=0.35, label="Gradient Max |Diff|", color="#dd6b20")
        ax.axhline(1e-11, color="#c53030", linestyle="--", label="Strict float64 Threshold (1e-11)")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.3)
        ax.set_ylabel("Max Absolute Diff (log)")
        ax.set_title("Custom NumPy Attention & Transformer vs PyTorch Parity (float64)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[8]))

    # 10: Synthetic content retrieval
    if _want(9):
        cr = payload["synthetic_experiment_results"]["content_retrieval"]
        generated.append(
            _plot_group_bar(
                [r["model"] for r in cr],
                [("Eval RMSE (lower better)", [r["eval_rmse"] for r in cr], "#2b6cb0")],
                "Test RMSE",
                "Synthetic Content-Based Key-Value Retrieval (Train != Test)",
                fig_dir / TASK14_FIGURE_FILES[9],
                rotation=18,
            )
        )

    # 11: Synthetic delayed memory comparison (L = 12, 24, 72, 168)
    if _want(10):
        dm = payload["synthetic_experiment_results"]["delayed_memory"]
        ls = [str(L) for L in dm["lengths"]]
        fig, ax = plt.subplots(figsize=(8.6, 4.2))
        for mname, col, mk in (
            ("RNN", "#c53030", "o"),
            ("LSTM", "#2b6cb0", "s"),
            ("GRU", "#2f855a", "^"),
            ("Transformer", "#805ad5", "D"),
        ):
            ax.plot(ls, dm["series"][mname], marker=mk, linewidth=2.0, label=mname, color=col)
        ax.set_xlabel("Sequence Length L (Delayed Cue Step = 0)")
        ax.set_ylabel("Evaluation RMSE (lower better)")
        ax.set_title("Synthetic Delayed Information Retrieval Across Horizons")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[10]))

    # 12: Synthetic positional encoding ablation (order sensitivity)
    if _want(11):
        oa = payload["synthetic_experiment_results"]["order_ablation"]
        generated.append(
            _plot_group_bar(
                [r["encoding"] for r in oa],
                [("Evaluation Accuracy", [r["eval_accuracy"] for r in oa], "#2f855a")],
                "Classification Accuracy",
                "Order-Sensitive Classification: Effect of Positional Encoding",
                fig_dir / TASK14_FIGURE_FILES[11],
                rotation=15,
            )
        )

    # 13: Gradient flow comparisons (RNN / LSTM / GRU / Transformer)
    if _want(12):
        gf = payload["gradient_flow_analysis"]
        lags = gf["timestep_indices"]
        fig, ax = plt.subplots(figsize=(9.0, 4.2))
        for mname, col in (
            ("Vanilla RNN", "#c53030"),
            ("LSTM", "#2b6cb0"),
            ("GRU", "#2f855a"),
            ("Transformer", "#805ad5"),
        ):
            ax.plot(lags, np.maximum(1e-16, np.asarray(gf["series_48h"][mname])), linewidth=1.9, label=mname, color=col)
        ax.set_yscale("log")
        ax.set_xlabel("Sequence Position t (L=48)")
        ax.set_ylabel("||dL / dx_t|| Frobenius Norm (log)")
        ax.set_title("Input Gradient Path Magnitude Across 48-Step History")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[12]))

    # 14: Attention complexity scaling L = 6..168
    if _want(13):
        cx = payload["memory_benchmark"]["scaling_rows"]
        ls = [str(r["seq_len"]) for r in cx]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
        ax1.plot(ls, [r["torch_attn_fwd_ms"] for r in cx], marker="o", label="PyTorch Attn Fwd+Bwd (ms)", color="#2b6cb0")
        ax1.plot(ls, [r["torch_gru_ms"] for r in cx], marker="s", label="PyTorch GRU Fwd+Bwd (ms)", color="#2f855a")
        ax1.plot(ls, [r["custom_attn_ms"] for r in cx], marker="^", label="Custom NumPy Attn (ms)", color="#dd6b20")
        ax1.set_yscale("log")
        ax1.set_xlabel("Sequence Length L")
        ax1.set_ylabel("Step Duration (ms, log)")
        ax1.set_title("Measured Attention vs GRU Step Latency")
        ax1.grid(alpha=0.3)
        ax1.legend(fontsize=8)
        ax2.plot(ls, [r["attn_score_tensor_mb_b32_h4"] for r in cx], marker="D", label="Theoretical Score (B,H,L,L) float32 MiB", color="#805ad5")
        ax2.plot(ls, [r["torch_attn_tracemalloc_mb"] for r in cx], marker="o", label="Measured Custom Tracemalloc Peak MiB", color="#c53030")
        ax2.set_xlabel("Sequence Length L")
        ax2.set_ylabel("Memory (MiB)")
        ax2.set_title("Quadratic O(L^2) Attention Score Scaling")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=8)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[13]))

    # 15 & 16: Lookback ablations (Temperature & Precipitation)
    if _want(14):
        rows = payload["lookback_ablation_temp"]
        fig, ax = plt.subplots(figsize=(8.8, 4.1))
        ls = [f"{int(r['lookback'])}h" for r in rows]
        ax.plot(ls, [r["dev_2023_rmse"] for r in rows], marker="o", label="2023 Development", color="#2b6cb0")
        ax.plot(ls, [r["eval_2024_rmse"] for r in rows], marker="s", label="2024 Internal Comparison", color="#dd6b20")
        ax.set_xlabel("Lookback Horizon L (hours, Center+Summary 37ch)")
        ax.set_ylabel("Temperature RMSE (°C)")
        ax.set_title("Transformer Temperature Lookback Ablation (Residual Target)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[14]))

    if _want(15):
        rows = payload["lookback_ablation_rain"]
        fig, ax = plt.subplots(figsize=(8.8, 4.1))
        ls = [f"{int(r['lookback'])}h" for r in rows]
        ax.plot(ls, [r["dev_2023_ap"] for r in rows], marker="o", label="2023 Development", color="#2f855a")
        ax.plot(ls, [r["eval_2024_ap"] for r in rows], marker="s", label="2024 Internal Comparison", color="#805ad5")
        ax.set_xlabel("Lookback Horizon L (hours, Center+Summary 37ch)")
        ax.set_ylabel("Precipitation Average Precision")
        ax.set_title("Transformer Precipitation Lookback Ablation")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[15]))

    # 17: Attention head ablation
    if _want(16):
        hr = payload["attention_ablation_heads"]
        generated.append(
            _plot_group_bar(
                [r["label"] for r in hr],
                [
                    ("2023 Dev RMSE", [r["dev_2023_rmse"] for r in hr], "#2b6cb0"),
                    ("2024 Eval RMSE", [r["eval_2024_rmse"] for r in hr], "#dd6b20"),
                ],
                "Temperature RMSE (°C)",
                "Attention Head Count Ablation (2023 Dev vs 2024 Eval)",
                fig_dir / TASK14_FIGURE_FILES[16],
                rotation=16,
            )
        )

    # 18: Encoder depth & masking comparison
    if _want(17):
        dr = payload["attention_ablation_depth"]
        generated.append(
            _plot_group_bar(
                [r["label"] for r in dr],
                [
                    ("2023 Dev RMSE", [r["dev_2023_rmse"] for r in dr], "#2b6cb0"),
                    ("2024 Eval RMSE", [r["eval_2024_rmse"] for r in dr], "#dd6b20"),
                ],
                "Temperature RMSE (°C)",
                "Encoder Depth, Normalization & Causal Mask Comparison",
                fig_dir / TASK14_FIGURE_FILES[17],
                rotation=18,
            )
        )

    # 19: Mandatory matched-information comparison (L=24, 37ch, same targets)
    if _want(18):
        mc = payload["matched_architecture_results"]
        m_temp = mc["temperature"]
        m_rain = mc["precipitation"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.2))
        x1 = np.arange(len(m_temp))
        ax1.bar(x1 - 0.18, [r["dev_2023_rmse"] for r in m_temp], width=0.35, label="2023 Dev", color="#2b6cb0")
        ax1.bar(x1 + 0.18, [r["eval_2024_rmse"] for r in m_temp], width=0.35, label="2024 Eval", color="#dd6b20")
        ax1.set_xticks(x1)
        ax1.set_xticklabels([r["short_name"] for r in m_temp], rotation=18, ha="right", fontsize=8.4)
        ax1.set_ylabel("Temperature RMSE (°C)")
        ax1.set_title("Matched 24h 37ch Temperature (Residual Target)")
        ax1.grid(axis="y", alpha=0.3)
        ax1.legend(fontsize=8)
        x2 = np.arange(len(m_rain))
        ax2.bar(x2 - 0.18, [r["dev_2023_ap"] for r in m_rain], width=0.35, label="2023 Dev", color="#2f855a")
        ax2.bar(x2 + 0.18, [r["eval_2024_ap"] for r in m_rain], width=0.35, label="2024 Eval", color="#805ad5")
        ax2.set_xticks(x2)
        ax2.set_xticklabels([r["short_name"] for r in m_rain], rotation=18, ha="right", fontsize=8.4)
        ax2.set_ylabel("Precipitation AP")
        ax2.set_title("Matched 24h 37ch Precipitation (Unweighted BCE)")
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=8)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[18]))

    # 20 & 21: Training curves
    for idx_tc, key_tc, ylab_tc, title_tc in (
        (19, "temperature", "2023 Dev Temperature RMSE (°C)", "Transformer & Matched Baseline Temperature Curves"),
        (20, "precipitation", "2023 Dev Precipitation AP", "Transformer & Matched Baseline Precipitation Curves"),
    ):
        if _want(idx_tc):
            fig, ax = plt.subplots(figsize=(8.8, 4.1))
            for cname, hlist in payload["training_curves"][key_tc].items():
                ep = [int(r["epoch"]) for r in hlist]
                val = [float(r["dev_metric"]) for r in hlist]
                ax.plot(ep, val, marker="o", linewidth=1.8, label=cname)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylab_tc)
            ax.set_title(title_tc)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[idx_tc]))

    # 22 & 23: Leaderboards
    if _want(21):
        generated.append(
            _plot_leaderboard(
                payload["leaderboards"]["temperature"],
                "eval_2024_rmse",
                "2024 Internal Comparison RMSE (°C)",
                "2024 Temperature Leaderboard (Transformers, GRU+Attn, Matched & History)",
                fig_dir / TASK14_FIGURE_FILES[21],
                highlight_prefixes=("reg_",),
            )
        )
    if _want(22):
        generated.append(
            _plot_leaderboard(
                payload["leaderboards"]["precipitation"],
                "eval_2024_ap",
                "2024 Internal Comparison Average Precision",
                "2024 Precipitation Leaderboard (Transformers, GRU+Attn, Matched & History)",
                fig_dir / TASK14_FIGURE_FILES[22],
                highlight_prefixes=("cls_",),
            )
        )

    # 24: Temperature forecast timeseries sample
    if _want(23):
        ts = payload["temp_timeseries"]
        fig, ax = plt.subplots(figsize=(10.0, 4.0))
        hrs = ts["hours"]
        ax.plot(hrs, ts["observed"], label="Observed T(+24h)", color="#1a202c", linewidth=1.8)
        ax.plot(hrs, ts["transformer"], label=ts["transformer_label"], color="#2b6cb0", linestyle="--", linewidth=1.5)
        ax.plot(hrs, ts["hybrid"], label=ts["hybrid_label"], color="#dd6b20", linestyle=":", linewidth=1.6)
        ax.set_xlabel("2024 Comparison Hour Offset")
        ax.set_ylabel("Temperature (°C)")
        ax.set_title("2024 Temperature Forecast Sample Time Series")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[23]))

    # 25: Precipitation PR curves
    if _want(24):
        fig, ax = plt.subplots(figsize=(6.8, 5.0))
        for cname, cdata in payload["pr_curves"].items():
            ax.plot(cdata["recall"], cdata["precision"], linewidth=1.9, label=f"{cname} (AP={cdata['ap']:.4f})")
        ax.axhline(float(payload["eval_positive_rate"]), color="#718096", linestyle="--", label="Prevalence")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("2024 Precipitation Precision-Recall Curves")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[24]))

    # 26: Probability calibration reliability
    if _want(25):
        fig, ax = plt.subplots(figsize=(6.4, 5.2))
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")
        for ser in payload["calibration_series"]:
            ax.plot(ser["mean_pred"], ser["frac_pos"], marker="o", linewidth=1.8, label=f"{ser['name']} (ECE={ser['ece']:.4f})")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Positive Frequency (2024)")
        ax.set_title("2024 Probability Calibration Reliability (2023-Fitted)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[25]))

    # 27: Attention head heatmaps across heads of selected Transformer
    if _want(26):
        heads = np.asarray(payload["attention_diagnostics"]["multihead_matrices"], dtype=np.float64)
        n_h = min(len(heads), 4)
        fig, axes = plt.subplots(1, n_h, figsize=(3.2 * n_h, 3.2))
        if n_h == 1:
            axes = [axes]
        for h_i in range(n_h):
            axes[h_i].imshow(heads[h_i], cmap="magma", aspect="auto", vmin=0.0)
            axes[h_i].set_title(f"Layer 0 Head {h_i}", fontsize=9.5)
            axes[h_i].set_xlabel("Key Step")
            if h_i == 0:
                axes[h_i].set_ylabel("Query Step")
        fig.suptitle("Selected Transformer Per-Head Attention Patterns (Diagnostic Sample)", fontsize=10.5)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[26]))

    # 28: Attention entropy by head
    if _want(27):
        ent = payload["attention_diagnostics"]["head_entropy_rows"]
        generated.append(
            _plot_group_bar(
                [r["head_label"] for r in ent],
                [
                    ("Mean Entropy (nats)", [r["mean_entropy"] for r in ent], "#805ad5"),
                    ("Last-TokenLag Concentration", [r["origin_weight_mean"] for r in ent], "#2f855a"),
                ],
                "Value (nats / weight)",
                "2024 Diagnostic Attention Entropy & Lag-0 Weight Concentration",
                fig_dir / TASK14_FIGURE_FILES[27],
                rotation=15,
            )
        )

    # 29: Attention weights vs input-gradient sensitivity by lag
    if _want(28):
        ex = payload["temporal_explainability"]
        lags = ex["lags"]
        fig, ax = plt.subplots(figsize=(8.8, 4.1))
        ax.plot(lags, ex["temp_attention_profile"], marker="o", label="Last-Token Attention Weight (Norm)", color="#805ad5")
        ax.plot(lags, ex["temp_grad_saliency_norm"], marker="s", label="Input-Gradient Saliency (Norm)", color="#c53030")
        ax.set_xlabel("Historical Lag relative to Origin (hours)")
        ax.set_ylabel("Normalized Share Across Window")
        ax.set_title("Attention Weight vs Gradient Sensitivity Profile (Not Causal Proof)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[28]))

    # 30: Temporal lag-band & head occlusion sensitivity
    if _want(29):
        oc = payload["temporal_explainability"]["occlusion_bands"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
        bands = [r["band"] for r in oc]
        ax1.bar(np.arange(len(bands)), [r["delta_rmse"] for r in oc], color="#dd6b20")
        ax1.set_xticks(np.arange(len(bands)))
        ax1.set_xticklabels(bands, rotation=16, ha="right")
        ax1.set_ylabel("RMSE Increase (+°C)")
        ax1.set_title("Lag-Band Occlusion (Temperature Transformer)")
        ax1.grid(axis="y", alpha=0.3)
        ax2.bar(np.arange(len(bands)), [-r["delta_ap"] for r in oc], color="#2b6cb0")
        ax2.set_xticks(np.arange(len(bands)))
        ax2.set_xticklabels(bands, rotation=16, ha="right")
        ax2.set_ylabel("AP Drop (-Delta AP)")
        ax2.set_title("Lag-Band Occlusion (Precipitation Transformer)")
        ax2.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[29]))

    # 31: GRU + Attention pooling vs GRU baselines
    if _want(30):
        ga = payload["recurrent_attention_results"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
        rt = ga["temperature"]
        rc = ga["precipitation"]
        ax1.bar(np.arange(len(rt)), [r["eval_2024_rmse"] for r in rt], color="#2b6cb0")
        ax1.set_xticks(np.arange(len(rt)))
        ax1.set_xticklabels([r["short_name"] for r in rt], rotation=18, ha="right", fontsize=8.4)
        ax1.set_ylabel("2024 RMSE (°C)")
        ax1.set_title("GRU Aggregation vs GRU+Attention (Temperature)")
        ax1.grid(axis="y", alpha=0.3)
        ax2.bar(np.arange(len(rc)), [r["eval_2024_ap"] for r in rc], color="#2f855a")
        ax2.set_xticks(np.arange(len(rc)))
        ax2.set_xticklabels([r["short_name"] for r in rc], rotation=18, ha="right", fontsize=8.4)
        ax2.set_ylabel("2024 AP")
        ax2.set_title("GRU Aggregation vs GRU+Attention (Precipitation)")
        ax2.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[30]))

    # 32: Transformer + Tabular MLP hybrid comparison
    if _want(31):
        hy = payload["transformer_hybrid_results"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
        ax1.barh([r["short_name"] for r in hy["temperature"]], [r["eval_2024_rmse"] for r in hy["temperature"]], color="#2b6cb0")
        ax1.set_xlabel("2024 Temperature RMSE (°C)")
        ax1.set_title("Tabular vs Transformer vs Hybrid Transformer (Temp)")
        ax1.grid(axis="x", alpha=0.3)
        ax2.barh([r["short_name"] for r in hy["precipitation"]], [r["eval_2024_ap"] for r in hy["precipitation"]], color="#2f855a")
        ax2.set_xlabel("2024 Precipitation AP")
        ax2.set_title("Tabular vs Transformer vs Hybrid Transformer (Rain)")
        ax2.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[31]))

    # 33: Weather regime errors (handle None cleanly)
    if _want(32):
        rr = payload["regime_rows"]
        generated.append(
            _plot_group_bar(
                [r["regime"] for r in rr],
                [
                    ("Selected Transformer", [r["tr_rmse"] for r in rr], "#2b6cb0"),
                    ("Selected Hybrid", [r["hyb_rmse"] for r in rr], "#dd6b20"),
                ],
                "2024 RMSE (°C)",
                "2024 Temperature Error by Task 06 Weather Regime",
                fig_dir / TASK14_FIGURE_FILES[32],
                rotation=18,
            )
        )

    # 34: Summer rain detection & 2023 operating-point tradeoff
    if _want(33):
        op_rows = payload["operating_point_results"]
        generated.append(
            _plot_group_bar(
                [r["stratum"] for r in op_rows],
                [
                    ("Global F1 Thr Recall", [r["global_recall"] for r in op_rows], "#2b6cb0"),
                    ("Dev Low-FPR / Seasonal Recall", [r["op_policy_recall"] for r in op_rows], "#2f855a"),
                    ("Global FPR", [r["global_fpr"] for r in op_rows], "#c53030"),
                ],
                "Rate (0..1)",
                "2024 Summer & R2 Rain Detection + 2023 Operating-Point Policy",
                fig_dir / TASK14_FIGURE_FILES[33],
                rotation=18,
            )
        )

    # 35: Seed stability across 42, 123, 777
    if _want(34):
        ss = payload["seed_stability_summary"]
        tr_s = [r for r in ss if r["task"] == "regression"]
        cl_s = [r for r in ss if r["task"] == "classification"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.1))
        ax1.bar(np.arange(len(tr_s)), [r["eval_mean"] for r in tr_s], yerr=[r["eval_std"] for r in tr_s], capsize=5, color="#2b6cb0")
        ax1.set_xticks(np.arange(len(tr_s)))
        ax1.set_xticklabels([r["candidate_id"] for r in tr_s], rotation=18, ha="right", fontsize=8.3)
        ax1.set_ylabel("2024 RMSE (°C ± 1 std)")
        ax1.set_title("Multi-Seed Temperature Stability (42/123/777)")
        ax1.grid(axis="y", alpha=0.3)
        ax2.bar(np.arange(len(cl_s)), [r["eval_mean"] for r in cl_s], yerr=[r["eval_std"] for r in cl_s], capsize=5, color="#2f855a")
        ax2.set_xticks(np.arange(len(cl_s)))
        ax2.set_xticklabels([r["candidate_id"] for r in cl_s], rotation=18, ha="right", fontsize=8.3)
        ax2.set_ylabel("2024 AP (± 1 std)")
        ax2.set_title("Multi-Seed Precipitation Stability (42/123/777)")
        ax2.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[34]))

    # 36: Paired temporal block bootstrap uncertainty
    if _want(35):
        boots = [b for b in payload["bootstrap_comparisons"] if b.get("ci_95_low") is not None and b.get("ci_95_high") is not None]
        if not boots:
            boots = [{"label": "No contiguous blocks", "point_diff_a_minus_b": 0.0, "ci_95_low": 0.0, "ci_95_high": 0.0}]
        y = np.arange(len(boots))
        pts = [float(b["point_diff_a_minus_b"]) for b in boots]
        lo = [float(b["point_diff_a_minus_b"]) - float(b["ci_95_low"]) for b in boots]
        hi = [float(b["ci_95_high"]) - float(b["point_diff_a_minus_b"]) for b in boots]
        fig, ax = plt.subplots(figsize=(10.2, max(4.2, 0.45 * len(boots))))
        ax.errorbar(pts, y, xerr=[lo, hi], fmt="o", color="#2b6cb0", ecolor="#1a365d", capsize=4)
        ax.axvline(0.0, color="#c53030", linestyle="--", linewidth=1.2)
        ax.set_yticks(y)
        ax.set_yticklabels([b["label"] for b in boots], fontsize=8.3)
        ax.set_xlabel("Paired Difference (A - B) with 95% Block Bootstrap CI")
        ax.set_title("2024 Paired Temporal Block Bootstrap (Matched & Hybrid Comparisons)")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[35]))

    # 37: Training & inference runtime comparison
    if _want(36):
        rt = payload["runtime_rows"][:14]
        names = [r["model"] for r in rt]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, max(4.2, 0.36 * len(rt))))
        y = np.arange(len(rt))
        fit_vals = [float(r["fit_sec"]) if (r.get("fit_sec") is not None and np.isfinite(float(r["fit_sec"]))) else 0.0 for r in rt]
        ax1.barh(y, fit_vals, color="#2b6cb0")
        ax1.set_yticks(y)
        ax1.set_yticklabels(names, fontsize=8.0)
        ax1.set_xlabel("Training Wall Time (s; 0 bar if N/A)")
        ax1.set_title("Measured Training Runtime")
        ax1.grid(axis="x", alpha=0.3)
        ax2.barh(y, [float(r["infer_ms_per_1k"] or 0.0) for r in rt], color="#dd6b20")
        ax2.set_yticks(y)
        ax2.set_yticklabels([])
        ax2.set_xlabel("Inference Time (ms / 1k origins)")
        ax2.set_title("Measured Inference Latency")
        ax2.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        generated.append(_save(fig, fig_dir / TASK14_FIGURE_FILES[36]))

    return generated


def regenerate_transformer_figures_from_reports(
    reports_dir: Path,
    *,
    figures: list[str] | None = None,
) -> list[str]:
    """Regenerate Task 14 figures strictly from persisted figure-payload.json."""
    payload_path = reports_dir / "figure-payload.json"
    if not payload_path.exists():
        raise FileNotFoundError(f"Persisted figure payload not found at {payload_path}")
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    out = generate_transformer_figures(payload, reports_dir / "figures", selected_figures=figures)
    prov = {
        "source_payload": str(payload_path),
        "regenerated_figures": [Path(p).name for p in out],
        "count": len(out),
    }
    (reports_dir / "figure-regeneration-provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return out
