"""Reproducible visualization generators for Task 08 autodiff verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

TASK08_FIGURE_FILES: tuple[str, ...] = (
    "01_scalar_computational_graph.png",
    "02_branched_computational_graph.png",
    "03_linear_regression_computational_graph.png",
    "04_binary_cross_entropy_computational_graph.png",
    "05_activation_functions.png",
    "06_activation_derivatives.png",
    "07_gradient_check_comparison.png",
    "08_finite_difference_error_vs_epsilon.png",
    "09_analytical_vs_autodiff_gradients.png",
    "10_linear_regression_training_equivalence.png",
    "11_logistic_regression_training_equivalence.png",
    "12_stable_bce_extreme_logits.png",
    "13_deep_chain_gradient_behavior.png",
    "14_optimizer_adapter_comparison.png",
    "15_autodiff_runtime_comparison.png",
    "16_autodiff_memory_scaling.png",
    "17_pytorch_reference_agreement.png",
)

COLORS = {
    "navy": "#1B365D",
    "teal": "#008080",
    "orange": "#D96B27",
    "purple": "#6B4C9A",
    "red": "#C0392B",
    "green": "#2E7D32",
    "blue": "#2B6CB0",
    "gray": "#64748B",
}


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_dag(
    spec: dict[str, Any],
    title: str,
    subtitle: str,
    out_path: Path,
    *,
    node_notes: dict[str, str] | None = None,
) -> None:
    nodes = spec["nodes"]
    edges = spec["edges"]
    by_depth: dict[int, list[dict[str, Any]]] = {}
    for nd in nodes:
        by_depth.setdefault(int(nd["depth"]), []).append(nd)

    max_d = max(by_depth.keys(), default=0)
    max_h = max((len(v) for v in by_depth.values()), default=1)
    fig, ax = plt.subplots(figsize=(max(10.5, 2.3 * (max_d + 1)), max(4.6, 1.5 * max_h + 1.4)))

    coords: dict[int, tuple[float, float]] = {}
    for d, layer in sorted(by_depth.items()):
        n_l = len(layer)
        for i, nd in enumerate(layer):
            y = (n_l - 1) / 2.0 - i
            coords[int(nd["node_id"])] = (float(d), float(y))

    for edge in edges:
        x0, y0 = coords[int(edge["source"])]
        x1, y1 = coords[int(edge["target"])]
        ax.annotate(
            "",
            xy=(x1 - 0.34, y1),
            xytext=(x0 + 0.34, y0),
            arrowprops={"arrowstyle": "->", "color": COLORS["gray"], "lw": 1.4, "connectionstyle": "arc3,rad=0.06"},
        )

    notes = node_notes or {}
    for nd in nodes:
        nid = int(nd["node_id"])
        x, y = coords[nid]
        if nd["is_leaf"] and nd["requires_grad"]:
            fc, ec = "#DCEEFF", COLORS["navy"]
        elif nd["is_leaf"]:
            fc, ec = "#F1F5F9", COLORS["gray"]
        else:
            fc, ec = "#E6F4EA", COLORS["teal"]
        box = FancyBboxPatch(
            (x - 0.34, y - 0.28),
            0.68,
            0.56,
            boxstyle="round,pad=0.04,rounding_size=0.06",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.5,
        )
        ax.add_patch(box)
        lbl = str(nd["label"])
        extra = notes.get(lbl, "")
        txt = f"{lbl}\n[{nd['op']}] {tuple(nd['shape'])}"
        if extra:
            txt += f"\n{extra}"
        ax.text(x, y, txt, ha="center", va="center", fontsize=7.6, color="#0F172A")

    ax.set_xlim(-0.55, max_d + 0.55)
    ys = [c[1] for c in coords.values()] or [0.0]
    ax.set_ylim(min(ys) - 0.6, max(ys) + 0.65)
    ax.axis("off")
    ax.set_title(f"{title}\n{subtitle}", fontsize=11, pad=10)
    _save(fig, out_path)


def generate_autodiff_figures(
    *,
    figures_dir: Path,
    graph_specs: dict[str, dict[str, Any]],
    activation_data: dict[str, Any],
    gradcheck_rows: list[dict[str, Any]],
    eps_sweep_rows: list[dict[str, Any]],
    analytical_rows: list[dict[str, Any]],
    reg_eq_df: pd.DataFrame,
    cls_eq_df: pd.DataFrame,
    extreme_bce_data: dict[str, Any],
    deep_chain_rows: list[dict[str, Any]],
    opt_adapter_curves: dict[str, dict[str, list[float]]],
    runtime_df: pd.DataFrame,
    memory_df: pd.DataFrame,
    pytorch_rows: list[dict[str, Any]],
) -> list[Path]:
    """Generate and return paths of all Task 08 technical figures."""
    generated: list[Path] = []

    def _p(fname: str) -> Path:
        p = figures_dir / fname
        generated.append(p)
        return p

    # 01..04 Computational Graph Visualizations
    _plot_dag(
        graph_specs["scalar"],
        "01. Scalar Computational Graph: loss = (x * w + b)^2",
        "Blue: trainable leaves (dx=42, dw=28, db=14) | Green: differentiable ops (z=7, loss=49)",
        _p("01_scalar_computational_graph.png"),
        node_notes={"x": "v=2, g=42", "w": "v=3, g=28", "b": "v=1, g=14", "loss": "v=49, seed=1"},
    )
    _plot_dag(
        graph_specs["branched"],
        "02. Branched Computational Graph: z = (x*x + x*x) + 3*x",
        "Shared intermediate node accumulation (x=3 -> a=9, y=18, z=27, dz/dx=15)",
        _p("02_branched_computational_graph.png"),
        node_notes={"x": "v=3, g=15", "z": "v=27"},
    )
    _plot_dag(
        graph_specs["linear_regression"],
        "03. Linear Regression Computational Graph (Half-MSE + L2)",
        "X @ W + b broadcast reduction -> scalar objective",
        _p("03_linear_regression_computational_graph.png"),
    )
    _plot_dag(
        graph_specs["bce"],
        "04. Stable Binary Cross-Entropy Graph (Softplus Logits + L2)",
        "Uses softplus(z) - y*z instead of log(sigmoid(z))",
        _p("04_binary_cross_entropy_computational_graph.png"),
    )

    # 05 & 06 Activations and Autodiff Derivatives
    xs = np.asarray(activation_data["x"], dtype=np.float64)
    act_palette = {
        "sigmoid": COLORS["navy"],
        "tanh": COLORS["teal"],
        "relu": COLORS["orange"],
        "leaky_relu(0.1)": COLORS["purple"],
        "softplus": COLORS["green"],
    }
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for name, vals in activation_data["values"].items():
        ax.plot(xs, vals, label=name, linewidth=2.0, color=act_palette.get(name, COLORS["blue"]))
    ax.axhline(0.0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    ax.axvline(0.0, color=COLORS["gray"], linestyle="--", linewidth=0.8)
    ax.set_xlabel("Input x")
    ax.set_ylabel("Activation f(x)")
    ax.set_title("Differentiable Activation Functions (float64)")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    _save(fig, _p("05_activation_functions.png"))

    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for name, grads in activation_data["derivatives"].items():
        ax.plot(xs, grads, label=f"d/dx {name}", linewidth=2.0, color=act_palette.get(name, COLORS["blue"]))
    ax.scatter([0.0], [0.0], color=COLORS["red"], zorder=5, s=36, label="ReLU subgrad at 0 (=0.0)")
    ax.set_xlabel("Input x")
    ax.set_ylabel("Derivative df/dx")
    ax.set_title("Reverse-Mode Autodiff Derivatives Across Activations")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    _save(fig, _p("06_activation_derivatives.png"))

    # 07 Gradient Check Comparison
    gc_df = pd.DataFrame(gradcheck_rows)
    fig, ax = plt.subplots(figsize=(10.5, max(4.8, 0.35 * len(gc_df) + 1.2)))
    y_pos = np.arange(len(gc_df))
    ax.barh(y_pos - 0.17, np.maximum(1e-16, gc_df["max_abs_error"]), height=0.34, color=COLORS["navy"], label="Max |Autodiff - FiniteDiff|")
    ax.barh(y_pos + 0.17, np.maximum(1e-16, gc_df["max_rel_error"]), height=0.34, color=COLORS["orange"], label="Max Rel Error")
    ax.axvline(1e-5, color=COLORS["red"], linestyle="--", linewidth=1.1, label="rtol=1e-5")
    ax.set_xscale("log")
    ax.set_yticks(y_pos, gc_df["case_name"], fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("Error Magnitude (Log Scale)")
    ax.set_title("Central Finite-Difference Gradient Check Across Tensor Ops (eps=1e-6)")
    ax.legend(fontsize=8.2)
    ax.grid(axis="x", alpha=0.25)
    _save(fig, _p("07_gradient_check_comparison.png"))

    # 08 Finite-Difference Error vs Epsilon
    ep_df = pd.DataFrame(eps_sweep_rows)
    fig, ax = plt.subplots(figsize=(8.4, 4.7))
    ax.loglog(ep_df["epsilon"], np.maximum(1e-16, ep_df["autodiff_vs_fd_abs"]), marker="o", linewidth=2.0, color=COLORS["navy"], label="|Autodiff - FiniteDiff|")
    ax.loglog(ep_df["epsilon"], np.maximum(1e-16, ep_df["analytical_vs_fd_abs"]), marker="x", linestyle="--", linewidth=1.6, color=COLORS["orange"], label="|Analytical - FiniteDiff|")
    ax.set_xlabel("Finite-Difference Step Size (epsilon)")
    ax.set_ylabel("Max Absolute Gradient Error")
    ax.set_title("Central Finite-Difference Truncation vs Roundoff Error (float64)")
    ax.legend(fontsize=8.5)
    ax.grid(True, which="both", alpha=0.25)
    _save(fig, _p("08_finite_difference_error_vs_epsilon.png"))

    # 09 Analytical vs Autodiff Gradients
    an_df = pd.DataFrame(analytical_rows)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x_an = np.arange(len(an_df))
    ax.bar(x_an - 0.18, np.maximum(1e-16, an_df["max_abs_diff"]), width=0.35, color=COLORS["navy"], label="Max |grad_AD - grad_Analytical|")
    ax.bar(x_an + 0.18, np.maximum(1e-16, an_df["max_rel_diff"]), width=0.35, color=COLORS["teal"], label="Max Relative Diff")
    ax.set_yscale("log")
    ax.set_ylim(1e-17, 1e-9)
    ax.set_xticks(x_an, an_df["objective_name"], rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Gradient Difference (Log Scale)")
    ax.set_title("Analytical vs Reverse-Mode Autodiff Gradient Agreement (140 Features)")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, _p("09_analytical_vs_autodiff_gradients.png"))

    # 10 Linear Regression Training Equivalence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    ax1.plot(reg_eq_df["epoch"], reg_eq_df["manual_train_loss"], marker="o", linewidth=2.2, color=COLORS["navy"], label="Task 04 IterativeLinearRegression")
    ax1.plot(reg_eq_df["epoch"], reg_eq_df["autodiff_train_loss"], linestyle="--", marker="x", linewidth=2.0, color=COLORS["orange"], label="Autodiff Half-MSE + Adam")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Objective (Half-MSE)")
    ax1.set_title("Antalya Temp Training Loss Parity (Train Subset)")
    ax1.legend(fontsize=8.2)
    ax1.grid(alpha=0.25)

    ax2.plot(reg_eq_df["epoch"], np.maximum(1e-16, reg_eq_df["param_max_abs_diff"]), marker="s", color=COLORS["teal"], linewidth=1.8, label="Max |W_AD - W_Manual|")
    ax2.set_yscale("log")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Parameter Max Abs Diff (Log Scale)")
    ax2.set_title("Exact Weight Trajectory Parity Over Epochs")
    ax2.legend(fontsize=8.2)
    ax2.grid(alpha=0.25)
    _save(fig, _p("10_linear_regression_training_equivalence.png"))

    # 11 Logistic Regression Training Equivalence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    for lbl, sub in cls_eq_df.groupby("variant"):
        ax1.plot(sub["epoch"], sub["manual_train_loss"], marker="o", linewidth=2.0, label=f"Manual ({lbl})")
        ax1.plot(sub["epoch"], sub["autodiff_train_loss"], linestyle="--", marker="x", linewidth=1.8, label=f"Autodiff ({lbl})")
        ax2.plot(sub["epoch"], np.maximum(1e-16, sub["param_max_abs_diff"]), marker="s", linewidth=1.8, label=f"Max |W diff| ({lbl})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Objective (BCE + L2)")
    ax1.set_title("Antalya Rain Training Loss Parity (Unweighted & Balanced)")
    ax1.legend(fontsize=7.8)
    ax1.grid(alpha=0.25)
    ax2.set_yscale("log")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Parameter Max Abs Diff (Log Scale)")
    ax2.set_title("Logistic Regression Weight Trajectory Parity")
    ax2.legend(fontsize=8.0)
    ax2.grid(alpha=0.25)
    _save(fig, _p("11_logistic_regression_training_equivalence.png"))

    # 12 Stable BCE Extreme Logits
    logits = np.asarray(extreme_bce_data["logits"], dtype=np.float64)
    stable_losses = np.asarray(extreme_bce_data["autodiff_losses"], dtype=np.float64)
    naive_losses = np.asarray(extreme_bce_data["naive_losses"], dtype=np.float64)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    x_idx = np.arange(len(logits))
    ax1.plot(x_idx, stable_losses, marker="o", linewidth=2.2, color=COLORS["teal"], label="Autodiff softplus(z) - y*z")
    ok_naive = np.isfinite(naive_losses)
    ax1.plot(x_idx[ok_naive], naive_losses[ok_naive], marker="x", linestyle="--", color=COLORS["red"], label="Naive -y*log(sig) (fails at extremes)")
    for xi, ok in enumerate(ok_naive):
        if not ok:
            ax1.text(xi, max(1.0, stable_losses[xi]) * 0.6 + 20.0, "NaN/Inf", color=COLORS["red"], ha="center", fontsize=7.5)
    ax1.set_xticks(x_idx, [f"{v:g}" for v in logits], fontsize=8.2)
    ax1.set_xlabel("Input Logit z")
    ax1.set_ylabel("Per-Sample BCE Loss")
    ax1.set_title("Numerical Stability Across Extreme Logits")
    ax1.legend(fontsize=8.0)
    ax1.grid(alpha=0.25)

    ax2.plot(x_idx, extreme_bce_data["autodiff_grads"], marker="o", color=COLORS["navy"], linewidth=2.0, label="Autodiff dLoss/dz")
    if extreme_bce_data.get("torch_grads") is not None:
        ax2.plot(x_idx, extreme_bce_data["torch_grads"], linestyle=":", marker="s", color=COLORS["orange"], label="PyTorch dLoss/dz")
    ax2.set_xticks(x_idx, [f"{v:g}" for v in logits], fontsize=8.2)
    ax2.set_xlabel("Input Logit z")
    ax2.set_ylabel("Gradient dLoss/dz")
    ax2.set_title("Gradient Saturation Without NaN/Inf")
    ax2.legend(fontsize=8.2)
    ax2.grid(alpha=0.25)
    _save(fig, _p("12_stable_bce_extreme_logits.png"))

    # 13 Deep Chain Gradient Behavior
    dc_df = pd.DataFrame(deep_chain_rows)
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for cname, sub in dc_df.groupby("chain_type"):
        ax.semilogy(sub["depth"], np.maximum(1e-16, sub["abs_grad"]), marker="o", markersize=3.5, linewidth=1.8, label=cname)
    ax.set_xlabel("Computational Graph Depth (Operations)")
    ax.set_ylabel("|dy / dx_0| (Log Scale)")
    ax.set_title("Controlled Deep Scalar Chain: Shrinking, Growing & Saturation Gradients")
    ax.legend(fontsize=8.5)
    ax.grid(True, which="both", alpha=0.25)
    _save(fig, _p("13_deep_chain_gradient_behavior.png"))

    # 14 Optimizer Adapter Comparison
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for opt_name, curve in opt_adapter_curves.items():
        steps = np.arange(1, len(curve["autodiff_loss"]) + 1)
        ax.plot(steps, curve["autodiff_loss"], linewidth=2.0, label=f"{opt_name} (Autodiff)")
        ax.plot(steps, curve["manual_loss"], linestyle=":", linewidth=1.6, label=f"{opt_name} (Manual)")
    ax.set_yscale("log")
    ax.set_xlabel("Optimization Step")
    ax.set_ylabel("Synthetic Half-MSE Loss (Log Scale)")
    ax.set_title("Task 04 Optimizers Connected via Autodiff Adapter")
    ax.legend(fontsize=7.6, ncol=2)
    ax.grid(alpha=0.25)
    _save(fig, _p("14_optimizer_adapter_comparison.png"))

    # 15 Autodiff Runtime Comparison
    fig, ax = plt.subplots(figsize=(9.6, 5.0))
    for impl, col, mk in (
        ("Autodiff Total (float64)", COLORS["navy"], "o"),
        ("Analytical NumPy (float64)", COLORS["teal"], "s"),
        ("PyTorch Total (float64)", COLORS["orange"], "^"),
    ):
        sub = runtime_df[runtime_df["implementation"] == impl]
        if sub.empty:
            continue
        x_s = np.arange(len(sub))
        ax.errorbar(x_s, sub["median_ms"], yerr=sub["iqr_ms"] / 2.0, marker=mk, linewidth=2.0, capsize=4, color=col, label=impl)
        ax.set_xticks(x_s, sub["shape_label"], fontsize=8.5)
    ax.set_yscale("log")
    ax.set_xlabel("Linear Layer Workload (Batch x Features)")
    ax.set_ylabel("Median Execution Time (ms, Log Scale)")
    ax.set_title("Forward + Backward Execution Time (Warm-Up Excluded, Thread=1)")
    ax.legend(fontsize=8.5)
    ax.grid(True, which="both", alpha=0.25)
    _save(fig, _p("15_autodiff_runtime_comparison.png"))

    # 16 Memory Scaling
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    for impl, col, mk in (
        ("Custom Autodiff (float64)", COLORS["navy"], "o"),
        ("PyTorch Autograd (float64)", COLORS["orange"], "^"),
    ):
        sub = memory_df[memory_df["implementation"] == impl]
        if sub.empty:
            continue
        x_s = np.arange(len(sub))
        ax.plot(x_s, sub["peak_traced_kb"], marker=mk, linewidth=2.0, color=col, label=f"{impl} (Python tracemalloc KB)")
        ax.set_xticks(x_s, sub["shape_label"], fontsize=8.5)
    ax.set_yscale("log")
    ax.set_xlabel("Matrix Workload (Batch x Features)")
    ax.set_ylabel("Peak Python-Traced Memory (KB, Log Scale)")
    ax.set_title("Python-Traced Allocation Scaling & Graph Release Verification")
    ax.legend(fontsize=8.5)
    ax.grid(True, which="both", alpha=0.25)
    _save(fig, _p("16_autodiff_memory_scaling.png"))

    # 17 PyTorch Reference Agreement
    pt_ok = [r for r in pytorch_rows if r.get("available")]
    if pt_ok:
        pt_df = pd.DataFrame(pt_ok)
        fig, ax = plt.subplots(figsize=(10.2, max(4.6, 0.42 * len(pt_df) + 1.2)))
        y_pt = np.arange(len(pt_df))
        ax.barh(y_pt - 0.17, np.maximum(1e-16, pt_df["forward_max_abs_diff"]), height=0.34, color=COLORS["teal"], label="Forward Max Abs Diff")
        ax.barh(y_pt + 0.17, np.maximum(1e-16, pt_df["max_grad_abs_diff"]), height=0.34, color=COLORS["navy"], label="Gradient Max Abs Diff")
        ax.axvline(1e-10, color=COLORS["red"], linestyle="--", linewidth=1.1, label="Tolerance 1e-10")
        ax.set_xscale("log")
        ax.set_yticks(y_pt, pt_df["case_name"], fontsize=8.2)
        ax.invert_yaxis()
        ax.set_xlabel("Max Absolute Difference vs PyTorch float64 (Log Scale)")
        ax.set_title("PyTorch Reference Parity Across Verification Cases")
        ax.legend(fontsize=8.2)
        ax.grid(axis="x", alpha=0.25)
        _save(fig, _p("17_pytorch_reference_agreement.png"))

    return generated
