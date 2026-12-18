"""Reproducible Matplotlib visualization suite for Task 05 binary classification."""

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
    "light_slate": "#CBD5E1",
}

TASK05_FIGURE_FILES = (
    "01_class_distribution.png",
    "02_monthly_rain_prevalence.png",
    "03_diurnal_rain_prevalence.png",
    "04_rain_feature_correlations.png",
    "05_logistic_convergence.png",
    "06_regularization_effect.png",
    "07_knn_k_selection.png",
    "08_svm_margin_and_c_selection.png",
    "09_feature_group_comparison.png",
    "10_imbalance_strategy_comparison.png",
    "11_threshold_precision_recall_tradeoff.png",
    "12_roc_curves_comparison.png",
    "13_precision_recall_curves_comparison.png",
    "14_confusion_matrices_top_models.png",
    "15_calibration_reliability_diagrams.png",
    "16_error_analysis_by_season_and_rainfall.png",
    "17_logistic_top_coefficients.png",
    "18_classification_model_leaderboard.png",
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
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_01_class_distribution(class_dist: dict[str, Any], out_path: Path) -> None:
    splits = class_dist["splits"]
    names = list(splits.keys())
    neg_counts = [splits[k]["negative_count"] for k in names]
    pos_counts = [splits[k]["positive_count"] for k in names]
    prevs = [100.0 * splits[k]["positive_prevalence"] for k in names]

    label_map = {
        "train_2015_2022": "Train\n(2015–2022)",
        "dev_2023": "Dev\n(2023)",
        "eval_2024": "Eval\n(2024)",
        "validation_2023_2024_combined": "Val Combined\n(2023–2024)",
    }
    tick_names = [label_map.get(s, s.replace("_", " ").title()) for s in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    x = np.arange(len(names))
    w = 0.36
    b1 = ax1.bar(x - w / 2, neg_counts, width=w, color=COLORS["slate"], label="No Rain (0)")
    b2 = ax1.bar(x + w / 2, pos_counts, width=w, color=COLORS["blue"], label="Rain >= 1.0 mm (1)")
    ax1.set_xticks(x, tick_names)
    ax1.set_ylabel("Hourly Forecast Origins")
    ax1.set_title("Sample Counts Across Chronological Splits")
    ax1.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h,
                f"{int(h):,}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    bars_p = ax2.bar(
        x,
        prevs,
        width=0.5,
        color=[COLORS["navy"], COLORS["teal"], COLORS["orange"], COLORS["slate"]][: len(x)],
    )
    ax2.set_xticks(x, tick_names)
    ax2.set_ylabel("Rain Event Prevalence (%)")
    ax2.set_ylim(0, max(prevs + [20.0]) * 1.25)
    ax2.set_title("24h Rain Event Prevalence (Target >= 1.0 mm)")
    for bar, p in zip(bars_p, prevs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{p:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    _save(fig, out_path)


def plot_02_monthly_rain_prevalence(class_dist: dict[str, Any], out_path: Path) -> None:
    monthly = pd.DataFrame(class_dist["train_monthly_prevalence"]).sort_values("month")
    months = monthly["month"].to_numpy()
    prev = 100.0 * monthly["prevalence"].to_numpy()
    mean_mm = monthly["mean_precip_24h_mm"].to_numpy()
    labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    tick_labels = [labels[m - 1] for m in months]

    fig, ax1 = plt.subplots(figsize=(10, 4.6))
    bars = ax1.bar(months, prev, color=COLORS["blue"], alpha=0.85, label="Rain Event Rate (%)")
    ax1.set_xticks(months, tick_labels)
    ax1.set_ylabel("Rain Prevalence (%)", color=COLORS["blue"])
    ax1.set_ylim(0, max(prev.max() * 1.22, 10.0))
    for bar, val in zip(bars, prev):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax2 = ax1.twinx()
    ax2.grid(False)
    ax2.plot(months, mean_mm, color=COLORS["orange"], marker="o", linewidth=2.2, label="Mean 24h Rain (mm)")
    ax2.set_ylabel("Mean 24h Cumulative Rain (mm)", color=COLORS["orange"])
    ax2.set_ylim(0, max(mean_mm.max() * 1.25, 1.0))

    ax1.set_title("Antalya Monthly 24h Rain Prevalence and Accumulation (2015–2022 Training)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center")
    _save(fig, out_path)


def plot_03_diurnal_rain_prevalence(class_dist: dict[str, Any], out_path: Path) -> None:
    diurnal = pd.DataFrame(class_dist["train_diurnal_prevalence"]).sort_values("hour_utc")
    hours = diurnal["hour_utc"].to_numpy()
    prev = 100.0 * diurnal["prevalence"].to_numpy()
    mean_prev = float(np.mean(prev))

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(hours, prev, color=COLORS["teal"], marker="o", linewidth=2.0, label="24h Rain Event Rate")
    ax.axhline(mean_prev, color=COLORS["slate"], linestyle="--", linewidth=1.3, label=f"Overall Train Rate ({mean_prev:.2f}%)")
    ax.set_xticks(np.arange(0, 24, 2))
    ax.set_xlabel("Forecast Origin Hour (UTC)")
    ax.set_ylabel("Next-24h Rain Prevalence (%)")
    ax.set_ylim(max(0.0, prev.min() - 2.0), prev.max() + 2.5)
    ax.set_title("Diurnal Cycle of Next-24h Rain Event Probability by Forecast Origin Hour (2015–2022)")
    ax.legend()
    _save(fig, out_path)


def plot_04_rain_feature_correlations(class_dist: dict[str, Any], out_path: Path) -> None:
    top_corr = pd.DataFrame(class_dist["top_feature_correlations"]).head(15)
    top_corr = top_corr.iloc[::-1]
    colors = [COLORS["blue"] if c >= 0 else COLORS["orange"] for c in top_corr["pearson_corr"]]

    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.barh(top_corr["feature"], top_corr["pearson_corr"], color=colors)
    ax.axvline(0.0, color=COLORS["navy"], linewidth=1.0)
    ax.set_xlabel("Point-Biserial / Pearson Correlation with target_rain_24h (2015–2022)")
    ax.set_title("Top 15 Engineered Features Most Correlated with 24h Rain Event")
    for idx, val in enumerate(top_corr["pearson_corr"]):
        offset = 0.008 if val >= 0 else -0.008
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, idx, f"{val:+.3f}", va="center", ha=ha, fontsize=8)
    xlim = max(abs(top_corr["pearson_corr"]).max() * 1.2, 0.1)
    ax.set_xlim(-xlim, xlim)
    _save(fig, out_path)


def plot_05_logistic_convergence(opt_histories: dict[str, dict[str, Any]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    palette = [COLORS["navy"], COLORS["purple"], COLORS["gold"], COLORS["teal"], COLORS["orange"]]
    for idx, (label, hist) in enumerate(opt_histories.items()):
        c = palette[idx % len(palette)]
        epochs = np.arange(1, len(hist["objective_history"]) + 1)
        ax1.plot(epochs, hist["objective_history"], color=c, linewidth=1.9, label=label)
        ax2.plot(epochs, hist["grad_norm_history"], color=c, linewidth=1.9, label=label)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Regularized Binary Cross-Entropy")
    ax1.set_title("Logistic Regression Training Objective (2015–2022)")
    ax1.legend()

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Gradient L2 Norm")
    ax2.set_yscale("log")
    ax2.set_title("Logistic Regression Gradient Norm History")
    ax2.legend()
    _save(fig, out_path)


def plot_06_regularization_effect(reg_sweep: pd.DataFrame, out_path: Path) -> None:
    df = reg_sweep.sort_values("l2_lambda")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax1.plot(df["l2_lambda"], df["train_log_loss"], marker="o", color=COLORS["navy"], label="Train Log Loss")
    ax1.plot(df["l2_lambda"], df["dev_log_loss"], marker="s", color=COLORS["orange"], label="2023 Dev Log Loss")
    ax1.set_xscale("log")
    ax1.set_xlabel("L2 Penalty (lambda)")
    ax1.set_ylabel("Log Loss")
    ax1.set_title("Logistic Regression L2 Penalty vs Log Loss")
    ax1.legend()

    ax2.plot(df["l2_lambda"], df["dev_pr_auc"], marker="o", color=COLORS["teal"], label="2023 Dev PR-AUC")
    ax2.plot(df["l2_lambda"], df["dev_roc_auc"], marker="s", color=COLORS["blue"], label="2023 Dev ROC-AUC")
    ax2.set_xscale("log")
    ax2.set_xlabel("L2 Penalty (lambda)")
    ax2.set_ylabel("AUC Score")
    ax2.set_title("2023 Dev Discrimination Across L2 Penalties")
    ax2.legend()
    _save(fig, out_path)


def plot_07_knn_k_selection(knn_sweep: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    combos = knn_sweep.groupby(["metric", "weights"])
    palette = [COLORS["blue"], COLORS["teal"], COLORS["orange"], COLORS["purple"]]
    for idx, ((metric, weights), sub) in enumerate(combos):
        sub_s = sub.sort_values("n_neighbors")
        c = palette[idx % len(palette)]
        lbl = f"{metric} / {weights}"
        ax1.plot(sub_s["n_neighbors"], sub_s["dev_f1"], marker="o", color=c, label=lbl)
        ax2.plot(sub_s["n_neighbors"], sub_s["dev_pr_auc"], marker="s", color=c, label=lbl)

    ax1.set_xlabel("Number of Neighbors (K)")
    ax1.set_ylabel("2023 Dev F1 Score (Default 0.5)")
    ax1.set_title("KNN Neighbor & Metric Selection (F1)")
    ax1.legend()

    ax2.set_xlabel("Number of Neighbors (K)")
    ax2.set_ylabel("2023 Dev PR-AUC")
    ax2.set_title("KNN Neighbor & Metric Selection (PR-AUC)")
    ax2.legend()
    _save(fig, out_path)


def plot_08_svm_margin_and_c_selection(svm_sweep: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for model_family, color in (("LinearSVM", COLORS["navy"]), ("RBF_SVM_ref", COLORS["teal"])):
        sub = svm_sweep[svm_sweep["model_family"] == model_family].sort_values("C_equiv")
        if sub.empty:
            continue
        ax1.plot(sub["C_equiv"], sub["dev_f1"], marker="o", color=color, label=model_family)
        ax2.plot(sub["C_equiv"], sub["dev_pr_auc"], marker="s", color=color, label=model_family)

    ax1.set_xscale("log")
    ax1.set_xlabel("Inverse Regularization Strength (C)")
    ax1.set_ylabel("2023 Dev F1 Score")
    ax1.set_title("SVM Margin Regularization Selection (F1)")
    ax1.legend()

    ax2.set_xscale("log")
    ax2.set_xlabel("Inverse Regularization Strength (C)")
    ax2.set_ylabel("2023 Dev PR-AUC")
    ax2.set_title("SVM Margin Regularization Selection (PR-AUC)")
    ax2.legend()
    _save(fig, out_path)


def plot_09_feature_group_comparison(fg_df: pd.DataFrame, out_path: Path) -> None:
    groups = list(fg_df["feature_group"].unique())
    models = list(fg_df["model_family"].unique())
    x = np.arange(len(groups))
    width = 0.8 / max(len(models), 1)
    palette = [COLORS["navy"], COLORS["teal"], COLORS["orange"], COLORS["purple"], COLORS["blue"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for idx, m in enumerate(models):
        sub = fg_df[fg_df["model_family"] == m].set_index("feature_group").reindex(groups)
        offset = (idx - (len(models) - 1) / 2) * width
        ax1.bar(x + offset, sub["eval_2024_roc_auc"], width=width, color=palette[idx % len(palette)], label=m)
        ax2.bar(x + offset, sub["eval_2024_pr_auc"], width=width, color=palette[idx % len(palette)], label=m)

    short_labels = [g.replace("_", "\n", 1) for g in groups]
    for ax, title, ylabel in (
        (ax1, "2024 Frozen ROC-AUC by Feature Group", "ROC-AUC"),
        (ax2, "2024 Frozen PR-AUC by Feature Group", "PR-AUC (Average Precision)"),
    ):
        ax.set_xticks(x, short_labels, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
    _save(fig, out_path)


def plot_10_imbalance_strategy_comparison(imb_df: pd.DataFrame, out_path: Path) -> None:
    strategies = list(imb_df["strategy_label"])
    x = np.arange(len(strategies))
    w = 0.24
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.bar(x - w, imb_df["precision"], width=w, color=COLORS["blue"], label="Precision")
    ax.bar(x, imb_df["recall"], width=w, color=COLORS["teal"], label="Recall")
    ax.bar(x + w, imb_df["f1"], width=w, color=COLORS["orange"], label="F1 Score")
    ax.set_xticks(x, strategies, rotation=15, ha="right")
    ax.set_ylabel("2024 Frozen Evaluation Score")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Class Imbalance Strategies on Frozen 2024 Evaluation Set")
    ax.legend()
    _save(fig, out_path)


def plot_11_threshold_precision_recall_tradeoff(
    thresh_df: pd.DataFrame,
    selected_thresholds: dict[str, float],
    out_path: Path,
) -> None:
    models = list(thresh_df["model_name"].unique())
    n_models = len(models)
    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * max(n_models, 1), 4.4), squeeze=False)
    for idx, model_name in enumerate(models):
        ax = axes[0, idx]
        sub = thresh_df[thresh_df["model_name"] == model_name].sort_values("threshold")
        ax.plot(sub["threshold"], sub["precision"], color=COLORS["blue"], linewidth=1.9, label="Precision")
        ax.plot(sub["threshold"], sub["recall"], color=COLORS["teal"], linewidth=1.9, label="Recall")
        ax.plot(sub["threshold"], sub["f1"], color=COLORS["orange"], linewidth=2.1, label="F1")
        ax.plot(sub["threshold"], sub["balanced_accuracy"], color=COLORS["purple"], linestyle=":", label="Balanced Acc")
        ax.axvline(0.5, color=COLORS["slate"], linestyle="--", linewidth=1.1, label="Default (0.50)")
        if model_name in selected_thresholds:
            t_star = selected_thresholds[model_name]
            ax.axvline(t_star, color=COLORS["red"], linestyle="-.", linewidth=1.4, label=f"2023 Best F1 ({t_star:.2f})")
        ax.set_xlabel("Decision Threshold")
        ax.set_ylabel("2023 Dev Score")
        ax.set_ylim(0.0, 1.02)
        ax.set_title(f"{model_name} (2023 Dev)")
        ax.legend(fontsize=7.5)
    _save(fig, out_path)


def plot_12_roc_curves_comparison(roc_curves: dict[str, dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    palette = [COLORS["navy"], COLORS["teal"], COLORS["orange"], COLORS["purple"], COLORS["blue"], COLORS["red"], COLORS["slate"]]
    for idx, (name, data) in enumerate(roc_curves.items()):
        c = palette[idx % len(palette)]
        ls = "--" if "Baseline" in name or "Persistence" in name or "Calendar" in name else "-"
        ax.plot(
            data["fpr"],
            data["tpr"],
            color=c,
            linestyle=ls,
            linewidth=2.0,
            label=f"{name} (AUC = {data['roc_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.2, label="Random Chance (0.500)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("ROC Curves on Frozen 2024 Evaluation Set")
    ax.legend(loc="lower right", fontsize=8.5)
    _save(fig, out_path)


def plot_13_precision_recall_curves_comparison(
    pr_curves: dict[str, dict[str, Any]],
    prevalence_2024: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6.0))
    palette = [COLORS["navy"], COLORS["teal"], COLORS["orange"], COLORS["purple"], COLORS["blue"], COLORS["red"], COLORS["slate"]]
    for idx, (name, data) in enumerate(pr_curves.items()):
        c = palette[idx % len(palette)]
        ls = "--" if "Baseline" in name or "Persistence" in name or "Calendar" in name else "-"
        ax.plot(
            data["recall"],
            data["precision"],
            color=c,
            linestyle=ls,
            linewidth=2.0,
            label=f"{name} (AP = {data['pr_auc']:.3f})",
        )
    ax.axhline(prevalence_2024, color="#94A3B8", linestyle=":", linewidth=1.3, label=f"2024 Prevalence ({prevalence_2024:.3f})")
    ax.set_xlabel("Recall (True Positive Rate)")
    ax.set_ylabel("Precision (Positive Predictive Value)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Precision-Recall Curves on Frozen 2024 Evaluation Set")
    ax.legend(loc="upper right", fontsize=8.5)
    _save(fig, out_path)


def plot_14_confusion_matrices_top_models(
    confusion_entries: list[dict[str, Any]],
    out_path: Path,
) -> None:
    n = len(confusion_entries)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * max(n, 1), 4.0), squeeze=False)
    for idx, entry in enumerate(confusion_entries):
        ax = axes[0, idx]
        ax.grid(False)
        mat = np.array(
            [
                [entry["tn"], entry["fp"]],
                [entry["fn"], entry["tp"]],
            ],
            dtype=np.float64,
        )
        row_sums = np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        norm = mat / row_sums
        ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], ["True 0", "True 1"])
        ax.set_title(entry["label"], fontsize=10)
        for r in range(2):
            for c in range(2):
                txt_color = "white" if norm[r, c] > 0.55 else "#0F172A"
                ax.text(
                    c,
                    r,
                    f"{int(mat[r, c]):,}\n({100.0 * norm[r, c]:.1f}%)",
                    ha="center",
                    va="center",
                    color=txt_color,
                    fontsize=9,
                    fontweight="bold",
                )
    fig.suptitle("Confusion Matrices on Frozen 2024 Evaluation Set", fontsize=12, fontweight="bold", y=1.02)
    _save(fig, out_path)


def plot_15_calibration_reliability_diagrams(
    calibration_curves: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    palette = [COLORS["navy"], COLORS["teal"], COLORS["orange"], COLORS["purple"], COLORS["blue"]]
    ax1.plot([0, 1], [0, 1], color=COLORS["slate"], linestyle="--", linewidth=1.2, label="Perfect Calibration")
    for idx, (name, data) in enumerate(calibration_curves.items()):
        c = palette[idx % len(palette)]
        bins_df = pd.DataFrame(data["bins"])
        valid = bins_df[bins_df["count"] > 0]
        ax1.plot(
            valid["mean_predicted_probability"],
            valid["observed_positive_frequency"],
            marker="o",
            color=c,
            linewidth=1.8,
            label=f"{name} (ECE={data['ece']:.3f}, Brier={data['brier']:.3f})",
        )
        probs = np.asarray(data["probs"], dtype=np.float64)
        ax2.hist(probs, bins=20, range=(0, 1), histtype="step", linewidth=1.8, color=c, label=name, density=True)

    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Observed Rain Frequency (2024)")
    ax1.set_title("Reliability Diagrams on Frozen 2024 Evaluation Set")
    ax1.legend(fontsize=7.8)

    ax2.set_xlabel("Predicted Rain Probability")
    ax2.set_ylabel("Probability Density")
    ax2.set_title("Predicted Probability Distribution (2024)")
    ax2.legend(fontsize=8)
    _save(fig, out_path)


def plot_16_error_analysis_by_season_and_rainfall(error_analysis: dict[str, Any], out_path: Path) -> None:
    by_season = pd.DataFrame(error_analysis["by_season"])
    by_bin = pd.DataFrame(error_analysis["by_rainfall_bin"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    x1 = np.arange(len(by_season))
    w = 0.35
    ax1.bar(x1 - w / 2, 100.0 * by_season["fp_rate"], width=w, color=COLORS["orange"], label="False Positive Rate (%)")
    ax1.bar(x1 + w / 2, 100.0 * by_season["fn_rate"], width=w, color=COLORS["red"], label="False Negative Rate (%)")
    ax1.set_xticks(x1, by_season["season"])
    ax1.set_ylabel("Error Rate (%)")
    ax1.set_title("2024 Seasonal Error Rates (Best Logistic Tuned)")
    ax1.legend()

    x2 = np.arange(len(by_bin))
    ax2.bar(x2, 100.0 * by_bin["error_rate"], width=0.55, color=COLORS["navy"])
    ax2.set_xticks(x2, by_bin["rainfall_bin"], rotation=15, ha="right")
    ax2.set_ylabel("Misclassification Rate (%)")
    ax2.set_title("2024 Error Rate by Actual 24h Rainfall Intensity")
    for idx, (rate, n) in enumerate(zip(by_bin["error_rate"], by_bin["count"])):
        ax2.text(idx, 100.0 * rate + 0.8, f"{100.0 * rate:.1f}%\n(n={int(n)})", ha="center", va="bottom", fontsize=7.5)
    ax2.set_ylim(0, max(100.0 * by_bin["error_rate"].max() * 1.25, 10.0))
    _save(fig, out_path)


def plot_17_logistic_top_coefficients(coef_df: pd.DataFrame, out_path: Path) -> None:
    top_pos = coef_df.sort_values("weight", ascending=False).head(8)
    top_neg = coef_df.sort_values("weight", ascending=True).head(8)
    combined = pd.concat([top_neg, top_pos]).sort_values("weight")
    colors = [COLORS["blue"] if w >= 0 else COLORS["orange"] for w in combined["weight"]]

    fig, ax = plt.subplots(figsize=(10, 5.8))
    ax.barh(combined["feature"], combined["weight"], color=colors)
    ax.axvline(0.0, color=COLORS["navy"], linewidth=1.0)
    ax.set_xlabel("Standardized Logistic Regression Weight")
    ax.set_title("Top Positive & Negative Standardized Weights (Logistic Regression, Group D)")
    _save(fig, out_path)


def plot_18_classification_model_leaderboard(leaderboard_2024: pd.DataFrame, out_path: Path) -> None:
    df = leaderboard_2024.sort_values("pr_auc", ascending=True, na_position="first")
    y = np.arange(len(df))
    h = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, max(5.6, 0.42 * len(df))), sharey=True)
    ax1.barh(y - h, df["roc_auc"].fillna(0.0), height=h, color=COLORS["navy"], label="ROC-AUC")
    ax1.barh(y, df["pr_auc"].fillna(0.0), height=h, color=COLORS["teal"], label="PR-AUC")
    ax1.barh(y + h, df["f1"].fillna(0.0), height=h, color=COLORS["orange"], label="F1 Score")
    ax1.set_yticks(y, df["display_name"], fontsize=8.5)
    ax1.set_xlim(0.0, 1.02)
    ax1.set_xlabel("Higher is Better (0 = N/A for label-only baselines)")
    ax1.set_title("Discrimination & F1 (2024 Eval)")
    ax1.legend(loc="lower right", fontsize=8)

    brier_vals = df["brier_score"].fillna(0.0).to_numpy()
    ax2.barh(y, brier_vals, height=0.55, color=COLORS["purple"])
    ax2.set_xlabel("Brier Score (Lower is Better; 0 = Perfect)")
    ax2.set_title("Probabilistic Accuracy: Brier Score (2024)")
    for idx, val in enumerate(df["brier_score"]):
        if pd.notna(val):
            ax2.text(val + 0.003, idx, f"{val:.4f}", va="center", fontsize=8)
        else:
            ax2.text(0.005, idx, "N/A (non-probabilistic)", va="center", fontsize=7.5, color=COLORS["slate"])
    ax2.set_xlim(0.0, max(float(np.nanmax(brier_vals)) * 1.25, 0.3))
    fig.suptitle("Frozen 2024 Classification Model Leaderboard", fontsize=13, fontweight="bold", y=1.01)
    _save(fig, out_path)


def generate_classification_figures(
    *,
    figures_dir: Path,
    class_dist: dict[str, Any],
    opt_histories: dict[str, dict[str, Any]],
    reg_sweep: pd.DataFrame,
    knn_sweep: pd.DataFrame,
    svm_sweep: pd.DataFrame,
    fg_df: pd.DataFrame,
    imb_df: pd.DataFrame,
    thresh_df: pd.DataFrame,
    selected_thresholds: dict[str, float],
    roc_curves: dict[str, dict[str, Any]],
    pr_curves: dict[str, dict[str, Any]],
    prevalence_2024: float,
    confusion_entries: list[dict[str, Any]],
    calibration_curves: dict[str, dict[str, Any]],
    error_analysis: dict[str, Any],
    coef_df: pd.DataFrame,
    leaderboard_2024: pd.DataFrame,
) -> list[Path]:
    """Generate and save all 18 Task 05 visual analysis figures."""
    _apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [figures_dir / name for name in TASK05_FIGURE_FILES]

    plot_01_class_distribution(class_dist, paths[0])
    plot_02_monthly_rain_prevalence(class_dist, paths[1])
    plot_03_diurnal_rain_prevalence(class_dist, paths[2])
    plot_04_rain_feature_correlations(class_dist, paths[3])
    plot_05_logistic_convergence(opt_histories, paths[4])
    plot_06_regularization_effect(reg_sweep, paths[5])
    plot_07_knn_k_selection(knn_sweep, paths[6])
    plot_08_svm_margin_and_c_selection(svm_sweep, paths[7])
    plot_09_feature_group_comparison(fg_df, paths[8])
    plot_10_imbalance_strategy_comparison(imb_df, paths[9])
    plot_11_threshold_precision_recall_tradeoff(thresh_df, selected_thresholds, paths[10])
    plot_12_roc_curves_comparison(roc_curves, paths[11])
    plot_13_precision_recall_curves_comparison(pr_curves, prevalence_2024, paths[12])
    plot_14_confusion_matrices_top_models(confusion_entries, paths[13])
    plot_15_calibration_reliability_diagrams(calibration_curves, paths[14])
    plot_16_error_analysis_by_season_and_rainfall(error_analysis, paths[15])
    plot_17_logistic_top_coefficients(coef_df, paths[16])
    plot_18_classification_model_leaderboard(leaderboard_2024, paths[17])
    return paths
