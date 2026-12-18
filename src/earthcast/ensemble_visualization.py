"""Publication-quality matplotlib visualizations for EarthCast Task 07."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TASK07_FIGURE_FILES = [
    "01_decision_tree_structure.png",
    "02_tree_depth_bias_variance.png",
    "03_tree_leaf_complexity.png",
    "04_bagging_estimator_comparison.png",
    "05_random_forest_convergence.png",
    "06_random_forest_oob_diagnostics.png",
    "07_adaboost_learning_curve.png",
    "08_gradient_boosting_learning_curve.png",
    "09_temperature_model_leaderboard.png",
    "10_temperature_actual_vs_predicted.png",
    "11_temperature_forecast_timeseries.png",
    "12_precipitation_model_leaderboard.png",
    "13_precipitation_roc_curves.png",
    "14_precipitation_pr_curves.png",
    "15_precipitation_confusion_matrices.png",
    "16_probability_calibration.png",
    "17_weather_regime_regression_errors.png",
    "18_weather_regime_classification_errors.png",
    "19_summer_rain_detection.png",
    "20_permutation_feature_importance.png",
    "21_grouped_feature_importance.png",
    "22_model_explainability.png",
    "23_walk_forward_validation.png",
    "24_model_complexity_vs_performance.png",
    "25_training_inference_cost.png",
    "26_paired_metric_uncertainty.png",
]

COLORS = {
    "navy": "#1B365D",
    "teal": "#2A9D8F",
    "orange": "#E76F51",
    "blue": "#2B6CB0",
    "purple": "#6B46C1",
    "gold": "#D97706",
    "red": "#C53030",
    "slate": "#475569",
    "gray": "#94A3B8",
}

plt.rcParams.update(
    {
        "axes.edgecolor": "#CBD5E1",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
    }
)


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_01_decision_tree_structure(tree_model: Any, out_path: Path) -> None:
    """Render top-3 depth levels of a fitted custom CART regressor for physical interpretability."""
    fig, ax = plt.subplots(figsize=(12.2, 6.2))
    ax.axis("off")
    ax.grid(False)

    nodes = tree_model.nodes_
    f_names = tree_model.feature_names_in_ or tuple(f"f{i}" for i in range(tree_model.n_features_in_ or 1))
    max_plot_depth = min(3, max(nd.depth for nd in nodes))

    # BFS up to max_plot_depth assigning horizontal coordinates
    positions: dict[int, tuple[float, float]] = {}
    queue: list[tuple[int, float, float, float]] = [(0, 0.5, 0.0, 1.0)]
    edges: list[tuple[int, int, str]] = []
    while queue:
        nid, x, lo, hi = queue.pop(0)
        nd = nodes[nid]
        y = 1.0 - nd.depth * 0.27
        positions[nid] = (x, y)
        if not nd.is_leaf and nd.depth < max_plot_depth:
            mid = x
            if nd.left_id >= 0:
                lx = lo + 0.5 * (mid - lo)
                edges.append((nid, nd.left_id, "<="))
                queue.append((nd.left_id, lx, lo, mid))
            if nd.right_id >= 0:
                rx = mid + 0.5 * (hi - mid)
                edges.append((nid, nd.right_id, ">"))
                queue.append((nd.right_id, rx, mid, hi))

    for p_id, c_id, sign_lbl in edges:
        px, py = positions[p_id]
        cx, cy = positions[c_id]
        ax.plot([px, cx], [py, cy], color=COLORS["slate"], linewidth=1.4, zorder=1)
        ax.text(
            0.5 * (px + cx),
            0.5 * (py + cy) + 0.015,
            sign_lbl,
            ha="center",
            va="center",
            fontsize=8,
            color=COLORS["navy"],
            bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none"},
        )

    for nid, (x, y) in positions.items():
        nd = nodes[nid]
        val = float(nd.value[0]) if len(nd.value) == 1 else float(nd.value[1] if len(nd.value) > 1 else nd.value[0])
        if nd.is_leaf or nd.depth == max_plot_depth:
            txt = f"Node {nid}\nn={nd.n_samples:,}\npred={val:.2f}°C"
            fc = "#E6FFFA" if nd.is_leaf else "#F1F5F9"
            ec = COLORS["teal"] if nd.is_leaf else COLORS["slate"]
        else:
            fname = str(f_names[nd.feature_index])
            if len(fname) > 22:
                fname = fname[:20] + ".."
            txt = f"{fname}\n<= {nd.threshold:.2f}\nn={nd.n_samples:,} | {val:.2f}°C"
            fc = "#EFF6FF"
            ec = COLORS["navy"]
        ax.text(
            x,
            y,
            txt,
            ha="center",
            va="center",
            fontsize=7.3,
            zorder=3,
            bbox={"boxstyle": "round,pad=0.3", "fc": fc, "ec": ec, "lw": 1.1},
        )

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0.05, 1.10)
    ax.set_title("Custom CART DecisionTreeRegressor Top Levels (2015–2022 Training, 24h Temperature)")
    _save(fig, out_path)


def plot_02_tree_depth_bias_variance(tree_df: pd.DataFrame, out_path: Path) -> None:
    df = tree_df[tree_df["experiment"] == "depth_sweep"].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    reg = df[df["task"] == "regression"].copy()
    reg["depth_lbl"] = reg["max_depth"].fillna("None").astype(str)
    x = np.arange(len(reg))
    ax1.plot(x, reg["train_metric"], marker="o", color=COLORS["navy"], linewidth=2.0, label="2015–2022 Train RMSE")
    ax1.plot(x, reg["dev_2023_metric"], marker="s", color=COLORS["orange"], linewidth=2.0, label="2023 Dev RMSE")
    ax1.set_xticks(x, reg["depth_lbl"])
    ax1.set_xlabel("max_depth (min_samples_leaf=20)")
    ax1.set_ylabel("Temperature RMSE (°C, Lower is Better)")
    ax1.set_title("Custom CART Regression: Depth vs Bias-Variance")
    ax1.legend()

    cls = df[df["task"] == "classification"].copy()
    cls["depth_lbl"] = cls["max_depth"].fillna("None").astype(str)
    x2 = np.arange(len(cls))
    ax2.plot(x2, cls["train_metric"], marker="o", color=COLORS["navy"], linewidth=2.0, label="2015–2022 Train PR-AUC")
    ax2.plot(x2, cls["dev_2023_metric"], marker="s", color=COLORS["teal"], linewidth=2.0, label="2023 Dev PR-AUC")
    ax2.set_xticks(x2, cls["depth_lbl"])
    ax2.set_xlabel("max_depth (min_samples_leaf=20)")
    ax2.set_ylabel("Rain Average Precision (Higher is Better)")
    ax2.set_title("Custom CART Classification: Depth vs Overfitting")
    ax2.legend()
    _save(fig, out_path)


def plot_03_tree_leaf_complexity(tree_df: pd.DataFrame, out_path: Path) -> None:
    df = tree_df[tree_df["experiment"] == "leaf_sweep"].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    reg = df[df["task"] == "regression"].sort_values("min_samples_leaf")
    x = np.arange(len(reg))
    ax1.plot(x, reg["train_metric"], marker="o", color=COLORS["navy"], label="Train RMSE")
    ax1.plot(x, reg["dev_2023_metric"], marker="s", color=COLORS["orange"], label="2023 Dev RMSE")
    ax1.set_xticks(x, reg["min_samples_leaf"].astype(int).astype(str))
    ax1.set_xlabel("min_samples_leaf (max_depth=12)")
    ax1.set_ylabel("Temperature RMSE (°C)")
    ax1.set_title("Leaf Regularization: Temperature Regression")
    ax1.legend()

    cls = df[df["task"] == "classification"].sort_values("min_samples_leaf")
    x2 = np.arange(len(cls))
    ax2.plot(x2, cls["train_metric"], marker="o", color=COLORS["navy"], label="Train PR-AUC")
    ax2.plot(x2, cls["dev_2023_metric"], marker="s", color=COLORS["teal"], label="2023 Dev PR-AUC")
    ax2.set_xticks(x2, cls["min_samples_leaf"].astype(int).astype(str))
    ax2.set_xlabel("min_samples_leaf (max_depth=12)")
    ax2.set_ylabel("Rain Average Precision (PR-AUC)")
    ax2.set_title("Leaf Regularization: Rain Classification")
    ax2.legend()
    _save(fig, out_path)


def plot_04_bagging_estimator_comparison(curves_df: pd.DataFrame, out_path: Path) -> None:
    df = curves_df[curves_df["family"] == "Bagging"].copy()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    reg = df[df["task"] == "regression"].sort_values("n_estimators")
    ax1.plot(reg["n_estimators"], reg["dev_2023_metric"], marker="o", color=COLORS["navy"], linewidth=2.0, label="Bagging (Custom Subset)")
    if not reg.empty:
        ax1.axhline(float(reg["single_tree_dev_metric"].iloc[0]), linestyle="--", color=COLORS["orange"], label="Single Tree Baseline")
    ax1.set_xlabel("Number of Bootstrap Trees")
    ax1.set_ylabel("2023 Dev Temperature RMSE (°C)")
    ax1.set_title("Custom Bagging Variance Reduction (Regression)")
    ax1.legend()

    cls = df[df["task"] == "classification"].sort_values("n_estimators")
    ax2.plot(cls["n_estimators"], cls["dev_2023_metric"], marker="s", color=COLORS["teal"], linewidth=2.0, label="Bagging (Custom Subset)")
    if not cls.empty:
        ax2.axhline(float(cls["single_tree_dev_metric"].iloc[0]), linestyle="--", color=COLORS["orange"], label="Single Tree Baseline")
    ax2.set_xlabel("Number of Bootstrap Trees")
    ax2.set_ylabel("2023 Dev Rain Average Precision")
    ax2.set_title("Custom Bagging Variance Reduction (Classification)")
    ax2.legend()
    _save(fig, out_path)


def plot_05_random_forest_convergence(curves_df: pd.DataFrame, rf_sub_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    rf_reg = curves_df[(curves_df["family"] == "RandomForest") & (curves_df["task"] == "regression")].sort_values("n_estimators")
    rf_cls = curves_df[(curves_df["family"] == "RandomForest") & (curves_df["task"] == "classification")].sort_values("n_estimators")
    if not rf_reg.empty:
        ax1.plot(rf_reg["n_estimators"], rf_reg["dev_2023_metric"], marker="o", color=COLORS["navy"], label="Reg RMSE (°C)")
    ax1_t = ax1.twinx()
    if not rf_cls.empty:
        ax1_t.plot(rf_cls["n_estimators"], rf_cls["dev_2023_metric"], marker="s", color=COLORS["teal"], label="Cls PR-AUC")
    ax1.set_xlabel("n_estimators (Custom RF Subset)")
    ax1.set_ylabel("2023 Dev RMSE (°C)", color=COLORS["navy"])
    ax1_t.set_ylabel("2023 Dev PR-AUC", color=COLORS["teal"])
    ax1.set_title("Custom Random Forest Estimator Convergence")

    sub = rf_sub_df.copy()
    if not sub.empty:
        x = np.arange(len(sub))
        ax2.bar(x - 0.18, sub["tree_corr"], width=0.36, color=COLORS["orange"], label="Mean Tree Correlation")
        ax2.bar(x + 0.18, sub["dev_metric_norm"], width=0.36, color=COLORS["blue"], label="2023 Dev RMSE (°C)")
        ax2.set_xticks(x, sub["max_features_label"], rotation=15, ha="right")
    ax2.set_title("Feature Subsampling vs Inter-Tree Correlation (Reg)")
    ax2.legend()
    _save(fig, out_path)


def plot_06_random_forest_oob_diagnostics(oob_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    reg = oob_df[oob_df["task"] == "regression"].sort_values("n_estimators")
    if not reg.empty:
        ax1.plot(reg["n_estimators"], reg["oob_metric"], marker="o", color=COLORS["purple"], label="OOB R² (Diagnostic Only)")
        ax1.plot(reg["n_estimators"], reg["dev_r2_or_acc"], marker="s", color=COLORS["navy"], label="2023 Dev R² (Chronological)")
    ax1.set_xlabel("n_estimators")
    ax1.set_ylabel("R² Score")
    ax1.set_title("RF Regression: OOB Diagnostic vs 2023 Dev R²")
    ax1.legend()

    cls = oob_df[oob_df["task"] == "classification"].sort_values("n_estimators")
    if not cls.empty:
        ax2.plot(cls["n_estimators"], cls["oob_metric"], marker="o", color=COLORS["purple"], label="OOB Accuracy (Diagnostic Only)")
        ax2.plot(cls["n_estimators"], cls["dev_r2_or_acc"], marker="s", color=COLORS["teal"], label="2023 Dev Accuracy (Chronological)")
    ax2.set_xlabel("n_estimators")
    ax2.set_ylabel("Accuracy (Diagnostic Only)")
    ax2.set_title("RF Classification: OOB Diagnostic vs 2023 Dev")
    ax2.legend()
    _save(fig, out_path)


def plot_07_adaboost_learning_curve(ada_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    if not ada_df.empty:
        ax1.plot(ada_df["stage"], ada_df["train_error"], color=COLORS["navy"], linewidth=1.8, label="Train Classification Error")
        ax1.plot(ada_df["stage"], ada_df["weak_learner_weighted_error"], color=COLORS["orange"], linewidth=1.5, linestyle="--", label="Weighted Weak Learner Error")
        ax2.plot(ada_df["stage"], ada_df["dev_2023_ap"], color=COLORS["teal"], linewidth=2.0, label="2023 Dev PR-AUC (Ranking)")
    ax1.set_xlabel("Boosting Stage (m)")
    ax1.set_ylabel("Error Rate")
    ax1.set_title("Custom Binary AdaBoost Training Dynamics")
    ax1.legend()
    ax2.set_xlabel("Boosting Stage (m)")
    ax2.set_ylabel("2023 Dev Average Precision")
    ax2.set_title("Custom Binary AdaBoost Stage-wise 2023 Ranking")
    ax2.legend()
    _save(fig, out_path)


def plot_08_gradient_boosting_learning_curve(gb_reg_hist: dict[str, Any], gb_cls_hist: dict[str, Any], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    tr_r = gb_reg_hist.get("train_loss", [])
    dv_r = gb_reg_hist.get("dev_loss", [])
    if tr_r:
        stages = np.arange(1, len(tr_r) + 1)
        ax1.plot(stages, np.sqrt(tr_r), color=COLORS["navy"], label="Train RMSE (°C)")
        if dv_r:
            ax1.plot(stages, np.sqrt(dv_r), color=COLORS["orange"], label="2023 Dev RMSE (°C)")
        best_r = int(gb_reg_hist.get("best_iteration", len(tr_r)))
        ax1.axvline(best_r, color=COLORS["red"], linestyle="--", label=f"2023 Early Stop (m={best_r})")
    ax1.set_xlabel("Boosting Stages")
    ax1.set_ylabel("RMSE (°C)")
    ax1.set_title("Custom GradientBoostingRegressor Learning Curve")
    ax1.legend()

    tr_c = gb_cls_hist.get("train_loss", [])
    dv_c = gb_cls_hist.get("dev_loss", [])
    if tr_c:
        stages_c = np.arange(1, len(tr_c) + 1)
        ax2.plot(stages_c, tr_c, color=COLORS["navy"], label="Train Binary Log-Loss")
        if dv_c:
            ax2.plot(stages_c, dv_c, color=COLORS["teal"], label="2023 Dev Binary Log-Loss")
        best_c = int(gb_cls_hist.get("best_iteration", len(tr_c)))
        ax2.axvline(best_c, color=COLORS["red"], linestyle="--", label=f"2023 Early Stop (m={best_c})")
    ax2.set_xlabel("Boosting Stages")
    ax2.set_ylabel("Binary Log-Loss")
    ax2.set_title("Custom GradientBoostingClassifier Learning Curve")
    ax2.legend()
    _save(fig, out_path)


def plot_09_temperature_model_leaderboard(reg_lb: pd.DataFrame, out_path: Path) -> None:
    df = reg_lb.sort_values("eval_2024_rmse", ascending=True).head(18)
    fig, ax = plt.subplots(figsize=(11.5, max(5.2, 0.36 * len(df) + 1.4)))
    y = np.arange(len(df))
    colors = [
        COLORS["gray"] if "Baseline" in str(f) or "Linear" in str(f)
        else (COLORS["gold"] if "subset" in str(s).lower() else COLORS["navy"])
        for f, s in zip(df["model_family"], df["train_scope"])
    ]
    labels = [f"{m} [{sc}]" for m, sc in zip(df["model_label"], df["train_scope"])]
    ax.barh(y, df["eval_2024_rmse"], color=colors, height=0.68)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Frozen 2024 Temperature RMSE (°C, Lower is Better)")
    ax.set_title("Frozen 2024 Temperature Regression Leaderboard (Full-Data vs Subset & Baselines)")
    for yi, val in zip(y, df["eval_2024_rmse"]):
        ax.text(float(val) + 0.015, yi, f"{float(val):.4f}", va="center", fontsize=7.8)
    ax.set_xlim(0.0, float(df["eval_2024_rmse"].max()) * 1.15)
    _save(fig, out_path)


def plot_10_temperature_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, model_name: str, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
    stride = max(1, len(y_true) // 2500)
    ax1.scatter(y_true[::stride], y_pred[::stride], s=8, alpha=0.35, color=COLORS["navy"])
    lo = float(min(np.min(y_true), np.min(y_pred)))
    hi = float(max(np.max(y_true), np.max(y_pred)))
    ax1.plot([lo, hi], [lo, hi], color=COLORS["red"], linestyle="--", linewidth=1.4, label="Ideal y = x")
    ax1.set_xlabel("Actual 2024 Temperature at t+24h (°C)")
    ax1.set_ylabel("Predicted Temperature (°C)")
    ax1.set_title(f"2024 Actual vs Predicted: {model_name}")
    ax1.legend()

    res = y_pred - y_true
    ax2.hist(res, bins=45, color=COLORS["teal"], edgecolor="white", alpha=0.88)
    ax2.axvline(0.0, color=COLORS["navy"], linewidth=1.2)
    ax2.axvline(float(np.mean(res)), color=COLORS["orange"], linestyle="--", label=f"MBE = {np.mean(res):+.3f} °C")
    ax2.set_xlabel("Prediction Residual (Pred - Actual, °C)")
    ax2.set_ylabel("2024 Origin Count")
    ax2.set_title("2024 Residual Distribution")
    ax2.legend()
    _save(fig, out_path)


def plot_11_temperature_forecast_timeseries(
    origins: pd.DatetimeIndex,
    y_true: np.ndarray,
    pred_best: np.ndarray,
    pred_ridge: np.ndarray,
    best_name: str,
    out_path: Path,
) -> None:
    # Show a 21-day transitional spring window + 21-day summer peak window if available
    n = len(origins)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 6.2))
    w1_start = min(max(0, n // 4), max(0, n - 504))
    w1_end = min(n, w1_start + 504)
    ax1.plot(origins[w1_start:w1_end], y_true[w1_start:w1_end], color="black", linewidth=1.3, label="Actual ERA5")
    ax1.plot(origins[w1_start:w1_end], pred_ridge[w1_start:w1_end], color=COLORS["gray"], linewidth=1.0, alpha=0.85, label="Ridge 140F")
    ax1.plot(origins[w1_start:w1_end], pred_best[w1_start:w1_end], color=COLORS["teal"], linewidth=1.1, label=best_name)
    ax1.set_ylabel("2m Temp (°C)")
    ax1.set_title("Frozen 2024 24h-Ahead Forecast Trajectory: Spring Window")
    ax1.legend(loc="upper left", ncol=3, fontsize=8)

    w2_start = min(max(0, n // 2), max(0, n - 504))
    w2_end = min(n, w2_start + 504)
    ax2.plot(origins[w2_start:w2_end], y_true[w2_start:w2_end], color="black", linewidth=1.3, label="Actual ERA5")
    ax2.plot(origins[w2_start:w2_end], pred_ridge[w2_start:w2_end], color=COLORS["gray"], linewidth=1.0, alpha=0.85, label="Ridge 140F")
    ax2.plot(origins[w2_start:w2_end], pred_best[w2_start:w2_end], color=COLORS["orange"], linewidth=1.1, label=best_name)
    ax2.set_ylabel("2m Temp (°C)")
    ax2.set_xlabel("UTC Forecast Origin (2024)")
    ax2.set_title("Frozen 2024 24h-Ahead Forecast Trajectory: Summer Window")
    ax2.legend(loc="upper left", ncol=3, fontsize=8)
    _save(fig, out_path)


def plot_12_precipitation_model_leaderboard(cls_lb: pd.DataFrame, out_path: Path) -> None:
    df = cls_lb.dropna(subset=["eval_2024_pr_auc"]).sort_values("eval_2024_pr_auc", ascending=False).head(18)
    fig, ax = plt.subplots(figsize=(11.5, max(5.2, 0.36 * len(df) + 1.4)))
    y = np.arange(len(df))
    colors = [
        COLORS["gray"] if "Baseline" in str(f) or "Linear" in str(f)
        else (COLORS["gold"] if "subset" in str(s).lower() else COLORS["teal"])
        for f, s in zip(df["model_family"], df["train_scope"])
    ]
    labels = [f"{m} [{sc}]" for m, sc in zip(df["model_label"], df["train_scope"])]
    ax.barh(y, df["eval_2024_pr_auc"], color=colors, height=0.68)
    ax.set_yticks(y, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Frozen 2024 Average Precision (PR-AUC, Higher is Better)")
    ax.set_title("Frozen 2024 Precipitation Classification Leaderboard (Full-Data vs Subset)")
    for yi, val in zip(y, df["eval_2024_pr_auc"]):
        ax.text(float(val) + 0.008, yi, f"{float(val):.4f}", va="center", fontsize=7.8)
    ax.set_xlim(0.0, min(1.08, float(df["eval_2024_pr_auc"].max()) * 1.15))
    _save(fig, out_path)


def plot_13_precipitation_roc_curves(roc_curves: list[dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    palette = [COLORS["navy"], COLORS["teal"], COLORS["orange"], COLORS["purple"], COLORS["blue"], COLORS["gold"], COLORS["gray"]]
    for i, item in enumerate(roc_curves):
        ax.plot(item["fpr"], item["tpr"], color=palette[i % len(palette)], linewidth=1.8, label=f"{item['label']} (AUC={item['auc']:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color=COLORS["gray"], label="Random (0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Frozen 2024 ROC Curves (24h Rain >= 1.0 mm)")
    ax.legend(loc="lower right", fontsize=8)
    _save(fig, out_path)


def plot_14_precipitation_pr_curves(pr_curves: list[dict[str, Any]], prevalence: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    palette = [COLORS["navy"], COLORS["teal"], COLORS["orange"], COLORS["purple"], COLORS["blue"], COLORS["gold"], COLORS["gray"]]
    for i, item in enumerate(pr_curves):
        ax.plot(item["recall"], item["precision"], color=palette[i % len(palette)], linewidth=1.8, label=f"{item['label']} (AP={item['ap']:.4f})")
    ax.axhline(prevalence, linestyle="--", color=COLORS["gray"], label=f"2024 Prevalence ({prevalence:.4f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Frozen 2024 Precision-Recall Curves (24h Rain >= 1.0 mm)")
    ax.legend(loc="lower left", fontsize=8)
    _save(fig, out_path)


def plot_15_precipitation_confusion_matrices(cm_default: np.ndarray, cm_tuned: np.ndarray, thr_tuned: float, model_name: str, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, cm, title in (
        (ax1, cm_default, f"{model_name} (Default t=0.50)"),
        (ax2, cm_tuned, f"{model_name} (2023-Tuned t={thr_tuned:.3f})"),
    ):
        ax.grid(False)
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], ["Pred Dry (0)", "Pred Rain (1)"])
        ax.set_yticks([0, 1], ["Actual Dry (0)", "Actual Rain (1)"])
        ax.set_title(title)
        vmax = max(1, int(np.max(cm)))
        for r in range(2):
            for c in range(2):
                val = int(cm[r, c])
                ax.text(c, r, f"{val:,}", ha="center", va="center", color="white" if val > 0.55 * vmax else "#0F172A", fontsize=11, fontweight="bold")
    _save(fig, out_path)


def plot_16_probability_calibration(calib_curves: list[dict[str, Any]], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1.2, label="Perfect Calibration")
    palette = [COLORS["navy"], COLORS["teal"], COLORS["orange"], COLORS["purple"], COLORS["gold"]]
    for i, item in enumerate(calib_curves):
        ax.plot(item["mean_pred"], item["frac_pos"], marker="o", linewidth=1.8, color=palette[i % len(palette)], label=f"{item['label']} (ECE={item['ece']:.4f})")
    ax.set_xlabel("Mean Predicted Probability (2024)")
    ax.set_ylabel("Observed Positive Fraction (2024)")
    ax.set_title("2024 Reliability Diagrams (Calibrators Fitted on 2023 Only)")
    ax.legend(loc="upper left", fontsize=8)
    _save(fig, out_path)


def plot_17_weather_regime_regression_errors(reg_err_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    sub = reg_err_df.sort_values("regime_id")
    x = np.arange(len(sub))
    w = 0.35
    ax.bar(x - w / 2, sub["ridge_rmse"], width=w, color=COLORS["gray"], label="Ridge 140F (Task 06 Ref)")
    ax.bar(x + w / 2, sub["ensemble_rmse"], width=w, color=COLORS["navy"], label="Selected 2023 Ensemble")
    labels = [f"R{int(r)} ({n})\nn={int(cnt)}" for r, n, cnt in zip(sub["regime_id"], sub["regime_name"], sub["count"])]
    ax.set_xticks(x, labels, rotation=14, ha="right", fontsize=8)
    ax.set_ylabel("2024 Temperature RMSE (°C)")
    ax.set_ylim(0.0, float(max(sub["ridge_rmse"].max(), sub["ensemble_rmse"].max())) * 1.2)
    ax.set_title("2024 Temperature RMSE Across Descriptive Weather Regimes")
    ax.legend(loc="upper left")
    _save(fig, out_path)


def plot_18_weather_regime_classification_errors(cls_err_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.8))
    sub = cls_err_df.sort_values("regime_id")
    x = np.arange(len(sub))
    w = 0.35
    labels = [f"R{int(r)} ({n})\npos={int(p)}/{int(cnt)}" for r, n, p, cnt in zip(sub["regime_id"], sub["regime_name"], sub["pos_count"], sub["count"])]

    ax1.bar(x - w / 2, sub["logreg_ap"].fillna(0.0), width=w, color=COLORS["gray"], label="LogReg 140F AP")
    ax1.bar(x + w / 2, sub["ensemble_ap"].fillna(0.0), width=w, color=COLORS["teal"], label="Selected Ensemble AP")
    ax1.set_xticks(x, labels, rotation=15, ha="right", fontsize=7.8)
    ax1.set_ylim(0.0, 1.12)
    ax1.set_ylabel("2024 Average Precision")
    ax1.set_title("2024 Rain Detection AP by Weather Regime")
    ax1.legend()

    ax2.bar(x - w / 2, 100.0 * sub["logreg_fnr"].fillna(0.0), width=w, color=COLORS["orange"], label="LogReg FNR (%)")
    ax2.bar(x + w / 2, 100.0 * sub["ensemble_fnr"].fillna(0.0), width=w, color=COLORS["navy"], label="Selected Ensemble FNR (%)")
    ax2.set_xticks(x, labels, rotation=15, ha="right", fontsize=7.8)
    ax2.set_ylim(0.0, 108.0)
    ax2.set_ylabel("False Negative Rate (%)")
    ax2.set_title("2024 Miss Rate (FNR) by Weather Regime")
    ax2.legend()
    _save(fig, out_path)


def plot_19_summer_rain_detection(summer_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7))
    if not summer_df.empty:
        x = np.arange(len(summer_df))
        labels = [f"{s}\n({m})" for s, m in zip(summer_df["slice_label"], summer_df["model_label"])]
        ax1.bar(x - 0.18, 100.0 * summer_df["recall"].fillna(0.0), width=0.36, color=COLORS["teal"], label="Recall (%)")
        ax1.bar(x + 0.18, 100.0 * summer_df["fnr"].fillna(0.0), width=0.36, color=COLORS["red"], label="FNR (%)")
        ax1.set_xticks(x, labels, rotation=22, ha="right", fontsize=7.5)
        ax1.set_ylim(0.0, 108.0)
        ax1.set_ylabel("Rate (%)")
        ax1.set_title("Rare-Rain Recall vs FNR (Separate Denominators)")
        ax1.legend()

        ax2.bar(x, 100.0 * summer_df["fpr"].fillna(0.0), width=0.52, color=COLORS["orange"])
        ax2.set_xticks(x, labels, rotation=22, ha="right", fontsize=7.5)
        ax2.set_ylabel("False Positive Rate (%)")
        ax2.set_title("False Positive Tradeoff on R2 & JJA Summer Slices")
    _save(fig, out_path)


def plot_20_permutation_feature_importance(perm_reg_df: pd.DataFrame, perm_cls_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.8))
    r_top = perm_reg_df.head(15)
    y1 = np.arange(len(r_top))
    ax1.barh(y1, r_top["importance_mean"], xerr=r_top["importance_std"], color=COLORS["navy"], height=0.68)
    ax1.set_yticks(y1, r_top["feature_name"], fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("24h-Block Permutation RMSE Increase (°C)")
    ax1.set_title("Top 15 Temperature Features (Block Permutation)")

    c_top = perm_cls_df.head(15)
    y2 = np.arange(len(c_top))
    ax2.barh(y2, c_top["importance_mean"], xerr=c_top["importance_std"], color=COLORS["teal"], height=0.68)
    ax2.set_yticks(y2, c_top["feature_name"], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("24h-Block Permutation AP Drop")
    ax2.set_title("Top 15 Precipitation Features (Block Permutation)")
    _save(fig, out_path)


def plot_21_grouped_feature_importance(grp_reg_df: pd.DataFrame, grp_cls_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    y1 = np.arange(len(grp_reg_df))
    ax1.barh(y1, grp_reg_df["importance_mean"], xerr=grp_reg_df["importance_std"], color=COLORS["navy"], height=0.65)
    ax1.set_yticks(y1, [f"{g} ({c})" for g, c in zip(grp_reg_df["physical_group"], grp_reg_df["feature_count"])], fontsize=8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Block Permutation RMSE Increase (°C)")
    ax1.set_title("Grouped Feature Importance: 24h Temperature")

    y2 = np.arange(len(grp_cls_df))
    ax2.barh(y2, grp_cls_df["importance_mean"], xerr=grp_cls_df["importance_std"], color=COLORS["teal"], height=0.65)
    ax2.set_yticks(y2, [f"{g} ({c})" for g, c in zip(grp_cls_df["physical_group"], grp_cls_df["feature_count"])], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Block Permutation AP Drop")
    ax2.set_title("Grouped Feature Importance: 24h Precipitation")
    _save(fig, out_path)


def plot_22_model_explainability(
    shap_reg_df: pd.DataFrame | None,
    shap_cls_df: pd.DataFrame | None,
    fallback_reg_df: pd.DataFrame,
    fallback_cls_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4))
    if shap_reg_df is not None and not shap_reg_df.empty:
        top1 = shap_reg_df.head(12)
        y1 = np.arange(len(top1))
        ax1.barh(y1, top1["mean_abs_shap"], color=COLORS["blue"], height=0.68)
        ax1.set_yticks(y1, top1["feature_name"], fontsize=7.8)
        ax1.invert_yaxis()
        ax1.set_xlabel("Mean |SHAP Value| (°C impact on 2024 sample)")
        ax1.set_title(f"TreeExplainer SHAP: {top1['model_label'].iloc[0]}")
    else:
        top1 = fallback_reg_df.head(12)
        y1 = np.arange(len(top1))
        ax1.barh(y1, top1["importance_mean"], color=COLORS["blue"], height=0.68)
        ax1.set_yticks(y1, top1["feature_name"], fontsize=7.8)
        ax1.invert_yaxis()
        ax1.set_xlabel("Row Permutation RMSE Increase (°C)")
        ax1.set_title("Temperature Importance (SHAP Unavailable Fallback)")

    if shap_cls_df is not None and not shap_cls_df.empty:
        top2 = shap_cls_df.head(12)
        y2 = np.arange(len(top2))
        ax2.barh(y2, top2["mean_abs_shap"], color=COLORS["purple"], height=0.68)
        ax2.set_yticks(y2, top2["feature_name"], fontsize=7.8)
        ax2.invert_yaxis()
        ax2.set_xlabel("Mean |SHAP Value| (Log-Odds impact on 2024 sample)")
        ax2.set_title(f"TreeExplainer SHAP: {top2['model_label'].iloc[0]}")
    else:
        top2 = fallback_cls_df.head(12)
        y2 = np.arange(len(top2))
        ax2.barh(y2, top2["importance_mean"], color=COLORS["purple"], height=0.68)
        ax2.set_yticks(y2, top2["feature_name"], fontsize=7.8)
        ax2.invert_yaxis()
        ax2.set_xlabel("Row Permutation AP Drop")
        ax2.set_title("Precipitation Importance (SHAP Unavailable Fallback)")
    _save(fig, out_path)


def plot_23_walk_forward_validation(wf_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7))
    palette = [COLORS["gray"], COLORS["navy"], COLORS["teal"], COLORS["orange"], COLORS["purple"]]
    reg = wf_df[wf_df["task"] == "regression"]
    for i, (m, sub) in enumerate(reg.groupby("model_label")):
        sub = sub.sort_values("eval_year")
        ax1.plot(sub["eval_year"], sub["primary_metric"], marker="o", color=palette[i % len(palette)], linewidth=1.8, label=m)
    ax1.set_xlabel("Walk-Forward Evaluation Year (Within 2015–2022 Train Period)")
    ax1.set_ylabel("Temperature RMSE (°C)")
    ax1.set_title("Expanding Walk-Forward Temperature Stability")
    ax1.legend(fontsize=8)

    cls = wf_df[wf_df["task"] == "classification"]
    for i, (m, sub) in enumerate(cls.groupby("model_label")):
        sub = sub.sort_values("eval_year")
        ax2.plot(sub["eval_year"], sub["primary_metric"], marker="s", color=palette[i % len(palette)], linewidth=1.8, label=m)
    ax2.set_xlabel("Walk-Forward Evaluation Year (Within 2015–2022 Train Period)")
    ax2.set_ylabel("Rain Average Precision (PR-AUC)")
    ax2.set_title("Expanding Walk-Forward Precipitation Stability")
    ax2.legend(fontsize=8)
    _save(fig, out_path)


def plot_24_model_complexity_vs_performance(rt_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7))
    reg = rt_df[(rt_df["task"] == "regression") & (rt_df["n_trees"] > 0)]
    if not reg.empty:
        ax1.scatter(reg["n_trees"], reg["eval_2024_metric"], s=55, color=COLORS["navy"], alpha=0.85)
        for _, r in reg.iterrows():
            ax1.annotate(str(r["model_label"])[:18], (r["n_trees"], r["eval_2024_metric"]), fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax1.set_xlabel("Total Ensemble Trees")
    ax1.set_ylabel("2024 Temperature RMSE (°C)")
    ax1.set_title("Complexity vs Performance: Regression")

    cls = rt_df[(rt_df["task"] == "classification") & (rt_df["n_trees"] > 0)]
    if not cls.empty:
        ax2.scatter(cls["n_trees"], cls["eval_2024_metric"], s=55, color=COLORS["teal"], alpha=0.85)
        for _, r in cls.iterrows():
            ax2.annotate(str(r["model_label"])[:18], (r["n_trees"], r["eval_2024_metric"]), fontsize=7, xytext=(4, 2), textcoords="offset points")
    ax2.set_xlabel("Total Ensemble Trees")
    ax2.set_ylabel("2024 Rain Average Precision")
    ax2.set_title("Complexity vs Performance: Classification")
    _save(fig, out_path)


def plot_25_training_inference_cost(rt_df: pd.DataFrame, out_path: Path) -> None:
    df = rt_df.sort_values("fit_duration_sec", ascending=False, na_position="last").head(18)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, max(5.0, 0.33 * len(df) + 1.2)))
    y = np.arange(len(df))
    labels = [f"{r['model_label']} ({r['task'][:3]})" for _, r in df.iterrows()]

    fit_vals = df["fit_duration_sec"].to_numpy(dtype=np.float64)
    fit_ok = np.isfinite(fit_vals) & (fit_vals > 0.0)
    if np.any(fit_ok):
        ax1.barh(y[fit_ok], fit_vals[fit_ok], color=COLORS["navy"], height=0.65)
    ax1.set_xscale("log")
    x1_lo = max(1e-5, ax1.get_xlim()[0] * 1.15)
    for idx, ok in enumerate(fit_ok):
        if not ok:
            ax1.text(x1_lo, idx, "unavailable" if np.isnan(fit_vals[idx]) else "0.0s (rule)", va="center", fontsize=7, color=COLORS["gray"])
    ax1.set_yticks(y, labels, fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("Training Time (s, Log Scale)")
    ax1.set_title("Training Runtime Comparison (Thread Budget Controlled)")

    inf_vals = df["infer_duration_sec"].to_numpy(dtype=np.float64)
    inf_ok = np.isfinite(inf_vals) & (inf_vals > 0.0)
    if np.any(inf_ok):
        ax2.barh(y[inf_ok], inf_vals[inf_ok], color=COLORS["orange"], height=0.65)
    ax2.set_xscale("log")
    x2_lo = max(1e-5, ax2.get_xlim()[0] * 1.15)
    for idx, ok in enumerate(inf_ok):
        if not ok:
            ax2.text(x2_lo, idx, "N/A (unavailable)" if np.isnan(inf_vals[idx]) else "0.0s", va="center", fontsize=7, color=COLORS["gray"])
    ax2.set_yticks(y, [""] * len(y))
    ax2.set_ylim(ax1.get_ylim())
    ax2.set_xlabel("2024 Inference Time (s, Log Scale)")
    ax2.set_title("2024 Inference Latency Comparison")
    _save(fig, out_path)


def plot_26_paired_metric_uncertainty(unc_rows: list[dict[str, Any]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))
    reg_u = [r for r in unc_rows if r["metric"] in {"rmse", "mae"}]
    if reg_u:
        y = np.arange(len(reg_u))
        pts = np.array([r["point_diff_a_minus_b"] for r in reg_u])
        lo = pts - np.array([r["ci_95_low"] for r in reg_u])
        hi = np.array([r["ci_95_high"] for r in reg_u]) - pts
        ax1.errorbar(pts, y, xerr=[np.maximum(0.0, lo), np.maximum(0.0, hi)], fmt="o", color=COLORS["navy"], capsize=4)
        ax1.axvline(0.0, color=COLORS["red"], linestyle="--", linewidth=1.1)
        ax1.set_yticks(y, [f"{r['comparison']}\n[{r['metric'].upper()}, L={r['block_length_hours']}h]" for r in reg_u], fontsize=7.8)
        ax1.invert_yaxis()
        ax1.set_xlabel("Paired Difference (A - B, Negative = A Better)")
        ax1.set_title("2024 Temperature Block-Bootstrap 95% CIs")

    cls_u = [r for r in unc_rows if r["metric"] in {"ap", "brier"}]
    if cls_u:
        y2 = np.arange(len(cls_u))
        pts2 = np.array([r["point_diff_a_minus_b"] for r in cls_u])
        lo2 = pts2 - np.array([r["ci_95_low"] for r in cls_u])
        hi2 = np.array([r["ci_95_high"] for r in cls_u]) - pts2
        ax2.errorbar(pts2, y2, xerr=[np.maximum(0.0, lo2), np.maximum(0.0, hi2)], fmt="s", color=COLORS["teal"], capsize=4)
        ax2.axvline(0.0, color=COLORS["red"], linestyle="--", linewidth=1.1)
        ax2.set_yticks(y2, [f"{r['comparison']}\n[{r['metric'].upper()}, L={r['block_length_hours']}h]" for r in cls_u], fontsize=7.8)
        ax2.invert_yaxis()
        ax2.set_xlabel("Paired Difference (A - B)")
        ax2.set_title("2024 Classification Block-Bootstrap 95% CIs")
    _save(fig, out_path)


def generate_ensemble_figures(
    *,
    figures_dir: Path,
    sample_tree_reg: Any,
    tree_df: pd.DataFrame,
    curves_df: pd.DataFrame,
    rf_sub_df: pd.DataFrame,
    oob_df: pd.DataFrame,
    ada_df: pd.DataFrame,
    gb_reg_hist: dict[str, Any],
    gb_cls_hist: dict[str, Any],
    reg_lb: pd.DataFrame,
    eval_origins: pd.DatetimeIndex,
    y_reg_eval: np.ndarray,
    best_reg_pred: np.ndarray,
    ridge_reg_pred: np.ndarray,
    best_reg_name: str,
    cls_lb: pd.DataFrame,
    roc_curves: list[dict[str, Any]],
    pr_curves: list[dict[str, Any]],
    eval_prevalence: float,
    cm_default: np.ndarray,
    cm_tuned: np.ndarray,
    thr_tuned: float,
    best_cls_name: str,
    calib_curves: list[dict[str, Any]],
    regime_reg_df: pd.DataFrame,
    regime_cls_df: pd.DataFrame,
    summer_df: pd.DataFrame,
    perm_reg_df: pd.DataFrame,
    perm_cls_df: pd.DataFrame,
    grp_reg_df: pd.DataFrame,
    grp_cls_df: pd.DataFrame,
    shap_reg_df: pd.DataFrame | None,
    shap_cls_df: pd.DataFrame | None,
    perm_row_reg_df: pd.DataFrame,
    perm_row_cls_df: pd.DataFrame,
    wf_df: pd.DataFrame,
    rt_df: pd.DataFrame,
    unc_rows: list[dict[str, Any]],
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [figures_dir / name for name in TASK07_FIGURE_FILES]

    plot_01_decision_tree_structure(sample_tree_reg, paths[0])
    plot_02_tree_depth_bias_variance(tree_df, paths[1])
    plot_03_tree_leaf_complexity(tree_df, paths[2])
    plot_04_bagging_estimator_comparison(curves_df, paths[3])
    plot_05_random_forest_convergence(curves_df, rf_sub_df, paths[4])
    plot_06_random_forest_oob_diagnostics(oob_df, paths[5])
    plot_07_adaboost_learning_curve(ada_df, paths[6])
    plot_08_gradient_boosting_learning_curve(gb_reg_hist, gb_cls_hist, paths[7])
    plot_09_temperature_model_leaderboard(reg_lb, paths[8])
    plot_10_temperature_actual_vs_predicted(y_reg_eval, best_reg_pred, best_reg_name, paths[9])
    plot_11_temperature_forecast_timeseries(eval_origins, y_reg_eval, best_reg_pred, ridge_reg_pred, best_reg_name, paths[10])
    plot_12_precipitation_model_leaderboard(cls_lb, paths[11])
    plot_13_precipitation_roc_curves(roc_curves, paths[12])
    plot_14_precipitation_pr_curves(pr_curves, eval_prevalence, paths[13])
    plot_15_precipitation_confusion_matrices(cm_default, cm_tuned, thr_tuned, best_cls_name, paths[14])
    plot_16_probability_calibration(calib_curves, paths[15])
    plot_17_weather_regime_regression_errors(regime_reg_df, paths[16])
    plot_18_weather_regime_classification_errors(regime_cls_df, paths[17])
    plot_19_summer_rain_detection(summer_df, paths[18])
    plot_20_permutation_feature_importance(perm_reg_df, perm_cls_df, paths[19])
    plot_21_grouped_feature_importance(grp_reg_df, grp_cls_df, paths[20])
    plot_22_model_explainability(shap_reg_df, shap_cls_df, perm_row_reg_df, perm_row_cls_df, paths[21])
    plot_23_walk_forward_validation(wf_df, paths[22])
    plot_24_model_complexity_vs_performance(rt_df, paths[23])
    plot_25_training_inference_cost(rt_df, paths[24])
    plot_26_paired_metric_uncertainty(unc_rows, paths[25])

    return paths
