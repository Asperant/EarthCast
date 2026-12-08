"""Reproducible Matplotlib visualization suite for Task 03 modeling reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {
    "navy": "#183153",
    "blue": "#276FBF",
    "teal": "#2A9D8F",
    "orange": "#E76F51",
    "gold": "#E9C46A",
    "slate": "#64748B",
    "light": "#E2E8F0",
    "purple": "#6B46C1",
}

FIGURE_FILES = (
    "01_climatology_month_hour_heatmap.png",
    "02_model_mae_comparison.png",
    "03_model_rmse_comparison.png",
    "04_baseline_skill_scores.png",
    "05_actual_vs_predicted.png",
    "06_forecast_timeseries.png",
    "07_residual_distribution.png",
    "08_residual_autocorrelation.png",
    "09_monthly_error_comparison.png",
    "10_hourly_error_comparison.png",
    "11_feature_group_performance.png",
    "12_train_validation_gap.png",
    "13_singular_value_spectrum.png",
    "14_feature_correlation_diagnostics.png",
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
            "legend.fontsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD5E1",
        }
    )


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_climatology_heatmap(climatology_table: pd.DataFrame, output_path: Path) -> None:
    pivot = climatology_table.pivot(index="month", columns="hour_utc", values="mean_temperature_c")
    fig, ax = plt.subplots(figsize=(11, 5.2))
    im = ax.imshow(pivot.to_numpy(), aspect="auto", cmap="RdYlBu_r", origin="lower")
    ax.set_xticks(np.arange(24))
    ax.set_xticklabels([f"{h:02d}" for h in range(24)])
    ax.set_yticks(np.arange(12))
    ax.set_yticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax.set_xlabel("Target UTC Hour")
    ax.set_ylabel("Calendar Month")
    ax.set_title("Training-Period Historical Climatology (2015-2022 Mean 2 m Temperature)")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("Mean Temperature (°C)")
    _save(fig, output_path)


def _numpy_and_baseline_rows(leaderboard: pd.DataFrame) -> pd.DataFrame:
    mask = leaderboard["implementation"].isin(["Baseline", "NumPy"])
    return leaderboard.loc[mask].copy()


def plot_metric_comparison(
    leaderboard: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> None:
    subset = _numpy_and_baseline_rows(leaderboard).sort_values(metric, ascending=True)
    labels = [
        f"{row['model_name']} ({row['feature_group']})"
        if row["feature_group"] != "none"
        else row["model_name"]
        for _, row in subset.iterrows()
    ]
    values = subset[metric].to_numpy(dtype=float)
    colors = [
        COLORS["teal"]
        if i == 0
        else (COLORS["orange"] if row["implementation"] == "Baseline" else COLORS["blue"])
        for i, (_, row) in enumerate(subset.iterrows())
    ]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, values, color=colors, edgecolor="none", height=0.62)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(ylabel)
    ax.set_title(title)
    x_max = float(np.max(values)) * 1.15
    ax.set_xlim(0, x_max)
    for bar, val in zip(bars, values):
        ax.text(
            val + x_max * 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.3f} °C",
            va="center",
            fontsize=8.5,
            color=COLORS["navy"],
        )
    _save(fig, output_path)


def plot_skill_scores(leaderboard: pd.DataFrame, output_path: Path) -> None:
    subset = _numpy_and_baseline_rows(leaderboard).copy()
    labels = [
        f"{row['model_name']} ({row['feature_group']})"
        if row["feature_group"] != "none"
        else row["model_name"]
        for _, row in subset.iterrows()
    ]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(
        x - width / 2,
        subset["skill_persistence"].to_numpy(dtype=float),
        width,
        label="Skill vs Persistence",
        color=COLORS["blue"],
    )
    ax.bar(
        x + width / 2,
        subset["skill_climatology"].to_numpy(dtype=float),
        width,
        label="Skill vs Climatology",
        color=COLORS["teal"],
    )
    ax.axhline(0.0, color=COLORS["navy"], linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("Validation MSE Skill Score (1 - MSE_model / MSE_ref)")
    ax.set_title("Validation Skill Score Relative to Persistence and Climatology")
    ax.legend(loc="lower right")
    _save(fig, output_path)


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    pred_persistence: np.ndarray,
    pred_best: np.ndarray,
    best_label: str,
    metrics_persistence: dict[str, Any],
    metrics_best: dict[str, Any],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharex=True, sharey=True)
    vmin = float(min(y_true.min(), pred_persistence.min(), pred_best.min())) - 1.0
    vmax = float(max(y_true.max(), pred_persistence.max(), pred_best.max())) + 1.0

    panels = [
        ("Persistence Baseline", pred_persistence, metrics_persistence),
        (best_label, pred_best, metrics_best),
    ]
    for ax, (title, preds, met) in zip(axes, panels):
        hb = ax.hexbin(y_true, preds, gridsize=45, cmap="Blues", mincnt=1, bins="log")
        ax.plot([vmin, vmax], [vmin, vmax], color=COLORS["orange"], linestyle="--", linewidth=1.3, label="1:1 Perfect")
        ax.set_xlim(vmin, vmax)
        ax.set_ylim(vmin, vmax)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title)
        ax.set_xlabel("Observed Temperature at t+24h (°C)")
        ax.text(
            0.04,
            0.95,
            f"RMSE: {met['rmse']:.3f} °C\nMAE: {met['mae']:.3f} °C\nR²: {met['r2']:.4f}\nMBE: {met['mbe']:+.3f} °C",
            transform=ax.transAxes,
            va="top",
            fontsize=8.5,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.9, "edgecolor": "#CBD5E1"},
        )
        ax.legend(loc="lower right")
    axes[0].set_ylabel("Predicted Temperature at t+24h (°C)")
    fig.suptitle("Validation Observed vs Predicted 24 h Temperature (2023-2024)", y=1.02, fontweight="bold")
    cbar = fig.colorbar(hb, ax=axes.ravel().tolist(), pad=0.02, shrink=0.88)
    cbar.set_label("log10(Sample Count)")
    _save(fig, output_path)


def plot_forecast_timeseries(
    val_timestamps: pd.DatetimeIndex,
    y_true: np.ndarray,
    pred_persistence: np.ndarray,
    pred_climatology: np.ndarray,
    pred_best: np.ndarray,
    best_label: str,
    output_path: Path,
) -> None:
    windows = [
        ("Winter Window: 2024-01-10 to 2024-01-24 UTC", "2024-01-10T00:00:00Z", "2024-01-24T00:00:00Z"),
        ("Summer Window: 2024-07-10 to 2024-07-24 UTC", "2024-07-10T00:00:00Z", "2024-07-24T00:00:00Z"),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.8), sharey=False)
    for ax, (subtitle, start_s, end_s) in zip(axes, windows):
        mask = (val_timestamps >= pd.Timestamp(start_s)) & (val_timestamps < pd.Timestamp(end_s))
        ts = val_timestamps[mask]
        ax.plot(ts, y_true[mask], color=COLORS["navy"], linewidth=1.7, label="Observed ERA5")
        ax.plot(ts, pred_persistence[mask], color=COLORS["orange"], linewidth=1.1, alpha=0.85, linestyle="--", label="Persistence")
        ax.plot(ts, pred_climatology[mask], color=COLORS["gold"], linewidth=1.2, alpha=0.9, linestyle=":", label="Climatology")
        ax.plot(ts, pred_best[mask], color=COLORS["teal"], linewidth=1.4, label=best_label)
        ax.set_title(subtitle)
        ax.set_ylabel("Temperature (°C)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.legend(loc="upper right", ncol=4)
    axes[-1].set_xlabel("Target Timestamp (UTC)")
    fig.suptitle("Representative Validation 24 h Forecast Time Series (2024)", y=1.01, fontweight="bold")
    fig.tight_layout()
    _save(fig, output_path)


def plot_residual_distribution(
    y_true: np.ndarray,
    pred_persistence: np.ndarray,
    pred_climatology: np.ndarray,
    pred_best: np.ndarray,
    best_label: str,
    output_path: Path,
) -> None:
    res_pers = pred_persistence - y_true
    res_clim = pred_climatology - y_true
    res_best = pred_best - y_true

    fig, ax = plt.subplots(figsize=(10, 5.0))
    bins = np.linspace(-15.0, 15.0, 76)
    ax.hist(res_clim, bins=bins, density=True, alpha=0.28, color=COLORS["gold"], label=f"Climatology (std={res_clim.std():.2f} °C)")
    ax.hist(res_pers, bins=bins, density=True, alpha=0.35, color=COLORS["orange"], label=f"Persistence (std={res_pers.std():.2f} °C)")
    ax.hist(res_best, bins=bins, density=True, alpha=0.55, color=COLORS["teal"], label=f"{best_label} (std={res_best.std():.2f} °C)")
    ax.axvline(0.0, color=COLORS["navy"], linestyle="--", linewidth=1.1)
    ax.set_xlabel("Validation Forecast Residual: Predicted - Observed (°C)")
    ax.set_ylabel("Probability Density")
    ax.set_title("Validation Residual Distribution (Positive = Overprediction)")
    ax.legend(loc="upper right")
    _save(fig, output_path)


def plot_residual_autocorrelation(
    autocorr_df: pd.DataFrame,
    best_label: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    ax.plot(autocorr_df["lag_hours"], autocorr_df["persistence"], marker="o", markersize=4, color=COLORS["orange"], label="Persistence")
    ax.plot(autocorr_df["lag_hours"], autocorr_df["climatology"], marker="s", markersize=4, color=COLORS["gold"], label="Climatology")
    ax.plot(autocorr_df["lag_hours"], autocorr_df["best_regression"], marker="^", markersize=4, color=COLORS["teal"], label=best_label)
    ax.axhline(0.0, color=COLORS["navy"], linewidth=0.9, linestyle="--")
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("Residual Autocorrelation")
    ax.set_title("Validation Residual Autocorrelation Across Lags (2023-2024)")
    ax.set_xticks([1, 6, 12, 24, 48, 72, 96, 120, 144, 168])
    ax.legend(loc="upper right")
    _save(fig, output_path)


def plot_monthly_error_comparison(monthly_df: pd.DataFrame, best_label: str, output_path: Path) -> None:
    months = monthly_df["month"].to_numpy()
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)

    axes[0].plot(months, monthly_df["persistence_rmse"], marker="o", color=COLORS["orange"], label="Persistence")
    axes[0].plot(months, monthly_df["climatology_rmse"], marker="s", color=COLORS["gold"], label="Climatology")
    axes[0].plot(months, monthly_df["best_rmse"], marker="^", color=COLORS["teal"], label=best_label)
    axes[0].set_ylabel("Validation RMSE (°C)")
    axes[0].set_title("Validation Error Breakdown by Target Calendar Month (2023-2024)")
    axes[0].legend(loc="upper right")

    axes[1].plot(months, monthly_df["persistence_mbe"], marker="o", color=COLORS["orange"], label="Persistence")
    axes[1].plot(months, monthly_df["climatology_mbe"], marker="s", color=COLORS["gold"], label="Climatology")
    axes[1].plot(months, monthly_df["best_mbe"], marker="^", color=COLORS["teal"], label=best_label)
    axes[1].axhline(0.0, color=COLORS["navy"], linestyle="--", linewidth=0.9)
    axes[1].set_ylabel("Validation MBE (°C)")
    axes[1].set_xlabel("Target Month")
    axes[1].set_xticks(months)
    axes[1].set_xticklabels(month_labels)
    fig.tight_layout()
    _save(fig, output_path)


def plot_hourly_error_comparison(hourly_df: pd.DataFrame, best_label: str, output_path: Path) -> None:
    hours = hourly_df["hour_utc"].to_numpy()
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)

    axes[0].plot(hours, hourly_df["persistence_rmse"], marker="o", color=COLORS["orange"], label="Persistence")
    axes[0].plot(hours, hourly_df["climatology_rmse"], marker="s", color=COLORS["gold"], label="Climatology")
    axes[0].plot(hours, hourly_df["best_rmse"], marker="^", color=COLORS["teal"], label=best_label)
    axes[0].set_ylabel("Validation RMSE (°C)")
    axes[0].set_title("Validation Error Breakdown by Target UTC Hour (2023-2024)")
    axes[0].legend(loc="upper right")

    axes[1].plot(hours, hourly_df["persistence_mbe"], marker="o", color=COLORS["orange"], label="Persistence")
    axes[1].plot(hours, hourly_df["climatology_mbe"], marker="s", color=COLORS["gold"], label="Climatology")
    axes[1].plot(hours, hourly_df["best_mbe"], marker="^", color=COLORS["teal"], label=best_label)
    axes[1].axhline(0.0, color=COLORS["navy"], linestyle="--", linewidth=0.9)
    axes[1].set_ylabel("Validation MBE (°C)")
    axes[1].set_xlabel("Target UTC Hour")
    axes[1].set_xticks(hours)
    fig.tight_layout()
    _save(fig, output_path)


def plot_feature_group_performance(leaderboard: pd.DataFrame, output_path: Path) -> None:
    reg = leaderboard.loc[leaderboard["implementation"] == "NumPy"].copy()
    short_names = {
        "A_temperature_only": "Exp A\nTemp Only",
        "B_current_conditions": "Exp B\nCurrent Meteo",
        "C_current_and_calendar": "Exp C\n+ Calendar",
        "D_lags_temperature_history": "Exp D-Lags\n+ Temp Lags",
        "D_historical_temperature": "Exp D\n+ Temp Rolling",
        "E_full_features": "Exp E\nFull Set",
    }
    labels = [
        f"{short_names.get(str(row['feature_group']), str(row['feature_group']))}\n(p={int(row['n_features'])})"
        for _, row in reg.iterrows()
    ]
    x = np.arange(len(labels))

    fig, ax1 = plt.subplots(figsize=(10.5, 5.2))
    ax1.plot(x, reg["rmse"], marker="o", linewidth=2.0, color=COLORS["blue"], label="Validation RMSE (°C)")
    ax1.plot(x, reg["mae"], marker="s", linewidth=2.0, color=COLORS["teal"], label="Validation MAE (°C)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Validation Error (°C)")
    ax1.set_title("Feature Group Progression: NumPy OLS Validation Performance")

    ax2 = ax1.twinx()
    ax2.plot(x, reg["r2"], marker="^", linestyle="--", linewidth=1.6, color=COLORS["orange"], label="Validation R²")
    ax2.set_ylabel("Validation R²")
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    _save(fig, output_path)


def plot_train_validation_gap(leaderboard: pd.DataFrame, output_path: Path) -> None:
    subset = _numpy_and_baseline_rows(leaderboard).copy()
    labels = [
        f"{row['model_name']} ({row['feature_group']})"
        if row["feature_group"] != "none"
        else row["model_name"]
        for _, row in subset.iterrows()
    ]
    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.bar(x - width / 2, subset["train_rmse"], width, color=COLORS["navy"], label="Train RMSE (2015-2022)")
    ax.bar(x + width / 2, subset["rmse"], width, color=COLORS["orange"], label="Validation RMSE (2023-2024)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("RMSE (°C)")
    ax.set_title("Train vs Validation RMSE Comparison (Generalization Gap)")
    ax.legend(loc="upper right")
    _save(fig, output_path)


def plot_singular_value_spectrum(
    singular_scaled: np.ndarray,
    singular_unscaled: np.ndarray,
    threshold_scaled: float,
    threshold_unscaled: float,
    rank_scaled: int,
    output_path: Path,
) -> None:
    idx = np.arange(1, len(singular_scaled) + 1)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    floor = 1e-16
    ax.semilogy(idx, np.maximum(singular_unscaled, floor), color=COLORS["orange"], linewidth=1.8, label="Unscaled Centered X")
    ax.semilogy(idx, np.maximum(singular_scaled, floor), color=COLORS["blue"], linewidth=1.8, label="Standardized X (Train-Only)")
    ax.axhline(threshold_scaled, color=COLORS["teal"], linestyle="--", linewidth=1.1, label=f"Standardized lstsq cutoff ({threshold_scaled:.2e})")
    ax.axhline(threshold_unscaled, color=COLORS["purple"], linestyle=":", linewidth=1.1, label=f"Unscaled lstsq cutoff ({threshold_unscaled:.2e})")
    ax.axvline(rank_scaled + 0.5, color=COLORS["navy"], linestyle="-.", linewidth=1.1, label=f"Numerical Rank = {rank_scaled} / {len(singular_scaled)}")
    ax.set_xlabel("Singular Value Index (Sorted Descending)")
    ax.set_ylabel("Singular Value Magnitude (log10 scale)")
    ax.set_title("Experiment E (140 Features) Singular Value Spectrum and Rank Deficiency")
    ax.legend(loc="lower left")
    _save(fig, output_path)


def plot_feature_correlation_diagnostics(
    train_subset: pd.DataFrame,
    output_path: Path,
) -> None:
    corr = train_subset.corr(method="pearson")
    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    im = ax.imshow(corr.to_numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0)
    labels = [c.replace("_", " ") for c in corr.columns]
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_title("Training-Period Correlation Diagnostics of Selected Collinear & Lagged Features")
    cbar = fig.colorbar(im, ax=ax, pad=0.02, shrink=0.85)
    cbar.set_label("Pearson Correlation")
    _save(fig, output_path)


def generate_all_figures(
    *,
    figures_dir: Path,
    climatology_table: pd.DataFrame,
    leaderboard: pd.DataFrame,
    val_timestamps: pd.DatetimeIndex,
    y_val: np.ndarray,
    predictions: dict[str, np.ndarray],
    best_model_key: str,
    best_model_label: str,
    metrics_by_model: dict[str, dict[str, Any]],
    autocorr_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    hourly_df: pd.DataFrame,
    singular_scaled: np.ndarray,
    singular_unscaled: np.ndarray,
    threshold_scaled: float,
    threshold_unscaled: float,
    rank_scaled: int,
    corr_features_train: pd.DataFrame,
) -> list[str]:
    """Generate all 14 required figures and return their relative filenames."""
    _apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)

    plot_climatology_heatmap(
        climatology_table,
        figures_dir / "01_climatology_month_hour_heatmap.png",
    )
    plot_metric_comparison(
        leaderboard,
        "mae",
        "Validation MAE (°C)",
        "Validation Mean Absolute Error Comparison (2023-2024)",
        figures_dir / "02_model_mae_comparison.png",
    )
    plot_metric_comparison(
        leaderboard,
        "rmse",
        "Validation RMSE (°C)",
        "Validation Root Mean Squared Error Comparison (2023-2024)",
        figures_dir / "03_model_rmse_comparison.png",
    )
    plot_skill_scores(
        leaderboard,
        figures_dir / "04_baseline_skill_scores.png",
    )
    plot_actual_vs_predicted(
        y_val,
        predictions["persistence"],
        predictions[best_model_key],
        best_model_label,
        metrics_by_model["persistence"]["validation"],
        metrics_by_model[best_model_key]["validation"],
        figures_dir / "05_actual_vs_predicted.png",
    )
    plot_forecast_timeseries(
        val_timestamps,
        y_val,
        predictions["persistence"],
        predictions["climatology"],
        predictions[best_model_key],
        best_model_label,
        figures_dir / "06_forecast_timeseries.png",
    )
    plot_residual_distribution(
        y_val,
        predictions["persistence"],
        predictions["climatology"],
        predictions[best_model_key],
        best_model_label,
        figures_dir / "07_residual_distribution.png",
    )
    plot_residual_autocorrelation(
        autocorr_df,
        best_model_label,
        figures_dir / "08_residual_autocorrelation.png",
    )
    plot_monthly_error_comparison(
        monthly_df,
        best_model_label,
        figures_dir / "09_monthly_error_comparison.png",
    )
    plot_hourly_error_comparison(
        hourly_df,
        best_model_label,
        figures_dir / "10_hourly_error_comparison.png",
    )
    plot_feature_group_performance(
        leaderboard,
        figures_dir / "11_feature_group_performance.png",
    )
    plot_train_validation_gap(
        leaderboard,
        figures_dir / "12_train_validation_gap.png",
    )
    plot_singular_value_spectrum(
        singular_scaled,
        singular_unscaled,
        threshold_scaled,
        threshold_unscaled,
        rank_scaled,
        figures_dir / "13_singular_value_spectrum.png",
    )
    plot_feature_correlation_diagnostics(
        corr_features_train,
        figures_dir / "14_feature_correlation_diagnostics.png",
    )
    return list(FIGURE_FILES)
