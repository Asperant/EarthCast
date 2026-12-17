"""Reproducible Matplotlib visualization suite for Task 06 unsupervised learning and PCA."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram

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

REGIME_PALETTE = [
    "#183153",
    "#2A9D8F",
    "#E76F51",
    "#6B46C1",
    "#276FBF",
    "#E9C46A",
    "#DC2626",
    "#0D9488",
]

TASK06_FIGURE_FILES = (
    "01_kmeans_elbow_method.png",
    "02_clustering_quality_comparison.png",
    "03_kmeans_initialization_comparison.png",
    "04_cluster_stability.png",
    "05_weather_regimes_pca_projection.png",
    "06_weather_regime_profiles.png",
    "07_cluster_size_distribution.png",
    "08_monthly_weather_regime_prevalence.png",
    "09_weather_regime_transition_matrix.png",
    "10_weather_regime_timeseries.png",
    "11_dbscan_k_distance.png",
    "12_dbscan_cluster_and_noise_analysis.png",
    "13_hierarchical_dendrogram.png",
    "14_pca_scree_plot.png",
    "15_pca_cumulative_explained_variance.png",
    "16_pca_component_loadings.png",
    "17_pca_reconstruction_error.png",
    "18_pca_regression_performance.png",
    "19_pca_classification_performance.png",
    "20_cluster_feature_augmentation.png",
    "21_regime_based_temperature_errors.png",
    "22_regime_based_classification_errors.png",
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


def plot_01_kmeans_elbow_method(
    kmeans_df: pd.DataFrame, selected_k: int, out_path: Path
) -> None:
    sub = kmeans_df[
        (kmeans_df["experiment"] == "k_sweep_u4")
        & (kmeans_df["init"] == "k-means++")
        & (kmeans_df["seed"] == 42)
    ].sort_values("n_clusters")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax1.plot(sub["n_clusters"], sub["inertia"] / 1e6, marker="o", color=COLORS["navy"], linewidth=2.0)
    ax1.axvline(selected_k, color=COLORS["red"], linestyle="--", linewidth=1.4, label=f"Selected K={selected_k}")
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Training Inertia (x 10^6)")
    ax1.set_title("K-Means Elbow Curve (2015–2022 Training, U4)")
    ax1.legend()

    ax2.plot(sub["n_clusters"], sub["silhouette"], marker="o", color=COLORS["teal"], linewidth=2.0, label="Silhouette (n=4,000 train sample)")
    ax2.axvline(selected_k, color=COLORS["red"], linestyle="--", linewidth=1.4, label=f"Selected K={selected_k}")
    ax2.set_xlabel("Number of Clusters (K)")
    ax2.set_ylabel("Silhouette Score (Higher is Better)")
    ax2.set_title("Silhouette Profile Across K (No Single Sharp Elbow)")
    ax2.legend()
    _save(fig, out_path)


def plot_02_clustering_quality_comparison(kmeans_df: pd.DataFrame, out_path: Path) -> None:
    sub = kmeans_df[
        (kmeans_df["experiment"] == "k_sweep_u4")
        & (kmeans_df["init"] == "k-means++")
        & (kmeans_df["seed"] == 42)
    ].sort_values("n_clusters")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax1.plot(sub["n_clusters"], sub["davies_bouldin"], marker="s", color=COLORS["orange"], linewidth=2.0)
    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Davies-Bouldin Index (Lower is Better)")
    ax1.set_title("Davies-Bouldin Index (2015–2022 Training, U4)")

    ax2.plot(sub["n_clusters"], sub["calinski_harabasz"] / 1e3, marker="^", color=COLORS["purple"], linewidth=2.0)
    ax2.set_xlabel("Number of Clusters (K)")
    ax2.set_ylabel("Calinski-Harabasz Index (x 10^3, Higher is Better)")
    ax2.set_title("Calinski-Harabasz Index (2015–2022 Training, U4)")
    _save(fig, out_path)


def plot_03_kmeans_initialization_comparison(kmeans_df: pd.DataFrame, out_path: Path) -> None:
    sub = kmeans_df[kmeans_df["experiment"] == "init_comparison"]
    if sub.empty:
        sub = kmeans_df[kmeans_df["experiment"] == "k_sweep_u4"]

    agg = sub.groupby(["n_clusters", "init"], as_index=False).agg(
        inertia_mean=("inertia", "mean"),
        n_iter_mean=("n_iter", "mean"),
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for init_name, col in (("k-means++", COLORS["teal"]), ("random", COLORS["orange"])):
        s = agg[agg["init"] == init_name].sort_values("n_clusters")
        if s.empty:
            continue
        ax1.plot(s["n_clusters"], s["inertia_mean"] / 1e6, marker="o", color=col, linewidth=2.0, label=init_name)
        ax2.plot(s["n_clusters"], s["n_iter_mean"], marker="s", color=col, linewidth=2.0, label=init_name)

    ax1.set_xlabel("Number of Clusters (K)")
    ax1.set_ylabel("Mean Training Inertia (x 10^6)")
    ax1.set_title("K-Means++ vs Random Initialization: Inertia")
    ax1.legend()

    ax2.set_xlabel("Number of Clusters (K)")
    ax2.set_ylabel("Mean Iterations to Convergence")
    ax2.set_title("K-Means++ vs Random Initialization: Iterations")
    ax2.legend()
    _save(fig, out_path)


def plot_04_cluster_stability(stability: dict[str, Any], out_path: Path) -> None:
    labels = [row["comparison"] for row in stability["comparisons"]]
    ari_vals = [row["ari"] for row in stability["comparisons"]]
    nmi_vals = [row["nmi"] for row in stability["comparisons"]]

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    b1 = ax.bar(x - w / 2, ari_vals, width=w, color=COLORS["navy"], label="Adjusted Rand Index (ARI)")
    b2 = ax.bar(x + w / 2, nmi_vals, width=w, color=COLORS["teal"], label="Normalized Mutual Info (NMI)")
    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Label-Invariant Agreement Score")
    ax.set_title("K-Means Regime Stability Across Seeds, Time Blocks & Subsampling (2015–2022)")
    ax.legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)
    _save(fig, out_path)


def plot_05_weather_regimes_pca_projection(
    z_sample: np.ndarray,
    regime_labels_sample: np.ndarray,
    regime_names: dict[int, str],
    pc_var_ratios: tuple[float, float],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    unique_ids = sorted(int(c) for c in np.unique(regime_labels_sample))
    for cid in unique_ids:
        mask = regime_labels_sample == cid
        ax.scatter(
            z_sample[mask, 0],
            z_sample[mask, 1],
            s=10,
            alpha=0.55,
            color=REGIME_PALETTE[cid % len(REGIME_PALETTE)],
            label=f"R{cid}: {regime_names.get(cid, str(cid))} (n={int(np.sum(mask))})",
        )
    ax.set_xlabel(f"PC1 ({100.0 * pc_var_ratios[0]:.1f}% train var)")
    ax.set_ylabel(f"PC2 ({100.0 * pc_var_ratios[1]:.1f}% train var)")
    ax.set_title("Illustrative 2D PCA Projection of 124D Training Weather Regimes (Not Cluster Proof)")
    ax.legend(loc="best", fontsize=8, markerscale=1.8)
    _save(fig, out_path)


def plot_06_weather_regime_profiles(profiles_df: pd.DataFrame, out_path: Path) -> None:
    df = profiles_df.sort_values("regime_id")
    regimes = [f"R{int(r)}\n{name}" for r, name in zip(df["regime_id"], df["regime_name"])]
    metrics = [
        ("temp_mean_c", "Temperature (°C)", COLORS["orange"]),
        ("rh_mean_pct", "Rel. Humidity (%)", COLORS["blue"]),
        ("pressure_msl_mean_hpa", "MSLP (hPa)", COLORS["navy"]),
        ("wind_speed_mean_kmh", "Wind Speed (km/h)", COLORS["teal"]),
        ("cloud_cover_mean_pct", "Cloud Cover (%)", COLORS["purple"]),
        ("precip_mean_mm_h", "Mean Precip (mm/h)", COLORS["red"]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    x = np.arange(len(df))
    for ax, (col, ylabel, color) in zip(axes.flat, metrics):
        vals = df[col].to_numpy(dtype=np.float64)
        bars = ax.bar(x, vals, width=0.55, color=color, alpha=0.88)
        ax.set_xticks(x, regimes, fontsize=7.5, rotation=15, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        if col == "pressure_msl_mean_hpa":
            lo = float(np.min(vals)) - 2.0
            hi = float(np.max(vals)) + 2.5
            ax.set_ylim(lo, hi)
        for bar, v in zip(bars, vals):
            fmt = f"{v:.3f}" if col == "precip_mean_mm_h" else f"{v:.1f}"
            ax.text(bar.get_x() + bar.get_width() / 2, v, fmt, ha="center", va="bottom", fontsize=7.5)
    fig.suptitle("Weather Regime Physical Profiles in Original ERA5 Units (2015–2022 Training)", fontsize=13, fontweight="bold")
    _save(fig, out_path)


def plot_07_cluster_size_distribution(
    split_share_df: pd.DataFrame, out_path: Path
) -> None:
    pivot = split_share_df.pivot(index="regime_label", columns="split", values="share_pct").fillna(0.0)
    ordered_cols = [c for c in ("train_2015_2022", "dev_2023", "eval_2024") if c in pivot.columns]
    pivot = pivot[ordered_cols]

    x = np.arange(len(pivot))
    w = 0.25
    colors = [COLORS["navy"], COLORS["teal"], COLORS["orange"]]
    labels = {"train_2015_2022": "Train (2015–2022)", "dev_2023": "Dev (2023)", "eval_2024": "Eval (2024)"}

    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for idx, col in enumerate(ordered_cols):
        offset = (idx - (len(ordered_cols) - 1) / 2) * w
        ax.bar(x + offset, pivot[col], width=w, color=colors[idx], label=labels[col])
    ax.set_xticks(x, list(pivot.index), rotation=15, ha="right", fontsize=8.5)
    ax.set_ylabel("Regime Share (%)")
    ax.set_title("Weather Regime Prevalence Stability Across Train, 2023 Dev, and 2024 Eval")
    ax.legend()
    _save(fig, out_path)


def plot_08_monthly_weather_regime_prevalence(
    monthly_df: pd.DataFrame, regime_names: dict[int, str], out_path: Path
) -> None:
    pivot = monthly_df.pivot(index="month", columns="regime_id", values="share_pct").fillna(0.0).sort_index()
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    tick_lbls = [months[m - 1] for m in pivot.index]

    fig, ax = plt.subplots(figsize=(11.0, 4.8))
    bottom = np.zeros(len(pivot), dtype=np.float64)
    for rid in sorted(pivot.columns):
        vals = pivot[rid].to_numpy(dtype=np.float64)
        ax.bar(
            np.arange(len(pivot)),
            vals,
            bottom=bottom,
            color=REGIME_PALETTE[int(rid) % len(REGIME_PALETTE)],
            label=f"R{int(rid)}: {regime_names.get(int(rid), '')}",
        )
        bottom += vals

    ax.set_xticks(np.arange(len(pivot)), tick_lbls)
    ax.set_ylabel("Monthly Regime Composition (%)")
    ax.set_ylim(0.0, 100.0)
    ax.set_title("Monthly Weather Regime Distribution (2015–2022 Training)")
    ax.legend(bbox_to_anchor=(1.01, 1.0), loc="upper left", fontsize=8)
    _save(fig, out_path)


def plot_09_weather_regime_transition_matrix(
    trans_matrix: np.ndarray, regime_names: dict[int, str], out_path: Path
) -> None:
    k = trans_matrix.shape[0]
    labels = [f"R{i}: {regime_names.get(i, '')}" for i in range(k)]

    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    ax.grid(False)
    im = ax.imshow(trans_matrix, cmap="Blues", vmin=0.0, vmax=max(0.5, float(np.max(trans_matrix))))
    ax.set_xticks(np.arange(k), labels, rotation=25, ha="right", fontsize=8)
    ax.set_yticks(np.arange(k), labels, fontsize=8)
    ax.set_xlabel("Next-Hour Regime (t + 1h, True 1h Adjacency Only)")
    ax.set_ylabel("Current Regime (t)")
    ax.set_title("1-Hour Weather Regime Transition Probabilities (2015–2022 Training)")
    for r in range(k):
        for c in range(k):
            val = trans_matrix[r, c]
            txt_color = "white" if val > 0.50 else "#0F172A"
            ax.text(c, r, f"{100.0 * val:.1f}%", ha="center", va="center", color=txt_color, fontsize=8, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Transition Probability")
    _save(fig, out_path)


def plot_10_weather_regime_timeseries(
    ts_df: pd.DataFrame, regime_names: dict[int, str], out_path: Path
) -> None:
    # Show representative 2023 annual hourly sequence colored by regime + 7-day rolling temperature
    dates = pd.to_datetime(ts_df["forecast_origin"], utc=True)
    regimes = ts_df["regime_id"].to_numpy(dtype=int)
    temp = ts_df["temperature_2m"].to_numpy(dtype=np.float64)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.0, 5.4), sharex=True)
    for rid in sorted(np.unique(regimes)):
        mask = regimes == rid
        ax1.scatter(
            dates[mask],
            temp[mask],
            s=4,
            alpha=0.65,
            color=REGIME_PALETTE[rid % len(REGIME_PALETTE)],
            label=f"R{rid}: {regime_names.get(rid, '')}",
        )
    ax1.set_ylabel("2m Temperature (°C)")
    ax1.set_title("Chronological Weather Regimes Across Full Year 2023 (Frozen Train-Fitted Centroids)")
    ax1.legend(ncol=3, fontsize=7.5, markerscale=2.5, loc="upper left")

    ax2.plot(dates, regimes, color=COLORS["slate"], linewidth=0.5, alpha=0.8)
    ax2.set_yticks(sorted(regime_names.keys()), [f"R{k}" for k in sorted(regime_names.keys())])
    ax2.set_xlabel("UTC Forecast Origin (2023)")
    ax2.set_ylabel("Assigned Regime ID")
    _save(fig, out_path)


def plot_11_dbscan_k_distance(
    k_dist_curves: dict[str, np.ndarray], chosen_eps: dict[str, float], out_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    palette = [COLORS["navy"], COLORS["teal"], COLORS["orange"]]
    for idx, (lbl, dists) in enumerate(k_dist_curves.items()):
        c = palette[idx % len(palette)]
        x_pct = np.linspace(0.0, 100.0, len(dists))
        ax.plot(x_pct, dists, color=c, linewidth=2.0, label=lbl)
        if lbl in chosen_eps:
            ax.axhline(chosen_eps[lbl], color=c, linestyle="--", linewidth=1.2, alpha=0.8, label=f"{lbl} eps={chosen_eps[lbl]:.2f}")
    ax.set_xlabel("Training Subset Percentile (Sorted Ascending)")
    ax.set_ylabel("k-th Nearest Neighbor Euclidean Distance")
    ax.set_title("DBSCAN k-Distance Curves for Epsilon Guidance (Training Subset)")
    ax.legend(fontsize=8)
    _save(fig, out_path)


def plot_12_dbscan_cluster_and_noise_analysis(dbscan_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    palette = [COLORS["navy"], COLORS["teal"], COLORS["orange"], COLORS["purple"]]
    for idx, ((rep, ms), sub) in enumerate(dbscan_df.groupby(["representation", "min_samples"])):
        s = sub.sort_values("eps")
        c = palette[idx % len(palette)]
        lbl = f"{rep} (min_s={ms})"
        ax1.plot(s["eps"], 100.0 * s["noise_fraction"], marker="o", color=c, label=lbl)
        ax2.plot(s["eps"], s["n_clusters"], marker="s", color=c, label=lbl)

    ax1.set_xlabel("Neighborhood Radius (eps)")
    ax1.set_ylabel("Noise Fraction (%)")
    ax1.set_title("DBSCAN Noise Fraction vs eps")
    ax1.legend(fontsize=7.5)

    ax2.set_xlabel("Neighborhood Radius (eps)")
    ax2.set_ylabel("Discovered Cluster Count (Excluding Noise)")
    ax2.set_title("DBSCAN Cluster Count vs eps")
    ax2.legend(fontsize=7.5)
    _save(fig, out_path)


def plot_13_hierarchical_dendrogram(
    linkage_matrix: np.ndarray, title_suffix: str, out_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(11.0, 4.8))
    ax.grid(axis="y", linestyle="--", linewidth=0.6)
    dendrogram(
        linkage_matrix,
        truncate_mode="lastp",
        p=30,
        leaf_rotation=90.0,
        leaf_font_size=8.0,
        show_contracted=True,
        ax=ax,
        color_threshold=0.7 * float(np.max(linkage_matrix[:, 2])),
    )
    ax.set_xlabel("Merged Cluster Leaf / Subtree Size (Truncated to Last 30 Merges)")
    ax.set_ylabel("Linkage Merge Distance")
    ax.set_title(f"Agglomerative Hierarchical Dendrogram ({title_suffix})")
    _save(fig, out_path)


def plot_14_pca_scree_plot(pca_ev_df: pd.DataFrame, out_path: Path) -> None:
    sub = pca_ev_df.head(40)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5))
    ax1.plot(sub["component"], sub["explained_variance"], marker="o", markersize=3.5, color=COLORS["navy"], linewidth=1.8)
    ax1.set_xlabel("Principal Component Index (Top 40 of 140)")
    ax1.set_ylabel("Sample Eigenvalue (n - 1 Convention)")
    ax1.set_title("PCA Scree Plot (Standardized 140 Features, 2015–2022 Train)")

    ax2.semilogy(pca_ev_df["component"], np.maximum(pca_ev_df["singular_value"], 1e-12), color=COLORS["teal"], linewidth=2.0)
    ax2.axvline(132, color=COLORS["red"], linestyle="--", linewidth=1.3, label="Effective Rank Boundary (132 / 140)")
    ax2.set_xlabel("Component Index (1..140)")
    ax2.set_ylabel("Singular Value (Log Scale)")
    ax2.set_title("Centered Standardized Singular Value Spectrum")
    ax2.legend()
    _save(fig, out_path)


def plot_15_pca_cumulative_explained_variance(
    cum_scaled: np.ndarray,
    cum_unscaled: np.ndarray,
    thresholds: dict[str, int],
    out_path: Path,
) -> None:
    comps = np.arange(1, len(cum_scaled) + 1)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(comps, 100.0 * cum_scaled, color=COLORS["navy"], linewidth=2.2, label="Standardized PCA (140 Features)")
    ax.plot(comps, 100.0 * cum_unscaled, color=COLORS["orange"], linestyle="--", linewidth=1.9, label="Unscaled Raw PCA (Dominated by High-Variance Units)")
    for pct, k_min in thresholds.items():
        y_val = float(pct.rstrip("%"))
        ax.axhline(y_val, color=COLORS["slate"], linestyle=":", linewidth=1.0)
        ax.scatter([k_min], [y_val], color=COLORS["red"], zorder=5)
        ax.text(k_min + 2, y_val - 3.0, f"{pct}: k={k_min}", fontsize=8, color=COLORS["red"], fontweight="bold")
    ax.set_xlabel("Number of Principal Components (k)")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_ylim(0.0, 103.0)
    ax.set_title("PCA Cumulative Explained Variance: Standardized vs Unscaled (2015–2022)")
    ax.legend(loc="lower right")
    _save(fig, out_path)


def plot_16_pca_component_loadings(loadings_df: pd.DataFrame, out_path: Path) -> None:
    pcs = ["PC1", "PC2", "PC3"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2))
    for ax, pc in zip(axes, pcs):
        sub = loadings_df[loadings_df["component"] == pc].copy()
        sub = sub.reindex(sub["loading"].abs().sort_values(ascending=False).index).head(10).iloc[::-1]
        cols = [COLORS["blue"] if v >= 0 else COLORS["orange"] for v in sub["loading"]]
        ax.barh(sub["feature"], sub["loading"], color=cols)
        ax.axvline(0.0, color=COLORS["navy"], linewidth=0.9)
        ax.set_xlabel("Loading")
        ax.set_title(f"{pc} Top 10 |Loadings|")
        ax.tick_params(axis="y", labelsize=7.5)
    fig.suptitle("Top Feature Loadings for First Three Standardized Principal Components", fontsize=12, fontweight="bold")
    _save(fig, out_path)


def plot_17_pca_reconstruction_error(pca_sweep_df: pd.DataFrame, out_path: Path) -> None:
    df = pca_sweep_df.sort_values("n_components")
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.plot(df["n_components"], df["train_recon_mse"], marker="o", color=COLORS["navy"], linewidth=2.0, label="2015–2022 Train Recon MSE")
    ax.plot(df["n_components"], df["dev_2023_recon_mse"], marker="s", color=COLORS["teal"], linewidth=2.0, label="2023 Dev Recon MSE")
    ax.set_yscale("log")
    ax.set_xlabel("Retained Principal Components (k)")
    ax.set_ylabel("Mean Squared Reconstruction Error\n(Standardized Units, Log Scale)")
    ax.set_title("PCA Reconstruction MSE Across Component Counts")
    ax.legend()
    _save(fig, out_path)


def plot_18_pca_regression_performance(
    pca_reg_df: pd.DataFrame, baseline_2024_rmse: float, out_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    for model_name, col in (("NumPy OLS (PCA)", COLORS["navy"]), ("Ridge 2023-Selected (PCA)", COLORS["teal"])):
        sub = pca_reg_df[pca_reg_df["model_label"] == model_name].sort_values("n_components")
        if sub.empty:
            continue
        ax1.plot(sub["n_components"], sub["dev_2023_rmse"], marker="o", color=col, linewidth=2.0, label=model_name)
        ax2.plot(sub["n_components"], sub["eval_2024_rmse"], marker="s", color=col, linewidth=2.0, label=model_name)

    ax2.axhline(baseline_2024_rmse, color=COLORS["orange"], linestyle="--", linewidth=1.4, label=f"Full 140F Ridge 2024 ({baseline_2024_rmse:.3f} °C)")
    ax1.set_xlabel("PCA Components (k)")
    ax1.set_ylabel("2023 Dev RMSE (°C)")
    ax1.set_title("PCA Temperature Regression Selection (2023 Dev)")
    ax1.legend(fontsize=8)

    ax2.set_xlabel("PCA Components (k)")
    ax2.set_ylabel("Frozen 2024 Eval RMSE (°C)")
    ax2.set_title("PCA Temperature Regression Performance (Frozen 2024)")
    ax2.legend(fontsize=8)
    _save(fig, out_path)


def plot_19_pca_classification_performance(
    pca_cls_df: pd.DataFrame, full_logreg_pr_2024: float, out_path: Path
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    palette = {"LogisticRegression": COLORS["navy"], "GaussianNaiveBayes": COLORS["orange"], "KNNClassifier": COLORS["teal"]}
    for family, col in palette.items():
        sub = pca_cls_df[(pca_cls_df["model_family"] == family) & (pca_cls_df["feature_space"] == "PCA")].sort_values("n_components")
        if sub.empty:
            continue
        ax1.plot(sub["n_components"], sub["eval_2024_pr_auc"], marker="o", color=col, linewidth=2.0, label=family)
        ax2.plot(sub["n_components"], sub["eval_2024_log_loss"], marker="s", color=col, linewidth=2.0, label=family)

    ax1.axhline(full_logreg_pr_2024, color=COLORS["slate"], linestyle="--", linewidth=1.3, label=f"Full 140F LogReg 2024 ({full_logreg_pr_2024:.3f})")
    ax1.set_xlabel("PCA Components (k)")
    ax1.set_ylabel("Frozen 2024 Average Precision (PR-AUC)")
    ax1.set_title("PCA Precipitation Classification: Discrimination (2024)")
    ax1.legend(fontsize=8)

    ax2.set_xlabel("PCA Components (k)")
    ax2.set_ylabel("Frozen 2024 Log Loss (Lower is Better)")
    ax2.set_title("PCA Precipitation Classification: Probability Loss (2024)")
    ax2.legend(fontsize=8)
    _save(fig, out_path)


def plot_20_cluster_feature_augmentation(aug_df: pd.DataFrame, out_path: Path) -> None:
    reg_sub = aug_df[aug_df["task"] == "temperature_regression"]
    cls_sub = aug_df[aug_df["task"] == "precipitation_classification"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    x1 = np.arange(len(reg_sub))
    b1 = ax1.bar(x1, reg_sub["eval_2024_primary_metric"], width=0.52, color=COLORS["navy"])
    ax1.set_xticks(x1, reg_sub["representation_label"], rotation=15, ha="right", fontsize=8.5)
    ax1.set_ylabel("Frozen 2024 RMSE (°C, Lower is Better)")
    ax1.set_ylim(float(reg_sub["eval_2024_primary_metric"].min()) * 0.95, float(reg_sub["eval_2024_primary_metric"].max()) * 1.03)
    ax1.set_title("Cluster Augmentation: Temperature Regression (2024)")
    for bar, v in zip(b1, reg_sub["eval_2024_primary_metric"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

    x2 = np.arange(len(cls_sub))
    b2 = ax2.bar(x2, cls_sub["eval_2024_primary_metric"], width=0.52, color=COLORS["teal"])
    ax2.set_xticks(x2, cls_sub["representation_label"], rotation=15, ha="right", fontsize=8.5)
    ax2.set_ylabel("Frozen 2024 PR-AUC (Higher is Better)")
    ax2.set_ylim(float(cls_sub["eval_2024_primary_metric"].min()) * 0.92, float(cls_sub["eval_2024_primary_metric"].max()) * 1.03)
    ax2.set_title("Cluster Augmentation: Precipitation Classification (2024)")
    for bar, v in zip(b2, cls_sub["eval_2024_primary_metric"]):
        ax2.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
    _save(fig, out_path)


def plot_21_regime_based_temperature_errors(regime_err_df: pd.DataFrame, out_path: Path) -> None:
    df = regime_err_df.sort_values("regime_id")
    x = np.arange(len(df))
    labels = [f"R{int(r)} ({n})\nn={int(cnt)}" for r, n, cnt in zip(df["regime_id"], df["regime_name"], df["count"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    w = 0.35
    ax1.bar(x - w / 2, df["reg_rmse"], width=w, color=COLORS["navy"], label="RMSE (°C)")
    ax1.bar(x + w / 2, df["reg_mae"], width=w, color=COLORS["teal"], label="MAE (°C)")
    ax1.set_xticks(x, labels, rotation=15, ha="right", fontsize=8)
    ax1.set_ylabel("Temperature Error (°C)")
    ax1.set_ylim(0.0, float(df["reg_rmse"].max()) * 1.22)
    ax1.set_title("2024 Temperature Forecast Errors by Weather Regime (Ridge 140F)")
    ax1.legend(loc="upper left")

    mbe = df["reg_mbe"].to_numpy(dtype=np.float64)
    cols = [COLORS["blue"] if v >= 0 else COLORS["orange"] for v in mbe]
    ax2.bar(x, mbe, width=0.52, color=cols)
    ax2.axhline(0.0, color=COLORS["navy"], linewidth=1.0)
    ax2.set_xticks(x, labels, rotation=15, ha="right", fontsize=8)
    ax2.set_ylabel("Mean Bias Error (°C, Pred - Actual)")
    ax2.set_title("2024 Temperature Mean Bias Error by Regime")
    _save(fig, out_path)


def plot_22_regime_based_classification_errors(regime_err_df: pd.DataFrame, out_path: Path) -> None:
    df = regime_err_df.sort_values("regime_id")
    x = np.arange(len(df))
    labels = [f"R{int(r)} ({n})\npos={int(p)}/{int(cnt)}" for r, n, p, cnt in zip(df["regime_id"], df["regime_name"], df["pos_count"], df["count"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    w = 0.25
    ax1.bar(x - w, df["cls_precision"].fillna(0.0), width=w, color=COLORS["blue"], label="Precision")
    ax1.bar(x, df["cls_recall"].fillna(0.0), width=w, color=COLORS["teal"], label="Recall")
    ax1.bar(x + w, df["cls_f1"].fillna(0.0), width=w, color=COLORS["orange"], label="F1")
    ax1.set_xticks(x, labels, rotation=15, ha="right", fontsize=7.8)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("2024 Frozen Score (LogReg 140F, t=0.50)")
    ax1.set_title("2024 Rain Classification Metrics by Weather Regime")
    ax1.legend()

    ax2.bar(x - 0.18, 100.0 * df["cls_fpr"].fillna(0.0), width=0.36, color=COLORS["orange"], label="False Positive Rate (%)")
    ax2.bar(x + 0.18, 100.0 * df["cls_fnr"].fillna(0.0), width=0.36, color=COLORS["red"], label="False Negative Rate (%)")
    ax2.set_xticks(x, labels, rotation=15, ha="right", fontsize=7.8)
    ax2.set_ylabel("Error Rate (%)")
    ax2.set_title("2024 False Positive & False Negative Rates by Regime")
    ax2.legend()
    _save(fig, out_path)


def generate_unsupervised_figures(
    *,
    figures_dir: Path,
    kmeans_df: pd.DataFrame,
    selected_k: int,
    stability: dict[str, Any],
    z_sample: np.ndarray,
    regime_labels_sample: np.ndarray,
    regime_names: dict[int, str],
    pc_var_ratios: tuple[float, float],
    profiles_df: pd.DataFrame,
    split_share_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    trans_matrix: np.ndarray,
    ts_df_2023: pd.DataFrame,
    k_dist_curves: dict[str, np.ndarray],
    chosen_eps: dict[str, float],
    dbscan_df: pd.DataFrame,
    ward_linkage_matrix: np.ndarray,
    pca_ev_df: pd.DataFrame,
    cum_scaled: np.ndarray,
    cum_unscaled: np.ndarray,
    var_thresholds: dict[str, int],
    loadings_df: pd.DataFrame,
    pca_sweep_df: pd.DataFrame,
    pca_reg_df: pd.DataFrame,
    baseline_2024_rmse: float,
    pca_cls_df: pd.DataFrame,
    full_logreg_pr_2024: float,
    aug_df: pd.DataFrame,
    regime_err_df: pd.DataFrame,
) -> list[Path]:
    """Generate and save all 22 Task 06 visual analysis figures."""
    _apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [figures_dir / name for name in TASK06_FIGURE_FILES]

    plot_01_kmeans_elbow_method(kmeans_df, selected_k, paths[0])
    plot_02_clustering_quality_comparison(kmeans_df, paths[1])
    plot_03_kmeans_initialization_comparison(kmeans_df, paths[2])
    plot_04_cluster_stability(stability, paths[3])
    plot_05_weather_regimes_pca_projection(
        z_sample, regime_labels_sample, regime_names, pc_var_ratios, paths[4]
    )
    plot_06_weather_regime_profiles(profiles_df, paths[5])
    plot_07_cluster_size_distribution(split_share_df, paths[6])
    plot_08_monthly_weather_regime_prevalence(monthly_df, regime_names, paths[7])
    plot_09_weather_regime_transition_matrix(trans_matrix, regime_names, paths[8])
    plot_10_weather_regime_timeseries(ts_df_2023, regime_names, paths[9])
    plot_11_dbscan_k_distance(k_dist_curves, chosen_eps, paths[10])
    plot_12_dbscan_cluster_and_noise_analysis(dbscan_df, paths[11])
    plot_13_hierarchical_dendrogram(ward_linkage_matrix, "Ward Linkage on U4-PCA10 Subset", paths[12])
    plot_14_pca_scree_plot(pca_ev_df, paths[13])
    plot_15_pca_cumulative_explained_variance(cum_scaled, cum_unscaled, var_thresholds, paths[14])
    plot_16_pca_component_loadings(loadings_df, paths[15])
    plot_17_pca_reconstruction_error(pca_sweep_df, paths[16])
    plot_18_pca_regression_performance(pca_reg_df, baseline_2024_rmse, paths[17])
    plot_19_pca_classification_performance(pca_cls_df, full_logreg_pr_2024, paths[18])
    plot_20_cluster_feature_augmentation(aug_df, paths[19])
    plot_21_regime_based_temperature_errors(regime_err_df, paths[20])
    plot_22_regime_based_classification_errors(regime_err_df, paths[21])
    return paths
