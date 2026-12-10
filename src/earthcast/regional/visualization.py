"""Reproducible Matplotlib spatial maps and diagnostics for Task 11 regional infrastructure."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from earthcast.neural_visualization import COLORS
from earthcast.regional.grid import RegionalGridConfig

TASK11_FIGURE_FILES: tuple[str, ...] = (
    "01_regional_grid_layout.png",
    "02_mean_temperature_spatial_map.png",
    "03_temperature_variability_spatial_map.png",
    "04_annual_precipitation_spatial_map.png",
    "05_mean_humidity_spatial_map.png",
    "06_mean_wind_speed_spatial_map.png",
    "07_mean_cloud_cover_spatial_map.png",
    "08_mean_surface_pressure_spatial_map.png",
    "09_land_sea_and_elevation.png",
    "10_seasonal_temperature_maps.png",
    "11_seasonal_precipitation_maps.png",
    "12_center_cell_temperature_correlation.png",
    "13_center_cell_precipitation_correlation.png",
    "14_spatial_correlation_vs_distance.png",
    "15_regional_weather_snapshots.png",
    "16_spatiotemporal_precipitation_sequence.png",
    "17_spatial_gradient_distributions.png",
    "18_center_cell_source_comparison.png",
    "19_channel_normalization_diagnostics.png",
    "20_spatiotemporal_window_geometry.png",
    "21_dataset_split_timeline.png",
    "22_data_loading_performance.png",
)


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_spatial_map(
    ax: plt.Axes,
    data_hw: np.ndarray,
    grid: RegionalGridConfig,
    *,
    cmap: str,
    title: str,
    cbar_label: str,
    annotate_center: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    fmt: str = "{:.1f}",
    show_values: bool = True,
) -> Any:
    """Plot a (H, W) spatial array with N-up (descending lat), W-left (ascending lon) ticks."""
    im = ax.imshow(data_hw, origin="upper", cmap=cmap, aspect="equal", vmin=vmin, vmax=vmax)
    lats = grid.latitudes
    lons = grid.longitudes
    ax.set_xticks(np.arange(grid.grid_width))
    ax.set_xticklabels([f"{x:.2f}" for x in lons], rotation=30, ha="right", fontsize=7.5)
    ax.set_yticks(np.arange(grid.grid_height))
    ax.set_yticklabels([f"{y:.2f}" for y in lats], fontsize=7.5)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(title, fontsize=10, fontweight="bold")

    if show_values and grid.n_cells <= 100:
        d_min = float(np.nanmin(data_hw)) if vmin is None else float(vmin)
        d_max = float(np.nanmax(data_hw)) if vmax is None else float(vmax)
        mid = 0.5 * (d_min + d_max)
        for r in range(grid.grid_height):
            for c in range(grid.grid_width):
                val = float(data_hw[r, c])
                if np.isfinite(val):
                    col = "white" if (cmap.endswith("_r") and val < mid) or (not cmap.endswith("_r") and val < mid and cmap in ("viridis", "magma", "plasma", "cividis", "Blues", "YlGnBu")) else "black"
                    if cmap == "RdBu_r":
                        col = "white" if abs(val - mid) > 0.35 * (d_max - d_min) else "black"
                    elif cmap in ("YlOrRd", "Blues", "BuGn", "PuBu"):
                        col = "white" if val > mid + 0.15 * (d_max - d_min) else "black"
                    ax.text(c, r, fmt.format(val), ha="center", va="center", fontsize=6.5, color=col)

    if annotate_center:
        ax.scatter([grid.center_col], [grid.center_row], marker="s", s=160, facecolors="none", edgecolors="cyan", linewidths=1.8, label="Center (4,4)")

    if cbar_label:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label(cbar_label, fontsize=8.5)
    return im


def generate_task11_figures(
    *,
    eda_payload: dict[str, Any],
    loader_df: pd.DataFrame,
    figures_dir: Path,
) -> list[str]:
    """Render all 22 reproducible Task 11 regional figures using real measurements."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9,
        }
    )
    grid: RegionalGridConfig = eda_payload["grid"]
    maps = eda_payload["spatial_maps"]
    ap = eda_payload["summary"]["analysis_period"]
    tr_y0 = ap["train_start_utc"][:4]
    tr_y1 = ap["train_end_utc"][:4]
    tr_lbl = f"{tr_y0}–{tr_y1} Train"
    years_cov = sorted({int(y) for y in range(int(tr_y0), int(tr_y1) + 1)})
    full_end_yr = str(eda_payload.get("acquired_end_year", tr_y1))
    full_lbl = f"{tr_y0}–{full_end_yr}"
    generated: list[str] = []

    def _finish(fig: plt.Figure, fname: str) -> None:
        out = figures_dir / fname
        _save(fig, out)
        generated.append(str(out))

    # 01 Regional grid layout (real 81 coordinates & center cell)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    lat2d, lon2d = grid.coordinate_mesh()
    elev = maps["elevation_m"]
    sc = ax.scatter(lon2d.ravel(), lat2d.ravel(), c=elev.ravel(), cmap="terrain", s=220, edgecolors=COLORS["navy"], linewidths=0.8)
    ax.scatter([grid.center_lon], [grid.center_lat], marker="*", s=340, color="red", edgecolors="black", zorder=5, label="Antalya Center (37.00°N, 30.75°E) [4,4]")
    for r, c, lat, lon in grid.iter_points_row_major():
        ax.text(lon, lat - 0.055, f"({r},{c})", ha="center", va="top", fontsize=6, color="#222222")
    ax.set_xlim(grid.longitudes[0] - 0.2, grid.longitudes[-1] + 0.2)
    ax.set_ylim(grid.latitudes[-1] - 0.2, grid.latitudes[0] + 0.2)
    ax.set_xlabel("Longitude (°E, Ascending W → E)")
    ax.set_ylabel("Latitude (°N, Descending Row Index N → S)")
    ax.set_title("EarthCast 9×9 ERA5 Regional Grid Layout (0.25° × 0.25° Spacing)")
    ax.grid(True, alpha=0.35)
    ax.legend(frameon=True, loc="upper right", fontsize=8)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Native ERA5 Cell Elevation (m)")
    _finish(fig, "01_regional_grid_layout.png")

    # 02..08 Single-variable spatial maps (acquired training slice)
    single_map_specs = (
        ("02_mean_temperature_spatial_map.png", "mean_temperature_2m", "YlOrRd", f"Mean 2m Temperature ({tr_lbl})", "Mean Temperature (°C)", "{:.1f}"),
        ("03_temperature_variability_spatial_map.png", "std_temperature_2m", "magma", f"2m Temperature Std Dev ({tr_lbl})", "Temperature Std Dev (°C)", "{:.2f}"),
        ("04_annual_precipitation_spatial_map.png", "annual_precipitation_mm", "Blues", f"Mean Annual Precipitation ({tr_lbl})", "Annual Precipitation (mm/yr)", "{:.0f}"),
        ("05_mean_humidity_spatial_map.png", "mean_relative_humidity_2m", "YlGnBu", f"Mean 2m Relative Humidity ({tr_lbl})", "Relative Humidity (%)", "{:.1f}"),
        ("06_mean_wind_speed_spatial_map.png", "mean_wind_speed_10m", "viridis", f"Mean 10m Wind Speed ({tr_lbl})", "Wind Speed (km/h)", "{:.1f}"),
        ("07_mean_cloud_cover_spatial_map.png", "mean_cloud_cover", "cividis", f"Mean Total Cloud Cover ({tr_lbl})", "Cloud Cover (%)", "{:.1f}"),
        ("08_mean_surface_pressure_spatial_map.png", "mean_surface_pressure", "plasma", f"Mean Surface Pressure ({tr_lbl})", "Surface Pressure (hPa)", "{:.0f}"),
    )
    for fname, key, cmap, title, cbar_lbl, fmt in single_map_specs:
        fig, ax = plt.subplots(figsize=(7.2, 5.8))
        _plot_spatial_map(ax, maps[key], grid, cmap=cmap, title=title, cbar_label=cbar_lbl, fmt=fmt)
        _finish(fig, fname)

    # 09 Elevation & near-zero-elevation indicator (explicit note that CDS land-sea mask is unavailable)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    _plot_spatial_map(axes[0], elev, grid, cmap="terrain", title="Native ERA5 Cell Elevation (elevation=nan)", cbar_label="Elevation (m)", fmt="{:.0f}")
    near_zero_elev = (elev <= 0.5).astype(np.float64)
    _plot_spatial_map(axes[1], near_zero_elev, grid, cmap="Blues", title="Near-Zero-Elevation Indicator (CDS LSM Unavailable)", cbar_label="1 = elev <= 0.5 m (Near-Zero-Elev Cell)", fmt="{:.0f}")
    fig.suptitle("Static Regional Elevation & Near-Zero-Elevation Indicator (Fractional CDS Land-Sea Mask Unavailable)", fontweight="bold")
    _finish(fig, "09_land_sea_and_elevation.png")

    # 10 Seasonal temperature maps
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6))
    s_temp = eda_payload["seasonal_temp"]
    vmin_t = float(min(np.nanmin(v) for v in s_temp.values()))
    vmax_t = float(max(np.nanmax(v) for v in s_temp.values()))
    for ax, s_name in zip(axes.ravel(), ("DJF", "MAM", "JJA", "SON")):
        _plot_spatial_map(ax, s_temp[s_name], grid, cmap="YlOrRd", title=f"{s_name} Mean 2m Temperature ({tr_y0}–{tr_y1})", cbar_label="°C", vmin=vmin_t, vmax=vmax_t, fmt="{:.1f}")
    fig.suptitle(f"Seasonal Spatial Mean Temperature ({tr_lbl}ing Slice)", fontweight="bold")
    _finish(fig, "10_seasonal_temperature_maps.png")

    # 11 Seasonal precipitation maps
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.6))
    s_pr = eda_payload["seasonal_precip_daily"]
    vmin_p = float(min(np.nanmin(v) for v in s_pr.values()))
    vmax_p = float(max(np.nanmax(v) for v in s_pr.values()))
    for ax, s_name in zip(axes.ravel(), ("DJF", "MAM", "JJA", "SON")):
        _plot_spatial_map(ax, s_pr[s_name], grid, cmap="Blues", title=f"{s_name} Mean Daily Precip ({tr_y0}–{tr_y1})", cbar_label="mm/day", vmin=vmin_p, vmax=vmax_p, fmt="{:.2f}")
    fig.suptitle(f"Seasonal Spatial Mean Precipitation Rate ({tr_lbl}ing Slice)", fontweight="bold")
    _finish(fig, "11_seasonal_precipitation_maps.png")

    # 12 & 13 Center-cell correlations
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    _plot_spatial_map(ax, eda_payload["corr_temp_center"], grid, cmap="YlOrRd", title=f"Spatial Correlation with Center Cell Temperature ({tr_y0}–{tr_y1})", cbar_label="Pearson r", vmin=0.5, vmax=1.0, fmt="{:.3f}")
    _finish(fig, "12_center_cell_temperature_correlation.png")

    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    _plot_spatial_map(ax, eda_payload["corr_precip_center"], grid, cmap="Blues", title=f"Spatial Correlation with Center Cell Precipitation ({tr_y0}–{tr_y1})", cbar_label="Pearson r", vmin=0.0, vmax=1.0, fmt="{:.2f}")
    _finish(fig, "13_center_cell_precipitation_correlation.png")

    # 14 Spatial correlation vs distance
    dist_df: pd.DataFrame = eda_payload["dist_df"]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for col, lbl, color, marker in (
        ("corr_sp", "Surface Pressure", COLORS["navy"], "o"),
        ("corr_temp", "Temperature 2m", COLORS["red"], "s"),
        ("corr_rh", "Relative Humidity 2m", COLORS["teal"], "^"),
        ("corr_precip", "Hourly Precipitation", COLORS["blue"], "D"),
    ):
        ax.scatter(dist_df["distance_from_center_km"], dist_df[col], s=28, alpha=0.8, color=color, marker=marker, label=lbl)
    ax.set_xlabel("Haversine Distance from Antalya Center [4,4] (km)")
    ax.set_ylabel(f"Pearson Correlation with Center Cell ({tr_y0}–{tr_y1})")
    ax.set_title("Spatial Correlation Decay Across 81 ERA5 Cells (0–160 km Radius)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False, fontsize=8.5)
    _finish(fig, "14_spatial_correlation_vs_distance.png")

    # 15 Regional weather snapshots
    snaps = eda_payload["snapshots"]
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.6))
    for col_i, (s_key, s_title) in enumerate((
        ("warm_peak", "Warm Peak"),
        ("cold_trough", "Cold Trough"),
        ("heavy_rain", "Peak Regional Rain"),
    )):
        sn = snaps[s_key]
        ts_lbl = sn["ts"][:16].replace("T", " ") + " UTC"
        _plot_spatial_map(axes[0, col_i], sn["temp"], grid, cmap="YlOrRd", title=f"{s_title} T2m\n{ts_lbl}", cbar_label="°C", fmt="{:.0f}", show_values=False)
        _plot_spatial_map(axes[1, col_i], sn["precip"], grid, cmap="Blues", title=f"{s_title} Precip\n{ts_lbl}", cbar_label="mm/h", vmin=0.0, vmax=max(0.5, float(np.max(sn["precip"]))), fmt="{:.1f}", show_values=False)
    fig.suptitle(f"Concrete Regional Meteorological Snapshots ({tr_lbl}ing Slice)", fontweight="bold")
    _finish(fig, "15_regional_weather_snapshots.png")

    # 16 Spatiotemporal precipitation sequence (t-15h..t)
    seq = eda_payload["precip_sequence"]
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 8.4))
    vmax_seq = max(0.5, float(max(np.max(item["precip_hw"]) for item in seq)))
    for ax, item in zip(axes.ravel(), seq):
        _plot_spatial_map(
            ax,
            item["precip_hw"],
            grid,
            cmap="Blues",
            title=f"t{item['offset_h']:+d}h ({item['timestamp_utc'][:16].replace('T', ' ')} UTC)",
            cbar_label="mm/h",
            vmin=0.0,
            vmax=vmax_seq,
            show_values=False,
        )
    fig.suptitle(f"Spatiotemporal Evolution of a Regional Precipitation Event ({tr_y0}–{tr_y1}, 16h Window)", fontweight="bold")
    _finish(fig, "16_spatiotemporal_precipitation_sequence.png")

    # 17 Spatial gradient distributions (physical km units)
    gr = eda_payload["gradients"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    axes[0, 0].hist(gr["temp_ns"], bins=45, color=COLORS["red"], alpha=0.75, label="North - South")
    axes[0, 0].hist(gr["temp_ew"], bins=45, color=COLORS["blue"], alpha=0.65, label="East - West")
    axes[0, 0].axvline(0.0, color=COLORS["navy"], linestyle="--")
    axes[0, 0].set_xlabel("Temperature Gradient (°C / 100 km)")
    axes[0, 0].set_ylabel("Hourly Count")
    axes[0, 0].set_title("Horizontal Temperature Gradients")
    axes[0, 0].legend(frameon=False, fontsize=8)

    axes[0, 1].hist(gr["center_minus_reg_temp"], bins=45, color=COLORS["teal"], alpha=0.8)
    axes[0, 1].axvline(0.0, color=COLORS["navy"], linestyle="--")
    axes[0, 1].set_xlabel("Center Cell minus Regional Mean Temperature (°C)")
    axes[0, 1].set_ylabel("Hourly Count")
    axes[0, 1].set_title("Center vs Regional Mean Temperature Contrast")

    axes[1, 0].hist(gr["sp_ns"], bins=45, color=COLORS["purple"], alpha=0.8)
    axes[1, 0].axvline(0.0, color=COLORS["navy"], linestyle="--")
    axes[1, 0].set_xlabel("Surface Pressure N-S Gradient (hPa / 100 km)")
    axes[1, 0].set_ylabel("Hourly Count")
    axes[1, 0].set_title("North-South Surface Pressure Gradient")

    axes[1, 1].hist(gr["precip_coverage"] * 100.0, bins=25, color=COLORS["navy"], alpha=0.85, log=True)
    axes[1, 1].set_xlabel("Regional Wet-Cell Coverage (Precip ≥ 0.1 mm/h, % of 81 cells)")
    axes[1, 1].set_ylabel("Hourly Count (log)")
    axes[1, 1].set_title("Spatial Precipitation Coverage Distribution")
    fig.suptitle(f"Regional Spatial Feature Diagnostics ({tr_lbl}ing Slice)", fontweight="bold")
    _finish(fig, "17_spatial_gradient_distributions.png")

    # 18 Center cell vs Task 01/02 single-cell source comparison
    comp_df: pd.DataFrame = eda_payload["comp_full_df"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x_c = np.arange(len(comp_df))
    axes[0].barh(x_c, comp_df["bias_regional_minus_legacy"], color=[COLORS["red"] if b < 0 else COLORS["blue"] for b in comp_df["bias_regional_minus_legacy"]], alpha=0.85)
    axes[0].axvline(0.0, color=COLORS["navy"], linestyle="--")
    axes[0].set_yticks(x_c)
    axes[0].set_yticklabels(comp_df["variable"], fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean Difference (Regional 248m - Legacy 53m)")
    axes[0].set_title("Center Cell Bias vs Legacy Source (Elevation Lapse Effect)")

    axes[1].barh(x_c, comp_df["pearson_corr"], color=COLORS["teal"], alpha=0.88)
    axes[1].set_yticks(x_c)
    axes[1].set_yticklabels(comp_df["variable"], fontsize=8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0.95, 1.005)
    axes[1].set_xlabel("Pearson Correlation r")
    axes[1].set_title("Center Cell Temporal Correlation with Legacy Source")
    fig.suptitle(f"Center Cell [4,4] (nearest, elev=nan) vs Existing Single-Cell Source ({full_lbl})", fontweight="bold")
    _finish(fig, "18_center_cell_source_comparison.png")

    # 19 Channel normalization diagnostics
    nd = eda_payload["normalization_diag"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    axes[0].hist(nd["z_temp_sample"], bins=40, color=COLORS["orange"], alpha=0.8, density=True)
    axes[0].set_xlabel("Normalized Temperature (Train-Fitted z-score)")
    axes[0].set_ylabel("Density")
    axes[0].set_title("Standardized Temperature 2m (mean=0, std=1)")

    axes[1].hist(nd["z_precip_default"], bins=35, color=COLORS["blue"], alpha=0.55, density=True, label="Linear z-score", log=True)
    axes[1].hist(nd["z_precip_log1p"], bins=35, color=COLORS["teal"], alpha=0.6, density=True, label="log1p + z-score", log=True)
    axes[1].set_xlabel("Normalized Precipitation (z-score)")
    axes[1].set_ylabel("Log Density")
    axes[1].set_title("Precipitation Normalization: Linear vs log1p+z-score")
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.suptitle(f"Train-Only ({tr_y0}–{tr_y1}) Channel Normalization Diagnostics", fontweight="bold")
    _finish(fig, "19_channel_normalization_diagnostics.png")

    # 20 Spatiotemporal window geometry diagram
    fig, ax = plt.subplots(figsize=(11.0, 4.6))
    ax.axvspan(-168, 0, color=COLORS["blue"], alpha=0.14, label="Causal Lookback Window X[t-L+1 : t+1]")
    ax.axvline(0, color=COLORS["navy"], linewidth=2.2, label="Forecast Origin t (cutoff)")
    ax.axvspan(1, 24, color=COLORS["orange"], alpha=0.18, label="Forecast Horizon (t+1h..t+24h)")
    for l_val, y_lvl in ((1, 0.85), (6, 0.72), (12, 0.59), (24, 0.46), (48, 0.33), (72, 0.20), (168, 0.07)):
        ax.barh(y_lvl, l_val, left=-l_val + 1, height=0.08, color=COLORS["teal"], alpha=0.88)
        ax.text(-l_val + 0.5, y_lvl, f"L={l_val}h ", ha="right", va="center", fontsize=8)
    ax.barh(0.46, 24, left=1, height=0.14, color=COLORS["red"], alpha=0.8)
    ax.text(13.0, 0.46, "Horizon\n+24h", ha="center", va="center", color="white", fontsize=7.5, fontweight="bold")
    ax.set_xlim(-195, 34)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.set_xlabel("Hours Relative to Forecast Origin t (0 = Latest Permitted Input Hour)")
    ax.set_title("Causal Spatiotemporal Window Geometry Across Supported Lookbacks (Zero Future Leak)")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    _finish(fig, "20_spatiotemporal_window_geometry.png")

    # 21 Dataset split timeline & acquired vs quota-pending regional coverage
    sc = eda_payload["split_counts"]
    acq_end = float(eda_payload.get("acquired_end_year_float", 2025.0))
    fig, ax = plt.subplots(figsize=(11.4, 4.4))
    # Top bar: Planned benchmark partition firewall
    ax.barh(0.28, 8, left=2015, height=0.32, color=COLORS["blue"], alpha=0.88, label=f"Planned Train 2015–2022 ({sc['train']:,} origins)")
    ax.barh(0.28, 1, left=2023, height=0.32, color=COLORS["teal"], alpha=0.90, label=f"Planned Dev 2023 ({sc['dev']:,} origins)")
    ax.barh(0.28, 1, left=2024, height=0.32, color=COLORS["navy"], alpha=0.90, label=f"Planned Eval 2024 ({sc['eval']:,} origins)")
    ax.barh(0.28, 1, left=2025, height=0.32, color=COLORS["red"], alpha=0.35, hatch="//", edgecolor=COLORS["red"], label="Holdout 2025 (BLOCKED / Untouched)")
    # Bottom bar: Actual Regional ERA5 acquired vs daily-quota-pending
    acq_span = max(0.0, acq_end - 2015.0)
    acq_hours = int(eda_payload.get("n_total_hours", ap["n_train_hours"]))
    ax.barh(-0.22, acq_span, left=2015, height=0.32, color=COLORS["green"], alpha=0.88, label=f"Acquired Regional Zarr ({full_lbl}, {acq_hours:,}h)")
    if acq_end < 2025.0:
        ax.barh(-0.22, 2025.0 - acq_end, left=acq_end, height=0.32, color=COLORS["orange"], alpha=0.45, hatch="..", edgecolor=COLORS["orange"], label=f"Pending Daily Quota ({int(acq_end)}–2024)")
    ax.axvline(2025, color=COLORS["red"], linestyle="--", linewidth=2.0)
    ax.set_xlim(2014.8, 2026.2)
    ax.set_ylim(-0.75, 0.72)
    ax.set_yticks([-0.22, 0.28])
    ax.set_yticklabels(["Regional Store\nStatus", "Benchmark\nFirewall"], fontsize=8.5)
    ax.set_xticks(range(2015, 2027))
    ax.set_xlabel("Calendar Year (UTC)")
    ax.set_title("Chronological Dataset Partitioning, Regional Acquisition Status, and 2025 Firewall")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.35), ncol=3, fontsize=7.8)
    _finish(fig, "21_dataset_split_timeline.png")

    # 22 Data loading performance benchmark
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    np_df = loader_df[loader_df["backend"] == "numpy_zarr"]
    for lb, col in ((1, COLORS["slate"]), (24, COLORS["blue"]), (72, COLORS["teal"]), (168, COLORS["purple"])):
        sub = np_df[(np_df["lookback_hours"] == lb) & (np_df["normalized"] == (lb > 24))]
        if sub.empty:
            sub = np_df[np_df["lookback_hours"] == lb]
        sub = sub.sort_values("batch_size")
        axes[0].plot(sub["batch_size"], sub["samples_per_sec"], "o-", color=col, linewidth=1.8, label=f"L={lb}h")
    axes[0].set_xlabel("Batch Size")
    axes[0].set_ylabel("Warm Throughput (samples / sec)")
    axes[0].set_title("Lazy Zarr Window Throughput vs Lookback & Batch Size")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(frameon=False, fontsize=8)

    pt_df = loader_df[loader_df["backend"] == "pytorch_dataloader"]
    comp_labels = ["NumPy Zarr\n(L=24h, bs=32)", "PyTorch NW=0\n(L=24h, bs=32)", "PyTorch NW=2\n(L=24h, bs=32)"]
    np_24_32 = np_df[(np_df["lookback_hours"] == 24) & (np_df["batch_size"] == 32) & (np_df["normalized"] == True)]
    tp_vals = [
        float(np_24_32["samples_per_sec"].iloc[0]) if not np_24_32.empty else 0.0,
        float(pt_df[pt_df["num_workers"] == 0]["samples_per_sec"].iloc[0]) if not pt_df[pt_df["num_workers"] == 0].empty else 0.0,
        float(pt_df[pt_df["num_workers"] == 2]["samples_per_sec"].iloc[0]) if not pt_df[pt_df["num_workers"] == 2].empty else 0.0,
    ]
    axes[1].bar(comp_labels, tp_vals, color=[COLORS["blue"], COLORS["teal"], COLORS["orange"]], alpha=0.9)
    for i, v in enumerate(tp_vals):
        axes[1].text(i, v, f"{v:.1f} s/s", ha="center", va="bottom", fontsize=8)
    axes[1].set_ylabel("Throughput (samples / sec)")
    axes[1].set_title("NumPy vs PyTorch DataLoader Worker Scaling (L=24h)")
    axes[1].grid(True, alpha=0.3, axis="y")
    fig.suptitle("Measured Zarr + Spatiotemporal DataLoader Performance", fontweight="bold")
    _finish(fig, "22_data_loading_performance.png")

    return generated
