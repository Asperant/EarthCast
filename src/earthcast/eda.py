"""Reproducible exploratory analysis for the training period only."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose

from earthcast.config import HOURLY_VARIABLES
from earthcast.features import validate_weather_frame

TRAIN_START = "2015-01-01"
TRAIN_END = "2022-12-31"
FIGURE_NAMES = (
    "01_temperature_time_series.png",
    "02_monthly_temperature_distribution.png",
    "03_hourly_temperature_profile.png",
    "04_correlation_heatmap.png",
    "05_feature_distributions.png",
    "06_feature_boxplots.png",
    "07_temperature_autocorrelation.png",
    "08_temperature_lag_correlations.png",
    "09_temperature_seasonal_decomposition.png",
    "10_wind_rose.png",
    "11_precipitation_distribution.png",
)
COLORS = {
    "blue": "#276FBF",
    "navy": "#183153",
    "teal": "#2A9D8F",
    "orange": "#E76F51",
    "gold": "#E9C46A",
    "light": "#DDE7F0",
    "gray": "#718096",
}


def _utc_timestamp(value: str, end_of_day: bool = False) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    timestamp = timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
    if end_of_day and len(value) == 10:
        timestamp += pd.Timedelta(days=1) - pd.Timedelta(nanoseconds=1)
    return timestamp


def _season_names(months: pd.Series) -> pd.Series:
    mapping = {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Autumn", 10: "Autumn", 11: "Autumn",
    }
    return months.map(mapping)


def _training_frame(
    frame: pd.DataFrame,
    training_start: str = TRAIN_START,
    training_end: str = TRAIN_END,
) -> pd.DataFrame:
    data = validate_weather_frame(frame)
    start = _utc_timestamp(training_start)
    end = _utc_timestamp(training_end, end_of_day=True)
    if start > end:
        raise ValueError("Training start must be on or before training end.")
    training = data.loc[data["timestamp"].between(start, end)].copy()
    if training.empty:
        raise ValueError("The input dataset does not overlap the configured training period.")
    return training.reset_index(drop=True)


def _statistics(training: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    zero_meaningful = {
        "precipitation",
        "shortwave_radiation",
        "wind_speed_10m",
        "cloud_cover",
        "relative_humidity_2m",
    }
    for spec in HOURLY_VARIABLES:
        values = pd.to_numeric(training[spec.api_name], errors="coerce")
        row: dict[str, Any] = {
            "variable": spec.api_name,
            "units": spec.unit,
            "count": int(values.count()),
            "missing_count": int(values.isna().sum()),
            "zero_count": int(values.eq(0).sum()) if spec.api_name in zero_meaningful else None,
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std()),
            "variance": float(values.var()),
            "minimum": float(values.min()),
            "q25": float(values.quantile(0.25)),
            "q75": float(values.quantile(0.75)),
            "maximum": float(values.max()),
            "skewness": float(values.skew()),
            "kurtosis": float(values.kurt()),
            "circular_mean_deg": None,
            "circular_std_deg": None,
        }
        if spec.api_name == "wind_direction_10m":
            moving = training["wind_speed_10m"].to_numpy(dtype=float) > 0.0
            angles = np.deg2rad(values.to_numpy(dtype=float)[moving] % 360.0)
            row["circular_observation_count"] = int(moving.sum())
            if len(angles):
                mean_sin = float(np.sin(angles).mean())
                mean_cos = float(np.cos(angles).mean())
                resultant = min(1.0, max(0.0, float(np.hypot(mean_sin, mean_cos))))
                row["circular_mean_deg"] = float(np.rad2deg(np.arctan2(mean_sin, mean_cos)) % 360.0)
                row["circular_std_deg"] = (
                    float(np.rad2deg(np.sqrt(-2.0 * np.log(resultant)))) if resultant > 0 else None
                )
            for key in ("mean", "median", "std", "variance", "skewness", "kurtosis"):
                row[key] = None
            row["zero_count"] = None
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def _correlations(training: pd.DataFrame) -> pd.DataFrame:
    columns = [spec.api_name for spec in HOURLY_VARIABLES if spec.api_name != "wind_direction_10m"]
    source = training.loc[:, columns].astype(float).copy()
    direction = np.deg2rad(training["wind_direction_10m"].to_numpy(dtype=float) % 360.0)
    moving = training["wind_speed_10m"].to_numpy(dtype=float) > 0.0
    source["wind_direction_sin"] = np.where(moving, np.sin(direction), 0.0)
    source["wind_direction_cos"] = np.where(moving, np.cos(direction), 0.0)
    source.columns = [name.replace("_", " ") for name in source.columns]
    return source.corr(method="pearson")


def _autocorrelation(values: np.ndarray, lags: list[int]) -> pd.DataFrame:
    result = []
    for lag in lags:
        if lag >= len(values):
            continue
        left = values[:-lag] if lag else values
        right = values[lag:] if lag else values
        result.append({"lag_hours": int(lag), "correlation": float(np.corrcoef(left, right)[0, 1])})
    return pd.DataFrame(result)


def analyze_training_data(
    frame: pd.DataFrame,
    *,
    training_start: str = TRAIN_START,
    training_end: str = TRAIN_END,
) -> dict[str, Any]:
    """Calculate training-only statistics, temporal profiles, and correlations."""
    training = _training_frame(frame, training_start, training_end)
    training["hour_utc"] = pd.DatetimeIndex(training["timestamp"]).hour
    training["month"] = pd.DatetimeIndex(training["timestamp"]).month
    training["year"] = pd.DatetimeIndex(training["timestamp"]).year
    training["season"] = _season_names(training["month"])
    temperature = training["temperature_2m"].astype(float)
    indexed = training.set_index("timestamp")
    daily = indexed["temperature_2m"].resample("D").agg(["mean", "min", "max", "std"])
    hourly = training.groupby("hour_utc")["temperature_2m"].agg(["mean", "std", "count"])
    monthly = training.groupby("month")["temperature_2m"].agg(["mean", "median", "std", "count"])
    seasonal = training.groupby("season", sort=False)["temperature_2m"].agg(
        ["mean", "median", "std", "count"]
    )
    annual = training.groupby("year")["temperature_2m"].agg(["mean", "min", "max", "std", "count"])
    correlations = _correlations(training)
    autocorrelation = _autocorrelation(temperature.to_numpy(), list(range(169)))
    lag_correlations = _autocorrelation(
        temperature.to_numpy(), [1, 3, 6, 12, 24, 48, 72, 168, 336, 720, 8760]
    )
    monthly_series = indexed["temperature_2m"].resample("MS").mean().asfreq("MS")
    if monthly_series.isna().any() or len(monthly_series) < 24:
        raise ValueError("Seasonal decomposition requires 24 consecutive monthly training means.")
    decomposition = seasonal_decompose(
        monthly_series, model="additive", period=12, two_sided=True, extrapolate_trend=0
    )
    decomp_frame = pd.DataFrame(
        {
            "observed_monthly_mean_c": decomposition.observed,
            "trend_c": decomposition.trend,
            "seasonal_c": decomposition.seasonal,
            "residual_c": decomposition.resid,
        }
    )
    precipitation = training["precipitation"].astype(float)
    wet = precipitation > 0.0
    moving = training["wind_speed_10m"].to_numpy(dtype=float) > 0.0
    angles = np.deg2rad(training["wind_direction_10m"].to_numpy(dtype=float)[moving] % 360.0)
    mean_sin = float(np.sin(angles).mean()) if len(angles) else 0.0
    mean_cos = float(np.cos(angles).mean()) if len(angles) else 0.0
    corr_temp = correlations["temperature 2m"].drop(labels=["temperature 2m"])
    strongest = corr_temp.reindex(corr_temp.abs().sort_values(ascending=False).index).head(5)
    annual_slope = (
        float(np.polyfit(annual.index.to_numpy(dtype=float), annual["mean"].to_numpy(), 1)[0])
        if len(annual) > 1 else None
    )
    acf = autocorrelation.set_index("lag_hours")["correlation"]
    minimum_index = int(temperature.to_numpy().argmin())
    maximum_index = int(temperature.to_numpy().argmax())
    findings: dict[str, Any] = {
        "analysis_period_utc": {
            "start": training["timestamp"].iloc[0].isoformat(),
            "end": training["timestamp"].iloc[-1].isoformat(),
        },
        "training_record_count": int(len(training)),
        "variable_count": int(len(HOURLY_VARIABLES)),
        "temperature": {
            "mean_c": float(temperature.mean()),
            "median_c": float(temperature.median()),
            "std_c": float(temperature.std()),
            "minimum_c": float(temperature.min()),
            "maximum_c": float(temperature.max()),
            "minimum_timestamp_utc": training["timestamp"].iloc[minimum_index].isoformat(),
            "maximum_timestamp_utc": training["timestamp"].iloc[maximum_index].isoformat(),
        },
        "temperature_profile": {
            "warmest_mean_month": int(monthly["mean"].idxmax()),
            "coldest_mean_month": int(monthly["mean"].idxmin()),
            "warmest_mean_season": str(seasonal["mean"].idxmax()),
            "coldest_mean_season": str(seasonal["mean"].idxmin()),
            "warmest_mean_utc_hour": int(hourly["mean"].idxmax()),
            "coldest_mean_utc_hour": int(hourly["mean"].idxmin()),
            "annual_mean_linear_slope_c_per_year": annual_slope,
        },
        "strongest_temperature_pearson_correlations": {
            str(name): float(value) for name, value in strongest.items()
        },
        "temperature_autocorrelation": {
            str(lag): float(acf.loc[lag]) for lag in (1, 24, 168) if lag in acf.index
        },
        "precipitation": {
            "wet_hour_count": int(wet.sum()),
            "wet_hour_fraction": float(wet.mean()),
            "dry_hour_fraction": float((~wet).mean()),
            "wet_hour_mean_mm": float(precipitation[wet].mean()) if wet.any() else 0.0,
            "total_mm": float(precipitation.sum()),
            "maximum_hourly_mm": float(precipitation.max()),
            "maximum_hourly_timestamp_utc": training["timestamp"].iloc[
                int(precipitation.to_numpy().argmax())
            ].isoformat(),
        },
        "wind_direction_circular": {
            "mean_direction_deg": (
                float(np.rad2deg(np.arctan2(mean_sin, mean_cos)) % 360.0) if len(angles) else None
            ),
            "resultant_length": float(np.hypot(mean_sin, mean_cos)),
            "non_calm_observation_count": int(moving.sum()),
            "correlation_treatment": "Pearson correlations use sine and cosine components; direction degrees are excluded.",
        },
        "seasonal_decomposition": {
            "method": "Classical additive seasonal_decompose",
            "sampling_frequency": "Monthly mean temperature from hourly training observations",
            "period": 12,
            "two_sided_trend": True,
            "training_only": True,
        },
        "limitations": [
            "ERA5 is a gridded reanalysis product, not an Antalya station observation.",
            "One 0.25-degree grid cell cannot represent all local elevation, coastline, or urban effects.",
            "EDA and feature choices are restricted to the 2015-2022 training period.",
            "Associations are descriptive and do not establish causation.",
        ],
    }
    return {
        "training": training,
        "statistics": _statistics(training),
        "correlations": correlations,
        "hourly_profile": hourly,
        "monthly_profile": monthly,
        "seasonal_profile": seasonal,
        "annual_profile": annual,
        "daily_temperature": daily,
        "autocorrelation": autocorrelation,
        "lag_correlations": lag_correlations,
        "decomposition": decomp_frame,
        "findings": findings,
    }


def _save(fig: plt.Figure, directory: Path, filename: str) -> None:
    fig.savefig(directory / filename, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _make_figures(results: dict[str, Any], directory: Path) -> None:
    training = results["training"].set_index("timestamp")
    correlations = results["correlations"]
    labels = {spec.api_name: f"{spec.label} ({spec.unit})" for spec in HOURLY_VARIABLES}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 12,
            "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
            "figure.facecolor": "white", "axes.facecolor": "white",
        }
    )

    daily = results["daily_temperature"]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(daily.index, daily["mean"], color=COLORS["blue"], linewidth=0.8)
    ax.fill_between(daily.index, daily["min"], daily["max"], color=COLORS["blue"], alpha=0.12, label="Daily min–max")
    ax.set(title="Antalya ERA5 2 m Temperature, Training Period", xlabel="UTC date", ylabel="Temperature (°C)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    _save(fig, directory, FIGURE_NAMES[0])

    monthly_data = [training.loc[training.index.month == month, "temperature_2m"].to_numpy() for month in range(1, 13)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    box = ax.boxplot(monthly_data, patch_artist=True, showfliers=False, widths=0.68)
    for patch in box["boxes"]:
        patch.set_facecolor(COLORS["light"])
        patch.set_edgecolor(COLORS["blue"])
    for median in box["medians"]:
        median.set_color(COLORS["orange"])
        median.set_linewidth(1.5)
    ax.set(
        title="Monthly Temperature Distribution", xlabel="Month", ylabel="Temperature at 2 m (°C)",
        xticks=np.arange(1, 13),
        xticklabels=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    )
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    _save(fig, directory, FIGURE_NAMES[1])

    hourly = results["hourly_profile"]
    hours = hourly.index.to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(hours, hourly["mean"], color=COLORS["orange"], linewidth=2, label="Mean")
    ax.fill_between(hours, hourly["mean"] - hourly["std"], hourly["mean"] + hourly["std"], color=COLORS["orange"], alpha=0.18, label="±1 standard deviation")
    ax.set(title="Mean Daily Temperature Profile", xlabel="Hour of day (UTC)", ylabel="Temperature at 2 m (°C)", xticks=np.arange(0, 24, 3))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    _save(fig, directory, FIGURE_NAMES[2])

    fig, ax = plt.subplots(figsize=(11, 9))
    image = ax.imshow(correlations.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    names = list(correlations.columns)
    ax.set_xticks(np.arange(len(names)), labels=names, rotation=55, ha="right")
    ax.set_yticks(np.arange(len(names)), labels=names)
    ax.set_title("Training-Period Pearson Correlations")
    for row in range(len(names)):
        for column in range(len(names)):
            ax.text(column, row, f"{correlations.iloc[row, column]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(image, ax=ax, label="Pearson correlation", shrink=0.78)
    fig.tight_layout()
    _save(fig, directory, FIGURE_NAMES[3])

    columns = [
        "temperature_2m", "relative_humidity_2m", "dew_point_2m", "precipitation",
        "surface_pressure", "pressure_msl", "wind_speed_10m", "cloud_cover", "shortwave_radiation",
    ]
    fig, axes = plt.subplots(3, 3, figsize=(11, 9))
    for ax, column in zip(axes.flat, columns):
        values = training[column].to_numpy(dtype=float)
        if column == "precipitation":
            values = values[values > 0]
            ax.set_title("Precipitation, wet hours only")
            ax.set_xlabel("mm per preceding hour")
        else:
            ax.set_title(labels[column])
            ax.set_xlabel(next(spec.unit for spec in HOURLY_VARIABLES if spec.api_name == column))
        ax.hist(values, bins=35, color=COLORS["teal"], alpha=0.86, edgecolor="white", linewidth=0.35)
        ax.set_ylabel("Hours")
        ax.grid(axis="y", alpha=0.15)
    fig.suptitle("Meteorological Feature Distributions", y=1.01, fontsize=14)
    fig.tight_layout()
    _save(fig, directory, FIGURE_NAMES[4])

    fig, axes = plt.subplots(3, 3, figsize=(11, 9))
    for ax, column in zip(axes.flat, columns):
        values = training[column].to_numpy(dtype=float)
        if column == "precipitation":
            values = values[values > 0]
            ax.set_title("Precipitation, wet hours (mm)")
        else:
            ax.set_title(labels[column])
        ax.boxplot(values, vert=False, patch_artist=True, showfliers=False, widths=0.55, boxprops={"facecolor": COLORS["light"], "color": COLORS["blue"]}, medianprops={"color": COLORS["orange"], "linewidth": 1.4})
        ax.set_yticks([])
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Meteorological Feature Boxplots", y=1.01, fontsize=14)
    fig.tight_layout()
    _save(fig, directory, FIGURE_NAMES[5])

    acf = results["autocorrelation"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(acf["lag_hours"], acf["correlation"], color=COLORS["blue"], linewidth=1.15)
    ax.axhline(0, color=COLORS["gray"], linewidth=0.8)
    ax.set(title="Temperature Autocorrelation", xlabel="Lag (hours)", ylabel="Pearson correlation", xlim=(0, 168), ylim=(-1, 1))
    ax.set_xticks(np.arange(0, 169, 24))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    _save(fig, directory, FIGURE_NAMES[6])

    lag_corr = results["lag_correlations"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lag_positions = np.arange(len(lag_corr))
    ax.bar(lag_positions, lag_corr["correlation"], color=COLORS["teal"], width=0.7)
    ax.set(title="Temperature Correlation at Selected Lags", xlabel="Lag (hours)", ylabel="Pearson correlation", ylim=(-1, 1))
    ax.set_xticks(lag_positions, labels=lag_corr["lag_hours"].astype(str), rotation=35)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    _save(fig, directory, FIGURE_NAMES[7])

    decomposition = results["decomposition"]
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    specifications = (
        ("observed_monthly_mean_c", "Observed monthly mean", COLORS["blue"]),
        ("trend_c", "Trend (12-month centered average)", COLORS["orange"]),
        ("seasonal_c", "Seasonal component", COLORS["teal"]),
        ("residual_c", "Residual", COLORS["gray"]),
    )
    for ax, (column, title, color) in zip(axes, specifications):
        ax.plot(decomposition.index, decomposition[column], color=color, linewidth=1.15)
        ax.set_ylabel("°C")
        ax.set_title(title, loc="left", fontsize=9)
        ax.grid(axis="y", alpha=0.18)
    axes[-1].set_xlabel("Month (UTC)")
    fig.suptitle("Additive Monthly Temperature Decomposition (Period = 12)", y=1.005, fontsize=13)
    fig.tight_layout()
    _save(fig, directory, FIGURE_NAMES[8])

    direction = training["wind_direction_10m"].to_numpy(dtype=float) % 360.0
    speed = training["wind_speed_10m"].to_numpy(dtype=float)
    non_calm = speed > 0.0
    direction = (direction + 11.25) % 360.0 - 11.25
    edges = np.arange(-11.25, 348.76, 22.5)
    centers = np.deg2rad(np.arange(0.0, 360.0, 22.5))
    speed_edges = (0.0, 5.0, 10.0, 20.0, np.inf)
    speed_labels = ("0–5 km/h", "5–10 km/h", "10–20 km/h", ">20 km/h")
    speed_colors = ("#A9D6E5", "#61A5C2", "#276FBF", "#183153")
    fig, ax = plt.subplots(figsize=(7.4, 7.4), subplot_kw={"projection": "polar"})
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    bottom = np.zeros(16)
    total = max(1, int(non_calm.sum()))
    for lower, upper, label, color in zip(speed_edges[:-1], speed_edges[1:], speed_labels, speed_colors):
        selected = non_calm & (speed >= lower) & (speed < upper)
        counts, _ = np.histogram(direction[selected], bins=edges)
        percentages = counts / total * 100.0
        ax.bar(centers, percentages, width=np.deg2rad(20.5), bottom=bottom, color=color, edgecolor="white", linewidth=0.45, label=label)
        bottom += percentages
    ax.set_title(f"Wind Rose by Direction From\nCalm hours excluded: {int((~non_calm).sum())}", pad=22)
    ax.set_ylabel("Share of non-calm hours (%)", labelpad=22)
    ax.legend(title="Wind speed", loc="lower left", bbox_to_anchor=(1.05, -0.02), frameon=False)
    ax.grid(alpha=0.35)
    fig.tight_layout()
    _save(fig, directory, FIGURE_NAMES[9])

    precipitation = training["precipitation"].to_numpy(dtype=float)
    wet = precipitation > 0.0
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar(("Dry hour", "Wet hour"), (float((~wet).mean() * 100), float(wet.mean() * 100)), color=(COLORS["light"], COLORS["blue"]))
    axes[0].set(title="Hourly occurrence", ylabel="Share of training hours (%)")
    axes[0].grid(axis="y", alpha=0.2)
    positive = precipitation[wet]
    if len(positive):
        bins = np.logspace(-2, np.log10(max(1.0, float(positive.max()))), 34)
        axes[1].hist(positive, bins=bins, color=COLORS["teal"], edgecolor="white", linewidth=0.4)
        axes[1].set_xscale("log")
    axes[1].set(title="Positive hourly amounts", xlabel="Precipitation (mm, log scale)", ylabel="Wet hours")
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle("Precipitation Distribution", y=1.02, fontsize=13)
    fig.tight_layout()
    _save(fig, directory, FIGURE_NAMES[10])


def _summary(findings: dict[str, Any]) -> str:
    temp = findings["temperature"]
    profile = findings["temperature_profile"]
    precipitation = findings["precipitation"]
    acf = findings["temperature_autocorrelation"]
    correlations = findings["strongest_temperature_pearson_correlations"]
    corr_text = "\n".join(f"- {name}: r = {value:.3f}" for name, value in correlations.items())
    limits = "\n".join(f"- {item}" for item in findings["limitations"])
    return f"""# EarthCast Training-Period EDA

## Scope

- ERA5 reanalysis, UTC, {findings['analysis_period_utc']['start']} to {findings['analysis_period_utc']['end']}.
- {findings['training_record_count']:,} hourly training records and {findings['variable_count']} meteorological variables.
- Statistics, correlations, and feature decisions use the training period only.
- This is retrospective reanalysis, not an operational forecast or station observation.

## Temperature

- Mean {temp['mean_c']:.2f} °C; median {temp['median_c']:.2f} °C; standard deviation {temp['std_c']:.2f} °C.
- Observed range {temp['minimum_c']:.2f} to {temp['maximum_c']:.2f} °C.
- Warmest and coldest mean months: {profile['warmest_mean_month']} and {profile['coldest_mean_month']}.
- Mean temperature peaks at {profile['warmest_mean_utc_hour']:02d}:00 UTC and is lowest at {profile['coldest_mean_utc_hour']:02d}:00 UTC.
- Descriptive annual-mean linear slope: {profile['annual_mean_linear_slope_c_per_year']:.3f} °C/year.

## Temperature correlations

Pearson correlations are descriptive; wind direction is represented by sine and cosine components.

{corr_text}

## Temporal dependence

- Temperature autocorrelation: 1 h = {acf.get('1', float('nan')):.3f}; 24 h = {acf.get('24', float('nan')):.3f}; 168 h = {acf.get('168', float('nan')):.3f}.
- Decomposition: {findings['seasonal_decomposition']['method']} on monthly mean temperature, period 12 calendar months, two-sided trend. It uses training data only.

## Precipitation

- Wet hours (> 0 mm): {precipitation['wet_hour_fraction']:.1%}; dry hours: {precipitation['dry_hour_fraction']:.1%}.
- Mean during wet hours: {precipitation['wet_hour_mean_mm']:.2f} mm; largest hourly amount: {precipitation['maximum_hourly_mm']:.2f} mm.

## Limitations

{limits}

## Artifacts

See statistics.csv, correlations.csv, the temporal profile CSV files, findings.json, and figures/.
"""


def run_eda(
    input_path: str | Path,
    output_dir: str | Path = "reports/eda",
    *,
    training_start: str = TRAIN_START,
    training_end: str = TRAIN_END,
) -> dict[str, Any]:
    """Run training-only EDA and write numerical reports plus all required figures."""
    output_dir = Path(output_dir)
    results = analyze_training_data(
        pd.read_parquet(input_path), training_start=training_start, training_end=training_end
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    results["statistics"].to_csv(output_dir / "statistics.csv", index=False, float_format="%.8g")
    results["correlations"].to_csv(output_dir / "correlations.csv", float_format="%.8g")
    for key, filename in (
        ("hourly_profile", "hourly_temperature_profile.csv"),
        ("monthly_profile", "monthly_temperature_profile.csv"),
        ("seasonal_profile", "seasonal_temperature_profile.csv"),
        ("annual_profile", "annual_temperature_profile.csv"),
        ("autocorrelation", "temperature_autocorrelation.csv"),
        ("lag_correlations", "temperature_lag_correlations.csv"),
        ("decomposition", "temperature_seasonal_decomposition.csv"),
    ):
        results[key].to_csv(output_dir / filename, float_format="%.8g")
    (output_dir / "findings.json").write_text(
        json.dumps(results["findings"], indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "summary.md").write_text(_summary(results["findings"]), encoding="utf-8")
    _make_figures(results, figure_dir)
    return {
        "findings": results["findings"],
        "figures": [str(figure_dir / name) for name in FIGURE_NAMES],
        "statistics": str(output_dir / "statistics.csv"),
        "correlations": str(output_dir / "correlations.csv"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze only the EarthCast training period.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/antalya_era5_2015-01-01_2025-12-31.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/eda"))
    parser.add_argument("--training-start", default=TRAIN_START)
    parser.add_argument("--training-end", default=TRAIN_END)
    return parser


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    try:
        result = run_eda(args.input, args.output_dir, training_start=args.training_start, training_end=args.training_end)
    except (OSError, ValueError, KeyError) as error:
        logging.error("%s", error)
        return 1
    logging.info("Training records: %s", result["findings"]["training_record_count"])
    logging.info("Generated %s figures in %s", len(result["figures"]), args.output_dir / "figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
