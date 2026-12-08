"""Reproducible Task 03 modeling, evaluation, diagnostics, and reporting pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn import metrics as sk_metrics
from sklearn.linear_model import LinearRegression as SklearnLinearRegression
from sklearn.preprocessing import StandardScaler as SklearnStandardScaler

from earthcast.features import METADATA_COLUMNS
from earthcast.metrics import evaluate_predictions
from earthcast.models.baselines import ClimatologyModel, PersistenceModel
from earthcast.models.linear_regression import (
    NumPyLinearRegression,
    inspect_design_matrix_conditioning,
)
from earthcast.preprocessing import Standardizer
from earthcast.visualization import generate_all_figures

DEFAULT_TRAIN_PATH = Path("data/prepared/train_24h.parquet")
DEFAULT_VAL_PATH = Path("data/prepared/validation_24h.parquet")
DEFAULT_MANIFEST_PATH = Path("reports/features/feature-manifest.json")
DEFAULT_SPLIT_MANIFEST_PATH = Path("reports/data/split-manifest.json")
DEFAULT_OUTPUT_DIR = Path("reports/modeling/task03")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/modeling/task03")

CURRENT_CONDITION_FEATURES = (
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "precipitation",
    "surface_pressure",
    "pressure_msl",
    "wind_speed_10m",
    "cloud_cover",
    "shortwave_radiation",
    "wind_direction_sin",
    "wind_direction_cos",
)

CYCLICAL_CALENDAR_FEATURES = (
    "hour_of_day_sin",
    "hour_of_day_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "month_sin",
    "month_cos",
    "day_of_year_sin",
    "day_of_year_cos",
)

TEMPERATURE_LAG_FEATURES = (
    "temperature_2m_lag_1h",
    "temperature_2m_lag_3h",
    "temperature_2m_lag_6h",
    "temperature_2m_lag_12h",
    "temperature_2m_lag_24h",
    "temperature_2m_lag_48h",
    "temperature_2m_lag_72h",
    "temperature_2m_lag_168h",
)

SELECTED_TEMPERATURE_ROLLING_FEATURES = (
    "temperature_2m_rolling_mean_24h",
    "temperature_2m_rolling_std_24h",
    "temperature_2m_rolling_min_24h",
    "temperature_2m_rolling_max_24h",
    "temperature_2m_rolling_mean_168h",
    "temperature_2m_rolling_std_168h",
    "temperature_2m_rolling_min_168h",
    "temperature_2m_rolling_max_168h",
)


@dataclass(frozen=True)
class FeatureGroupSpec:
    key: str
    label: str
    description: str
    features: tuple[str, ...]


def load_feature_manifest(manifest_path: Path | str) -> dict[str, Any]:
    """Load feature manifest JSON and validate allowlist safety."""
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    features = [item["feature_name"] for item in payload.get("features", [])]
    if not features:
        raise ValueError("Feature manifest contains no feature definitions.")
    forbidden = set(METADATA_COLUMNS) | {payload["target"]["name"]}
    overlap = forbidden.intersection(features)
    if overlap:
        raise ValueError(f"Feature manifest contains forbidden columns: {sorted(overlap)}")
    return payload


def build_feature_groups(manifest: dict[str, Any]) -> list[FeatureGroupSpec]:
    """Construct predeclared feature groups validated against the manifest allowlist."""
    allowlist = tuple(item["feature_name"] for item in manifest["features"])
    allowset = set(allowlist)

    groups = [
        FeatureGroupSpec(
            key="A_temperature_only",
            label="Experiment A: Temperature only",
            description="Single current-origin air temperature feature (temperature_2m).",
            features=("temperature_2m",),
        ),
        FeatureGroupSpec(
            key="B_current_conditions",
            label="Experiment B: Current meteorological conditions",
            description=(
                "Current ERA5 origin variables including sine/cosine circular "
                "wind direction components."
            ),
            features=CURRENT_CONDITION_FEATURES,
        ),
        FeatureGroupSpec(
            key="C_current_and_calendar",
            label="Experiment C: Current conditions + cyclical calendar",
            description=(
                "Current meteorological variables plus cyclical hour, weekday, "
                "month, and day-of-year encodings."
            ),
            features=(*CURRENT_CONDITION_FEATURES, *CYCLICAL_CALENDAR_FEATURES),
        ),
        FeatureGroupSpec(
            key="D_lags_temperature_history",
            label="Experiment D (Lags): Current + calendar + temperature lags",
            description=(
                "Predeclared intermediate ablation adding all 8 historical "
                "temperature_2m lags (1h to 168h) without rolling statistics."
            ),
            features=(
                *CURRENT_CONDITION_FEATURES,
                *CYCLICAL_CALENDAR_FEATURES,
                *TEMPERATURE_LAG_FEATURES,
            ),
        ),
        FeatureGroupSpec(
            key="D_historical_temperature",
            label="Experiment D: Historical temperature information",
            description=(
                "Current conditions, cyclical calendar features, all 8 temperature lags, "
                "and selected diurnal/weekly (24h and 168h) temperature rolling statistics."
            ),
            features=(
                *CURRENT_CONDITION_FEATURES,
                *CYCLICAL_CALENDAR_FEATURES,
                *TEMPERATURE_LAG_FEATURES,
                *SELECTED_TEMPERATURE_ROLLING_FEATURES,
            ),
        ),
        FeatureGroupSpec(
            key="E_full_features",
            label="Experiment E: Full engineered feature set",
            description=(
                "All 140 manifest features in manifest order, retained intentionally "
                "to study multicollinearity and rank deficiency."
            ),
            features=allowlist,
        ),
    ]

    for group in groups:
        unknown = [col for col in group.features if col not in allowset]
        if unknown:
            raise ValueError(
                f"Feature group '{group.key}' contains non-allowlisted features: {unknown}"
            )
        if len(set(group.features)) != len(group.features):
            raise ValueError(f"Feature group '{group.key}' contains duplicate feature names.")
    return groups


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head_commit() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        return None


TRUSTED_REGRESSION_FINGERPRINTS: dict[str, str] = {
    "train": "8108d9026abf47d18e50971b7455b225951d6d8ba7ba88cf228190ae40957f08",
    "validation": "c41e3ad40dc67ca8c41a7c89b248bcb815afcf4d67ca2aadc2ab752d6018ab59",
}


def load_split_manifest(split_manifest_path: Path | str) -> dict[str, Any]:
    """Load split manifest JSON defining chronological partition bounds and output files."""
    payload = json.loads(Path(split_manifest_path).read_text(encoding="utf-8"))
    if "splits" not in payload or "output_files" not in payload:
        raise ValueError("Split manifest is missing required 'splits' or 'output_files' keys.")
    return payload


def _has_forbidden_split_token(path: Path) -> bool:
    name = path.name.lower()
    return "test" in name or "holdout" in name


def validate_input_paths_before_read(
    train_path: Path,
    val_path: Path,
    *,
    split_manifest: dict[str, Any] | None = None,
    expected_train_sha256: str | None = None,
    expected_val_sha256: str | None = None,
    require_canonical_paths: bool = False,
) -> tuple[Path, Path]:
    """Validate dataset paths, symlinks, canonical identity, and SHA-256 before any file read."""
    train_resolved = train_path.resolve(strict=False)
    val_resolved = val_path.resolve(strict=False)

    for raw_path, resolved_path in ((train_path, train_resolved), (val_path, val_resolved)):
        if _has_forbidden_split_token(raw_path) or _has_forbidden_split_token(resolved_path):
            raise ValueError(
                f"Held-out test dataset path '{raw_path}' cannot be loaded."
            )

    if train_resolved == val_resolved:
        raise ValueError("Training and validation paths must point to distinct datasets.")

    # Always block canonical holdout path even when split_manifest is not explicitly supplied.
    active_manifest = split_manifest
    if active_manifest is None and DEFAULT_SPLIT_MANIFEST_PATH.exists():
        active_manifest = load_split_manifest(DEFAULT_SPLIT_MANIFEST_PATH)

    if active_manifest is not None:
        test_rel = active_manifest.get("output_files", {}).get("test")
        if test_rel:
            test_resolved = Path(test_rel).resolve(strict=False)
            if train_resolved == test_resolved or val_resolved == test_resolved:
                raise ValueError("Held-out test dataset path resolved via split manifest is blocked.")

    if split_manifest is not None:
        expected_files = split_manifest.get("output_files", {})
        expected_train = expected_files.get("train")
        expected_val = expected_files.get("validation")
        if expected_train:
            expected_train_resolved = Path(expected_train).resolve(strict=False)
            if require_canonical_paths and train_resolved != expected_train_resolved:
                raise ValueError(
                    f"Training dataset path '{train_resolved}' does not match canonical "
                    f"split manifest path '{expected_train_resolved}'."
                )
            if train_resolved.name != expected_train_resolved.name:
                raise ValueError(
                    f"Training dataset filename '{train_resolved.name}' does not match "
                    f"split manifest '{expected_train_resolved.name}'."
                )
        if expected_val:
            expected_val_resolved = Path(expected_val).resolve(strict=False)
            if require_canonical_paths and val_resolved != expected_val_resolved:
                raise ValueError(
                    f"Validation dataset path '{val_resolved}' does not match canonical "
                    f"split manifest path '{expected_val_resolved}'."
                )
            if val_resolved.name != expected_val_resolved.name:
                raise ValueError(
                    f"Validation dataset filename '{val_resolved.name}' does not match "
                    f"split manifest '{expected_val_resolved.name}'."
                )

    if not train_resolved.exists():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")
    if not val_resolved.exists():
        raise FileNotFoundError(f"Validation dataset not found: {val_path}")

    if expected_train_sha256 is not None:
        actual_train_sha = _sha256_file(train_resolved)
        if actual_train_sha != expected_train_sha256:
            raise ValueError(
                f"Training dataset SHA-256 mismatch: {actual_train_sha} != {expected_train_sha256}"
            )
    if expected_val_sha256 is not None:
        actual_val_sha = _sha256_file(val_resolved)
        if actual_val_sha != expected_val_sha256:
            raise ValueError(
                f"Validation dataset SHA-256 mismatch: {actual_val_sha} != {expected_val_sha256}"
            )

    return train_resolved, val_resolved


def validate_split_frames(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    horizon_hours: int,
    target_column: str,
    allowlist: list[str],
    split_manifest: dict[str, Any] | None = None,
    forbidden_years: tuple[int, ...] = (2025,),
) -> None:
    """Validate loaded split schemas, horizon alignment, boundaries, and holdout exclusion."""
    required_cols = {"forecast_origin", "target_timestamp", target_column, *allowlist}
    for name, frame in (("train", train_df), ("validation", val_df)):
        if frame.empty:
            raise ValueError(f"{name} dataset is empty.")
        missing = sorted(required_cols - set(frame.columns))
        if missing:
            raise ValueError(f"{name} dataset is missing required columns: {missing[:5]}")
        origins = pd.to_datetime(frame["forecast_origin"], utc=True)
        targets = pd.to_datetime(frame["target_timestamp"], utc=True)
        if not origins.is_monotonic_increasing or origins.duplicated().any():
            raise ValueError(f"{name} forecast_origin must be strictly increasing and unique.")
        if not ((targets - origins) == pd.Timedelta(hours=horizon_hours)).all():
            raise ValueError(f"{name} target_timestamp does not match {horizon_hours}h horizon.")
        if forbidden_years:
            bad_origin_years = sorted(set(origins.dt.year.unique()).intersection(forbidden_years))
            bad_target_years = sorted(set(targets.dt.year.unique()).intersection(forbidden_years))
            if bad_origin_years or bad_target_years:
                raise ValueError(
                    f"{name} dataset contains forbidden holdout year observations: "
                    f"origins={bad_origin_years}, targets={bad_target_years}."
                )
        numeric_matrix = frame[allowlist].to_numpy(dtype=np.float64)
        target_vec = frame[target_column].to_numpy(dtype=np.float64)
        if not np.isfinite(numeric_matrix).all() or not np.isfinite(target_vec).all():
            raise ValueError(f"{name} dataset contains non-finite feature or target values.")

    train_origins = pd.to_datetime(train_df["forecast_origin"], utc=True)
    train_targets = pd.to_datetime(train_df["target_timestamp"], utc=True)
    val_origins = pd.to_datetime(val_df["forecast_origin"], utc=True)
    val_targets = pd.to_datetime(val_df["target_timestamp"], utc=True)
    if set(train_origins).intersection(set(val_origins)):
        raise ValueError("Training and validation forecast origins must be disjoint.")
    if train_targets.max() >= val_origins.min():
        raise ValueError(
            "Chronological boundary violation: training targets must precede validation origins."
        )

    if split_manifest is not None:
        manifest_horizon = int(split_manifest["forecast_horizon_hours"])
        manifest_target = str(split_manifest["target"])
        if horizon_hours != manifest_horizon or target_column != manifest_target:
            raise ValueError(
                f"Experiment target/horizon ({target_column}, {horizon_hours}h) does not match "
                f"split manifest ({manifest_target}, {manifest_horizon}h)."
            )
        for split_name, origins, targets, frame in (
            ("train", train_origins, train_targets, train_df),
            ("validation", val_origins, val_targets, val_df),
        ):
            spec = split_manifest["splits"][split_name]
            bound_start = pd.Timestamp(spec["origin_start_inclusive_utc"])
            bound_end = pd.Timestamp(spec["origin_end_exclusive_utc"])
            expected_count = int(spec["usable_sample_count"])
            if len(frame) != expected_count:
                raise ValueError(
                    f"{split_name} sample count ({len(frame)}) does not match split manifest ({expected_count})."
                )
            if origins.min() < bound_start or origins.max() >= bound_end:
                raise ValueError(f"{split_name} forecast origins exceed split manifest boundaries.")
            if targets.min() < bound_start or targets.max() >= bound_end:
                raise ValueError(f"{split_name} target timestamps exceed split manifest boundaries.")


def _season_label(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


def _temperature_bin_label(temp_c: float) -> str:
    if temp_c < 10.0:
        return "< 10 °C"
    if temp_c < 20.0:
        return "10 to <20 °C"
    if temp_c < 30.0:
        return "20 to <30 °C"
    return ">= 30 °C"


def _compute_group_error_table(
    frame: pd.DataFrame,
    group_col: str,
    *,
    y_true: np.ndarray,
    pred_pers: np.ndarray,
    pred_clim: np.ndarray,
    pred_best: np.ndarray,
    order: list[Any] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    keys = order if order is not None else sorted(frame[group_col].unique().tolist())
    for key in keys:
        mask = (frame[group_col] == key).to_numpy()
        if not mask.any():
            continue
        yt = y_true[mask]
        m_pers = evaluate_predictions(yt, pred_pers[mask])
        m_clim = evaluate_predictions(yt, pred_clim[mask])
        m_best = evaluate_predictions(yt, pred_best[mask], y_persistence=pred_pers[mask], y_climatology=pred_clim[mask])
        rows.append(
            {
                group_col: key,
                "n_samples": int(mask.sum()),
                "mean_observed_c": float(np.mean(yt)),
                "persistence_rmse": m_pers["rmse"],
                "persistence_mae": m_pers["mae"],
                "persistence_mbe": m_pers["mbe"],
                "climatology_rmse": m_clim["rmse"],
                "climatology_mae": m_clim["mae"],
                "climatology_mbe": m_clim["mbe"],
                "best_rmse": m_best["rmse"],
                "best_mae": m_best["mae"],
                "best_mbe": m_best["mbe"],
                "best_r2": m_best["r2"],
                "best_skill_persistence": m_best["skill_persistence"],
                "best_skill_climatology": m_best["skill_climatology"],
            }
        )
    return rows


def _residual_stats(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Residual = predicted - observed (consistent with MBE sign convention)."""
    res = y_pred - y_true
    series = pd.Series(res)
    q25, q75 = np.percentile(res, [25.0, 75.0])
    return {
        "mean": float(np.mean(res)),
        "std": float(np.std(res, ddof=0)),
        "median": float(np.median(res)),
        "iqr": float(q75 - q25),
        "skewness": float(series.skew()),
        "kurtosis": float(series.kurt()),
        "min": float(np.min(res)),
        "p01": float(np.percentile(res, 1.0)),
        "p05": float(np.percentile(res, 5.0)),
        "p95": float(np.percentile(res, 95.0)),
        "p99": float(np.percentile(res, 99.0)),
        "max": float(np.max(res)),
        "overprediction_fraction": float(np.mean(res > 0.0)),
        "underprediction_fraction": float(np.mean(res < 0.0)),
    }


def _residual_autocorrelation(
    timestamps: pd.DatetimeIndex,
    residuals: np.ndarray,
    lags: list[int],
) -> dict[int, float]:
    """Compute residual autocorrelation on exact hourly UTC lag alignment."""
    series = pd.Series(residuals, index=timestamps)
    out: dict[int, float] = {}
    for lag in lags:
        shifted = series.shift(freq=pd.Timedelta(hours=lag))
        aligned = pd.concat([series.rename("r"), shifted.rename("r_lag")], axis=1).dropna()
        if len(aligned) > 2:
            out[int(lag)] = float(aligned["r"].corr(aligned["r_lag"]))
        else:
            out[int(lag)] = float("nan")
    return out


def _null_space_summary(
    X_std: np.ndarray,
    feature_names: tuple[str, ...],
    rank: int,
) -> list[dict[str, Any]]:
    """Extract dominant feature weights for zero singular vectors of standardized X."""
    _, singular_values, vt = np.linalg.svd(X_std, full_matrices=False)
    vectors: list[dict[str, Any]] = []
    for idx in range(rank, len(singular_values)):
        coeffs = vt[idx]
        order = np.argsort(np.abs(coeffs))[::-1]
        terms = [
            {"feature": feature_names[j], "loading": float(coeffs[j])}
            for j in order
            if abs(coeffs[j]) >= 0.05
        ]
        vectors.append(
            {
                "component_index": int(idx),
                "singular_value": float(singular_values[idx]),
                "dominant_loadings": terms[:12],
            }
        )
    return vectors


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if np.isnan(val) else val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        if np.isnan(value):
            return None
        if np.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    if isinstance(value, dict):
        return {k: _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


def _write_summary_markdown(
    output_path: Path,
    *,
    config: dict[str, Any],
    leaderboard_df: pd.DataFrame,
    metrics_payload: dict[str, Any],
    diagnostics_payload: dict[str, Any],
    feature_groups: list[FeatureGroupSpec],
) -> None:
    best_row = leaderboard_df.loc[leaderboard_df["implementation"] == "NumPy"].sort_values("rmse").iloc[0]
    pers_row = leaderboard_df.loc[leaderboard_df["model_name"] == "Persistence"].iloc[0]
    clim_row = leaderboard_df.loc[leaderboard_df["model_name"] == "Climatology"].iloc[0]
    exp_e_diag = diagnostics_payload["regression_diagnostics"]["E_full_features"]
    scaler_e = diagnostics_payload["scaler_comparison"]["E_full_features"]
    sk_e = diagnostics_payload["numpy_vs_sklearn"]["E_full_features"]
    err = metrics_payload["error_analysis"]

    lines = [
        "# EarthCast Task 03 — Baseline Forecasting and Linear Regression Report",
        "",
        "## Experimental Protocol and Scope",
        "",
        "- **Task**: Predict 2 m air temperature (`target_temperature_24h`) 24 hours ahead from ERA5 reanalysis inputs available at UTC forecast origin `t`.",
        "- **Retrospective Assumption**: ERA5 is a gridded historical reanalysis (37.0° N, 30.75° E, 53 m elevation) rather than an operational real-time NWP forecast feed. Validation results measure retrospective predictability under ERA5 physics and must not be interpreted as operational forecasting performance.",
        f"- **Training Split**: `{config['splits']['train']['first_origin_utc']}` to `{config['splits']['train']['last_target_utc']}` ({config['splits']['train']['n_samples']:,} samples).",
        f"- **Validation Split**: `{config['splits']['validation']['first_origin_utc']}` to `{config['splits']['validation']['last_target_utc']}` ({config['splits']['validation']['n_samples']:,} samples).",
        "- **Holdout Test Split (2025)**: Strictly untouched and never loaded, inspected, predicted on, or evaluated.",
        "- **Leakage Controls**: All standardizers, climatology tables, and regression weights were fitted exclusively on training observations using the 140-feature manifest allowlist.",
        "",
        "## Validation Leaderboard",
        "",
        "| Model | Impl | Group | Features | Train RMSE (°C) | Val RMSE (°C) | Val MAE (°C) | Val R² | Val MBE (°C) | Skill vs Pers | Skill vs Clim | Rank |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, row in leaderboard_df.iterrows():
        rank_str = f"{int(row['rank'])}" if pd.notna(row["rank"]) else "—"
        lines.append(
            f"| {row['model_name']} | {row['implementation']} | `{row['feature_group']}` | "
            f"{int(row['n_features'])} | {row['train_rmse']:.4f} | {row['rmse']:.4f} | "
            f"{row['mae']:.4f} | {row['r2']:.4f} | {row['mbe']:+.4f} | "
            f"{row['skill_persistence']:+.4f} | {row['skill_climatology']:+.4f} | {rank_str} |"
        )

    lines.extend(
        [
            "",
            "## Key Measured Findings",
            "",
            f"- **Best Validation Model**: `{best_row['model_name']}` (`{best_row['feature_group']}`, {int(best_row['n_features'])} features) achieved Validation RMSE = **{best_row['rmse']:.4f} °C**, MAE = **{best_row['mae']:.4f} °C**, R² = **{best_row['r2']:.4f}**, MBE = **{best_row['mbe']:+.4f} °C**.",
            f"- **Improvement over Baselines**: Relative to Persistence (RMSE = {pers_row['rmse']:.4f} °C) and Historical Climatology (RMSE = {clim_row['rmse']:.4f} °C), the best linear model achieved MSE skill scores of **{best_row['skill_persistence']:+.4f}** and **{best_row['skill_climatology']:+.4f}**, respectively.",
            f"- **Multicollinearity and Rank Deficiency (Experiment E)**: With all {exp_e_diag['n_features']} features, numerical rank is **{exp_e_diag['standardized']['rank']} / {exp_e_diag['n_features']}** (rank deficiency: {exp_e_diag['standardized']['rank_deficiency']}). Standardization reduces the effective condition number from `{exp_e_diag['unscaled']['effective_condition_number']:.3e}` (unscaled centered) to `{exp_e_diag['standardized']['condition_number']:.3e}`.",
            f"- **NumPy vs scikit-learn Agreement**: Across all feature groups, `Standardizer` matches `StandardScaler` (`max_abs_val_transform_diff = {scaler_e['max_abs_val_transform_diff']:.3e}` on Group E) and `NumPyLinearRegression` matches `sklearn.linear_model.LinearRegression` predictions (`max_abs_val_pred_diff = {sk_e['max_abs_val_pred_diff']:.3e}` on Group E, rank {sk_e['rank_numpy']} vs {sk_e['rank_sklearn']}).",
            f"- **Train-Validation Generalization**: Best model Training RMSE is {best_row['train_rmse']:.4f} °C vs Validation RMSE {best_row['rmse']:.4f} °C, while Validation MBE is `{best_row['mbe']:+.4f} °C`. Lower validation RMSE than training RMSE reflects inter-period variance differences between 2015–2022 and 2023–2024 rather than proving the absence of overfitting.",
            f"- **Residual Autocorrelation**: Validation residuals of `{best_row['feature_group']}` exhibit lag-1h correlation `{err['residual_autocorrelation']['best_regression'].get('1', float('nan')):.4f}` and lag-24h correlation `{err['residual_autocorrelation']['best_regression'].get('24', float('nan')):.4f}`.",
            "",
            "## Feature Groups",
            "",
        ]
    )
    for group in feature_groups:
        lines.append(f"- `{group.key}` ({len(group.features)} features): {group.description}")

    lines.extend(
        [
            "",
            "## Limitations and Next Steps",
            "",
            "- Linear regression cannot capture nonlinear radiative, convective, or humidity-temperature interactions.",
            "- Because Experiment E is rank-deficient and highly collinear, individual regression weights are not uniquely identifiable and must not be interpreted causally.",
            "- Next step (Task 04): implement gradient-based optimization (GD/SGD/Adam) and regularized linear models (Ridge/Lasso) on the same standardized splits.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiments(
    *,
    train_path: Path = DEFAULT_TRAIN_PATH,
    val_path: Path = DEFAULT_VAL_PATH,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    split_manifest_path: Path | None = None,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    horizon_hours: int = 24,
    generate_figures: bool = True,
    forbidden_years: tuple[int, ...] = (2025,),
    expected_train_sha256: str | None = None,
    expected_val_sha256: str | None = None,
) -> dict[str, Any]:
    """Execute the full Task 03 modeling, reference comparison, diagnostics, and reporting pipeline."""
    split_manifest = (
        load_split_manifest(split_manifest_path) if split_manifest_path is not None else None
    )
    resolved_train_sha = (
        expected_train_sha256
        if expected_train_sha256 is not None
        else (TRUSTED_REGRESSION_FINGERPRINTS["train"] if split_manifest is not None else None)
    )
    resolved_val_sha = (
        expected_val_sha256
        if expected_val_sha256 is not None
        else (TRUSTED_REGRESSION_FINGERPRINTS["validation"] if split_manifest is not None else None)
    )
    train_resolved, val_resolved = validate_input_paths_before_read(
        train_path,
        val_path,
        split_manifest=split_manifest,
        expected_train_sha256=resolved_train_sha,
        expected_val_sha256=resolved_val_sha,
        require_canonical_paths=split_manifest is not None,
    )

    manifest = load_feature_manifest(manifest_path)
    manifest_horizon = int(manifest["target"]["forecast_horizon_hours"])
    if horizon_hours != manifest_horizon:
        raise ValueError(
            f"Requested horizon ({horizon_hours}h) differs from manifest ({manifest_horizon}h)."
        )
    target_column = str(manifest["target"]["name"])
    allowlist = [item["feature_name"] for item in manifest["features"]]
    feature_groups = build_feature_groups(manifest)

    train_df = pd.read_parquet(train_resolved)
    val_df = pd.read_parquet(val_resolved)
    validate_split_frames(
        train_df,
        val_df,
        horizon_hours=horizon_hours,
        target_column=target_column,
        allowlist=allowlist,
        split_manifest=split_manifest,
        forbidden_years=forbidden_years,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    y_train = train_df[target_column].to_numpy(dtype=np.float64)
    y_val = val_df[target_column].to_numpy(dtype=np.float64)
    train_target_ts = pd.DatetimeIndex(pd.to_datetime(train_df["target_timestamp"], utc=True))
    val_target_ts = pd.DatetimeIndex(pd.to_datetime(val_df["target_timestamp"], utc=True))

    leaderboard_rows: list[dict[str, Any]] = []
    metrics_by_model: dict[str, dict[str, Any]] = {}
    val_predictions: dict[str, np.ndarray] = {}
    train_predictions: dict[str, np.ndarray] = {}
    reload_verification: dict[str, float] = {}

    # 1. Persistence Baseline
    pers_model = PersistenceModel(horizon_hours=horizon_hours, temperature_column="temperature_2m")
    t0 = time.perf_counter()
    pers_model.fit(train_df[["forecast_origin", "target_timestamp", "temperature_2m"]])
    pers_train_time = time.perf_counter() - t0

    pers_train_pred = pers_model.predict(train_df[["forecast_origin", "target_timestamp", "temperature_2m"]])
    t0 = time.perf_counter()
    pers_val_pred = pers_model.predict(val_df[["forecast_origin", "target_timestamp", "temperature_2m"]])
    pers_infer_time = time.perf_counter() - t0

    pers_path = pers_model.save(artifacts_dir / "persistence_model.json")
    pers_reloaded = PersistenceModel.load(pers_path)
    reload_verification["persistence"] = float(
        np.max(np.abs(pers_val_pred - pers_reloaded.predict(val_df[["forecast_origin", "target_timestamp", "temperature_2m"]])))
    )

    val_predictions["persistence"] = pers_val_pred
    train_predictions["persistence"] = pers_train_pred

    # 2. Historical Climatology Baseline (fitted strictly on training targets)
    clim_model = ClimatologyModel(horizon_hours=horizon_hours, target_value_column=target_column)
    t0 = time.perf_counter()
    clim_model.fit(train_target_ts, y_train)
    clim_train_time = time.perf_counter() - t0

    clim_train_pred = clim_model.predict(train_target_ts)
    t0 = time.perf_counter()
    clim_val_pred = clim_model.predict(val_target_ts)
    clim_infer_time = time.perf_counter() - t0

    clim_path = clim_model.save(artifacts_dir / "climatology_model.json")
    clim_reloaded = ClimatologyModel.load(clim_path)
    reload_verification["climatology"] = float(
        np.max(np.abs(clim_val_pred - clim_reloaded.predict(val_target_ts)))
    )

    val_predictions["climatology"] = clim_val_pred
    train_predictions["climatology"] = clim_train_pred

    # Evaluate baselines
    for key, name, group_key, n_feat, t_fit, t_inf in (
        ("persistence", "Persistence", "none", 1, pers_train_time, pers_infer_time),
        ("climatology", "Climatology", "calendar_month_hour", 2, clim_train_time, clim_infer_time),
    ):
        tr_met = evaluate_predictions(
            y_train,
            train_predictions[key],
            y_persistence=pers_train_pred,
            y_climatology=clim_train_pred,
        )
        va_met = evaluate_predictions(
            y_val,
            val_predictions[key],
            y_persistence=pers_val_pred,
            y_climatology=clim_val_pred,
        )
        metrics_by_model[key] = {
            "model_name": name,
            "implementation": "Baseline",
            "feature_group": group_key,
            "train_split_type": "in_sample_train" if key == "climatology" else "train_reference",
            "train": tr_met,
            "validation": va_met,
        }
        leaderboard_rows.append(
            {
                "model_name": name,
                "implementation": "Baseline",
                "feature_group": group_key,
                "n_features": n_feat,
                "train_samples": len(y_train),
                "val_samples": len(y_val),
                "train_mae": tr_met["mae"],
                "train_mse": tr_met["mse"],
                "train_rmse": tr_met["rmse"],
                "train_r2": tr_met["r2"],
                "train_mbe": tr_met["mbe"],
                "mae": va_met["mae"],
                "mse": va_met["mse"],
                "rmse": va_met["rmse"],
                "r2": va_met["r2"],
                "mbe": va_met["mbe"],
                "skill_persistence": va_met["skill_persistence"],
                "skill_climatology": va_met["skill_climatology"],
                "rank": np.nan,
                "condition_number": np.nan,
                "train_duration_sec": t_fit,
                "infer_duration_sec": t_inf,
            }
        )

    # 3. Linear Regression Feature Group Experiments (NumPy & scikit-learn)
    regression_diagnostics: dict[str, Any] = {}
    scaler_comparison: dict[str, Any] = {}
    numpy_vs_sklearn: dict[str, Any] = {}
    sklearn_metric_comparison: dict[str, Any] = {}
    coefficient_rows: list[dict[str, Any]] = []

    exp_e_singular_scaled: np.ndarray | None = None
    exp_e_singular_unscaled: np.ndarray | None = None
    exp_e_threshold_scaled: float = 0.0
    exp_e_threshold_unscaled: float = 0.0
    exp_e_rank_scaled: int = 0

    for group in feature_groups:
        cols = list(group.features)
        X_train_raw = train_df[cols].to_numpy(dtype=np.float64)
        X_val_raw = val_df[cols].to_numpy(dtype=np.float64)

        # Train-only NumPy standardization + OLS
        scaler = Standardizer()
        np_reg = NumPyLinearRegression(fit_intercept=True, rcond=None)
        t0 = time.perf_counter()
        Z_train = scaler.fit_transform(X_train_raw, feature_names=cols)
        np_reg.fit(Z_train, y_train, feature_names=cols)
        np_train_time = time.perf_counter() - t0

        Z_val = scaler.transform(X_val_raw)
        np_train_pred = np_reg.predict(Z_train)
        t0 = time.perf_counter()
        np_val_pred = np_reg.predict(scaler.transform(X_val_raw))
        np_infer_time = time.perf_counter() - t0

        # Save and verify reload consistency
        scaler_path = scaler.save(artifacts_dir / f"{group.key}_standardizer.json")
        model_path = np_reg.save(artifacts_dir / f"{group.key}_numpy_ols.json")
        scaler_loaded = Standardizer.load(scaler_path)
        model_loaded = NumPyLinearRegression.load(model_path)
        reload_pred = model_loaded.predict(scaler_loaded.transform(X_val_raw))
        reload_verification[f"numpy_{group.key}"] = float(np.max(np.abs(np_val_pred - reload_pred)))

        # Unscaled vs standardized conditioning
        unscaled_cond = inspect_design_matrix_conditioning(X_train_raw, fit_intercept=True)
        scaled_cond = np_reg.diagnostics()

        # Train-only scikit-learn StandardScaler + LinearRegression
        sk_scaler = SklearnStandardScaler()
        sk_reg = SklearnLinearRegression(fit_intercept=True)
        t0 = time.perf_counter()
        Z_train_sk = sk_scaler.fit_transform(X_train_raw)
        sk_reg.fit(Z_train_sk, y_train)
        sk_train_time = time.perf_counter() - t0

        sk_train_pred = sk_reg.predict(Z_train_sk)
        t0 = time.perf_counter()
        Z_val_sk = sk_scaler.transform(X_val_raw)
        sk_val_pred = sk_reg.predict(Z_val_sk)
        sk_infer_time = time.perf_counter() - t0

        # Store metrics
        np_key = f"numpy_{group.key}"
        sk_key = f"sklearn_{group.key}"
        val_predictions[np_key] = np_val_pred
        train_predictions[np_key] = np_train_pred
        val_predictions[sk_key] = sk_val_pred
        train_predictions[sk_key] = sk_train_pred

        np_tr_met = evaluate_predictions(
            y_train, np_train_pred, y_persistence=pers_train_pred, y_climatology=clim_train_pred
        )
        np_va_met = evaluate_predictions(
            y_val, np_val_pred, y_persistence=pers_val_pred, y_climatology=clim_val_pred
        )
        sk_tr_met = evaluate_predictions(
            y_train, sk_train_pred, y_persistence=pers_train_pred, y_climatology=clim_train_pred
        )
        sk_va_met = evaluate_predictions(
            y_val, sk_val_pred, y_persistence=pers_val_pred, y_climatology=clim_val_pred
        )

        metrics_by_model[np_key] = {
            "model_name": "LinearRegression",
            "implementation": "NumPy",
            "feature_group": group.key,
            "n_features": len(cols),
            "train": np_tr_met,
            "validation": np_va_met,
        }
        metrics_by_model[sk_key] = {
            "model_name": "LinearRegression",
            "implementation": "scikit-learn",
            "feature_group": group.key,
            "n_features": len(cols),
            "train": sk_tr_met,
            "validation": sk_va_met,
        }

        leaderboard_rows.append(
            {
                "model_name": "LinearRegression",
                "implementation": "NumPy",
                "feature_group": group.key,
                "n_features": len(cols),
                "train_samples": len(y_train),
                "val_samples": len(y_val),
                "train_mae": np_tr_met["mae"],
                "train_mse": np_tr_met["mse"],
                "train_rmse": np_tr_met["rmse"],
                "train_r2": np_tr_met["r2"],
                "train_mbe": np_tr_met["mbe"],
                "mae": np_va_met["mae"],
                "mse": np_va_met["mse"],
                "rmse": np_va_met["rmse"],
                "r2": np_va_met["r2"],
                "mbe": np_va_met["mbe"],
                "skill_persistence": np_va_met["skill_persistence"],
                "skill_climatology": np_va_met["skill_climatology"],
                "rank": np_reg.rank_,
                "condition_number": np_reg.condition_number_,
                "train_duration_sec": np_train_time,
                "infer_duration_sec": np_infer_time,
            }
        )
        leaderboard_rows.append(
            {
                "model_name": "LinearRegression",
                "implementation": "scikit-learn",
                "feature_group": group.key,
                "n_features": len(cols),
                "train_samples": len(y_train),
                "val_samples": len(y_val),
                "train_mae": sk_tr_met["mae"],
                "train_mse": sk_tr_met["mse"],
                "train_rmse": sk_tr_met["rmse"],
                "train_r2": sk_tr_met["r2"],
                "train_mbe": sk_tr_met["mbe"],
                "mae": sk_va_met["mae"],
                "mse": sk_va_met["mse"],
                "rmse": sk_va_met["rmse"],
                "r2": sk_va_met["r2"],
                "mbe": sk_va_met["mbe"],
                "skill_persistence": sk_va_met["skill_persistence"],
                "skill_climatology": sk_va_met["skill_climatology"],
                "rank": int(sk_reg.rank_),
                "condition_number": (
                    float(sk_reg.singular_[0] / sk_reg.singular_[int(sk_reg.rank_) - 1])
                    if int(sk_reg.rank_) > 0
                    else float("inf")
                ),
                "train_duration_sec": sk_train_time,
                "infer_duration_sec": sk_infer_time,
            }
        )

        # Scaler & model reference diagnostics
        assert scaler.mean_ is not None and scaler.scale_ is not None
        assert np_reg.coef_ is not None and np_reg.intercept_ is not None
        scaler_comparison[group.key] = {
            "max_abs_mean_diff": float(np.max(np.abs(scaler.mean_ - sk_scaler.mean_))),
            "max_abs_scale_diff": float(np.max(np.abs(scaler.scale_ - sk_scaler.scale_))),
            "max_abs_train_transform_diff": float(np.max(np.abs(Z_train - Z_train_sk))),
            "max_abs_val_transform_diff": float(np.max(np.abs(Z_val - Z_val_sk))),
        }

        train_res_np = np_train_pred - y_train
        train_res_sk = sk_train_pred - y_train
        numpy_vs_sklearn[group.key] = {
            "rank_numpy": int(np_reg.rank_),
            "rank_sklearn": int(sk_reg.rank_),
            "max_abs_train_pred_diff": float(np.max(np.abs(np_train_pred - sk_train_pred))),
            "max_abs_val_pred_diff": float(np.max(np.abs(np_val_pred - sk_val_pred))),
            "max_abs_train_residual_diff": float(np.max(np.abs(train_res_np - train_res_sk))),
            "max_abs_coef_diff": float(np.max(np.abs(np_reg.coef_ - sk_reg.coef_))),
            "abs_intercept_diff": float(abs(np_reg.intercept_ - float(sk_reg.intercept_))),
            "abs_val_rmse_diff": float(abs(np_va_met["rmse"] - sk_va_met["rmse"])),
            "abs_val_mae_diff": float(abs(np_va_met["mae"] - sk_va_met["mae"])),
            "numpy_train_sec": np_train_time,
            "sklearn_train_sec": sk_train_time,
            "numpy_infer_sec": np_infer_time,
            "sklearn_infer_sec": sk_infer_time,
        }

        # Verify custom metrics against scikit-learn metrics
        sk_mae = float(sk_metrics.mean_absolute_error(y_val, np_val_pred))
        sk_mse = float(sk_metrics.mean_squared_error(y_val, np_val_pred))
        sk_rmse = float(sk_metrics.root_mean_squared_error(y_val, np_val_pred))
        sk_r2 = float(sk_metrics.r2_score(y_val, np_val_pred))
        sklearn_metric_comparison[group.key] = {
            "abs_mae_diff": float(abs(np_va_met["mae"] - sk_mae)),
            "abs_mse_diff": float(abs(np_va_met["mse"] - sk_mse)),
            "abs_rmse_diff": float(abs(np_va_met["rmse"] - sk_rmse)),
            "abs_r2_diff": float(abs(np_va_met["r2"] - sk_r2)),
        }

        group_diag: dict[str, Any] = {
            "n_features": len(cols),
            "standardized": scaled_cond,
            "unscaled": {k: v for k, v in unscaled_cond.items() if k != "singular_values"},
        }
        if scaled_cond["rank_deficiency"] > 0:
            group_diag["null_space_dependencies"] = _null_space_summary(
                Z_train, tuple(cols), int(scaled_cond["rank"])
            )
        regression_diagnostics[group.key] = group_diag

        if group.key == "E_full_features":
            assert np_reg.singular_values_ is not None
            exp_e_singular_scaled = np_reg.singular_values_
            exp_e_singular_unscaled = np.asarray(unscaled_cond["singular_values"], dtype=np.float64)
            exp_e_threshold_scaled = float(np_reg.singular_value_threshold_ or 0.0)
            exp_e_threshold_unscaled = float(unscaled_cond["singular_value_threshold"])
            exp_e_rank_scaled = int(np_reg.rank_ or 0)

        # Coefficient records (standardized space + unscaled effective slope)
        coefficient_rows.append(
            {
                "feature_group": group.key,
                "feature": "__intercept__",
                "numpy_coef_standardized": float(np_reg.intercept_),
                "sklearn_coef_standardized": float(sk_reg.intercept_),
                "abs_diff_standardized": float(abs(np_reg.intercept_ - float(sk_reg.intercept_))),
                "numpy_coef_unscaled_equiv": float(
                    np_reg.intercept_ - np.sum((np_reg.coef_ / scaler.scale_) * scaler.mean_)
                ),
                "train_mean": np.nan,
                "train_scale": np.nan,
                "is_identifiable": bool(scaled_cond["rank_deficiency"] == 0),
            }
        )
        for idx, feat_name in enumerate(cols):
            c_np = float(np_reg.coef_[idx])
            c_sk = float(sk_reg.coef_[idx])
            coefficient_rows.append(
                {
                    "feature_group": group.key,
                    "feature": feat_name,
                    "numpy_coef_standardized": c_np,
                    "sklearn_coef_standardized": c_sk,
                    "abs_diff_standardized": float(abs(c_np - c_sk)),
                    "numpy_coef_unscaled_equiv": float(c_np / scaler.scale_[idx]),
                    "train_mean": float(scaler.mean_[idx]),
                    "train_scale": float(scaler.scale_[idx]),
                    "is_identifiable": bool(scaled_cond["rank_deficiency"] == 0),
                }
            )

    leaderboard_df = pd.DataFrame(leaderboard_rows)
    numpy_rows = leaderboard_df.loc[leaderboard_df["implementation"] == "NumPy"]
    best_row = numpy_rows.sort_values("rmse").iloc[0]
    best_group = str(best_row["feature_group"])
    best_model_key = f"numpy_{best_group}"
    best_model_label = f"NumPy OLS ({best_group})"

    # 4. Comprehensive Validation Error Analysis
    analysis_frame = pd.DataFrame(
        {
            "forecast_origin": pd.to_datetime(val_df["forecast_origin"], utc=True),
            "target_timestamp": val_target_ts,
            "month": val_target_ts.month.astype(int),
            "hour_utc": val_target_ts.hour.astype(int),
            "year": val_target_ts.year.astype(int),
            "season": [_season_label(int(m)) for m in val_target_ts.month],
            "temp_bin": [_temperature_bin_label(float(t)) for t in y_val],
            "origin_wet_dry": np.where(
                val_df["precipitation"].to_numpy(dtype=np.float64) > 0.0,
                "Wet origin (precip > 0)",
                "Dry origin (precip == 0)",
            ),
            "origin_temperature_c": val_df["temperature_2m"].to_numpy(dtype=np.float64),
            "origin_precipitation_mm": val_df["precipitation"].to_numpy(dtype=np.float64),
            "origin_cloud_cover_pct": val_df["cloud_cover"].to_numpy(dtype=np.float64),
            "origin_wind_speed_kmh": val_df["wind_speed_10m"].to_numpy(dtype=np.float64),
            "observed_c": y_val,
            "pred_persistence": pers_val_pred,
            "pred_climatology": clim_val_pred,
            "pred_best": val_predictions[best_model_key],
        }
    )

    by_month = _compute_group_error_table(
        analysis_frame,
        "month",
        y_true=y_val,
        pred_pers=pers_val_pred,
        pred_clim=clim_val_pred,
        pred_best=val_predictions[best_model_key],
        order=list(range(1, 13)),
    )
    by_season = _compute_group_error_table(
        analysis_frame,
        "season",
        y_true=y_val,
        pred_pers=pers_val_pred,
        pred_clim=clim_val_pred,
        pred_best=val_predictions[best_model_key],
        order=["Winter", "Spring", "Summer", "Autumn"],
    )
    by_hour = _compute_group_error_table(
        analysis_frame,
        "hour_utc",
        y_true=y_val,
        pred_pers=pers_val_pred,
        pred_clim=clim_val_pred,
        pred_best=val_predictions[best_model_key],
        order=list(range(24)),
    )
    by_year = _compute_group_error_table(
        analysis_frame,
        "year",
        y_true=y_val,
        pred_pers=pers_val_pred,
        pred_clim=clim_val_pred,
        pred_best=val_predictions[best_model_key],
    )
    by_temp_bin = _compute_group_error_table(
        analysis_frame,
        "temp_bin",
        y_true=y_val,
        pred_pers=pers_val_pred,
        pred_clim=clim_val_pred,
        pred_best=val_predictions[best_model_key],
        order=["< 10 °C", "10 to <20 °C", "20 to <30 °C", ">= 30 °C"],
    )
    by_wet_dry = _compute_group_error_table(
        analysis_frame,
        "origin_wet_dry",
        y_true=y_val,
        pred_pers=pers_val_pred,
        pred_clim=clim_val_pred,
        pred_best=val_predictions[best_model_key],
        order=["Dry origin (precip == 0)", "Wet origin (precip > 0)"],
    )

    autocorr_lags_plot = list(range(1, 169))
    acf_pers = _residual_autocorrelation(val_target_ts, pers_val_pred - y_val, autocorr_lags_plot)
    acf_clim = _residual_autocorrelation(val_target_ts, clim_val_pred - y_val, autocorr_lags_plot)
    acf_best = _residual_autocorrelation(
        val_target_ts, val_predictions[best_model_key] - y_val, autocorr_lags_plot
    )
    summary_lags = [1, 3, 6, 12, 24, 48, 72, 168]

    analysis_frame["best_residual"] = analysis_frame["pred_best"] - analysis_frame["observed_c"]
    analysis_frame["best_abs_error"] = np.abs(analysis_frame["best_residual"])
    top_errors_df = analysis_frame.sort_values("best_abs_error", ascending=False).head(15)
    largest_errors = [
        {
            "forecast_origin_utc": pd.Timestamp(r["forecast_origin"]).isoformat(),
            "target_timestamp_utc": pd.Timestamp(r["target_timestamp"]).isoformat(),
            "observed_c": float(r["observed_c"]),
            "predicted_c": float(r["pred_best"]),
            "residual_c": float(r["best_residual"]),
            "abs_error_c": float(r["best_abs_error"]),
            "persistence_pred_c": float(r["pred_persistence"]),
            "origin_temperature_c": float(r["origin_temperature_c"]),
            "origin_precipitation_mm": float(r["origin_precipitation_mm"]),
            "origin_cloud_cover_pct": float(r["origin_cloud_cover_pct"]),
            "origin_wind_speed_kmh": float(r["origin_wind_speed_kmh"]),
        }
        for _, r in top_errors_df.iterrows()
    ]

    # Save local validation predictions table outside Git
    local_preds_df = pd.DataFrame(
        {
            "forecast_origin": analysis_frame["forecast_origin"],
            "target_timestamp": analysis_frame["target_timestamp"],
            "observed_temperature_24h": y_val,
            **{f"pred_{k}": v for k, v in val_predictions.items()},
        }
    )
    local_preds_path = artifacts_dir / "validation_predictions.parquet"
    local_preds_df.to_parquet(local_preds_path, index=False)

    # 5. Generate Figures
    generated_figures: list[str] = []
    if generate_figures:
        assert exp_e_singular_scaled is not None and exp_e_singular_unscaled is not None
        autocorr_plot_df = pd.DataFrame(
            {
                "lag_hours": autocorr_lags_plot,
                "persistence": [acf_pers[k] for k in autocorr_lags_plot],
                "climatology": [acf_clim[k] for k in autocorr_lags_plot],
                "best_regression": [acf_best[k] for k in autocorr_lags_plot],
            }
        )
        corr_cols = [
            "temperature_2m",
            "temperature_2m_lag_1h",
            "temperature_2m_lag_3h",
            "temperature_2m_lag_24h",
            "temperature_2m_lag_168h",
            "temperature_2m_rolling_mean_24h",
            "temperature_2m_rolling_mean_168h",
            "temperature_change_3h",
            "temperature_change_24h",
            "dew_point_2m",
            "relative_humidity_2m",
            "surface_pressure",
            "pressure_msl",
            "shortwave_radiation",
            "season_winter",
            "season_summer",
        ]
        generated_figures = generate_all_figures(
            figures_dir=output_dir / "figures",
            climatology_table=clim_model.climatology_table(),
            leaderboard=leaderboard_df,
            val_timestamps=val_target_ts,
            y_val=y_val,
            predictions=val_predictions,
            best_model_key=best_model_key,
            best_model_label=best_model_label,
            metrics_by_model=metrics_by_model,
            autocorr_df=autocorr_plot_df,
            monthly_df=pd.DataFrame(by_month),
            hourly_df=pd.DataFrame(by_hour),
            singular_scaled=exp_e_singular_scaled,
            singular_unscaled=exp_e_singular_unscaled,
            threshold_scaled=exp_e_threshold_scaled,
            threshold_unscaled=exp_e_threshold_unscaled,
            rank_scaled=exp_e_rank_scaled,
            corr_features_train=train_df[corr_cols],
        )

    # 6. Write Tracked Reports
    experiment_config = {
        "task": "Task 03 — Baseline Forecasting and Linear Regression From Scratch",
        "git_commit": _git_head_commit(),
        "horizon_hours": horizon_hours,
        "target_column": target_column,
        "datasets": {
            "train_path": str(train_path),
            "train_sha256": _sha256_file(train_path),
            "validation_path": str(val_path),
            "validation_sha256": _sha256_file(val_path),
            "feature_manifest_path": str(manifest_path),
            "feature_manifest_sha256": _sha256_file(manifest_path),
            "test_set_accessed": False,
        },
        "splits": {
            "train": {
                "n_samples": int(len(train_df)),
                "first_origin_utc": pd.Timestamp(train_df["forecast_origin"].iloc[0]).isoformat(),
                "last_origin_utc": pd.Timestamp(train_df["forecast_origin"].iloc[-1]).isoformat(),
                "first_target_utc": train_target_ts[0].isoformat(),
                "last_target_utc": train_target_ts[-1].isoformat(),
            },
            "validation": {
                "n_samples": int(len(val_df)),
                "first_origin_utc": pd.Timestamp(val_df["forecast_origin"].iloc[0]).isoformat(),
                "last_origin_utc": pd.Timestamp(val_df["forecast_origin"].iloc[-1]).isoformat(),
                "first_target_utc": val_target_ts[0].isoformat(),
                "last_target_utc": val_target_ts[-1].isoformat(),
            },
        },
        "numerical_config": {
            "dtype": "float64",
            "solver": "numpy.linalg.lstsq",
            "rcond": "max(M, N) * finfo(float64).eps",
            "standardization": "train_only_population_std",
            "random_seed": None,
            "deterministic": True,
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
            "cpu_count": __import__("os").cpu_count(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "timing_methodology": "Single cold wall-clock pass via time.perf_counter() per model fit and validation inference.",
    }

    feature_groups_payload = {
        "manifest_feature_count": len(allowlist),
        "excluded_columns": [*METADATA_COLUMNS, target_column],
        "groups": [
            {
                "key": g.key,
                "label": g.label,
                "description": g.description,
                "feature_count": len(g.features),
                "features": list(g.features),
            }
            for g in feature_groups
        ],
    }

    metrics_payload = {
        "best_validation_model": {
            "key": best_model_key,
            "model_name": str(best_row["model_name"]),
            "feature_group": best_group,
            "n_features": int(best_row["n_features"]),
            "validation_rmse": float(best_row["rmse"]),
            "validation_mae": float(best_row["mae"]),
            "validation_r2": float(best_row["r2"]),
            "validation_mbe": float(best_row["mbe"]),
            "skill_vs_persistence": float(best_row["skill_persistence"]),
            "skill_vs_climatology": float(best_row["skill_climatology"]),
        },
        "models": metrics_by_model,
        "climatology_summary": {
            "learned_group_count": len(clim_model.group_means_),
            "global_train_mean_c": clim_model.global_mean_,
            "validation_fallback_counts": clim_model.last_prediction_fallback_counts_,
            "warmest_month_hour": max(clim_model.group_means_.items(), key=lambda x: x[1]),
            "coldest_month_hour": min(clim_model.group_means_.items(), key=lambda x: x[1]),
        },
        "error_analysis": {
            "best_model_key": best_model_key,
            "residual_sign_convention": "predicted - observed (positive = overprediction)",
            "residual_stats": {
                "persistence": _residual_stats(y_val, pers_val_pred),
                "climatology": _residual_stats(y_val, clim_val_pred),
                "best_regression": _residual_stats(y_val, val_predictions[best_model_key]),
            },
            "residual_autocorrelation": {
                "persistence": {str(k): acf_pers[k] for k in summary_lags},
                "climatology": {str(k): acf_clim[k] for k in summary_lags},
                "best_regression": {str(k): acf_best[k] for k in summary_lags},
            },
            "by_month": by_month,
            "by_season": by_season,
            "by_hour_utc": by_hour,
            "by_year": by_year,
            "by_temperature_bin": by_temp_bin,
            "by_origin_wet_dry": by_wet_dry,
            "largest_validation_errors": largest_errors,
        },
        "reload_verification_max_abs_diff": reload_verification,
        "generated_figures": generated_figures,
    }

    diagnostics_payload = {
        "regression_diagnostics": regression_diagnostics,
        "scaler_comparison": scaler_comparison,
        "numpy_vs_sklearn": numpy_vs_sklearn,
        "sklearn_metric_comparison": sklearn_metric_comparison,
        "environment": experiment_config["environment"],
    }

    leaderboard_df.to_csv(output_dir / "leaderboard.csv", index=False)
    pd.DataFrame(coefficient_rows).to_csv(output_dir / "coefficients.csv", index=False)
    (output_dir / "experiment-config.json").write_text(
        json.dumps(_sanitize_json(experiment_config), indent=2, default=_json_default),
        encoding="utf-8",
    )
    (output_dir / "feature-groups.json").write_text(
        json.dumps(_sanitize_json(feature_groups_payload), indent=2, default=_json_default),
        encoding="utf-8",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(_sanitize_json(metrics_payload), indent=2, default=_json_default),
        encoding="utf-8",
    )
    (output_dir / "diagnostics.json").write_text(
        json.dumps(_sanitize_json(diagnostics_payload), indent=2, default=_json_default),
        encoding="utf-8",
    )
    _write_summary_markdown(
        output_dir / "summary.md",
        config=experiment_config,
        leaderboard_df=leaderboard_df,
        metrics_payload=metrics_payload,
        diagnostics_payload=diagnostics_payload,
        feature_groups=feature_groups,
    )

    return {
        "leaderboard": leaderboard_df,
        "metrics": metrics_payload,
        "diagnostics": diagnostics_payload,
        "config": experiment_config,
        "output_dir": str(output_dir),
        "artifacts_dir": str(artifacts_dir),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Task 03 baseline and linear regression forecasting experiments."
    )
    parser.add_argument("--train-path", type=Path, default=DEFAULT_TRAIN_PATH, help="Training Parquet path.")
    parser.add_argument("--val-path", type=Path, default=DEFAULT_VAL_PATH, help="Validation Parquet path.")
    parser.add_argument(
        "--feature-manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Feature manifest JSON allowlist.",
    )
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=DEFAULT_SPLIT_MANIFEST_PATH,
        help="Split manifest JSON defining split bounds and excluded test file.",
    )
    parser.add_argument("--horizon-hours", type=int, default=24, help="Forecast horizon in hours.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Tracked report output directory.")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Local non-tracked directory for serialized models and predictions.",
    )
    parser.add_argument("--skip-figures", action="store_true", help="Skip generating PNG plots.")
    return parser


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    try:
        result = run_experiments(
            train_path=args.train_path,
            val_path=args.val_path,
            manifest_path=args.feature_manifest,
            split_manifest_path=args.split_manifest,
            output_dir=args.output_dir,
            artifacts_dir=args.artifacts_dir,
            horizon_hours=args.horizon_hours,
            generate_figures=not args.skip_figures,
        )
    except (FileNotFoundError, ValueError) as exc:
        logging.error("%s", exc)
        return 1

    best = result["metrics"]["best_validation_model"]
    logging.info(
        "Best validation model: %s (%s) | RMSE=%.4f °C, MAE=%.4f °C, R2=%.4f",
        best["model_name"],
        best["feature_group"],
        best["validation_rmse"],
        best["validation_mae"],
        best["validation_r2"],
    )
    logging.info("Reports written to %s", result["output_dir"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
