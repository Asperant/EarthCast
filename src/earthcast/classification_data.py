"""Leakage-safe binary precipitation classification dataset preparation.

Critical Holdout Policy
-----------------------
Classification data preparation reads only annual raw ERA5 JSON files for
2015-2024 and explicitly rejects any 2025, test, or holdout file path before
opening files. The complete 2015-2025 processed Parquet dataset and the
11-year unsplit feature table are never accessed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.acquisition import _payload_to_frame
from earthcast.experiments import (
    TRUSTED_REGRESSION_FINGERPRINTS,
    load_split_manifest,
    validate_input_paths_before_read,
)
from earthcast.features import (
    METADATA_COLUMNS,
    FeatureConfig,
    build_feature_frame,
    build_feature_manifest,
    validate_weather_frame,
)
from earthcast.preparation import SplitBoundary

DEFAULT_RAW_DIR = Path("data/raw/antalya_era5_2015-01-01_2025-12-31")
DEFAULT_CLASSIFICATION_TRAIN_PATH = Path("data/prepared/classification_train_24h.parquet")
DEFAULT_CLASSIFICATION_VAL_PATH = Path("data/prepared/classification_validation_24h.parquet")
DEFAULT_CLASSIFICATION_TARGET_MANIFEST = Path(
    "reports/modeling/task05/classification-target-manifest.json"
)
DEFAULT_CLASSIFICATION_SPLIT_MANIFEST = Path(
    "reports/modeling/task05/classification-split-manifest.json"
)
DEFAULT_ALLOWED_RAW_YEARS = tuple(range(2015, 2025))
CLASSIFICATION_SPLITS = (
    SplitBoundary("train", "2015-01-01T00:00:00Z", "2023-01-01T00:00:00Z"),
    SplitBoundary("validation", "2023-01-01T00:00:00Z", "2025-01-01T00:00:00Z"),
)
DEVELOPMENT_SUBSPLITS = (
    SplitBoundary("dev_2023", "2023-01-01T00:00:00Z", "2024-01-01T00:00:00Z"),
    SplitBoundary("eval_2024", "2024-01-01T00:00:00Z", "2025-01-01T00:00:00Z"),
)


@dataclass(frozen=True)
class ClassificationTargetConfig:
    horizon_hours: int = 24
    rain_threshold_mm: float = 1.0

    def __post_init__(self) -> None:
        if self.horizon_hours < 1:
            raise ValueError("horizon_hours must be at least 1.")
        if not np.isfinite(self.rain_threshold_mm) or self.rain_threshold_mm < 0.0:
            raise ValueError("rain_threshold_mm must be finite and non-negative.")

    @property
    def target_name(self) -> str:
        return f"target_rain_{self.horizon_hours}h"

    @property
    def diagnostic_sum_name(self) -> str:
        return f"target_precipitation_sum_{self.horizon_hours}h"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _is_forbidden_raw_path(path: Path) -> bool:
    parts = " ".join(p.lower() for p in (path.name, path.resolve(strict=False).name))
    return "2025" in parts or "test" in parts or "holdout" in parts


def load_historical_raw_weather(
    raw_dir: Path | str = DEFAULT_RAW_DIR,
    *,
    years: tuple[int, ...] = DEFAULT_ALLOWED_RAW_YEARS,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Load and validate annual raw ERA5 JSON files strictly excluding 2025."""
    if any(y >= 2025 for y in years):
        raise ValueError("Holdout year 2025 and later are strictly prohibited in Task 05.")
    directory = Path(raw_dir)
    if not directory.exists():
        raise FileNotFoundError(f"Raw weather directory not found: {directory}")

    frames: list[pd.DataFrame] = []
    source_files: list[dict[str, Any]] = []
    for year in years:
        raw_path = directory / f"{year}-01-01_{year}-12-31.json"
        if _is_forbidden_raw_path(raw_path):
            raise ValueError(f"Forbidden holdout source file rejected: {raw_path}")
        resolved = raw_path.resolve(strict=False)
        if not resolved.exists():
            raise FileNotFoundError(f"Missing annual raw source file: {raw_path}")
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        frame = _payload_to_frame(payload)
        frames.append(frame)
        source_files.append(
            {
                "year": int(year),
                "path": str(raw_path),
                "sha256": _sha256_file(resolved),
                "record_count": int(len(frame)),
            }
        )

    combined = pd.concat(frames, ignore_index=True)
    validated = validate_weather_frame(combined)
    if (pd.DatetimeIndex(validated["timestamp"]).year >= 2025).any():
        raise ValueError("Loaded raw observations unexpectedly include 2025 or later timestamps.")
    return validated, source_files


def build_classification_frame(
    source_frame: pd.DataFrame,
    *,
    feature_config: FeatureConfig | None = None,
    target_config: ClassificationTargetConfig | None = None,
) -> pd.DataFrame:
    """Build 140 leakage-safe origin features and exact t+1h..t+h precipitation targets."""
    f_cfg = feature_config or FeatureConfig()
    t_cfg = target_config or ClassificationTargetConfig(horizon_hours=f_cfg.horizon_hours)
    if f_cfg.horizon_hours != t_cfg.horizon_hours:
        raise ValueError(
            f"FeatureConfig horizon ({f_cfg.horizon_hours}h) must match "
            f"ClassificationTargetConfig horizon ({t_cfg.horizon_hours}h)."
        )

    validated = validate_weather_frame(source_frame)
    # Reuse Task 02 feature builder; drop its temperature target and replace with rain targets.
    feature_df = build_feature_frame(validated, f_cfg)
    reg_target_col = f_cfg.target_name
    feature_columns = [
        col for col in feature_df.columns if col not in (*METADATA_COLUMNS, reg_target_col)
    ]

    timestamps = pd.DatetimeIndex(validated["timestamp"])
    precip_series = pd.Series(validated["precipitation"].to_numpy(dtype=np.float64), index=timestamps)
    origins = pd.DatetimeIndex(pd.to_datetime(feature_df["forecast_origin"], utc=True))

    # Sum precipitation at exact timestamps t+1h, t+2h, ..., t+horizon_hours (excluding t).
    horizon = t_cfg.horizon_hours
    future_sums = np.zeros(len(origins), dtype=np.float64)
    valid_mask = np.ones(len(origins), dtype=bool)
    for k in range(1, horizon + 1):
        lookup = precip_series.reindex(origins + pd.Timedelta(hours=k)).to_numpy(dtype=np.float64)
        finite_step = np.isfinite(lookup)
        valid_mask &= finite_step
        future_sums += np.where(finite_step, lookup, 0.0)

    if not valid_mask.all():
        raise ValueError("Incomplete future precipitation interval detected; interpolation is forbidden.")

    rain_labels = (future_sums >= t_cfg.rain_threshold_mm).astype(np.int64)

    result = feature_df.loc[:, [*METADATA_COLUMNS, *feature_columns]].copy()
    result[t_cfg.target_name] = rain_labels
    result[t_cfg.diagnostic_sum_name] = future_sums
    return result


def prepare_classification_datasets(
    source_frame: pd.DataFrame,
    *,
    feature_config: FeatureConfig | None = None,
    target_config: ClassificationTargetConfig | None = None,
    splits: tuple[SplitBoundary, ...] = CLASSIFICATION_SPLITS,
    source_files: list[dict[str, Any]] | None = None,
    forbidden_years: tuple[int, ...] = (2025,),
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, Any]]:
    """Partition classification rows chronologically so origin and full target interval stay in-split."""
    f_cfg = feature_config or FeatureConfig()
    t_cfg = target_config or ClassificationTargetConfig(horizon_hours=f_cfg.horizon_hours)
    if any(s.name.lower() in ("test", "holdout") for s in splits):
        raise ValueError("Holdout/test split generation is forbidden in Task 05.")

    validated = validate_weather_frame(source_frame)
    src_ts = pd.DatetimeIndex(validated["timestamp"])
    if forbidden_years and set(src_ts.year.unique()).intersection(forbidden_years):
        raise ValueError("Source observations contain forbidden holdout years.")

    full_frame = build_classification_frame(
        validated, feature_config=f_cfg, target_config=t_cfg
    )
    feature_columns = [
        col
        for col in full_frame.columns
        if col not in (*METADATA_COLUMNS, t_cfg.target_name, t_cfg.diagnostic_sum_name)
    ]

    origins = pd.to_datetime(full_frame["forecast_origin"], utc=True)
    targets = pd.to_datetime(full_frame["target_timestamp"], utc=True)

    partitions: dict[str, pd.DataFrame] = {}
    split_details: dict[str, Any] = {}
    for split in splits:
        start, end = split.timestamps()
        # Because target_timestamp = origin + 24h and source is continuous hourly UTC,
        # origin >= start and target_timestamp < end guarantees all t+1h..t+24h are inside [start, end).
        mask = origins.between(start, end, inclusive="left") & targets.between(
            start, end, inclusive="left"
        )
        part = full_frame.loc[mask].reset_index(drop=True)
        if part.empty:
            raise ValueError(f"Classification split '{split.name}' produced zero samples.")
        partitions[split.name] = part
        labels = part[t_cfg.target_name].to_numpy(dtype=np.int64)
        split_details[split.name] = {
            "origin_start_inclusive_utc": start.isoformat(),
            "origin_end_exclusive_utc": end.isoformat(),
            "usable_sample_count": int(len(part)),
            "shape": [int(part.shape[0]), int(part.shape[1])],
            "positive_count": int(np.sum(labels == 1)),
            "negative_count": int(np.sum(labels == 0)),
            "positive_prevalence": float(np.mean(labels == 1)),
            "first_forecast_origin_utc": pd.Timestamp(part["forecast_origin"].iloc[0]).isoformat(),
            "last_forecast_origin_utc": pd.Timestamp(part["forecast_origin"].iloc[-1]).isoformat(),
            "first_target_timestamp_utc": pd.Timestamp(part["target_timestamp"].iloc[0]).isoformat(),
            "last_target_timestamp_utc": pd.Timestamp(part["target_timestamp"].iloc[-1]).isoformat(),
            "target_interval_within_split": True,
        }

    # Verify strict disjointness and chronological ordering across splits
    split_names = [s.name for s in splits]
    if len(split_names) >= 2:
        for prev_name, next_name in zip(split_names, split_names[1:]):
            prev_max_target = pd.to_datetime(partitions[prev_name]["target_timestamp"], utc=True).max()
            next_min_origin = pd.to_datetime(partitions[next_name]["forecast_origin"], utc=True).min()
            if prev_max_target >= next_min_origin:
                raise ValueError(
                    f"Chronological overlap between {prev_name} target and {next_name} origin."
                )

    f_manifest = build_feature_manifest(f_cfg)
    target_manifest = {
        "problem_type": "binary_classification",
        "target": {
            "name": t_cfg.target_name,
            "diagnostic_sum_column": t_cfg.diagnostic_sum_name,
            "source_variable": "precipitation",
            "source_time_meaning": "preceding-hour sum (mm)",
            "horizon_hours": t_cfg.horizon_hours,
            "rain_threshold_mm": t_cfg.rain_threshold_mm,
            "interval_definition": f"sum(precipitation(t + k), k=1..{t_cfg.horizon_hours}), excluding t",
            "label_definition": f"1 if rainfall_{t_cfg.horizon_hours}h(t) >= {t_cfg.rain_threshold_mm} mm else 0",
            "dtype": "int64",
            "diagnostic_column_policy": "Excluded from model input features; diagnostic use only.",
        },
        "distinctions": {
            "single_hour_precipitation": "Forecasts accumulation at a single timestamp t+h.",
            "cumulative_interval_precipitation": "Forecasts total mm accumulated across t+1h..t+h (diagnostic sum).",
            "binary_rain_event_probability": f"Forecasts P(cumulative rainfall >= {t_cfg.rain_threshold_mm} mm over t+1h..t+h).",
        },
        "feature_count": int(len(feature_columns)),
        "feature_columns": feature_columns,
        "base_feature_manifest": {
            "feature_count": f_manifest["feature_count"],
            "maximum_historical_context_hours": f_manifest["maximum_historical_context_hours"],
        },
    }

    split_manifest = {
        "source_period_utc": {
            "start": src_ts[0].isoformat(),
            "end": src_ts[-1].isoformat(),
            "record_count": int(len(validated)),
        },
        "source_files": source_files or [],
        "holdout_policy": "2025 raw source and 2025 test partition were never read, hashed, or generated.",
        "horizon_hours": t_cfg.horizon_hours,
        "rain_threshold_mm": t_cfg.rain_threshold_mm,
        "target": t_cfg.target_name,
        "diagnostic_sum_column": t_cfg.diagnostic_sum_name,
        "feature_count": int(len(feature_columns)),
        "splits": split_details,
    }
    return partitions, target_manifest, split_manifest


def validate_classification_paths_before_read(
    train_path: Path,
    val_path: Path,
    *,
    split_manifest: dict[str, Any] | None = None,
    expected_train_sha256: str | None = None,
    expected_val_sha256: str | None = None,
    require_canonical_paths: bool = False,
) -> tuple[Path, Path]:
    """Enforce pre-read holdout exclusion and classification dataset identity checks."""
    train_resolved = train_path.resolve(strict=False)
    val_resolved = val_path.resolve(strict=False)

    for raw_p, res_p in ((train_path, train_resolved), (val_path, val_resolved)):
        combined = f"{raw_p.name.lower()} {res_p.name.lower()}"
        if "test" in combined or "holdout" in combined or "2025" in combined:
            raise ValueError(f"Forbidden holdout dataset path rejected before read: '{raw_p}'.")

    if train_resolved == val_resolved:
        raise ValueError("Training and validation paths must point to distinct datasets.")

    canonical_test = Path("data/prepared/test_24h.parquet").resolve(strict=False)
    if train_resolved == canonical_test or val_resolved == canonical_test:
        raise ValueError("Canonical 2025 test dataset path is blocked.")

    if split_manifest is not None:
        out_files = split_manifest.get("output_files", {})
        for key, res_path in (("train", train_resolved), ("validation", val_resolved)):
            if key in out_files:
                expected_res = Path(out_files[key]["path"]).resolve(strict=False)
                if require_canonical_paths and res_path != expected_res:
                    raise ValueError(
                        f"{key} dataset path '{res_path}' does not match manifest '{expected_res}'."
                    )

    if not train_resolved.exists():
        raise FileNotFoundError(f"Classification training dataset not found: {train_path}")
    if not val_resolved.exists():
        raise FileNotFoundError(f"Classification validation dataset not found: {val_path}")

    if expected_train_sha256 is not None:
        actual = _sha256_file(train_resolved)
        if actual != expected_train_sha256:
            raise ValueError(f"Classification train SHA-256 mismatch: {actual} != {expected_train_sha256}")
    if expected_val_sha256 is not None:
        actual = _sha256_file(val_resolved)
        if actual != expected_val_sha256:
            raise ValueError(f"Classification validation SHA-256 mismatch: {actual} != {expected_val_sha256}")

    return train_resolved, val_resolved


def build_classification_artifacts(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    train_output: Path = DEFAULT_CLASSIFICATION_TRAIN_PATH,
    val_output: Path = DEFAULT_CLASSIFICATION_VAL_PATH,
    target_manifest_path: Path = DEFAULT_CLASSIFICATION_TARGET_MANIFEST,
    split_manifest_path: Path = DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    horizon_hours: int = 24,
    rain_threshold_mm: float = 1.0,
    overwrite: bool = False,
    reg_train_path: Path = Path("data/prepared/train_24h.parquet"),
    reg_val_path: Path = Path("data/prepared/validation_24h.parquet"),
    reg_split_manifest_path: Path = Path("reports/data/split-manifest.json"),
    expected_reg_train_sha256: str | None = None,
    expected_reg_val_sha256: str | None = None,
    require_reg_canonical_paths: bool | None = None,
) -> dict[str, Any]:
    """Generate classification train/validation Parquets and tracked manifests without touching 2025."""
    if not overwrite and (train_output.exists() or val_output.exists()):
        raise FileExistsError("Classification Parquet outputs exist; pass --overwrite to replace.")

    source_frame, source_files = load_historical_raw_weather(raw_dir)
    f_cfg = FeatureConfig(horizon_hours=horizon_hours)
    t_cfg = ClassificationTargetConfig(
        horizon_hours=horizon_hours, rain_threshold_mm=rain_threshold_mm
    )
    partitions, target_manifest, split_manifest = prepare_classification_datasets(
        source_frame,
        feature_config=f_cfg,
        target_config=t_cfg,
        source_files=source_files,
    )

    train_output.parent.mkdir(parents=True, exist_ok=True)
    val_output.parent.mkdir(parents=True, exist_ok=True)
    partitions["train"].to_parquet(train_output, index=False)
    partitions["validation"].to_parquet(val_output, index=False)

    train_sha = _sha256_file(train_output)
    val_sha = _sha256_file(val_output)
    split_manifest["output_files"] = {
        "train": {"path": str(train_output), "sha256": train_sha},
        "validation": {"path": str(val_output), "sha256": val_sha},
    }

    # Verify origin alignment with existing regression splits using shared pre-read guard
    default_reg_train = Path("data/prepared/train_24h.parquet")
    default_reg_val = Path("data/prepared/validation_24h.parquet")
    using_default_reg = (reg_train_path == default_reg_train) and (reg_val_path == default_reg_val)
    enforce_canonical = using_default_reg if require_reg_canonical_paths is None else require_reg_canonical_paths

    origin_alignment: dict[str, Any] = {}
    if reg_train_path.exists() or reg_val_path.exists():
        reg_manifest = (
            load_split_manifest(reg_split_manifest_path)
            if reg_split_manifest_path.exists()
            else None
        )
        train_sha_chk = (
            TRUSTED_REGRESSION_FINGERPRINTS["train"]
            if (using_default_reg and expected_reg_train_sha256 is None)
            else expected_reg_train_sha256
        )
        val_sha_chk = (
            TRUSTED_REGRESSION_FINGERPRINTS["validation"]
            if (using_default_reg and expected_reg_val_sha256 is None)
            else expected_reg_val_sha256
        )
        reg_train_res, reg_val_res = validate_input_paths_before_read(
            reg_train_path,
            reg_val_path,
            split_manifest=reg_manifest,
            expected_train_sha256=train_sha_chk,
            expected_val_sha256=val_sha_chk,
            require_canonical_paths=enforce_canonical,
        )
        reg_tr_origins = pd.read_parquet(reg_train_res, columns=["forecast_origin"])["forecast_origin"]
        reg_va_origins = pd.read_parquet(reg_val_res, columns=["forecast_origin"])["forecast_origin"]
        origin_alignment = {
            "train_origins_exact_match": bool(
                partitions["train"]["forecast_origin"].equals(reg_tr_origins)
            ),
            "validation_origins_exact_match": bool(
                partitions["validation"]["forecast_origin"].equals(reg_va_origins)
            ),
            "train_count_diff": int(len(partitions["train"]) - len(reg_tr_origins)),
            "validation_count_diff": int(len(partitions["validation"]) - len(reg_va_origins)),
        }
    split_manifest["regression_origin_alignment"] = origin_alignment

    target_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    split_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    target_manifest_path.write_text(json.dumps(target_manifest, indent=2), encoding="utf-8")
    split_manifest_path.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    return {
        "partitions": partitions,
        "target_manifest": target_manifest,
        "split_manifest": split_manifest,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare leakage-safe 24h precipitation classification datasets (2015-2024 only)."
    )
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--train-output", type=Path, default=DEFAULT_CLASSIFICATION_TRAIN_PATH)
    parser.add_argument("--val-output", type=Path, default=DEFAULT_CLASSIFICATION_VAL_PATH)
    parser.add_argument(
        "--target-manifest", type=Path, default=DEFAULT_CLASSIFICATION_TARGET_MANIFEST
    )
    parser.add_argument(
        "--split-manifest", type=Path, default=DEFAULT_CLASSIFICATION_SPLIT_MANIFEST
    )
    parser.add_argument("--horizon-hours", type=int, default=24)
    parser.add_argument("--rain-threshold-mm", type=float, default=1.0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args()
    try:
        res = build_classification_artifacts(
            raw_dir=args.raw_dir,
            train_output=args.train_output,
            val_output=args.val_output,
            target_manifest_path=args.target_manifest,
            split_manifest_path=args.split_manifest,
            horizon_hours=args.horizon_hours,
            rain_threshold_mm=args.rain_threshold_mm,
            overwrite=args.overwrite,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as exc:
        logging.error("%s", exc)
        return 1

    splits = res["split_manifest"]["splits"]
    logging.info(
        "Prepared classification datasets | train=%d (pos=%.4f) | val=%d (pos=%.4f)",
        splits["train"]["usable_sample_count"],
        splits["train"]["positive_prevalence"],
        splits["validation"]["usable_sample_count"],
        splits["validation"]["positive_prevalence"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
