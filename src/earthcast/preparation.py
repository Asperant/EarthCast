"""Chronological train, validation, and test dataset preparation."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.features import (
    METADATA_COLUMNS,
    FeatureConfig,
    build_feature_frame,
    build_feature_manifest,
    validate_weather_frame,
)


@dataclass(frozen=True)
class SplitBoundary:
    name: str
    start: str
    end_exclusive: str

    def timestamps(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        start = pd.Timestamp(self.start)
        end = pd.Timestamp(self.end_exclusive)
        start = start.tz_localize("UTC") if start.tzinfo is None else start.tz_convert("UTC")
        end = end.tz_localize("UTC") if end.tzinfo is None else end.tz_convert("UTC")
        if start >= end:
            raise ValueError(f"Invalid date bounds for {self.name}.")
        return start, end


DEFAULT_SPLITS = (
    SplitBoundary("train", "2015-01-01T00:00:00Z", "2023-01-01T00:00:00Z"),
    SplitBoundary("validation", "2023-01-01T00:00:00Z", "2025-01-01T00:00:00Z"),
    SplitBoundary("test", "2025-01-01T00:00:00Z", "2026-01-01T00:00:00Z"),
)


def _split_for_timestamp(
    timestamp: pd.Timestamp,
    splits: tuple[SplitBoundary, ...],
) -> SplitBoundary | None:
    for split in splits:
        start, end = split.timestamps()
        if start <= timestamp < end:
            return split
    return None


def _source_summary(metadata: dict[str, Any] | None) -> dict[str, Any] | None:
    if not metadata:
        return None
    return {
        "provider": metadata.get("source", {}).get("provider"),
        "api": metadata.get("source", {}).get("api_name"),
        "model": metadata.get("source", {}).get("model"),
        "is_reanalysis": metadata.get("source", {}).get("is_reanalysis"),
        "requested_coordinates": metadata.get("location", {}).get("requested_coordinates"),
        "api_grid_coordinates": metadata.get("location", {}).get("api_grid_coordinates"),
        "elevation_m": metadata.get("location", {}).get("elevation_m"),
        "period": metadata.get("period"),
        "variables": metadata.get("variables"),
    }


def prepare_datasets(
    frame: pd.DataFrame,
    *,
    config: FeatureConfig | None = None,
    splits: tuple[SplitBoundary, ...] = DEFAULT_SPLITS,
    source_metadata: dict[str, Any] | None = None,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, Any]]:
    """Build features and partition examples only when origin and target share a split."""
    config = config or FeatureConfig()
    if not splits or len({split.name for split in splits}) != len(splits):
        raise ValueError("Split definitions must have unique names.")
    bounds = [(split, *split.timestamps()) for split in splits]
    for previous, current in zip(bounds, bounds[1:]):
        if previous[2] > current[1]:
            raise ValueError("Chronological split boundaries must not overlap or be out of order.")

    source = validate_weather_frame(frame)
    source_timestamps = pd.DatetimeIndex(source["timestamp"])
    feature_frame = build_feature_frame(source, config)
    feature_columns = [
        column for column in feature_frame.columns
        if column not in (*METADATA_COLUMNS, config.target_name)
    ]
    if not feature_columns:
        raise ValueError("Feature generation produced no model input columns.")

    output: dict[str, pd.DataFrame] = {}
    excluded = {
        "history_warmup": 0,
        "train_target_crosses_validation": 0,
        "validation_target_crosses_test": 0,
        "target_unavailable_after_dataset_end": 0,
        "outside_configured_splits": 0,
    }
    candidate_counts = {split.name: 0 for split in splits}
    for split in splits:
        output[split.name] = feature_frame.iloc[0:0].copy()

    source_start = source_timestamps[0]
    source_end = source_timestamps[-1]
    target_end = source_end
    for origin in source_timestamps:
        split = _split_for_timestamp(origin, splits)
        if split is not None:
            candidate_counts[split.name] += 1
        if origin < source_start + pd.Timedelta(hours=config.max_history_hours):
            excluded["history_warmup"] += 1
            continue
        if split is None:
            excluded["outside_configured_splits"] += 1
            continue
        target = origin + pd.Timedelta(hours=config.horizon_hours)
        _, split_end = split.timestamps()
        if target > target_end:
            excluded["target_unavailable_after_dataset_end"] += 1
            continue
        if target >= split_end:
            if split.name == "train":
                excluded["train_target_crosses_validation"] += 1
            elif split.name == "validation":
                excluded["validation_target_crosses_test"] += 1
            else:
                excluded["target_unavailable_after_dataset_end"] += 1

    origin = pd.to_datetime(feature_frame["forecast_origin"], utc=True)
    target = pd.to_datetime(feature_frame["target_timestamp"], utc=True)
    membership: dict[str, pd.Series] = {}
    for split in splits:
        start, end = split.timestamps()
        mask = origin.between(start, end, inclusive="left") & target.between(
            start, end, inclusive="left"
        )
        selected = feature_frame.loc[mask].reset_index(drop=True)
        if not selected.empty:
            output[split.name] = selected
        membership[split.name] = mask

    assigned = pd.concat(
        [frame.assign(_split=name) for name, frame in output.items()],
        ignore_index=True,
    )
    if assigned["forecast_origin"].duplicated().any():
        raise ValueError("Chronological partitions contain overlapping forecast origins.")
    if len(assigned) + sum(excluded.values()) != len(source):
        accounted = len(assigned) + sum(excluded.values())
        if accounted != len(source):
            raise ValueError(
                "Dataset rows were not fully accounted for by split assignment and exclusions: "
                f"{len(source)} source, {len(assigned)} assigned, {sum(excluded.values())} excluded."
            )

    split_details: dict[str, Any] = {}
    for split in splits:
        data = output[split.name]
        start, end = split.timestamps()
        split_details[split.name] = {
            "origin_start_inclusive_utc": start.isoformat(),
            "origin_end_exclusive_utc": end.isoformat(),
            "source_origin_candidate_count": int(candidate_counts[split.name]),
            "usable_sample_count": int(len(data)),
            "shape": [int(data.shape[0]), int(data.shape[1])],
            "first_forecast_origin_utc": (
                pd.Timestamp(data["forecast_origin"].iloc[0]).isoformat() if len(data) else None
            ),
            "last_forecast_origin_utc": (
                pd.Timestamp(data["forecast_origin"].iloc[-1]).isoformat() if len(data) else None
            ),
            "first_target_timestamp_utc": (
                pd.Timestamp(data["target_timestamp"].iloc[0]).isoformat() if len(data) else None
            ),
            "last_target_timestamp_utc": (
                pd.Timestamp(data["target_timestamp"].iloc[-1]).isoformat() if len(data) else None
            ),
            "target_within_split": bool(
                len(data) == 0
                or (
                    (pd.to_datetime(data["target_timestamp"], utc=True) >= start).all()
                    and (pd.to_datetime(data["target_timestamp"], utc=True) < end).all()
                )
            ),
        }

    manifest = {
        "source": _source_summary(source_metadata),
        "source_shape": [int(source.shape[0]), int(source.shape[1])],
        "source_record_count": int(len(source)),
        "source_period_utc": {
            "start": source_timestamps[0].isoformat(),
            "end": source_timestamps[-1].isoformat(),
        },
        "forecast_horizon_hours": config.horizon_hours,
        "target": config.target_name,
        "maximum_historical_context_hours": config.max_history_hours,
        "feature_count": int(len(feature_columns)),
        "feature_columns": feature_columns,
        "splits": split_details,
        "excluded_source_origins": {
            **excluded,
            "total": int(sum(excluded.values())),
        },
        "preprocessing_policy": (
            "No imputation, scaling, or global fitting. Historical context at earlier timestamps "
            "is available at later forecast origins."
        ),
    }

    validation_reports = {
        name: validate_prepared_frame(
            data,
            horizon_hours=config.horizon_hours,
            split_name=name,
            splits=splits,
        )
        for name, data in output.items()
    }
    quality = {
        "status": "passed",
        "source_rows": int(len(source)),
        "feature_count": int(len(feature_columns)),
        "partition_validation": {
            name: {
                key: report[key]
                for key in (
                    "status", "record_count", "shape", "feature_count",
                    "missing_values", "infinite_values", "duplicate_forecast_origins",
                    "target_horizon_hours", "target_timestamps_exact",
                )
            }
            for name, report in validation_reports.items()
        },
        "feature_columns_numeric": True,
        "feature_or_target_missing_values": sum(report["missing_values"] for report in validation_reports.values()),
        "feature_or_target_infinite_values": sum(report["infinite_values"] for report in validation_reports.values()),
        "duplicate_forecast_origins": sum(report["duplicate_forecast_origins"] for report in validation_reports.values()),
        "target_horizon_hours": config.horizon_hours,
        "target_timestamps_exact": True,
        "all_targets_inside_assigned_split": all(
            detail["target_within_split"] for detail in split_details.values()
        ),
        "source_data_modified": False,
        "split_counts": {name: detail["usable_sample_count"] for name, detail in split_details.items()},
        "exclusions": manifest["excluded_source_origins"],
    }
    return output, manifest, quality


def validate_prepared_frame(
    frame: pd.DataFrame,
    *,
    horizon_hours: int = 24,
    split_name: str | None = None,
    splits: tuple[SplitBoundary, ...] = DEFAULT_SPLITS,
) -> dict[str, Any]:
    """Validate saved model-ready data without dropping or repairing any value."""
    target_name = f"target_temperature_{horizon_hours}h"
    required = [*METADATA_COLUMNS, target_name]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError("Prepared dataset is missing required columns: " + ", ".join(missing))
    if horizon_hours < 1:
        raise ValueError("Forecast horizon must be at least one hour.")
    data = frame.copy()
    for timestamp_column in METADATA_COLUMNS:
        if not isinstance(data[timestamp_column].dtype, pd.DatetimeTZDtype):
            raise ValueError(f"{timestamp_column} must use a timezone-aware UTC dtype.")
    origin = pd.to_datetime(data["forecast_origin"], errors="coerce", utc=True)
    target = pd.to_datetime(data["target_timestamp"], errors="coerce", utc=True)
    if origin.isna().any() or target.isna().any():
        raise ValueError("Prepared data contains invalid forecast or target timestamps.")
    if origin.duplicated().any():
        raise ValueError("Prepared data contains duplicate forecast origins.")
    if not origin.is_monotonic_increasing:
        raise ValueError("Prepared data must be sorted by forecast origin.")
    if not (target - origin == pd.Timedelta(hours=horizon_hours)).all():
        raise ValueError("Target timestamps do not match the configured forecast horizon.")

    feature_columns = [column for column in data.columns if column not in (*METADATA_COLUMNS, target_name)]
    if not feature_columns:
        raise ValueError("Prepared data has no feature columns.")
    if any("target" in column.lower() for column in feature_columns):
        raise ValueError("A target column is present among model input features.")
    numeric = data[feature_columns + [target_name]].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError("Prepared features or target contain missing or non-numeric values.")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Prepared features or target contain infinite values.")

    split_detail: dict[str, Any] | None = None
    if split_name is not None:
        matches = [split for split in splits if split.name == split_name]
        if not matches:
            raise ValueError(f"Unknown split name: {split_name}")
        start, end = matches[0].timestamps()
        if not ((origin >= start) & (origin < end)).all():
            raise ValueError(f"Forecast origins fall outside the {split_name} interval.")
        if not ((target >= start) & (target < end)).all():
            raise ValueError(f"Targets fall outside the {split_name} interval.")
        split_detail = {
            "name": split_name,
            "start_utc": start.isoformat(),
            "end_exclusive_utc": end.isoformat(),
        }

    return {
        "status": "passed",
        "record_count": int(len(data)),
        "shape": [int(data.shape[0]), int(data.shape[1])],
        "feature_count": int(len(feature_columns)),
        "missing_values": 0,
        "infinite_values": 0,
        "duplicate_forecast_origins": 0,
        "timestamps_sorted": True,
        "target_horizon_hours": horizon_hours,
        "target_timestamps_exact": True,
        "split": split_detail,
        "model_input_columns": feature_columns,
    }


def _read_source_metadata(input_path: Path, metadata_path: Path | None) -> dict[str, Any] | None:
    path = metadata_path or input_path.with_suffix(".metadata.json")
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def prepare_from_path(
    input_path: str | Path,
    output_dir: str | Path = "data/prepared",
    *,
    horizon_hours: int = 24,
    metadata_path: str | Path | None = None,
    manifest_path: str | Path = "reports/data/split-manifest.json",
    quality_path: str | Path = "reports/data/quality-report.json",
    feature_manifest_path: str | Path = "reports/features/feature-manifest.json",
    overwrite: bool = False,
) -> dict[str, Any]:
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    config = FeatureConfig(horizon_hours=horizon_hours)
    files = {
        name: output_dir / f"{name}_{horizon_hours}h.parquet"
        for name in ("train", "validation", "test")
    }
    existing = [path for path in files.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Prepared dataset already exists; pass --overwrite to replace it: "
            + ", ".join(str(path) for path in existing)
        )
    source_metadata = _read_source_metadata(
        input_path, Path(metadata_path) if metadata_path is not None else None
    )
    partitions, manifest, quality = prepare_datasets(
        pd.read_parquet(input_path), config=config, source_metadata=source_metadata
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, path in files.items():
        partitions[name].to_parquet(path, index=False, engine="pyarrow")
    manifest["output_files"] = {name: str(path) for name, path in files.items()}
    _write_json(Path(manifest_path), manifest)
    _write_json(Path(quality_path), quality)
    _write_json(Path(feature_manifest_path), build_feature_manifest(config))
    return {"partitions": partitions, "manifest": manifest, "quality_report": quality, "files": files}


def generate_features_from_path(
    input_path: str | Path,
    output_path: str | Path,
    *,
    horizon_hours: int = 24,
    manifest_path: str | Path = "reports/features/feature-manifest.json",
    overwrite: bool = False,
) -> dict[str, Any]:
    input_path, output_path = Path(input_path), Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Feature dataset already exists; pass --overwrite: {output_path}")
    config = FeatureConfig(horizon_hours=horizon_hours)
    data = build_feature_frame(pd.read_parquet(input_path), config)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(output_path, index=False, engine="pyarrow")
    _write_json(Path(manifest_path), build_feature_manifest(config))
    return {"record_count": int(len(data)), "shape": list(data.shape), "path": str(output_path)}


def build_prepare_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create chronological EarthCast forecast datasets.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/antalya_era5_2015-01-01_2025-12-31.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--horizon-hours", type=int, default=24)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("reports/data/split-manifest.json"))
    parser.add_argument("--quality-report", type=Path, default=Path("reports/data/quality-report.json"))
    parser.add_argument("--feature-manifest", type=Path, default=Path("reports/features/feature-manifest.json"))
    parser.add_argument("--overwrite", action="store_true")
    return parser


def prepare_main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_prepare_parser().parse_args()
    try:
        result = prepare_from_path(
            args.input,
            args.output_dir,
            horizon_hours=args.horizon_hours,
            metadata_path=args.metadata,
            manifest_path=args.manifest,
            quality_path=args.quality_report,
            feature_manifest_path=args.feature_manifest,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError, KeyError) as error:
        logging.error("%s", error)
        return 1
    for name, data in result["partitions"].items():
        logging.info("%s: %s rows, shape=%s", name, len(data), tuple(data.shape))
    logging.info("Split manifest: %s", args.manifest)
    return 0


def build_features_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build an unsplit feature table for EarthCast.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/antalya_era5_2015-01-01_2025-12-31.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/derived/features_24h.parquet"))
    parser.add_argument("--horizon-hours", type=int, default=24)
    parser.add_argument("--manifest", type=Path, default=Path("reports/features/feature-manifest.json"))
    parser.add_argument("--overwrite", action="store_true")
    return parser


def features_main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_features_parser().parse_args()
    try:
        result = generate_features_from_path(
            args.input, args.output, horizon_hours=args.horizon_hours,
            manifest_path=args.manifest, overwrite=args.overwrite,
        )
    except (OSError, ValueError, KeyError) as error:
        logging.error("%s", error)
        return 1
    logging.info("Feature table shape: %s", result["shape"])
    logging.info("Saved: %s", result["path"])
    return 0


def build_validate_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate one prepared EarthCast Parquet split.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--horizon-hours", type=int, default=24)
    parser.add_argument("--split", choices=("train", "validation", "test"))
    parser.add_argument("--report", type=Path)
    return parser


def validate_main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_validate_parser().parse_args()
    try:
        report = validate_prepared_frame(
            pd.read_parquet(args.input),
            horizon_hours=args.horizon_hours,
            split_name=args.split,
        )
    except (OSError, ValueError, KeyError) as error:
        logging.error("%s", error)
        return 1
    if args.report:
        _write_json(args.report, report)
    logging.info(
        "Validation %s: %s rows, %s features",
        report["status"], report["record_count"], report["feature_count"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(prepare_main())
