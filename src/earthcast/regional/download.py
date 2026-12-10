"""Resumable chunked regional data download pipeline and pilot validation."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.classification_data import load_historical_raw_weather
from earthcast.regional.config import (
    OPEN_METEO_HOURLY_VARIABLES,
    expected_hourly_steps,
    validate_permitted_date_range,
)
from earthcast.regional.conversion import open_meteo_payload_to_tensor
from earthcast.regional.grid import RegionalGridConfig
from earthcast.regional.providers import OpenMeteoRegionalProvider, build_provider_preflight_summary


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class PartitionSpec:
    """Single chronological raw partition for resumable regional acquisition."""

    partition_id: str
    start_date: date
    end_date: date
    expected_steps: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "partition_id": self.partition_id,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "expected_steps": self.expected_steps,
        }


def build_partition_plan(
    start_date: date,
    end_date: date,
    granularity: str = "semi_annual",
) -> list[PartitionSpec]:
    """Partition an acquisition range cleanly (semi_annual, annual, quarterly, monthly, single)."""
    validate_permitted_date_range(start_date, end_date)
    if granularity == "single":
        return [
            PartitionSpec(
                partition_id=f"{start_date.isoformat()}_{end_date.isoformat()}",
                start_date=start_date,
                end_date=end_date,
                expected_steps=expected_hourly_steps(start_date, end_date),
            )
        ]

    specs: list[PartitionSpec] = []
    if granularity == "annual":
        for year in range(start_date.year, end_date.year + 1):
            s = max(start_date, date(year, 1, 1))
            e = min(end_date, date(year, 12, 31))
            if s <= e:
                specs.append(PartitionSpec(f"{year}", s, e, expected_hourly_steps(s, e)))
        return specs

    if granularity == "semi_annual":
        for year in range(start_date.year, end_date.year + 1):
            for half_idx, (m_s, m_e, d_e) in enumerate(((1, 6, 30), (7, 12, 31)), start=1):
                s = max(start_date, date(year, m_s, 1))
                e = min(end_date, date(year, m_e, d_e))
                if s <= e:
                    specs.append(PartitionSpec(f"{year}_H{half_idx}", s, e, expected_hourly_steps(s, e)))
        return specs

    if granularity == "quarterly":
        quarters = ((1, 3, 31), (4, 6, 30), (7, 9, 30), (10, 12, 31))
        for year in range(start_date.year, end_date.year + 1):
            for q_idx, (m_s, m_e, d_e) in enumerate(quarters, start=1):
                s = max(start_date, date(year, m_s, 1))
                e = min(end_date, date(year, m_e, d_e))
                if s <= e:
                    specs.append(PartitionSpec(f"{year}_Q{q_idx}", s, e, expected_hourly_steps(s, e)))
        return specs

    if granularity == "monthly":
        cur_y, cur_m = start_date.year, start_date.month
        while (cur_y, cur_m) <= (end_date.year, end_date.month):
            next_m = date(cur_y + 1, 1, 1) if cur_m == 12 else date(cur_y, cur_m + 1, 1)
            s = max(start_date, date(cur_y, cur_m, 1))
            e = min(end_date, next_m - timedelta(days=1))
            if s <= e:
                specs.append(PartitionSpec(f"{cur_y}_{cur_m:02d}", s, e, expected_hourly_steps(s, e)))
            cur_y, cur_m = (cur_y + 1, 1) if cur_m == 12 else (cur_y, cur_m + 1)
        return specs

    raise ValueError(f"Unsupported partition granularity: {granularity!r}")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def read_raw_partition(path: Path) -> list[dict[str, Any]] | dict[str, Any]:
    """Read raw gzip-compressed or plain JSON regional partition payload."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical_provider_config(provider: OpenMeteoRegionalProvider) -> dict[str, Any]:
    return {
        "provider": "open_meteo_era5",
        "endpoint": provider.endpoint,
        "model": "era5",
        "cell_selection": "nearest",
        "elevation_policy": "nan_per_coordinate",
        "timezone": "UTC",
        "hourly_variables": list(OPEN_METEO_HOURLY_VARIABLES),
    }


def _assert_safe_raw_path(raw_dir: Path, path: Path) -> Path:
    raw_root = raw_dir.resolve()
    resolved = path.resolve(strict=False)
    if not resolved.is_relative_to(raw_root):
        raise ValueError(f"Raw partition path escapes permitted raw directory '{raw_root}': '{path}'")
    if "2025" in resolved.name:
        raise PermissionError(f"Forbidden 2025+ partition filename rejected: '{path}'")
    return resolved


def _validate_existing_manifest_compatibility(
    existing_manifest: dict[str, Any],
    *,
    grid: RegionalGridConfig,
    start_date: date,
    end_date: date,
    granularity: str,
    expected_prov_cfg: dict[str, Any],
) -> None:
    if not existing_manifest:
        return
    if existing_manifest.get("provider") != expected_prov_cfg["provider"]:
        raise ValueError(
            f"Incompatible manifest provider: {existing_manifest.get('provider')!r} != {expected_prov_cfg['provider']!r}"
        )
    if existing_manifest.get("granularity") != granularity:
        raise ValueError(
            f"Incompatible manifest granularity: {existing_manifest.get('granularity')!r} != {granularity!r}"
        )
    if existing_manifest.get("start_date") != start_date.isoformat() or existing_manifest.get("end_date") != end_date.isoformat():
        raise ValueError(
            f"Incompatible manifest date span: {existing_manifest.get('start_date')}..{existing_manifest.get('end_date')} "
            f"!= {start_date.isoformat()}..{end_date.isoformat()}"
        )
    prev_grid = existing_manifest.get("grid_config", {})
    exp_grid = grid.to_dict()
    for key in ("center_lat", "center_lon", "grid_height", "grid_width", "lat_spacing_deg", "lon_spacing_deg", "latitudes", "longitudes"):
        if prev_grid.get(key) != exp_grid.get(key):
            raise ValueError(f"Incompatible manifest grid_config[{key!r}]: {prev_grid.get(key)} != {exp_grid.get(key)}")

    prev_prov_cfg = existing_manifest.get("provider_config")
    if prev_prov_cfg is not None:
        for key in ("provider", "model", "cell_selection", "elevation_policy", "timezone", "hourly_variables"):
            if prev_prov_cfg.get(key) != expected_prov_cfg.get(key):
                raise ValueError(
                    f"Incompatible manifest provider_config[{key!r}]: {prev_prov_cfg.get(key)} != {expected_prov_cfg.get(key)}"
                )


def _verify_raw_partition_before_reuse(
    *,
    raw_dir: Path,
    part_file: Path,
    prev: dict[str, Any],
    spec: PartitionSpec,
    grid: RegionalGridConfig,
    verify_payload_contents: bool = False,
) -> dict[str, Any]:
    _assert_safe_raw_path(raw_dir, part_file)
    if prev.get("file_path"):
        _assert_safe_raw_path(raw_dir, Path(prev["file_path"]))
    if not part_file.exists():
        raise FileNotFoundError(f"Manifest marks partition {spec.partition_id!r} completed, but file is missing: {part_file}")
    if prev.get("start_date") != spec.start_date.isoformat() or prev.get("end_date") != spec.end_date.isoformat():
        raise ValueError(
            f"Partition {spec.partition_id!r} date mismatch: {prev.get('start_date')}..{prev.get('end_date')} "
            f"!= {spec.start_date.isoformat()}..{spec.end_date.isoformat()}"
        )
    if int(prev.get("expected_steps", -1)) != spec.expected_steps:
        raise ValueError(
            f"Partition {spec.partition_id!r} step count mismatch: {prev.get('expected_steps')} != {spec.expected_steps}"
        )
    exp_first = f"{spec.start_date.isoformat()}T00:00:00+00:00"
    exp_last = f"{spec.end_date.isoformat()}T23:00:00+00:00"
    if prev.get("first_timestamp_utc") != exp_first or prev.get("last_timestamp_utc") != exp_last:
        raise ValueError(
            f"Partition {spec.partition_id!r} timestamp bounds mismatch: {prev.get('first_timestamp_utc')}..{prev.get('last_timestamp_utc')} "
            f"!= {exp_first}..{exp_last}"
        )
    actual_sha = _sha256_file(part_file)
    if actual_sha != prev.get("sha256"):
        raise ValueError(
            f"Corrupted raw partition {spec.partition_id!r}: SHA-256 {actual_sha} != manifest {prev.get('sha256')}"
        )
    if verify_payload_contents:
        payload = read_raw_partition(part_file)
        tensor_f64, _, _, _ = open_meteo_payload_to_tensor(
            payload,
            grid,
            expected_steps=spec.expected_steps,
            expected_start_date=spec.start_date,
            expected_end_date=spec.end_date,
        )
        del tensor_f64
    return prev


def download_regional_partitions(
    *,
    raw_dir: Path,
    grid: RegionalGridConfig | None = None,
    start_date: date = date(2015, 1, 1),
    end_date: date = date(2024, 12, 31),
    granularity: str = "semi_annual",
    provider: OpenMeteoRegionalProvider | None = None,
    manifest_name: str = "download-manifest.json",
    force: bool = False,
) -> dict[str, Any]:
    """Resumably download, validate, and checksum regional ERA5 partitions as .json.gz files."""
    validate_permitted_date_range(start_date, end_date)
    g = grid or RegionalGridConfig()
    prov = provider or OpenMeteoRegionalProvider()
    expected_prov_cfg = _canonical_provider_config(prov)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / manifest_name

    existing_manifest: dict[str, Any] = {}
    if manifest_path.exists() and not force:
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupted download manifest JSON at {manifest_path}: {exc}") from exc
        _validate_existing_manifest_compatibility(
            existing_manifest,
            grid=g,
            start_date=start_date,
            end_date=end_date,
            granularity=granularity,
            expected_prov_cfg=expected_prov_cfg,
        )

    plan = build_partition_plan(start_date, end_date, granularity=granularity)
    planned_ids = {spec.partition_id for spec in plan}
    existing_parts: dict[str, Any] = dict(existing_manifest.get("partitions", {}))
    if not force:
        unexpected_ids = set(existing_parts.keys()) - planned_ids
        if unexpected_ids:
            raise ValueError(f"Unexpected partitions in existing manifest: {sorted(unexpected_ids)}")

    legacy_upgrade = bool(existing_manifest) and ("provider_config" not in existing_manifest)

    manifest_record: dict[str, Any] = {
        "provider": "open_meteo_era5",
        "provider_config": expected_prov_cfg,
        "grid_config": g.to_dict(),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "granularity": granularity,
        "holdout_2025_accessed": False,
        "partitions": existing_parts,
    }

    downloaded_count = 0
    reused_count = 0
    total_duration_sec = 0.0
    total_compressed_bytes = 0

    for spec in plan:
        part_file = raw_dir / f"era5_{g.grid_height}x{g.grid_width}_{spec.partition_id}.json.gz"
        prev = existing_parts.get(spec.partition_id)
        if not force and prev is not None and prev.get("status") == "completed":
            _verify_raw_partition_before_reuse(
                raw_dir=raw_dir,
                part_file=part_file,
                prev=prev,
                spec=spec,
                grid=g,
                verify_payload_contents=legacy_upgrade,
            )
            reused_count += 1
            total_compressed_bytes += int(part_file.stat().st_size)
            continue

        t0 = time.perf_counter()
        payload, fetch_meta = prov.fetch_json(spec.start_date, spec.end_date, g)
        # Validate spatial orientation, cell uniqueness, hourly continuity, exact date bounds, and finite values
        tensor_f64, ts_utc, elev_hw, conv_meta = open_meteo_payload_to_tensor(
            payload,
            g,
            expected_steps=spec.expected_steps,
            expected_start_date=spec.start_date,
            expected_end_date=spec.end_date,
        )
        del tensor_f64  # free memory immediately after validation

        tmp_file = part_file.with_suffix(f".gz.tmp.{os.getpid()}")
        with gzip.open(tmp_file, "wt", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp_file, part_file)

        sha = _sha256_file(part_file)
        file_bytes = int(part_file.stat().st_size)
        elapsed_sec = time.perf_counter() - t0
        total_duration_sec += elapsed_sec
        total_compressed_bytes += file_bytes
        downloaded_count += 1

        existing_parts[spec.partition_id] = {
            **spec.to_dict(),
            "status": "completed",
            "file_path": str(part_file),
            "file_name": part_file.name,
            "sha256": sha,
            "compressed_bytes": file_bytes,
            "uncompressed_http_bytes": int(fetch_meta.get("response_bytes", 0)),
            "first_timestamp_utc": ts_utc[0].isoformat(),
            "last_timestamp_utc": ts_utc[-1].isoformat(),
            "center_elevation_m": float(elev_hw[g.center_row, g.center_col]),
            "coordinate_verification": conv_meta["coordinate_verification"],
            "download_and_validate_sec": float(elapsed_sec),
        }
        manifest_record["partitions"] = existing_parts
        _write_json_atomic(manifest_path, manifest_record)

    manifest_record["summary"] = {
        "n_partitions_planned": len(plan),
        "n_downloaded_this_run": downloaded_count,
        "n_reused_verified": reused_count,
        "total_compressed_bytes": total_compressed_bytes,
        "download_duration_this_run_sec": float(total_duration_sec),
    }
    _write_json_atomic(manifest_path, manifest_record)
    return manifest_record


def _load_permitted_single_cell_observations(
    *,
    legacy_raw_dir: Path = Path("data/raw"),
    prepared_train_path: Path = Path("data/prepared/train_24h.parquet"),
    prepared_val_path: Path = Path("data/prepared/validation_24h.parquet"),
    years: tuple[int, ...] = (2018,),
) -> tuple[pd.DataFrame, str]:
    """Load permitted single-cell historical observations (never accessing 2025 holdout)."""
    if any(int(y) >= 2025 for y in years):
        raise PermissionError("Forbidden 2025+ year requested in single-cell legacy comparison")

    raw_ready = legacy_raw_dir.exists() and all(
        (legacy_raw_dir / f"{int(y)}-01-01_{int(y)}-12-31.json").exists() for y in years
    )
    if raw_ready:
        legacy_df, _ = load_historical_raw_weather(legacy_raw_dir, years=years)
        legacy_df = legacy_df.copy()
        legacy_df["timestamp"] = pd.to_datetime(legacy_df["timestamp"], utc=True)
        rad = np.deg2rad(np.nan_to_num(legacy_df["wind_direction_10m"].to_numpy(dtype=np.float64), nan=0.0))
        legacy_df["wind_direction_sin"] = np.sin(rad)
        legacy_df["wind_direction_cos"] = np.cos(rad)
        return legacy_df, "legacy_annual_raw_json"

    from earthcast.experiments import validate_input_paths_before_read
    from earthcast.regional.config import CANONICAL_DYNAMIC_CHANNELS

    needed_paths: list[Path] = []
    if any(int(y) <= 2022 for y in years):
        needed_paths.append(prepared_train_path)
    if any(int(y) in (2023, 2024) for y in years):
        needed_paths.append(prepared_val_path)
    if not needed_paths:
        raise ValueError(f"No permitted years provided: {years}")

    validate_input_paths_before_read(
        prepared_train_path,
        prepared_val_path,
        require_canonical_paths=False,
    )
    cols = ["forecast_origin", *CANONICAL_DYNAMIC_CHANNELS]
    frames = [pd.read_parquet(p, columns=cols) for p in needed_paths if p.exists()]
    if not frames:
        raise FileNotFoundError(
            f"Neither raw annual JSONs in {legacy_raw_dir} nor prepared parquets {needed_paths} exist."
        )
    combined = pd.concat(frames, ignore_index=True).rename(columns={"forecast_origin": "timestamp"})
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], utc=True)
    if bool((combined["timestamp"].dt.year >= 2025).any()):
        raise PermissionError("Forbidden 2025+ rows detected in prepared single-cell comparison")
    combined = combined[combined["timestamp"].dt.year.isin([int(y) for y in years])].reset_index(drop=True)
    return combined, "prepared_single_cell_parquet"


def compare_center_cell_with_legacy(
    tensor_f64: np.ndarray,
    timestamps_utc: pd.DatetimeIndex,
    grid: RegionalGridConfig,
    legacy_raw_dir: Path = Path("data/raw"),
    *,
    years: tuple[int, ...] = (2018,),
    prepared_train_path: Path = Path("data/prepared/train_24h.parquet"),
    prepared_val_path: Path = Path("data/prepared/validation_24h.parquet"),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare regional center cell (4,4) against permitted Task 01/02 single-cell observations."""
    from earthcast.regional.config import CANONICAL_DYNAMIC_CHANNELS

    legacy_df, source_kind = _load_permitted_single_cell_observations(
        legacy_raw_dir=legacy_raw_dir,
        prepared_train_path=prepared_train_path,
        prepared_val_path=prepared_val_path,
        years=years,
    )

    center_ts = pd.DataFrame({"timestamp": timestamps_utc})
    for idx, ch in enumerate(CANONICAL_DYNAMIC_CHANNELS):
        center_ts[ch] = grid.extract_center_cell(tensor_f64[:, idx])

    merged = center_ts.merge(legacy_df, on="timestamp", suffixes=("_regional", "_legacy"), how="inner")
    if merged.empty:
        raise ValueError("Zero overlapping UTC timestamps found between regional center cell and legacy observations")

    rows: list[dict[str, Any]] = []
    for var in CANONICAL_DYNAMIC_CHANNELS:
        reg_v = merged[f"{var}_regional"].to_numpy(dtype=np.float64)
        leg_v = merged[f"{var}_legacy"].to_numpy(dtype=np.float64)
        diff = reg_v - leg_v
        abs_diff = np.abs(diff)
        std_r = float(np.std(reg_v))
        std_l = float(np.std(leg_v))
        corr = float(np.corrcoef(reg_v, leg_v)[0, 1]) if std_r > 1e-12 and std_l > 1e-12 else (1.0 if np.allclose(reg_v, leg_v) else 0.0)
        rows.append(
            {
                "variable": var,
                "comparison_source": source_kind,
                "n_matched": int(len(merged)),
                "mae": float(np.mean(abs_diff)),
                "max_abs_diff": float(np.max(abs_diff)),
                "bias_regional_minus_legacy": float(np.mean(diff)),
                "pearson_corr": corr,
            }
        )
    return pd.DataFrame(rows), merged


def run_pilot_acquisition(
    *,
    raw_dir: Path = Path("data/regional/pilot"),
    reports_dir: Path = Path("reports/data/task11"),
    legacy_raw_dir: Path = Path("data/raw"),
    grid: RegionalGridConfig | None = None,
    provider: OpenMeteoRegionalProvider | None = None,
) -> dict[str, Any]:
    """Execute bounded 7-day 9x9 ERA5 pilot (2018-01-01..2018-01-07) and validate vs Task 01 cell."""
    g = grid or RegionalGridConfig()
    pilot_start = date(2018, 1, 1)
    pilot_end = date(2018, 1, 7)

    preflight = build_provider_preflight_summary(g)
    reports_dir.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(reports_dir / "provider-config.json", preflight)

    manifest = download_regional_partitions(
        raw_dir=raw_dir,
        grid=g,
        start_date=pilot_start,
        end_date=pilot_end,
        granularity="single",
        provider=provider,
        manifest_name="pilot-download-manifest.json",
    )
    part_info = next(iter(manifest["partitions"].values()))
    payload = read_raw_partition(Path(part_info["file_path"]))
    tensor_f64, ts_utc, elev_hw, conv_meta = open_meteo_payload_to_tensor(
        payload,
        g,
        expected_steps=168,
    )

    comp_df, _ = compare_center_cell_with_legacy(
        tensor_f64,
        ts_utc,
        g,
        legacy_raw_dir=legacy_raw_dir,
        years=(2018,),
    )
    comp_df.to_csv(reports_dir / "center-cell-comparison.csv", index=False)

    pilot_report = {
        "pilot_period": {"start_date": pilot_start.isoformat(), "end_date": pilot_end.isoformat(), "expected_hours": 168},
        "holdout_2025_accessed": False,
        "provider_consistency": "Open-Meteo models=era5, cell_selection=nearest, elevation=nan x81",
        "grid_shape": [len(ts_utc), 11, g.grid_height, g.grid_width],
        "file_compressed_bytes": part_info["compressed_bytes"],
        "uncompressed_http_bytes": part_info["uncompressed_http_bytes"],
        "download_and_validate_sec": part_info["download_and_validate_sec"],
        "coordinate_verification": conv_meta["coordinate_verification"],
        "center_elevation_m": float(elev_hw[g.center_row, g.center_col]),
        "elevation_explanation": (
            "Task 01 single-cell source used cell_selection='land' with DEM elevation downscaling (53.0 m), "
            "whereas Task 11 regional ERA5 sets cell_selection='nearest' and elevation=nan per point (248.0 m native ERA5 grid cell elevation). "
            "Pressure-level/surface-pressure lapse and temperature lapse explain systematic differences; Task 01 benchmark targets remain untouched."
        ),
        "center_cell_vs_legacy_2018_summary": comp_df.to_dict(orient="records"),
    }
    _write_json_atomic(reports_dir / "acquisition-pilot-report.json", pilot_report)
    return pilot_report
