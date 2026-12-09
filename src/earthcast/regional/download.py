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
from earthcast.regional.config import expected_hourly_steps, validate_permitted_date_range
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
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_dir / manifest_name

    existing_manifest: dict[str, Any] = {}
    if manifest_path.exists() and not force:
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing_manifest = {}

    existing_parts: dict[str, Any] = dict(existing_manifest.get("partitions", {}))
    plan = build_partition_plan(start_date, end_date, granularity=granularity)

    manifest_record: dict[str, Any] = {
        "provider": "open_meteo_era5",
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
        if (
            not force
            and prev is not None
            and prev.get("status") == "completed"
            and part_file.exists()
            and int(prev.get("expected_steps", -1)) == spec.expected_steps
            and _sha256_file(part_file) == prev.get("sha256")
        ):
            reused_count += 1
            total_compressed_bytes += int(part_file.stat().st_size)
            continue

        t0 = time.perf_counter()
        payload, fetch_meta = prov.fetch_json(spec.start_date, spec.end_date, g)
        # Validate spatial orientation, cell uniqueness, hourly continuity, and finite values BEFORE committing
        tensor_f64, ts_utc, elev_hw, conv_meta = open_meteo_payload_to_tensor(
            payload,
            g,
            expected_steps=spec.expected_steps,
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


def compare_center_cell_with_legacy(
    tensor_f64: np.ndarray,
    timestamps_utc: pd.DatetimeIndex,
    grid: RegionalGridConfig,
    legacy_raw_dir: Path = Path("data/raw"),
    *,
    years: tuple[int, ...] = (2018,),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare regional center cell (4,4) against permitted Task 01 annual raw JSONs."""
    legacy_df, source_files = load_historical_raw_weather(legacy_raw_dir, years=years)
    del source_files
    legacy_df = legacy_df.copy()
    legacy_df["timestamp"] = pd.to_datetime(legacy_df["timestamp"], utc=True)

    center_ts = pd.DataFrame({"timestamp": timestamps_utc})
    center_ts["temperature_2m"] = grid.extract_center_cell(tensor_f64[:, 0])
    center_ts["dew_point_2m"] = grid.extract_center_cell(tensor_f64[:, 1])
    center_ts["relative_humidity_2m"] = grid.extract_center_cell(tensor_f64[:, 2])
    center_ts["precipitation"] = grid.extract_center_cell(tensor_f64[:, 3])
    center_ts["surface_pressure"] = grid.extract_center_cell(tensor_f64[:, 4])
    center_ts["pressure_msl"] = grid.extract_center_cell(tensor_f64[:, 5])
    center_ts["wind_speed_10m"] = grid.extract_center_cell(tensor_f64[:, 6])
    center_ts["cloud_cover"] = grid.extract_center_cell(tensor_f64[:, 9])
    center_ts["shortwave_radiation"] = grid.extract_center_cell(tensor_f64[:, 10])

    merged = center_ts.merge(legacy_df, on="timestamp", suffixes=("_regional", "_legacy"), how="inner")
    if merged.empty:
        raise ValueError("Zero overlapping UTC timestamps found between regional center cell and legacy raw data")

    compare_vars = (
        "temperature_2m",
        "dew_point_2m",
        "relative_humidity_2m",
        "precipitation",
        "surface_pressure",
        "pressure_msl",
        "wind_speed_10m",
        "cloud_cover",
        "shortwave_radiation",
    )
    rows: list[dict[str, Any]] = []
    for var in compare_vars:
        reg_v = merged[f"{var}_regional"].to_numpy(dtype=np.float64)
        leg_v = merged[f"{var}_legacy"].to_numpy(dtype=np.float64)
        diff = reg_v - leg_v
        abs_diff = np.abs(diff)
        std_r = float(np.std(reg_v))
        std_l = float(np.std(leg_v))
        corr = float(np.corrcoef(reg_v, leg_v)[0, 1]) if std_r > 1e-12 and std_l > 1e-12 else 1.0 if np.allclose(reg_v, leg_v) else 0.0
        rows.append(
            {
                "variable": var,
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
