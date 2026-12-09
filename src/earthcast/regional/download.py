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
