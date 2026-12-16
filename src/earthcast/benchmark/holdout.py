"""Authorized Stage B 2025 regional acquisition, legacy target verification, causal feature prep, and frozen prediction."""

from __future__ import annotations

import hashlib
import json
import random
import time
import tracemalloc
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import xarray as xr
import zarr

from earthcast.acquisition import API_ENDPOINT, RETRYABLE_STATUS_CODES
from earthcast.benchmark.adapters import run_candidate_inference
from earthcast.benchmark.contracts import (
    EXPECTED_HOLDOUT_ORIGINS,
    EXPECTED_HOLDOUT_TIMESTAMPS,
    HOLDOUT_END_UTC,
    HOLDOUT_FIRST_ORIGIN_UTC,
    HOLDOUT_LAST_ORIGIN_UTC,
    HOLDOUT_START_UTC,
    HoldoutAuthorizationError,
    HoldoutLedgerState,
    TASK16_ARTIFACTS_DIR,
    TASK16_HOLDOUT_CACHE_DIR,
    TASK16_HOLDOUT_RAW_DIR,
    TASK16_HOLDOUT_ZARR_PATH,
    TASK16_LEGACY_2024_RAW,
    TASK16_LEGACY_2025_RAW,
    TASK16_REPORTS_DIR,
    validate_task16_holdout_date_range,
    validate_task16_holdout_timestamps,
)
from earthcast.benchmark.freeze import verify_frozen_holdout_manifest
from earthcast.benchmark_registry import _sha256_file, _write_json
from earthcast.config import HOURLY_VARIABLES
from earthcast.features import build_feature_frame
from earthcast.nn import compute_cyclic_calendar_encoding
from earthcast.regional.config import (
    CANONICAL_DYNAMIC_CHANNELS,
    OPEN_METEO_HOURLY_VARIABLES,
)
from earthcast.regional.spatiotemporal import STATIC_FEATURE_NAMES
from earthcast.regional.conversion import compute_quantization_metrics, wind_direction_deg_to_sin_cos
from earthcast.regional.download import build_partition_plan
from earthcast.regional.grid import RegionalGridConfig
from earthcast.regional.normalization import RegionalChannelNormalizer
from earthcast.regional.storage import compute_full_content_fingerprint, compute_zarr_full_content_fingerprint
from earthcast.regional.temporal import (
    TrainHourlySpatialPCA,
    transform_regional_temporal_representations_frozen,
)


def _update_ledger(reports_dir: Path, state: str, **extra: Any) -> dict[str, Any]:
    ledger_p = reports_dir / "holdout-execution-ledger.json"
    if ledger_p.exists():
        ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    else:
        ledger = {"transitions": []}
    cur = str(ledger.get("state", ""))
    if cur == HoldoutLedgerState.HOLDOUT_COMPLETED and state in {
        HoldoutLedgerState.FROZEN,
        HoldoutLedgerState.DATA_ACQUISITION_STARTED,
    }:
        raise HoldoutAuthorizationError(f"Illegal ledger transition {cur!r} -> {state!r}")
    ledger["state"] = state
    ledger.update(extra)
    ledger["transitions"].append({"state": state, "timestamp_utc": pd.Timestamp.utcnow().isoformat(), **extra})
    _write_json(ledger_p, ledger)
    return ledger


def _task16_open_meteo_payload_to_tensor(
    payload: list[dict[str, Any]] | dict[str, Any],
    grid: RegionalGridConfig,
) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray]:
    """Convert authorized 2025 Open-Meteo 81-point response into (T, 11, 9, 9) float64 tensor."""
    items = [payload] if isinstance(payload, dict) else list(payload)
    if len(items) != grid.n_cells:
        raise ValueError(f"Expected {grid.n_cells} spatial cells, got {len(items)}")
    first_hourly = items[0].get("hourly", {})
    raw_times = first_hourly.get("time", [])
    ts_utc = validate_task16_holdout_timestamps(pd.DatetimeIndex(pd.to_datetime(raw_times, utc=True, format="ISO8601")))
    n_t = len(ts_utc)
    if len(ts_utc) > 1 and not bool((ts_utc[1:] - ts_utc[:-1] == pd.Timedelta(hours=1)).all()):
        raise ValueError("Holdout 2025 timestamps are not continuous hourly UTC.")

    tensor = np.empty((n_t, len(CANONICAL_DYNAMIC_CHANNELS), grid.grid_height, grid.grid_width), dtype=np.float64)
    elev_hw = np.full((grid.grid_height, grid.grid_width), np.nan, dtype=np.float64)
    expected_pts = list(grid.iter_points_row_major())

    for idx, ((row, col, exp_lat, exp_lon), item) in enumerate(zip(expected_pts, items)):
        lat_r = float(item.get("latitude", np.nan))
        lon_r = float(item.get("longitude", np.nan))
        if abs(lat_r - exp_lat) > 0.25 or abs(lon_r - exp_lon) > 0.25:
            raise ValueError(f"Cell {idx} coordinate mismatch: got ({lat_r}, {lon_r}) vs expected ({exp_lat}, {exp_lon})")
        if item.get("elevation") is not None:
            elev_hw[row, col] = float(item["elevation"])
        h = item["hourly"]
        if h.get("time") != raw_times:
            raise ValueError(f"Cell {idx} timestamps differ from cell 0.")
        w_spd = np.asarray(h["wind_speed_10m"], dtype=np.float64)
        w_dir = np.asarray(h["wind_direction_10m"], dtype=np.float64)
        w_sin, w_cos = wind_direction_deg_to_sin_cos(w_dir, w_spd)
        ch_map = {
            "temperature_2m": np.asarray(h["temperature_2m"], dtype=np.float64),
            "dew_point_2m": np.asarray(h["dew_point_2m"], dtype=np.float64),
            "relative_humidity_2m": np.asarray(h["relative_humidity_2m"], dtype=np.float64),
            "precipitation": np.asarray(h["precipitation"], dtype=np.float64),
            "surface_pressure": np.asarray(h["surface_pressure"], dtype=np.float64),
            "pressure_msl": np.asarray(h["pressure_msl"], dtype=np.float64),
            "wind_speed_10m": w_spd,
            "wind_direction_sin": w_sin,
            "wind_direction_cos": w_cos,
            "cloud_cover": np.asarray(h["cloud_cover"], dtype=np.float64),
            "shortwave_radiation": np.asarray(h["shortwave_radiation"], dtype=np.float64),
        }
        for c_idx, cname in enumerate(CANONICAL_DYNAMIC_CHANNELS):
            arr = ch_map[cname]
            if not np.isfinite(arr).all():
                raise ValueError(f"Non-finite values in holdout cell {idx} channel {cname}")
            tensor[:, c_idx, row, col] = arr

    return tensor, ts_utc, elev_hw


def acquire_authorized_regional_holdout_2025(
    *,
    reports_dir: Path = TASK16_REPORTS_DIR,
    raw_dir: Path = TASK16_HOLDOUT_RAW_DIR,
    store_path: Path = TASK16_HOLDOUT_ZARR_PATH,
    require_committed_anchor: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Acquire regional 2025 ERA5 9x9 dataset strictly after frozen manifest verification."""
    manifest, m_sha = verify_frozen_holdout_manifest(reports_dir, require_committed_anchor=require_committed_anchor)
    start_d = date(2025, 1, 1)
    end_d = date(2025, 12, 31)
    validate_task16_holdout_date_range(start_d, end_d)

    _update_ledger(reports_dir, HoldoutLedgerState.DATA_ACQUISITION_STARTED, manifest_sha256=m_sha)
    raw_dir.mkdir(parents=True, exist_ok=True)
    grid = RegionalGridConfig()
    lats, lons = grid.flatten_coordinates()
    import calendar
    from types import SimpleNamespace

    planned = [
        SimpleNamespace(
            partition_id=f"era5_9x9_2025_{m:02d}",
            start_date=date(2025, m, 1),
            end_date=date(2025, m, calendar.monthrange(2025, m)[1]),
        )
        for m in range(1, 13)
    ]

    part_tensors: list[np.ndarray] = []
    part_times: list[pd.DatetimeIndex] = []
    part_records: list[dict[str, Any]] = []
    elev_hw: np.ndarray | None = None

    with httpx.Client(timeout=httpx.Timeout(120.0, connect=30.0), transport=transport) as client:
        for idx, spec in enumerate(planned):
            validate_task16_holdout_date_range(spec.start_date, spec.end_date)
            part_p = raw_dir / f"{spec.partition_id}.json"
            if part_p.exists():
                payload = json.loads(part_p.read_text(encoding="utf-8"))
            else:
                params = {
                    "latitude": ",".join(f"{lat:.6g}" for lat in lats),
                    "longitude": ",".join(f"{lon:.6g}" for lon in lons),
                    "start_date": spec.start_date.isoformat(),
                    "end_date": spec.end_date.isoformat(),
                    "hourly": ",".join(OPEN_METEO_HOURLY_VARIABLES),
                    "models": "era5",
                    "cell_selection": "nearest",
                    "elevation": ",".join(["nan"] * len(lats)),
                    "temperature_unit": "celsius",
                    "wind_speed_unit": "kmh",
                    "precipitation_unit": "mm",
                    "timezone": "UTC",
                }
                payload = None
                for attempt in range(5):
                    if idx > 0 and attempt == 0:
                        time.sleep(0.5)
                    try:
                        resp = client.get(API_ENDPOINT, params=params)
                    except httpx.RequestError as exc:
                        if attempt < 4:
                            time.sleep(2.0 * (2 ** attempt) + random.uniform(0.0, 0.5))
                            continue
                        _update_ledger(reports_dir, HoldoutLedgerState.BLOCKED, reason=f"Open-Meteo network error: {exc}")
                        raise RuntimeError(f"HOLDOUT DATA ACQUISITION BLOCKED: {exc}") from exc
                    if resp.status_code == 200:
                        payload = resp.json()
                        part_p.write_text(json.dumps(payload), encoding="utf-8")
                        break
                    if resp.status_code in RETRYABLE_STATUS_CODES and attempt < 4:
                        ra = resp.headers.get("Retry-After")
                        wait_s = float(ra) if ra and ra.replace(".", "", 1).isdigit() else (2.0 * (2 ** attempt) + random.uniform(0.0, 0.5))
                        if wait_s > 180.0:
                            _update_ledger(reports_dir, HoldoutLedgerState.BLOCKED, reason=f"Open-Meteo HTTP {resp.status_code} Retry-After={wait_s}s")
                            raise RuntimeError(f"HOLDOUT DATA ACQUISITION BLOCKED: HTTP {resp.status_code}, Retry-After={wait_s}s")
                        time.sleep(wait_s + 1.0)
                        continue
                    _update_ledger(reports_dir, HoldoutLedgerState.BLOCKED, reason=f"Open-Meteo HTTP {resp.status_code}: {resp.text[:200]}")
                    raise RuntimeError(f"HOLDOUT DATA ACQUISITION BLOCKED: HTTP {resp.status_code}")
                if payload is None:
                    raise RuntimeError("HOLDOUT DATA ACQUISITION BLOCKED: exhausted retries")

            ten_p, ts_p, el_p = _task16_open_meteo_payload_to_tensor(payload, grid)
            part_tensors.append(ten_p)
            part_times.append(ts_p)
            elev_hw = el_p
            part_records.append({
                "partition_id": spec.partition_id,
                "start_date": spec.start_date.isoformat(),
                "end_date": spec.end_date.isoformat(),
                "steps": len(ts_p),
                "sha256": _sha256_file(part_p),
            })

    full_tensor = np.concatenate(part_tensors, axis=0).astype(np.float32)
    full_ts = validate_task16_holdout_timestamps(pd.DatetimeIndex(np.concatenate([t.asi8 for t in part_times])).tz_localize("UTC") if False else pd.DatetimeIndex(pd.to_datetime(np.concatenate([t.asi8 for t in part_times]), unit="ns", utc=True)))
    if len(full_ts) != EXPECTED_HOLDOUT_TIMESTAMPS:
        raise ValueError(f"Expected {EXPECTED_HOLDOUT_TIMESTAMPS} 2025 hourly steps, got {len(full_ts)}")
    if not bool((full_ts[1:] - full_ts[:-1] == pd.Timedelta(hours=1)).all()):
        raise ValueError("Combined 2025 holdout timestamps contain gaps.")
    if not np.isfinite(full_tensor).all():
        raise ValueError("Non-finite values in assembled 2025 regional tensor.")

    lat_2d, lon_2d = grid.coordinate_mesh()
    elev = np.asarray(elev_hw, dtype=np.float32) if elev_hw is not None else np.full((9, 9), np.nan, dtype=np.float32)
    static_arr = np.stack([lat_2d.astype(np.float32), lon_2d.astype(np.float32), elev], axis=0)

    fp_2025 = compute_full_content_fingerprint(
        weather_source=full_tensor,
        static_array=static_arr,
        timestamps_utc=full_ts,
        grid=grid,
        provider_name="open_meteo_era5",
    )

    store_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_store = store_path.parent / f".tmp_{store_path.name}"
    if tmp_store.exists():
        import shutil
        shutil.rmtree(tmp_store)

    ds_out = xr.Dataset(
        data_vars={
            "weather": (("time", "channel", "y", "x"), full_tensor),
            "static": (("static_channel", "y", "x"), static_arr),
        },
        coords={
            "time": full_ts.tz_localize(None),
            "channel": list(CANONICAL_DYNAMIC_CHANNELS),
            "static_channel": list(STATIC_FEATURE_NAMES),
            "y": np.arange(grid.grid_height, dtype=np.int32),
            "x": np.arange(grid.grid_width, dtype=np.int32),
            "lat": (("y", "x"), lat_2d.astype(np.float64)),
            "lon": (("y", "x"), lon_2d.astype(np.float64)),
        },
        attrs={
            "provider": "open_meteo_era5",
            "model": "era5",
            "grid_config_json": json.dumps(grid.to_dict(), sort_keys=True),
            "is_complete": 1,
            "holdout_year": 2025,
            "full_content_fingerprint_sha256": fp_2025,
            "quantization_report_json": json.dumps(compute_quantization_metrics(full_tensor.astype(np.float64)), sort_keys=True),
        },
    )
    ds_out.to_zarr(tmp_store, mode="w", zarr_format=2, consolidated=True)
    if store_path.exists():
        import shutil
        shutil.rmtree(store_path)
    tmp_store.rename(store_path)
    with xr.open_zarr(store_path, consolidated=True) as ds_chk:
        zarr_fp = compute_full_content_fingerprint(
            weather_source=np.asarray(ds_chk["weather"].values, dtype=np.float32),
            static_array=np.asarray(ds_chk["static"].values, dtype=np.float32),
            timestamps_utc=pd.DatetimeIndex(pd.to_datetime(ds_chk["time"].values, utc=True)),
            grid=grid,
            latitudes=np.asarray(ds_chk["lat"].values, dtype=np.float64)[:, 0],
            longitudes=np.asarray(ds_chk["lon"].values, dtype=np.float64)[0, :],
            provider_name="open_meteo_era5",
            channel_names=tuple(str(c) for c in ds_chk["channel"].values),
            static_channel_names=tuple(str(c) for c in ds_chk["static_channel"].values),
        )

    acq_manifest = {
        "provider": "open_meteo_era5",
        "model": "era5",
        "cell_selection": "nearest",
        "elevation_downscaling": "disabled (nan)",
        "timezone": "UTC",
        "grid_center": {"latitude": grid.center_lat, "longitude": grid.center_lon},
        "shape": [int(d) for d in full_tensor.shape],
        "partitions": part_records,
        "store_path": str(store_path),
        "full_content_fingerprint_sha256": fp_2025,
        "zarr_verified_fingerprint_sha256": zarr_fp,
    }
    _write_json(reports_dir / "holdout-acquisition-manifest.json", acq_manifest)
    _write_json(
        reports_dir / "holdout-dataset-manifest.json",
        {
            "store_path": str(store_path),
            "start_utc": str(full_ts[0]),
            "end_utc": str(full_ts[-1]),
            "n_timestamps": len(full_ts),
            "shape_dynamic": [int(d) for d in full_tensor.shape],
            "shape_static": [int(d) for d in static_arr.shape],
            "channels": list(CANONICAL_DYNAMIC_CHANNELS),
            "fingerprint_2025_sha256": zarr_fp,
            "original_2015_2024_sha256_preserved": manifest["preprocessing_identities"]["regional_2015_2024_sha256"],
        },
    )
    _write_json(
        reports_dir / "holdout-data-quality-report.json",
        {
            "n_timestamps": len(full_ts),
            "n_cells": 81,
            "finite_dynamic": bool(np.isfinite(full_tensor).all()),
            "min_temp_c": float(np.min(full_tensor[:, 0])),
            "max_temp_c": float(np.max(full_tensor[:, 0])),
            "max_precip_mm": float(np.max(full_tensor[:, 3])),
            "continuous_hourly": True,
            "unique_timestamps": bool(full_ts.is_unique),
        },
    )
    _update_ledger(reports_dir, HoldoutLedgerState.DATA_VALIDATED, holdout_zarr_sha256=zarr_fp)
    return acq_manifest


def _load_legacy_raw_json_df(path: Path) -> tuple[pd.DataFrame, float]:
    d = json.loads(path.read_text(encoding="utf-8"))
    h = d["hourly"]
    t_raw = h["time"]
    ts = (
        pd.to_datetime(t_raw, unit="s", utc=True)
        if len(t_raw) > 0 and isinstance(t_raw[0], (int, float))
        else pd.to_datetime(t_raw, utc=True, format="ISO8601")
    )
    df = pd.DataFrame({"timestamp": ts})
    for spec in HOURLY_VARIABLES:
        df[spec.api_name] = pd.to_numeric(h[spec.api_name], errors="raise").astype(np.float64)
    return df, float(d.get("elevation", np.nan))


def prepare_holdout_features_2025(
    *,
    reports_dir: Path = TASK16_REPORTS_DIR,
    cache_dir: Path = TASK16_HOLDOUT_CACHE_DIR,
    store_2025_path: Path = TASK16_HOLDOUT_ZARR_PATH,
    store_2024_path: Path = Path("data/regional/era5_9x9_2015_2024.zarr"),
    require_committed_anchor: bool = True,
) -> dict[str, Any]:
    """Build strictly causal 2025 legacy & regional/spatiotemporal features with zero fitting."""
    manifest, _ = verify_frozen_holdout_manifest(reports_dir, require_committed_anchor=require_committed_anchor)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load ONLY 2024 tail + 2025 raw legacy JSONs (never reading 2015-2023 raw files or test_24h.parquet)
    if not TASK16_LEGACY_2024_RAW.exists() or not TASK16_LEGACY_2025_RAW.exists():
        raise FileNotFoundError("Missing canonical legacy raw 2024/2025 JSON source.")
    df24, elev24 = _load_legacy_raw_json_df(TASK16_LEGACY_2024_RAW)
    df25, elev25 = _load_legacy_raw_json_df(TASK16_LEGACY_2025_RAW)
    df24_tail = df24.iloc[-336:].copy()  # 14 days warmup for 168h rolling/lags
    df_leg = pd.concat([df24_tail, df25], axis=0, ignore_index=True)

    feat_df = build_feature_frame(df_leg)
    ts_orig = pd.DatetimeIndex(pd.to_datetime(feat_df["forecast_origin"], utc=True))
    mask_2025 = (ts_orig >= HOLDOUT_FIRST_ORIGIN_UTC) & (ts_orig <= HOLDOUT_LAST_ORIGIN_UTC)
    feat_25 = feat_df.loc[mask_2025].reset_index(drop=True)
    if len(feat_25) != EXPECTED_HOLDOUT_ORIGINS:
        raise ValueError(f"Expected {EXPECTED_HOLDOUT_ORIGINS} 2025 origins, got {len(feat_25)}")

    # Exact canonical binary target: sum(P(t+1h..t+24h)) >= 1.0 mm
    p_series = df_leg.set_index("timestamp")["precipitation"]
    origins_25 = pd.DatetimeIndex(pd.to_datetime(feat_25["forecast_origin"], utc=True))
    rain_sums = np.array(
        [float(p_series.loc[t + pd.Timedelta(hours=1) : t + pd.Timedelta(hours=24)].sum()) for t in origins_25],
        dtype=np.float64,
    )
    y_reg_25 = feat_25["target_temperature_24h"].to_numpy(dtype=np.float64)
    y_cls_25 = (rain_sums >= 1.0).astype(np.int64)
    legacy_temp_now = feat_25["temperature_2m"].to_numpy(dtype=np.float64)

    # 2. Load 2024 regional tail (last 168 hours) + 2025 regional Zarr (8760 hours) -> 8928 continuous hours
    if not store_2025_path.exists():
        raise FileNotFoundError(f"Missing authorized 2025 regional store at {store_2025_path}")
    ds24_xr = xr.open_zarr(store_2024_path, consolidated=True)
    ds25_xr = xr.open_zarr(store_2025_path, consolidated=True)
    ctx_hours = 168
    w24_tail = np.asarray(ds24_xr["weather"].isel(time=slice(-ctx_hours, None)).values, dtype=np.float32)
    t24_tail = pd.DatetimeIndex(pd.to_datetime(ds24_xr["time"].isel(time=slice(-ctx_hours, None)).values, utc=True))
    w25_all = np.asarray(ds25_xr["weather"].values, dtype=np.float32)
    t25_all = pd.DatetimeIndex(pd.to_datetime(ds25_xr["time"].values, utc=True))

    w_comb = np.concatenate([w24_tail, w25_all], axis=0)
    t_comb = t24_tail.append(t25_all)

    # Restore frozen preprocessing (ZERO fitting on 2025!)
    prep_p = Path("artifacts/modeling/task15/preprocessing_state.json")
    prep = json.loads(prep_p.read_text(encoding="utf-8"))
    if _sha256_file(prep_p) != manifest["preprocessing_identities"]["preprocessing_state_sha256"]:
        raise ValueError("Frozen Task 15 preprocessing_state.json checksum mismatch!")

    from earthcast.regional.config import CANONICAL_DYNAMIC_CHANNELS
    from earthcast.regional.temporal import (
        REGIONAL_SUMMARY_FEATURES,
        SequenceFeatureScaler,
        TrainHourlySpatialPCA,
        compute_hourly_regional_summary,
    )

    norm_obj = RegionalChannelNormalizer.from_dict(prep["regional_normalizer"])
    w_std_comb = np.ascontiguousarray(norm_obj.transform(w_comb, channel_axis=1, dtype=np.float32))
    static_scaled = np.ascontiguousarray(
        np.load(Path("data/regional/spatiotemporal_cache/static_scaled.npy"), allow_pickle=False), dtype=np.float32
    )
    cal_hourly = compute_cyclic_calendar_encoding(t_comb)

    # Restore SequenceFeatureScaler & TrainHourlySpatialPCA ONLY from serialized state (block historical refit)
    if "temporal_scaler_state" not in prep or "temporal_pca_state" not in prep:
        raise HoldoutAuthorizationError(
            "Frozen Task 15 preprocessing_state.json lacks serialized temporal_scaler_state / temporal_pca_state; "
            "re-execution of prepare_holdout_features_2025 is blocked to preserve zero-fit integrity."
        )
    train_cut = pd.Timestamp("2023-01-01T00:00:00Z")
    train_mask_24 = np.asarray(t24_all < train_cut, dtype=bool)
    w24_train = np.asarray(ds24_xr["weather"].isel(time=train_mask_24).values, dtype=np.float32)
    train_all_true = np.ones(w24_train.shape[0], dtype=bool)
    raw_sum_train = compute_hourly_regional_summary(w24_train, channel_names=CANONICAL_DYNAMIC_CHANNELS)
    sum_scaler = SequenceFeatureScaler(feature_names=REGIONAL_SUMMARY_FEATURES)
    sum_scaler.fit_hourly(raw_sum_train, train_all_true, dataset_fingerprint=str(ds24_xr.attrs["full_content_fingerprint_sha256"]))
    w24_train_std = np.ascontiguousarray(norm_obj.transform(w24_train, channel_axis=1, dtype=np.float32))
    _, _, h, w = w_std_comb.shape
    cy, cx = h // 2, w // 2
    pca_proj = TrainHourlySpatialPCA(n_components=16)
    pca_proj.fit_transform_hourly(w24_train_std[:, :, cy - 1 : cy + 2, cx - 1 : cx + 2], train_all_true)
    tcache_meta = json.loads(Path("data/regional/temporal_cache/metadata.json").read_text(encoding="utf-8"))
    if pca_proj.state_fingerprint() != tcache_meta["pca_state_fingerprint"]:
        raise ValueError("Restored TrainHourlySpatialPCA fingerprint mismatch vs temporal_cache/metadata.json!")

    center_11 = np.ascontiguousarray(w_std_comb[:, :, cy, cx], dtype=np.float32)
    raw_sum_comb = compute_hourly_regional_summary(w_comb, channel_names=CANONICAL_DYNAMIC_CHANNELS)
    summary_26 = np.ascontiguousarray(sum_scaler.transform(raw_sum_comb, dtype=np.float32), dtype=np.float32)
    center_plus_summary_37 = np.ascontiguousarray(np.concatenate([center_11, summary_26], axis=1), dtype=np.float32)
    spatial_pca_16 = np.ascontiguousarray(
        pca_proj.transform_hourly(w_std_comb[:, :, cy - 1 : cy + 2, cx - 1 : cx + 2]), dtype=np.float32
    )
    temp_reps = {
        "center_11": center_11,
        "regional_summary_26": summary_26,
        "center_plus_summary_37": center_plus_summary_37,
        "spatial_pca_16": spatial_pca_16,
    }

    origin_pos = np.arange(ctx_hours, ctx_hours + EXPECTED_HOLDOUT_ORIGINS, dtype=np.int64)
    if not bool((t_comb[origin_pos] == origins_25).all()):
        raise ValueError("Timestamp alignment mismatch between regional holdout and legacy 2025 origins!")

    # Persist causal holdout arrays cleanly (inputs & targets separate)
    feat_25.to_parquet(cache_dir / "legacy_140f_2025.parquet", index=False)
    np.save(cache_dir / "hourly_weather_std_comb.npy", w_std_comb, allow_pickle=False)
    np.save(cache_dir / "static_scaled.npy", static_scaled, allow_pickle=False)
    np.save(cache_dir / "cal_hourly.npy", cal_hourly, allow_pickle=False)
    np.save(cache_dir / "origin_pos.npy", origin_pos, allow_pickle=False)
    np.save(cache_dir / "center_11.npy", temp_reps["center_11"], allow_pickle=False)
    np.save(cache_dir / "regional_summary_26.npy", temp_reps["regional_summary_26"], allow_pickle=False)
    np.save(cache_dir / "center_plus_summary_37.npy", temp_reps["center_plus_summary_37"], allow_pickle=False)
    np.save(cache_dir / "spatial_pca_16.npy", temp_reps["spatial_pca_16"], allow_pickle=False)
    np.savez(
        cache_dir / "targets_2025.npz",
        y_reg=y_reg_25,
        y_cls=y_cls_25,
        rain_sums=rain_sums,
        legacy_temp_now=legacy_temp_now,
        origins_ns=origins_25.asi8,
        valid_ns=(origins_25 + pd.Timedelta(hours=24)).asi8,
    )

    align_report = {
        "n_origins": EXPECTED_HOLDOUT_ORIGINS,
        "first_origin_utc": str(origins_25[0]),
        "last_origin_utc": str(origins_25[-1]),
        "first_valid_utc": str(origins_25[0] + pd.Timedelta(hours=24)),
        "last_valid_utc": str(origins_25[-1] + pd.Timedelta(hours=24)),
        "legacy_elevation_2024": elev24,
        "legacy_elevation_2025": elev25,
        "historical_context_hours_from_2024": ctx_hours,
        "target_regression": "target_temperature_24h",
        "target_classification": "sum(precipitation[t+1h:t+24h]) >= 1.0 mm",
        "positive_origins_count": int(np.sum(y_cls_25 == 1)),
        "positive_prevalence": float(np.mean(y_cls_25)),
        "legacy_raw_2025_sha256": _sha256_file(TASK16_LEGACY_2025_RAW),
    }
    _write_json(reports_dir / "holdout-target-alignment.json", align_report)
    _write_json(
        reports_dir / "holdout-feature-manifest.json",
        {
            "n_origins": EXPECTED_HOLDOUT_ORIGINS,
            "zero_fitting_performed": True,
            "preprocessing_state_sha256": manifest["preprocessing_identities"]["preprocessing_state_sha256"],
            "cache_dir": str(cache_dir),
            "targets_npz_sha256": _sha256_file(cache_dir / "targets_2025.npz"),
        },
    )
    return align_report


def predict_holdout_2025(
    *,
    reports_dir: Path = TASK16_REPORTS_DIR,
    artifacts_dir: Path = TASK16_ARTIFACTS_DIR,
    cache_dir: Path = TASK16_HOLDOUT_CACHE_DIR,
    require_committed_anchor: bool = True,
) -> dict[str, Any]:
    """Generate and persist frozen 2025 predictions without accessing target labels or fitting."""
    manifest, m_sha = verify_frozen_holdout_manifest(reports_dir, require_committed_anchor=require_committed_anchor)
    feat_25 = pd.read_parquet(cache_dir / "legacy_140f_2025.parquet")
    w_std_comb = np.load(cache_dir / "hourly_weather_std_comb.npy", allow_pickle=False)
    static_scaled = np.load(cache_dir / "static_scaled.npy", allow_pickle=False)
    cal_hourly = np.load(cache_dir / "cal_hourly.npy", allow_pickle=False)
    origin_pos = np.load(cache_dir / "origin_pos.npy", allow_pickle=False)
    t_reps = {
        "center_11": np.load(cache_dir / "center_11.npy", allow_pickle=False),
        "regional_summary_26": np.load(cache_dir / "regional_summary_26.npy", allow_pickle=False),
        "center_plus_summary_37": np.load(cache_dir / "center_plus_summary_37.npy", allow_pickle=False),
        "spatial_pca_16": np.load(cache_dir / "spatial_pca_16.npy", allow_pickle=False),
    }

    origins = pd.DatetimeIndex(pd.to_datetime(feat_25["forecast_origin"], utc=True)).to_numpy()
    valid_ts = pd.DatetimeIndex(pd.to_datetime(feat_25["target_timestamp"], utc=True)).to_numpy()
    legacy_temp_now = feat_25["temperature_2m"].to_numpy(dtype=np.float64)

    # Frozen Task 15 tabular standardizers & exact persisted feature orderings
    from earthcast.preprocessing import Standardizer

    prep15 = json.loads(Path("artifacts/modeling/task15/preprocessing_state.json").read_text(encoding="utf-8"))
    sc19 = Standardizer.from_state(prep15["tabular"]["sc19"])
    sc87 = Standardizer.from_state(prep15["tabular"]["sc87"])
    sc140 = Standardizer.from_state(prep15["tabular"]["sc140"])
    b19_cols = list(sc19.feature_names_in_)
    c87_cols = list(sc87.feature_names_in_)
    d140_cols = list(sc140.feature_names_in_)
    x_tab_reps = {
        "B_19": np.ascontiguousarray(sc19.transform(feat_25[b19_cols].to_numpy(dtype=np.float64)), dtype=np.float32),
        "C_87": np.ascontiguousarray(sc87.transform(feat_25[c87_cols].to_numpy(dtype=np.float64)), dtype=np.float32),
        "D_140": np.ascontiguousarray(sc140.transform(feat_25[d140_cols].to_numpy(dtype=np.float64)), dtype=np.float32),
    }
    df_140 = feat_25[d140_cols]

    forbidden_cols = {"target_temperature_24h", "target_rain_24h"} & set(feat_25.columns)
    if forbidden_cols:
        raise ValueError(f"Holdout prediction input cache must not contain target columns: {sorted(forbidden_cols)}")

    # Reload frozen executable registry (NEVER reconstruct during holdout!)
    from earthcast.benchmark.registry import build_and_audit_candidate_registry
    reg_full = build_and_audit_candidate_registry(artifacts_root=artifacts_dir, reconstruct_missing=False)
    reg_map = {c["model_id"]: c for c in reg_full["candidates"] if c["eligible"]}

    eligible_ids = list(manifest["eligible_candidate_ids"])
    base_ids = [mid for mid in eligible_ids if reg_map[mid]["adapter_type"] != "frozen_ensemble"]
    ens_ids = [mid for mid in eligible_ids if reg_map[mid]["adapter_type"] == "frozen_ensemble"]

    preds_by_id: dict[str, Any] = {}
    perf_rows: list[dict[str, Any]] = []
    pred_hashes: dict[str, str] = {}

    for mid in base_ids + ens_ids:
        cand = reg_map[mid]
        m_entry = manifest["candidates"][mid]
        exp_w = m_entry["weights_sha256"]
        if exp_w is not None and cand.get("weights_sha256") != exp_w:
            raise ValueError(f"Checkpoint tampering detected for {mid}: disk SHA != manifest SHA!")
        exp_m = m_entry.get("metadata_sha256")
        if exp_m is not None and cand.get("metadata_sha256") != exp_m:
            raise ValueError(f"Metadata tampering detected for {mid}: disk SHA != manifest SHA!")
        if m_entry.get("threshold_2023") is not None and cand.get("threshold_2023") != m_entry.get("threshold_2023"):
            raise ValueError(f"Threshold tampering detected for {mid}: {cand.get('threshold_2023')} != {m_entry.get('threshold_2023')}")
        is_ens = cand["adapter_type"] == "frozen_ensemble"

        tracemalloc.start()
        fr, perf = run_candidate_inference(
            cand,
            origins=origins,
            valid_timestamps=valid_ts,
            legacy_temp_now=legacy_temp_now,
            x_tab_reps=x_tab_reps,
            x_raw_140_df=df_140,
            temporal_reps=t_reps,
            cal_hourly=cal_hourly,
            hourly_weather_std=w_std_comb,
            static_scaled=static_scaled,
            origin_pos=origin_pos,
            component_results=preds_by_id if is_ens else None,
        )
        _, tm_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        preds_by_id[mid] = fr
        pred_hashes[mid] = hashlib.sha256(np.ascontiguousarray(fr.predictions, dtype=np.float64).tobytes()).hexdigest()
        wp = Path(cand["weights_path"])
        art_kb = float(wp.stat().st_size / 1024.0) if wp.exists() else 0.0
        perf_rows.append({
            "model_id": mid,
            "task": cand["task"],
            "original_task": cand["original_task"],
            "parameter_count": cand.get("parameter_count"),
            "artifact_size_kb": art_kb,
            "load_sec": perf["load_sec"],
            "infer_ms_per_1k": perf["infer_ms_per_1k"],
            "infer_ms_single": perf["infer_ms_single"],
            "tracemalloc_peak_mib": float(tm_peak / (1024.0**2)),
            "lookback_hours": cand["lookback_hours"],
            "input_representation": cand["input_representation"],
        })

    pred_dir = artifacts_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_npz = pred_dir / "holdout_2025_predictions.npz"
    np.savez(pred_npz, **{mid: fr.predictions for mid, fr in preds_by_id.items()})
    npz_sha = _sha256_file(pred_npz)

    origins_sha = hashlib.sha256(np.ascontiguousarray(origins.astype("datetime64[ns]").view(np.int64)).tobytes()).hexdigest()
    valid_sha = hashlib.sha256(np.ascontiguousarray(valid_ts.astype("datetime64[ns]").view(np.int64)).tobytes()).hexdigest()
    input_cache_sha = _sha256_file(cache_dir / "legacy_140f_2025.parquet")

    pd.DataFrame(perf_rows).to_csv(reports_dir / "inference-benchmark.csv", index=False)
    pred_manifest = {
        "manifest_sha256": m_sha,
        "predictions_npz": str(pred_npz),
        "predictions_npz_sha256": npz_sha,
        "n_origins": EXPECTED_HOLDOUT_ORIGINS,
        "origins_sha256": origins_sha,
        "valid_timestamps_sha256": valid_sha,
        "input_cache_sha256": input_cache_sha,
        "model_prediction_sha256": pred_hashes,
        "zero_fitting_performed": True,
    }
    _write_json(reports_dir / "holdout-prediction-manifest.json", pred_manifest)
    _update_ledger(reports_dir, HoldoutLedgerState.PREDICTIONS_COMPLETED, predictions_npz_sha256=npz_sha)
    return pred_manifest
