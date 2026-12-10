"""Training-period regional exploratory data analysis, spatial diagnostics, and loader benchmarks."""

from __future__ import annotations

import json
import os
import platform
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.regional.config import (
    CANONICAL_DYNAMIC_CHANNELS,
    CHANNEL_UNITS,
    PARTITION_RANGES_UTC,
    SUPPORTED_LOOKBACK_HOURS,
    validate_permitted_timestamps,
)
from earthcast.regional.dataset import (
    NumPyBatchIterator,
    RegionalWeatherDataset,
    TorchRegionalDataset,
    create_pytorch_dataloader,
)
from earthcast.regional.download import compare_center_cell_with_legacy
from earthcast.regional.grid import RegionalGridConfig, haversine_distance_km
from earthcast.regional.normalization import RegionalChannelNormalizer
from earthcast.regional.storage import open_regional_zarr_arrays
from earthcast.regional.windows import (
    SpatiotemporalWindowIndex,
    build_target_alignment_summary,
    load_trusted_aligned_targets,
)


def _streaming_correlation_to_center(arr: np.ndarray, ch_idx: int, center_row: int, center_col: int) -> np.ndarray:
    """Compute Pearson correlation of every grid cell with center cell across axis 0."""
    x = np.asarray(arr[:, ch_idx, :, :], dtype=np.float64)
    c = x[:, center_row, center_col][:, None, None]
    x_mean = np.mean(x, axis=0)
    c_mean = float(np.mean(c))
    xc = x - x_mean[None, :, :]
    cc = c - c_mean
    num = np.sum(xc * cc, axis=0)
    den = np.sqrt(np.sum(xc ** 2, axis=0) * float(np.sum(cc ** 2)))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(den > 1e-12, num / den, 0.0)
    corr[center_row, center_col] = 1.0
    return corr


def run_regional_eda(
    *,
    store_path: Path,
    reports_dir: Path,
    grid: RegionalGridConfig | None = None,
    legacy_raw_dir: Path = Path("data/raw"),
    require_canonical_paths: bool = True,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Execute training-period regional exploratory and spatial feature analysis."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    weather_arr, static_arr, ts_utc, attrs = open_regional_zarr_arrays(store_path, allow_partial=allow_partial)
    validate_permitted_timestamps(ts_utc)
    g = grid or RegionalGridConfig.from_dict(json.loads(attrs["grid_config_json"]))

    train_start, train_end = PARTITION_RANGES_UTC["train"]
    ts_u = ts_utc.tz_convert("UTC")
    tr_mask = (ts_u >= train_start) & (ts_u <= train_end)
    tr_idx = np.flatnonzero(tr_mask)
    if len(tr_idx) == 0:
        raise ValueError("No training observations (2015-2022) available in regional Zarr store for EDA")

    # Load training slice only (70,128 x 11 x 9 x 9 float32 ~ 249 MB)
    tr_start_i, tr_end_i = int(tr_idx[0]), int(tr_idx[-1]) + 1
    tr_data = np.asarray(weather_arr[tr_start_i:tr_end_i], dtype=np.float32)
    tr_ts = ts_u[tr_start_i:tr_end_i]
    tr_years = len(np.unique(tr_ts.year))
    years_factor = max(1.0, len(tr_ts) / 8766.0)

    static_np = np.asarray(static_arr[:], dtype=np.float32) if static_arr is not None else None
    elev_hw = static_np[2].astype(np.float64) if static_np is not None else np.full((g.grid_height, g.grid_width), np.nan)

    ch_i = {ch: i for i, ch in enumerate(CANONICAL_DYNAMIC_CHANNELS)}

    # A. Spatial summary maps (strictly 2015-2022 training period)
    temp_tr = tr_data[:, ch_i["temperature_2m"]].astype(np.float64)
    rh_tr = tr_data[:, ch_i["relative_humidity_2m"]].astype(np.float64)
    precip_tr = tr_data[:, ch_i["precipitation"]].astype(np.float64)
    sp_tr = tr_data[:, ch_i["surface_pressure"]].astype(np.float64)
    wspd_tr = tr_data[:, ch_i["wind_speed_10m"]].astype(np.float64)
    cld_tr = tr_data[:, ch_i["cloud_cover"]].astype(np.float64)
    rad_tr = tr_data[:, ch_i["shortwave_radiation"]].astype(np.float64)

    spatial_maps = {
        "mean_temperature_2m": np.mean(temp_tr, axis=0),
        "std_temperature_2m": np.std(temp_tr, axis=0),
        "annual_precipitation_mm": np.sum(precip_tr, axis=0) / years_factor,
        "mean_relative_humidity_2m": np.mean(rh_tr, axis=0),
        "mean_wind_speed_10m": np.mean(wspd_tr, axis=0),
        "mean_cloud_cover": np.mean(cld_tr, axis=0),
        "mean_surface_pressure": np.mean(sp_tr, axis=0),
        "mean_shortwave_radiation": np.mean(rad_tr, axis=0),
        "elevation_m": elev_hw,
    }

    # Cell-level table
    cell_rows: list[dict[str, Any]] = []
    for r, c, lat, lon in g.iter_points_row_major():
        cell_rows.append(
            {
                "row": r,
                "col": c,
                "latitude": lat,
                "longitude": lon,
                "elevation_m": float(elev_hw[r, c]),
                "mean_temp_c": float(spatial_maps["mean_temperature_2m"][r, c]),
                "std_temp_c": float(spatial_maps["std_temperature_2m"][r, c]),
                "annual_precip_mm": float(spatial_maps["annual_precipitation_mm"][r, c]),
                "mean_rh_pct": float(spatial_maps["mean_relative_humidity_2m"][r, c]),
                "mean_wind_kmh": float(spatial_maps["mean_wind_speed_10m"][r, c]),
                "mean_cloud_pct": float(spatial_maps["mean_cloud_cover"][r, c]),
                "mean_sp_hpa": float(spatial_maps["mean_surface_pressure"][r, c]),
                "mean_rad_wm2": float(spatial_maps["mean_shortwave_radiation"][r, c]),
            }
        )
    pd.DataFrame(cell_rows).to_csv(reports_dir / "regional-eda-cells.csv", index=False)

    # B. Seasonal spatial maps (DJF, MAM, JJA, SON)
    months = tr_ts.month.to_numpy()
    seasons = {
        "DJF": np.isin(months, [12, 1, 2]),
        "MAM": np.isin(months, [3, 4, 5]),
        "JJA": np.isin(months, [6, 7, 8]),
        "SON": np.isin(months, [9, 10, 11]),
    }
    seasonal_temp: dict[str, np.ndarray] = {}
    seasonal_precip_daily: dict[str, np.ndarray] = {}
    for s_name, s_mask in seasons.items():
        if np.any(s_mask):
            seasonal_temp[s_name] = np.mean(temp_tr[s_mask], axis=0)
            seasonal_precip_daily[s_name] = np.mean(precip_tr[s_mask], axis=0) * 24.0
        else:
            seasonal_temp[s_name] = np.full((g.grid_height, g.grid_width), np.nan)
            seasonal_precip_daily[s_name] = np.full((g.grid_height, g.grid_width), np.nan)

    # C. Spatial dependencies & distance decay
    corr_temp_center = _streaming_correlation_to_center(tr_data, ch_i["temperature_2m"], g.center_row, g.center_col)
    corr_precip_center = _streaming_correlation_to_center(tr_data, ch_i["precipitation"], g.center_row, g.center_col)
    corr_rh_center = _streaming_correlation_to_center(tr_data, ch_i["relative_humidity_2m"], g.center_row, g.center_col)
    corr_sp_center = _streaming_correlation_to_center(tr_data, ch_i["surface_pressure"], g.center_row, g.center_col)

    dist_rows: list[dict[str, Any]] = []
    for r, c, lat, lon in g.iter_points_row_major():
        d_km = float(haversine_distance_km(g.center_lat, g.center_lon, lat, lon))
        dist_rows.append(
            {
                "row": r,
                "col": c,
                "latitude": lat,
                "longitude": lon,
                "distance_from_center_km": d_km,
                "corr_temp": float(corr_temp_center[r, c]),
                "corr_precip": float(corr_precip_center[r, c]),
                "corr_rh": float(corr_rh_center[r, c]),
                "corr_sp": float(corr_sp_center[r, c]),
            }
        )
    dist_df = pd.DataFrame(dist_rows).sort_values("distance_from_center_km").reset_index(drop=True)
    dist_df.to_csv(reports_dir / "spatial-correlations.csv", index=False)

    # D. Physical spatial gradients & regional variability beyond center cell (Section 21)
    dy_km, dx_km = g.physical_grid_spacing_km()
    ns_extent_100km = ((g.grid_height - 1) * dy_km) / 100.0
    ew_extent_100km = ((g.grid_width - 1) * dx_km) / 100.0

    # North-minus-south & East-minus-west per hour
    temp_ns_grad = (temp_tr[:, 0, :].mean(axis=1) - temp_tr[:, -1, :].mean(axis=1)) / ns_extent_100km
    temp_ew_grad = (temp_tr[:, :, -1].mean(axis=1) - temp_tr[:, :, 0].mean(axis=1)) / ew_extent_100km
    sp_ns_grad = (sp_tr[:, 0, :].mean(axis=1) - sp_tr[:, -1, :].mean(axis=1)) / ns_extent_100km
    sp_ew_grad = (sp_tr[:, :, -1].mean(axis=1) - sp_tr[:, :, 0].mean(axis=1)) / ew_extent_100km
    rh_ns_grad = (rh_tr[:, 0, :].mean(axis=1) - rh_tr[:, -1, :].mean(axis=1)) / ns_extent_100km

    temp_reg_mean = temp_tr.mean(axis=(1, 2))
    temp_center_minus_reg = temp_tr[:, g.center_row, g.center_col] - temp_reg_mean
    precip_cov_frac = np.mean(precip_tr >= 0.1, axis=(1, 2))

    # Near-zero-elevation vs elevated cell diagnostics (fractional CDS land-sea mask is unavailable)
    near_zero_elev_mask = np.isfinite(elev_hw) & (elev_hw <= 0.5)
    elevated_mask = np.isfinite(elev_hw) & (elev_hw > 0.5)
    elev_temp_corr = float(np.corrcoef(elev_hw.ravel(), spatial_maps["mean_temperature_2m"].ravel())[0, 1]) if np.std(elev_hw) > 1e-6 else 0.0

    # E. Training-only target-conditioned precipitation precursor patterns + concrete event sequence
    tr_targets_df, _ = load_trusted_aligned_targets(
        split="train",
        include_tabular=False,
        require_canonical_paths=require_canonical_paths,
    )
    ts_map = {t: i for i, t in enumerate(tr_ts)}
    tr_origins = pd.DatetimeIndex(tr_targets_df["forecast_origin"]).tz_convert("UTC")
    tr_in_store = np.array([t in ts_map for t in tr_origins], dtype=bool)
    tr_targets_matched = tr_targets_df.loc[tr_in_store].reset_index(drop=True)
    aligned_idx = np.array([ts_map[t] for t in tr_origins[tr_in_store]], dtype=np.int64)
    y_rain = tr_targets_matched["target_rain_24h"].to_numpy(dtype=np.int64)
    pos_pos = aligned_idx[y_rain == 1]
    neg_pos = aligned_idx[y_rain == 0]

    precursor_stats = {
        "pos_count": int(len(pos_pos)),
        "neg_count": int(len(neg_pos)),
        "pos_mean_regional_precip_mmh_at_t": float(np.mean(precip_tr[pos_pos])) if len(pos_pos) else 0.0,
        "neg_mean_regional_precip_mmh_at_t": float(np.mean(precip_tr[neg_pos])) if len(neg_pos) else 0.0,
        "pos_mean_coverage_ge_0_1mm_at_t": float(np.mean(precip_cov_frac[pos_pos])) if len(pos_pos) else 0.0,
        "neg_mean_coverage_ge_0_1mm_at_t": float(np.mean(precip_cov_frac[neg_pos])) if len(neg_pos) else 0.0,
    }

    # Select real representative training snapshots: max regional precip hour (with t >= 15 for sequence) & max temperature hour
    valid_seq_slice = precip_tr[15:]
    best_precip_rel = int(np.argmax(valid_seq_slice.mean(axis=(1, 2)))) + 15
    best_temp_idx = int(np.argmax(temp_tr[:, g.center_row, g.center_col]))
    best_cold_idx = int(np.argmin(temp_tr[:, g.center_row, g.center_col]))

    seq_offsets = [-15, -12, -9, -6, -3, 0]
    precip_sequence = [
        {
            "offset_h": off,
            "timestamp_utc": tr_ts[best_precip_rel + off].isoformat(),
            "precip_hw": precip_tr[best_precip_rel + off],
        }
        for off in seq_offsets
    ]

    # Fit canonical & log1p train-only normalizers and save normalization-stats.json
    norm_default = RegionalChannelNormalizer(precip_log1p=False, normalize_directional_channels=False).fit_from_zarr(
        store_path,
        allow_partial=allow_partial,
    )
    norm_default.save(reports_dir / "normalization-stats.json")
    norm_log1p = RegionalChannelNormalizer(precip_log1p=True, normalize_directional_channels=False).fit_from_zarr(
        store_path,
        allow_partial=allow_partial,
    )

    # Raw vs normalized precipitation sample (subsampled 5000 points for histogram figure)
    rng_s = np.random.default_rng(42)
    sample_t = rng_s.choice(len(tr_ts), size=min(2000, len(tr_ts)), replace=False)
    sample_block = tr_data[sample_t]
    norm_block_default = norm_default.transform(sample_block, channel_axis=1)
    norm_block_log1p = norm_log1p.transform(sample_block, channel_axis=1)

    # Full acquired center-cell comparison against legacy Task 01/02 single-cell observations
    all_raw_slice = np.asarray(weather_arr[:], dtype=np.float64)
    comp_full_df, _ = compare_center_cell_with_legacy(
        all_raw_slice,
        ts_utc,
        g,
        legacy_raw_dir=legacy_raw_dir,
        years=tuple(sorted(set(ts_utc.year.tolist()))),
    )
    comp_full_df.to_csv(reports_dir / "center-cell-source-comparison.csv", index=False)

    eda_summary = {
        "analysis_period": {
            "train_start_utc": tr_ts[0].isoformat(),
            "train_end_utc": tr_ts[-1].isoformat(),
            "n_train_hours": int(len(tr_ts)),
            "n_train_years": int(tr_years),
            "holdout_2025_accessed": False,
        },
        "grid_config": g.to_dict(),
        "spatial_variability_2015_2022": {
            "temp_mean_range_c": [float(spatial_maps["mean_temperature_2m"].min()), float(spatial_maps["mean_temperature_2m"].max())],
            "annual_precip_range_mm": [float(spatial_maps["annual_precipitation_mm"].min()), float(spatial_maps["annual_precipitation_mm"].max())],
            "elevation_temp_corr": elev_temp_corr,
            "near_zero_elev_cells_count": int(np.sum(near_zero_elev_mask)),
            "elevated_cells_count": int(np.sum(elevated_mask)),
            "near_zero_elev_mean_temp_c": float(np.mean(spatial_maps["mean_temperature_2m"][near_zero_elev_mask])) if np.any(near_zero_elev_mask) else None,
            "elevated_mean_temp_c": float(np.mean(spatial_maps["mean_temperature_2m"][elevated_mask])) if np.any(elevated_mask) else None,
            "land_sea_mask_available": False,
        },
        "spatial_gradients_physical_2015_2022": {
            "dy_km": dy_km,
            "dx_km_center": dx_km,
            "temp_ns_grad_mean_c_per_100km": float(np.mean(temp_ns_grad)),
            "temp_ew_grad_mean_c_per_100km": float(np.mean(temp_ew_grad)),
            "sp_ns_grad_mean_hpa_per_100km": float(np.mean(sp_ns_grad)),
            "center_minus_region_temp_mean_c": float(np.mean(temp_center_minus_reg)),
            "center_minus_region_temp_std_c": float(np.std(temp_center_minus_reg)),
            "mean_regional_precip_coverage_frac": float(np.mean(precip_cov_frac)),
        },
        "precipitation_precursor_diagnostics": precursor_stats,
        "center_cell_vs_legacy_full_summary": comp_full_df.to_dict(orient="records"),
    }
    (reports_dir / "regional-eda-summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")

    # Return full numerical payload for figure rendering (never stored to giant JSON)
    return {
        "grid": g,
        "summary": eda_summary,
        "spatial_maps": spatial_maps,
        "seasonal_temp": seasonal_temp,
        "seasonal_precip_daily": seasonal_precip_daily,
        "corr_temp_center": corr_temp_center,
        "corr_precip_center": corr_precip_center,
        "dist_df": dist_df,
        "snapshots": {
            "warm_peak": {"ts": tr_ts[best_temp_idx].isoformat(), "temp": temp_tr[best_temp_idx], "precip": precip_tr[best_temp_idx], "sp": sp_tr[best_temp_idx]},
            "cold_trough": {"ts": tr_ts[best_cold_idx].isoformat(), "temp": temp_tr[best_cold_idx], "precip": precip_tr[best_cold_idx], "sp": sp_tr[best_cold_idx]},
            "heavy_rain": {"ts": tr_ts[best_precip_rel].isoformat(), "temp": temp_tr[best_precip_rel], "precip": precip_tr[best_precip_rel], "sp": sp_tr[best_precip_rel]},
        },
        "precip_sequence": precip_sequence,
        "gradients": {
            "temp_ns": temp_ns_grad,
            "temp_ew": temp_ew_grad,
            "sp_ns": sp_ns_grad,
            "rh_ns": rh_ns_grad,
            "center_minus_reg_temp": temp_center_minus_reg,
            "precip_coverage": precip_cov_frac,
        },
        "comp_full_df": comp_full_df,
        "normalization_diag": {
            "channel_names": list(CANONICAL_DYNAMIC_CHANNELS),
            "default_means": norm_default.mean_.tolist(),
            "default_stds": norm_default.std_.tolist(),
            "raw_precip_sample": sample_block[:, ch_i["precipitation"]].ravel(),
            "z_precip_default": norm_block_default[:, ch_i["precipitation"]].ravel(),
            "z_precip_log1p": norm_block_log1p[:, ch_i["precipitation"]].ravel(),
            "raw_temp_sample": sample_block[:, ch_i["temperature_2m"]].ravel(),
            "z_temp_sample": norm_block_default[:, ch_i["temperature_2m"]].ravel(),
        },
        "split_counts": {
            "train": int(len(tr_targets_df)),
            "dev": int(len(load_trusted_aligned_targets(split="dev", require_canonical_paths=require_canonical_paths)[0])),
            "eval": int(len(load_trusted_aligned_targets(split="eval", require_canonical_paths=require_canonical_paths)[0])),
        },
        "n_total_hours": int(len(ts_u)),
        "acquired_end_year": int(ts_u[-1].year),
        "acquired_end_year_float": float(
            ts_u[-1].year + (1.0 if (ts_u[-1].month == 12 and ts_u[-1].day == 31) else ts_u[-1].dayofyear / 365.25)
        ),
    }


def benchmark_regional_loader(
    *,
    store_path: Path,
    reports_dir: Path,
    require_canonical_paths: bool = True,
    allow_partial: bool = False,
    n_batches: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    """Measure real batch-loading throughput, cold vs warm reads, and lazy memory usage."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    weather_arr, _, ts_utc, attrs = open_regional_zarr_arrays(store_path, allow_partial=allow_partial)
    targets_df, _ = load_trusted_aligned_targets(split="train", include_tabular=False, require_canonical_paths=require_canonical_paths)
    ts_avail = set(ts_utc.tz_convert("UTC")[168:])
    t_orig = pd.DatetimeIndex(targets_df["forecast_origin"]).tz_convert("UTC")
    targets_df = targets_df.loc[[t in ts_avail for t in t_orig]].reset_index(drop=True)
    norm = RegionalChannelNormalizer().fit_from_zarr(store_path, allow_partial=allow_partial)
    grid = RegionalGridConfig.from_dict(json.loads(attrs["grid_config_json"]))

    configs: list[tuple[str, int, tuple[int, ...], bool]] = [
        ("spatial", 1, (1, 16, 32, 64, 128), False),
        ("spatial", 1, (32, 64), True),
        ("spatiotemporal", 24, (16, 32, 64, 128), False),
        ("spatiotemporal", 24, (32, 64), True),
        ("spatiotemporal", 72, (16, 32, 64), True),
        ("spatiotemporal", 168, (16, 32), True),
    ]

    rows: list[dict[str, Any]] = []
    for mode, lookback, batch_sizes, use_norm in configs:
        tracemalloc.start()
        win_idx = SpatiotemporalWindowIndex.build(
            store_timestamps_utc=ts_utc,
            targets_df=targets_df,
            split="train",
            lookback_hours=lookback,
            grid=grid,
            mode=mode,
            target_mode="regression",
        )
        ds_np = RegionalWeatherDataset(
            window_index=win_idx,
            store_path=store_path,
            normalizer=norm if use_norm else None,
            allow_partial=allow_partial,
        )
        _, peak_index_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        for bs in batch_sizes:
            # Cold first-access read (1st batch)
            it_cold = iter(NumPyBatchIterator(ds_np, batch_size=bs, shuffle=False, seed=seed))
            t0 = time.perf_counter()
            x0, _ = next(it_cold)
            cold_sec = time.perf_counter() - t0
            batch_shape = list(x0.shape)

            # Warm repeated measurements over bounded n_batches
            tracemalloc.start()
            t1 = time.perf_counter()
            it_warm = iter(NumPyBatchIterator(ds_np, batch_size=bs, shuffle=True, seed=seed))
            loaded_samples = 0
            for _ in range(n_batches):
                try:
                    xb, _ = next(it_warm)
                    loaded_samples += int(xb.shape[0])
                except StopIteration:
                    break
            warm_sec = time.perf_counter() - t1
            _, peak_batch_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            rows.append(
                {
                    "backend": "numpy_zarr",
                    "mode": mode,
                    "lookback_hours": lookback,
                    "batch_size": bs,
                    "normalized": use_norm,
                    "num_workers": 0,
                    "n_samples_measured": loaded_samples,
                    "first_batch_cold_sec": float(cold_sec),
                    "warm_total_sec": float(warm_sec),
                    "samples_per_sec": float(loaded_samples / max(1e-9, warm_sec)),
                    "batch_shape": str(batch_shape),
                    "index_peak_kib": float(peak_index_bytes / 1024.0),
                    "batch_peak_mib": float(peak_batch_bytes / (1024.0 * 1024.0)),
                }
            )

    # Bounded PyTorch DataLoader comparison: num_workers=0 vs num_workers=2 on (24h, bs=32)
    win24 = SpatiotemporalWindowIndex.build(
        store_timestamps_utc=ts_utc,
        targets_df=targets_df,
        split="train",
        lookback_hours=24,
        grid=grid,
        mode="spatiotemporal",
        target_mode="regression",
    )
    ds24 = TorchRegionalDataset(
        RegionalWeatherDataset(
            window_index=win24,
            store_path=store_path,
            normalizer=norm,
            allow_partial=allow_partial,
        )
    )
    for nw in (0, 2):
        dl = create_pytorch_dataloader(ds24, batch_size=32, shuffle=True, num_workers=nw, seed=seed)
        it_pt = iter(dl)
        t0 = time.perf_counter()
        x0, _ = next(it_pt)
        cold_pt = time.perf_counter() - t0

        t1 = time.perf_counter()
        loaded = 0
        for _ in range(n_batches):
            try:
                xb, _ = next(it_pt)
                loaded += int(xb.shape[0])
            except StopIteration:
                break
        warm_pt = time.perf_counter() - t1
        rows.append(
            {
                "backend": "pytorch_dataloader",
                "mode": "spatiotemporal",
                "lookback_hours": 24,
                "batch_size": 32,
                "normalized": True,
                "num_workers": nw,
                "n_samples_measured": loaded,
                "first_batch_cold_sec": float(cold_pt),
                "warm_total_sec": float(warm_pt),
                "samples_per_sec": float(loaded / max(1e-9, warm_pt)),
                "batch_shape": str(list(x0.shape)),
                "index_peak_kib": float(len(win24) * 8 / 1024.0),
                "batch_peak_mib": float(x0.numel() * 4 / (1024.0 * 1024.0)),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(reports_dir / "dataloader-benchmark.csv", index=False)
    summary = {
        "store_path": str(store_path),
        "n_total_origins_train": int(len(targets_df)),
        "materialized_all_24h_windows_estimated_gb": round(len(targets_df) * 24 * 11 * 9 * 9 * 4 / 1e9, 2),
        "lazy_index_ram_kib": float(df["index_peak_kib"].max()),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "records": df.to_dict(orient="records"),
    }
    (reports_dir / "dataloader-benchmark-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return df


def verify_cnn_readiness(
    *,
    store_path: Path,
    reports_dir: Path | None = None,
    normalizer: RegionalChannelNormalizer | None = None,
    require_canonical_paths: bool = True,
    allow_partial: bool = False,
    batch_size: int = 16,
    lookback_hours: int = 24,
    seed: int = 42,
    target_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Verify end-to-end real-data batch shapes, chronological evaluation ordering, and target coverage."""
    weather_arr, static_arr, ts_utc, attrs = open_regional_zarr_arrays(store_path, allow_partial=allow_partial)
    validate_permitted_timestamps(ts_utc)
    grid = RegionalGridConfig.from_dict(json.loads(attrs["grid_config_json"]))
    norm = normalizer or RegionalChannelNormalizer().fit_from_zarr(store_path, allow_partial=allow_partial)
    tp = dict(target_paths or {})
    align_tp = {k: v for k, v in tp.items() if k in {"reg_train_path", "reg_val_path", "cls_train_path", "cls_val_path"}}

    dataset_complete = bool(attrs.get("dataset_complete_for_planned_span", False))
    try:
        align_summary = build_target_alignment_summary(
            ts_utc,
            require_canonical_paths=require_canonical_paths,
            require_full_coverage=not allow_partial,
            **align_tp,
        )
        full_coverage_verified = bool(align_summary.get("full_coverage_verified", False))
    except Exception as exc:
        align_summary = {"error": str(exc), "full_coverage_verified": False}
        full_coverage_verified = False

    n_channels = int(weather_arr.shape[1])
    n_static = int(static_arr.shape[0]) if static_arr is not None else 0
    h_dim, w_dim = int(weather_arr.shape[2]), int(weather_arr.shape[3])

    mode_specs: list[tuple[str, str, int, bool]] = [
        ("spatial", "spatial", 1, False),
        ("spatial_with_static", "spatial", 1, True),
        ("temporal", "temporal", lookback_hours, False),
        ("spatiotemporal", "spatiotemporal", lookback_hours, False),
        ("hybrid", "hybrid", lookback_hours, False),
    ]

    checks: list[dict[str, Any]] = []
    all_checks_ok = True
    dev_eval_chronology_enforced = True
    ts_avail_set = set(ts_utc.tz_convert("UTC")[lookback_hours - 1 :])

    for split in ("train", "dev", "eval"):
        targets_df, tab_cols = load_trusted_aligned_targets(
            split=split,
            include_tabular=True,
            require_canonical_paths=require_canonical_paths,
            **tp,
        )
        # Keep only origins whose lookback window exists in the store (for partial diagnostics, still fail cnn_ready)
        if allow_partial:
            t_orig = pd.DatetimeIndex(targets_df["forecast_origin"]).tz_convert("UTC")
            targets_df = targets_df.loc[[t in ts_avail_set for t in t_orig]].reset_index(drop=True)

        for label, mode, lb, inc_static in mode_specs:
            expected_shape = {
                "spatial": [batch_size, n_channels, h_dim, w_dim],
                "spatial_with_static": [batch_size, n_channels + n_static, h_dim, w_dim],
                "temporal": [batch_size, lb, n_channels],
                "spatiotemporal": [batch_size, lb, n_channels, h_dim, w_dim],
                "hybrid": [[batch_size, lb, n_channels, h_dim, w_dim], [batch_size, len(tab_cols)]],
            }[label]
            for target_mode in ("regression", "classification"):
                win_idx = SpatiotemporalWindowIndex.build(
                    store_timestamps_utc=ts_utc,
                    targets_df=targets_df,
                    split=split,
                    lookback_hours=lb,
                    grid=grid,
                    mode=mode,
                    target_mode=target_mode,
                    tabular_cols=tab_cols if mode == "hybrid" else None,
                )
                ds_np = RegionalWeatherDataset(
                    window_index=win_idx,
                    store_path=store_path,
                    normalizer=norm,
                    include_static=inc_static,
                    allow_partial=allow_partial,
                )

                # Verify dev/eval reject shuffling in both NumPy and PyTorch adapters
                if split in ("dev", "eval"):
                    for loader_kind in ("numpy", "pytorch"):
                        rejected = False
                        try:
                            if loader_kind == "numpy":
                                NumPyBatchIterator(ds_np, batch_size=batch_size, shuffle=True, seed=seed)
                            else:
                                create_pytorch_dataloader(
                                    TorchRegionalDataset(ds_np),
                                    batch_size=batch_size,
                                    shuffle=True,
                                    num_workers=0,
                                    seed=seed,
                                )
                        except ValueError:
                            rejected = True
                        if not rejected:
                            dev_eval_chronology_enforced = False
                            all_checks_ok = False

                shuffle_flag = split == "train"
                t_np0 = time.perf_counter()
                xb_np, yb_np = next(iter(NumPyBatchIterator(ds_np, batch_size=batch_size, shuffle=shuffle_flag, seed=seed)))
                np_sec = time.perf_counter() - t_np0

                if mode == "hybrid":
                    np_shape: Any = [list(xb_np["regional"].shape), list(xb_np["tabular"].shape)]
                    np_finite = bool(np.all(np.isfinite(xb_np["regional"])) and np.all(np.isfinite(xb_np["tabular"])))
                else:
                    np_shape = list(xb_np.shape)
                    np_finite = bool(np.all(np.isfinite(xb_np)))

                pt_ds = TorchRegionalDataset(ds_np)
                pt_dl = create_pytorch_dataloader(pt_ds, batch_size=batch_size, shuffle=shuffle_flag, num_workers=0, seed=seed)
                t_pt0 = time.perf_counter()
                xb_pt, yb_pt = next(iter(pt_dl))
                pt_sec = time.perf_counter() - t_pt0

                if mode == "hybrid":
                    pt_shape: Any = [list(xb_pt["regional"].shape), list(xb_pt["tabular"].shape)]
                    pt_finite = bool(np.all(np.isfinite(xb_pt["regional"].numpy())) and np.all(np.isfinite(xb_pt["tabular"].numpy())))
                else:
                    pt_shape = list(xb_pt.shape)
                    pt_finite = bool(np.all(np.isfinite(xb_pt.numpy())))

                y_ok = bool(list(yb_np.shape) == [batch_size] and list(yb_pt.shape) == [batch_size] and np.all(np.isfinite(yb_np)))
                shapes_ok = bool(np_shape == expected_shape and pt_shape == expected_shape and np_finite and pt_finite and y_ok)
                if not shapes_ok:
                    all_checks_ok = False

                checks.append(
                    {
                        "split": split,
                        "mode_label": label,
                        "target_mode": target_mode,
                        "n_samples_in_split": int(len(ds_np)),
                        "expected_batch_shape": expected_shape,
                        "numpy_batch_shape": np_shape,
                        "pytorch_batch_shape": pt_shape,
                        "target_shape": list(yb_np.shape),
                        "numpy_batch_sec": float(np_sec),
                        "pytorch_batch_sec": float(pt_sec),
                        "passed": shapes_ok,
                    }
                )

    cnn_ready = bool(dataset_complete and full_coverage_verified and all_checks_ok and dev_eval_chronology_enforced)
    report = {
        "store_path": str(store_path),
        "dataset_fingerprint_sha256": attrs.get("full_content_fingerprint_sha256"),
        "dataset_complete_for_planned_span": dataset_complete,
        "full_coverage_verified": full_coverage_verified,
        "dev_eval_chronological_order_enforced": dev_eval_chronology_enforced,
        "all_shape_and_finiteness_checks_passed": all_checks_ok,
        "holdout_2025_accessed": False,
        "cnn_ready": cnn_ready,
        "checks_count": len(checks),
        "checks": checks,
    }
    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "cnn-readiness-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
