"""Temporal, spatial, meteorological, and cross-variable quality assurance for regional stores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.regional.config import (
    CANONICAL_DYNAMIC_CHANNELS,
    expected_hourly_steps,
    validate_permitted_timestamps,
)
from earthcast.regional.grid import RegionalGridConfig
from earthcast.regional.storage import (
    compute_zarr_full_content_fingerprint,
    open_regional_xarray,
    open_regional_zarr_arrays,
    verify_zarr_stored_coordinates,
)


def validate_regional_store(
    store_path: Path,
    *,
    grid: RegionalGridConfig | None = None,
    reports_dir: Path | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Run hard integrity checks and soft meteorological diagnostics on a regional Zarr store."""
    ds = open_regional_xarray(store_path, allow_partial=allow_partial)
    try:
        g = grid or RegionalGridConfig.from_dict(json.loads(ds.attrs["grid_config_json"]))

        # 1. Temporal QA
        ts_utc = pd.DatetimeIndex(pd.to_datetime(ds["time"].values, utc=True))
        validate_permitted_timestamps(ts_utc)
        has_duplicates = bool(ts_utc.has_duplicates)
        is_monotonic = bool(ts_utc.is_monotonic_increasing)
        diffs_sec = np.diff(ts_utc.asi8) // 1_000_000_000
        missing_hours = int(np.sum(diffs_sec != 3600)) if len(diffs_sec) > 0 else 0
        expected_steps = expected_hourly_steps(ts_utc[0].date(), ts_utc[-1].date())
        temporal_ok = (not has_duplicates) and is_monotonic and (missing_hours == 0) and (len(ts_utc) == expected_steps)
        if not temporal_ok:
            raise ValueError(
                f"Temporal validation failed: duplicates={has_duplicates}, monotonic={is_monotonic}, "
                f"gaps={missing_hours}, len={len(ts_utc)} vs expected={expected_steps}"
            )

        # 2. Spatial & schema QA (verify stored 1D coordinate arrays and static_features meshes)
        channels = tuple(str(c) for c in ds["channel"].values)
        if channels != CANONICAL_DYNAMIC_CHANNELS:
            raise ValueError(f"Channel order mismatch: {channels} != {CANONICAL_DYNAMIC_CHANNELS}")

        coord_check = verify_zarr_stored_coordinates(store_path, grid=g, atol=1e-5, allow_partial=allow_partial)

        weather_da = ds["weather"]
        if tuple(weather_da.dims) != ("time", "channel", "latitude", "longitude"):
            raise ValueError(f"Unexpected weather dimensions: {weather_da.dims}")
        if weather_da.shape[1:] != (len(CANONICAL_DYNAMIC_CHANNELS), g.grid_height, g.grid_width):
            raise ValueError(f"Unexpected spatial/channel shape: {weather_da.shape}")

        # 3. Streaming meteorological & cross-variable checks (chunk by chunk along time)
        hard_failures: list[str] = []
        non_finite_counts = {ch: 0 for ch in CANONICAL_DYNAMIC_CHANNELS}
        precip_neg_count = 0
        precip_neg_min = 0.0
        wind_neg_count = 0
        rh_out_of_range_count = 0
        cloud_out_of_range_count = 0
        sp_out_of_range_count = 0
        msl_out_of_range_count = 0
        rad_neg_count = 0
        rad_neg_min = 0.0
        dew_above_temp_count = 0
        wind_norm_err_max = 0.0
        spatial_diff_sum = np.zeros(len(CANONICAL_DYNAMIC_CHANNELS), dtype=np.float64)

        ch_idx = {name: i for i, name in enumerate(CANONICAL_DYNAMIC_CHANNELS)}
        total_t = int(weather_da.shape[0])
        block = 1000
        for start in range(0, total_t, block):
            arr = np.asarray(weather_da.isel(time=slice(start, min(start + block, total_t))).values, dtype=np.float64)
            for idx, ch in enumerate(CANONICAL_DYNAMIC_CHANNELS):
                nf = int(np.sum(~np.isfinite(arr[:, idx])))
                non_finite_counts[ch] += nf
                # Check spatial non-degeneracy relative to center cell
                center_slice = arr[:, idx, g.center_row, g.center_col][:, None, None]
                spatial_diff_sum[idx] += float(np.sum(np.abs(arr[:, idx] - center_slice)))

            t2m = arr[:, ch_idx["temperature_2m"]]
            d2m = arr[:, ch_idx["dew_point_2m"]]
            rh = arr[:, ch_idx["relative_humidity_2m"]]
            pr = arr[:, ch_idx["precipitation"]]
            sp = arr[:, ch_idx["surface_pressure"]]
            msl = arr[:, ch_idx["pressure_msl"]]
            wspd = arr[:, ch_idx["wind_speed_10m"]]
            wsin = arr[:, ch_idx["wind_direction_sin"]]
            wcos = arr[:, ch_idx["wind_direction_cos"]]
            cld = arr[:, ch_idx["cloud_cover"]]
            rad = arr[:, ch_idx["shortwave_radiation"]]

            if np.any(pr < 0.0):
                precip_neg_count += int(np.sum(pr < 0.0))
                precip_neg_min = min(precip_neg_min, float(np.min(pr)))
                if float(np.min(pr)) < -1e-4:
                    hard_failures.append(f"Materially negative precipitation detected: min={float(np.min(pr))}")
            if np.any(wspd < 0.0):
                wind_neg_count += int(np.sum(wspd < 0.0))
                if float(np.min(wspd)) < -1e-4:
                    hard_failures.append(f"Negative wind speed detected: min={float(np.min(wspd))}")
            rh_bad = (rh < -1e-3) | (rh > 100.05)
            if np.any(rh_bad):
                rh_out_of_range_count += int(np.sum(rh_bad))
                hard_failures.append(f"Relative humidity out of [0, 100] range: {int(np.sum(rh_bad))} values")
            cld_bad = (cld < -1e-3) | (cld > 100.05)
            if np.any(cld_bad):
                cloud_out_of_range_count += int(np.sum(cld_bad))
                hard_failures.append(f"Cloud cover out of [0, 100] range: {int(np.sum(cld_bad))} values")

            sp_out = (sp < 600.0) | (sp > 1080.0)
            msl_out = (msl < 920.0) | (msl > 1080.0)
            sp_out_of_range_count += int(np.sum(sp_out))
            msl_out_of_range_count += int(np.sum(msl_out))
            if np.any(sp_out) or np.any(msl_out):
                hard_failures.append(f"Extreme invalid pressures detected: sp={int(np.sum(sp_out))}, msl={int(np.sum(msl_out))}")

            if np.any(rad < 0.0):
                rad_neg_count += int(np.sum(rad < 0.0))
                rad_neg_min = min(rad_neg_min, float(np.min(rad)))
                if float(np.min(rad)) < -1e-3:
                    hard_failures.append(f"Negative radiation beyond rounding tolerance: {float(np.min(rad))}")

            dew_above_temp_count += int(np.sum(d2m > t2m + 0.25))
            vec_err = np.abs((wsin ** 2 + wcos ** 2) - 1.0)
            wind_norm_err_max = max(wind_norm_err_max, float(np.max(vec_err)))
            if float(np.max(vec_err)) > 1e-3:
                hard_failures.append(f"Wind unit vector norm error exceeded 1e-3: {float(np.max(vec_err))}")

        if sum(non_finite_counts.values()) > 0:
            hard_failures.append(f"Non-finite entries found: {non_finite_counts}")
        if g.n_cells > 1:
            degenerate_channels = [
                CANONICAL_DYNAMIC_CHANNELS[i]
                for i in range(len(CANONICAL_DYNAMIC_CHANNELS))
                if spatial_diff_sum[i] <= 0.0
            ]
            if degenerate_channels:
                hard_failures.append(f"Spatially constant (cloned cell) channels: {degenerate_channels}")

        recomputed_fp = compute_zarr_full_content_fingerprint(store_path)
        stored_fp = ds.attrs.get("full_content_fingerprint_sha256")
        if stored_fp is not None and recomputed_fp != stored_fp:
            hard_failures.append(
                f"Full-content Zarr fingerprint mismatch: recomputed {recomputed_fp} != stored {stored_fp}"
            )

        report = {
            "store_path": str(store_path),
            "validation_passed": len(hard_failures) == 0,
            "holdout_2025_accessed": False,
            "dataset_complete_for_planned_span": bool(ds.attrs.get("dataset_complete_for_planned_span", True)),
            "full_content_fingerprint_sha256": recomputed_fp,
            "temporal_qa": {
                "n_timesteps": int(len(ts_utc)),
                "expected_hourly_steps": int(expected_steps),
                "first_timestamp_utc": ts_utc[0].isoformat(),
                "last_timestamp_utc": ts_utc[-1].isoformat(),
                "has_duplicates": has_duplicates,
                "is_monotonic_increasing": is_monotonic,
                "missing_hourly_gaps": missing_hours,
            },
            "spatial_qa": coord_check,
            "meteorological_qa": {
                "non_finite_counts": non_finite_counts,
                "precip_negative_count": precip_neg_count,
                "precip_negative_min": precip_neg_min,
                "wind_negative_count": wind_neg_count,
                "rh_out_of_range_count": rh_out_of_range_count,
                "cloud_out_of_range_count": cloud_out_of_range_count,
                "surface_pressure_out_of_range_count": sp_out_of_range_count,
                "msl_pressure_out_of_range_count": msl_out_of_range_count,
                "radiation_negative_count": rad_neg_count,
                "radiation_negative_min": rad_neg_min,
            },
            "cross_variable_diagnostics": {
                "dew_point_exceeds_temp_by_gt_0_25C_count": dew_above_temp_count,
                "wind_vector_norm_max_abs_err": wind_norm_err_max,
                "note": "Observations are preserved verbatim without silent clipping.",
            },
            "hard_failures": hard_failures,
        }
        if reports_dir is not None:
            reports_dir.mkdir(parents=True, exist_ok=True)
            (reports_dir / "regional-quality-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if hard_failures:
            raise ValueError(f"Regional data quality validation failed: {hard_failures}")
        return report
    finally:
        ds.close()


def run_regional_experiment_preflight(
    *,
    store_path: Path,
    normalizer_path: Path,
    readiness_report_path: Path = Path("reports/data/task11/cnn-readiness-report.json"),
    reports_dir: Path | None = None,
    expected_store_fingerprint: str | None = None,
    require_canonical_paths: bool = True,
    require_readiness_report: bool = True,
    target_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Perform once-per-experiment fail-closed verification of complete regional store, targets, and normalizer."""
    from earthcast.regional.normalization import RegionalChannelNormalizer
    from earthcast.regional.windows import build_target_alignment_summary

    qa = validate_regional_store(store_path, reports_dir=None, allow_partial=False)
    if not bool(qa.get("dataset_complete_for_planned_span", False)):
        raise ValueError(f"Regional store '{store_path}' is not marked complete for planned span.")

    actual_fp = str(qa["full_content_fingerprint_sha256"])
    if expected_store_fingerprint is not None and actual_fp != expected_store_fingerprint:
        raise ValueError(
            f"Regional store fingerprint {actual_fp} != expected {expected_store_fingerprint}"
        )

    weather_arr, static_arr, ts_utc, attrs = open_regional_zarr_arrays(store_path, allow_partial=False)
    grid = RegionalGridConfig.from_dict(json.loads(attrs["grid_config_json"]))
    if static_arr is None:
        raise ValueError(f"Regional store '{store_path}' is missing static_features.")

    norm = RegionalChannelNormalizer.load(normalizer_path)
    norm_check = norm.validate_against_store(
        store_fingerprint=actual_fp,
        grid_n_cells=grid.n_cells,
        allow_fingerprint_mismatch=False,
        require_canonical_train_period=require_canonical_paths,
    )

    tp = dict(target_paths or {})
    align_tp = {
        k: v
        for k, v in tp.items()
        if k in {"reg_train_path", "reg_val_path", "cls_train_path", "cls_val_path"}
    }
    align = build_target_alignment_summary(
        ts_utc,
        require_canonical_paths=require_canonical_paths,
        require_full_coverage=True,
        **align_tp,
    )
    if not bool(align.get("full_coverage_verified", False)):
        raise ValueError("Regional target alignment does not have full split coverage.")

    readiness_verified = False
    readiness_fp: str | None = None
    if require_readiness_report:
        if not readiness_report_path.exists():
            raise FileNotFoundError(f"Task 11 readiness report not found: {readiness_report_path}")
        r_data = json.loads(readiness_report_path.read_text(encoding="utf-8"))
        if not bool(r_data.get("cnn_ready", False)):
            raise ValueError(f"Task 11 readiness report indicates cnn_ready=False: {readiness_report_path}")
        if bool(r_data.get("holdout_2025_accessed", False)):
            raise PermissionError("Task 11 readiness report indicates 2025 holdout access!")
        readiness_fp = r_data.get("dataset_fingerprint_sha256")
        if readiness_fp != actual_fp:
            raise ValueError(
                f"Task 11 readiness fingerprint {readiness_fp} != store fingerprint {actual_fp}"
            )
        readiness_verified = True

    preflight = {
        "preflight_passed": True,
        "holdout_2025_accessed": False,
        "store_path": str(store_path),
        "fingerprint_version": attrs.get("fingerprint_version"),
        "full_content_fingerprint_sha256": actual_fp,
        "previous_v1_fingerprint_provenance": attrs.get("previous_v1_fingerprint_provenance"),
        "weather_shape": [int(x) for x in weather_arr.shape],
        "static_shape": [int(x) for x in static_arr.shape],
        "grid_config": grid.to_dict(),
        "temporal_qa": qa["temporal_qa"],
        "spatial_qa": qa["spatial_qa"],
        "normalizer_path": str(normalizer_path),
        "normalizer_compatibility": norm_check,
        "target_alignment": {
            "full_coverage_verified": align["full_coverage_verified"],
            "canonical_paths_and_sha256_verified": align["canonical_paths_and_sha256_verified"],
            "split_counts": {k: v["n_origins"] for k, v in align["splits"].items()},
        },
        "readiness_report_path": str(readiness_report_path) if require_readiness_report else None,
        "readiness_verified": readiness_verified,
    }
    if reports_dir is not None:
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "regional-preflight-report.json").write_text(
            json.dumps(preflight, indent=2),
            encoding="utf-8",
        )
    return preflight
