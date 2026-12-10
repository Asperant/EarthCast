"""Deterministic tests for EarthCast Task 11 regional infrastructure and leakage guards."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from earthcast.regional.config import (
    CANONICAL_DYNAMIC_CHANNELS,
    OPEN_METEO_HOURLY_VARIABLES,
    expected_hourly_steps,
    validate_permitted_date_range,
)
from earthcast.regional.conversion import (
    accumulated_precip_m_to_mmh,
    accumulated_radiation_j_to_wm2,
    cds_dataset_to_tensor,
    kelvin_to_celsius,
    magnus_relative_humidity,
    open_meteo_payload_to_tensor,
    pascal_to_hpa,
    uv_to_wind_direction_deg,
    uv_to_wind_speed_kmh,
)
from earthcast.regional.dataset import (
    NumPyBatchIterator,
    RegionalWeatherDataset,
    TorchRegionalDataset,
    create_pytorch_dataloader,
)
from earthcast.regional.download import build_partition_plan, download_regional_partitions
from earthcast.regional.grid import RegionalGridConfig
from earthcast.regional.normalization import RegionalChannelNormalizer
from earthcast.regional.providers import (
    CDSRegionalProvider,
    OpenMeteoRegionalProvider,
    build_provider_preflight_summary,
)
from earthcast.regional.storage import (
    build_regional_zarr_from_manifest,
    build_regional_zarr_store_from_arrays,
    open_regional_xarray,
)
from earthcast.regional.validation import validate_regional_store
from earthcast.regional.windows import SpatiotemporalWindowIndex


def _make_mock_open_meteo_payload(
    grid: RegionalGridConfig,
    start_date: date,
    end_date: date,
    *,
    duplicate_last_coord: bool = False,
) -> list[dict[str, Any]]:
    steps = expected_hourly_steps(start_date, end_date)
    ts = pd.date_range(f"{start_date.isoformat()} 00:00", periods=steps, freq="1h", tz="UTC")
    time_strs = [t.strftime("%Y-%m-%dT%H:%M") for t in ts]
    items: list[dict[str, Any]] = []
    for r, c, lat, lon in grid.iter_points_row_major():
        out_lat = items[0]["latitude"] if (duplicate_last_coord and r == grid.grid_height - 1 and c == grid.grid_width - 1) else lat
        out_lon = items[0]["longitude"] if (duplicate_last_coord and r == grid.grid_height - 1 and c == grid.grid_width - 1) else lon
        phase = 0.2 * r - 0.15 * c + np.linspace(0.0, 2.0 * np.pi, steps)
        hourly = {
            "time": time_strs,
            "temperature_2m": (15.0 + 4.0 * np.sin(phase) + 0.1 * r).tolist(),
            "dew_point_2m": (8.0 + 2.0 * np.sin(phase) + 0.05 * c).tolist(),
            "relative_humidity_2m": np.clip(60.0 + 15.0 * np.cos(phase) + 0.5 * r, 5.0, 99.0).tolist(),
            "precipitation": np.maximum(0.0, 0.5 * np.sin(phase) + 0.02 * c).tolist(),
            "surface_pressure": (990.0 + 5.0 * np.cos(phase) - 1.5 * r).tolist(),
            "pressure_msl": (1013.0 + 5.0 * np.cos(phase) + 0.2 * c).tolist(),
            "wind_speed_10m": (10.0 + 3.0 * np.sin(phase) + 0.3 * r).tolist(),
            "wind_direction_10m": ((180.0 + 45.0 * np.sin(phase) + 5.0 * c) % 360.0).tolist(),
            "cloud_cover": np.clip(40.0 + 30.0 * np.sin(phase) + r, 0.0, 100.0).tolist(),
            "shortwave_radiation": np.maximum(0.0, 400.0 * np.sin(phase) + c).tolist(),
        }
        items.append(
            {
                "latitude": out_lat,
                "longitude": out_lon,
                "elevation": float(100.0 + 15.0 * r + 5.0 * c),
                "utc_offset_seconds": 0,
                "hourly_units": {v: "unit" for v in OPEN_METEO_HOURLY_VARIABLES},
                "hourly": hourly,
            }
        )
    return items


def test_grid_geometry_and_orientation() -> None:
    g = RegionalGridConfig()
    assert (g.grid_height, g.grid_width, g.n_cells) == (9, 9, 81)
    assert (g.center_row, g.center_col) == (4, 4)
    assert g.latitudes[0] == 38.00 and g.latitudes[-1] == 36.00
    assert g.longitudes[0] == 29.75 and g.longitudes[-1] == 31.75
    assert np.all(np.diff(g.latitudes) < 0)
    assert np.all(np.diff(g.longitudes) > 0)
    assert g.latitudes[g.center_row] == 37.00
    assert g.longitudes[g.center_col] == 30.75

    # Configurable odd sizes (including rectangular odd grids)
    for h, w in ((5, 5), (13, 13), (17, 17), (5, 9)):
        g_alt = RegionalGridConfig(grid_height=h, grid_width=w)
        assert g_alt.n_cells == h * w
    with pytest.raises(ValueError, match="odd integer"):
        RegionalGridConfig(grid_height=8, grid_width=9)

    # Coordinate verification catches transposed / ascending latitudes
    with pytest.raises(ValueError, match="strictly descending"):
        g.verify_coordinates(g.latitudes[::-1], g.longitudes)

    # Center extraction check
    dummy = np.arange(81, dtype=np.float32).reshape(1, 1, 9, 9)
    assert float(g.extract_center_cell(dummy)[0, 0]) == float(4 * 9 + 4)


def test_meteorological_conversions_and_cds_dataset() -> None:
    assert np.isclose(kelvin_to_celsius(273.15), 0.0)
    assert np.isclose(pascal_to_hpa(101325.0), 1013.25)
    rh = magnus_relative_humidity(np.array([20.0, 20.0]), np.array([20.0, 10.0]))
    assert np.isclose(rh[0], 100.0)
    assert 50.0 < rh[1] < 55.0

    # Calm-wind deterministic policy: speed=0 -> dir=0 deg -> sin=0, cos=1
    u = np.array([0.0, -5.0, 0.0])
    v = np.array([0.0, 0.0, -4.0])
    spd = uv_to_wind_speed_kmh(u, v)
    deg = uv_to_wind_direction_deg(u, v)
    assert np.allclose(spd, [0.0, 18.0, 14.4])
    assert np.isclose(deg[0], 0.0)
    assert np.isclose(deg[1], 90.0)  # u<0 means wind blowing west, i.e. coming from East (90°)
    assert np.isclose(deg[2], 0.0)   # v<0 means wind blowing south, i.e. coming from North (0°)

    assert np.isclose(accumulated_precip_m_to_mmh(0.0025, accumulation_hours=1.0), 2.5)
    assert np.isclose(accumulated_radiation_j_to_wm2(360000.0, accumulation_hours=1.0), 100.0)
    with pytest.raises(ValueError):
        accumulated_radiation_j_to_wm2(100.0, accumulation_hours=0.0)

    # CDS xarray conversion handles ascending latitude automatically and derives RH cleanly
    g = RegionalGridConfig(grid_height=3, grid_width=3)
    ts = pd.date_range("2018-01-01", periods=4, freq="1h")
    lats_asc = g.latitudes[::-1]
    lons = g.longitudes
    shape = (4, 3, 3)
    ds = xr.Dataset(
        {
            "t2m": (("valid_time", "latitude", "longitude"), np.full(shape, 293.15)),
            "d2m": (("valid_time", "latitude", "longitude"), np.full(shape, 283.15)),
            "tp": (("valid_time", "latitude", "longitude"), np.full(shape, 0.001)),
            "sp": (("valid_time", "latitude", "longitude"), np.full(shape, 100000.0)),
            "msl": (("valid_time", "latitude", "longitude"), np.full(shape, 101300.0)),
            "u10": (("valid_time", "latitude", "longitude"), np.full(shape, 1.0)),
            "v10": (("valid_time", "latitude", "longitude"), np.full(shape, 1.0)),
            "tcc": (("valid_time", "latitude", "longitude"), np.full(shape, 0.5)),
            "ssrd": (("valid_time", "latitude", "longitude"), np.full(shape, 720000.0)),
        },
        coords={"valid_time": ts, "latitude": lats_asc, "longitude": lons},
    )
    arr64, ts_out, _, meta = cds_dataset_to_tensor(ds, g, accumulation_hours=1.0)
    assert arr64.shape == (4, 11, 3, 3)
    assert "relative_humidity_2m" in meta["derived_channels"]
    assert np.allclose(arr64[:, 0], 20.0)
    assert np.allclose(arr64[:, 3], 1.0)
    assert np.allclose(arr64[:, 10], 200.0)


def test_forbidden_2025_rejected_before_provider_and_resumable_download(tmp_path: Path) -> None:
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        assert "models=era5" in str(request.url)
        assert "cell_selection=nearest" in str(request.url)
        assert "elevation=" in str(request.url)
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "0.01"})
        g_loc = RegionalGridConfig(grid_height=3, grid_width=3)
        payload = _make_mock_open_meteo_payload(g_loc, date(2018, 1, 1), date(2018, 1, 2))
        return httpx.Response(200, json=payload)

    prov = OpenMeteoRegionalProvider(
        transport=httpx.MockTransport(_handler),
        min_request_interval_sec=0.0,
        backoff_base_sec=0.01,
    )
    g = RegionalGridConfig(grid_height=3, grid_width=3)

    # 16. Forbidden 2025 requests rejected BEFORE provider network access
    with pytest.raises(PermissionError, match="2025"):
        prov.fetch_json(date(2025, 1, 1), date(2025, 1, 2), g)
    with pytest.raises(PermissionError, match="2025"):
        CDSRegionalProvider().build_request_payload(date(2024, 12, 31), date(2025, 1, 1), g)
    assert calls == 0

    # Download with Retry-After retry + resume verification
    raw_dir = tmp_path / "raw"
    # Place a bogus partial temp file that must be ignored
    raw_dir.mkdir(parents=True)
    (raw_dir / "era5_3x3_2018-01-01_2018-01-02.json.gz.tmp.99999").write_text("corrupt", encoding="utf-8")

    m1 = download_regional_partitions(
        raw_dir=raw_dir,
        grid=g,
        start_date=date(2018, 1, 1),
        end_date=date(2018, 1, 2),
        granularity="single",
        provider=prov,
    )
    assert m1["summary"]["n_downloaded_this_run"] == 1
    assert calls == 2

    # Second run skips already-verified partition without HTTP requests
    calls_before = calls
    m2 = download_regional_partitions(
        raw_dir=raw_dir,
        grid=g,
        start_date=date(2018, 1, 1),
        end_date=date(2018, 1, 2),
        granularity="single",
        provider=prov,
    )
    assert m2["summary"]["n_reused_verified"] == 1
    assert m2["summary"]["n_downloaded_this_run"] == 0
    assert calls == calls_before

    # Duplicate coordinates (nearest-land collapse) rejected cleanly
    bad_payload = _make_mock_open_meteo_payload(g, date(2018, 1, 1), date(2018, 1, 1), duplicate_last_coord=True)
    with pytest.raises(ValueError, match="rectilinear grid|Duplicate spatial grid cells"):
        open_meteo_payload_to_tensor(bad_payload, g, expected_steps=24)

    preflight = build_provider_preflight_summary(RegionalGridConfig())
    assert "blocker_reason" in preflight["cds_preflight"]
    assert preflight["temporal_extent"]["holdout_2025_excluded"] is True


def test_zarr_storage_qa_and_train_only_normalization(tmp_path: Path) -> None:
    g = RegionalGridConfig(grid_height=3, grid_width=3)
    # Construct 2022-12-30 .. 2023-01-02 (96h spanning train/dev boundary cleanly)
    ts = pd.date_range("2022-12-30 00:00", periods=96, freq="1h", tz="UTC")
    rng = np.random.default_rng(7)
    arr = rng.normal(loc=15.0, scale=3.0, size=(96, 11, 3, 3)).astype(np.float32)
    # Enforce valid physical domains for QA
    arr[:, 2] = 65.0 + rng.uniform(-5, 5, size=(96, 3, 3))
    arr[:, 3] = np.abs(rng.normal(0.0, 0.5, size=(96, 3, 3)))
    arr[:, 4] = 1000.0 + rng.normal(0.0, 2.0, size=(96, 3, 3))
    arr[:, 5] = 1015.0 + rng.normal(0.0, 2.0, size=(96, 3, 3))
    arr[:, 6] = np.abs(rng.normal(5.0, 1.5, size=(96, 3, 3)))
    angles = rng.uniform(0, 2 * np.pi, size=(96, 3, 3))
    arr[:, 7] = np.sin(angles)
    arr[:, 8] = np.cos(angles)
    arr[:, 9] = np.clip(50.0 + rng.normal(0, 10, size=(96, 3, 3)), 0, 100)
    arr[:, 10] = np.maximum(0.0, 300.0 * rng.uniform(0, 1, size=(96, 3, 3)))
    elev = np.linspace(0.0, 400.0, 9).reshape(3, 3)

    store = tmp_path / "regional_test.zarr"
    rep = build_regional_zarr_store_from_arrays(
        store_path=store,
        tensor=arr,
        timestamps_utc=ts,
        grid=g,
        elevation_hw=elev,
        time_chunk=24,
    )
    assert rep["dims"]["time"] == 96
    assert rep["static_dims"]["static_channel"] == 3
    qa = validate_regional_store(store, grid=g)
    assert qa["validation_passed"] is True

    # 11 & 12: Train-only normalization parity + dev mutation invariance
    norm_a = RegionalChannelNormalizer().fit_from_zarr(store)
    arr_mut = arr.copy()
    arr_mut[48:] = 9999.0  # Mutate 2023 dev hours wildly
    norm_b = RegionalChannelNormalizer().fit_from_array(arr_mut, ts)
    assert np.allclose(norm_a.mean_, norm_b.mean_, atol=1e-12)
    assert np.allclose(norm_a.std_, norm_b.std_, atol=1e-12)
    # Parity with NumPy float64 reference over strictly < 2023-01-01 rows (first 48h)
    ref_mean = np.mean(arr[:48, 0].astype(np.float64))
    ref_std = np.std(arr[:48, 0].astype(np.float64), ddof=0)
    assert np.isclose(norm_a.mean_[0], ref_mean, atol=1e-12)
    assert np.isclose(norm_a.std_[0], ref_std, atol=1e-12)
    # Bounded directional identity default
    assert norm_a.mean_[7] == 0.0 and norm_a.std_[7] == 1.0

    # log1p + z-score invertibility check
    norm_log = RegionalChannelNormalizer(precip_log1p=True).fit_from_array(arr, ts)
    z_out = norm_log.transform(arr[:8])
    rec = norm_log.inverse_transform(z_out)
    assert np.allclose(rec[:, 3], arr[:8, 3], atol=1e-4)

    # Corrupt Zarr store cloned-cell check
    arr_cloned = np.broadcast_to(arr[:, :, :1, :1], (96, 11, 3, 3)).copy()
    bad_store = tmp_path / "cloned.zarr"
    build_regional_zarr_store_from_arrays(store_path=bad_store, tensor=arr_cloned, timestamps_utc=ts, grid=g, elevation_hw=elev)
    with pytest.raises(ValueError, match="cloned cell"):
        validate_regional_store(bad_store, grid=g)


def test_spatial_and_temporal_leakage_isolation_and_loaders(tmp_path: Path) -> None:
    """Verify all causal window invariants, partition target guards, and NumPy/PyTorch loaders."""
    g = RegionalGridConfig(grid_height=3, grid_width=3)
    # Hourly timeline spanning late 2022 into early 2023 and late 2023 into 2024
    ts_tr = pd.date_range("2022-12-28 00:00", "2023-01-03 23:00", freq="1h", tz="UTC")
    n_t = len(ts_tr)
    rng = np.random.default_rng(123)
    weather = rng.normal(size=(n_t, 11, 3, 3)).astype(np.float32)
    # Encode exact index in channel 0 center cell to trace exact window slicing
    for ti in range(n_t):
        weather[ti, 0, g.center_row, g.center_col] = float(ti)

    # Train origin inside 2022 whose +24h stays inside 2022 (2022-12-30 23:00 -> +24h = 2022-12-31 23:00)
    tr_df = pd.DataFrame(
        {
            "forecast_origin": [pd.Timestamp("2022-12-30 23:00", tz="UTC")],
            "target_temperature_24h": [np.float32(20.5)],
            "target_rain_24h": [1],
            "target_precipitation_sum_24h": [np.float32(3.2)],
        }
    )
    win_tr = SpatiotemporalWindowIndex.build(
        store_timestamps_utc=ts_tr,
        targets_df=tr_df,
        split="train",
        lookback_hours=24,
        grid=g,
        mode="spatiotemporal",
        target_mode="multitask",
    )
    ds_tr = RegionalWeatherDataset(window_index=win_tr, weather_array=weather)
    x0, y0 = ds_tr[0]
    assert x0.shape == (24, 11, 3, 3)
    pos0 = int(win_tr.origin_indices[0])
    # 1. Input window ends strictly at t (pos0), starts at pos0 - 23
    assert np.allclose(x0[:, 0, g.center_row, g.center_col], np.arange(pos0 - 23, pos0 + 1, dtype=np.float32))

    # 2. Mutating future (> pos0) observations NEVER changes earlier windows
    weather_future_mut = weather.copy()
    weather_future_mut[pos0 + 1 :] = 1e6
    ds_tr_mut = RegionalWeatherDataset(window_index=win_tr, weather_array=weather_future_mut)
    x0_mut, _ = ds_tr_mut[0]
    assert np.array_equal(x0, x0_mut)

    # 3. Cross-partition causal history: dev origin 2023-01-01 00:00 uses 2022-12-31 historical context cleanly
    dev_df = pd.DataFrame(
        {
            "forecast_origin": [pd.Timestamp("2023-01-01 00:00", tz="UTC")],
            "target_temperature_24h": [np.float32(18.0)],
            "target_rain_24h": [0],
            "target_precipitation_sum_24h": [np.float32(0.0)],
        }
    )
    win_dev = SpatiotemporalWindowIndex.build(
        store_timestamps_utc=ts_tr,
        targets_df=dev_df,
        split="dev",
        lookback_hours=24,
        grid=g,
        mode="temporal",
        target_mode="regression",
    )
    ds_dev = RegionalWeatherDataset(window_index=win_dev, weather_array=weather)
    x_dev, _ = ds_dev[0]
    assert x_dev.shape == (24, 11)
    assert float(x_dev[-1, 0]) == float(list(ts_tr).index(pd.Timestamp("2023-01-01 00:00", tz="UTC")))

    # 6, 7, 8: Partition boundary checks reject labels crossing into next partition
    bad_tr_cross = pd.DataFrame(
        {
            "forecast_origin": [pd.Timestamp("2022-12-31 12:00", tz="UTC")],
            "target_temperature_24h": [np.float32(15.0)],
            "target_rain_24h": [0],
            "target_precipitation_sum_24h": [np.float32(0.0)],
        }
    )
    with pytest.raises(PermissionError, match="crosses partition boundary"):
        SpatiotemporalWindowIndex.build(store_timestamps_utc=ts_tr, targets_df=bad_tr_cross, split="train", lookback_hours=24, grid=g)

    ts_eval = pd.date_range("2024-12-28 00:00", "2024-12-31 23:00", freq="1h", tz="UTC")
    bad_ev_cross = pd.DataFrame(
        {
            "forecast_origin": [pd.Timestamp("2024-12-31 06:00", tz="UTC")],
            "target_temperature_24h": [np.float32(15.0)],
            "target_rain_24h": [0],
            "target_precipitation_sum_24h": [np.float32(0.0)],
        }
    )
    with pytest.raises(PermissionError, match="crosses partition boundary"):
        SpatiotemporalWindowIndex.build(store_timestamps_utc=ts_eval, targets_df=bad_ev_cross, split="eval", lookback_hours=24, grid=g)

    # 10. Missing hours rejected
    ts_gap = ts_tr.delete(10)
    with pytest.raises(ValueError, match="Missing hours"):
        SpatiotemporalWindowIndex.build(store_timestamps_utc=ts_gap, targets_df=tr_df, split="train", lookback_hours=24, grid=g)

    # Target columns forbidden inside hybrid tabular features
    with pytest.raises(ValueError, match="Forbidden target"):
        SpatiotemporalWindowIndex.build(
            store_timestamps_utc=ts_tr,
            targets_df=tr_df,
            split="train",
            lookback_hours=1,
            grid=g,
            mode="hybrid",
            tabular_cols=["target_temperature_24h"],
        )

    # Loaders & chronological order enforcement + Zarr PyTorch multiprocessing test
    store_p = tmp_path / "loader.zarr"
    build_regional_zarr_store_from_arrays(store_path=store_p, tensor=weather, timestamps_utc=ts_tr, grid=g)
    pt_ds_dev = TorchRegionalDataset(RegionalWeatherDataset(window_index=win_dev, store_path=store_p))
    with pytest.raises(ValueError, match="Chronological ordering required"):
        create_pytorch_dataloader(pt_ds_dev, batch_size=1, shuffle=True)

    # NumPy iterator & PyTorch DataLoader shapes across spatial/temporal/spatiotemporal
    win_spatial = SpatiotemporalWindowIndex.build(store_timestamps_utc=ts_tr, targets_df=tr_df, split="train", lookback_hours=1, grid=g, mode="spatial", target_mode="classification")
    ds_sp = RegionalWeatherDataset(window_index=win_spatial, store_path=store_p, include_static=True)
    xb_np, yb_np = next(iter(NumPyBatchIterator(ds_sp, batch_size=1, shuffle=False)))
    assert xb_np.shape == (1, 14, 3, 3)  # 11 dynamic + 3 static channels
    assert yb_np.dtype == np.int64

    import torch

    pt_sp = TorchRegionalDataset(ds_sp)
    xb_pt, yb_pt = next(iter(create_pytorch_dataloader(pt_sp, batch_size=1, num_workers=0)))
    assert tuple(xb_pt.shape) == (1, 14, 3, 3)
    assert yb_pt.dtype == torch.int64


def test_multiworker_zarr_dataloader_and_cli_roundtrip(tmp_path: Path) -> None:
    from earthcast.regional.cli import prepare_main, validate_main

    g = RegionalGridConfig(grid_height=3, grid_width=3)
    raw_dir = tmp_path / "raw"
    prov = OpenMeteoRegionalProvider(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json=_make_mock_open_meteo_payload(g, date(2022, 12, 29), date(2022, 12, 31)),
            )
        ),
        min_request_interval_sec=0.0,
    )
    download_regional_partitions(
        raw_dir=raw_dir,
        grid=g,
        start_date=date(2022, 12, 29),
        end_date=date(2022, 12, 31),
        granularity="single",
        provider=prov,
    )

    store_p = tmp_path / "test_cli.zarr"
    rep_p = tmp_path / "reports"
    assert prepare_main(["--raw-manifest", str(raw_dir / "download-manifest.json"), "--store-path", str(store_p), "--reports-dir", str(rep_p), "--time-chunk", "24"]) == 0
    assert validate_main(["--store-path", str(store_p), "--reports-dir", str(rep_p), "--skip-target-alignment"]) == 0
    assert (rep_p / "storage-report.json").exists()
    assert (rep_p / "regional-quality-report.json").exists()

    ds = open_regional_xarray(store_p)
    ts_utc = pd.DatetimeIndex(pd.to_datetime(ds["time"].values, utc=True))
    ds.close()

    tr_df = pd.DataFrame(
        {
            "forecast_origin": [
                pd.Timestamp("2022-12-30 06:00", tz="UTC"),
                pd.Timestamp("2022-12-30 07:00", tz="UTC"),
                pd.Timestamp("2022-12-30 08:00", tz="UTC"),
                pd.Timestamp("2022-12-30 09:00", tz="UTC"),
            ],
            "target_temperature_24h": np.array([15.0, 16.0, 17.0, 18.0], dtype=np.float32),
            "target_rain_24h": np.array([0, 1, 0, 1], dtype=np.int64),
            "target_precipitation_sum_24h": np.array([0.0, 2.0, 0.2, 4.0], dtype=np.float32),
        }
    )
    win = SpatiotemporalWindowIndex.build(store_timestamps_utc=ts_utc, targets_df=tr_df, split="train", lookback_hours=12, grid=g, mode="spatiotemporal")
    pt_ds = TorchRegionalDataset(RegionalWeatherDataset(window_index=win, store_path=store_p))
    dl = create_pytorch_dataloader(pt_ds, batch_size=2, shuffle=True, num_workers=2, seed=42)
    batches = list(dl)
    assert len(batches) == 2
    assert tuple(batches[0][0].shape) == (2, 12, 11, 3, 3)


def test_full_content_fingerprint_detects_middle_corruption_and_is_stable(tmp_path: Path) -> None:
    import zarr
    from earthcast.regional.storage import (
        compute_full_content_fingerprint,
        compute_zarr_full_content_fingerprint,
        open_regional_zarr_arrays,
    )

    g = RegionalGridConfig(grid_height=3, grid_width=3)
    ts = pd.date_range("2022-01-01 00:00", periods=120, freq="1h", tz="UTC")
    rng = np.random.default_rng(11)
    arr = rng.normal(loc=12.0, scale=2.0, size=(120, 11, 3, 3)).astype(np.float32)
    arr[:, 2] = 65.0
    arr[:, 3] = 0.2
    arr[:, 4] = 995.0
    arr[:, 5] = 1012.0
    arr[:, 6] = 8.0
    arr[:, 7] = 0.0
    arr[:, 8] = 1.0
    arr[:, 9] = 40.0
    arr[:, 10] = 100.0
    elev = np.linspace(0.0, 200.0, 9).reshape(3, 3)

    store_p = tmp_path / "fp_test.zarr"
    rep = build_regional_zarr_store_from_arrays(
        store_path=store_p,
        tensor=arr,
        timestamps_utc=ts,
        grid=g,
        elevation_hw=elev,
        time_chunk=24,
    )
    fp1 = rep["full_content_fingerprint_sha256"]
    fp2 = compute_zarr_full_content_fingerprint(store_p, chunk_hours=24)
    fp_mem = compute_full_content_fingerprint(
        weather_source=arr,
        static_array=open_regional_zarr_arrays(store_p)[1][:],
        timestamps_utc=ts,
        grid=g,
        chunk_hours=24,
    )
    assert fp1 == fp2 == fp_mem

    # Mutate ONE single value strictly in the middle of the dataset (t=60, NOT in first/last 24h)
    root = zarr.open_group(str(store_p), mode="r+")
    root["weather"][60, 0, 1, 1] = float(root["weather"][60, 0, 1, 1]) + 1.5
    fp_corrupted = compute_zarr_full_content_fingerprint(store_p, chunk_hours=24)
    assert fp_corrupted != fp1
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        validate_regional_store(store_p, grid=g)


def test_resume_manifest_compatibility_corrupted_raw_and_prebuild_checks(tmp_path: Path) -> None:
    import gzip

    g = RegionalGridConfig(grid_height=3, grid_width=3)
    raw_dir = tmp_path / "raw"

    def _handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params
        s_d = date.fromisoformat(q["start_date"])
        e_d = date.fromisoformat(q["end_date"])
        return httpx.Response(200, json=_make_mock_open_meteo_payload(g, s_d, e_d))

    prov = OpenMeteoRegionalProvider(transport=httpx.MockTransport(_handler), min_request_interval_sec=0.0)
    download_regional_partitions(
        raw_dir=raw_dir,
        grid=g,
        start_date=date(2018, 1, 1),
        end_date=date(2018, 1, 4),
        granularity="single",
        provider=prov,
    )

    # 1. Incompatible grid / date config rejected against existing manifest
    with pytest.raises(ValueError, match="grid"):
        download_regional_partitions(
            raw_dir=raw_dir,
            grid=RegionalGridConfig(grid_height=5, grid_width=5),
            start_date=date(2018, 1, 1),
            end_date=date(2018, 1, 4),
            granularity="single",
            provider=prov,
        )

    # 2. Incorrect date range inside payload vs requested dates rejected cleanly
    wrong_payload = _make_mock_open_meteo_payload(g, date(2018, 2, 1), date(2018, 2, 2))
    with pytest.raises(ValueError, match="Partition start timestamp"):
        open_meteo_payload_to_tensor(
            wrong_payload,
            g,
            expected_start_date=date(2018, 1, 1),
            expected_end_date=date(2018, 1, 2),
        )

    # 3. Corrupted raw partition checksum rejected on resume and pre-build
    raw_file = raw_dir / "era5_3x3_2018-01-01_2018-01-04.json.gz"
    raw_file.write_bytes(gzip.compress(b"[]"))
    with pytest.raises(ValueError, match="SHA-256|Checksum mismatch"):
        download_regional_partitions(
            raw_dir=raw_dir,
            grid=g,
            start_date=date(2018, 1, 1),
            end_date=date(2018, 1, 4),
            granularity="single",
            provider=prov,
        )
    with pytest.raises(ValueError, match="SHA-256|Checksum mismatch"):
        build_regional_zarr_from_manifest(
            raw_manifest_path=raw_dir / "download-manifest.json",
            store_path=tmp_path / "out.zarr",
            reports_dir=tmp_path / "rep",
            allow_partial=False,
        )

    # 4. Path outside permitted raw_dir rejected before read
    m_path = raw_dir / "download-manifest.json"
    m_data = json.loads(m_path.read_text(encoding="utf-8"))
    outside = tmp_path / "outside.json.gz"
    outside.write_bytes(b"abc")
    first_pid = next(iter(m_data["partitions"]))
    m_data["partitions"][first_pid]["file_path"] = str(outside)
    m_path.write_text(json.dumps(m_data), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes permitted raw directory"):
        build_regional_zarr_from_manifest(
            raw_manifest_path=m_path,
            store_path=tmp_path / "out2.zarr",
            reports_dir=tmp_path / "rep2",
            allow_partial=False,
        )


def test_safe_zarr_replacement_preserves_existing_store_and_partial_policy(tmp_path: Path) -> None:
    from earthcast.regional.storage import compute_zarr_full_content_fingerprint, open_regional_zarr_arrays

    g = RegionalGridConfig(grid_height=3, grid_width=3)
    ts = pd.date_range("2022-12-30 00:00", periods=48, freq="1h", tz="UTC")
    rng = np.random.default_rng(19)
    arr1 = rng.normal(loc=14.0, scale=2.0, size=(48, 11, 3, 3)).astype(np.float32)
    store_p = tmp_path / "safe_store.zarr"
    rep1 = build_regional_zarr_store_from_arrays(
        store_path=store_p,
        tensor=arr1,
        timestamps_utc=ts,
        grid=g,
        is_complete=True,
        time_chunk=24,
    )
    fp_original = rep1["full_content_fingerprint_sha256"]

    # Failed replacement via pre_publish_validator must restore/preserve previous store completely
    arr2 = arr1 + 5.0

    def _boom(_tmp_store: Path) -> None:
        raise RuntimeError("Simulated validation failure before publish")

    with pytest.raises(RuntimeError, match="Simulated validation failure"):
        build_regional_zarr_store_from_arrays(
            store_path=store_p,
            tensor=arr2,
            timestamps_utc=ts,
            grid=g,
            is_complete=True,
            time_chunk=24,
            pre_publish_validator=_boom,
        )
    assert compute_zarr_full_content_fingerprint(store_p) == fp_original
    assert not any(tmp_path.glob("*.tmp.*"))
    assert not any(tmp_path.glob("*.bak.*"))

    # Partial store rejected by default across storage, validation, normalizer, and dataset; allowed with allow_partial=True
    partial_p = tmp_path / "partial.zarr"
    build_regional_zarr_store_from_arrays(
        store_path=partial_p,
        tensor=arr1,
        timestamps_utc=ts,
        grid=g,
        is_complete=False,
        time_chunk=24,
    )
    with pytest.raises(ValueError, match="partial"):
        open_regional_xarray(partial_p)
    with pytest.raises(ValueError, match="partial"):
        open_regional_zarr_arrays(partial_p)
    with pytest.raises(ValueError, match="partial"):
        validate_regional_store(partial_p, grid=g)
    with pytest.raises(ValueError, match="partial"):
        RegionalChannelNormalizer().fit_from_zarr(partial_p)

    # Opt-in allow_partial=True succeeds cleanly
    ds_part = open_regional_xarray(partial_p, allow_partial=True)
    assert ds_part.sizes["time"] == 48
    ds_part.close()


def _write_synthetic_target_parquets(base: Path) -> dict[str, Path]:
    """Create canonical-schema synthetic train/val regression & classification parquets (zero 2025 access)."""
    tr_origins = pd.date_range("2022-12-30 00:00", periods=6, freq="1h", tz="UTC")
    val_origins = pd.to_datetime(
        [
            "2023-01-02 00:00",
            "2023-01-02 01:00",
            "2023-01-02 02:00",
            "2023-01-02 03:00",
            "2024-01-02 00:00",
            "2024-01-02 01:00",
            "2024-01-02 02:00",
            "2024-01-02 03:00",
        ],
        utc=True,
    )

    def _make_reg(origins: pd.DatetimeIndex) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "forecast_origin": origins,
                "target_timestamp": origins + pd.Timedelta(hours=24),
                "target_temperature_24h": np.linspace(12.0, 18.0, len(origins), dtype=np.float32),
                "temperature_2m": np.linspace(10.0, 15.0, len(origins), dtype=np.float32),
                "relative_humidity_2m": np.full(len(origins), 60.0, dtype=np.float32),
            }
        )

    def _make_cls(origins: pd.DatetimeIndex) -> pd.DataFrame:
        p_sum = np.array([0.0 if i % 2 == 0 else 2.5 for i in range(len(origins))], dtype=np.float32)
        return pd.DataFrame(
            {
                "forecast_origin": origins,
                "target_timestamp": origins + pd.Timedelta(hours=24),
                "target_precipitation_sum_24h": p_sum,
                "target_rain_24h": (p_sum >= 1.0).astype(np.int64),
            }
        )

    reg_tr = base / "train_24h.parquet"
    reg_val = base / "validation_24h.parquet"
    cls_tr = base / "classification_train_24h.parquet"
    cls_val = base / "classification_validation_24h.parquet"
    _make_reg(tr_origins).to_parquet(reg_tr, index=False)
    _make_reg(val_origins).to_parquet(reg_val, index=False)
    _make_cls(tr_origins).to_parquet(cls_tr, index=False)
    _make_cls(val_origins).to_parquet(cls_val, index=False)

    f_manifest = base / "feature-manifest.json"
    f_manifest.write_text(
        json.dumps(
            {
                "target": {"name": "target_temperature_24h"},
                "features": [{"feature_name": "temperature_2m"}, {"feature_name": "relative_humidity_2m"}],
            }
        ),
        encoding="utf-8",
    )
    return {
        "reg_train_path": reg_tr,
        "reg_val_path": reg_val,
        "cls_train_path": cls_tr,
        "cls_val_path": cls_val,
        "feature_manifest_path": f_manifest,
    }


def test_trusted_target_alignment_validation_and_holdout_guards(tmp_path: Path) -> None:
    from earthcast.regional.windows import load_trusted_aligned_targets

    paths = _write_synthetic_target_parquets(tmp_path)
    df, cols = load_trusted_aligned_targets(split="train", include_tabular=True, require_canonical_paths=False, **paths)
    assert len(df) == 6
    assert cols == ["temperature_2m", "relative_humidity_2m"]

    # Wrong SHA-256 rejected before reading
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_trusted_aligned_targets(
            split="train",
            require_canonical_paths=False,
            expected_reg_train_sha256="0" * 64,
            **paths,
        )

    # Canonical path requirement rejects synthetic non-canonical path
    with pytest.raises(ValueError, match="canonical"):
        load_trusted_aligned_targets(split="train", require_canonical_paths=True, **paths)

    # Horizon mismatch (+12h instead of +24h) rejected
    bad_ts_df = pd.read_parquet(paths["reg_train_path"])
    bad_ts_df["target_timestamp"] = pd.to_datetime(bad_ts_df["forecast_origin"], utc=True) + pd.Timedelta(hours=12)
    bad_ts_df.to_parquet(paths["reg_train_path"], index=False)
    with pytest.raises(ValueError, match="forecast_origin \\+ 24h"):
        load_trusted_aligned_targets(split="train", require_canonical_paths=False, **paths)

    # Restore good reg_tr and verify binary label inconsistency rejected
    paths = _write_synthetic_target_parquets(tmp_path)
    bad_cls = pd.read_parquet(paths["cls_train_path"])
    bad_cls.loc[0, "target_precipitation_sum_24h"] = 5.0
    bad_cls.loc[0, "target_rain_24h"] = 0
    bad_cls.to_parquet(paths["cls_train_path"], index=False)
    with pytest.raises(ValueError, match="Binary precipitation label inconsistency"):
        load_trusted_aligned_targets(split="train", require_canonical_paths=False, **paths)

    # Holdout 2025 filename rejected before read
    holdout_p = tmp_path / "test_2025.parquet"
    with pytest.raises(ValueError, match="holdout|test|2025"):
        load_trusted_aligned_targets(
            split="train",
            require_canonical_paths=False,
            reg_train_path=holdout_p,
            reg_val_path=paths["reg_val_path"],
            cls_train_path=paths["cls_train_path"],
            cls_val_path=paths["cls_val_path"],
        )


def test_cnn_readiness_verification_complete_vs_partial(tmp_path: Path) -> None:
    from earthcast.regional.analysis import verify_cnn_readiness

    tp = _write_synthetic_target_parquets(tmp_path)
    g = RegionalGridConfig(grid_height=3, grid_width=3)
    ts_all = pd.date_range("2022-12-29 00:00", "2024-01-03 00:00", freq="1h", tz="UTC")
    rng = np.random.default_rng(99)
    arr = rng.normal(loc=15.0, scale=2.0, size=(len(ts_all), 11, 3, 3)).astype(np.float32)
    elev = np.linspace(0.0, 200.0, 9).reshape(3, 3)

    complete_store = tmp_path / "complete_cnn.zarr"
    build_regional_zarr_store_from_arrays(
        store_path=complete_store,
        tensor=arr,
        timestamps_utc=ts_all,
        grid=g,
        elevation_hw=elev,
        is_complete=True,
        time_chunk=168,
    )
    rep_dir = tmp_path / "reports"
    ready_rep = verify_cnn_readiness(
        store_path=complete_store,
        reports_dir=rep_dir,
        require_canonical_paths=False,
        allow_partial=False,
        batch_size=2,
        lookback_hours=12,
        target_paths=tp,
    )
    assert ready_rep["cnn_ready"] is True
    assert ready_rep["checks_count"] == 30  # 3 splits x 5 modes x 2 target modes
    assert ready_rep["dev_eval_chronological_order_enforced"] is True
    assert (rep_dir / "cnn-readiness-report.json").exists()

    # Partial store MUST fail cnn_ready even with allow_partial=True
    partial_store = tmp_path / "partial_cnn.zarr"
    build_regional_zarr_store_from_arrays(
        store_path=partial_store,
        tensor=arr,
        timestamps_utc=ts_all,
        grid=g,
        elevation_hw=elev,
        is_complete=False,
        time_chunk=168,
    )
    not_ready_rep = verify_cnn_readiness(
        store_path=partial_store,
        reports_dir=rep_dir,
        require_canonical_paths=False,
        allow_partial=True,
        batch_size=2,
        lookback_hours=12,
        target_paths=tp,
    )
    assert not_ready_rep["cnn_ready"] is False


def test_task11_1_review_fixes_normalizer_coordinates_nondefault_grid_and_preflight(tmp_path: Path) -> None:
    import zarr
    from earthcast.regional.dataset import build_regional_dataset
    from earthcast.regional.storage import compute_zarr_full_content_fingerprint, verify_zarr_stored_coordinates
    from earthcast.regional.validation import run_regional_experiment_preflight

    tp = _write_synthetic_target_parquets(tmp_path)
    # 1. Non-default odd-sized rectangular grid (5x7 instead of default 9x9)
    g_custom = RegionalGridConfig(grid_height=5, grid_width=7)
    ts_all = pd.date_range("2022-12-29 00:00", "2024-01-03 23:00", freq="1h", tz="UTC")
    rng = np.random.default_rng(77)
    n_t = len(ts_all)
    arr = rng.normal(loc=15.0, scale=2.5, size=(n_t, 11, 5, 7)).astype(np.float32)
    arr[:, 2] = np.clip(65.0 + rng.uniform(-5, 5, size=(n_t, 5, 7)), 5, 99)
    arr[:, 3] = np.abs(rng.normal(0.0, 0.5, size=(n_t, 5, 7)))
    arr[:, 4] = 995.0 + rng.normal(0.0, 2.0, size=(n_t, 5, 7))
    arr[:, 5] = 1012.0 + rng.normal(0.0, 2.0, size=(n_t, 5, 7))
    arr[:, 6] = np.abs(rng.normal(8.0, 1.5, size=(n_t, 5, 7)))
    angles = rng.uniform(0, 2 * np.pi, size=(n_t, 5, 7))
    arr[:, 7] = np.sin(angles)
    arr[:, 8] = np.cos(angles)
    arr[:, 9] = np.clip(40.0 + rng.normal(0, 10, size=(n_t, 5, 7)), 0, 100)
    arr[:, 10] = np.maximum(0.0, 250.0 * rng.uniform(0, 1, size=(n_t, 5, 7)))
    elev = np.linspace(0.0, 300.0, 35).reshape(5, 7)

    store_p = tmp_path / "custom_5x7.zarr"
    rep = build_regional_zarr_store_from_arrays(
        store_path=store_p,
        tensor=arr,
        timestamps_utc=ts_all,
        grid=g_custom,
        elevation_hw=elev,
        is_complete=True,
        time_chunk=168,
    )
    assert rep["fingerprint_version"] == "full_content_v2"
    norm = RegionalChannelNormalizer().fit_from_zarr(store_p)
    norm_path = tmp_path / "norm.json"
    norm.save(norm_path)

    # build_regional_dataset automatically reads grid (5, 7) from store attrs and validates normalizer
    ds_tr_sp = build_regional_dataset(
        store_path=store_p,
        split="train",
        lookback_hours=1,
        mode="spatial",
        normalizer=norm,
        require_canonical_paths=False,
        target_paths=tp,
    )
    x0, _ = ds_tr_sp[0]
    assert x0.shape == (11, 5, 7)

    # 2. Normalizer fingerprint mismatch & stale partial normalizer rejection
    bad_norm = RegionalChannelNormalizer.from_dict({**norm.to_dict(), "dataset_fingerprint": "deadbeef" * 8})
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        build_regional_dataset(
            store_path=store_p,
            split="train",
            lookback_hours=1,
            mode="spatial",
            normalizer=bad_norm,
            require_canonical_paths=False,
            target_paths=tp,
        )
    # Explicit synthetic override allows testing when intentionally configured
    ds_override = build_regional_dataset(
        store_path=store_p,
        split="train",
        lookback_hours=1,
        mode="spatial",
        normalizer=bad_norm,
        require_canonical_paths=False,
        allow_synthetic_normalizer_mismatch=True,
        target_paths=tp,
    )
    assert ds_override[0][0].shape == (11, 5, 7)

    # Stale partial normalizer rejected when require_canonical_normalizer_period=True
    with pytest.raises(ValueError, match="does not match full canonical 2015-2022 period|sample count"):
        build_regional_dataset(
            store_path=store_p,
            split="train",
            lookback_hours=1,
            mode="spatial",
            normalizer=norm,
            require_canonical_paths=False,
            require_canonical_normalizer_period=True,
            target_paths=tp,
        )

    # 3. Preflight check succeeds cleanly before corruption
    pref_rep = run_regional_experiment_preflight(
        store_path=store_p,
        normalizer_path=norm_path,
        reports_dir=tmp_path / "pref_reports",
        require_canonical_paths=False,
        require_readiness_report=False,
        target_paths=tp,
    )
    assert pref_rep["preflight_passed"] is True
    assert (tmp_path / "pref_reports" / "regional-preflight-report.json").exists()

    # 4. Stored coordinate corruption changes fingerprint and is caught by coordinate & store validation
    fp_orig = rep["full_content_fingerprint_sha256"]
    root = zarr.open_group(str(store_p), mode="r+")
    root["latitude"][0] = 90.0
    assert compute_zarr_full_content_fingerprint(store_p) != fp_orig
    with pytest.raises(ValueError, match="descending|mismatch"):
        verify_zarr_stored_coordinates(store_p, grid=g_custom)
    with pytest.raises(ValueError, match="descending|mismatch"):
        validate_regional_store(store_p, grid=g_custom)
