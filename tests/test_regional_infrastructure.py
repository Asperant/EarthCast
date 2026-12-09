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

