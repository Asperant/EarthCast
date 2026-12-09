# EarthCast Task 11 — Regional Meteorological Data Engineering & Spatiotemporal Infrastructure

## 1. Regional Grid & Provider Configuration
- **Grid Geometry**: `9x9` (`81` cells), spacing `0.25° x 0.25°` (`dy=27.80 km`, `dx_center=22.20 km`), center Antalya `(37.00°N, 30.75°E)` at `[row=4, col=4]`.
- **Canonical Orientation**: Latitude descending North->South `[38.00 .. 36.00]`, Longitude ascending West->East `[29.75 .. 31.75]`.
- **Selected Provider**: Open-Meteo Historical Weather API (`models=era5`, `cell_selection=nearest`, `elevation=nan` x81, `timezone=UTC`). Copernicus CDS direct download is unauthenticated in this environment (account/license interaction required); `CDSRegionalProvider` interface and conversion math are implemented and unit-tested.
- **Strict 2025 Holdout Policy**: `holdout_2025_accessed = False`. Acquisition and validation hard-reject dates `>= 2025-01-01` prior to any provider access.

## 2. Storage, Coverage & Data Quality Verification
- **Dataset Completion Status**: `PARTIAL DUE TO PROVIDER DAILY QUOTA (43,824 / 87,672 planned hours; pending 2020–2024 resumes cleanly after quota reset)`.
- **Verified Acquired Temporal Span**: `2015-01-01T00:00:00+00:00` to `2019-12-31T23:00:00+00:00` (`43,824` hourly steps, `0` gaps, `81/81` unique spatial cells).
- **Storage Format**: Chunked Xarray/Zarr v2 (`float32`, chunks `[168, 11, 9, 9]`, `blosc_zstd`), compressed size `60.81 MiB` vs `148.95 MiB` uncompressed.
- **Static Features**: `static_features.shape = (3, 9, 9)` (`latitude`, `longitude`, `elevation_m`). Fractional CDS `land_sea_mask` is explicitly marked unavailable without CDS authentication.
- **Benchmark Target Alignment**: Matched on exact `forecast_origin` (`train=43,656/69,936`, `dev=0/8,736`, `eval=0/8,760`, `full_coverage=False`).

## 3. Acquired Training-Period (`2015–2019`) Spatial Diagnostics
- **Mean Temperature Range Across Grid**: `10.50 °C` to `21.28 °C` (elevation vs mean temp `r = -0.9909`).
- **Annual Precipitation Range**: `346.0` to `1256.8 mm/yr`.
- **Regional Precursor Signal (`2015–2019` `target_rain_24h`)**: Positive origins mean coverage `37.1%` vs negative origins `4.6%`.

## 4. Measured Lazy DataLoader Performance
- **NumPy Zarr (`L=24h, bs=32, normalized`)**: `1159.7 samples/s`
- **PyTorch DataLoader (`L=24h, bs=32, nw=0`)**: `1105.2 samples/s`
- **PyTorch DataLoader (`L=24h, bs=32, nw=2`)**: `1349.5 samples/s`

## 5. Visualizations (`22/22` Figures)
All spatial maps and diagnostics under `reports/data/task11/figures/` are generated directly from verified regional observations without fabricated boundaries or placeholder metrics.
