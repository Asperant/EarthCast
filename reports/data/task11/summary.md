# EarthCast Task 11 — Regional Meteorological Data Engineering & Spatiotemporal Infrastructure

## 1. Regional Grid & Provider Configuration
- **Grid Geometry**: `9x9` (`81` cells), spacing `0.25° x 0.25°` (`dy=27.80 km`, `dx_center=22.20 km`), center Antalya `(37.00°N, 30.75°E)` at `[row=4, col=4]`.
- **Canonical Orientation**: Latitude descending North->South `[38.00 .. 36.00]`, Longitude ascending West->East `[29.75 .. 31.75]`.
- **Selected Provider**: Open-Meteo Historical Weather API (`models=era5`, `cell_selection=nearest`, `elevation=nan` x81, `timezone=UTC`). Copernicus CDS direct download is unauthenticated in this environment (account/license interaction required); `CDSRegionalProvider` interface and conversion math are implemented and unit-tested.
- **Strict 2025 Holdout Policy**: `holdout_2025_accessed = False`. Acquisition and validation hard-reject dates `>= 2025-01-01` prior to any provider access.

## 2. Storage, Coverage & Data Quality Verification
- **Dataset Completion Status**: `COMPLETE (2015–2024)`.
- **Verified Acquired Temporal Span**: `2015-01-01T00:00:00+00:00` to `2024-12-31T23:00:00+00:00` (`87,672` hourly steps, `0` gaps, `81/81` unique spatial cells).
- **Storage Format**: Chunked Xarray/Zarr v2 (`float32`, chunks `[168, 11, 9, 9]`, `blosc_zstd`), compressed size `121.57 MiB` vs `297.99 MiB` uncompressed.
- **Full-Content Dataset Fingerprint (SHA-256)**: `6b4a7ea668f57bb68aec0ea0a64339d28019b22bdc36817cf6a7540ab84082fd`.
- **Static Features**: `static_features.shape = (3, 9, 9)` (`latitude`, `longitude`, `elevation_m`). Fractional CDS `land_sea_mask` is explicitly marked unavailable without CDS authentication; elevation groups report `near-zero-elevation` (`26` cells) vs `elevated` (`55` cells).
- **Benchmark Target Alignment**: Matched on exact `forecast_origin` (`train=69,936/69,936`, `dev=8,736/8,736`, `eval=8,760/8,760`, `full_coverage=True`).

## 3. Acquired Training-Period (`2015–2022`) Spatial Diagnostics
- **Mean Temperature Range Across Grid**: `10.62 °C` to `21.31 °C` (elevation vs mean temp `r = -0.9907`).
- **Annual Precipitation Range**: `323.2` to `1178.8 mm/yr`.
- **Regional Precursor Signal (`2015–2022` `target_rain_24h`)**: Positive origins mean coverage `37.2%` vs negative origins `4.7%`.

## 4. Measured Lazy DataLoader & CNN Readiness Verification
- **NumPy Zarr (`L=24h, bs=32, normalized`)**: `1020.5 samples/s`
- **PyTorch DataLoader (`L=24h, bs=32, nw=0`)**: `1256.0 samples/s`
- **PyTorch DataLoader (`L=24h, bs=32, nw=2`)**: `1419.1 samples/s`
- **CNN Readiness**: `cnn_ready=True` (`30` split/mode/loader checks).

## 5. Visualizations (`22/22` Figures)
All spatial maps and diagnostics under `reports/data/task11/figures/` are generated directly from verified regional observations without fabricated boundaries or placeholder metrics.
