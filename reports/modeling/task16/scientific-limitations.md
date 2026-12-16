# EarthCast Scientific & Operational Limitations

1. **Retrospective ERA5 Reanalysis**: Models were trained and evaluated on consistent historical ERA5 reanalysis (`2015–2025`), not live operational numerical weather prediction (NWP) or real-time observation streams where ERA5 availability lags behind real time.
2. **Single Region & Surface Variables**: The study covers Antalya (`37.0°N, 30.75°E`, `9×9` `0.25°` grid) using surface-level meteorological variables without upper-air pressure levels or operational NWP ensemble fields.
3. **Legacy DEM vs Native Grid Offset**: Legacy single-cell targets use `53 m` DEM-adjusted Open-Meteo series, whereas the `9×9` regional grid uses native `elevation=nan` ERA5 coordinates; legacy current-temperature residual baselines are preserved explicitly.
4. **Overlapping 24h Horizons & One Independent Year**: Hourly forecast origins share overlapping 24-hour target windows (mitigated via `24h` and `168h` contiguous block bootstrap), and `2025` represents a single independent holdout year (`2024` was reused during architecture development).
5. **Summer Convective Rain & Operational Readiness**: Convective `JJA` precipitation remains recall-limited globally; portable production bundles are verified for retrospective offline inference, while operational serving contracts and monitoring belong to Task 17.
