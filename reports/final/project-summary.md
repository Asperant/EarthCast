# EarthCast Final Project Summary

EarthCast is an end-to-end meteorological forecasting research and production MLOps platform for **Antalya, Turkey (37.00°N, 30.75°E)** built over 18 structured tasks.

- **Primary Temperature Model (`reg_t12_flat_140f_mlp`)**: 81,665 parameters; predicts `t+24h` temperature in °C. Audited 2025 holdout RMSE: `1.6236 °C`, MAE: `1.2511 °C`, R2: `0.9652`.
- **Primary Precipitation Ensemble (`cls_st_equal_probability_ensemble`)**: 4 Task 15 spatiotemporal models weighted equally (`0.25` each) with frozen threshold `0.40`; predicts `P(cumulative rain t+1h..t+24h >= 1.0 mm)`. Audited 2025 holdout AP: `0.9104`, ROC-AUC: `0.9682`, F1: `0.8173`.
- **Production Stack**: FastAPI (`earthcast-api`) + SQLite WAL monitoring + React/TypeScript/ECharts SPA behind Nginx (`earthcast-web`) orchestrated via Docker Compose.
