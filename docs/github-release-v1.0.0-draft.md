# GitHub Repository Presentation & Release v1.0.0 Draft

> **Note**: Prepared for owner review. Do not publish release or change repository visibility without explicit owner approval.

## Repository Description
> Retrospective weather forecasting research platform with from-scratch machine learning, spatiotemporal modeling, FastAPI model serving, and MLOps monitoring.

## Suggested Topics
`machine-learning` `deep-learning` `weather-forecasting` `meteorology` `time-series` `spatiotemporal` `era5` `numpy` `pytorch` `fastapi` `react` `mlops` `scientific-computing`

---

## Release Draft: `earthcast-v1.0.0`

### Highlights
- **Frozen Production Models (`earthcast-v1.0.0`)**:
  - **Temperature (`t+24h`, °C)**: `reg_t12_flat_140f_mlp` (81,665 params; 2025 audited holdout RMSE `1.6236 °C`, MAE `1.2511 °C`, R2 `0.9652`).
  - **Precipitation (`t+1h..t+24h >= 1.0 mm`)**: `cls_st_equal_probability_ensemble` (4 spatiotemporal members @ `0.25` weights, frozen threshold `0.40`; 2025 audited holdout AP `0.9104`, ROC-AUC `0.9682`, F1 `0.8173`).
- **From-Scratch ML & Autodiff Engine**: Reverse-mode NumPy autodiff, CNN/Conv3D, RNN/LSTM/GRU, Transformer, and ConvLSTM implementations verified against `torch.float64` and finite differences.
- **FastAPI Serving & Web Platform**: 24-endpoint REST API, SHA-256 verified portable bundles, persistent SQLite ML monitoring, and 9-page React + TypeScript + Apache ECharts web platform via Docker Compose.

### Planned Release Assets (Pending Owner Review)
- `earthcast-v1.0.0-production-bundles.tar.gz` (temperature & precipitation bundles + diurnal `2015–2022` monitoring baselines)
- `SHA256SUMS.txt`
