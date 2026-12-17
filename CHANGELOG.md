# Changelog

## [1.0.0] — earthcast-v1.0.0

### Added
- **From-Scratch ML & Autodiff Engine**: Reverse-mode NumPy autodiff (`float64`), optimizers (SGD/Momentum/RMSProp/Adam/AdamW), MLP/Residual/CNN/Conv3D/RNN/LSTM/GRU/Transformer/ConvLSTM/Spatiotemporal architectures, and classical ML baselines.
- **Unified Benchmark & Frozen Production Release (`earthcast-v1.0.0`)**:
  - Primary temperature model: `reg_t12_flat_140f_mlp` (81,665 parameters; 2025 audited holdout RMSE `1.6236 °C`).
  - Primary precipitation ensemble: `cls_st_equal_probability_ensemble` (4 spatiotemporal members @ `0.25` weights, frozen threshold `0.40`; 2025 audited holdout AP `0.9104`).
- **FastAPI Serving & Portable Bundles**: SHA-256 verified production bundles, causal `169h`/`12h` input validation, Prometheus `/metrics`, and Docker Compose deployment.
- **Persistent ML Monitoring**: SQLite WAL store, diurnal `2015–2022` model-prediction baselines, full-tensor SHA-256 causal input fingerprints, PSI/KS/Wasserstein/OOR drift diagnostics, simulated-clock delayed-label resolution, and deduplicated alerts.
- **Web Platform (`frontend/`)**: 9-page React 19 + TypeScript + Tailwind v4 + Apache ECharts application served behind Nginx.
