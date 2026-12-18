# EarthCast

[![EarthCast CI](https://github.com/Asperant/EarthCast/actions/workflows/ci.yml/badge.svg)](https://github.com/Asperant/EarthCast/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release: v1.0.0](https://img.shields.io/github/v/release/Asperant/EarthCast)](https://github.com/Asperant/EarthCast/releases/tag/v1.0.0)

**A retrospective weather forecasting research platform with reproducible machine learning experiments, from-scratch deep learning, FastAPI model serving, spatiotemporal weather modeling, and MLOps monitoring.**

EarthCast forecasts 24-hour-ahead 2m air temperature (°C) and 24-hour cumulative precipitation probability (`>= 1.0 mm`) for **Antalya, Turkey (`37.00°N, 30.75°E`)** using ERA5 reanalysis data (`2015–2025`).

![EarthCast Web Platform Overview](reports/production/task18/screenshots/01_overview_1440x900.png)

---

## Key Capabilities

- **From-Scratch ML & Autodiff (`src/earthcast/`)**: Custom `float64` reverse-mode automatic differentiation, optimizers (`SGD`, `Momentum`, `RMSProp`, `Adam`, `AdamW`), classical ML (OLS, Ridge, Lasso, Logistic, KNN, NB, SVM, K-Means, PCA, CART, Bagging, Random Forest, AdaBoost, Gradient Boosting), and deep learning (`MLP`, `Conv2d`, `Conv3d`, `RNN`, `LSTM`, `GRU`, `MultiHeadAttention`, `Transformer`, `ConvLSTM`, `Spatiotemporal` fusion) verified against finite differences and `torch.float64`.
- **Unified Benchmark & Audited Holdout (`earthcast.benchmark`)**: Chronological evaluation (`2015–2022` Train · `2023` Development · `2024` Internal Comparison · `2025` Holdout) across 48 executable candidates and 26 model families.
- **Portable Production Serving (`earthcast.serving` & `earthcast.api`)**: FastAPI service with SHA-256 verified model bundles (`earthcast-v1.0.0`), strict causal `169h`/`12h` input validation, `2023–2024` historical replay, and Prometheus `/metrics`.
- **Persistent ML Monitoring (`earthcast.monitoring`)**: SQLite WAL store, diurnal `2015–2022` model-prediction baselines, full-tensor SHA-256 causal input fingerprints, PSI/KS/Wasserstein/OOR drift diagnostics, simulated-clock delayed-label resolution, and deduplicated alerts.
- **Interactive Web Platform (`frontend/`)**: React 19, TypeScript, Vite 6, Tailwind CSS v4, and Apache ECharts 9-page dashboard served behind Nginx via Docker Compose.

---

## System Architecture

```text
  [169h Legacy Hourly] + [12h 9x9x11 ERA5 Tensor] + [3 Static Geo Channels]
                                      │
                                      ▼
                     Causal Zero-Fit Feature Builder
                       ├──► reg_t12_flat_140f_mlp (81,665 params) ──► Temp at t+24h (°C)
                       └──► cls_st_equal_probability_ensemble     ──► P(rain >= 1.0mm, t+1..24h)
                                      │
                                      ▼
             FastAPI (/api/v1/*) + SQLite Monitoring ◄──► Nginx + React/ECharts SPA
```

---

## Scientific Evaluation & 2025 Holdout Summary

| Target | Frozen Primary Model (`earthcast-v1.0.0`) | 2023 Dev | 2024 Comparison | 2025 Holdout (Audited) |
|---|---|---|---|---|
| **Temperature (`t+24h`)** | `reg_t12_flat_140f_mlp` (81,665 params) | RMSE `1.5826 °C` | RMSE `1.6740 °C` | **RMSE `1.6236 °C`** · MAE `1.2511 °C` · R2 `0.9652` |
| **Precipitation (`>= 1.0 mm`)** | `cls_st_equal_probability_ensemble` (4× ST @ `0.25`, thr `0.40`) | AP `0.8886` | AP `0.8715` | **AP `0.9104`** · ROC-AUC `0.9682` · F1 `0.8173` |

> **Audit & Scope Notice**: EarthCast is a **retrospective research platform**, not a real-time operational weather service. Runtime replay and monitoring strictly exclude 2025 holdout observations. See [Research History & Audit Notes](docs/research-history.md) for the Task 16 reproduction taxonomy and integrity audit details.

---

## Repository Structure

```text
src/earthcast/
  autodiff/        # Custom float64 reverse-mode autodiff engine
  optimization/    # SGD, Momentum, RMSProp, Adam, AdamW
  nn/              # Layers, Conv2d/3d, RNN/LSTM/GRU, Attention, Transformer, ConvLSTM
  models/          # Classical ML & neural forecaster wrappers
  regional/        # 9x9 ERA5 Zarr storage, causal windows, temporal caches
  benchmark/       # Unified benchmark, freeze, holdout & audit tooling
  serving/         # Portable bundle verifier, causal feature builder, ForecastService
  monitoring/      # SQLite store, baselines, drift, delayed labels, alerts
  api/             # FastAPI app, Pydantic schemas & 24 REST routes
frontend/          # React 19 + TypeScript + Vite + Tailwind + ECharts SPA
tests/             # 38 backend test modules (unit + integration)
scripts/           # Playwright browser E2E verification
docs/              # Detailed architecture, monitoring, onboarding & release docs
reports/           # Tracked metrics, audits, inventories & 393 PNG figures
```

---

## Prerequisites & Installation

- **Python**: `>= 3.10` (tested on `3.10.12`)
- **Node.js**: `>= 20` (tested on `24.18.0`) for frontend development
- **Docker & Docker Compose**: optional, for full-stack containerized deployment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"
pip install -e ".[dev,serving,autodiff]"
```

For tree-ensemble experiments (XGBoost, LightGBM, CatBoost, SHAP), also install `.[ensembles]`.

---

## Fresh-Clone Onboarding & Quick Start

Raw meteorological datasets (`data/`) and trained model weights (`artifacts/`) are excluded from Git. See [Fresh-Clone Onboarding & Release Assets](docs/fresh-clone-and-release-assets.md) for dataset and bundle setup.

1. **Check local artifact readiness**:
   ```bash
   .venv/bin/earthcast-preflight
   ```
2. **Run artifact-independent unit tests & linters**:
   ```bash
   .venv/bin/ruff check src/earthcast tests scripts
   .venv/bin/pytest -q tests/test_autodiff.py tests/test_nn.py tests/test_advanced_nn.py tests/test_optimization.py tests/test_metrics.py tests/test_classification_metrics.py tests/test_clustering.py tests/test_classifiers.py tests/test_cnn_engine.py tests/test_recurrent_engine.py tests/test_transformer_engine.py tests/test_spatiotemporal_engine.py tests/test_config.py tests/test_features.py tests/test_preprocessing.py tests/test_validation.py
   cd frontend && npm ci && npm run lint && npm test && npm run build
   ```
3. **Start the full stack with Docker Compose** (requires production bundles & 2023–2024 replay data):
   ```bash
   docker compose build
   docker compose up -d
   # Web UI: http://127.0.0.1:8088 (configurable via EARTHCAST_WEB_PORT)
   # API Ready: http://127.0.0.1:8000/health/ready
   ```

---

## API Usage Example

```bash
curl -s http://127.0.0.1:8000/api/v1/replay/forecast \
  -H "Content-Type: application/json" \
  -d '{"forecast_origin_utc": "2024-03-15T12:00:00Z", "include_actuals": true}'
```

---

## Documentation

Full documentation index is available in [`docs/README.md`](docs/README.md), including:
- [Final Architecture](docs/final-architecture.md) · [Web Platform](docs/web-platform.md) · [ML Monitoring](docs/ml-monitoring.md)
- [Fresh-Clone Onboarding & Licensing](docs/fresh-clone-and-release-assets.md) · [Reproduction Guide](docs/reproduction-guide.md) · [Research History](docs/research-history.md)
- [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Changelog](CHANGELOG.md)

---

## Licensing & Attribution

- **First-Party Source Code (`src/`, `frontend/`, `tests/`, `scripts/`)**: Licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Asrın Dündar`).
- **ERA5 & Open-Meteo Meteorological Data**: Copernicus Climate Change Service (ERA5) and Open-Meteo Historical Weather API data are used under **CC BY 4.0**; raw datasets are not redistributed in this repository.
- **Model Artifacts & Figures**: Production bundles (`earthcast-v1.0.0`, published as [v1.0.0 release assets](https://github.com/Asperant/EarthCast/releases/tag/v1.0.0)) and diagnostic figures (`reports/`) are derived from ERA5/Open-Meteo inputs (`2015–2022`) with CC BY 4.0 attribution.
- **Third-Party Dependencies**: Governed by their respective upstream open-source licenses.
