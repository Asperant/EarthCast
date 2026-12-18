# Fresh-Clone Onboarding, Release Assets & Licensing

Because meteorological datasets (`data/`) and trained model weights (`artifacts/`) are excluded from Git, a fresh clone distinguishes four onboarding levels:

## 1. Source Install & Artifact-Independent Unit Tests (Fresh Clone)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"
pip install -e ".[dev,serving,autodiff]"
.venv/bin/ruff check src/earthcast tests scripts
.venv/bin/pytest -q tests/test_autodiff.py tests/test_nn.py tests/test_advanced_nn.py tests/test_optimization.py tests/test_metrics.py tests/test_classification_metrics.py tests/test_clustering.py tests/test_classifiers.py tests/test_cnn_engine.py tests/test_recurrent_engine.py tests/test_transformer_engine.py tests/test_spatiotemporal_engine.py tests/test_config.py tests/test_features.py tests/test_preprocessing.py tests/test_validation.py
```

## 2. Preflight Check

Run the built-in preflight checker before starting the API or Docker stack:

```bash
.venv/bin/earthcast-preflight
```

It reports whether `artifacts/production/{temperature,precipitation}`, `artifacts/monitoring/training_baselines_v1.json`, and `2023–2024` replay datasets are present without fabricating missing files.

## 3. Production Bundles & Replay Data Acquisition

- **Production Bundles (`earthcast-v1.0.0`)**: Published as versioned GitHub Release assets on [`v1.0.0`](https://github.com/Asperant/EarthCast/releases/tag/v1.0.0) (`earthcast-v1.0.0-production-bundles.tar.gz` + `SHA256SUMS.txt` containing `artifacts/production/` and `artifacts/monitoring/training_baselines_v1.json`). Verify checksums and extract at the repository root:
  ```bash
  sha256sum -c SHA256SUMS.txt
  tar -xzf earthcast-v1.0.0-production-bundles.tar.gz
  .venv/bin/earthcast-preflight
  ```
- **Authorized ERA5 Data**: Acquired via `earthcast-download` and `earthcast-download-regional` from Open-Meteo Historical Weather API (ERA5).

## 4. Licensing & Attribution Separation

- **First-Party Source Code (`src/`, `frontend/`, `tests/`, `scripts/`)**: Licensed under the [MIT License](../LICENSE) (`Copyright (c) 2026 Asrın Dündar`).
- **ERA5 & Open-Meteo Meteorological Data**: Copernicus ERA5 / Open-Meteo Historical Weather API attributed under **CC BY 4.0**; raw datasets are not redistributed in Git or release archives.
- **Model Artifacts (`artifacts/production/`, `artifacts/monitoring/training_baselines_v1.json`)**: Trained on and derived from Copernicus ERA5 / Open-Meteo historical data (`2015–2022`); redistributed as `v1.0.0` release assets with CC BY 4.0 data attribution (*Contains modified Copernicus Climate Change Service information [2015–2022] / Open-Meteo Historical Weather API*).
- **Figures (`reports/**/figures/`)**: Generated research and production diagnostic plots authored for EarthCast.
- **Third-Party Dependencies**: Subject to their respective upstream open-source licenses (PyTorch BSD-3, FastAPI MIT, React MIT, Apache ECharts Apache-2.0, etc.).
