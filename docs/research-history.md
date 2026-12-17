# EarthCast Research & Development History (Tasks 01–18)

EarthCast was developed chronologically across 18 structured engineering and research milestones.

## Historical Identifier Convention

Canonical production and benchmark model identifiers retain their development-stage prefixes (`reg_t12_flat_140f_mlp`, `cls_st_equal_probability_ensemble`, `cls_t15_cnngru`, `cls_t15_cnntrans`, `cls_t15_factorized`, `cls_t15_hybrid_cnngru_140f`) because they are cryptographically bound to frozen manifests, bundle checksums, and historical benchmark tables.

- **`reg_t12_flat_140f_mlp`** — *Production Temperature MLP*: 81,665-parameter MLP combining 140 tabular features with flattened 9×9 regional weather.
- **`cls_st_equal_probability_ensemble`** — *Production Precipitation Ensemble*: Equal-weight (`0.25` each) probability average of four spatiotemporal models (`cls_t15_cnngru`, `cls_t15_cnntrans`, `cls_t15_factorized`, `cls_t15_hybrid_cnngru_140f`) with frozen 2023 threshold `0.40`.

## Milestone Progression

1. **Data & Classical ML (Tasks 01–07)**: Open-Meteo ERA5 acquisition for Antalya (`37.00°N, 30.75°E`), 140 leakage-safe temporal features, OLS/Ridge/Lasso/Logistic/KNN/NB/LinearSVM, PCA & K-Means weather regimes, CART/Bagging/RandomForest/AdaBoost/GradientBoosting, and XGBoost/LightGBM/CatBoost benchmarks.
2. **Custom Autodiff & Neural Engine (Tasks 08–10)**: Reverse-mode NumPy autodiff (`float64`), `Parameter`/`Module`/`Trainer`, AdamW, LR schedulers, `BatchNorm1d`/`LayerNorm`/`ResidualBlock`, verified against finite differences and `torch.float64`.
3. **Regional Spatiotemporal Modeling (Tasks 11–15)**: `9×9` ERA5 Zarr store (`87,672 × 11 × 9 × 9`, `2015–2024`), custom `Conv2d`/`Conv3d`, `RNN`/`LSTM`/`GRU`, `MultiHeadAttention`/`Transformer`, `ConvLSTM`, `CNN-GRU`, `CNN-LSTM`, `CNN-Transformer`, and factorized spatiotemporal attention.
4. **Unified Benchmark & Holdout Audit (Task 16)**: 48-candidate unified `2023/2024` benchmark, pre-holdout selection & freezing of `reg_t12_flat_140f_mlp` and `cls_st_equal_probability_ensemble`, and independent scientific integrity audits (`reports/modeling/task16/audit/`). Not all 48 historical candidates had persisted raw prediction arrays for bitwise reproduction; the audited taxonomy distinguishes `PREDICTIONS_REPRODUCED`, `METRICS_REPRODUCED_BOTH_YEARS`, `PARTIALLY_REPRODUCED`, `HISTORICAL_REFERENCE_UNAVAILABLE`, and `RECONSTRUCTED_REFERENCE`.
5. **Production Serving, Monitoring & Web Platform (Tasks 17–18)**: Portable SHA-256 bundles (`earthcast-v1.0.0`), FastAPI serving, persistent SQLite monitoring with diurnal `2015–2022` model-prediction baselines, React/TypeScript/ECharts web platform, and Docker Compose deployment.
