# EarthCast Task 16 — Unified Benchmark & Independent 2025 Holdout Summary

## 1. Frozen Protocol & Holdout Scope
- **Protocol**: Two-stage separation (Stage A pre-holdout audit, 2023/2024 reproduction, and selection freeze -> Stage B authorized 2025 regional ERA5 acquisition + zero-fit evaluation).
- **Holdout Dataset**: `data/regional/holdout/era5_9x9_2025.zarr` (`(8760, 11, 9, 9)` continuous UTC) aligned with canonical 2025 legacy targets over **8736** origins (`2025-01-01 00:00:00+00:00` .. `2025-12-30 23:00:00+00:00`, positive rain origins: **1794**, prevalence: **0.2054**).
- **Primary Selection Policy**: Pre-holdout equal-year mean (`0.5*(M_2023 + M_2024)`), unchanged after 2025 scoring (`primary_selection_unchanged_after_holdout = true`).

## 2. Independent 2025 Holdout Results
- **Preselected Primary Temperature Model**: `reg_t12_flat_140f_mlp` -> **2025 RMSE = 1.6236 °C** (`MAE = 1.2511 °C`, `R² = 0.9652`).
- **Preselected Primary Precipitation Model**: `cls_st_equal_probability_ensemble` -> **2025 AP = 0.9104** (`ROC-AUC = 0.9682`, `ECE = 0.0284`, frozen threshold `0.4`).
- **Top Observed 2025 Regression Challengers**: `reg_t14_transformer_cal41` (`1.6116 °C`), `reg_st_simplex_ensemble` (`1.6128 °C`).
- **Top Observed 2025 Classification Challengers**: `cls_st_equal_logit_ensemble` (`0.9116 AP`), `cls_t13_hybrid_gru_19f` (`0.9111 AP`).
