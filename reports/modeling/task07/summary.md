# EarthCast Task 07: Decision Trees, Ensemble Learning & Explainability

## 1. Chronological Protocol & Frozen Selection

- **Training (`2015–2022`)**: 69,936 origins. Used exclusively to fit custom CART/ensemble models, library ensembles, scalers, PCA, and weather regimes.
- **Development Selection (`dev_2023`)**: 8,736 intra-year 2023 origins. Used exclusively for hyperparameter tuning, boosting early stopping, F1 threshold selection, and Platt/Isotonic calibrator fitting before writing `frozen-selection-manifest.json`.
- **Frozen Internal Comparison (`eval_2024`)**: 8,760 intra-year 2024 origins evaluated once after freezing. Note: 2024 is an internal comparison period, not an untouched holdout set.
- **Holdout (`2025`)**: Strictly untouched and blocked prior to file reads.

## 2. Frozen 2023 Selections vs Highest Observed 2024 Results

- **Selected 2023 Temperature Model**: `CatBoost (140F)` (2023 RMSE = `1.6758 °C` -> **2024 RMSE = `1.8009 °C`**, MAE = `1.3754 °C`, R² = `0.9574`).
- **Highest Observed 2024 Temperature Model**: `LightGBM (140F)` (2024 RMSE = `1.7794 °C`) vs Ridge 140F (`1.8059 °C`).
- **Selected 2023 Precipitation Model**: `LightGBM (140F)` (2023 AP = `0.8432`, tuned thr = `0.300` -> **2024 AP = `0.8261`**, ROC-AUC = `0.9178`, tuned F1 = `0.7157`).
- **Highest Observed 2024 Precipitation Model**: `ExtraTrees (sklearn) (140F)` (2024 AP = `0.8365`) vs LogReg 140F (`0.8153`).
- **Runtime**: `2624.32s`, Peak traced memory: `1100.6 MB`.
