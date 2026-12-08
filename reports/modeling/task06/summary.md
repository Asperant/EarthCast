# EarthCast Task 06: Weather Regime Discovery & PCA Dimensionality Reduction

## 1. Chronological Protocol & Evaluation Accounting

- **Training (`2015–2022`)**: 69,936 origins. Used exclusively to fit `Standardizer`, `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `NumPyPCA`, regime profiles, and downstream models.
- **Development Selection (`dev_2023`)**: 8,736 intra-year 2023 origins. Used for downstream `alpha`, `l2_lambda`, `K`, and threshold tuning.
- **Frozen Internal Comparison (`eval_2024`)**: 8,760 intra-year 2024 origins. Evaluated once with frozen configurations. Note: 2024 is an internal comparison split, not an untouched holdout test set.
- **Holdout (`2025`)**: Strictly untouched and blocked prior to file reads.

## 2. Discovered Weather Regimes (`K=4`, `U4_calendar_free_full`, 124 Features)

| Regime | Name | Train % | 2023 % | 2024 % | Temp (°C) | RH (%) | MSLP (hPa) | Cloud (%) | Precip (mm/h) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R0 | Temperate Clear / Fair | 30.10% | 31.88% | 29.46% | 21.11 | 60.5 | 1013.5 | 27.0 | 0.019 |
| R1 | Cool Crisp Dry | 26.08% | 23.91% | 22.74% | 11.66 | 63.0 | 1019.6 | 33.3 | 0.022 |
| R2 | Hot Dry Clear Summer | 30.05% | 29.48% | 34.85% | 30.28 | 47.0 | 1007.4 | 10.0 | 0.006 |
| R3 | Cool-Humid Cyclonic / Rainy | 13.77% | 14.73% | 12.95% | 14.27 | 81.8 | 1012.3 | 81.7 | 0.731 |

- **Stability (`K=4`)**: Seed `42 vs 123` ARI = 1.0000, NMI = 1.0000; `2015–18` block vs full ARI = 0.9635.
- **1h Adjacent Transitions**: `69,935` valid 1h consecutive pairs (`0` boundary/gap jumps excluded).

## 3. PCA Dimensionality Reduction (`U3_full_features`, 140 Features)

- Minimum components retaining training variance thresholds: **80%: `k=16`**, **90%: `k=29`**, **95%: `k=42`**, **99%: `k=67`**.
- Full `140F` Ridge (`alpha=0.01`) achieves **2024 RMSE = 1.8059 °C** vs PCA `132F` Ridge **2024 RMSE = 1.8059 °C**.
- Numerical/Reference parity: KMeans controlled ARI vs `sklearn` = 1.0000; PCA-35 projection Frobenius diff = 3.053e-14; save/load `max_abs_diff` = `0.000e+00` (KMeans) / `0.000e+00` (PCA).
- Total runtime: `684.00s`; Peak traced memory: `1151.7 MB`.
