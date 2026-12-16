# EarthCast

EarthCast is a Python research project for meteorological data engineering and weather forecasting. The repository prepares retrospective ERA5 inputs and evaluates classical baseline forecasters and analytical linear regression on chronological train/validation splits.

## Forecasting problem

Given weather information available at or before a UTC forecast origin t, predict 2 m air temperature exactly 24 hours later. The target column is `target_temperature_24h`. Both the forecast origin and target timestamp are preserved. The horizon is configurable for later experiments.

## Current status

- **Completed (Task 01 & Task 02)**: Open-Meteo ERA5 hourly acquisition, source quality checks, training-period EDA, leakage-safe temporal feature engineering (140 features), and chronological dataset preparation (`train` 2015–2022, `validation` 2023–2024, `test` 2025).
- **Completed (Task 03)**: Persistence and Historical Climatology baselines, train-only NumPy `Standardizer`, analytical NumPy OLS `LinearRegression` (`numpy.linalg.lstsq`), custom NumPy evaluation metrics, scikit-learn reference verification, feature-group and conditioning experiments, and validation error analysis.
- **Completed (Task 04)**: Reusable NumPy optimization engine (`GradientDescent`, `Momentum`, `RMSProp`, `Adam`), central finite-difference gradient verification, `IterativeLinearRegression`, analytical SVD & iterative `RidgeRegression`, coordinate-descent `LassoRegression`, convergence/LR/batch/standardization/regularization experiments, and pre-read holdout guard hardening.
- **Completed (Task 05)**: Leakage-safe 24h binary rain event classification (`target_rain_24h`, `>= 1.0 mm` over `(t, t+24h]`), classification baselines, NumPy `LogisticRegression`, `KNNClassifier`, `GaussianNaiveBayes`, and hinge-loss `LinearSVM` evaluated under chronological `2015–2022` train -> `2023` dev selection -> `2024` frozen comparison, plus calibration and error analysis.
- **Completed (Task 06)**: From-scratch NumPy `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `NumPyPCA`, and clustering metrics; unsupervised weather regime discovery (`K=4` calendar-free regimes), PCA compression (`80/90/95/99%` variance at `k=16/29/42/67`), downstream PCA forecasting, cluster feature augmentation, and regime-stratified error analysis.
- **Completed (Task 07)**: From-scratch NumPy CART `DecisionTreeRegressor`/`DecisionTreeClassifier`, `BaggingRegressor`/`BaggingClassifier` (with OOB diagnostics), `RandomForestRegressor`/`RandomForestClassifier`, `BinaryAdaBoostClassifier`, and `GradientBoostingRegressor`/`GradientBoostingClassifier`; scikit-learn & CPU-only `XGBoost`/`LightGBM`/`CatBoost` benchmarks; walk-forward validation (`2019–2022` internal folds); `dev_2023` frozen selection; `eval_2024` internal comparison; permutation & `TreeExplainer` SHAP explainability; regime/summer rain error analysis; and paired moving-block bootstrap uncertainty quantification.
- **Completed (Task 08)**: NumPy reverse-mode automatic differentiation engine (`earthcast.autodiff`: `Tensor` in `float64`, dynamic DAG, iterative topological traversal, stale-graph/overflow/duplicate-parameter protections, `no_grad()`, broadcasting reductions via `sum_to_shape`, arithmetic/elementwise/reduction/shape/`matmul`/`getitem` operations, numerically stable losses, central finite-difference & `torch.float64` reference verification, Task 04 optimizer adapter, DOT/JSON graph exports, and measured CPU runtime/memory benchmarks).
- **Completed (Task 09)**: Modular neural network engine (`earthcast.nn`: `Parameter`, `Module`, `Linear`, activation layers, `Sequential`, Xavier/He/normal/zero initializers, safe JSON+NPZ inference & resumable training checkpoints, `Trainer` with exact partial-batch loss and `dev_2023` early stopping), `MLPRegressor`, `MLPClassifier`, `MultiTaskMLP`, manual/autodiff/finite-difference/PyTorch backpropagation & trajectory parity (`<= 1.67e-16`), bounded CPU architecture/hyperparameter search, PyTorch practical comparisons, shared-trunk multi-task learning, regime/summer error analysis, seed stability, and 26 visualization figures.
- **Completed (Task 10)**: Task 09 review hardening (separated `zero_activation_fraction` from sample-level `inactive_neuron_fraction`, transactional `Optimizer.step` / `optimizer_step` rollback, clarified stop conditions vs mathematical convergence, hardened Trainer/resume validation), persistent/non-persistent `Module` buffers, inverted `Dropout`, `BatchNorm1d` (PyTorch-aligned biased batch / Bessel running variance & `N>=2` policy), `LayerNorm`, compositional `SiLU` & tanh-approx `GELU`, `ResidualBlock` (identity/projection + pre/post norm), decoupled `AdamW` with zero-decay policy on biases & normalization params, LR schedulers (`StepLR`, `ExponentialLR`, `CosineAnnealingLR`, `ReduceLROnPlateau`, `LinearWarmupLR`, `WarmupCosineLR`), stable global gradient norm/value clipping, chronological sample-size learning curves, `dev_2023` ablation selection & frozen `2024` internal comparison, and 28 visualization figures.
- **Completed (Task 11 & Task 11.1)**: Complete `9×9` ERA5 regional meteorological tensor dataset (`2015-01-01..2024-12-31`, `87,672` hourly steps × `11` channels × `81` unique grid cells, `(3, 9, 9)` static geographical grid, streaming full-content SHA-256 fingerprint, atomic safe Zarr v2 replacement, partial-store default rejection, train-only `2015–2022` normalization over `5,680,368` observations, exact canonical target alignment across `69,936 + 8,736 + 8,760 = 87,432` origins, NumPy/PyTorch CNN readiness verification across all splits & modes, and 22 regional EDA/benchmark figures).
- **Completed (Task 12)**: Custom differentiable `Conv2d`, pooling, `BatchNorm2d`, `GroupNorm`, `SpatialResidualBlock`, `SpatialCNN`, and `HybridCNNMLP` forecasters (`1×1 → 9×9` crops, dynamic vs static augmentation, synthetic CV verification, and 32 figures).
- **Completed (Task 13)**: Custom sequence autodiff (`stack`, `unbind`, `split`, `swapaxes`, `bmm`, `sequence_mean`, `sequence_sum`), from-scratch `RNN`/`LSTM`/`GRU`, Truncated BPTT, lazy causal hourly sequences (`center_11`, `regional_summary_26`, `center_plus_summary_37`, `spatial_pca_16`), `1h–168h` lookbacks, `HybridRecurrentMLP`, and 34 figures.
- **Completed (Task 14)**: Task 13 review hardening (`24h 37ch` matched benchmarks, zero-fit `eval_only` isolation, fail-closed SHA-256 & path verification, full-NPZ atomic cache integrity, non-substituted empty weather regimes, `tracemalloc` terminology, Task 13 historical registry); custom differentiable `softmax`, `masked_softmax`, `log_softmax`, `scaled_dot_product_attention`, boolean mask builders (`True = allowed`), `MultiHeadAttention`, `LearnedAttentionPooling`, sinusoidal/learned/forecast-relative positional encodings, cyclic calendar features, pre/post-norm `TransformerEncoder`/`TransformerDecoder`, `GRUAttentionNet`, and `HybridTransformerMLPNet` evaluated against `PyTorch` (`<= 8.88e-16` in `float64`), synthetic attention/order/delayed retrieval, lookback/head/depth/causal ablations, matched `24h 37ch` comparisons, `2023`-derived operating-point summer rain analysis, and 37 figures.
- **Completed (Task 15)**: Task 14 review hardening (runtime provenance separation + invalid `0.0 s` PyTorch timing audit, fail-closed `completed-run-index.json` identity resume, frozen 2023 operating points & zero-fit preprocessing restoration, complete artifact SHA-256 verification, timestamp-aware `24h`/`168h` block bootstrap, `null` empty-stratum handling, Task 14 historical registry, and raw vs Platt/Isotonic calibration separation); custom differentiable `conv3d`/`global_avg_pool3d`, `SharedSpatialEncoder`, `ConvLSTM`/`ConvLSTMCell`, `Small3DCNN`, `SpatiotemporalCNNGRU`/`CNNLSTM`/`CNNTransformer`/`FactorizedSpatiotemporalAttention`, `HybridSpatiotemporalMLPNet`, `MultiTaskSpatiotemporalNet`, frozen `2023` simplex ensembles (`max_diff_overall = 4.77e-15` in `float64` vs PyTorch), lazy `(B, T, C, H, W)` hourly grid cache (`33,473.5 samples/s`), synthetic motion/direction/delayed tests, `34` primary full-data models + multi-task + seed stability + occlusion/saliency diagnostics, `task16-candidate-inventory.json`, and 38 figures (`340` repository figures total).
- **Completed (Task 16)**: Unified 48-candidate benchmark across 2023 development and 2024 internal comparison; pre-holdout selection & freezing of `reg_t12_flat_140f_mlp` (2025 RMSE `1.6236 C`, MAE `1.2511 C`, R2 `0.9652`) and `cls_st_equal_probability_ensemble` (2025 AP `0.9104`, ROC-AUC `0.9682`, F1 `0.8173`, frozen threshold `0.40`); independent integrity & skill-metric audits under `reports/modeling/task16/audit/`.
- **Completed (Task 17)**: Portable SHA-256 verified production bundles (`earthcast-v1.0.0`), FastAPI serving layer, causal 169h/12h input validation, Prometheus `/metrics`, and Docker containerization.
- **Completed (Task 18 — EarthCast v1.0.0 Web Platform & MLOps)**: Task 17 review fixes (2025 holdout exclusion in replay, `TRUSTED_RELEASE_SPEC` verification, per-origin batch validation, `b67a2f0` anchor binding); persistent SQLite ML monitoring (`2015–2022` baselines, PSI/KS/Wasserstein drift, simulated-clock delayed labels, rolling performance, deduplicated alerts); React 19 + TypeScript + Vite + Tailwind + Apache ECharts 9-page web platform behind Nginx (`earthcast-web`); full-stack Docker Compose deployment (`docker compose up -d`).

![EarthCast Web Platform Overview](reports/production/task18/screenshots/01_overview_1440x900.png)

> **Operational Status**: `retrospective_model` — Antalya region only (`37.00°N, 30.75°E`), single `t+24h` temperature and binary rain probability (`>= 1.0 mm` over `t+1h..t+24h`). Runtime replay & monitoring are strictly isolated from 2025 holdout observations.

## Dataset

The source is the Open-Meteo Historical Weather API using the ERA5 reanalysis model. The requested Antalya coordinates are 36.8969° N, 30.7133° E; the API returned the ERA5 grid cell at 37.0° N, 30.75° E and 53 m elevation. ERA5 is a gridded reanalysis, not an exact Antalya station measurement or an operational real-time forecast. The returned source is attributed under CC BY 4.0.

The hourly observations cover 2015-01-01 through 2025-12-31 in UTC. Precipitation is the preceding-hour sum; shortwave radiation is the preceding-hour mean; the other source weather values are instantaneous at their timestamps. Source variables and units are recorded in `reports/data/split-manifest.json` and `reports/features/feature-manifest.json`.

Raw downloads, processed source data, generated Parquet datasets, and local serialized model/prediction artifacts (`artifacts/`) are excluded from Git. Small numerical reports and figures under `reports/` are tracked.

## Installation

The project supports Python 3.10 and newer. The implementation was run with Python 3.10.12.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ensembles]"
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4,<3"
pytest
~~~

## Reproduction

Download source data only when the local ERA5 dataset is absent:

~~~bash
earthcast-download --location "Antalya" --latitude 36.8969 --longitude 30.7133 \
  --start-date 2015-01-01 --end-date 2025-12-31
~~~

Recreate the training-only analysis, feature table, chronological partitions, Task 03 baselines, and Task 04 optimization & regularization experiments:

~~~bash
earthcast-eda \
  --input data/processed/antalya_era5_2015-01-01_2025-12-31.parquet \
  --output-dir reports/eda

earthcast-features \
  --input data/processed/antalya_era5_2015-01-01_2025-12-31.parquet \
  --output data/derived/features_24h.parquet \
  --horizon-hours 24 --overwrite

earthcast-prepare \
  --input data/processed/antalya_era5_2015-01-01_2025-12-31.parquet \
  --output-dir data/prepared \
  --horizon-hours 24 --overwrite

earthcast-validate --input data/prepared/train_24h.parquet --split train
earthcast-validate --input data/prepared/validation_24h.parquet --split validation
earthcast-validate --input data/prepared/test_24h.parquet --split test

earthcast-train-baselines \
  --train-path data/prepared/train_24h.parquet \
  --val-path data/prepared/validation_24h.parquet \
  --feature-manifest reports/features/feature-manifest.json \
  --split-manifest reports/data/split-manifest.json \
  --horizon-hours 24 \
  --output-dir reports/modeling/task03 \
  --artifacts-dir artifacts/modeling/task03

earthcast-train-optimization \
  --train-path data/prepared/train_24h.parquet \
  --val-path data/prepared/validation_24h.parquet \
  --feature-manifest reports/features/feature-manifest.json \
  --split-manifest reports/data/split-manifest.json \
  --horizon-hours 24 --seed 42 \
  --output-dir reports/modeling/task04 \
  --artifacts-dir artifacts/modeling/task04

earthcast-prepare-classification --overwrite
earthcast-train-classification
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 earthcast-train-unsupervised
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 earthcast-train-ensembles --n-jobs 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 earthcast-verify-autodiff
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 earthcast-train-mlp --n-threads 1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 earthcast-train-regularized-mlp --n-threads 1
~~~

Use `--quick` with `earthcast-train-optimization`, `earthcast-train-classification`, `earthcast-train-unsupervised`, `earthcast-train-ensembles`, `earthcast-verify-autodiff`, `earthcast-train-mlp`, or `earthcast-train-regularized-mlp` for a fast CPU smoke run (`--synthetic-only` runs Task 08, Task 09, and Task 10 without Parquet inputs).

## Task 03 Validation Results (2023–2024 Validation Split)

All models and train-only `Standardizer` instances were fitted exclusively on the 2015–2022 training split (`69,936` samples) and evaluated on identical 2023–2024 validation origins (`17,520` samples). No test-set observations were loaded or evaluated.

| Model | Impl | Feature Group | Features | Train RMSE (°C) | Val RMSE (°C) | Val MAE (°C) | Val R² | Val MBE (°C) | Skill vs Pers | Skill vs Clim | Rank |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence | Baseline | `none` | 1 | 2.0994 | 2.0240 | 1.5329 | 0.9439 | +0.0000 | +0.0000 | +0.5823 | — |
| Climatology | Baseline | `calendar_month_hour` | 2 | 2.8758 | 3.1318 | 2.4467 | 0.8658 | -0.9167 | -1.3942 | +0.0000 | — |
| LinearRegression | NumPy | `A_temperature_only` | 1 | 2.0827 | 2.0100 | 1.5287 | 0.9447 | -0.0245 | +0.0138 | +0.5881 | 1 |
| LinearRegression | NumPy | `B_current_conditions` | 11 | 2.0129 | 1.9615 | 1.4895 | 0.9474 | -0.0148 | +0.0608 | +0.6077 | 11 |
| LinearRegression | NumPy | `C_current_and_calendar` | 19 | 1.8735 | 1.8549 | 1.4152 | 0.9529 | -0.2082 | +0.1601 | +0.6492 | 19 |
| LinearRegression | NumPy | `D_lags_temperature_history` | 27 | 1.8524 | 1.8047 | 1.3703 | 0.9554 | -0.1240 | +0.2049 | +0.6679 | 27 |
| LinearRegression | NumPy | `D_historical_temperature` | 35 | 1.8475 | 1.7987 | 1.3660 | 0.9557 | -0.1267 | +0.2103 | +0.6701 | 35 |
| LinearRegression | NumPy | `E_full_features` | 140 | 1.8046 | 1.7775 | 1.3605 | 0.9568 | -0.1330 | +0.2287 | +0.6779 | 132 |

Scikit-learn `LinearRegression` and `StandardScaler` reference runs matched the NumPy implementations across all feature groups (validation prediction max absolute difference `<= 2.13e-13 °C`).

![Validation RMSE comparison](reports/modeling/task03/figures/03_model_rmse_comparison.png)

![Feature group progression](reports/modeling/task03/figures/11_feature_group_performance.png)

![Singular value spectrum](reports/modeling/task03/figures/13_singular_value_spectrum.png)

See `reports/modeling/task03/summary.md`, `leaderboard.csv`, `metrics.json`, `diagnostics.json`, `coefficients.csv`, `feature-groups.json`, and `experiment-config.json` for full diagnostics and validation error analysis.

## Task 04 Optimization and Regularization Results (2023–2024 Validation Split)

Task 04 introduces a reusable NumPy optimization engine (`GradientDescent`, `Momentum`, `RMSProp`, `Adam`), central finite-difference gradient verification, `IterativeLinearRegression`, SVD-based/iterative `RidgeRegression`, and coordinate-descent `LassoRegression` (all fitted on 2015–2022 training data only).

| Model | Source | Group | Status | Val RMSE (°C) | Val MAE (°C) | Val R² | Val MBE (°C) | Skill vs Pers | Skill vs Clim |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Task 04 Iterative OLS (Mini-Batch GD) | Task 04 | `E_full_features` | `budget_exhausted` | 1.7733 | 1.3577 | 0.9570 | -0.1251 | +0.2324 | +0.6794 |
| Task 04 Lasso (`λ=0.01`, `63/140` non-zero) | Task 04 | `E_full_features` | `max_iter` | 1.7734 | 1.3558 | 0.9570 | -0.1448 | +0.2323 | +0.6794 |
| Task 04 Ridge (`λ=0.01`, SVD) | Task 04 | `E_full_features` | `converged` | 1.7738 | 1.3587 | 0.9570 | -0.1302 | +0.2319 | +0.6792 |
| Task 03 NumPy OLS | Task 03 | `E_full_features` | `analytical` | 1.7775 | 1.3605 | 0.9568 | -0.1330 | +0.2287 | +0.6779 |
| Task 04 Iterative OLS (Adam) | Task 04 | `D_historical_temperature` | `budget_exhausted` | 1.7944 | 1.3684 | 0.9559 | -0.1180 | +0.2140 | +0.6717 |
| Task 04 Ridge (`λ=0.001`, SVD) | Task 04 | `D_historical_temperature` | `converged` | 1.7952 | 1.3638 | 0.9559 | -0.1299 | +0.2133 | +0.6714 |
| Task 04 Lasso (`λ=0.001`, `33/35` non-zero) | Task 04 | `D_historical_temperature` | `max_iter` | 1.7968 | 1.3645 | 0.9558 | -0.1238 | +0.2119 | +0.6708 |
| Task 03 NumPy OLS | Task 03 | `D_historical_temperature` | `analytical` | 1.7987 | 1.3660 | 0.9557 | -0.1267 | +0.2103 | +0.6701 |

- **Ridge Conditioning**: At `λ=0.01` on Group E (`status=converged` via SVD), Ridge stabilizes the ill-conditioned 140-feature design matrix (`condition_number: 15,180 → 69.41`, `||w||₂: 66.12 → 2.82`) and slightly improves validation RMSE (`1.7775 → 1.7738 °C`).
- **Lasso Sparsity (Budget-Limited)**: At `λ=0.01` on Group E, coordinate descent hit `max_iter=5000` (`status=max_iter`, usable approximation rather than full KKT convergence), reducing active weights from `140` to `63` with Validation RMSE `1.7734 °C` and MAE `1.3558 °C`.
- **Standardization & Stability**: Train-only standardization reduces Group D/E gradient Lipschitz constants by 5+ orders of magnitude (`L_raw ≈ 1.65×10⁷` vs `L_std = 48.16` on Group E); Batch GD diverges cleanly when `lr > 2 / L`.

![Optimizer convergence by updates](reports/modeling/task04/figures/02_optimizer_convergence_by_updates.png)

![Regularization validation error](reports/modeling/task04/figures/12_regularization_validation_error.png)

![Task 04 validation leaderboard](reports/modeling/task04/figures/15_task04_model_leaderboard.png)

See `reports/modeling/task04/summary.md` and accompanying CSV/JSON reports for full optimizer, learning-rate, batch-size, standardization, and regularization tables.

## Task 05 Binary Precipitation Classification (`target_rain_24h`)

Task 05 introduces a binary precipitation forecasting formulation (`target_rain_24h = 1` when cumulative precipitation over `(t, t+24h]` is `>= 1.0 mm`), prepared exclusively from 2015–2024 annual raw ERA5 files with zero 2025 access (`69,936` train origins with `15,027` positives; `17,520` combined validation rows with `3,912` positives, partitioned into `8,736` intra-year `2023` development rows [`2,163` pos] + `8,760` intra-year `2024` comparison rows [`1,741` pos] = `17,496` year-isolated rows [`3,904` pos], omitting the `24` `2023-12-31` boundary-crossing origins [`8` pos, `16` neg] whose `t+1h..t+24h` targets enter `2024`). Note that `D_full_features` (`140` features) served as the predeclared reference for L2/threshold selection, serialization, calibration, and error analysis, whereas `LogReg (unweighted, C_meteo_history, t=0.50)` (`87` features) achieved the highest observed `2024` Average Precision (`0.8223`) and F1 (`0.7309`) among predeclared feature groups A–D.

### Frozen 2024 Internal Evaluation Highlights

| Model | Features | Train Scope | Thr | 2023 PR-AUC | 2024 ROC-AUC | 2024 PR-AUC | 2024 F1 | 2024 Brier | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Logistic Regression (`unweighted`) | `C_meteo_history` (87) | `full_train` | 0.500 | 0.8068 | 0.9112 | **0.8223** | **0.7309** | **0.0735** | `max_epochs_reached` |
| Linear SVM (`unweighted`, hinge) | `D_full_features` (140) | `full_train` | 0.000 | 0.8225 | **0.9117** | 0.8191 | 0.7133 | N/A | `max_epochs_reached` |
| Logistic Regression (`unweighted`) | `B_current_and_calendar` (19) | `full_train` | 0.500 | 0.7977 | 0.9104 | 0.8179 | 0.7299 | 0.0746 | `max_epochs_reached` |
| Logistic Regression (`unweighted`) | `D_full_features` (140) | `full_train` | 0.500 | 0.8169 | 0.9074 | 0.8153 | 0.7290 | 0.0755 | `max_epochs_reached` |
| RBF SVM Reference (`sklearn`, `C=1.0`) | `C_meteo_history` (87) | `n=12,000` subset | 0.000 | 0.8215 | 0.8995 | 0.8147 | 0.7140 | N/A | `libsvm_exact` |
| Logistic Regression (`balanced`, tuned) | `D_full_features` (140) | `full_train` | 0.650 | 0.8135 | 0.9076 | 0.8102 | 0.7129 | 0.1077 | `max_epochs_reached` |
| Gaussian Naive Bayes | `B_current_and_calendar` (19) | `full_train` | 0.500 | 0.7529 | 0.8808 | 0.7826 | 0.7012 | 0.0991 | `closed_form` |
| KNN (`K=51`, Manhattan, distance) | `C_meteo_history` (87) | `n=12,000` subset | 0.500 | 0.7523 | 0.8833 | 0.7742 | 0.6667 | 0.0856 | `nonparametric` |
| 24h Precip Persistence Baseline | `precipitation_rolling_sum_24h` | `full_train` | 1.0 mm | — | N/A | N/A | 0.5945 | N/A | `rule_based` |
| Calendar (`Month, Hour`) Baseline | `Calendar` | `full_train` | 0.500 | 0.3565 | 0.7771 | 0.4253 | 0.2131 | 0.1334 | `closed_form` |
| Historical Prevalence Baseline | `None` | `full_train` | 0.500 | 0.2476 | 0.5000 | 0.1987 | 0.0000 | 0.1595 | `closed_form` |
| Majority Class Baseline | `None` | `full_train` | 0.500 | N/A | N/A | N/A | 0.0000 | N/A | `closed_form` |

- **Seasonality & Imbalance**: Rain prevalence averages `21.49%` in `2015–2022` (`50.16%` in January vs `0.47%` in August), `24.76%` in `2023`, and `19.87%` in `2024`.
- **Calibration (2023-only fitted -> 2024 evaluated)**: Uncalibrated Group D `LogisticRegression` is already well calibrated (`ECE = 0.0278`, `Brier = 0.0755`, `log_loss = 0.2724`); 2023 Platt sigmoid calibration corrects balanced `LogisticRegression` (`ECE: 0.1080 -> 0.0289`) and conditionally overconfident `GaussianNaiveBayes` (`log_loss: 4.4570 -> 0.3794`, `ECE: 0.2110 -> 0.0487`).
- **Verification**: Central finite-difference relative gradient errors are `5.17e-09` (unweighted LogReg), `7.11e-09` (balanced LogReg), and `3.89e-09` (LinearSVM away from hinge kink); custom metrics match `sklearn.metrics` with `0.0` diff, and JSON reload prediction parity is `0.0` `max_abs_diff`.

![Task 05 class distribution](reports/modeling/task05/figures/01_class_distribution.png)

![Frozen 2024 Precision-Recall curves](reports/modeling/task05/figures/13_precision_recall_curves_comparison.png)

![Calibration reliability diagrams](reports/modeling/task05/figures/15_calibration_reliability_diagrams.png)

![Frozen 2024 classification leaderboard](reports/modeling/task05/figures/18_classification_model_leaderboard.png)

See `reports/modeling/task05/summary.md`, `leaderboard.csv`, `metrics.json`, `calibration-results.csv`, `error-analysis.json`, and `experiment-config.json` for full 2023/2024 splits, threshold sweeps, and seasonal/intensity error breakdowns.

## Task 06 Unsupervised Weather Regime Discovery & PCA Dimensionality Reduction

Task 06 implements from-scratch NumPy clustering (`KMeans`, `DBSCAN`, `AgglomerativeClustering`), principal component analysis (`NumPyPCA` via SVD plus covariance-eigendecomposition parity), and internal/external clustering metrics (`within_cluster_sum_of_squares`, `silhouette_score`, `davies_bouldin_score`, `calinski_harabasz_score`, ARI, NMI). All unsupervised transformers and clustering models are fitted exclusively on `2015–2022` training observations (`69,936` origins), tuned on intra-year `dev_2023` (`8,736` origins), and compared on frozen intra-year `eval_2024` (`8,760` origins) with zero 2025 access.

### Discovered Weather Regimes (`K=4`, `U4_calendar_free_full`, 124 Features)

Using calendar-free meteorological features (`U4`, excluding `16` hour/day/month/season indicators) to isolate synoptic and thermodynamic states rather than clock labels, `K=4` was selected under predeclared training eligibility (`K >= 4`, `min_cluster_fraction >= 0.03`, `converged = True`, max Silhouette = `0.1300`):

| Regime | Name | Train % | 2023 % | 2024 % | Temp (°C) | RH (%) | MSLP (hPa) | Cloud (%) | Precip (mm/h) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R0` | `Temperate Clear / Fair` | 30.10% | 31.88% | 29.46% | 21.11 | 60.5 | 1013.5 | 27.0 | 0.019 |
| `R1` | `Cool Crisp Dry` | 26.08% | 23.91% | 22.74% | 11.66 | 63.0 | 1019.6 | 33.3 | 0.022 |
| `R2` | `Hot Dry Clear Summer` | 30.05% | 29.48% | 34.85% | 30.28 | 47.0 | 1007.4 | 10.0 | 0.006 |
| `R3` | `Cool-Humid Cyclonic / Rainy` | 13.77% | 14.73% | 12.95% | 14.27 | 81.8 | 1012.3 | 81.7 | 0.731 |

- **Stability & Transitions**: `KMeans` (`K=4`) achieves exact seed parity (`ARI = 1.0000`, `NMI = 1.0000` across seeds `42`, `123`, `777`), chronological half-period stability (`ARI = 0.9635` for `2015–18`, `0.9578` for `2019–22`), and `1/6` stratified subsample stability (`ARI = 0.9779`). Note that the selected `K=4` model exhibits weak cluster separation (`Silhouette = 0.1300`), providing useful descriptive meteorological regimes rather than proof of four natural discrete weather classes. Across `69,935` consecutive `1h` training pairs (`0` gaps), regime persistence ranges from `96.13%` (`R0`) to `98.10%` (`R2`), with seasonal evolution routed via `R0` (`0.0%` direct `R1` ↔ `R2` transitions).
- **Density & Hierarchical Findings**: `DBSCAN` (`ARI = 1.0` vs `sklearn`) identifies core modes (`U1_11D`, `eps=1.06`, `min_samples=30` yields `2` clusters, `61.35%` noise, Silhouette `0.4530`); these results are consistent with a continuous feature distribution rather than isolated density islands, without claiming proof of an atmospheric manifold. Ward agglomerative clustering on `1,200` stratified `U4-PCA10` samples matches `scipy` linkage merge distances within `5.68e-14` (`ARI = 1.0` vs `sklearn`).

### PCA Dimensionality Reduction & Downstream Forecasting (`U3_full_features`, 140 Features)

- **Variance & Numerical Rank**: Standardized `NumPyPCA` captures `80%` variance at `k=16`, `90%` at `k=29`, `95%` at `k=42`, and `99%` at `k=67`. Singular values drop sharply at rank `132 / 140` (`dev_2023` reconstruction MSE falls to `2.67e-30` at `k=132`), confirming the exact rank-deficiency observed in Task 03/04.
- **Downstream `eval_2024` Performance**:
  - **24h Temperature Regression**: `Ridge (alpha=0.01)` on `PCA(132)` matches full `140F` Ridge (`RMSE = 1.8059 °C`, `R² = 0.9572`), while combining `PCA(132)` with one-hot regime and centroid-distance features (`D_pca_plus_regime`) reaches `1.8036 °C`.
  - **24h Rain Classification**: `LogisticRegression` on `PCA(75)` improves `2024` `PR-AUC` from `0.8128` (`140F`) to `0.8212` (`F1 = 0.7138` tuned, `0.7351` at `t=0.50`), and `D_pca_plus_regime` reaches `PR-AUC = 0.8199` (`F1 = 0.7228`). By contrast, `GaussianNaiveBayes` degrades monotonically beyond `k=5` (`PR-AUC: 0.7161 -> 0.6127`) as low-variance orthogonal tails accumulate under diagonal-covariance assumptions.
- **Regime-Stratified Errors (`eval_2024`)**: Temperature error peaks in `R3 Cool-Humid Cyclonic / Rainy` (`RMSE = 1.9560 °C`, `n=1,134`) and is lowest in `R1 Cool Crisp Dry` (`1.6130 °C`, `n=1,992`). Rain detection is strongest in all-year `R3` (`876 / 1,134` positive forecast origins, `AP = 0.9675`, `F1 = 0.9062`) and weakest in all-year `R2 Hot Dry Clear Summer` (`204 / 3,053` all-year positive forecast origins, `AP = 0.2860`, all-year `FNR = 94.12%` at `t=0.50`); within meteorological summer JJA, `R2` contains `107 / 2,167` positive forecast origins (overlapping 24-hour positive forecast origins are not independent rain events).

![Weather regime profiles](reports/modeling/task06/figures/06_weather_regime_profiles.png)

![Monthly weather regime distribution](reports/modeling/task06/figures/08_monthly_weather_regime_prevalence.png)

![PCA cumulative explained variance](reports/modeling/task06/figures/15_pca_cumulative_explained_variance.png)

![PCA downstream classification performance](reports/modeling/task06/figures/19_pca_classification_performance.png)

See `reports/modeling/task06/summary.md` and accompanying CSV/JSON tables under `reports/modeling/task06/` for full regime transitions, loadings, stability, and downstream sweeps.

## Task 07 Decision Trees, Ensemble Learning & Explainability

Task 07 implements from-scratch NumPy CART `DecisionTreeRegressor`/`DecisionTreeClassifier`, `BaggingRegressor`/`BaggingClassifier` (with bootstrap OOB diagnostics), `RandomForestRegressor`/`RandomForestClassifier`, `BinaryAdaBoostClassifier`, and `GradientBoostingRegressor`/`GradientBoostingClassifier` alongside scikit-learn and CPU-only `XGBoost`, `LightGBM`, and `CatBoost` benchmarks. Hyperparameter tuning, boosting early stopping, threshold tuning, and Platt/Isotonic calibrator fitting occurred strictly on `dev_2023` (`8,736` origins) prior to writing `reports/modeling/task07/frozen-selection-manifest.json`; `eval_2024` (`8,760` origins) served as the frozen internal comparison period with zero 2025 access.

### Frozen 2023 Selections vs Highest Observed 2024 Models

| Task | Selection Role | Model | Representation | 2023 Dev | 2024 Eval Primary | Secondary 2024 Metrics |
|---|---|---|---|---:|---:|---|
| 24h Temp | Selected (`dev_2023`) | `CatBoost (140F)` (`cb_reg_2`, `459` trees) | `D_full_140` | `1.6758 °C` | `1.8009 °C` RMSE | `MAE = 1.3754 °C`, `R² = 0.9574`, `MBE = -0.3179 °C` |
| 24h Temp | Highest Observed (`eval_2024`) | `LightGBM (140F)` (`lgb_reg_0`, `562` trees) | `D_full_140` | `1.6940 °C` | **`1.7794 °C` RMSE** | `MAE = 1.3584 °C`, `R² = 0.9584`, `MBE = -0.2756 °C` |
| 24h Temp | Residual Formulation | `LightGBM Residual (140F)` | `D_full_140` | `1.6902 °C` | `1.7914 °C` RMSE | `HGB Residual = 1.7985 °C`, `Ridge 140F = 1.8059 °C` |
| 24h Rain | Selected (`dev_2023`) | `LightGBM (140F)` (`lgb_cls_1_0`, `252` trees) | `D_full_140` | `0.8432` AP | `0.8261` AP | `ROC-AUC = 0.9178`, `F1(0.50) = 0.7297`, `F1(0.300) = 0.7157`, `ECE = 0.0266` |
| 24h Rain | Highest Observed (`eval_2024`) | `ExtraTrees (sklearn) (140F)` (`et_cls_3`) | `D_full_140` | `0.8272` AP | **`0.8365` AP** | `ROC-AUC = 0.9276`, `F1(0.50) = 0.7256`, `Brier = 0.0722` |
| 24h Rain | Feature Group Best (`HGB`) | `HGB (C_meteo_history_87)` | `C_meteo_history_87` | `0.8368` AP | `0.8363` AP | `ROC-AUC = 0.9267`, `F1(0.50) = 0.7385`, `ECE = 0.0162` |

- **Custom From-Scratch & Parity (`n=10,000` subset / full `d=8` tree)**: Custom exact CART (`max_depth=6`, `n=10,000`) matches `sklearn` (`dev_2023` Temp RMSE `1.9992` vs `1.9991 °C`; Rain AP `0.7120` vs `0.7108`); JSON save/load achieves `0.0` `max_abs_diff` across trees, forests, and gradient boosting. Custom `GradBoost` (`80s` Temp `2024 RMSE = 1.8367 °C`; `78s` Rain `2024 AP = 0.8192`), `Bagging` (`50t`: `1.8586 °C` / `0.8220` AP), `RandomForest` (`50t`: `1.8982 °C` / `0.8132` AP), and `BinaryAdaBoost` (`40s`: `0.8096` AP) behave consistently under controlled training size bounds.
- **Explainability, Summer Rain & Regimes (`eval_2024`)**: 24h-block permutation (`HGB 140F`) and `TreeExplainer` SHAP (`LightGBM 140F`, `n=800`) identify `temperature_2m`, `temperature_2m_rolling_max_3h`, `temperature_2m_lag_168h`, and cyclical seasonality (`day_of_year_cos`, `hour_of_day_cos`) as dominant temperature predictors (`Temperature history` group drop `+4.4911 °C`), while precipitation depends primarily on `precipitation`, `cloud_cover`, `wind_direction_sin`, `relative_humidity_2m`, and `wind_speed_10m` (`Wind` group AP drop `-0.0737`, `Precipitation` `-0.0679`). In meteorological summer `R2 ∩ JJA` (`107 / 2,167` positive origins), `LightGBM (140F)` raises AP from `0.2752` (`LogReg 140F`) to `0.3941` (`F1 = 0.2308` at `t=0.300`, `FNR = 85.98%`).
- **Paired Temporal Uncertainty (`B=300` moving-block bootstrap)**: At `L=168h`, `CatBoost (140F)` vs `Ridge (140F)` (`-0.0050 °C`, `95% CI [-0.0454, +0.0372]`) and `LightGBM (140F)` vs `LogReg (140F)` (`+0.0108` AP, `95% CI [-0.0093, +0.0379]`) cross zero, whereas `LightGBM (140F)` achieves significantly lower 2024 temperature RMSE than `CatBoost (140F)` (`diff = +0.0215 °C`, `95% CI [+0.0050, +0.0425]`).

![Temperature model leaderboard](reports/modeling/task07/figures/09_temperature_model_leaderboard.png)

![Precipitation model leaderboard](reports/modeling/task07/figures/12_precipitation_model_leaderboard.png)

![Model explainability](reports/modeling/task07/figures/22_model_explainability.png)

![Paired metric uncertainty](reports/modeling/task07/figures/26_paired_metric_uncertainty.png)

See `reports/modeling/task07/summary.md`, `frozen-selection-manifest.json`, `regression-leaderboard.csv`, `classification-leaderboard.csv`, `walk-forward-results.csv`, `weather-regime-errors.json`, `calibration-results.csv`, `feature-importance.csv`, `uncertainty-analysis.json`, and `experiment-config.json` for complete diagnostics.

## Task 08 Tensor Engine, Computational Graph & Automatic Differentiation

Task 08 implements a modular NumPy reverse-mode automatic differentiation engine (`earthcast.autodiff`) in `float64` on CPU as the mathematical foundation for Task 09 neural networks, reusing the Task 04 optimization engine via `optimizer_step` without external autodiff dependencies internally (`torch-2.14.1+cpu` used strictly as an independent parity reference).

### Supported Capabilities & Minimal Usage

- **Core Engine (`Tensor` & DAG)**: Read-only `float64` backing arrays, dynamic directed acyclic graph construction, iterative topological traversal (tested to depth `250` without recursion errors), ephemeral per-pass intermediate gradient buffers preventing repeated-backward leaks, `sum_to_shape` broadcasting reduction, and Graphviz DOT/JSON inspection (`reports/modeling/task08/graph-examples/`).
- **Operations & Stable Losses**: Arithmetic (`+`, `-`, `*`, `/`, unary `-`, scalar `**`), elementwise (`exp`, `log`, `log1p`, `sqrt`, `abs`, `tanh`, `sigmoid`, `relu`, `leaky_relu`, `softplus`), reductions (`sum`, `mean` with `axis`/`keepdims`), shape/indexing (`reshape`, `transpose`, `squeeze`, `unsqueeze`, slicing & repeated-index gather via `np.add.at`), ND `matmul`, `mse_loss`, `half_mse_loss`, `mae_loss`, numerically stable `binary_cross_entropy_with_logits` (`softplus(z) - y*z` with optional normalized `sample_weights`), and `l2_regularization`.

~~~python
from earthcast.autodiff import Tensor, half_mse_loss, l2_regularization, optimizer_step, zero_grad
from earthcast.optimization import Adam

w = Tensor([0.0, 0.0], requires_grad=True, label="w")
b = Tensor([0.0], requires_grad=True, label="b")
opt = Adam(learning_rate=0.05)

zero_grad([w, b])
loss = half_mse_loss(Tensor(X_train) @ w + b, y_train) + l2_regularization(w, 0.01)
loss.backward()
optimizer_step([w, b], opt)
~~~

### Verification, Parity & Benchmark Summary (`real_antalya_guarded`, Seed 42, `Thread=1`)

| Verification Suite | Scope / Configuration | Measured Outcome |
|---|---|---|
| Central Finite-Diff Gradcheck (`eps=1e-6`) | 34 op/loss/broadcast/graph cases (incl. masked ReLU boundary) | **34 / 34 passed** |
| PyTorch `float64` Reference Parity | 12 cases (`2.14.1+cpu`, `atol=1e-10`, `rtol=1e-8`) | **12 / 12 passed** |
| 140F Analytical vs Autodiff Gradients | 5 regression & logistic objectives (`n=512`, 140 features) | Max `|diff| = 6.217e-15` |
| Linear Regression 15-Epoch Parity | `4,096` train / `8,736` `dev_2023`, `Adam(lr=0.05, bs=256)` | Weight diff `0.000e+00`, `dev_2023` RMSE `10.296232 °C` (short-horizon parity check) |
| Logistic Regression 15-Epoch Parity | Unweighted `bs=256` & balanced full-batch | Weight diff `0.000e+00` (`AP=0.799517`) / `1.332e-15` (`AP=0.780653`) |
| Task 04 Optimizer Adapter Parity | `GradientDescent`, `Momentum`, `RMSProp`, `Adam` (40 steps) | Max param diff `0.000e+00` across all 4 |
| Numerical Stability & Graph Release | Extreme BCE `[-1000..1000]`, depth `250` chain, `weakref` check | `100%` finite (`naive` fails 3x); depth `250` `grad=0.081059`; all graphs released |
| CPU Runtime (`512x140` / `4096x140`) | Median forward + backward (warm-up excluded) | Autodiff `1.041 / 3.846 ms` vs Analytical `0.051 / 0.326 ms` vs PyTorch `0.174 / 0.562 ms` |

![Scalar computational graph](reports/modeling/task08/figures/01_scalar_computational_graph.png)

![Gradient check comparison](reports/modeling/task08/figures/07_gradient_check_comparison.png)

![Stable BCE extreme logits](reports/modeling/task08/figures/12_stable_bce_extreme_logits.png)

![PyTorch reference agreement](reports/modeling/task08/figures/17_pytorch_reference_agreement.png)

See `reports/modeling/task08/summary.md`, `supported-operations.json`, `gradient-check-results.json`, `pytorch-reference-comparison.json`, `analytical-vs-autodiff-results.json`, `numerical-stability-results.json`, `optimizer-integration-results.json`, `runtime-benchmark.csv`, `memory-benchmark.csv`, `experiment-config.json`, and `graph-examples/` for complete results.

## Task 09 Neural Network Engine & Multilayer Perceptrons

Task 09 builds a lightweight, PyTorch-inspired neural network engine (`earthcast.nn`) directly on top of Task 08's `float64` reverse-mode autodiff engine and Task 04's NumPy optimizers, implementing `MLPRegressor`, `MLPClassifier`, and shared-trunk `MultiTaskMLP` under the strict chronological protocol (`2015–2022` train `69,936`, `2023` dev selection/early stopping/threshold/calibration `8,736`, `2024` frozen internal comparison `8,760`; `2025` untouched).

### Neural Engine Components & Minimal Example

- **`earthcast.nn`**: `Parameter`, `Module` (recursive named parameter registration, shared parameter deduplication, `train()`/`eval()`, `state_dict()`/`load_state_dict()`), `Linear`, activation layers (`ReLU`, `LeakyReLU`, `Tanh`, `Sigmoid`, `Identity`, `Softplus`), `Sequential`, reproducible initializers (`zeros`, `normal`, `xavier_uniform`, `xavier_normal`, `he_uniform`, `he_normal`), `Trainer` (mini-batch training, exact partial-batch sample-weighted loss, gradient norm tracking, divergent/non-finite stopping, `dev_2023` early stopping), and safe JSON + no-pickle NPZ inference and resumable training checkpoints.
- **High-Level Forecasters**: `MLPRegressor` (with train-only `TargetScaler` and optional `t + 24h - t` residual formulation), `MLPClassifier` (logit output with numerically stable BCE-with-logits and optional balanced class weighting), and `MultiTaskMLP` (`Shared Trunk -> Temperature Head + Precipitation Head`).

~~~python
from earthcast.models.mlp import MLPRegressor

model = MLPRegressor(
    input_dim=19,
    hidden_dims=(64, 32),
    activation="relu",
    init_method="he_normal",
    optimizer_config={"name": "adam", "learning_rate": 0.005},
    batch_size=512,
    max_epochs=24,
    patience=6,
    seed=42,
)
model.fit(X_train_std, y_train_temp, X_dev=X_dev_std, y_dev=y_dev_temp)
preds = model.predict(X_eval_std)
~~~

### Verification & Forecasting Results (`real_antalya_guarded`, Seed 42, `Thread=1`)

| Benchmark / Model | Scope / Configuration | `dev_2023` | `eval_2024` / Outcome |
|---|---|---|---|
| Backprop & Trajectory Parity | 2-layer Reg + Cls & 12-step Adam vs `torch.float64` | — | Manual max `\|diff\| = 2.776e-17`; trajectory max `\|diff\| = 1.665e-16` |
| Synthetic Nonlinearity | XOR (`4` pts) / `sin(x)+0.25x^2` (`256` eval pts) | — | XOR `75% -> 100%`; eval RMSE `0.8030 -> 0.0207` (shallow) / `0.0390` (deep) |
| Divergent LR & Checkpoints | `GradientDescent(lr=50)` / JSON+NPZ save-load | — | `diverged=True` at epoch 1; reload diff `0.000e+00` (single & multi-task) |
| Selected Temp MLP (`reg_med_19`) | `B_19` (`64->32->1`, `3,393` params, `best_epoch=7`, `fit=3.998 s`) | `1.6998 °C` RMSE | **`1.8508 °C` RMSE** (`MAE=1.4141 °C`, `R²=0.9550`, `infer=15.53 ms`) |
| Best 2024 Temp MLP (`reg_med_mom_140`) | `D_140` (`64->32->1`, `11,137` params, `Momentum lr=0.01`) | `1.7772 °C` RMSE | `1.8269 °C` RMSE (`Task 07` refs: `CatBoost 1.8009`, `LightGBM 1.7794 °C`) |
| Selected Rain MLP (`cls_med_87`) | `C_87` (`64->32->1`, `7,745` params, `best_epoch=4`, `thr=0.375`, `fit=5.896 s`) | `0.8405` AP | **`0.8023` AP** (`ROC-AUC=0.8993`, `F1_default=0.7146`, `ECE 0.0394 -> 0.0265` w/ Platt) |
| Best 2024 Rain MLP (`cls_med_pca75`) | `F_pca75` (`64->32->1`, `6,977` params, `best_epoch=1`) | `0.8252` AP | `0.8200` AP (`Task 07` refs: `LightGBM 0.8261`, `ExtraTrees 0.8365`) |
| Multi-Task MLP (`mt_w1_1`) | `D_140` (`11,104` shared + `66` head params, `lambda=1:1`) | `2.1707 °C` / `0.8297` AP | Temp `2.1969 °C` (negative transfer) / Rain `0.8174` AP (`AUC=0.9145`, positive vs `0.8023`) |
| PyTorch Practical Ref (`float32`/`64`) | Same `reg_med_19` / `cls_med_87` specs (`torch-2.14.1+cpu`) | `1.6945 °C` / `0.8311` AP (`f32`) | Fit `2.830 s` / `4.450 s` (`f32`) vs `3.998 s` / `5.896 s` custom (`f64`) |
| Seed Stability (`42`, `123`, `777`) | `reg_med_19` / `cls_med_87` frozen architectures | std `0.0173 °C` / `0.0046` AP | `2024` std `0.0386 °C` RMSE / `0.0082` AP |

![MLP Architecture](reports/modeling/task09/figures/01_mlp_architecture.png)

![PyTorch Training Equivalence](reports/modeling/task09/figures/08_pytorch_training_equivalence.png)

![Temperature Model Leaderboard](reports/modeling/task09/figures/12_temperature_model_leaderboard.png)

![Precipitation Model Leaderboard](reports/modeling/task09/figures/15_precipitation_model_leaderboard.png)

![Multi-Task Learning Comparison](reports/modeling/task09/figures/21_multitask_learning_comparison.png)

See `reports/modeling/task09/summary.md`, `frozen-selection-manifest.json`, `hyperparameter-search-results.csv`, `regression-leaderboard.csv`, `classification-leaderboard.csv`, `multitask-results.csv`, `backpropagation-verification.json`, `pytorch-reference-comparison.json`, `serialization-verification.json`, `regime-error-analysis.json`, `seed-stability.csv`, and `runtime-benchmark.csv` for full numerical logs.

## Task 10 Advanced Neural Network Training, Normalization & Regularization

Task 10 extends `earthcast.nn` and `earthcast.optimization` with persistent module buffers, regularization, normalization, modern smooth activations, residual connections, decoupled weight decay, learning-rate schedulers, stable gradient clipping, and exact resumable training checkpoints, while landing Task 09 review fixes (separate `zero_activation_fraction` vs sample-level `inactive_neuron_fraction`, transactional optimizer rollback, stop-condition vs convergence terminology, and resume validation).

### Implemented Components & Minimal Usage

- **`Module` Buffers & Modern Layers**: `register_buffer(name, value, persistent=True)`, `buffers()`, `named_buffers()`, inverted `Dropout` with per-module RNG state serialization, `BatchNorm1d` (biased batch variance + Bessel-corrected unbiased running variance + `N>=2` training policy), `LayerNorm`, compositional `SiLU` and tanh-approximation `GELU`, and `ResidualBlock` (identity or projection shortcuts with pre/post normalization and optional dropout).
- **Optimization & Scheduling**: Decoupled `AdamW` with automatic `0.0` decay grouping for biases and `BatchNorm1d`/`LayerNorm` parameters (`build_adamw_weight_decays`), six LR schedulers (`StepLR`, `ExponentialLR`, `CosineAnnealingLR`, `ReduceLROnPlateau` monitored strictly on `dev_2023`, `LinearWarmupLR`, `WarmupCosineLR`), and global/value gradient clipping (`clip_grad_norm`, `clip_grad_value`) applied before transactional `optimizer_step`.

~~~python
from earthcast.models.mlp import MLPClassifier
from earthcast.optimization import AdamW

model = MLPClassifier(
    hidden_dims=(128, 64, 32),
    activation="gelu",
    norm_type="layernorm",
    dropout_p=0.15,
    optimizer=AdamW(learning_rate=0.0025, weight_decay=5e-3),
    scheduler_config={"name": "warmup_cosine", "warmup_steps": 2, "total_steps": 22, "eta_min": 2e-4, "start_factor": 0.3},
    max_grad_norm=5.0,
    batch_size=512,
    max_epochs=22,
    patience=6,
    seed=42,
)
model.fit(X_train_std, y_train_rain, X_dev=X_dev_std, y_dev=y_dev_rain)
probs = model.predict_proba(X_eval_std)
~~~

### Verification & Forecasting Results (`real_antalya_guarded`, Seed 42, `Thread=1`)

| Benchmark / Model | Scope / Configuration | `dev_2023` | `eval_2024` / Outcome |
|---|---|---|---|
| `BatchNorm1d` & `LayerNorm` Parity | vs `torch.nn` in `float64` | — | Forward diff `<= 6.66e-16`; `dX`/`dgamma`/`dbeta` `<= 1.78e-15`; running stats `<= 2.22e-16` |
| `AdamW`, `Dropout`, `SiLU`/`GELU` & Schedulers | vs `torch.float64` & `torch.optim` | — | `AdamW` max diff `0.00e+00`; `Dropout` `0.00e+00`; `SiLU`/`GELU` `<= 2.86e-15`; Schedulers `<= 6.94e-18` |
| Checkpoint Resume & Save/Load | `Dropout` + `BatchNorm1d` + `AdamW` + `StepLR` | — | Mid-run resume loss/pred max diff `0.00e+00`; checkpoint reload max diff `0.00e+00` |
| Selected Temp MLP (`t10_reg_gelu_ln`) | `B_19` (`64->32->1`, `GELU`+`LayerNorm`+`AdamW`, `fit=48.08 s`) | `1.6802 °C` RMSE | `1.9333 °C` RMSE (`R²=0.9509`, `infer=78.30 ms`) |
| Post-Freeze Temp Variant (`t10_reg_combined_140_res`) | `D_140` (`128->64->32->1`, residual target, `GELU`+`LN`+`Drop 0.15`+`AdamW`) | `1.7066 °C` RMSE | **`1.7595 °C` RMSE** (`MAE=1.3459 °C`, `R²=0.9593`; `t10_reg_adamw_1e2`: `1.8442 °C`) |
| Selected Rain MLP (`t10_cls_dropout_01`) | `C_87` (`64->32->1`, `ReLU`+`Dropout 0.1`+`Adam`, `thr=0.30`, `fit=7.16 s`) | `0.8461` AP | **`0.8172` AP** (`+0.0149` vs Task 09 `0.8023`, 95% block-CI `[+0.0015, +0.0358]`; `AUC=0.9069`, `Platt LogLoss 0.2934 -> 0.2751`, `Isotonic ECE 0.0302 -> 0.0220`) |
| Post-Freeze Rain Variant (`t10_cls_residual_87`) | `C_87` (`ResidualBlock(64,64)` pre-`LN`+`GELU`+`Drop 0.15`+`AdamW`+`WarmupCosine`) | `0.8422` AP | **`0.8304` AP** (`AUC=0.9165`, `F1_tuned=0.7330`, `Brier=0.0724`, generalization gap `0.0673` vs `0.1268` ref) |
| Regularized Multi-Task (`mt_t10_reg_w2_1`) | `D_140` (`128->64`, `GELU`+`LN`+`Drop 0.15`+`AdamW`, `lambda=2:1`) | — | Temp **`1.9326 °C`** (`-0.3077 °C` vs Task 09 MT `2.2403 °C`), Rain **`0.8278` AP** (`cos(g_temp, g_rain)=0.034..0.053`) |
| Learning Curves (`2016 -> 2022`, `N=17,352 -> 69,936`) | Chronological subsets evaluated on fixed `dev_2023` | `1.8169 -> 1.7005 °C` / `0.7968 -> 0.8461` AP | Regularized Rain MLP surpasses `LogReg 87F` (`0.7873`), `LightGBM` (`0.8329`), & `T09 MLP` (`0.8405`) at `N=69,936` |
| Seed Stability (`42`, `123`, `777`) | `t10_reg_gelu_ln` / `t10_cls_dropout_01` | — | `2024` Temp `1.9153 ± 0.0135 °C` (tighter than T09 `1.9034 ± 0.0386 °C`); Rain `0.8203 ± 0.0083` AP (vs T09 `0.8111 ± 0.0082`) |

![Regularization ablation](reports/modeling/task10/figures/10_precipitation_regularization_ablation.png)

![Chronological learning curves](reports/modeling/task10/figures/16_learning_curves_sample_size.png)

![Activation sparsity diagnostics](reports/modeling/task10/figures/14_activation_sparsity_diagnostics.png)

![Multi-task gradient alignment](reports/modeling/task10/figures/22_multitask_regularized_and_gradient_alignment.png)

See `reports/modeling/task10/summary.md`, `frozen-selection-manifest.json`, `ablation-regression.csv`, `ablation-classification.csv`, `learning-curves.csv`, `regression-leaderboard.csv`, `classification-leaderboard.csv`, `calibration-results.csv`, `multitask-results.csv`, `gradient-diagnostics.json`, `activation-sparsity.json`, `seed-stability.csv`, `regime-error-analysis.csv`, `summer-rain-analysis.json`, `uncertainty-analysis.json`, `runtime-benchmark.csv`, `checkpoint-resume-verification.json`, `figure-regeneration-manifest.json`, and `serialization-check.json` for full logs.

## Task 11 Regional Meteorological Data Engineering & Spatiotemporal Infrastructure

Task 11 extends EarthCast from single-grid-cell tabular tables to multidimensional spatiotemporal ERA5 tensors (`[time, channel, latitude, longitude]`) without yet training convolutional, recurrent, or attention neural models, alongside Task 10 review fixes (pre-manifest freezing of all candidate/baseline thresholds and zero-placeholder report-driven figure regeneration).

### Implemented Regional Infrastructure & CLIs

- **Grid & Canonical Channels (`earthcast.regional`)**: Configurable odd-sized grid (`RegionalGridConfig`, default `9×9`, `0.25° × 0.25°`, latitude descending N→S `38.00°N..36.00°N`, longitude ascending W→E `29.75°E..31.75°E`, Antalya center `[4,4]` = `(37.00°N, 30.75°E)`), `11` canonical `float32` channels (`temperature_2m`, `dew_point_2m`, `relative_humidity_2m`, `precipitation`, `surface_pressure`, `pressure_msl`, `wind_speed_10m`, `wind_direction_sin`, `wind_direction_cos`, `cloud_cover`, `shortwave_radiation`), and separate `(3, 9, 9)` static features (`latitude`, `longitude`, `elevation_m`).
- **Acquisition & Storage (`earthcast-download-regional`, `earthcast-prepare-regional`, `earthcast-validate-regional`)**: Provider preflight & `CDSRegionalProvider` interface + unit-conversion pipeline; resumable SHA-256-verified `.json.gz` partitioned acquisition via Open-Meteo ERA5 (`models=era5`, `cell_selection=nearest`, `elevation=nan` x81, `timezone=UTC`); strict `< 2025-01-01` date validation before provider requests; and chunked Xarray/Zarr v2 storage (`chunks=(168, 11, 9, 9)`, `blosc_zstd` level 5 bitshuffle, `float64 → float32` quantization max abs error `4.88e-05` hPa).
- **Train-Only Normalization, Lazy Windows & Loaders (`earthcast-analyze-regional`, `earthcast-benchmark-regional-loader`)**: Streaming `< 2023` normalizer (`RegionalChannelNormalizer`, optional `precip_log1p`, unit-circle identity policy for wind `sin/cos`), causal `SpatiotemporalWindowIndex` (`X[t-L+1 : t+1]` for `L ∈ {1, 6, 12, 24, 48, 72, 168}` in `spatial`, `temporal`, `spatiotemporal`, and `hybrid` modes joined on `forecast_origin`), process-safe `TorchRegionalDataset` + `NumPyBatchIterator` enforcing chronological `dev`/`eval` ordering.

~~~python
from pathlib import Path
from earthcast.regional.dataset import build_regional_dataset, create_pytorch_dataloader
from earthcast.regional.normalization import RegionalChannelNormalizer

norm = RegionalChannelNormalizer.load(Path("reports/data/task11/normalization-stats.json"))
ds_train = build_regional_dataset(
    store_path=Path("data/regional/era5_9x9_2015_2024.zarr"),
    split="train",
    lookback_hours=24,
    mode="spatiotemporal",
    target_mode="multitask",
    normalizer=norm,
    include_static=True,
)
loader = create_pytorch_dataloader(ds_train, batch_size=32, shuffle=True, num_workers=0, seed=42)
~~~

### Verified Regional Results, Completion & CNN Readiness (`holdout_2025_accessed = False`)

| Component / Metric | Scope / Notes | Measured Outcome |
|---|---|---|
| **2018 Pilot Validation (`2018-01-01..07`)** | `168` hours × `81` cells (`165 KB` `.json.gz`, `2.05 s`) | `81/81` unique coordinates (`max_lat_diff=0.0`, `max_lon_diff=0.0`); `precip`/`msl`/`wind`/`cloud`/`rad` MAE `0.0`; `T2m` bias `-1.25 °C` (`248 m` vs `53 m` DEM lapse) |
| **Complete Regional Store Coverage** | Resumable `.json.gz` partitions (`92.75 MiB`) → Atomic Zarr v2 | **`87,672` / `87,672` hours** (`2015-01-01..2024-12-31`, `20/20` partitions, `0` gaps); Zarr `121.57 MiB` vs `297.99 MiB` uncompressed (`2.45×` ratio); full SHA-256 `6b4a7ea6...082fd` |
| **Provider Status & Quota Resolution** | Open-Meteo quota resolved (`no bypass`); CDS LSM noted | **Open-Meteo**: all `20/20` partitions acquired (`10` reused from Task 11 + `10` resumed); **CDS**: `land_sea_mask` unavailable without interactive auth/license (not fabricated) |
| **Target Alignment (`forecast_origin`)** | Single-cell Task 02/05 labels & SHA-256 verified untouched | `train=69,936/69,936`, `dev=8,736/8,736`, `eval=8,760/8,760` (`87,432` total, `full_coverage_verified=True`, `target_timestamp = origin + 24h`) |
| **Regional EDA (`2015–2022` Training)** | `81` cells (`26` near-zero-elevation `<= 0.5 m`, `55` elevated up to `1,658 m`) | Mean T `10.62–21.31 °C` (`r=-0.9907` vs elev; `20.68 °C` vs `13.77 °C`); annual precip `323.2–1,178.8 mm/yr`; wet-cell coverage at `t` (`37.2%` rain+ vs `4.7%` rain-); `5,680,368` norm samples/ch |
| **Lazy Zarr Loader & CNN Readiness** | `L=24h, bs=32` + `30` split/mode/loader checks (`7` lookbacks) | NumPy Zarr `1,020.5 samples/s`; PyTorch `nw=0` `1,256.0 s/s`, `nw=2` `1,419.1 s/s` (`L=1h bs=64`: `1,981.9 s/s`); **`cnn_ready=True`** (`dev`/`eval` chronological order enforced) |

![Regional Grid Layout](reports/data/task11/figures/01_regional_grid_layout.png)

![Seasonal Temperature Maps](reports/data/task11/figures/10_seasonal_temperature_maps.png)

![Spatiotemporal Precipitation Sequence](reports/data/task11/figures/16_spatiotemporal_precipitation_sequence.png)

![Dataset Split and Acquisition Status](reports/data/task11/figures/21_dataset_split_timeline.png)

See `reports/data/task11/summary.md`, `provider-config.json`, `acquisition-pilot-report.json`, `acquisition-blocker-report.json`, `storage-report.json`, `static-feature-manifest.json`, `regional-quality-report.json`, `target-alignment-report.json`, `normalization-stats.json`, `regional-eda-summary.json`, `regional-eda-cells.csv`, `spatial-correlations.csv`, `center-cell-source-comparison.csv`, `dataloader-benchmark.csv`, `cnn-readiness-report.json`, and `experiment-config.json` for complete metrics.

## Task 12 Convolutional Neural Networks & Spatial Weather Forecasting

Task 12 extends EarthCast's custom NumPy reverse-mode autodiff engine (`earthcast.autodiff`) and neural library (`earthcast.nn`, `earthcast.models`) with differentiable 2D convolution, pooling, `BatchNorm2d`, `GroupNorm`, `SpatialResidualBlock`, `SpatialCNNNet`, and `HybridCNNMLPNet`, evaluated under strict Task 11.1 review safeguards (`full_content_v2` coordinate-verified Zarr fingerprint `a637b786...a2923`, fail-closed preflight, train-only `2015–2022` normalization, `2023` frozen selection/thresholds before `2024` evaluation, `holdout_2025_accessed = False`).

### Custom 2D Engine, Spatial Models & Reproduction Command

- **Differentiable 2D Operations (`earthcast.autodiff.convolution`, `earthcast.autodiff.pooling`)**: Cross-correlation `conv2d` (`im2col` + matrix multiply with naive forward/backward verification references, rectangular kernels, stride, padding, dilation, optional bias), `max_pool2d`, `avg_pool2d`, `global_avg_pool2d`, and differentiable `concatenate`.
- **Spatial NN Modules & Architectures (`earthcast.nn.convolution`, `pooling`, `spatial`, `earthcast.models.spatial_cnn`, `hybrid_cnn`)**: `Conv2d` (convolutional `fan_in = C_in * K_h * K_w` initialization), `MaxPool2d`, `AvgPool2d`, `GlobalAveragePool2d`, `BatchNorm2d` (NHWC/NCHW `(0, 2, 3)` stats & persistent buffers), `GroupNorm`, `SpatialResidualBlock`, `SpatialAggregator` (`center`, `gap`, `center_gap`, `flatten`), `StaticFeatureScaler`, `SpatialCNNRegressor`/`Classifier`, `HybridCNNRegressor`/`Classifier` (dual-branch spatial + `19F`/`87F`/`140F` tabular fusion), and exact PyTorch mirrors (`TorchSpatialCNNNet`, `TorchHybridCNNMLPNet`).
- **End-to-End CLI (`earthcast-train-cnn`)**: Supports `--full`, `--quick`, `--synthetic-only`, `--dev-only`, `--eval-only`, and `--threads`.

~~~bash
.venv/bin/earthcast-train-cnn --full --threads 4
~~~

### Verified Parity, Ablations & 2024 Forecasting Results (`real_era5_9x9_and_140f`, Seed 42)

| Component / Model | Scope / Info Access | `dev_2023` Selection | `eval_2024` / Outcome |
|---|---|---|---|
| **Engine Parity (`float64`)** | `Conv2d`, `MaxPool2d`, `AvgPool2d`, `BatchNorm2d`, `Concatenate`, 5-step `ResCNN` | — | `Conv2d` fwd/grad diff `<= 7.11e-15`; `BatchNorm2d` `<= 2.22e-15`; 5-step ResCNN eval diff **`8.88e-16`** |
| **Synthetic CV Verification** | Shifted stripes (`Exp A/B`), gradient field (`Exp C`), neighbor field (`Exp D`) | — | Custom CNN: **`100.0%`** acc vs `55.0%` Center MLP; `0.2142` vs `0.7367` RMSE (`Exp C`); `0.1032` vs `0.3343` (`Exp D`) |
| **Spatial Crop Ablation (`1×1 → 9×9`)** | Matched `11ch` current-hour spatial snapshots (`norm_cnn`, `center_gap`) | Temp `1.8493 → 1.6704 °C`; Rain `0.8316 → 0.8705` AP (`7×7`) | Temp **`1.9302 → 1.7737 °C`** RMSE; Rain **`0.8156 → 0.8610`** AP (`9×9`) |
| **Selected Spatial Temp CNN (`reg_cnn_agg_flatten`)** | `9×9` `11ch` snapshot (`fit=44.92 s`, `89,297` params) | `1.6570 °C` RMSE | **`1.7938 °C`** RMSE (`MAE=1.3878 °C`, `R²=0.9577`; `CenterMLP 1×1`: `1.8904 °C`; `FlatMLP 9×9`: `1.7877 °C`) |
| **Best Spatial Snapshot Temp CNN (`reg_cnn_9x9_center_gap`)** | `9×9` `11ch` snapshot (`8,401` params, `center_gap`) | `1.6704 °C` RMSE | **`1.7737 °C`** RMSE (`MAE=1.3662 °C`, beats Task 07 `CatBoost 140F` `1.8009 °C` & `LightGBM 140F` `1.8028 °C`) |
| **Hybrid & Fusion Temp (`reg_hybrid_140f` / `reg_flat_plus_140f_mlp`)** | `9×9` (`14ch`) + `140F` historical features | `1.6300` / `1.5826 °C` | **`1.7128 °C`** (`Hybrid CNN`, `22,017` params) / **`1.6740 °C`** (`Flat+140F MLP`, beating T10 ResMLP `1.7595 °C`) |
| **Selected Spatial Rain CNN (`cls_cnn_agg_gap`)** | `9×9` `11ch` snapshot (`7,377` params, `thr=0.40`) | `0.8811` AP | **`0.8657` AP** (`AUC=0.9409`, `F1=0.7738`, `ECE=0.0153`, beating Task 07 `ExtraTrees 140F` `0.8365` by `+0.0292`) |
| **Top Rain Snapshot / Fusion Models** | `9×9` `11ch` `LightGBM` / `Flattened 9×9 + 140F MLP` | `0.8719` / `0.8840` AP | **`0.8666` AP** (`cls_lgbm_flat_9x9`, `ECE=0.0130`) / **`0.8689` AP** (`cls_flat_plus_140f_mlp`, `AUC=0.9417`) |
| **Hybrid Uncertainty (`24h`/`168h` Block CI)** | `reg_hybrid_19f` / `cls_hybrid_19f` vs Tabular MLP (`19F`/`87F`) & Spatial CNN vs Flat MLP | — | Hybrid vs Tabular: Temp `ΔRMSE = -0.0604 °C` (`[-0.1066, -0.0224]`), Rain `ΔAP = +0.0510` (`[+0.0256, +0.0877]`); Spatial CNN superiority over matched Flat MLP not established by block CIs |
| **Serialization & Custom Subset Parity** | Saved PyTorch & `save_inference_checkpoint` (`n=1,024`, 2 ep) | — | Reload max diff `0.0` (custom & PyTorch); custom `1024`-sample subset `3.33 s` (`204.3 MiB` peak) vs PyTorch `0.24 s` |

![Custom vs PyTorch Gradient Agreement](reports/modeling/task12/figures/08_custom_vs_pytorch_gradient_agreement.png)

![Temperature Spatial Crop Ablation](reports/modeling/task12/figures/12_temperature_spatial_ablation.png)

![2024 Temperature Model Leaderboard](reports/modeling/task12/figures/18_temperature_model_leaderboard.png)

![2024 Precipitation Model Leaderboard](reports/modeling/task12/figures/19_precipitation_model_leaderboard.png)

![Spatial Input-Gradient Saliency Maps](reports/modeling/task12/figures/25_spatial_saliency_maps.png)

![Hybrid Model Comparison](reports/modeling/task12/figures/30_hybrid_model_comparison.png)

See `reports/modeling/task12/summary.md`, `regional-preflight-report.json`, `convolution-verification.json`, `pooling-verification.json`, `batchnorm2d-verification.json`, `pytorch-reference-comparison.json`, `synthetic-experiment-results.json`, `receptive-field-analysis.json`, `architecture-configurations.json`, `hyperparameter-search-results.csv`, `frozen-selection-manifest.json`, `regression-leaderboard.csv`, `classification-leaderboard.csv`, `spatial-ablation-results.csv`, `static-feature-ablation.csv`, `aggregation-comparison.csv`, `hybrid-model-results.csv`, `training-history.csv`, `spatial-explainability.json`, `regime-error-analysis.json`, `summer-rain-analysis.json`, `calibration-results.csv`, `uncertainty-analysis.json`, `seed-stability.csv`, `runtime-benchmark.csv`, and `serialization-verification.json` for complete logs.

## Task 13 Recurrent Neural Networks & Temporal Weather Forecasting

Task 13 extends EarthCast's custom NumPy reverse-mode autodiff engine (`earthcast.autodiff`) and neural library (`earthcast.nn`, `earthcast.models`) with differentiable sequence operations, from-scratch `RNN`, `LSTM`, `GRU`, Truncated BPTT, and `HybridRecurrentMLPNet` models, plus causal hourly regional summary sequences (`earthcast.regional.temporal`) evaluated under strict preflight validation (`full_content_v2` Zarr fingerprint `a637b786...a2923`, train-only `2015–2022` `SequenceFeatureScaler`, frozen `2023` selection/thresholds/calibrators, `holdout_2025_accessed = False`, `34` generated figures). Task 12 review hardening (verified artifact SHA-256 checksums, persisted `2023` calibration bundles, `eval_only` parity, `normalizer_period` provenance, and canonical benchmark registry) was completed first in `src/earthcast/benchmark_registry.py` and `src/earthcast/spatial_experiments.py`.

### Custom Recurrent Engine, Causal Sequences & Reproduction Command

- **Sequence Autodiff & Recurrent Modules (`earthcast.autodiff.sequence`, `earthcast.nn.recurrent`, `earthcast.nn.initialization`)**: `stack`, `unbind`, `split`, `swapaxes`, `bmm`, `sequence_mean`, `sequence_sum`, `orthogonal_init`, `RNNCell`, `LSTMCell` (combined `[i, f, g, o]` gate matrix, single `forget_bias=1.0`), `GRUCell` (PyTorch-matched `[r, z, n]` reset-gate equations), multi-layer `RNN`/`LSTM`/`GRU`, `truncate_steps` Truncated BPTT, and `manual_rnn_bptt_reference`.
- **Causal Sequence Pipeline & Forecasting Architectures (`earthcast.regional.temporal`, `earthcast.models.recurrent`, `hybrid_recurrent`)**: Lazy causal sequence slicing `X[t-L+1 : t+1]` (`30.10 MiB` lazy store vs `1.6195 GiB` materialized `168h` `center+summary` avoided), supporting `center_11` (`11ch`), `regional_summary_26` (`26ch` including circular wind `sin`/`cos` means), `center_plus_summary_37` (`37ch`), and `spatial_3x3_pca_16` (`16ch`); `RNNRegressor`/`Classifier`, `LSTMRegressor`/`Classifier`, `GRURegressor`/`Classifier`, `HybridRecurrentRegressor`/`Classifier`, and matched CPU PyTorch wrappers (`TorchRecurrentNet`, `TorchHybridRecurrentMLPNet`).
- **End-to-End CLI (`earthcast-train-recurrent`)**: Supports `--full`, `--quick`, `--synthetic-only`, `--dev-only`, `--eval-only`, `--regenerate-figures-from-reports`, and `--threads`.

~~~bash
.venv/bin/earthcast-train-recurrent --full --threads 6
~~~

### Verified Parity, Lookback Ablations & 2024 Forecasting Results (`real_era5_9x9_and_140f`, Seed 42)

| Component / Model | Scope / Info Access | `dev_2023` Selection | `eval_2024` / Outcome |
|---|---|---|---|
| **BPTT & PyTorch `float64` Parity** | Manual BPTT, FD check, 1L/2L `RNN`/`LSTM`/`GRU`/`HybridGRU_MLP`, 5-step updates, `TruncBPTT` (`L=12, k=4`) | — | Manual BPTT diff `0.0`, FD `5.35e-10`; PyTorch 1L/2L diff `<= 1.60e-14`; 5-step eval diff **`1.11e-16`**; pre-boundary grad `0.0` |
| **Gradient Flow (`L = 6 → 168`)** | Earliest/latest `dL/dx` norm ratio & exploding ReLU RNN diagnostic | — | Ratio decays `0.131 → 1.13e-35` (`rnn_xavier`), `0.221 → 5.85e-19` (`rnn_orth`), `0.0695 → 6.53e-27` (`gru`), `0.305 → 3.44e-08` (`lstm`); ReLU `W_hh` `6.11e+10` |
| **Synthetic Sequence Tasks** | Order sensitivity, delayed retrieval (`4/12/24`), nonlinear AR, periodic wave | — | Order acc: Unordered MLP `0.50` vs **`1.00`** (`RNN`/`LSTM`/`GRU`); Nonlinear AR **`0.1967`** (`LSTM` vs `0.2468` Pers.); Periodic **`0.5072`** (`GRU` vs `0.7180` `MLP`) |
| **Lookback Ablation (`1h → 168h`, GRU)** | Center `11ch` causal windows (`1, 6, 12, 24, 48, 72, 168 h`) | Temp `1.8321 → 1.7366` (`24h`) / `1.7357 °C` (`168h`); Rain `0.8514` AP (`12h`) | Temp **`1.9140 → 1.8375 °C`** (`24h` best vs `1.8576 °C` `168h`); Rain **`0.8202 → 0.8368`** AP (`12h`, `0.8337` at `24h`) |
| **Matched `L=24` Center Baselines (`11ch`)** | `CurrentMLP`, `LinearAR`, `FlatSeqMLP`, `SummaryMLP`, `LightGBM`, `RNN`, `LSTM`, `GRU` | Temp `1.8672 → 1.7138` (`Flat`); Rain `0.8529` (`LSTM`) | Temp **`1.8305 °C`** (`LSTM`) / **`1.8375 °C`** (`GRU`) vs `1.8557 °C` (`FlatSeqMLP`); Rain **`0.8350`** (`RNN`) / **`0.8337`** (`GRU`) vs `0.8196` (`FlatSeqMLP`) |
| **Selected Temp (`reg_gru_L24_residual_target`)** | `L=24` `Center+Summary 37ch` residual target (`15,857` params, `fit=34.19 s`) | `1.6206 °C` RMSE | **`1.6854 °C`** RMSE (`MAE=1.2834 °C`, `R²=0.9627`, `skill=0.3235`; 3-seed `1.6854–1.6996 °C`; beats Task 12 Hybrid CNN `1.7128 °C` & Task 10 ResMLP `1.7595 °C`) |
| **Selected Rain (`cls_gru_L24_center_plus_sum`)** | `L=24` `Center+Summary 37ch` (`15,857` params, `thr=0.575`) | `0.8748` AP | **`0.8629` AP** (`AUC=0.9434`, `F1=0.7568`, `ECE=0.0270 → 0.0127` Platt / `0.0112` Isotonic; beats `ExtraTrees 140F` `0.8365`) |
| **Hybrid (`reg_hybrid_gru24_*` / `cls_hybrid_gru24_19f`)** | `GRU24 (37ch)` + `19F` / `87F` / `140F` tabular (`21,297–29,041` params) | Temp `1.6295` (`19F`) / `1.6413 °C` (`140F`); Rain `0.8793` (`19F`) | Temp **`1.8083 °C`** (`19F`) / **`1.7601 °C`** (`87F`) / **`1.7629 °C`** (`140F`); Rain **`0.8583` AP** (`AUC=0.9414`, `ECE=0.0209`) |
| **Paired Bootstrap (`24h`/`168h` Block CI, `n=300`)** | `Recurrent` vs `FlatSeqMLP`; `Hybrid` vs `TabMLP` (`19F`/`87F`) | — | Rec vs Flat: Temp `ΔRMSE=-0.1702 °C` (`168h [-0.2369, -0.1103]`), Rain `ΔAP=+0.0433` (`[+0.0153, +0.0648]`); Hyb vs Tab: Temp `-0.0616 °C`, Rain `+0.0456` |
| **Serialization & Custom Subset Parity** | Custom `LSTM` & saved PyTorch checkpoints; custom subset (`n=384`, 2 ep) | — | Reload max diff **`0.0`** (custom & PyTorch); custom `384`-sample subset `0.93 s` (`16.1 MiB` RSS delta) vs full PyTorch `34.19 s` |

![Custom vs PyTorch Recurrent Parity](reports/modeling/task13/figures/02_custom_vs_pytorch_recurrent_parity.png)

![Temperature Lookback Horizon Ablation](reports/modeling/task13/figures/12_temperature_lookback_ablation.png)

![2024 Temperature Model Leaderboard](reports/modeling/task13/figures/19_temperature_model_leaderboard.png)

![2024 Precipitation Model Leaderboard](reports/modeling/task13/figures/20_precipitation_model_leaderboard.png)

![Weather Regime Errors](reports/modeling/task13/figures/29_weather_regime_errors.png)

![Paired Bootstrap Uncertainty](reports/modeling/task13/figures/32_paired_metric_uncertainty_bootstrap.png)

See `reports/modeling/task13/summary.md`, `experiment-config.json`, `regional-preflight-report.json`, `temporal-representation-manifest.json`, `sequence-profiling.json`, `bptt-verification.json`, `truncated-bptt-analysis.json`, `gradient-flow-diagnostics.json`, `pytorch-reference-comparison.json`, `synthetic-experiment-results.json`, `benchmark-registry.json`, `frozen-selection-manifest.json`, `lookback-ablation-results.csv`, `architecture-comparison.csv`, `aggregation-comparison.csv`, `regression-leaderboard.csv`, `classification-leaderboard.csv`, `calibration-results.csv`, `seed-stability.csv`, `temporal-explainability.json`, `gate-diagnostics.json`, `diurnal-error-profile.json`, `regime-error-analysis.json`, `summer-rain-analysis.json`, `uncertainty-analysis.json`, `runtime-benchmark.csv`, and `serialization-verification.json` for complete logs.

## Task 14 Attention Mechanisms, Transformer Architecture & Temporal Weather Forecasting

Task 14 completes the Task 13 review hardening fixes (matched `24h 37ch` comparisons, zero-fit `eval_only` isolation, fail-closed SHA-256 & path-contained checkpoint loading, full-NPZ atomic temporal cache integrity, un-substituted empty weather regime handling, `tracemalloc` terminology separation, and persisted Task 13 historical registry entries) and builds self-attention and Transformers from scratch on EarthCast's NumPy reverse-mode autodiff engine (`earthcast.autodiff`, `earthcast.nn`, `earthcast.models`), evaluated on the verified `2015–2024` regional dataset (`holdout_2025_accessed = False`, `37` generated figures).

### Custom Attention Engine, Models & Reproduction Command

- **Differentiable Softmax & Scaled Dot-Product Attention (`earthcast.autodiff.operations`, `earthcast.autodiff.attention`)**: Numerically stable max-subtracted `softmax`, `masked_softmax`, `log_softmax`, boolean mask utilities (`build_causal_mask`, `build_key_padding_mask`, `combine_attention_masks` with explicit `True = allowed, False = excluded` and all-masked-row rejection), and vector-Jacobian `scaled_dot_product_attention` without PyTorch delegation.
- **Multi-Head Attention, Positional Encodings & Transformer Blocks (`earthcast.nn.attention`, `earthcast.nn.transformer`)**: `MultiHeadAttention` (self & cross attention, head split/concatenation), `LearnedAttentionPooling`, `SinusoidalPositionalEncoding` & `LearnedPositionalEncoding` (including forecast-origin-relative `[-L+1..0]` alignment), deterministic cyclic `compute_cyclic_calendar_encoding`, Pre-Norm/Post-Norm `TransformerEncoderLayer`/`TransformerEncoder`, and causal+cross-attention `TransformerDecoderLayer`/`TransformerDecoder`.
- **Forecasting Architectures & Matched PyTorch Counterparts (`earthcast.models.transformer`, `earthcast.models.hybrid_transformer`)**: `TemporalTransformerNet`/`TransformerRegressor`/`TransformerClassifier`, `GRUAttentionNet`/`GRUAttentionRegressor`/`GRUAttentionClassifier`, `HybridTransformerMLPNet`/`HybridTransformerRegressor`/`HybridTransformerClassifier`, `sync_custom_*_to_torch` exact parameter sync helpers, and CLI `earthcast-train-transformer` (`--verify-only`, `--dev-only`, `--eval-only`, `--regenerate-figures-from-reports`, `--quick`, `--full`, `--synthetic-only`, `--resume`, `--threads`).

~~~bash
.venv/bin/earthcast-train-transformer --full --threads 6 --resume
~~~

### Verified Parity, Controlled Ablations & 2024 Forecasting Results (`real_era5_9x9_and_140f`, Seed 42)

| Component / Model | Scope / Info Access | `dev_2023` Selection | `eval_2024` / Outcome |
|---|---|---|---|
| **Softmax & SDPA `float64` Parity** | Shift `+1000`/`-1000`, `masked_softmax`, `log_softmax`, `SDPA+PadMask`, FD check | — | Softmax fwd `2.78e-17`, grad `6.94e-18`, FD `4.44e-11`, masked prob **`0.0`**; SDPA fwd `4.44e-16`, dQ/dK/dV `<= 6.66e-16`, FD `1.77e-10` |
| **Transformer & Hybrid `float64` Parity** | Pre/Post-Norm, Sinusoidal/Learned PE, `AttnPool`, `GRU+Attn`, `4`-step `AdamW`, `Decoder` CrossAttn | — | Fwd/grad max diff **`<= 8.88e-16`** overall (`source_tree_clean = true`, `commit = 3a622f3`) |
| **Synthetic Attention & Complexity** | Order cls, delayed memory (`L=12..168`), quadratic `(B=32,H=4,L,L)` scaling | — | Order cls acc: No-PE `0.5222` vs Sinusoidal **`1.0000`** & Learned **`1.0000`**; Delayed `L=72` **`0.0287`** (`Transformer`) vs `0.6609` (`GRU`); `L=168` step `16.18 ms` (`PyTorch Attn`, `13.78 MiB` theoretical score, `91.08 MiB` custom `tracemalloc`) vs `43.85 ms` (`GRU`) |
| **Matched `L=24` `37ch` Benchmark** | Identical origins/splits/normalization/residual temp & unweighted BCE | Temp: `1.6629` (`Flat`) vs `1.6493` (`GRU(last)`) vs **`1.6337 °C`** (`Trans`); Rain: `0.8711` vs `0.8757` vs **`0.8757` AP** | Temp: `1.7426` (`FlatMLP`) / `1.7317` (`GRU(last)`) / **`1.6872 °C`** (`Trans`); Rain: `0.8391` / `0.8614` / **`0.8652` AP** (`GRU(last+mean)` reaches `1.6935 °C`, `0.8677 AP`) |
| **Selected Temp (`reg_tr_24h_cal41`)** | `L=24` `Center+Summary+CyclicCal (41ch)` residual (`12,193` params, `fit=90.67 s`) | **`1.5921 °C`** RMSE | **`1.6837 °C`** RMSE (`MAE=1.2840 °C`, `R²=0.9628`); observed `reg_tr_24h_postnorm_d2` **`1.6775 °C`**, `reg_hybrid_tr_140f` **`1.6757 °C`**, 2023-selected `HybridTrans+19F` `1.7006 °C` (`dev=1.5980 °C`) |
| **Selected Rain (`cls_tr_24h_cal41`)** | `L=24` `41ch` (`12,193` params, `thr=0.425`) + 2023-fitted calibration | **`0.8805`** AP | **`0.8711` AP** (`AUC=0.9421`, `F1=0.7722`, `ECE=0.0137 → 0.0123` Platt / `0.0113` Isotonic; beats T12 `Flat+140F` `0.8689` & T13 `GRU` `0.8629`) |
| **Lookback & Attention Ablations (`37ch`)** | Horizons `6h–168h`; PE (`None`/`Sin`/`Learn`); Heads (`1,2,4,8`); `Causal` vs Bidirectional | Temp `48h–168h` dev drops to `1.6006 °C`; Rain peaks `6h–24h` (`0.8804` `6h`) | Temp best matched `24h` (`1.6872 °C`) & `48h` (`1.6891 °C`), `168h` `1.6952 °C`; No-PE `1.7889 °C` vs Sinusoidal `1.6872 °C`; `Causal` `1.7109 °C` / `0.8665 AP` |
| **GRU+Attention & Seed Stability** | `GRU(last)`/`(mean)`/`(last+mean)` vs `GRU+AttnPool`; Seeds `42, 123, 777` | `GRU+AttnPool` dev `1.8072 °C` / `0.8099 AP` | `GRU+AttnPool` `1.8653 °C` / `0.7841 AP` vs `GRU(last+mean)` `1.6935 °C` / `0.8677 AP`; 3-seed `Trans(S) 24h` `1.6810–1.6961 °C` / `0.8590–0.8652 AP` |
| **Summer Rain Policy & `168h` Bootstrap** | `2023`-derived `dev_jja_aware` (`thr=0.25`) vs Global (`0.425`); `300`-rep block CI | `dev_low_fpr_2pct` (`thr=0.68`) & JJA threshold fit strictly on `2023` | JJA recall `13.08% → 24.30%` (`FPR 0.24% → 0.71%`); Temp CI: `Trans - FlatMLP = -0.0553 °C` (`[-0.0935, -0.0223]`), `Trans - GRU(last) = -0.0445 °C` (`[-0.0788, -0.0089]`); Rain `Trans - GRU(last) = +0.0037 AP` (`[-0.0082, +0.0226]`) |
| **Serialization & Custom Subset Parity** | Zero-fit `eval_only` over `47` frozen PyTorch ckpts; custom NP subset (`n=512`, `4` ep) | — | Zero-fit `eval_only` & `37`-fig regen verified; custom `n=512` `0.96 s` (`23.04 MiB` `tracemalloc`, `2.9959 °C` subset eval) |

![PyTorch Reference Agreement](reports/modeling/task14/figures/09_pytorch_reference_agreement.png)

![Attention Complexity Scaling](reports/modeling/task14/figures/14_attention_complexity_scaling.png)

![Matched 24h 37ch Architecture Comparison](reports/modeling/task14/figures/19_matched_architecture_comparison.png)

![2024 Temperature Model Leaderboard](reports/modeling/task14/figures/22_temperature_model_leaderboard.png)

![Attention vs Gradient Sensitivity Profile](reports/modeling/task14/figures/29_attention_vs_gradient_sensitivity.png)

![Summer & R2 Operating-Point Rain Detection](reports/modeling/task14/figures/34_summer_rain_detection.png)

![Paired Block Bootstrap Uncertainty](reports/modeling/task14/figures/36_paired_metric_uncertainty.png)

See `reports/modeling/task14/experiment-config.json`, `task13-review-corrections.json`, `historical-benchmark-registry.json`, `softmax-verification.json`, `attention-verification.json`, `attention-mask-verification.json`, `transformer-verification.json`, `pytorch-reference-comparison.json`, `synthetic-experiment-results.json`, `gradient-flow-analysis.json`, `memory-benchmark.json`, `temporal-representation-summary.json`, `hyperparameter-search-results.csv`, `training-history.csv`, `lookback-ablation-results.csv`, `matched-architecture-comparison.csv`, `frozen-selection-manifest.json`, `development-provenance.json`, `frozen-evaluation-provenance.json`, `temperature-model-comparison.csv`, `precipitation-model-comparison.csv`, `calibration-summary.json`, `attention-diagnostics.json`, `temporal-explainability.json`, `recurrent-attention-results.csv`, `transformer-hybrid-results.csv`, `weather-regime-errors.csv`, `summer-rain-analysis.csv`, `operating-point-analysis.csv`, `seed-stability-results.csv`, `paired-bootstrap-comparisons.csv`, `runtime-and-memory-benchmarks.csv`, `pytorch-custom-transformer-comparison.csv`, `serialization-verification.json`, and `figure-payload.json` for complete logs.

## Task 15 Spatiotemporal Deep Learning, Spatial-Temporal Fusion & Candidate Inventory

Task 15 completes Task 14 review hardening (runtime provenance separation + `runtime-provenance-audit.json` nulling invalid `0.0 s` PyTorch records, fail-closed `completed-run-index.json` resume identity verification, frozen `2023` operating points, zero-fit `--eval-only` preprocessing restoration, manifest/calibrator SHA-256 verification, timestamp-aware `24h`/`168h` block bootstrap, `null` empty-stratum handling, Task 14 registry integration, and separate raw vs Platt/Isotonic ranking metrics) and implements end-to-end spatiotemporal architectures from scratch on EarthCast's NumPy autodiff engine (`earthcast.autodiff`, `earthcast.nn`, `earthcast.models`), evaluated on the verified `2015–2024` regional dataset (`holdout_2025_accessed = False`, `38` generated figures).

### Spatiotemporal Engine, Architectures & Reproduction Command

- **Differentiable 3D Convolution & ConvLSTM (`earthcast.autodiff.convolution3d`, `earthcast.nn.convolution3d`, `earthcast.nn.convlstm`)**: Vectorized `conv3d`/`global_avg_pool3d` (`(B, C, T, H, W)`), `Conv3d`, `Small3DCNN`, and spatial-state `ConvLSTMCell`/`ConvLSTM` (with `torch.nn.Conv2d`/`Conv3d` reference implementations and `TorchConvLSTM` truncated BPTT support).
- **Shared Spatial-Temporal Encoders & Fusion (`earthcast.nn.spatiotemporal`, `earthcast.models.spatiotemporal`, `earthcast.models.spatiotemporal_fusion`)**: `SharedSpatialEncoder` (time-distributed `Conv2d` + `GroupNorm` + `GELU` + center/global pooling), `SpatiotemporalCNNGRU`/`CNNLSTM`/`CNNTransformer`, `ConvLSTMForecastNet`, `FactorizedSpatiotemporalAttentionNet` (spatial self-attention followed by temporal Transformer), `HybridSpatiotemporalMLPNet` (`19F`/`140F` tabular fusion), `MultiTaskSpatiotemporalNet` (`1:1`, `1:0.5`, `0.5:1` loss weights + shared gradient cosine diagnostics), and constrained `2023` simplex ensemble helpers (`fit_frozen_regression_ensemble`, `fit_frozen_classification_ensemble`).
- **Lazy `(B, T, C, H, W)` Hourly Cache & CLI (`earthcast.regional.spatiotemporal`, `earthcast.spatiotemporal_experiments`)**: Cryptographically verified single hourly cache (`weather_std.npy`, `297.99 MiB` vs `3.545 GiB` materialized `12h` train windows) delivering `33,473.5 samples/s` (`37.06 MiB` `tracemalloc` peak) with `earthcast-train-spatiotemporal` (`--verify-only`, `--dev-only`, `--eval-only`, `--regenerate-figures-from-reports`, `--quick`, `--full`, `--synthetic-only`, `--resume`, `--threads`).

~~~bash
.venv/bin/earthcast-train-spatiotemporal --full --threads 6 --resume
~~~

### Verified Parity, Ablations & 2024 Forecasting Results (`real_era5_9x9_and_140f`, Seed 42)

| Component / Model | Scope / Info Access | `dev_2023` Selection | `eval_2024` / Outcome |
|---|---|---|---|
| **Spatiotemporal `float64` Parity** | `Conv3D`, `ConvLSTM`, `SharedSpatial`, `Small3DCNN`, `CNN-GRU/LSTM/Trans`, `Factorized`, `Hybrid`, `MultiTask` | — | Overall max diff **`4.774e-15`** (`<= 1e-11` passed; `source_tree_clean = true`, `commit = d852d63`) |
| **Synthetic & Complexity Scaling** | Direction-sensitive multiset symmetry (`T=6, 5x5`), dense vs factorized score memory (`B=32, H=4, 9x9`) | — | Direction acc: Snapshot `0.4857`, MeanPool `0.5786` vs `CNN-GRU/LSTM/ConvLSTM` **`1.0000`**; `T=24` dense **`1845.3 MiB`** vs factorized **`77.2 MiB`** |
| **Matched `12h × 9×9 × 11ch` Temp** | Identical origins/splits/norm/legacy residual target (`16,929`–`686,657` params) | `CNN-LSTM` `1.6834`, `CNN+Pool` `1.6877`, `CNN-GRU` `1.6950`, `FlatSTMLP` `1.6953`, `CNN-Trans` `1.7015 °C` | `FlatSTMLP` **`1.7097 °C`** (`686.7k`), `CNN-GRU` **`1.7325 °C`** (`16.9k`), `CNN-LSTM` `1.7340 °C`, `CNN+Pool` `1.7567 °C`, `CNN-Trans` `1.7836 °C` |
| **Matched `12h × 9×9 × 11ch` Rain** | Identical origins/splits/norm/unweighted BCE (`threshold_2023` frozen on `2023`) | `FlatSTMLP` **`0.8805`** (`thr=0.55`), `CNN-Trans` `0.8772`, `CNN-GRU` `0.8716`, `CNN+Pool` `0.8709`, `CNN-LSTM` `0.8657` AP | `CNN-LSTM` **`0.8675`** (`F1=0.7734`, `ECE=0.0137`), `CNN-Trans` **`0.8672`**, `CNN+Pool` `0.8658`, `FlatSTMLP` `0.8602`, `CNN-GRU` `0.8588` AP |
| **Ablations, ConvLSTM & Conv3D** | Crops `3x3..9x9`, `6h..48h`, `+Static14`, `+Cal`, pooling, direct target, `FactorizedAttn` | `+Cal` **`1.6504 °C`**; `24h` `1.6782 °C`/`0.8738 AP`; `Factorized` `1.6848 °C`/`0.8775 AP` | `+Static14` `1.7247 °C`, `Factorized` `1.7506 °C`/`0.8539 AP`, `+Cal` `1.7857 °C` (2023 shift), `Direct` `1.7990 °C`, `ConvLSTM` `1.8062 °C`, `3DCNN` `1.8558 °C`/`0.8374 AP` |
| **Hybrid ST + Tabular (`140F`)** | `CNN-GRU` / `CNN-Trans` spatiotemporal + `19F`/`140F` historical branch | Temp `HybridCNNGRU+140F` **`1.6553 °C`**, `HybridCNNTrans+140F` `1.6645 °C`; Rain `0.8733` AP | Observed `HybridCNNTrans+140F` **`1.6872 °C`** (`MAE=1.2795 °C`, `R²=0.9626`); `HybridCNNGRU+19F` `0.8642` AP (`F1=0.7756`); `HybridCNNGRU+140F` `1.7426 °C` / `0.8534` AP |
| **Multi-Task & Frozen Ensembles** | Shared `CNN-GRU` (`1:1`, `1:0.5`, `0.5:1`); `2023`-simplex blend (`4` diverse ST+Hybrid members) | MT `1:1` `1.7273 °C` (`cos=+0.147`); Ensemble **`1.6161 °C`** / **`0.8886` AP** | MT `1:1` `1.7891 °C` / `0.8464 AP`; **`ens_st_simplex_2023`** **`1.6893 °C`** (`-0.0964 °C` vs dev single, `168h` CI `[-0.1399, -0.0474]`) & **`0.8713` AP** (`Eq-Prob=0.8715`, `AUC=0.9441`, `LogLoss=0.2171`, **`ECE=0.0137`**) |
| **Summer Rain, Seeds & Custom NP** | `JJA` (`107/2208`), `R2`, `3`-seed stability (`42, 123, 777`), custom `n=320` subset | `dev_jja_aware` `thr=0.225`, `dev_low_fpr_2pct` `thr=0.78` on `2023` | `Hybrid+140F` raises `JJA` AP **`0.4426`** (`Rec=20.56%`, `FPR=0.24%`); seeds `1.7269–1.7836 °C` / `0.8588–0.8705 AP`; custom `n=320` `5.67 s` (`1.9084 °C` subset eval) |

![Spatiotemporal Architecture Diagram](reports/modeling/task15/figures/01_spatiotemporal_architecture_diagram.png)

![Matched 12h 9x9 Temperature Comparison](reports/modeling/task15/figures/11_matched_spatiotemporal_temperature_rmse.png)

![Frozen Ensemble Weights & Gains](reports/modeling/task15/figures/28_frozen_ensemble_weights_and_gains.png)

![Unified Temperature Leaderboard](reports/modeling/task15/figures/29_unified_temperature_leaderboard_task03_to_15.png)

![Unified Precipitation Leaderboard](reports/modeling/task15/figures/30_unified_precipitation_leaderboard_task05_to_15.png)

![Weather Regime & JJA Operating Points](reports/modeling/task15/figures/34_weather_regime_and_jja_operating_points.png)

![Spatiotemporal Occlusion & Channel Saliency](reports/modeling/task15/figures/36_spatiotemporal_occlusion_and_channel_saliency.png)

![Paired Temporal Block Bootstrap](reports/modeling/task15/figures/37_paired_block_bootstrap_24h_168h.png)

See `reports/modeling/task15/summary.md`, `experiment-config.json`, `development-provenance.json`, `evaluation-provenance.json`, `spatiotemporal-loader-benchmark.json`, `pytorch-parity-verification.json`, `memory-and-complexity-benchmark.json`, `synthetic-spatiotemporal-results.json`, `historical-benchmark-registry.json`, `hyperparameter-search-results.csv`, `training-history.csv`, `frozen-selection-manifest.json`, `temperature-model-comparison.csv`, `precipitation-model-comparison.csv`, `ensemble-summary.json`, `calibration-summary.json`, `weather-regime-errors.csv`, `summer-rain-analysis.csv`, `operating-point-analysis.csv`, `precipitation-intensity-diagnostics.csv`, `spatiotemporal-explainability.json`, `seed-stability-results.csv`, `paired-bootstrap-comparisons.csv`, `runtime-and-memory-benchmarks.csv`, `pytorch-custom-spatiotemporal-comparison.csv`, `task16-candidate-inventory.json`, and `figure-payload.json` for complete logs.

### Task 16 — Unified Model Benchmark, Independent 2025 Holdout & Production Selection

Task 16 executes EarthCast's two-stage final benchmark and independent `2025` holdout evaluation via `earthcast-final-benchmark` (`src/earthcast/benchmark/`), strictly preserving Task 01–15 holdout guards (`regional/config.py`, `preparation.py`, `regional/storage.py`) while enforcing a dedicated SHA-256-anchored authorization boundary (`frozen-holdout-manifest.json` + `.sha256` committed before `2025` access):

- **Stage A (Pre-Holdout Audit, 2023/2024 Reproduction & Frozen Selection)**:
  - Audited `48` candidates across Tasks 03–15 (including `4` explicitly keyed Task 15 ensembles: `reg_st_equal_weight_ensemble`, `reg_st_simplex_ensemble`, `cls_st_equal_probability_ensemble`, `cls_st_equal_logit_ensemble`, `cls_st_simplex_ensemble`); all `48 / 48` reproduced `2023` and `2024` predictions within `REPRODUCED_EXACT_TOL` (`1e-4`).
  - Predeclared equal-year `2023/2024` mean selection froze **`reg_t12_flat_140f_mlp`** (`2023` RMSE `1.5826 °C`, `2024` RMSE `1.6740 °C`) as **Primary Temperature Model** and **`cls_st_equal_probability_ensemble`** (`2023` AP `0.8886`, `2024` AP `0.8715`, frozen `thr = 0.4`) as **Primary Precipitation Model**, alongside bounded challenger sets (`reg_t14_transformer_cal41`, `reg_st_simplex_ensemble`, `reg_t15_hybrid_cnntrans_140f`, `reg_t07_catboost_140f`; `cls_t12_flat_140f_mlp`, `cls_t14_transformer_cal41`, `cls_t15_cnntrans`, `cls_t07_lightgbm_140f`).
- **Stage B (Authorized 2025 Regional Acquisition, Causal Prep, Zero-Fit Inference & Scoring)**:
  - Acquired `2025-01-01 00:00 UTC` through `2025-12-31 23:00 UTC` Open-Meteo ERA5 `9×9` (`8,760` hours, `(8760, 11, 9, 9)`) into separate `data/regional/holdout/era5_9x9_2025.zarr` (preserving the `2015–2024` store `a637b786...`), verified against canonical DEM-adjusted legacy `2025` targets across **`8,736` common forecast origins** (`1,794` positive rain origins, `20.54%` prevalence).
  - **2025 Holdout Temperature (`reg_t12_flat_140f_mlp`, unchanged primary)**: **`1.6236 °C` RMSE**, `1.2511 °C` MAE, `R² = 0.9652`, `MBE = -0.0178 °C`, `18.77%` Persistence skill (`-0.3751 °C` vs Persistence `1.9987 °C`; `168h` block-bootstrap 95% CI `[-0.4428, -0.2734]`), and `-0.1370 °C` vs CatBoost `1.7607 °C` (`168h` CI `[-0.1826, -0.0826]`). Preselected challenger `reg_t14_transformer_cal41` achieved the lowest observed `2025` RMSE (`1.6116 °C`), while `reg_t12_flat_140f_mlp` remained the frozen primary model (`primary_selection_unchanged: true`).
  - **2025 Holdout Precipitation (`cls_st_equal_probability_ensemble`, unchanged primary)**: **`0.9104` AP**, `0.9682` ROC-AUC, `0.8173` F1 (`Precision = 0.8798`, `Recall = 0.7631`, `Specificity = 0.9731`, `MCC = 0.7772`), `Brier = 0.0552`, `ECE = 0.0284`, outperforming RainPersistence (`0.5590` AP) by `+0.3514` (`168h` CI `[+0.2562, +0.4324]`) and LightGBM (`0.8660` AP) by `+0.0444` (`168h` CI `[+0.0223, +0.0686]`). Observed-best `2025` classifier was `cls_st_equal_logit_ensemble` (`0.9116` AP). In `JJA 2025` (`2,208` origins), `0` positive `>= 1.0 mm` events occurred (`AP` and `Recall` reported `null` with `unavailable_reason = no_positive_samples`; `FPR = 0.0018`, `4 FP / 2,208 TN`), while `R2` regime (`41` positive origins) achieved `0.4479` AP (`0.5698` for LightGBM).
- **Portable Production Bundles**: Exported SHA-256-verified standalone bundles under `artifacts/production/{temperature, precipitation}/` (`bundle-manifest.json`, `checksums.json`, `input-schema.json`, `output-schema.json`, `model/`, `preprocessing/`), ready for **Task 17** serving integration.

![Final 2025 Temperature Leaderboard](reports/modeling/task16/figures/08_final_temperature_leaderboard.png)

![Final 2025 Precipitation Leaderboard](reports/modeling/task16/figures/09_final_precipitation_leaderboard.png)

![2023-2025 Generalization](reports/modeling/task16/figures/12_generalization_across_years.png)

![2025 Paired Block Bootstrap](reports/modeling/task16/figures/27_paired_bootstrap_uncertainty.png)

![2025 Accuracy-Latency Pareto](reports/modeling/task16/figures/30_accuracy_efficiency_pareto.png)

See `reports/modeling/task16/summary.md`, `final-holdout-protocol.json`, `executable-candidate-registry.json`, `model-reproduction-results.csv`, `benchmark-2023.csv`, `benchmark-2024.csv`, `primary-model-selection.json`, `frozen-holdout-manifest.json`, `holdout-execution-ledger.json`, `final-regression-leaderboard.csv`, `final-classification-leaderboard.csv`, `paired-bootstrap-comparisons.csv`, `summer-rain-analysis.csv`, `generalization-analysis.json`, `distribution-shift-analysis.json`, `inference-benchmark.csv`, `production-model-decision.json`, `production-bundle-manifest.json`, and `scientific-limitations.md` for complete logs.

### Task 17 — Production ML, Model Serving, REST API & Docker Deployment

Task 17 completes EarthCast's transition from retrospective research to a reproducible, containerized inference service (`earthcast-v1.0.0`, `src/earthcast/serving/`, `src/earthcast/api/`) after auditing Task 16 holdout integrity (`reports/modeling/task16/audit/`):

- **Task 16 Integrity Audit**: Enforced fail-closed Git anchor verification in `freeze.py`, removed `reconstruct_missing=True` from `predict_holdout_2025`, verified zero-positive `JJA 2025` (`0 / 2,208` origins, max `0.4 mm` < `1.0 mm`), documented manifest provenance (`e0382c45` -> `0a62249e` strictly pre-holdout at `b67a2f0`) and `SequenceFeatureScaler`/`TrainHourlySpatialPCA` deviation (neither primary model consumes them), corrected reproduction taxonomy (`35` `PARTIALLY_REPRODUCED`, `8` `HISTORICAL_REFERENCE_UNAVAILABLE`, `5` `RECONSTRUCTED_REFERENCE`), and separated `rmse_relative_reduction` (`0.1877`) from `mse_skill` (`0.3401`).
- **Self-Contained Portable Bundles**: Exported `artifacts/production/temperature/` (`10` files, `reg_t12_flat_140f_mlp`) and `artifacts/production/precipitation/` (`20` files, `cls_st_equal_probability_ensemble` with `0.25` equal weights and `0.4` frozen threshold) with SHA-256 `checksums.json`, path-traversal protection, and `weights_only=True` loading.
- **Causal Inference & REST API**: `ForecastService` + FastAPI (`earthcast-serve`) enforce `169h` causal history (`t-168..t`), Antalya `9×9` region bounds, `/health/live`, `/health/ready`, `/api/v1/forecast`, `/api/v1/forecast/batch`, `/api/v1/replay/forecast` (strictly `2023–2024`, rejecting `2025+`), `/api/v1/models`, `/api/v1/models/performance`, `/api/v1/metadata`, `/metrics`, and `/docs`. Research-vs-serving parity across `2024` origins passed (`max_abs_temp_diff = 1.01e-06 °C`, `max_abs_prob_diff = 2.30e-08`).
- **Measured Performance & CPU Docker**: Cold init `600.1 ms` (`RSS 454.5 MiB`), median single-origin `feature_preparation = 37.46 ms`, `temperature_inference = 0.52 ms`, `precipitation_inference = 6.93 ms` (`ensemble_aggregation = 0.04 ms`), `complete_service_inference = 45.72 ms`, `http_request_to_response = 67.63 ms`, batch-64 throughput `294.2 origins/s`. Non-root CPU Docker image (`earthcast-api:v1.0.0`, `2,208.66 MiB`) verified live with `0.0` native-vs-container prediction difference and clean restart recovery.

![Inference Latency Breakdown](reports/production/task17/figures/04_inference_latency_breakdown.png)

![Batch Throughput](reports/production/task17/figures/06_batch_throughput.png)

```bash
# Run locally or via Docker Compose (see docs/deployment.md & docs/api-contract.md)
docker compose build
docker compose up -d
curl -sS http://127.0.0.1:8000/health/ready
```

## Scientific Limitations

- **Retrospective Reanalysis**: ERA5 is a consistent historical reanalysis, not a real-time operational weather feed.
- **Static Land-Sea Mask Availability & Regional Native Elevation**: Copernicus CDS direct download requires user account credentials and interactive license acceptance, so fractional CDS `land_sea_mask` is explicitly marked unavailable rather than fabricated (only verified `(latitude, longitude, elevation_m)` are stored, and cells with `elevation <= 0.5 m` are reported as `near-zero-elevation` rather than assumed ocean). Open-Meteo Historical Archive's prior `2015–2019` daily-quota pause was resolved via clean resumable acquisition (`20/20` partitions, `87,672` hours complete), while native ERA5 center elevation (`248 m`, `elevation=nan`) creates the expected lapse-rate offset (`-1.25 °C`, `-22.67 hPa`) relative to Task 01's `53 m` DEM-adjusted single-cell series.
- **Linearity, Independence & Multicollinearity**: Linear models (`OLS`, `Ridge`, `Lasso`, `LogisticRegression`, `LinearSVM`) cannot capture complex nonlinear dynamics (e.g., `94.61%` all-year `R2` `LogReg 140F` FNR across `204 / 3,053` positive forecast origins; reduced to `88.24%` by `2023`-tuned `LightGBM`); `GaussianNaiveBayes` suffers probability overconfidence (`ECE = 0.2110` uncalibrated on Group D) due to conditional independence assumptions across 140 collinear features.
- **Regularization Trade-offs, Temporal Horizon Limits, Spatiotemporal Shift & Multi-Task Interference**: Task 10 regularization (`Dropout`, `LayerNorm`, `BatchNorm1d`, `AdamW`, `ResidualBlock`, `WarmupCosine`) cuts classification generalization gaps nearly in half (`0.1268 -> 0.0673`) and stabilizes multi-seed temperature variance (`0.0386 -> 0.0135 °C`). In Task 12–15, matching `24h 37ch` inputs & residual targets isolates sequence-architecture gains (`Trans(S)` `1.6872 °C` vs `GRU(last)` `1.7317 °C` vs `FlatSeqMLP` `1.7426 °C`), while extending attention lookback to `168h` increases `O(L²)` compute without improving `2024` generalization, pure attention pooling degrades `GRU+AttnPool`, and single-year `2023` selection exhibits inter-annual shift on `+Cal` temperature (`1.6504 -> 1.7857 °C`). Meanwhile, multi-task `CNN-GRU` achieves positive gradient cosine similarity (`+0.147`..`+0.250`) yet lags specialized single-task models (`1.7891 °C` vs `1.7325 °C`; `0.8464 AP` vs `0.8588 AP`), and `JJA` summer convective rain (`107 / 2,208` positive origins) remains recall-limited globally (`HybridCNNGRU+140F` reaches `0.4426` JJA AP and `20.56%` recall at `0.24%` FPR).
- **Weak Cluster Separation & Subset Bounds**: Clustering quality metrics (`Silhouette <= 0.2452` across full `U4` `KMeans`; `0.1300` for selected `K=4`) show weak separation, consistent with a continuous feature distribution rather than discrete weather classes. `KNNClassifier`, `RBF SVM`, `DBSCAN`, `AgglomerativeClustering`, custom Python-loop tree ensembles, Task 12's custom NumPy `SpatialCNN` (`n=1,024`), Task 13's custom NumPy `LSTM` (`n=384`), Task 14's custom NumPy `TransformerRegressor` (`n=512`), and Task 15's custom NumPy `SpatiotemporalCNNGRURegressor` (`n=320`, `5.67 s`, `1.9084 °C` subset eval) used deterministic bounded subsets due to pure-NumPy CPU scaling; full `69,936`-origin CNN, recurrent, Transformer, and spatiotemporal campaigns ran on CPU PyTorch `float32`.
- **Post-Hoc Explainability & Unaccessed 2025 Holdout**: Gradient saliency, annular spatial occlusion, and lag-band occlusion quantify model sensitivity rather than atmospheric causality. Neither operational real-time feed latency constraints (Task 17) nor `2025` holdout generalization (`holdout_2025_accessed = False`, reserved for Task 16) are evaluated here.

## EDA and Feature Artifacts

- Training-only EDA reports and figures are in `reports/eda/` (single-cell) and `reports/data/task11/` (regional).
- Feature definitions, units, availability, and lookback are recorded in `reports/features/feature-manifest.json`.
- Split counts, bounds, source metadata, and exclusions are recorded in `reports/data/split-manifest.json` and `reports/modeling/task05/classification-split-manifest.json`.
- Preparation validation is in `reports/data/quality-report.json` and `reports/data/task11/regional-quality-report.json`.

## Tests

The test suite covers data acquisition, source validation, leakage-safe temporal features, chronological partitions, pre-read holdout guards, evaluation metrics, train-only standardization, regression/classification baselines, analytical OLS, reusable optimizers (with transactional rollback and `AdamW`), finite-difference gradient checks, iterative/Ridge/Lasso regression, `LogisticRegression`, `KNNClassifier`, `GaussianNaiveBayes`, `LinearSVM`, `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `NumPyPCA`, custom CART `DecisionTreeRegressor`/`DecisionTreeClassifier`, `BaggingRegressor`/`BaggingClassifier`, `RandomForestRegressor`/`RandomForestClassifier`, `BinaryAdaBoostClassifier`, `GradientBoostingRegressor`/`GradientBoostingClassifier`, reverse-mode `Tensor` autodiff (including `conv2d`, `conv3d`, `global_avg_pool3d`, pooling, `concatenate`, sequence `stack`/`unbind`/`split`/`swapaxes`/`bmm`, `softmax`/`masked_softmax`/`log_softmax`, `scaled_dot_product_attention`, boolean causal/key-padding masks, stale-graph, accumulation-overflow, and duplicate-parameter guards), `earthcast.nn` (layers, `SharedSpatialEncoder`, recurrent cells, `ConvLSTM`/`ConvLSTMCell`, `Conv3d`, `Small3DCNN`, `TruncBPTT`, `MultiHeadAttention`, `LearnedAttentionPooling`, positional encodings, cyclic calendar features, `TransformerEncoder`/`TransformerDecoder`, normalizers, residual blocks, LR schedulers, `Trainer`, inference & resumable checkpoints), `MLP`, `SpatialCNN`, `RNN`/`LSTM`/`GRU`, `Transformer`, `SpatiotemporalCNNGRU`/`CNNLSTM`/`CNNTransformer`, `ConvLSTMForecast`, `FactorizedSpatiotemporalAttention`, `HybridSpatiotemporalMLP`, `MultiTaskSpatiotemporal`, frozen `2023` simplex ensembles, `float64` PyTorch/FD/`AdamW` parity (`<= 8.88e-16` Task 14; `<= 4.77e-15` Task 15), clustering/ensemble metrics parity, calibration/serialization parity, `dev_2023` selection invariance against `2024` labels (Tasks 10, 12, 13, 14, and 15), strict zero-fit `--eval-only` mocking enforcement, corrupted SHA-256 weight/metadata/manifest/preprocessing/calibrator/path-escape & `completed-run-index.json` resume verification, empty weather-regime handling, full-NPZ atomic temporal and `(B, T, C, H, W)` hourly grid cache integrity, regional odd-grid geometry, ERA5 unit conversions, resumable downloads, Zarr `v2` coordinate fingerprinting, canonical benchmark target alignment, readiness/preflight checks, and end-to-end reproducibility. Run it with `pytest`.
