# EarthCast

EarthCast is a Python research project for meteorological data engineering and weather forecasting. The repository prepares retrospective ERA5 inputs and evaluates classical baseline forecasters and analytical linear regression on chronological train/validation splits.

## Forecasting problem

Given weather information available at or before a UTC forecast origin t, predict 2 m air temperature exactly 24 hours later. The target column is `target_temperature_24h`. Both the forecast origin and target timestamp are preserved. The horizon is configurable for later experiments.

## Current status

- **Completed (Task 01 & Task 02)**: Open-Meteo ERA5 hourly acquisition, source quality checks, training-period EDA, leakage-safe temporal feature engineering (140 features), and chronological dataset preparation (`train` 2015–2022, `validation` 2023–2024, `test` 2025).
- **Completed (Task 03)**: Persistence and Historical Climatology baselines, train-only NumPy `Standardizer`, analytical NumPy OLS `LinearRegression` (`numpy.linalg.lstsq`), custom NumPy evaluation metrics, scikit-learn reference verification, feature-group and conditioning experiments, and validation error analysis.
- **Completed (Task 04)**: Reusable NumPy optimization engine (`GradientDescent`, `Momentum`, `RMSProp`, `Adam`), central finite-difference gradient verification, `IterativeLinearRegression`, analytical SVD & iterative `RidgeRegression`, coordinate-descent `LassoRegression`, convergence/LR/batch/standardization/regularization experiments, and pre-read holdout guard hardening.
- **Holdout Test Policy**: The 2025 test split (`data/prepared/test_24h.parquet`) remains strictly untouched and is blocked prior to file reads.
- **Next (Task 05)**: Nonlinear models (for example, multilayer perceptrons / neural architectures) reusing the optimization engine on the same chronological splits.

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
python -m pip install -e ".[dev]"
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
~~~

Use `--quick` with `earthcast-train-optimization` for a fast CPU smoke run.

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

## Scientific Limitations

- **Retrospective Reanalysis**: ERA5 is a consistent historical reanalysis, not a real-time operational weather feed.
- **Linearity & Multicollinearity**: Linear models (OLS, Ridge, Lasso) cannot capture nonlinear atmospheric dynamics. In `E_full_features` (140 features), numerical rank is `132` due to exact linear combinations, and Lasso-selected features reflect predictive correlation rather than causal meteorology.
- **Climate Drift & Validation Selection**: 2023–2024 validation temperatures were warmer on average than 2015–2022, yielding negative MBE across linear models. Repeated validation comparisons on 2023–2024 do not constitute an independent final generalization test.

## EDA and Feature Artifacts

- Training-only EDA reports and figures are in `reports/eda/`.
- Feature definitions, units, availability, and lookback are recorded in `reports/features/feature-manifest.json`.
- Split counts, bounds, source metadata, and exclusions are recorded in `reports/data/split-manifest.json`.
- Preparation validation is in `reports/data/quality-report.json`.

## Tests

The test suite covers data acquisition, source validation, leakage-safe temporal features, chronological partitions, pre-read holdout guards, evaluation metrics, train-only standardization, baseline forecasters, analytical OLS, reusable optimizers, finite-difference gradient checks, iterative/Ridge/Lasso regression, and end-to-end reproducibility. Run it with `pytest`.
