# EarthCast Task 03 — Baseline Forecasting and Linear Regression Report

## Experimental Protocol and Scope

- **Task**: Predict 2 m air temperature (`target_temperature_24h`) 24 hours ahead from ERA5 reanalysis inputs available at UTC forecast origin `t`.
- **Retrospective Assumption**: ERA5 is a gridded historical reanalysis (37.0° N, 30.75° E, 53 m elevation) rather than an operational real-time NWP forecast feed. Validation results measure retrospective predictability under ERA5 physics and must not be interpreted as operational forecasting performance.
- **Training Split**: `2015-01-08T00:00:00+00:00` to `2022-12-31T23:00:00+00:00` (69,936 samples).
- **Validation Split**: `2023-01-01T00:00:00+00:00` to `2024-12-31T23:00:00+00:00` (17,520 samples).
- **Holdout Test Split (2025)**: Strictly untouched and never loaded, inspected, predicted on, or evaluated.
- **Leakage Controls**: All standardizers, climatology tables, and regression weights were fitted exclusively on training observations using the 140-feature manifest allowlist.

## Validation Leaderboard

| Model | Impl | Group | Features | Train RMSE (°C) | Val RMSE (°C) | Val MAE (°C) | Val R² | Val MBE (°C) | Skill vs Pers | Skill vs Clim | Rank |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence | Baseline | `none` | 1 | 2.0994 | 2.0240 | 1.5329 | 0.9439 | +0.0000 | +0.0000 | +0.5823 | — |
| Climatology | Baseline | `calendar_month_hour` | 2 | 2.8758 | 3.1318 | 2.4467 | 0.8658 | -0.9167 | -1.3942 | +0.0000 | — |
| LinearRegression | NumPy | `A_temperature_only` | 1 | 2.0827 | 2.0100 | 1.5287 | 0.9447 | -0.0245 | +0.0138 | +0.5881 | 1 |
| LinearRegression | scikit-learn | `A_temperature_only` | 1 | 2.0827 | 2.0100 | 1.5287 | 0.9447 | -0.0245 | +0.0138 | +0.5881 | 1 |
| LinearRegression | NumPy | `B_current_conditions` | 11 | 2.0129 | 1.9615 | 1.4895 | 0.9474 | -0.0148 | +0.0608 | +0.6077 | 11 |
| LinearRegression | scikit-learn | `B_current_conditions` | 11 | 2.0129 | 1.9615 | 1.4895 | 0.9474 | -0.0148 | +0.0608 | +0.6077 | 11 |
| LinearRegression | NumPy | `C_current_and_calendar` | 19 | 1.8735 | 1.8549 | 1.4152 | 0.9529 | -0.2082 | +0.1601 | +0.6492 | 19 |
| LinearRegression | scikit-learn | `C_current_and_calendar` | 19 | 1.8735 | 1.8549 | 1.4152 | 0.9529 | -0.2082 | +0.1601 | +0.6492 | 19 |
| LinearRegression | NumPy | `D_lags_temperature_history` | 27 | 1.8524 | 1.8047 | 1.3703 | 0.9554 | -0.1240 | +0.2049 | +0.6679 | 27 |
| LinearRegression | scikit-learn | `D_lags_temperature_history` | 27 | 1.8524 | 1.8047 | 1.3703 | 0.9554 | -0.1240 | +0.2049 | +0.6679 | 27 |
| LinearRegression | NumPy | `D_historical_temperature` | 35 | 1.8475 | 1.7987 | 1.3660 | 0.9557 | -0.1267 | +0.2103 | +0.6701 | 35 |
| LinearRegression | scikit-learn | `D_historical_temperature` | 35 | 1.8475 | 1.7987 | 1.3660 | 0.9557 | -0.1267 | +0.2103 | +0.6701 | 35 |
| LinearRegression | NumPy | `E_full_features` | 140 | 1.8046 | 1.7775 | 1.3605 | 0.9568 | -0.1330 | +0.2287 | +0.6779 | 132 |
| LinearRegression | scikit-learn | `E_full_features` | 140 | 1.8046 | 1.7775 | 1.3605 | 0.9568 | -0.1330 | +0.2287 | +0.6779 | 132 |

## Key Measured Findings

- **Best Validation Model**: `LinearRegression` (`E_full_features`, 140 features) achieved Validation RMSE = **1.7775 °C**, MAE = **1.3605 °C**, R² = **0.9568**, MBE = **-0.1330 °C**.
- **Improvement over Baselines**: Relative to Persistence (RMSE = 2.0240 °C) and Historical Climatology (RMSE = 3.1318 °C), the best linear model achieved MSE skill scores of **+0.2287** and **+0.6779**, respectively.
- **Multicollinearity and Rank Deficiency (Experiment E)**: With all 140 features, numerical rank is **132 / 140** (rank deficiency: 8). Standardization reduces the effective condition number from `1.294e+05` (unscaled centered) to `1.518e+04`.
- **NumPy vs scikit-learn Agreement**: Across all feature groups, `Standardizer` matches `StandardScaler` (`max_abs_val_transform_diff = 0.000e+00` on Group E) and `NumPyLinearRegression` matches `sklearn.linear_model.LinearRegression` predictions (`max_abs_val_pred_diff = 2.132e-13` on Group E, rank 132 vs 132).
- **Train-Validation Generalization**: Best model Training RMSE is 1.8046 °C vs Validation RMSE 1.7775 °C, while Validation MBE is `-0.1330 °C`. Lower validation RMSE than training RMSE reflects inter-period variance differences between 2015–2022 and 2023–2024 rather than proving the absence of overfitting.
- **Residual Autocorrelation**: Validation residuals of `E_full_features` exhibit lag-1h correlation `0.9405` and lag-24h correlation `-0.0313`.

## Feature Groups

- `A_temperature_only` (1 features): Single current-origin air temperature feature (temperature_2m).
- `B_current_conditions` (11 features): Current ERA5 origin variables including sine/cosine circular wind direction components.
- `C_current_and_calendar` (19 features): Current meteorological variables plus cyclical hour, weekday, month, and day-of-year encodings.
- `D_lags_temperature_history` (27 features): Predeclared intermediate ablation adding all 8 historical temperature_2m lags (1h to 168h) without rolling statistics.
- `D_historical_temperature` (35 features): Current conditions, cyclical calendar features, all 8 temperature lags, and selected diurnal/weekly (24h and 168h) temperature rolling statistics.
- `E_full_features` (140 features): All 140 manifest features in manifest order, retained intentionally to study multicollinearity and rank deficiency.

## Limitations and Next Steps

- Linear regression cannot capture nonlinear radiative, convective, or humidity-temperature interactions.
- Because Experiment E is rank-deficient and highly collinear, individual regression weights are not uniquely identifiable and must not be interpreted causally.
- Next step (Task 04): implement gradient-based optimization (GD/SGD/Adam) and regularized linear models (Ridge/Lasso) on the same standardized splits.
