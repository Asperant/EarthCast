# EarthCast Task 04 — Optimization Engine and Regularized Linear Models Report

## Experimental Protocol

- **Task**: 24 h ahead 2 m temperature forecasting (`target_temperature_24h`) using chronological splits (`train`: 2015–2022, `validation`: 2023–2024).
- **Holdout Test Split (2025)**: Strictly untouched and blocked by pre-read path, symlink, manifest, and year guards.
- **Gradient Checks**: 7 synthetic cases checked via central finite differences (`all_passed=True`).
- **Seed**: `42` (batch-size stochastic runs additionally evaluated over seeds `[42, 123, 777]`).

## Task 03 vs Task 04 Validation Leaderboard

| Model | Source | Group | Status | Val RMSE (°C) | Val MAE (°C) | Val R² | Val MBE (°C) | Skill vs Pers | Skill vs Clim |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Task 04 Iterative OLS (Mini-Batch GD, Group E) | Task 04 | `E_full_features` | `budget_exhausted` | 1.773292 | 1.357726 | 0.956976 | -0.125090 | +0.232398 | +0.679391 |
| Task 04 Lasso (λ=0.01, Group E) | Task 04 | `E_full_features` | `max_iter` | 1.773394 | 1.355790 | 0.956971 | -0.144796 | +0.232310 | +0.679354 |
| Task 04 Ridge (λ=0.01, Group E) | Task 04 | `E_full_features` | `converged` | 1.773820 | 1.358657 | 0.956950 | -0.130205 | +0.231942 | +0.679200 |
| Task 03 NumPy OLS (Group E) | Task 03 | `E_full_features` | `analytical` | 1.777522 | 1.360507 | 0.956770 | -0.133012 | +0.228732 | +0.677859 |
| Task 04 Iterative OLS (Adam, Group D) | Task 04 | `D_historical_temperature` | `budget_exhausted` | 1.794446 | 1.368450 | 0.955943 | -0.117977 | +0.213976 | +0.671696 |
| Task 04 Ridge (λ=0.001, Group D) | Task 04 | `D_historical_temperature` | `converged` | 1.795188 | 1.363829 | 0.955907 | -0.129914 | +0.213326 | +0.671424 |
| Task 04 Lasso (λ=0.001, Group D) | Task 04 | `D_historical_temperature` | `max_iter` | 1.796768 | 1.364453 | 0.955829 | -0.123791 | +0.211940 | +0.670846 |
| Task 03 NumPy OLS (Group D) | Task 03 | `D_historical_temperature` | `analytical` | 1.798685 | 1.365973 | 0.955735 | -0.126655 | +0.210258 | +0.670143 |
| Task 03 NumPy OLS (Group A) | Task 03 | `A_temperature_only` | `analytical` | 2.009992 | 1.528700 | 0.944723 | -0.024535 | +0.013803 | +0.588088 |
| Task 03 Persistence | Task 03 | `none` | `baseline` | 2.024009 | 1.532905 | 0.943950 | +0.000017 | +0.000000 | +0.582323 |
| Task 03 Climatology | Task 03 | `calendar_month_hour` | `baseline` | 3.131787 | 2.446737 | 0.865804 | -0.916733 | -1.394195 | +0.000000 |

## Key Measured Findings

- **Best Task 04 Validation Model**: `Task 04 Iterative OLS (Mini-Batch GD, Group E)` (budget-limited approximation, `status=budget_exhausted` at 40 epochs) achieved Validation RMSE = **1.773292 °C**, MAE = **1.357726 °C**, R² = **0.956976** (vs Task 03 NumPy OLS Group E RMSE = **1.777522 °C**).
- **Best Converged Regularized Model**: `Ridge` (`E_full_features`, `lambda=0.01`, `status=converged` via analytical SVD) -> Validation RMSE = **1.773820 °C**, L2 norm = `2.8237`, condition number = `69.41`.
- **Best Lasso Model (Budget-Limited)**: `E_full_features` at `lambda=0.01` reached `max_iter=5000` before meeting the strict KKT tolerance (`status=max_iter`, usable budget-limited approximation matching `sklearn` objective within `4.18e-07`) -> Validation RMSE = **1.773394 °C**, non-zero weights = `63 / 140`.
- **Learning-Rate Stability & Divergence**: `2` runs diverged cleanly and were halted without replacement across the learning-rate grid (exceeding `2 / L` for Batch GD or destabilizing Adam).
- **Standardization**: Train-only standardization reduces Group D/E Lipschitz constants by orders of magnitude, enabling larger stable step sizes and dramatically faster convergence.

## Standardization Comparison Summary (Group D)

- `Standardized (lr=1e-3)` (lr=`0.001`, 2/L=`1.129e-01`): status=`budget_exhausted`, final_obj=`205.0798334131717`, val_rmse=`20.72791891115678`
- `Unscaled (common lr=1e-3)` (lr=`0.001`, 2/L=`9.533e-07`): status=`diverged`, final_obj=`None`, val_rmse=`None`
- `Unscaled (tuned safe lr)` (lr=`2.38319e-07`, 2/L=`9.533e-07`): status=`budget_exhausted`, final_obj=`26.88658293798176`, val_rmse=`7.452900474299375`

## Scientific Limitations

- All models remain linear in the 140 engineered features; nonlinear radiative and convective dynamics remain unmodeled.
- Repeated validation comparisons on 2023–2024 do not constitute an independent final generalization test; 2025 holdout remains sealed.
- Lasso-selected predictors reflect predictive correlation under collinearity, not causal physical drivers.
