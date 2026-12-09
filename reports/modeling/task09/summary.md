# EarthCast Task 09 — Neural Network Engine & MLP Forecasting

## Provenance & Protocol
- Mode: `full` | Data source: `real_antalya_guarded` | Seed: `42` | Threads: `1`
- Git commit: `27a03aa713a3997b805959b004fbddd84b0c4fc1` | Tracked tree clean: `True`
- Protocol: Train `2015–2022` -> Selection/Early-Stopping/Threshold/Calibration `2023` -> Frozen Internal Comparison `2024` | **Holdout 2025 accessed: `False`**

## Implementation Verification
- Manual backprop vs autodiff max |diff|: `2.776e-17`
- XOR classification accuracy: Linear=`75.00%` vs 2-Layer MLP=`100.00%`
- Nonlinear `sin(x)+0.25x^2` eval RMSE: Linear=`0.8030` vs Deeper MLP=`0.0390`
- Divergent LR check (`GradientDescent lr=50`): `diverged=True` (`diverged_loss`)

## Frozen 2023 Selections & 2024 Internal Comparison
- Selected Temp MLP (`reg_med_19`, params=`3393`, best_epoch=`7`): `dev_2023 RMSE = 1.6998 °C`, `eval_2024 RMSE = 1.8508 °C` (`R² = 0.9550`)
- Selected Rain MLP (`cls_med_87`, params=`7745`, best_epoch=`4`): `dev_2023 AP = 0.8405`, `eval_2024 AP = 0.8023` (`ROC-AUC = 0.8993`, `F1_default = 0.7146`)
- Selected Multi-Task MLP (`mt_w1_1`, shared_params=`11104`): `eval_2024 Temp RMSE = 2.1969 °C`, `eval_2024 Rain AP = 0.8174`
- Checkpoint reload parity: reg diff=`0.000e+00`, cls prob diff=`0.000e+00`
- Generated figures: **26** PNG plots under `figures/`.
