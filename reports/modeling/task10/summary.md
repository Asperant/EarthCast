# EarthCast Task 10 — Advanced Neural Network Training, Normalization & Regularization

## Provenance & Protocol
- Mode: `full` | Data source: `real_antalya_guarded` | Seed: `42` | Threads: `1`
- Git commit: `92990e54763eeebb5d361bcb2b7f7dc0e66dba69` | Tracked tree clean: `True`
- Strict protocol: Train `2015–2022` -> Selection/Early-Stopping/Scheduler/Threshold/Calibration `2023` -> Frozen Internal Comparison `2024` | **Holdout 2025 accessed: `False`**

## Verification Highlights
- BatchNorm1d / LayerNorm vs PyTorch `float64`: fwd diff `<= 6.66e-16`
- AdamW vs `torch.optim.AdamW` (`float64`) max diff: `0.00e+00`
- Checkpoint resume equivalence (Dropout + BatchNorm1d + AdamW + StepLR): loss max diff `0.00e+00`, pred max diff `0.00e+00`
- Post-checkpoint reload max diff: reg `0.00e+00`, cls `0.00e+00`, mt_temp `0.00e+00`, mt_rain `0.00e+00`

## Frozen 2023 Selections & 2024 Internal Comparison
- Selected Temp MLP (`t10_reg_gelu_ln`, `B_19`, best_epoch=`19`): `dev_2023 RMSE = 1.6802 °C`, `eval_2024 RMSE = 1.9333 °C` (`R² = 0.9509`)
- Selected Rain MLP (`t10_cls_dropout_01`, `C_87`, best_epoch=`5`): `dev_2023 AP = 0.8461`, `eval_2024 AP = 0.8172` (`ROC-AUC = 0.9069`, `F1_tuned = 0.7153`)
- Generated figures: **28** PNG plots under `figures/`.
