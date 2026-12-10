# EarthCast Task 13 — Recurrent Neural Networks & Temporal Weather Forecasting Summary

- **Data Source**: `real_era5_9x9_and_140f` (Fingerprint `a637b786e80373447606714cec4f6e1a4bc60299007db643b35ededf202a2923`)
- **2025 Holdout Accessed**: `False`
- **BPTT & PyTorch float64 Parity Passed**: `True` (eval max diff `1.11e-16`)
- **2023 Selected Recurrent Temperature Model**: `reg_gru_L24_residual_target` (2024 RMSE = `1.6854 °C`)
- **2023 Selected Hybrid Temperature Model**: `reg_hybrid_gru24_19f` (2024 RMSE = `1.8083 °C`)
- **2023 Selected Recurrent Precipitation Model**: `cls_gru_L24_center_plus_sum` (2024 AP = `0.8629`)
- **2023 Selected Hybrid Precipitation Model**: `cls_hybrid_gru24_19f` (2024 AP = `0.8583`)
- **Overall Top 2024 Temperature Entry**: `Task 12 Flattened 9x9 + 140F MLP (Ref)` (`1.6740 °C`, `Flattened 9x9 + 140F`)
- **Overall Top 2024 Precipitation Entry**: `Task 12 Flattened 9x9 + 140F MLP (Ref)` (`AP=0.8689`, `Flattened 9x9 + 140F`)
- **Custom NumPy LSTM Subset Reference (`n=384`, 2 epochs)**: Dev RMSE = `6.5185 °C`, Time = `0.93s`
- **Total Figures Generated**: `34`
- **Total Wall Time**: `1916.48s`
