# EarthCast Task 12 — Spatial CNN & Hybrid Weather Forecasting Summary

- **Data Source**: `real_era5_9x9_and_140f` (Fingerprint `a637b786e80373447606714cec4f6e1a4bc60299007db643b35ededf202a2923`)
- **2025 Holdout Accessed**: `False`
- **Custom Autodiff vs PyTorch float64 Parity**: `True` (eval max diff `8.88e-16`)
- **2023 Selected Spatial Temperature CNN**: `reg_cnn_agg_flatten` (2024 RMSE = `1.7938 °C`)
- **2023 Selected Hybrid Temperature CNN**: `reg_hybrid_19f` (2024 RMSE = `1.8095 °C`)
- **2023 Selected Spatial Precipitation CNN**: `cls_cnn_agg_gap` (2024 AP = `0.8657`)
- **2023 Selected Hybrid Precipitation CNN**: `cls_hybrid_19f` (2024 AP = `0.8638`)
- **Overall Top 2024 Temperature Entry**: `reg_flat_plus_140f_mlp` (`1.6740 °C`, `Flattened 9x9 + 140F`)
- **Overall Top 2024 Precipitation Entry**: `cls_flat_plus_140f_mlp` (`AP=0.8689`, `Flattened 9x9 + 140F`)
- **Custom NumPy Subset Reference (`n=1024`, 2 epochs)**: Dev RMSE = `2.0446 °C`, Dev AP = `0.8424`, Time = `3.33s`
- **Total Figures Generated**: `32`
- **Total Wall Time**: `2094.42s`
