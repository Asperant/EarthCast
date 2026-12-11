# EarthCast Task 15 Summary — Spatiotemporal Deep Learning, Fusion & Final Architecture Candidates

## 1. Execution & Provenance Verification
- **Source Commit**: `d852d63263f639fc6cba0bfbab2a315f379b7506` (`source_tree_clean = true`, `dirty_working_tree = false`)
- **Holdout Protection**: `holdout_2025_accessed = false` (`2015–2022` `69,936` train origins, `2023` `8,736` development origins, `2024` `8,760` comparison origins)
- **Compute Configuration**: CPU `threads = 6`, total full-campaign elapsed time `25,412.50 s` (`38` generated figures under `reports/modeling/task15/figures/`)
- **Task 14 Review Hardening Completed Before Task 15**:
  - Original training timing provenance separated from resume/refresh timings (`original_fit_sec`, `resume_load_sec`, `current_execution_sec`), invalid `0.0 s` PyTorch records audited to `null` (`reports/modeling/task14/runtime-provenance-audit.json`).
  - Fail-closed `completed-run-index.json` resume verification + frozen manifest SHA-256 + `preprocessing_state.json` + `calibrator_bundle.json` zero-fit `--eval-only` enforcement.
  - All 2023 operating points (`dev_low_fpr_2pct`, `dev_jja_aware`, calibrated thresholds) and probability calibrators frozen strictly on `2023`.
  - Timestamp-aware contiguous `24h` & `168h` block bootstrap, separate raw/Platt/Isotonic ranking metrics, and `null` undefined stratum handling (`no_positive_samples`/`no_negative_samples`).

## 2. Custom Autodiff Engine & PyTorch `float64` Parity
- New modules: `earthcast.autodiff.convolution3d` (`conv3d`, `global_avg_pool3d`), `earthcast.nn.spatiotemporal` (`SharedSpatialEncoder`), `earthcast.nn.convlstm` (`ConvLSTMCell`, `ConvLSTM`), `earthcast.nn.convolution3d` (`Conv3d`, `Small3DCNN`), `earthcast.models.spatiotemporal` (`SpatiotemporalCNNGRU/LSTM/Transformer`, `ConvLSTMForecastNet`, `FactorizedSpatiotemporalAttentionNet`), and `earthcast.models.spatiotemporal_fusion` (`HybridSpatiotemporalMLPNet`, `MultiTaskSpatiotemporalNet`, frozen `2023` ensemble helpers).
- Strict `float64` parity across all custom operations and composite models: **`max_diff_overall = 4.774e-15`** (`<= 1e-11` passed across `conv3d`, `convlstm`, `SharedSpatialEncoder`, `Small3DCNN`, `CNN-GRU`, `CNN-LSTM`, `CNN-Transformer`, `ConvLSTMForecast`, `FactorizedAttn`, `Hybrid+Tabular`, `MultiTask-ST`).
- Vectorized lazy `(B, T, C, H, W)` hourly grid cache (`shared_hourly_array_mib = 297.99 MiB` vs `3.545 GiB` theoretical `12h` materialized training tensor): measured `33,473.5 samples/s` (`37.06 MiB` `tracemalloc` peak).
- Synthetic checks (`quick=False` splits): `direction_sensitive` accuracy `0.4857` (Snapshot CNN) and `0.5786` (`CNN-MeanPool` unordered) vs **`1.0000`** (`CNN-GRU`, `CNN-LSTM`, `ConvLSTM`).

## 3. Real-Data Results (`2015–2024` Regional Store, Seed 42)
### Temperature Regression (`target_temperature_24h`, °C)
- **Matched `12h × 9×9 × 11ch` Legacy Residual Comparison**:
  - `FlatSTMLP 12h` (`686,657` params): `dev_2023 = 1.6953 °C`, **`eval_2024 = 1.7097 °C`**
  - `CNN-GRU 12h` (`16,929` params): `dev_2023 = 1.6950 °C`, **`eval_2024 = 1.7325 °C`**
  - `CNN-LSTM 12h` (`19,041` params): `dev_2023 = 1.6834 °C`, **`eval_2024 = 1.7340 °C`**
  - `CNN+LastMean 12h` (`10,593` params): `dev_2023 = 1.6877 °C`, **`eval_2024 = 1.7567 °C`**
  - `CNN-Trans 12h` (`20,257` params): `dev_2023 = 1.7015 °C`, **`eval_2024 = 1.7836 °C`**
- **Strongest Task 15 Models & Frozen Ensemble**:
  - `ens_st_simplex_2023` (2023-weighted simplex blend of `CNN-GRU`, `CNN-Trans`, `FactorizedAttn`, `HybridCNNGRU+140F`): `dev_2023 = 1.6161 °C`, **`eval_2024 = 1.6893 °C`** (`Equal-Wt = 1.6912 °C`). Paired `168h` block bootstrap improvement over dev-selected single `CNN-GRU +Cal` (`dev=1.6504 °C`, `eval=1.7857 °C` due to 2023 calendar shift): **`-0.0964 °C`** (`95% CI [-0.1399, -0.0474]`).
  - Strongest observed 2024 single Task 15 model: `reg_st_hybrid_cnntrans_140f` (`dev=1.6645 °C`, **`eval_2024 = 1.6872 °C`**, `MAE=1.2795 °C`, `R²=0.9626`).

### Precipitation Classification (`target_rain_24h >= 1.0 mm`)
- **Matched `12h × 9×9 × 11ch` Unweighted BCE Comparison**:
  - `CNN-LSTM 12h`: `dev = 0.8657 AP`, **`eval_2024 = 0.8675 AP`** (`F1=0.7734`, `ECE=0.0137`)
  - `CNN-Trans 12h`: `dev = 0.8772 AP`, **`eval_2024 = 0.8672 AP`** (`AUC=0.9444`)
  - `CNN+LastMean 12h`: `dev = 0.8709 AP`, **`eval_2024 = 0.8658 AP`**
  - `FlatSTMLP 12h` (2023 dev-selected single): `dev = 0.8805 AP`, `eval_2024 = 0.8602 AP` (`Platt ECE 0.0296 -> 0.0148`, `Isotonic ECE -> 0.0105` with AP shift `0.8602 -> 0.8495`)
  - `CNN-GRU 12h`: `dev = 0.8716 AP`, `eval_2024 = 0.8588 AP`
- **Strongest Task 15 Ensemble & Hybrids**:
  - `ens_st_simplex_2023`: `dev = 0.8886 AP`, **`eval_2024 = 0.8713 AP`** (`Equal-Prob = 0.8715 AP`, `AUC=0.9441`, `LogLoss=0.2171`, `ECE=0.0137`, `+0.0111 AP` vs dev-selected `FlatSTMLP`).
- **Summer (`JJA`) Precipitation & Multi-Task Tradeoffs**:
  - `HybridCNNGRU+140F` raises `JJA` AP (`n=2,208, pos=107`) to **`0.4426`** (`Recall=20.56%`, `FPR=0.24%`) vs `0.2869` (`FlatSTMLP` single).
  - Multi-task `CNN-GRU` exhibits positive shared gradient cosine similarity (`+0.147` `1:1`, `+0.250` `1:0.5`, `+0.094` `0.5:1`), yet single-task specialized models remain more accurate (`1.7325 °C` / `0.8588 AP` vs `1.7875–1.8105 °C` / `0.8390–0.8464 AP`).

## 4. Task 16 Readiness
- Persisted `reports/modeling/task15/task16-candidate-inventory.json` (`23` regression entries, `14` classification entries, `3` multi-task runs, plus `20+20` historical Task 03–14 entries; `holdout_2025_accessed = false`).
