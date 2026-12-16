# EarthCast Persistent ML Monitoring (`src/earthcast/monitoring/`)

- **Storage**: SQLite (`runtime/monitoring/earthcast.sqlite3`, WAL mode, `PRAGMA foreign_keys = ON`, schema version `1`, 9 tables, retention cap `50,000` prediction rows).
- **Training Baselines**: `artifacts/monitoring/training_baselines_v1.json` computed strictly from `2015–2022` hourly ERA5 observations (`global` + `DJF`/`MAM`/`JJA`/`SON` decile bins & sample reservoirs; zero 2025 access).
- **Drift Diagnostics**: PSI (with `1e-6` smoothing), two-sample KS statistic & p-value, Wasserstein distance, out-of-range rate, missingness rate, and prediction drift (`pred_temp_c`, `pred_rain_prob`).
- **Delayed-Label Workflow**: Simulated clock `s` transitions `PENDING -> EVALUATED` (from permitted 2023/2024 observations) or `LABEL_UNAVAILABLE` (e.g., at the `2024-12-31` boundary) without ever reading 2025 holdout data.
- **Rolling Performance & Alerts**: Computes MAE, RMSE, MBE, R2, AP, ROC-AUC, F1, Precision, Recall, FPR, Brier score with explicit `null` + `undefined_reasons` on single-class windows; deduplicates and auto-resolves `INFO`/`WARNING`/`CRITICAL` alerts.
