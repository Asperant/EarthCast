# EarthCast v1.0.0 Production Serving Architecture

## Production Models
- **Temperature (`reg_t12_flat_140f_mlp`)**: Task 12 flattened `9×9` (`14` channels) + `140` causal tabular features MLP (`81,665` parameters). Predicts DEM-adjusted Antalya temperature at `forecast_origin_utc + 24h` in °C.
- **Precipitation (`cls_st_equal_probability_ensemble`)**: Task 15 equal-weight (`0.25` each) probability ensemble combining `cls_st_matched_cnngru_12h_9x9`, `cls_st_matched_cnntrans_12h_9x9`, `cls_st_factorized_12h_9x9`, and `cls_st_hybrid_cnngru_140f` with frozen 2023 decision threshold `0.4`. Predicts `P(sum(precip[t+1h..t+24h]) >= 1.0 mm)`.

## Portable Bundles
Self-contained bundles live in `artifacts/production/temperature/` (`10` files) and `artifacts/production/precipitation/` (`20` files) with SHA-256 `checksums.json`, `bundle-manifest.json`, `input-schema.json`, `output-schema.json`, `model/`, and `preprocessing/` (`preprocessing_state.json`, `static_scaled.npy`, `feature_ordering.json`, `static_geographical_metadata.json`). Loading uses `torch.load(..., weights_only=True)` and rejects path traversal or modified files.

## Local Startup
```bash
.venv/bin/earthcast-serve
```
