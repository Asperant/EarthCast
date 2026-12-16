# EarthCast Final Architecture (`earthcast-v1.0.0`)

1. **Data & Causal Inputs**: 169h legacy hourly observations (`140F` tabular) + 12h regional 9×9×11 ERA5 tensor + 3 static geographical channels centered on Antalya (`37.00°N, 30.75°E`).
2. **Primary Temperature Model**: `reg_t12_flat_140f_mlp` (81,665 parameters) predicting `t+24h` temperature in °C.
3. **Primary Precipitation Model**: `cls_st_equal_probability_ensemble` combining `cls_t15_cnngru`, `cls_t15_cnntrans`, `cls_t15_factorized`, and `cls_t15_hybrid_cnngru_140f` (`0.25` weights each, frozen `0.40` threshold) predicting `P(rain t+1h..t+24h >= 1.0 mm)`.
4. **Serving & Web Stack**: FastAPI (`earthcast-api:v1.0.0`, read-only rootfs + `monitoring_data` volume) + Nginx/React SPA (`earthcast-web:v1.0.0`) via Docker Compose.
