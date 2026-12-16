# EarthCast REST API Contract (`v1`)

## Endpoints
- `GET /health/live` — Liveness probe (`200`).
- `GET /health/ready` — Readiness probe (`200` when both bundles, preprocessing, and configured replay data are ready; `503` otherwise).
- `GET /api/v1/models` — Active model IDs, release identity (`earthcast-v1.0.0`), parameter counts, and ensemble weights.
- `GET /api/v1/models/performance` — Verified 2023/2024/2025 benchmark and audited Task 16 skill metrics.
- `GET /api/v1/metadata` — Antalya `9×9` grid contract, required `169h` causal history (`t-168..t`), target definitions, and scientific limitations.
- `POST /api/v1/forecast` — Single-origin forecast from supplied causal observations (`>= 169h` legacy + `>= 12h` regional `9×9`).
- `POST /api/v1/forecast/batch` — Bounded batch forecast (`<= EARTHCAST_MAX_BATCH_SIZE`).
- `POST /api/v1/replay/forecast` — Historical replay strictly restricted to permitted `2023-01-01 .. 2024-12-31 UTC` origins (`2025+` rejected with `422`).
- `GET /metrics` — Prometheus metrics (`earthcast_requests_total`, `earthcast_request_duration_seconds`, `earthcast_inference_duration_seconds`, `earthcast_inference_errors_total`, `earthcast_model_ready`, `earthcast_active_inferences`).
- `GET /docs` — Interactive OpenAPI/Swagger UI.

## Example Replay Request
```bash
curl -sS -X POST http://127.0.0.1:8000/api/v1/replay/forecast \
  -H "Content-Type: application/json" \
  -d '{"forecast_origin_utc": "2024-01-15T12:00:00Z"}'
```
