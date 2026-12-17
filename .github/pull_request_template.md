## Summary
<!-- Describe the change and why it is needed. -->

## Verification
- [ ] `.venv/bin/ruff check src/earthcast tests scripts`
- [ ] `.venv/bin/pytest -q` (or unit subset for fresh clones)
- [ ] `cd frontend && npm run lint && npm test && npm run build`

## Scientific Boundaries
- [ ] Confirmed no changes to frozen `earthcast-v1.0.0` weights, thresholds (`0.40`), or 2025 holdout isolation.
