# EarthCast Reproduction Guide

## Backend Tests
```bash
.venv/bin/pytest -q
```

## Frontend Unit Tests & Production Build
```bash
cd frontend
npm ci
npm test
npm run build
```

## Full-Stack Docker Compose Deployment
```bash
docker compose build
docker compose up -d
# Web UI: http://127.0.0.1:8088 (configurable via EARTHCAST_WEB_PORT)
# API Ready: http://127.0.0.1:8000/health/ready
```

## Live Playwright E2E Verification
```bash
python3 scripts/verify_platform_e2e.py
```
