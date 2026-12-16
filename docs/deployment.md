# EarthCast Local Docker Deployment Guide

## Prerequisites
- Docker Engine and Docker Compose v2+
- Exported production bundles in `artifacts/production/{temperature, precipitation}/`

## Commands
```bash
docker compose build
docker compose up -d
docker compose ps
docker compose logs -f earthcast-api
curl -sS http://127.0.0.1:8000/health/ready
docker compose down
```

## Security & Resource Configuration
- Runs as non-root user `earthcast` (`uid 10001`).
- Binds strictly to `127.0.0.1:8000:8000`.
- Mounts `artifacts/production/` and permitted `2023/2024` replay files read-only (`:ro`) with `read_only: true` root filesystem and `/tmp` tmpfs.
- Configured via `.env.example` (`EARTHCAST_CPU_THREADS=4`, `EARTHCAST_MAX_BATCH_SIZE=32`, `EARTHCAST_MAX_CONCURRENT_INFERENCES=4`).
