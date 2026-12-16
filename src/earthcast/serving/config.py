"""Environment-driven configuration for EarthCast production serving."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _parse_bool(val: str | None, default: bool) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ServingConfig:
    model_root: Path = Path("artifacts/production")
    model_release: str = "earthcast-v1.0.0"
    app_version: str = "0.1.0"
    api_schema_version: str = "v1"
    replay_enabled: bool = True
    replay_data_root: Path = Path("data")
    cpu_threads: int = 4
    max_batch_size: int = 32
    max_request_bytes: int = 10 * 1024 * 1024
    max_concurrent_inferences: int = 4
    request_timeout_sec: float = 30.0
    log_level: str = "INFO"
    cors_origins: tuple[str, ...] = ("http://127.0.0.1:8000", "http://localhost:8000")

    @classmethod
    def from_env(cls) -> ServingConfig:
        origins_raw = os.getenv("EARTHCAST_CORS_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000")
        origins = tuple(o.strip() for o in origins_raw.split(",") if o.strip())
        if "*" in origins:
            raise ValueError("Wildcard '*' is not permitted in EARTHCAST_CORS_ORIGINS.")
        cfg = cls(
            model_root=Path(os.getenv("EARTHCAST_MODEL_ROOT", "artifacts/production")),
            model_release=os.getenv("EARTHCAST_RELEASE", "earthcast-v1.0.0").strip() or "earthcast-v1.0.0",
            replay_enabled=_parse_bool(os.getenv("EARTHCAST_REPLAY_ENABLED"), True),
            replay_data_root=Path(os.getenv("EARTHCAST_REPLAY_DATA_ROOT", "data")),
            cpu_threads=max(1, int(os.getenv("EARTHCAST_CPU_THREADS", "4"))),
            max_batch_size=max(1, int(os.getenv("EARTHCAST_MAX_BATCH_SIZE", "32"))),
            max_request_bytes=max(1024, int(os.getenv("EARTHCAST_MAX_REQUEST_BYTES", str(10 * 1024 * 1024)))),
            max_concurrent_inferences=max(1, int(os.getenv("EARTHCAST_MAX_CONCURRENT_INFERENCES", "4"))),
            request_timeout_sec=max(1.0, float(os.getenv("EARTHCAST_REQUEST_TIMEOUT_SEC", "30.0"))),
            log_level=os.getenv("EARTHCAST_LOG_LEVEL", "INFO").upper(),
            cors_origins=origins,
        )
        return cfg
