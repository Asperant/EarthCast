"""Data source providers and preflight inspection for regional ERA5 acquisition."""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from earthcast.acquisition import API_ENDPOINT, RETRYABLE_STATUS_CODES
from earthcast.regional.config import (
    OPEN_METEO_HOURLY_VARIABLES,
    expected_hourly_steps,
    validate_permitted_date_range,
)
from earthcast.regional.grid import RegionalGridConfig


def inspect_cds_credentials_status() -> dict[str, Any]:
    """Safely check Copernicus CDS configuration without printing or returning secret keys."""
    cdsapirc_path = Path.home() / ".cdsapirc"
    has_cdsapirc = cdsapirc_path.exists()
    has_env_url = bool(os.environ.get("CDSAPI_URL", "").strip())
    has_env_key = bool(os.environ.get("CDSAPI_KEY", "").strip())
    try:
        import cdsapi  # noqa: F401
        has_cdsapi_pkg = True
    except ImportError:
        has_cdsapi_pkg = False

    available = bool(has_cdsapi_pkg and (has_cdsapirc or (has_env_url and has_env_key)))
    blocker = None
    if not available:
        blocker = (
            "Copernicus CDS direct access unavailable without interactive user account creation, "
            "API token (~/.cdsapirc / CDSAPI_KEY), cdsapi client package, and manual dataset "
            "license acceptance."
        )
    return {
        "provider": "copernicus_cds_era5",
        "has_cdsapirc_file": has_cdsapirc,
        "has_cdsapi_env_vars": bool(has_env_url and has_env_key),
        "has_cdsapi_package": has_cdsapi_pkg,
        "authenticated_ready": available,
        "blocker_reason": blocker,
    }


def build_provider_preflight_summary(
    grid: RegionalGridConfig | None = None,
    *,
    start_date: date = date(2015, 1, 1),
    end_date: date = date(2024, 12, 31),
) -> dict[str, Any]:
    """Generate preflight report estimating budget, size, and provider configuration."""
    validate_permitted_date_range(start_date, end_date)
    g = grid or RegionalGridConfig()
    steps = expected_hourly_steps(start_date, end_date)
    n_channels = 11
    raw_bytes_f32 = steps * n_channels * g.grid_height * g.grid_width * 4
    cds_status = inspect_cds_credentials_status()
    return {
        "selected_provider": "open_meteo_era5",
        "provider_consistency_policy": "Single verified ERA5 model via Open-Meteo archive (models=era5, cell_selection=nearest, elevation=nan per point)",
        "cds_preflight": cds_status,
        "open_meteo_preflight": {
            "endpoint": API_ENDPOINT,
            "model": "era5",
            "cell_selection": "nearest",
            "elevation_parameter_policy": f"Explicit '{','.join(['nan'] * min(3, g.n_cells))}...' ({g.n_cells} nan entries) disables DEM elevation downscaling",
            "timezone": "UTC",
            "hourly_variables": list(OPEN_METEO_HOURLY_VARIABLES),
            "terms_note": "Open-Meteo Historical Weather API (CC BY 4.0 attribution; free tier 600 calls/min, 5000/h, 10000/day)",
        },
        "grid_config": g.to_dict(),
        "temporal_extent": {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "expected_hourly_steps": steps,
            "holdout_2025_excluded": True,
        },
        "storage_estimates": {
            "logical_shape": [steps, n_channels, g.grid_height, g.grid_width],
            "uncompressed_float32_bytes": int(raw_bytes_f32),
            "uncompressed_float32_mb": round(raw_bytes_f32 / 1_000_000.0, 2),
            "uncompressed_float32_mib": round(raw_bytes_f32 / (1024.0 * 1024.0), 2),
        },
    }


@dataclass(frozen=True)
class CDSRegionalProvider:
    """Copernicus Climate Data Store ERA5 regional provider interface."""

    dataset: str = "reanalysis-era5-single-levels"

    def build_request_payload(
        self,
        start_date: date,
        end_date: date,
        grid: RegionalGridConfig,
    ) -> dict[str, Any]:
        """Construct standard CDS ERA5 hourly request payload (rejects 2025+ strictly)."""
        validate_permitted_date_range(start_date, end_date)
        lats = grid.latitudes
        lons = grid.longitudes
        days_range = sorted({f"{d:02d}" for d in range(1, 32)})
        hours = [f"{h:02d}:00" for h in range(24)]
        return {
            "product_type": ["reanalysis"],
            "variable": [
                "2m_temperature",
                "2m_dewpoint_temperature",
                "total_precipitation",
                "surface_pressure",
                "mean_sea_level_pressure",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
                "total_cloud_cover",
                "surface_solar_radiation_downwards",
            ],
            "year": sorted({str(y) for y in range(start_date.year, end_date.year + 1)}),
            "month": [f"{m:02d}" for m in range(1, 13)],
            "day": days_range,
            "time": hours,
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": [float(lats[0]), float(lons[0]), float(lats[-1]), float(lons[-1])],
            "grid": [float(grid.lat_spacing), float(grid.lon_spacing)],
        }

    def fetch_partition(self, start_date: date, end_date: date, grid: RegionalGridConfig, out_path: Path) -> Path:
        validate_permitted_date_range(start_date, end_date)
        status = inspect_cds_credentials_status()
        if not status["authenticated_ready"]:
            raise RuntimeError(status["blocker_reason"])
        import cdsapi

        payload = self.build_request_payload(start_date, end_date, grid)
        client = cdsapi.Client()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        client.retrieve(self.dataset, payload, str(out_path))
        return out_path


class OpenMeteoQuotaExceededError(RuntimeError):
    """Raised when Open-Meteo rejects a request due to minutely, hourly, or daily quota."""

    def __init__(self, message: str, *, retry_after_sec: float | None = None, window_sec: float | None = None, reason: str = "") -> None:
        super().__init__(message)
        self.retry_after_sec = retry_after_sec
        self.window_sec = window_sec
        self.reason = reason


class OpenMeteoRegionalProvider:
    """Bounded, retry-safe multi-coordinate Open-Meteo ERA5 archive provider."""

    def __init__(
        self,
        *,
        endpoint: str = API_ENDPOINT,
        timeout_sec: float = 120.0,
        max_retries: int = 5,
        backoff_base_sec: float = 2.0,
        min_request_interval_sec: float = 0.5,
        max_retry_wait_sec: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.timeout_sec = float(timeout_sec)
        self.max_retries = int(max_retries)
        self.backoff_base_sec = float(backoff_base_sec)
        self.min_request_interval_sec = float(min_request_interval_sec)
        self.max_retry_wait_sec = float(max_retry_wait_sec)
        self.transport = transport
        self._last_request_ts = 0.0

    def build_params(
        self,
        start_date: date,
        end_date: date,
        grid: RegionalGridConfig,
    ) -> dict[str, Any]:
        """Construct Open-Meteo archive query parameters (rejects 2025+ strictly)."""
        validate_permitted_date_range(start_date, end_date)
        lats, lons = grid.flatten_coordinates()
        return {
            "latitude": ",".join(f"{lat:.6g}" for lat in lats),
            "longitude": ",".join(f"{lon:.6g}" for lon in lons),
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "hourly": ",".join(OPEN_METEO_HOURLY_VARIABLES),
            "models": "era5",
            "cell_selection": "nearest",
            "elevation": ",".join(["nan"] * len(lats)),
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
            "precipitation_unit": "mm",
            "timezone": "UTC",
        }

    def fetch_json(
        self,
        start_date: date,
        end_date: date,
        grid: RegionalGridConfig,
    ) -> tuple[list[dict[str, Any]] | dict[str, Any], dict[str, Any]]:
        """Download multi-coordinate ERA5 archive JSON with retries and Retry-After respect."""
        params = self.build_params(start_date, end_date, grid)
        last_error: Exception | None = None

        with httpx.Client(timeout=self.timeout_sec, transport=self.transport) as client:
            for attempt in range(self.max_retries + 1):
                elapsed_since = time.monotonic() - self._last_request_ts
                if elapsed_since < self.min_request_interval_sec:
                    time.sleep(self.min_request_interval_sec - elapsed_since)
                try:
                    t0 = time.perf_counter()
                    self._last_request_ts = time.monotonic()
                    response = client.get(self.endpoint, params=params)
                    duration_sec = time.perf_counter() - t0
                    if response.status_code == 429:
                        retry_after = response.headers.get("Retry-After")
                        window_hdr = response.headers.get("x-ratelimit-window")
                        retry_s = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else None
                        win_s = float(window_hdr) if window_hdr and window_hdr.replace(".", "", 1).isdigit() else None
                        reason = ""
                        try:
                            reason = str(response.json().get("reason", ""))
                        except Exception:
                            reason = response.text[:200]
                        if retry_s is not None and retry_s > self.max_retry_wait_sec:
                            raise OpenMeteoQuotaExceededError(
                                f"Open-Meteo HTTP 429 quota exceeded for {start_date}..{end_date}: "
                                f"{reason or 'Rate limit exceeded'} (Retry-After={retry_s:.0f}s, window={win_s}s)",
                                retry_after_sec=retry_s,
                                window_sec=win_s,
                                reason=reason,
                            )
                        wait_s = retry_s if retry_s is not None else self.backoff_base_sec * (2 ** attempt) + random.uniform(0.0, 0.5)
                        if attempt < self.max_retries:
                            time.sleep(min(wait_s + 1.0, self.max_retry_wait_sec))
                            continue
                        raise OpenMeteoQuotaExceededError(
                            f"Open-Meteo HTTP 429 exhausted retries for {start_date}..{end_date}: {reason}",
                            retry_after_sec=retry_s,
                            window_sec=win_s,
                            reason=reason,
                        )
                    if response.status_code in RETRYABLE_STATUS_CODES:
                        retry_after = response.headers.get("Retry-After")
                        wait_s = (
                            float(retry_after)
                            if retry_after and retry_after.replace(".", "", 1).isdigit()
                            else self.backoff_base_sec * (2 ** attempt) + random.uniform(0.0, 0.5)
                        )
                        if attempt < self.max_retries:
                            time.sleep(min(wait_s, self.max_retry_wait_sec))
                            continue
                    response.raise_for_status()
                    payload = response.json()
                    meta = {
                        "status_code": response.status_code,
                        "duration_sec": float(duration_sec),
                        "response_bytes": int(len(response.content)),
                        "rate_limit_remaining": response.headers.get("x-ratelimit-remaining"),
                        "rate_limit_limit": response.headers.get("x-ratelimit-limit"),
                    }
                    return payload, meta
                except OpenMeteoQuotaExceededError:
                    raise
                except (httpx.HTTPError, ValueError) as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        wait_s = self.backoff_base_sec * (2 ** attempt) + random.uniform(0.0, 0.5)
                        time.sleep(min(wait_s, 60.0))
                        continue
                    raise RuntimeError(
                        f"Regional Open-Meteo request failed after {self.max_retries + 1} attempts "
                        f"for {start_date}..{end_date}: {exc}"
                    ) from exc

        raise RuntimeError(f"Exhausted retries for {start_date}..{end_date}: {last_error}")
