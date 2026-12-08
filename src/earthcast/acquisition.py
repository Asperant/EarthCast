"""Open-Meteo ERA5 acquisition and artifact writing."""

from __future__ import annotations

import json
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path
import platform
from typing import Any

import httpx
import pandas as pd

from earthcast import __version__
from earthcast.config import HOURLY_VARIABLES, WeatherRequest, expected_hour_count, iter_year_chunks
from earthcast.validation import validate_dataset

API_ENDPOINT = "https://archive-api.open-meteo.com/v1/archive"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class DownloadError(RuntimeError):
    """Raised when the API request fails or returns an invalid payload."""


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return normalized or "location"


def _query_parameters(request: WeatherRequest, start_date: date, end_date: date) -> dict[str, str]:
    return {
        "latitude": str(request.latitude),
        "longitude": str(request.longitude),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(spec.api_name for spec in HOURLY_VARIABLES),
        "models": request.model,
        "timezone": "UTC",
        "timeformat": "unixtime",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "cell_selection": "land",
    }


def _get_payload(
    client: httpx.Client,
    request: WeatherRequest,
    start_date: date,
    end_date: date,
    *,
    sleep=time.sleep,
) -> tuple[bytes, dict[str, Any], int]:
    params = _query_parameters(request, start_date, end_date)
    attempts = request.max_retries + 1

    for attempt in range(1, attempts + 1):
        try:
            response = client.get(API_ENDPOINT, params=params)
        except httpx.RequestError as error:
            if attempt == attempts:
                raise DownloadError(
                    f"Request failed after {attempt} attempt(s): {error}"
                ) from error
            sleep(request.retry_backoff_seconds * (2 ** (attempt - 1)))
            continue

        if response.status_code in RETRYABLE_STATUS_CODES and attempt < attempts:
            sleep(request.retry_backoff_seconds * (2 ** (attempt - 1)))
            continue
        if response.is_error:
            excerpt = response.text[:500]
            raise DownloadError(
                f"Open-Meteo returned HTTP {response.status_code}: {excerpt}"
            )

        try:
            payload = response.json()
        except ValueError as error:
            raise DownloadError("Open-Meteo returned a non-JSON response.") from error
        if not isinstance(payload, dict) or payload.get("error"):
            reason = payload.get("reason", "Invalid API response") if isinstance(payload, dict) else "Invalid API response"
            raise DownloadError(f"Open-Meteo API error: {reason}")
        return response.content, payload, attempt

    raise DownloadError("Open-Meteo request failed without a response.")


def _payload_to_frame(payload: dict[str, Any]) -> pd.DataFrame:
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise DownloadError("Open-Meteo response does not include hourly timestamps.")

    times = hourly["time"]
    if not isinstance(times, list):
        raise DownloadError("Open-Meteo hourly timestamps are not an array.")
    try:
        if times and isinstance(times[0], (int, float)):
            timestamps = pd.to_datetime(times, unit="s", utc=True)
        else:
            timestamps = pd.to_datetime(times, utc=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise DownloadError(f"Could not parse API timestamps: {error}") from error

    columns: dict[str, Any] = {"timestamp": timestamps}
    for spec in HOURLY_VARIABLES:
        values = hourly.get(spec.api_name)
        if not isinstance(values, list):
            raise DownloadError(f"Open-Meteo response is missing {spec.api_name}.")
        if len(values) != len(times):
            raise DownloadError(f"Unequal hourly array lengths for {spec.api_name}.")
        columns[spec.api_name] = values

    return pd.DataFrame(columns)


def _json_write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def download_dataset(
    request: WeatherRequest,
    data_dir: str | Path = "data",
    *,
    client: httpx.Client | None = None,
    overwrite: bool = False,
    sleep=time.sleep,
) -> dict[str, Any]:
    """Download yearly raw responses and write Parquet, metadata, and quality report."""
    root = Path(data_dir)
    slug = _slug(request.location)
    dataset_name = f"{slug}_{request.model}_{request.start_date}_{request.end_date}"
    raw_directory = root / "raw" / dataset_name
    processed_directory = root / "processed"
    parquet_path = processed_directory / f"{dataset_name}.parquet"
    metadata_path = processed_directory / f"{dataset_name}.metadata.json"
    quality_path = processed_directory / f"{dataset_name}.quality.json"

    raw_paths = [
        raw_directory / f"{chunk_start}_{chunk_end}.json"
        for chunk_start, chunk_end in iter_year_chunks(request.start_date, request.end_date)
    ]
    outputs = [*raw_paths, parquet_path, metadata_path, quality_path]
    existing = [path for path in outputs if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Output already exists; pass overwrite=True or --overwrite to replace it: "
            + ", ".join(str(path) for path in existing)
        )

    raw_directory.mkdir(parents=True, exist_ok=True)
    processed_directory.mkdir(parents=True, exist_ok=True)

    owns_client = client is None
    http_client = client or httpx.Client(timeout=request.timeout_seconds)
    frames: list[pd.DataFrame] = []
    chunk_metadata: list[dict[str, Any]] = []
    observed_units: dict[str, str] | None = None
    try:
        for (chunk_start, chunk_end), raw_path in zip(
            iter_year_chunks(request.start_date, request.end_date), raw_paths
        ):
            content, payload, attempts = _get_payload(
                http_client, request, chunk_start, chunk_end, sleep=sleep
            )
            raw_path.write_bytes(content)
            frame = _payload_to_frame(payload)
            units = payload.get("hourly_units", {})
            if not isinstance(units, dict):
                raise DownloadError("Open-Meteo response does not include hourly units.")
            current_units = {spec.api_name: units.get(spec.api_name) for spec in HOURLY_VARIABLES}
            missing_units = [name for name, unit in current_units.items() if not unit]
            if missing_units:
                raise DownloadError("Open-Meteo response is missing units for: " + ", ".join(missing_units))
            unit_mismatches = [
                f"{spec.api_name}: expected {spec.unit}, received {current_units[spec.api_name]}"
                for spec in HOURLY_VARIABLES
                if current_units[spec.api_name] != spec.unit
            ]
            if unit_mismatches:
                raise DownloadError("Open-Meteo returned unexpected units: " + "; ".join(unit_mismatches))
            if observed_units is not None and observed_units != current_units:
                raise DownloadError("Open-Meteo returned inconsistent units across yearly requests.")
            observed_units = current_units
            frames.append(frame)

            chunk_metadata.append(
                {
                    "start_date": chunk_start.isoformat(),
                    "end_date": chunk_end.isoformat(),
                    "raw_file": str(raw_path.relative_to(root)),
                    "raw_bytes": len(content),
                    "request_attempts": attempts,
                    "api_generationtime_ms": payload.get("generationtime_ms"),
                    "grid_latitude": payload.get("latitude"),
                    "grid_longitude": payload.get("longitude"),
                    "elevation_m": payload.get("elevation"),
                }
            )
    finally:
        if owns_client:
            http_client.close()

    frame = pd.concat(frames, ignore_index=True)
    quality = validate_dataset(frame, request)
    frame.to_parquet(parquet_path, index=False, engine="pyarrow")
    _json_write(quality_path, quality)

    first_payload = chunk_metadata[0]
    last_payload = chunk_metadata[-1]
    metadata = {
        "project": "EarthCast",
        "dataset_name": dataset_name,
        "source": {
            "provider": "Open-Meteo",
            "api_name": "Historical Weather API",
            "api_endpoint": API_ENDPOINT,
            "model": request.model.upper(),
            "model_description": "ERA5 global reanalysis at 0.25 degree (~25 km) resolution",
            "is_reanalysis": True,
            "is_forecast": False,
            "license": "CC BY 4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "documentation_url": "https://open-meteo.com/en/docs/historical-weather-api",
        },
        "location": {
            "name": request.location,
            "requested_coordinates": {
                "latitude": request.latitude,
                "longitude": request.longitude,
            },
            "api_grid_coordinates": {
                "latitude": first_payload["grid_latitude"],
                "longitude": first_payload["grid_longitude"],
            },
            "elevation_m": first_payload["elevation_m"],
            "cell_selection": "land",
        },
        "period": {
            "start_date": request.start_date.isoformat(),
            "end_date": request.end_date.isoformat(),
            "timezone": "UTC",
            "record_count": len(frame),
            "expected_hour_count": expected_hour_count(request.start_date, request.end_date),
        },
        "variables": [
            {
                "name": spec.api_name,
                "label": spec.label,
                "unit": observed_units[spec.api_name],
                "time_meaning": spec.time_meaning,
                "api_unit_verified": observed_units[spec.api_name] == spec.unit,
                "expected_unit_from_documentation": spec.unit,
            }
            for spec in HOURLY_VARIABLES
        ],
        "download": {
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "earthcast_version": __version__,
            "httpx_version": httpx.__version__,
            "query_defaults": {
                "timezone": "UTC",
                "timeformat": "unixtime",
                "temperature_unit": "celsius",
                "wind_speed_unit": "kmh",
                "precipitation_unit": "mm",
            },
            "chunks": chunk_metadata,
        },
        "artifacts": {
            "raw_files": [chunk["raw_file"] for chunk in chunk_metadata],
            "processed_file": str(parquet_path.relative_to(root)),
            "metadata_file": str(metadata_path.relative_to(root)),
            "quality_report_file": str(quality_path.relative_to(root)),
            "processed_bytes": parquet_path.stat().st_size,
            "raw_bytes": sum(chunk["raw_bytes"] for chunk in chunk_metadata),
            "shape": [int(frame.shape[0]), int(frame.shape[1])],
        },
        "quality_status": quality["status"],
    }
    _json_write(metadata_path, metadata)
    return {"data": frame, "metadata": metadata, "quality_report": quality}
