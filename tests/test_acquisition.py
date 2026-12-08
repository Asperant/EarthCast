import json
from datetime import date

import httpx
import pandas as pd
import pytest

from earthcast.acquisition import DownloadError, download_dataset
from earthcast.config import HOURLY_VARIABLES, WeatherRequest


def api_payload(day="2024-01-01"):
    timestamps = pd.date_range(f"{day} 00:00", periods=24, freq="h", tz="UTC")
    hourly = {"time": [int(value.timestamp()) for value in timestamps]}
    units = {"time": "unixtime"}
    for spec in HOURLY_VARIABLES:
        hourly[spec.api_name] = [0.0] * 24
        units[spec.api_name] = spec.unit
    return {
        "latitude": 37.0,
        "longitude": 30.75,
        "elevation": 53.0,
        "generationtime_ms": 1.0,
        "hourly": hourly,
        "hourly_units": units,
    }


def test_download_writes_raw_json_parquet_metadata_and_quality_report(tmp_path):
    body = json.dumps(api_payload()).encode()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    request = WeatherRequest("Antalya", 36.8969, 30.7133, date(2024, 1, 1), date(2024, 1, 1))

    with httpx.Client(transport=transport) as client:
        result = download_dataset(request, tmp_path, client=client, sleep=lambda _: None)

    assert len(result["data"]) == 24
    assert str(result["data"]["timestamp"].dt.tz) == "UTC"
    assert result["quality_report"]["status"] == "passed"
    raw_file = next((tmp_path / "raw").rglob("*.json"))
    assert raw_file.read_bytes() == body
    parquet_file = next((tmp_path / "processed").glob("*.parquet"))
    loaded = pd.read_parquet(parquet_file)
    assert loaded.shape == (24, 11)
    assert str(loaded["timestamp"].dt.tz) == "UTC"


def test_transient_http_status_is_retried(tmp_path):
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, text="temporarily unavailable")
        return httpx.Response(200, json=api_payload())

    transport = httpx.MockTransport(handler)
    config = WeatherRequest(
        "Antalya", 36.8969, 30.7133, date(2024, 1, 1), date(2024, 1, 1), max_retries=1
    )
    with httpx.Client(transport=transport) as client:
        result = download_dataset(config, tmp_path, client=client, sleep=lambda _: None)
    assert calls == 2
    assert result["quality_report"]["status"] == "passed"


def test_non_retryable_http_error_is_reported(tmp_path):
    transport = httpx.MockTransport(lambda request: httpx.Response(400, text="bad request"))
    request = WeatherRequest("Antalya", 36, 30, date(2024, 1, 1), date(2024, 1, 1))
    with httpx.Client(transport=transport) as client:
        with pytest.raises(DownloadError, match="HTTP 400"):
            download_dataset(request, tmp_path, client=client, sleep=lambda _: None)


def test_timeout_retries_then_raises(tmp_path):
    calls = 0

    def handler(request):
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("timed out", request=request)

    transport = httpx.MockTransport(handler)
    request = WeatherRequest(
        "Antalya", 36, 30, date(2024, 1, 1), date(2024, 1, 1), max_retries=1
    )
    with httpx.Client(transport=transport) as client:
        with pytest.raises(DownloadError, match="2 attempt"):
            download_dataset(request, tmp_path, client=client, sleep=lambda _: None)
    assert calls == 2
