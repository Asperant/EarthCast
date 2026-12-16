#!/usr/bin/env python3
"""Live Playwright E2E verification, screenshot capture, and performance benchmarking against Docker Compose."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_URL = "http://127.0.0.1:8088"
SCREENSHOT_DIR = Path("reports/production/task18/screenshots")
BENCH_OUT = Path("reports/production/task18/performance-benchmarks.json")

ROUTES = [
    ("/", "01_overview"),
    ("/forecast", "02_forecast_studio"),
    ("/regional", "03_regional_weather"),
    ("/history", "04_historical_analysis"),
    ("/laboratory", "05_model_laboratory"),
    ("/models", "06_model_registry"),
    ("/monitoring", "07_ml_monitoring"),
    ("/system", "08_system_health"),
    ("/research", "09_research_methodology"),
]


def _http_timed(url: str, data: dict | None = None) -> tuple[int, dict | str, float]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8") if data is not None else None,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
        ms = (time.perf_counter() - t0) * 1000.0
        try:
            return resp.status, json.loads(raw), ms
        except Exception:
            return resp.status, raw, ms


def main() -> None:
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    console_errors: list[str] = []
    page_errors: list[str] = []
    api_failures: list[str] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True, executable_path="/usr/bin/google-chrome")
        context = browser.new_context(viewport={"width": 1440, "height": 900})
        page = context.new_page()

        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on(
            "response",
            lambda resp: api_failures.append(f"{resp.status} {resp.url}")
            if resp.status >= 500
            else None,
        )

        # 1. Measure initial load & verify all 9 routes on 1440x900
        t0 = time.perf_counter()
        page.goto(f"{BASE_URL}/", wait_until="networkidle", timeout=30000)
        initial_load_ms = (time.perf_counter() - t0) * 1000.0
        page.wait_for_selector("text=Live Sample Historical Forecast", timeout=15000)
        page.wait_for_timeout(800)

        for route, name in ROUTES:
            page.goto(f"{BASE_URL}{route}", wait_until="networkidle", timeout=30000)
            page.wait_for_timeout(700)
            page.screenshot(path=str(SCREENSHOT_DIR / f"{name}_1440x900.png"), full_page=True)

        # 2. Interactive Forecast Studio test (valid 2024 replay + 2025 rejection)
        page.goto(f"{BASE_URL}/forecast", wait_until="networkidle")
        page.fill("#replay-date", "2024-03-15")
        page.select_option("#replay-hour", "12")
        page.click("button:has-text('Run Forecast')")
        page.wait_for_selector("text=Actual Historical Observation", timeout=20000)
        page.screenshot(path=str(SCREENSHOT_DIR / "02_forecast_studio_result_1440x900.png"), full_page=True)

        # Test 2025 client-side rejection
        page.fill("#replay-date", "2025-06-15")
        page.click("button:has-text('Run Forecast')")
        page.wait_for_selector("text=2025 holdout is excluded", timeout=5000)

        # 3. Interactive Monitoring replay simulation via UI
        page.goto(f"{BASE_URL}/monitoring", wait_until="networkidle")
        page.click("button:has-text('Run Replay Simulation')")
        page.wait_for_timeout(4000)
        page.screenshot(path=str(SCREENSHOT_DIR / "07_ml_monitoring_after_replay_1440x900.png"), full_page=True)

        # 4. Responsive viewports (1920x1080, 768x1024, 390x844)
        for w, h, label in [(1920, 1080, "1920x1080"), (768, 1024, "768x1024"), (390, 844, "390x844")]:
            page.set_viewport_size({"width": w, "height": h})
            page.goto(f"{BASE_URL}/", wait_until="networkidle")
            page.wait_for_timeout(600)
            page.screenshot(path=str(SCREENSHOT_DIR / f"01_overview_{label}.png"), full_page=True)

        browser.close()

    assert not console_errors, f"Browser console errors detected: {console_errors}"
    assert not page_errors, f"Browser page errors detected: {page_errors}"
    assert not api_failures, f"HTTP 5xx responses detected: {api_failures}"

    # 5. API latency benchmarks & DB persistence across container restart
    _, ready_before, ready_ms = _http_timed(f"{BASE_URL}/health/ready")
    _, fc_res, fc_ms = _http_timed(f"{BASE_URL}/api/v1/replay/forecast", {"forecast_origin_utc": "2024-02-20T12:00:00Z", "include_actuals": True})
    _, reg_res, reg_ms = _http_timed(f"{BASE_URL}/api/v1/regional/history?end_timestamp_utc=2024-02-20T12:00:00Z&channel=temperature_2m&hours=12")
    _, mon_before, mon_ms = _http_timed(f"{BASE_URL}/api/v1/monitoring/summary")
    total_before = int(mon_before["total_predictions"])

    # Restart earthcast-api and verify SQLite volume persistence
    subprocess.run(["docker", "compose", "restart", "earthcast-api"], check=True)
    for _ in range(20):
        try:
            st, rj, _ = _http_timed(f"{BASE_URL}/health/ready")
            if st == 200 and rj.get("ready"):
                break
        except Exception:
            pass
        time.sleep(1.0)
    _, mon_after, _ = _http_timed(f"{BASE_URL}/api/v1/monitoring/summary")
    total_after = int(mon_after["total_predictions"])
    assert total_after == total_before and total_after > 0, f"DB persistence mismatch: {total_before} vs {total_after}"

    stats_out = subprocess.check_output(
        ["docker", "stats", "--no-stream", "--format", "{{.Name}}|{{.MemUsage}}|{{.CPUPerc}}", "earthcast-api", "earthcast-web"],
        text=True,
    ).strip().splitlines()

    dist_js = list(Path("frontend/dist/assets").glob("*.js"))
    dist_css = list(Path("frontend/dist/assets").glob("*.css"))
    bench = {
        "base_url": BASE_URL,
        "initial_page_load_ms": round(initial_load_ms, 2),
        "health_ready_ms": round(ready_ms, 2),
        "replay_forecast_e2e_ms": round(fc_ms, 2),
        "regional_12h_history_ms": round(reg_ms, 2),
        "monitoring_summary_ms": round(mon_ms, 2),
        "db_predictions_before_restart": total_before,
        "db_predictions_after_restart": total_after,
        "db_persistence_verified": True,
        "frontend_bundle_js_bytes": sum(f.stat().st_size for f in dist_js),
        "frontend_bundle_css_bytes": sum(f.stat().st_size for f in dist_css),
        "container_stats": stats_out,
        "screenshots_captured": len(list(SCREENSHOT_DIR.glob("*.png"))),
        "browser_console_errors": len(console_errors),
        "browser_page_errors": len(page_errors),
    }
    BENCH_OUT.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print(json.dumps(bench, indent=2))


if __name__ == "__main__":
    main()
