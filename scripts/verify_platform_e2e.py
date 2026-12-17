#!/usr/bin/env python3
"""Live Playwright E2E verification, screenshot capture, and performance benchmarking against Docker Compose."""

from __future__ import annotations

import json
import subprocess
import time
import urllib.error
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

    # Verify production container mounts contain NO 2025 holdout paths
    mounts_json = subprocess.check_output(
        ["docker", "inspect", "--format", "{{json .Mounts}}", "earthcast-api"],
        text=True,
    )
    assert "test_24h" not in mounts_json and "holdout" not in mounts_json, "2025 holdout path found in container mounts!"

    # Verify server-side 2025 replay rejection independently of client-side validation
    req_2025 = urllib.request.Request(
        f"{BASE_URL}/api/v1/replay/forecast",
        data=json.dumps({"forecast_origin_utc": "2025-01-15T12:00:00Z"}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        urllib.request.urlopen(req_2025, timeout=10)
        raise AssertionError("Expected HTTP 422 for server-side 2025 replay request")
    except urllib.error.HTTPError as exc:
        assert exc.code == 422, f"Expected 422 for 2025 replay, got {exc.code}"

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

        # 1. Overview & all 9 routes
        t0 = time.perf_counter()
        page.goto(f"{BASE_URL}/", wait_until="networkidle", timeout=30000)
        initial_load_ms = (time.perf_counter() - t0) * 1000.0
        page.wait_for_selector("text=Live Sample Historical Forecast", timeout=15000)

        for route, name in ROUTES:
            page.goto(f"{BASE_URL}{route}", wait_until="networkidle", timeout=30000)
            page.wait_for_selector("header h1", timeout=10000)
            page.screenshot(path=str(SCREENSHOT_DIR / f"{name}_1440x900.png"), full_page=True)

        # 2. Forecast Studio: inference + actuals + client-side 2025 rejection
        page.goto(f"{BASE_URL}/forecast", wait_until="networkidle")
        page.fill("#replay-date", "2024-03-15")
        page.select_option("#replay-hour", "12")
        with page.expect_response(lambda r: "/api/v1/replay/forecast" in r.url and r.status == 200):
            page.click("button:has-text('Run Forecast')")
        page.wait_for_selector("text=Actual Historical Observation", timeout=15000)
        page.screenshot(path=str(SCREENSHOT_DIR / "02_forecast_studio_result_1440x900.png"), full_page=True)

        page.fill("#replay-date", "2025-06-15")
        page.click("button:has-text('Run Forecast')")
        page.wait_for_selector("text=2025 holdout is excluded", timeout=5000)

        # 3. Regional Weather: channel & timestamp change
        page.goto(f"{BASE_URL}/regional", wait_until="networkidle")
        with page.expect_response(lambda r: "/api/v1/regional/history" in r.url and "wind_direction_deg" in r.url and r.status == 200):
            page.select_option("select", "wind_direction_deg")
        page.wait_for_selector("h2:has-text('10m Wind Direction (Derived)')", timeout=10000)

        # 4. Historical Analysis: generation
        page.goto(f"{BASE_URL}/history", wait_until="networkidle")
        page.click("button:has-text('Evaluate Range')")
        page.wait_for_selector("text=Predicted vs Actual Trajectory", timeout=25000)

        # 5. Model Laboratory: filtering
        page.goto(f"{BASE_URL}/laboratory", wait_until="networkidle")
        page.select_option("select", "regression")
        page.fill("input[type='search']", "reg_t12_flat_140f_mlp")
        page.wait_for_selector("td:has-text('reg_t12_flat_140f_mlp')", timeout=10000)

        # 6. Model Registry: four-member ensemble
        page.goto(f"{BASE_URL}/models", wait_until="networkidle")
        for member in ("cls_t15_cnngru", "cls_t15_cnntrans", "cls_t15_factorized", "cls_t15_hybrid_cnngru_140f"):
            page.wait_for_selector(f"text={member}", timeout=10000)

        # 7. Monitoring: response-driven replay completion + drift + performance + delayed-label predictions
        page.goto(f"{BASE_URL}/monitoring", wait_until="networkidle")
        with page.expect_response(lambda r: "/api/v1/monitoring/replay" in r.url and r.request.method == "POST" and r.status == 200):
            page.click("button:has-text('Run Replay Simulation')")
        page.wait_for_selector("table th:has-text('PSI')", timeout=10000)
        page.click("button:has-text('performance')")
        page.wait_for_selector("table th:has-text('Temp RMSE')", timeout=10000)
        page.click("button:has-text('predictions')")
        page.wait_for_selector("text=EVALUATED", timeout=10000)
        page.screenshot(path=str(SCREENSHOT_DIR / "07_ml_monitoring_after_replay_1440x900.png"), full_page=True)

        # 8. System Health + Nested route refresh
        page.goto(f"{BASE_URL}/system", wait_until="networkidle")
        page.wait_for_selector("text=Temperature Bundle", timeout=10000)
        page.reload(wait_until="networkidle")
        page.wait_for_selector("text=Temperature Bundle", timeout=10000)

        # 9. Responsive viewports + Mobile navigation
        for w, h, label in [(1920, 1080, "1920x1080"), (768, 1024, "768x1024"), (390, 844, "390x844")]:
            page.set_viewport_size({"width": w, "height": h})
            page.goto(f"{BASE_URL}/", wait_until="networkidle")
            page.wait_for_selector("text=Live Sample Historical Forecast", timeout=10000)
            page.screenshot(path=str(SCREENSHOT_DIR / f"01_overview_{label}.png"), full_page=True)

        page.click("button[aria-label='Open navigation']")
        page.locator("aside a:has-text('Forecast Studio'):visible").click()
        page.wait_for_url("**/forecast", timeout=5000)

        # 10. API unavailable state check (isolated route mock returning 503)
        mock_ctx = browser.new_context(viewport={"width": 1440, "height": 900})
        mock_page = mock_ctx.new_page()
        mock_page.route("**/health/ready", lambda route: route.fulfill(status=503, body="{}"))
        mock_page.goto(f"{BASE_URL}/", wait_until="networkidle")
        mock_page.wait_for_selector("text=API Offline", timeout=10000)
        mock_ctx.close()

        browser.close()

    assert not console_errors, f"Browser console errors detected: {console_errors}"
    assert not page_errors, f"Browser page errors detected: {page_errors}"
    assert not api_failures, f"HTTP 5xx responses detected: {api_failures}"

    # 11. API latency benchmarks & DB persistence across container restart
    _, ready_before, ready_ms = _http_timed(f"{BASE_URL}/health/ready")
    _, fc_res, fc_ms = _http_timed(f"{BASE_URL}/api/v1/replay/forecast", {"forecast_origin_utc": "2024-02-20T12:00:00Z", "include_actuals": True})
    _, reg_res, reg_ms = _http_timed(f"{BASE_URL}/api/v1/regional/history?end_timestamp_utc=2024-02-20T12:00:00Z&channel=temperature_2m&hours=12")
    _, mon_before, mon_ms = _http_timed(f"{BASE_URL}/api/v1/monitoring/summary")
    total_before = int(mon_before["total_predictions"])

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
        "server_2025_rejection_verified": True,
        "container_zero_2025_mounts_verified": True,
        "api_offline_ui_verified": True,
        "mobile_navigation_verified": True,
        "nested_route_refresh_verified": True,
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
