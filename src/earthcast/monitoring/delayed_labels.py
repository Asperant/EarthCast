"""Delayed-label resolution workflow with simulated clock s and 2025 holdout isolation."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from earthcast.serving.replay import HistoricalReplayProvider


def resolve_delayed_labels(
    conn: sqlite3.Connection,
    *,
    simulated_clock_utc: str,
    replay_provider: HistoricalReplayProvider | None = None,
    run_id: str | None = None,
) -> dict[str, int]:
    """
    Resolve PENDING prediction records whose target_valid_at_utc <= simulated_clock_utc.

    State transitions:
    - target_valid_at_utc > simulated_clock_utc -> stays PENDING
    - target_valid_at_utc <= simulated_clock_utc & permitted 2023/2024 observation found -> EVALUATED
    - target_valid_at_utc <= simulated_clock_utc & unavailable (e.g. > 2024-12-31T23:00Z) -> LABEL_UNAVAILABLE
    """
    clk = pd.Timestamp(simulated_clock_utc)
    clk = clk.tz_localize("UTC") if clk.tzinfo is None else clk.tz_convert("UTC")
    provider = replay_provider or HistoricalReplayProvider()
    now_iso = datetime.now(timezone.utc).isoformat()

    sql = "SELECT id, forecast_origin_utc, target_valid_at_utc, execution_mode FROM prediction_records WHERE label_status = 'PENDING'"
    params: list[Any] = []
    if run_id is not None:
        sql += " AND run_id = ?"
        params.append(run_id)
    rows = conn.execute(sql, params).fetchall()

    counts = {"evaluated": 0, "pending": 0, "unavailable": 0, "invalid": 0}

    with conn:
        for row in rows:
            pred_id = int(row["id"])
            try:
                valid_ts = pd.Timestamp(row["target_valid_at_utc"])
                valid_ts = valid_ts.tz_localize("UTC") if valid_ts.tzinfo is None else valid_ts.tz_convert("UTC")
            except Exception:
                conn.execute("UPDATE prediction_records SET label_status = 'INVALID' WHERE id = ?", (pred_id,))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO observation_outcomes(
                        prediction_id, actual_temp_c, actual_precip_sum_mm, actual_rain,
                        observation_source, label_status, unavailable_reason, simulated_clock_utc, resolved_at_utc
                    ) VALUES (?, NULL, NULL, NULL, 'invalid_timestamp', 'INVALID', 'invalid_target_valid_at_utc', ?, ?)
                    """,
                    (pred_id, clk.isoformat(), now_iso),
                )
                counts["invalid"] += 1
                continue

            if valid_ts > clk:
                counts["pending"] += 1
                continue

            obs = provider.get_optional_actual_observation(row["forecast_origin_utc"])
            actual_t = obs.get("actual_temperature_24h_celsius")
            actual_p = obs.get("actual_precipitation_sum_24h_mm")
            actual_r = obs.get("actual_rain_24h")
            if actual_t is not None and actual_r is not None:
                conn.execute("UPDATE prediction_records SET label_status = 'EVALUATED' WHERE id = ?", (pred_id,))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO observation_outcomes(
                        prediction_id, actual_temp_c, actual_precip_sum_mm, actual_rain,
                        observation_source, label_status, unavailable_reason, simulated_clock_utc, resolved_at_utc
                    ) VALUES (?, ?, ?, ?, ?, 'EVALUATED', NULL, ?, ?)
                    """,
                    (
                        pred_id,
                        float(actual_t),
                        float(actual_p) if actual_p is not None else None,
                        int(actual_r),
                        str(obs.get("observation_source") or "open_meteo_era5_legacy_2023_2024"),
                        clk.isoformat(),
                        now_iso,
                    ),
                )
                counts["evaluated"] += 1
            else:
                conn.execute("UPDATE prediction_records SET label_status = 'LABEL_UNAVAILABLE' WHERE id = ?", (pred_id,))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO observation_outcomes(
                        prediction_id, actual_temp_c, actual_precip_sum_mm, actual_rain,
                        observation_source, label_status, unavailable_reason, simulated_clock_utc, resolved_at_utc
                    ) VALUES (?, NULL, NULL, NULL, ?, 'LABEL_UNAVAILABLE', ?, ?, ?)
                    """,
                    (
                        pred_id,
                        str(obs.get("observation_source") or "open_meteo_era5_legacy_2023_2024"),
                        str(obs.get("unavailable_reason") or "observation_unavailable"),
                        clk.isoformat(),
                        now_iso,
                    ),
                )
                counts["unavailable"] += 1

    return counts
