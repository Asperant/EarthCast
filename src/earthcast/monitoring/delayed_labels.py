"""Delayed-label resolution workflow with simulated clock s, source isolation, and idempotency."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from earthcast.monitoring.contracts import HISTORICAL_REPLAY_MODES
from earthcast.serving.replay import HistoricalReplayProvider


def resolve_delayed_labels(
    conn: sqlite3.Connection,
    *,
    simulated_clock_utc: str,
    replay_provider: HistoricalReplayProvider | None = None,
    run_id: str | None = None,
    expected_model_release: str = "earthcast-v1.0.0",
) -> dict[str, int]:
    """
    Idempotently resolve PENDING prediction records whose target_valid_at_utc <= simulated_clock_utc.

    Strict source isolation:
    - Only records with source_provenance == 'verified_historical_replay' AND
      execution_mode in {'historical_replay', 'monitoring_replay'} AND matching model_release
      may attach historical ERA5 observations.
    - User-supplied unverified inputs and synthetic records are NEVER evaluated against
      unrelated historical ERA5 observations.
    """
    clk = pd.Timestamp(simulated_clock_utc)
    clk = clk.tz_localize("UTC") if clk.tzinfo is None else clk.tz_convert("UTC")
    provider = replay_provider or HistoricalReplayProvider()
    now_iso = datetime.now(timezone.utc).isoformat()

    sql = (
        "SELECT id, model_release, forecast_origin_utc, target_valid_at_utc, execution_mode, source_provenance "
        "FROM prediction_records WHERE label_status = 'PENDING'"
    )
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
                org_ts = pd.Timestamp(row["forecast_origin_utc"])
                org_ts = org_ts.tz_localize("UTC") if org_ts.tzinfo is None else org_ts.tz_convert("UTC")
                valid_ts = pd.Timestamp(row["target_valid_at_utc"])
                valid_ts = valid_ts.tz_localize("UTC") if valid_ts.tzinfo is None else valid_ts.tz_convert("UTC")
            except Exception:
                conn.execute("UPDATE prediction_records SET label_status = 'INVALID' WHERE id = ?", (pred_id,))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO observation_outcomes(
                        prediction_id, actual_temp_c, actual_precip_sum_mm, actual_rain,
                        observation_source, label_status, unavailable_reason, simulated_clock_utc, resolved_at_utc
                    ) VALUES (?, NULL, NULL, NULL, 'invalid_timestamp', 'INVALID', 'invalid_origin_or_target_timestamp', ?, ?)
                    """,
                    (pred_id, clk.isoformat(), now_iso),
                )
                counts["invalid"] += 1
                continue

            if valid_ts != org_ts + pd.Timedelta(hours=24):
                conn.execute("UPDATE prediction_records SET label_status = 'INVALID' WHERE id = ?", (pred_id,))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO observation_outcomes(
                        prediction_id, actual_temp_c, actual_precip_sum_mm, actual_rain,
                        observation_source, label_status, unavailable_reason, simulated_clock_utc, resolved_at_utc
                    ) VALUES (?, NULL, NULL, NULL, 'invalid_horizon', 'INVALID', 'target_valid_at_not_origin_plus_24h', ?, ?)
                    """,
                    (pred_id, clk.isoformat(), now_iso),
                )
                counts["invalid"] += 1
                continue

            if valid_ts > clk:
                counts["pending"] += 1
                continue

            # Source & release isolation: never attach ERA5 outcomes to unverified supplied or synthetic records
            if (
                row["source_provenance"] != "verified_historical_replay"
                or row["execution_mode"] not in HISTORICAL_REPLAY_MODES
                or row["model_release"] != expected_model_release
            ):
                conn.execute("UPDATE prediction_records SET label_status = 'LABEL_UNAVAILABLE' WHERE id = ?", (pred_id,))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO observation_outcomes(
                        prediction_id, actual_temp_c, actual_precip_sum_mm, actual_rain,
                        observation_source, label_status, unavailable_reason, simulated_clock_utc, resolved_at_utc
                    ) VALUES (?, NULL, NULL, NULL, 'source_isolated', 'LABEL_UNAVAILABLE', 'unverified_or_synthetic_source_excluded_from_historical_labels', ?, ?)
                    """,
                    (pred_id, clk.isoformat(), now_iso),
                )
                counts["unavailable"] += 1
                continue

            obs = provider.get_optional_actual_observation(row["forecast_origin_utc"])
            actual_t = obs.get("actual_temperature_24h_celsius")
            actual_p = obs.get("actual_precipitation_sum_24h_mm")
            actual_r = obs.get("actual_rain_24h")
            if actual_t is not None and actual_p is not None and actual_r is not None:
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
                        float(actual_p),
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
