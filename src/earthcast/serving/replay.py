"""Provider-independent historical replay loader strictly restricted to permitted 2023/2024 periods."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from earthcast.config import HOURLY_VARIABLES
from earthcast.serving.contracts import REQUIRED_HISTORY_HOURS
from earthcast.serving.errors import ReplayRangeError

PERMITTED_REPLAY_START = pd.Timestamp("2023-01-01T00:00:00Z")
PERMITTED_REPLAY_END = pd.Timestamp("2024-12-31T23:00:00Z")


def _load_raw_year_json(path: Path) -> pd.DataFrame:
    d = json.loads(path.read_text(encoding="utf-8"))
    h = d["hourly"]
    t_raw = h["time"]
    ts = (
        pd.to_datetime(t_raw, unit="s", utc=True)
        if len(t_raw) > 0 and isinstance(t_raw[0], (int, float))
        else pd.to_datetime(t_raw, utc=True, format="ISO8601")
    )
    df = pd.DataFrame({"timestamp": ts})
    for spec in HOURLY_VARIABLES:
        df[spec.api_name] = pd.to_numeric(h[spec.api_name], errors="raise").astype(np.float64)
    return df


class HistoricalReplayProvider:
    """Serve causal historical observations strictly from permitted 2023/2024 local stores (never 2025+)."""

    def __init__(self, data_root: Path = Path("data")) -> None:
        self.data_root = data_root
        self._legacy_df: pd.DataFrame | None = None
        self._regional_ts: pd.DatetimeIndex | None = None
        self._regional_weather: np.ndarray | None = None

    def is_available(self) -> bool:
        raw_dir = self.data_root / "raw" / "antalya_era5_2015-01-01_2025-12-31"
        zarr_p = self.data_root / "regional" / "era5_9x9_2015_2024.zarr"
        return (raw_dir / "2023-01-01_2023-12-31.json").exists() and (raw_dir / "2024-01-01_2024-12-31.json").exists() and zarr_p.exists()

    def _ensure_loaded(self) -> None:
        if self._legacy_df is not None and self._regional_ts is not None and self._regional_weather is not None:
            return
        raw_dir = self.data_root / "raw" / "antalya_era5_2015-01-01_2025-12-31"
        parts = [
            _load_raw_year_json(raw_dir / f"{yr}-01-01_{yr}-12-31.json")
            for yr in (2022, 2023, 2024)
            if (raw_dir / f"{yr}-01-01_{yr}-12-31.json").exists()
        ]
        if not parts:
            raise ReplayRangeError("Permitted 2023/2024 legacy replay files are not available.")
        leg = pd.concat(parts, ignore_index=True).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
        # Strictly exclude 2025+ from replay legacy buffer
        leg = leg.loc[leg["timestamp"] <= PERMITTED_REPLAY_END].reset_index(drop=True)
        self._legacy_df = leg

        zarr_p = self.data_root / "regional" / "era5_9x9_2015_2024.zarr"
        with xr.open_zarr(zarr_p, consolidated=True) as ds:
            ts = pd.DatetimeIndex(pd.to_datetime(ds["time"].values, utc=True))
            mask = ts <= PERMITTED_REPLAY_END
            self._regional_ts = ts[mask]
            self._regional_weather = np.asarray(ds["weather"].isel(time=mask).values, dtype=np.float32)

    def get_causal_inputs(self, forecast_origin_utc: str) -> dict[str, Any]:
        try:
            org = pd.Timestamp(forecast_origin_utc)
            if org.tzinfo is None:
                org = org.tz_localize("UTC")
            else:
                org = org.tz_convert("UTC")
        except Exception as exc:
            raise ReplayRangeError(f"Invalid replay forecast_origin_utc: {forecast_origin_utc!r}") from exc

        if org < PERMITTED_REPLAY_START or org > PERMITTED_REPLAY_END:
            raise ReplayRangeError(
                f"Replay origin {org.isoformat()} is outside permitted 2023-2024 range "
                f"[{PERMITTED_REPLAY_START.isoformat()} .. {PERMITTED_REPLAY_END.isoformat()}]. "
                "2025 holdout and 2026+ are strictly excluded."
            )

        self._ensure_loaded()
        assert self._legacy_df is not None and self._regional_ts is not None and self._regional_weather is not None

        # Causal slice strictly <= org (t-168..t -> 169 hours; 12h regional)
        leg_sub = self._legacy_df.loc[self._legacy_df["timestamp"] <= org].tail(REQUIRED_HISTORY_HOURS).copy()
        if len(leg_sub) < REQUIRED_HISTORY_HOURS:
            raise ReplayRangeError(f"Insufficient causal legacy history for replay origin {org.isoformat()}.")
        leg_rows = [
            {
                "timestamp_utc": pd.Timestamp(r["timestamp"]).isoformat(),
                **{k: float(r[k]) for k in leg_sub.columns if k != "timestamp"},
            }
            for _, r in leg_sub.iterrows()
        ]

        pos = int(self._regional_ts.get_indexer([org])[0])
        if pos < 11:
            raise ReplayRangeError(f"Insufficient causal regional history for replay origin {org.isoformat()}.")
        reg_ts = [t.isoformat() for t in self._regional_ts[pos - 11 : pos + 1]]
        reg_w = self._regional_weather[pos - 11 : pos + 1]

        return {
            "forecast_origin_utc": org.isoformat(),
            "legacy_rows": leg_rows,
            "regional_timestamps_utc": reg_ts,
            "regional_tensor": reg_w,
        }

    def get_optional_actual_observation(self, forecast_origin_utc: str) -> dict[str, Any] | None:
        """Separately look up historical 2023/2024 actuals ONLY when explicitly requested after inference."""
        org = pd.Timestamp(forecast_origin_utc).tz_convert("UTC")
        if org < PERMITTED_REPLAY_START or org > PERMITTED_REPLAY_END:
            return None
        pq = self.data_root / "prepared" / ("validation_24h.parquet" if org.year == 2023 else "test_24h.parquet")
        if not pq.exists():
            return None
        df = pd.read_parquet(pq, columns=["forecast_origin", "target_temperature_24h"])
        ts = pd.DatetimeIndex(pd.to_datetime(df["forecast_origin"], utc=True))
        m = ts == org
        if not bool(m.any()):
            return None
        return {"actual_temperature_24h_celsius": float(df.loc[m, "target_temperature_24h"].iloc[0])}
