"""Fixed 2015-2022 training baseline computation and loading for drift monitoring."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from earthcast.monitoring.contracts import (
    MONITORED_INPUT_FEATURES,
    SEASONS,
    month_to_season,
)

TRAIN_YEARS = tuple(range(2015, 2023))
RAW_LEGACY_DIR = Path("data/raw/antalya_era5_2015-01-01_2025-12-31")
DEFAULT_BASELINES_PATH = Path("artifacts/monitoring/training_baselines_v1.json")


def _feature_stats_and_bins(values: np.ndarray, *, max_reservoir: int = 1500, n_bins: int = 10) -> dict[str, Any]:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        raise ValueError("Cannot compute baseline stats for empty feature array.")
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(finite, quantiles).astype(float).tolist()
    # Ensure strictly non-decreasing edges; handle constant/zero-inflated features gracefully
    hist, _ = np.histogram(finite, bins=np.unique(edges) if len(np.unique(edges)) > 1 else n_bins)
    probs = (hist.astype(float) + 1e-6) / float(hist.sum() + 1e-6 * len(hist))
    if len(finite) > max_reservoir:
        idx = np.linspace(0, len(finite) - 1, max_reservoir, dtype=int)
        reservoir = finite[idx].astype(float).tolist()
    else:
        reservoir = finite.astype(float).tolist()
    return {
        "count": int(len(finite)),
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "q05": float(np.quantile(finite, 0.05)),
        "q25": float(np.quantile(finite, 0.25)),
        "q50": float(np.quantile(finite, 0.50)),
        "q75": float(np.quantile(finite, 0.75)),
        "q95": float(np.quantile(finite, 0.95)),
        "bin_edges": [float(x) for x in (np.unique(edges).tolist() if len(np.unique(edges)) > 1 else [float(np.min(finite)), float(np.max(finite)) + 1e-6])],
        "bin_probs": [float(p) for p in probs.tolist()],
        "sample_reservoir": [round(float(x), 5) for x in reservoir],
    }


def load_2015_2022_training_hourly(raw_dir: Path = RAW_LEGACY_DIR) -> pd.DataFrame:
    """Load strictly 2015-2022 training hourly legacy observations (never 2023/2024/2025)."""
    frames: list[pd.DataFrame] = []
    for yr in TRAIN_YEARS:
        p = raw_dir / f"{yr}-01-01_{yr}-12-31.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing 2015-2022 training raw JSON: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        hourly = raw["hourly"]
        df = pd.DataFrame(hourly)
        if pd.api.types.is_numeric_dtype(df["time"]):
            df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        else:
            df["timestamp"] = pd.to_datetime(df["time"], utc=True)
        frames.append(df)
    full = pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    # Guard strictly to <= 2022-12-31T23:00:00Z
    full = full.loc[full["timestamp"] <= pd.Timestamp("2022-12-31T23:00:00Z")].reset_index(drop=True)
    return full


def build_training_baselines(
    *,
    raw_dir: Path = RAW_LEGACY_DIR,
    output_path: Path = DEFAULT_BASELINES_PATH,
) -> dict[str, Any]:
    """Compute and persist fixed 2015-2022 global and seasonal training baselines."""
    df = load_2015_2022_training_hourly(raw_dir)
    df["season"] = df["timestamp"].dt.month.map(month_to_season)

    # Compute 24h target temperature and 24h cumulative rain binary for output reference baselines
    temp_24h = df["temperature_2m"].shift(-24)
    precip_arr = df["precipitation"].to_numpy(dtype=np.float64)
    rain_24h = np.full(len(df), np.nan, dtype=np.float64)
    for i in range(len(df) - 24):
        rain_24h[i] = 1.0 if float(np.sum(precip_arr[i + 1 : i + 25])) >= 1.0 else 0.0
    df["target_temp_24h_c"] = temp_24h
    df["target_rain_24h"] = rain_24h

    def _build_scope(sub: pd.DataFrame) -> dict[str, Any]:
        features: dict[str, Any] = {}
        for col in MONITORED_INPUT_FEATURES:
            features[col] = _feature_stats_and_bins(sub[col].to_numpy(dtype=np.float64))
        # Output baselines derived from 2015-2022 training target distributions
        features["pred_temp_c"] = _feature_stats_and_bins(sub["target_temp_24h_c"].to_numpy(dtype=np.float64))
        features["pred_rain_prob"] = _feature_stats_and_bins(sub["target_rain_24h"].to_numpy(dtype=np.float64))
        return {
            "row_count": int(len(sub)),
            "features": features,
        }

    scopes: dict[str, Any] = {"global": _build_scope(df)}
    for s in SEASONS:
        scopes[s] = _build_scope(df.loc[df["season"] == s])

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "baseline_id": "training_baselines_2015_2022_v1",
        "training_period": "2015-01-01T00:00:00Z..2022-12-31T23:00:00Z",
        "zero_2025_access": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(raw_dir),
        "scopes": scopes,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2)
    output_path.write_text(text, encoding="utf-8")
    payload["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return payload


def load_training_baselines(path: Path = DEFAULT_BASELINES_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Training baselines artifact not found: {path}")
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    data["sha256"] = hashlib.sha256(raw).hexdigest()
    return data
