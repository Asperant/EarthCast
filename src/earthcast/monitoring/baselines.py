"""Fixed 2015-2022 training baseline computation (actual frozen model predictions + input/target stats)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from earthcast.monitoring.contracts import (
    MONITORED_INPUT_FEATURES,
    SEASONS,
    month_to_season,
)
from earthcast.serving.config import ServingConfig
from earthcast.serving.contracts import CANONICAL_REGIONAL_CHANNELS
from earthcast.serving.predictor import ForecastService

TRAIN_YEARS = tuple(range(2015, 2023))
RAW_LEGACY_DIR = Path("data/raw/antalya_era5_2015-01-01_2025-12-31")
REGIONAL_ZARR_PATH = Path("data/regional/era5_9x9_2015_2024.zarr")
DEFAULT_BASELINES_PATH = Path("artifacts/monitoring/training_baselines_v1.json")
BASELINE_SCHEMA_VERSION = "2.1.0"
BASELINE_ID = "training_baselines_2015_2022_v2_diurnal"


def _feature_stats_and_bins(values: np.ndarray, *, max_reservoir: int = 1500, n_bins: int = 10) -> dict[str, Any]:
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        raise ValueError("Cannot compute baseline stats for empty feature array.")
    vmin = float(np.min(finite))
    vmax = float(np.max(finite))
    if np.isclose(vmin, vmax, atol=1e-12):
        bin_edges = [vmin - 0.5, vmax + 0.5]
        bin_probs = [1.0]
        is_constant = True
    else:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        raw_edges = np.unique(np.quantile(finite, quantiles).astype(np.float64))
        if len(raw_edges) < 2:
            bin_edges = [vmin - 0.5, vmax + 0.5]
            bin_probs = [1.0]
            is_constant = True
        else:
            hist, _ = np.histogram(finite, bins=raw_edges)
            probs = (hist.astype(np.float64) + 1e-6) / float(hist.sum() + 1e-6 * len(hist))
            bin_edges = [float(x) for x in raw_edges.tolist()]
            bin_probs = [float(p) for p in probs.tolist()]
            is_constant = False

    if len(bin_edges) != len(bin_probs) + 1:
        raise ValueError(f"Inconsistent histogram dimensions: {len(bin_edges)} edges vs {len(bin_probs)} probs.")

    if len(finite) > max_reservoir:
        idx = np.linspace(0, len(finite) - 1, max_reservoir, dtype=int)
        reservoir = finite[idx].astype(float).tolist()
    else:
        reservoir = finite.astype(float).tolist()

    return {
        "count": int(len(finite)),
        "is_constant": is_constant,
        "mean": float(np.mean(finite)),
        "std": float(np.std(finite)),
        "min": vmin,
        "max": vmax,
        "q05": float(np.quantile(finite, 0.05)),
        "q25": float(np.quantile(finite, 0.25)),
        "q50": float(np.quantile(finite, 0.50)),
        "q75": float(np.quantile(finite, 0.75)),
        "q95": float(np.quantile(finite, 0.95)),
        "bin_edges": bin_edges,
        "bin_probs": bin_probs,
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
        df = pd.DataFrame(raw["hourly"])
        if pd.api.types.is_numeric_dtype(df["time"]):
            df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        else:
            df["timestamp"] = pd.to_datetime(df["time"], utc=True)
        frames.append(df)
    full = pd.concat(frames, ignore_index=True).sort_values("timestamp").reset_index(drop=True)
    return full.loc[full["timestamp"] <= pd.Timestamp("2022-12-31T23:00:00Z")].reset_index(drop=True)


def _generate_training_predictions(
    legacy_df: pd.DataFrame,
    *,
    regional_zarr_path: Path = REGIONAL_ZARR_PATH,
    step_hours: int = 24,
    serving_config: ServingConfig | None = None,
) -> pd.DataFrame:
    """Run frozen production models on deterministic 2015-2022 causal training origins."""
    ds = xr.open_zarr(regional_zarr_path, consolidated=False)
    try:
        reg_ts = pd.to_datetime(ds["time"].values, utc=True)
        train_mask = reg_ts <= pd.Timestamp("2022-12-31T23:00:00Z")
        reg_ts_train = pd.DatetimeIndex(reg_ts[train_mask])
        chans = [str(c) for c in ds["channel"].values]
        if tuple(chans) != CANONICAL_REGIONAL_CHANNELS:
            raise ValueError(f"Unexpected regional channel ordering: {chans}")
        reg_weather = ds["weather"].isel(time=np.where(train_mask)[0]).values.astype(np.float32)
    finally:
        ds.close()

    leg_ts = pd.DatetimeIndex(legacy_df["timestamp"])
    leg_cols = [c for c in legacy_df.columns if c not in {"time", "timestamp", "season", "target_temp_24h_c", "target_rain_24h"}]
    leg_map = {ts: idx for idx, ts in enumerate(leg_ts)}
    reg_map = {ts: idx for idx, ts in enumerate(reg_ts_train)}

    # Sample every step_hours starting after 168h warmup (2015-01-08T12:00:00Z .. 2022-12-31T12:00:00Z)
    sample_origins = pd.date_range("2015-01-08T12:00:00Z", "2022-12-31T12:00:00Z", freq=f"{step_hours}h", tz="UTC")
    cfg = serving_config or ServingConfig(monitoring_enabled=False)
    svc = ForecastService(cfg)
    svc.startup()
    rows_out: list[dict[str, Any]] = []
    try:
        for org in sample_origins:
            l_idx = leg_map.get(org)
            r_idx = reg_map.get(org)
            if l_idx is None or r_idx is None or l_idx < 168 or r_idx < 11:
                continue
            leg_sub = legacy_df.iloc[l_idx - 168 : l_idx + 1]
            leg_rows = [
                {
                    "timestamp_utc": pd.Timestamp(r["timestamp"]).isoformat(),
                    **{k: float(r[k]) for k in leg_cols},
                }
                for _, r in leg_sub.iterrows()
            ]
            reg_ts_slice = [t.isoformat() for t in reg_ts_train[r_idx - 11 : r_idx + 1]]
            reg_tensor_slice = reg_weather[r_idx - 11 : r_idx + 1]
            out = svc.predict_from_observations(
                legacy_rows=leg_rows,
                regional_timestamps_utc=reg_ts_slice,
                regional_tensor=reg_tensor_slice,
                forecast_origins_utc=[org.isoformat()],
                mode="historical_replay",
            )[0]
            rows_out.append(
                {
                    "timestamp": org,
                    "season": month_to_season(int(org.month)),
                    "pred_temp_c": float(out.temperature_celsius),
                    "pred_rain_prob": float(out.precipitation_probability),
                }
            )
    finally:
        svc.shutdown()
    return pd.DataFrame(rows_out)


def build_training_baselines(
    *,
    raw_dir: Path = RAW_LEGACY_DIR,
    regional_zarr_path: Path = REGIONAL_ZARR_PATH,
    output_path: Path = DEFAULT_BASELINES_PATH,
    step_hours: int = 18,
    serving_config: ServingConfig | None = None,
) -> dict[str, Any]:
    """Compute and persist fixed 2015-2022 global and seasonal baselines from actual model predictions."""
    df = load_2015_2022_training_hourly(raw_dir)
    df["season"] = df["timestamp"].dt.month.map(month_to_season)

    # Target distributions preserved separately from prediction distributions
    temp_24h = df["temperature_2m"].shift(-24)
    precip_arr = df["precipitation"].to_numpy(dtype=np.float64)
    rain_24h = np.full(len(df), np.nan, dtype=np.float64)
    for i in range(len(df) - 24):
        rain_24h[i] = 1.0 if float(np.sum(precip_arr[i + 1 : i + 25])) >= 1.0 else 0.0
    df["target_temp_24h_c"] = temp_24h
    df["target_rain_24h"] = rain_24h

    pred_df = _generate_training_predictions(
        df,
        regional_zarr_path=regional_zarr_path,
        step_hours=step_hours,
        serving_config=serving_config,
    )

    def _build_scope(sub_in: pd.DataFrame, sub_pred: pd.DataFrame) -> dict[str, Any]:
        features: dict[str, Any] = {}
        for col in MONITORED_INPUT_FEATURES:
            features[col] = _feature_stats_and_bins(sub_in[col].to_numpy(dtype=np.float64))
        features["pred_temp_c"] = _feature_stats_and_bins(sub_pred["pred_temp_c"].to_numpy(dtype=np.float64))
        features["pred_rain_prob"] = _feature_stats_and_bins(sub_pred["pred_rain_prob"].to_numpy(dtype=np.float64))
        target_distributions = {
            "target_temp_24h_c": _feature_stats_and_bins(sub_in["target_temp_24h_c"].to_numpy(dtype=np.float64)),
            "target_rain_24h": _feature_stats_and_bins(sub_in["target_rain_24h"].to_numpy(dtype=np.float64)),
        }
        return {
            "row_count": int(len(sub_in)),
            "prediction_sample_count": int(len(sub_pred)),
            "features": features,
            "target_distributions": target_distributions,
        }

    scopes: dict[str, Any] = {"global": _build_scope(df, pred_df)}
    for s in SEASONS:
        scopes[s] = _build_scope(df.loc[df["season"] == s], pred_df.loc[pred_df["season"] == s])

    payload: dict[str, Any] = {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "baseline_id": BASELINE_ID,
        "model_release": "earthcast-v1.0.0",
        "prediction_baseline_source": "frozen_production_model_inference",
        "prediction_sample_step_hours": int(step_hours),
        "prediction_sample_count": int(len(pred_df)),
        "diurnal_hours_covered": sorted({int(t.hour) for t in pred_df["timestamp"]}),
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


def verify_training_baselines(data: dict[str, Any]) -> dict[str, Any]:
    """Verify baseline schema, prediction source provenance, and histogram dimensions."""
    if data.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported baseline schema_version: {data.get('schema_version')!r}")
    if data.get("prediction_baseline_source") != "frozen_production_model_inference":
        raise ValueError(
            "Invalid prediction_baseline_source: must be 'frozen_production_model_inference', "
            f"got {data.get('prediction_baseline_source')!r}"
        )
    if data.get("model_release") != "earthcast-v1.0.0":
        raise ValueError(f"Baseline model_release mismatch: {data.get('model_release')!r}")
    scopes = data.get("scopes") or {}
    for s in ("global", *SEASONS):
        if s not in scopes:
            raise ValueError(f"Missing baseline scope: {s}")
        feats = scopes[s].get("features") or {}
        for fname in (*MONITORED_INPUT_FEATURES, "pred_temp_c", "pred_rain_prob"):
            if fname not in feats:
                raise ValueError(f"Missing feature {fname} in baseline scope {s}")
            f = feats[fname]
            if len(f.get("bin_edges") or []) != len(f.get("bin_probs") or []) + 1:
                raise ValueError(f"Inconsistent histogram bin dimensions for {s}.{fname}")
    return data


def load_training_baselines(path: Path = DEFAULT_BASELINES_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Training baselines artifact not found: {path}")
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    verify_training_baselines(data)
    data["sha256"] = hashlib.sha256(raw).hexdigest()
    return data
