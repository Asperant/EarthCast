"""Production ForecastService orchestrating bundle verification, startup loading, and inference."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch

from earthcast.models.logistic_regression import stable_sigmoid
from earthcast.regional.spatiotemporal import slice_spatiotemporal_windows
from earthcast.serving.bundles import LoadedProductionBundle, load_and_verify_bundle
from earthcast.serving.config import ServingConfig
from earthcast.serving.contracts import ForecastPayloadOutput, PRECIPITATION_FROZEN_THRESHOLD
from earthcast.serving.errors import InferenceExecutionError, ModelNotReadyError
from earthcast.serving.feature_builder import PreparedInferenceInputs, prepare_causal_features_for_origins, validate_antalya_region
from earthcast.serving.metrics import ACTIVE_INFERENCES, INFERENCE_DURATION_SECONDS, MODEL_READY
from earthcast.serving.model_manager import LoadedTorchModel, load_all_bundle_models
from earthcast.serving.preprocessing import FrozenBundlePreprocessor


@dataclass
class ForecastService:
    config: ServingConfig
    temperature_bundle: LoadedProductionBundle | None = None
    precipitation_bundle: LoadedProductionBundle | None = None
    preprocessor: FrozenBundlePreprocessor | None = None
    temp_models: dict[str, LoadedTorchModel] = field(default_factory=dict)
    precip_models: dict[str, LoadedTorchModel] = field(default_factory=dict)
    ready: bool = False
    startup_error: str | None = None
    cold_init_ms: float = 0.0

    def startup(self) -> None:
        """Verify bundles, load models once, run smoke inference, and set readiness."""
        t0 = time.perf_counter()
        try:
            torch.set_num_threads(self.config.cpu_threads)
            t_bundle = load_and_verify_bundle(self.config.model_root / "temperature", expected_target="temperature")
            p_bundle = load_and_verify_bundle(self.config.model_root / "precipitation", expected_target="precipitation")
            prep = FrozenBundlePreprocessor.from_bundle(p_bundle)
            t_mdls = load_all_bundle_models(t_bundle)
            p_mdls = load_all_bundle_models(p_bundle)

            self.temperature_bundle = t_bundle
            self.precipitation_bundle = p_bundle
            self.preprocessor = prep
            self.temp_models = t_mdls
            self.precip_models = p_mdls
            self._run_startup_smoke_check()
            self.ready = True
            self.startup_error = None
            MODEL_READY.set(1)
        except Exception as exc:
            self.ready = False
            self.startup_error = str(exc)
            MODEL_READY.set(0)
            raise
        finally:
            self.cold_init_ms = (time.perf_counter() - t0) * 1000.0

    def shutdown(self) -> None:
        self.ready = False
        MODEL_READY.set(0)

    def _run_startup_smoke_check(self) -> None:
        assert self.preprocessor is not None
        dummy_d140 = np.zeros((1, 140), dtype=np.float32)
        dummy_w = np.zeros((12, 11, 9, 9), dtype=np.float32)
        dummy_cal = np.zeros((12, 4), dtype=np.float32)
        dummy_pos = np.array([11], dtype=np.int64)
        prep_in = PreparedInferenceInputs(
            forecast_origins_utc=pd.DatetimeIndex([pd.Timestamp("2024-01-01T00:00:00Z")]),
            latest_observation_utc=pd.Timestamp("2024-01-01T00:00:00Z"),
            d140_std=dummy_d140,
            regional_weather_std=dummy_w,
            static_scaled=self.preprocessor.static_scaled,
            cal_hourly=dummy_cal,
            origin_pos=dummy_pos,
        )
        out = self._predict_prepared(prep_in, mode="startup_smoke")
        if not np.isfinite(out[0].temperature_celsius) or not (0.0 <= out[0].precipitation_probability <= 1.0):
            raise InferenceExecutionError("Startup smoke inference produced invalid values.")

    def predict_from_observations(
        self,
        *,
        legacy_rows: list[dict[str, Any]],
        regional_timestamps_utc: list[str],
        regional_tensor: Any,
        forecast_origins_utc: list[str],
        latitude: float | None = None,
        longitude: float | None = None,
        latitudes: list[float] | None = None,
        longitudes: list[float] | None = None,
        mode: str = "supplied_observations",
    ) -> list[ForecastPayloadOutput]:
        if not self.ready or self.preprocessor is None:
            raise ModelNotReadyError(f"Service is not ready: {self.startup_error or 'models not loaded'}")
        validate_antalya_region(latitude=latitude, longitude=longitude, latitudes=latitudes, longitudes=longitudes)

        t_prep0 = time.perf_counter()
        prep_in = prepare_causal_features_for_origins(
            preprocessor=self.preprocessor,
            legacy_rows=legacy_rows,
            regional_timestamps_utc=regional_timestamps_utc,
            regional_tensor=regional_tensor,
            forecast_origins_utc=forecast_origins_utc,
        )
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0
        return self._predict_prepared(prep_in, prep_ms=prep_ms, mode=mode)

    def _predict_prepared(
        self,
        prep_in: PreparedInferenceInputs,
        *,
        prep_ms: float = 0.0,
        mode: str = "supplied_observations",
    ) -> list[ForecastPayloadOutput]:
        assert self.temperature_bundle is not None and self.precipitation_bundle is not None
        t_man = self.temperature_bundle.bundle_manifest
        p_man = self.precipitation_bundle.bundle_manifest
        t_mid = str(t_man["model_id"])
        t_mdl = self.temp_models[t_mid]
        weights_map: dict[str, float] = {k: float(v) for k, v in p_man["ensemble_weights"].items()}
        thr = float(p_man.get("threshold_2023") if p_man.get("threshold_2023") is not None else PRECIPITATION_FROZEN_THRESHOLD)

        ACTIVE_INFERENCES.inc()
        try:
            with torch.inference_mode():
                # 1. Temperature inference (reg_t12_flat_140f_mlp)
                t_temp0 = time.perf_counter()
                x_sp1 = slice_spatiotemporal_windows(
                    prep_in.regional_weather_std,
                    prep_in.origin_pos,
                    1,
                    crop_size=9,
                    static_scaled=prep_in.static_scaled,
                    dtype=np.float32,
                )[:, 0]
                x_comb = np.concatenate([x_sp1.reshape(len(x_sp1), -1), prep_in.d140_std], axis=1)[:, :, None, None]
                raw_t = t_mdl.module(torch.from_numpy(x_comb)).numpy().reshape(-1).astype(np.float64)
                temp_c = raw_t * t_mdl.t_scale + t_mdl.t_mean
                temp_ms = (time.perf_counter() - t_temp0) * 1000.0
                INFERENCE_DURATION_SECONDS.labels(target="temperature", mode=mode).observe(temp_ms / 1000.0)

                # 2. Precipitation ensemble components (fail-closed if any component fails)
                t_prec0 = time.perf_counter()
                comp_probs: dict[str, np.ndarray] = {}
                comp_lat_ms: dict[str, float] = {}
                for cid, w in weights_map.items():
                    if cid not in self.precip_models:
                        raise InferenceExecutionError(f"Missing required precipitation ensemble component {cid}.")
                    c_mdl = self.precip_models[cid]
                    spec = c_mdl.config["spec"]
                    tc0 = time.perf_counter()
                    st_use = prep_in.static_scaled if spec.use_static else None
                    xb = torch.from_numpy(
                        slice_spatiotemporal_windows(
                            prep_in.regional_weather_std,
                            prep_in.origin_pos,
                            spec.lookback,
                            crop_size=spec.crop_size,
                            static_scaled=st_use,
                            dtype=np.float32,
                        )
                    )
                    cb = torch.from_numpy(prep_in.cal_hourly[prep_in.origin_pos]) if spec.use_calendar else None
                    if spec.arch_kind.startswith("hybrid_"):
                        logits = c_mdl.module(xb, torch.from_numpy(prep_in.d140_std), cb).numpy().reshape(-1)
                    else:
                        logits = c_mdl.module(xb, cb).numpy().reshape(-1)
                    probs = stable_sigmoid(logits.astype(np.float64))
                    if not np.all(np.isfinite(probs)):
                        raise InferenceExecutionError(f"Non-finite probability output from component {cid}.")
                    comp_probs[cid] = probs
                    comp_lat_ms[cid] = (time.perf_counter() - tc0) * 1000.0

                t_agg0 = time.perf_counter()
                ens_prob = np.zeros(len(prep_in.origin_pos), dtype=np.float64)
                for cid, w in weights_map.items():
                    ens_prob += w * comp_probs[cid]
                ens_prob = np.clip(ens_prob, 0.0, 1.0)
                agg_ms = (time.perf_counter() - t_agg0) * 1000.0
                prec_ms = (time.perf_counter() - t_prec0) * 1000.0
                INFERENCE_DURATION_SECONDS.labels(target="precipitation", mode=mode).observe(prec_ms / 1000.0)
        finally:
            ACTIVE_INFERENCES.dec()

        results: list[ForecastPayloadOutput] = []
        latest_iso = prep_in.latest_observation_utc.isoformat()
        for idx, org in enumerate(prep_in.forecast_origins_utc):
            valid_at = (org + pd.Timedelta(hours=24)).isoformat()
            int_start = (org + pd.Timedelta(hours=1)).isoformat()
            p_val = float(ens_prob[idx])
            results.append(
                ForecastPayloadOutput(
                    forecast_origin_utc=org.isoformat(),
                    temperature_valid_at_utc=valid_at,
                    temperature_celsius=float(temp_c[idx]),
                    precipitation_probability=p_val,
                    precipitation_threshold=thr,
                    predicted_rain=bool(p_val >= thr),
                    interval_start_utc=int_start,
                    interval_end_utc=valid_at,
                    component_probabilities={cid: float(arr[idx]) for cid, arr in comp_probs.items()},
                    temperature_latency_ms=temp_ms,
                    precipitation_latency_ms=prec_ms,
                    feature_prep_ms=prep_ms,
                    aggregation_ms=agg_ms,
                    component_latencies_ms=comp_lat_ms,
                    latest_observation_utc=latest_iso,
                )
            )
        return results
