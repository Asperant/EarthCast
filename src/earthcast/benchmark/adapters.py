"""Unified inference adapters and pre-holdout reconstruction helpers for Tasks 03–15."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from earthcast.benchmark.contracts import ForecastResult
from earthcast.benchmark_registry import _sha256_file, _write_json
from earthcast.models.mlp import MLPClassifier, MLPRegressor
from earthcast.models.logistic_regression import stable_sigmoid
from earthcast.preprocessing import Standardizer
from earthcast.regional.spatiotemporal import slice_spatiotemporal_windows
from earthcast.regional.temporal import slice_causal_sequences
from earthcast.regional.windows import RegionalChannelNormalizer


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def reconstruct_pre_holdout_references(
    *,
    artifacts_root: Path,
    x140_train: np.ndarray,
    y_reg_train: np.ndarray,
    y_cls_train: np.ndarray,
    x140_dev: np.ndarray,
    y_cls_dev: np.ndarray,
    train_origins: np.ndarray,
    d140_cols: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically reconstruct unpersisted historical references strictly on 2015–2022 train."""
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import Ridge
    from earthcast.unsupervised_experiments import _select_best_threshold_dev

    out_dir = artifacts_root / "reconstructed"
    out_dir.mkdir(parents=True, exist_ok=True)
    reconstructed: dict[str, Any] = {}

    # 1. Pre-holdout Training Prevalence baseline (classification)
    prev_p = float(np.mean(y_cls_train))
    prev_path = out_dir / "cls_t05_prevalence.json"
    _write_json(prev_path, {"type": "TrainPrevalence", "prevalence": prev_p, "n_train": int(len(y_cls_train))})
    reconstructed["cls_t05_prevalence"] = {"path": str(prev_path), "sha256": _sha256_file(prev_path)}

    # 2. Pre-holdout Calendar (month, hour) empirical probability table (2015-2022 only)
    ts_tr = pd.DatetimeIndex(pd.to_datetime(train_origins, utc=True))
    cal_table = np.full((12, 24), prev_p, dtype=np.float64)
    for m in range(1, 13):
        for h in range(24):
            mask = (ts_tr.month == m) & (ts_tr.hour == h)
            if int(np.sum(mask)) > 0:
                cal_table[m - 1, h] = float(np.mean(y_cls_train[mask]))
    cal_path = out_dir / "cls_t05_calendar_prob.json"
    _write_json(cal_path, {"type": "TrainCalendarMonthHour", "table_12x24": cal_table.tolist(), "fallback": prev_p})
    reconstructed["cls_t05_calendar_prob"] = {"path": str(cal_path), "sha256": _sha256_file(cal_path)}

    # 3. Task 07 Ridge (alpha=0.01, 140F) reconstructed strictly on 2015-2022
    ridge_path = out_dir / "reg_t07_ridge_140f_reconstructed.json"
    ridge_meta = out_dir / "reg_t07_ridge_140f_reconstructed.meta.json"
    if not ridge_path.exists() or not ridge_meta.exists():
        std_r = Standardizer().fit(x140_train.astype(np.float64), feature_names=d140_cols)
        xs_tr = std_r.transform(x140_train.astype(np.float64))
        mdl_r = Ridge(alpha=0.01, random_state=seed)
        mdl_r.fit(xs_tr, y_reg_train.astype(np.float64))
        _write_json(
            ridge_path,
            {
                "type": "ReconstructedRidge",
                "alpha": 0.01,
                "coef": mdl_r.coef_.astype(float).tolist(),
                "intercept": float(mdl_r.intercept_),
                "standardizer_state": std_r.to_state(),
                "feature_names_in": list(d140_cols),
            },
        )
        _write_json(
            ridge_meta,
            {
                "model_id": "reg_t07_ridge_140f_reconstructed",
                "training_scope": f"2015-2022_n{len(y_reg_train)}",
                "reconstructed": True,
                "weights_sha256": _sha256_file(ridge_path),
            },
        )
    reconstructed["reg_t07_ridge_140f_reconstructed"] = {"path": str(ridge_path), "sha256": _sha256_file(ridge_path)}

    # 4. Task 07 ExtraTrees (140F) reconstructed strictly on 2015-2022 (bounded 150 trees)
    et_path = out_dir / "cls_t07_extratrees_140f_reconstructed.joblib"
    et_meta = out_dir / "cls_t07_extratrees_140f_reconstructed.meta.json"
    if not et_path.exists() or not et_meta.exists():
        mdl_et = ExtraTreesClassifier(
            n_estimators=150, max_depth=24, min_samples_leaf=4, max_features="sqrt", n_jobs=6, random_state=seed
        )
        mdl_et.fit(x140_train.astype(np.float32), y_cls_train.astype(np.int64))
        joblib.dump(mdl_et, et_path)
        dv_p = mdl_et.predict_proba(x140_dev.astype(np.float32))[:, 1]
        thr_et = float(_select_best_threshold_dev(y_cls_dev.astype(np.int64), dv_p))
        _write_json(
            et_meta,
            {
                "model_id": "cls_t07_extratrees_140f_reconstructed",
                "training_scope": f"2015-2022_n{len(y_cls_train)}",
                "threshold_2023": thr_et,
                "reconstructed": True,
                "weights_sha256": _sha256_file(et_path),
            },
        )
    reconstructed["cls_t07_extratrees_140f_reconstructed"] = {"path": str(et_path), "sha256": _sha256_file(et_path)}
    return reconstructed


def _build_t12_torch_model(cinfo: dict[str, Any], st_dict: dict[str, torch.Tensor]) -> tuple[torch.nn.Module, dict[str, Any]]:
    from earthcast.models.hybrid_cnn import TorchHybridCNNMLPNet
    from earthcast.models.spatial_cnn import TorchSpatialCNNNet

    is_hyb = cinfo.get("model_family") == "HybridCNN"
    is_flat_tab = cinfo.get("model_family") == "FlatPlusTabMLP"
    crop = int(cinfo.get("crop_size", 9))
    use_st = bool(cinfo.get("use_static", False))
    agg = str(cinfo.get("aggregation", "flatten"))
    c_in = 14 if use_st else 11
    tab_rep = cinfo.get("tabular_rep")
    act = str(cinfo.get("activation", "relu"))
    if is_flat_tab:
        in_dim = int(st_dict["head.0.weight"].shape[1])
        mdl = TorchSpatialCNNNet(
            in_dim, 1, 1, out_features=1, architecture="center_mlp", conv_channels=(), kernel_size=1,
            activation=act, use_batchnorm=bool(cinfo.get("use_batchnorm", False)), aggregation="flatten", head_hidden_dim=64, dropout_p=0.1,
        ).float()
        return mdl, {"kind": "flat_plus_tab", "crop": crop, "use_static": use_st, "tab_rep": tab_rep}
    if is_hyb:
        tab_dim = 19 if tab_rep == "B_19" else (87 if tab_rep == "C_87" else 140)
        mdl = TorchHybridCNNMLPNet(
            spatial_channels=c_in, spatial_height=crop, spatial_width=crop, tabular_features=tab_dim,
            out_features=1, spatial_architecture="norm_cnn", conv_channels=(16, 32), kernel_size=3,
            aggregation=agg, spatial_embed_dim=32, tabular_hidden_dims=(64, 32), fusion_hidden_dims=(32,),
            activation=act, use_batchnorm=bool(cinfo.get("use_batchnorm", True)), dropout_p=0.05,
        ).float()
        return mdl, {"kind": "hybrid", "crop": crop, "use_static": use_st, "tab_rep": tab_rep}
    mdl = TorchSpatialCNNNet(
        c_in, crop, crop, out_features=1, architecture=str(cinfo.get("architecture", "norm_cnn")),
        conv_channels=(16, 32), kernel_size=3, activation=act, use_batchnorm=bool(cinfo.get("use_batchnorm", True)),
        aggregation=agg, head_hidden_dim=32, dropout_p=0.05,
    ).float()
    return mdl, {"kind": "spatial", "crop": crop, "use_static": use_st, "tab_rep": None}


def _build_t13_torch_model(meta: dict[str, Any]) -> tuple[torch.nn.Module, dict[str, Any]]:
    from earthcast.recurrent_experiments import TemporalCandidateSpec, _build_torch_candidate_model

    mc = dict(meta["model_config"])
    rep_k = str(meta.get("representation") or mc.get("rep_key") or "center_plus_summary_37")
    tab_dim = mc.get("tab_dim")
    tab_rep = (
        mc.get("tabular_rep")
        or meta.get("tabular_rep")
        or ({19: "B_19", 87: "C_87", 140: "D_140"}.get(int(tab_dim)) if tab_dim is not None else None)
    )
    is_hybrid = bool(mc.get("is_hybrid", bool(tab_rep)))
    spec = TemporalCandidateSpec(
        candidate_id=str(meta["candidate_id"]),
        task=str(meta["task"]),
        model_family="HybridRecurrent" if is_hybrid else "Recurrent",
        cell_type=str(mc.get("cell_type", "gru")),
        representation=rep_k,
        lookback=int(mc.get("lookback", 24)),
        hidden_size=int(mc.get("hidden_size", 48)),
        num_layers=int(mc.get("num_layers", 1)),
        aggregation=str(mc.get("aggregation", "last_mean")),
        head_hidden_dim=mc.get("head_hidden_dim"),
        dropout_p=float(mc.get("dropout_p", 0.1)),
        use_layernorm=bool(mc.get("use_layernorm", True)),
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=512,
        max_epochs=1,
        patience=1,
        info_scope="temporal_24h",
        residual_target=("residual" in str(meta.get("architecture", "")) or "residual" in str(meta["candidate_id"])),
        tabular_rep=tab_rep,
        is_hybrid=is_hybrid,
        is_flat_mlp=bool(mc.get("is_flat_mlp", False)),
        is_summary_mlp=bool(mc.get("is_summary_mlp", False)),
    )
    mdl = _build_torch_candidate_model(spec, int(mc["f_dim"]), mc.get("tab_dim")).float()
    return mdl, {"rep_key": rep_k, "lookback": spec.lookback, "tabular_rep": tab_rep, "residual": spec.residual_target}


def _build_t14_torch_model(meta: dict[str, Any]) -> tuple[torch.nn.Module, dict[str, Any]]:
    from dataclasses import fields as dc_fields

    from earthcast.transformer_experiments import TransformerCandidateSpec, _build_torch_model_from_spec

    valid_keys = {f.name for f in dc_fields(TransformerCandidateSpec)}
    sd = {k: v for k, v in dict(meta["spec_dict"]).items() if k in valid_keys}
    spec = TransformerCandidateSpec(**sd)
    rep_dim_map = {
        "center_11": 11,
        "regional_summary_26": 26,
        "center_plus_summary_37": 37,
        "center_plus_summary_41_cal": 41,
        "spatial_pca_16": 16,
    }
    f_dim = rep_dim_map[spec.representation] + (4 if (spec.append_calendar and spec.representation != "center_plus_summary_41_cal") else 0)
    tab_dim = 19 if spec.tabular_rep == "B_19" else (87 if spec.tabular_rep == "C_87" else (140 if spec.tabular_rep == "D_140" else None))
    mdl = _build_torch_model_from_spec(spec, f_dim, tab_dim=tab_dim).float()
    return mdl, {"spec": spec}


def _build_t15_torch_model(meta: dict[str, Any]) -> tuple[torch.nn.Module, dict[str, Any]]:
    from dataclasses import fields as dc_fields

    from earthcast.spatiotemporal_experiments import SpatiotemporalCandidateSpec, _build_st_torch_model_from_spec

    valid_keys = {f.name for f in dc_fields(SpatiotemporalCandidateSpec)}
    sd = {k: v for k, v in dict(meta["spec_dict"]).items() if k in valid_keys}
    if isinstance(sd.get("seed_replicas"), list):
        sd["seed_replicas"] = tuple(sd["seed_replicas"])
    spec = SpatiotemporalCandidateSpec(**sd)
    tab_dim = 19 if spec.tabular_rep == "B_19" else (87 if spec.tabular_rep == "C_87" else (140 if spec.tabular_rep == "D_140" else None))
    mdl = _build_st_torch_model_from_spec(spec, tab_dim=tab_dim).float()
    return mdl, {"spec": spec}


def run_candidate_inference(
    cand: dict[str, Any],
    *,
    origins: np.ndarray,
    valid_timestamps: np.ndarray,
    legacy_temp_now: np.ndarray,
    x_tab_reps: dict[str, np.ndarray],
    x_raw_140_df: pd.DataFrame,
    temporal_reps: dict[str, np.ndarray],
    cal_hourly: np.ndarray,
    hourly_weather_std: np.ndarray,
    static_scaled: np.ndarray,
    origin_pos: np.ndarray,
    component_results: dict[str, ForecastResult] | None = None,
    batch_size: int = 512,
    measure_latency: bool = True,
) -> tuple[ForecastResult, dict[str, Any]]:
    """Run deterministic evaluation-only inference returning physical °C or [0, 1] probability."""
    mid = cand["model_id"]
    task = cand["task"]
    adap = cand["adapter_type"]
    thr = cand.get("threshold_2023")
    t_load0 = time.perf_counter()
    load_sec = 0.0
    infer_ms_batch = 0.0
    infer_ms_single = 0.0

    with torch.no_grad():
        if adap == "persistence_reg":
            preds = np.asarray(legacy_temp_now, dtype=np.float64).reshape(-1)
            load_sec = time.perf_counter() - t_load0
            t_i0 = time.perf_counter()
            _ = preds[:1]
            infer_ms_single = (time.perf_counter() - t_i0) * 1000.0
            infer_ms_batch = infer_ms_single

        elif adap == "climatology_reg":
            clim = _load_json(Path(cand["weights_path"]))
            # ClimatologyModel keys by (month, hour) or global mean
            table = clim.get("monthly_hourly_mean", {})
            gmean = float(clim.get("global_mean", 20.46))
            ts_v = pd.DatetimeIndex(pd.to_datetime(valid_timestamps, utc=True))
            load_sec = time.perf_counter() - t_load0
            t_i0 = time.perf_counter()
            preds = np.array(
                [float(table.get(f"{int(m)}:{int(h)}", table.get(f"({int(m)}, {int(h)})", gmean))) for m, h in zip(ts_v.month, ts_v.hour)],
                dtype=np.float64,
            )
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
            infer_ms_single = infer_ms_batch / 1000.0

        elif adap == "linear_json_reg":
            mdl_j = _load_json(Path(cand["weights_path"]))
            std_j = _load_json(Path(cand["extra"]["standardizer_path"]))
            std_obj = Standardizer.from_state(std_j)
            coef = np.asarray(mdl_j["coef"], dtype=np.float64).reshape(-1)
            inter = float(mdl_j["intercept"])
            load_sec = time.perf_counter() - t_load0
            f_cols = list(mdl_j.get("feature_names_in") or std_obj.feature_names_in_ or x_raw_140_df.columns)
            x_in = std_obj.transform(x_raw_140_df[f_cols].to_numpy(dtype=np.float64))
            t_i0 = time.perf_counter()
            preds = x_in @ coef + inter
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
            t_s0 = time.perf_counter()
            _ = x_in[:1] @ coef + inter
            infer_ms_single = (time.perf_counter() - t_s0) * 1000.0

        elif adap == "sklearn_joblib_or_npz_reg":
            mdl_j = _load_json(Path(cand["weights_path"]))
            std_obj = Standardizer.from_state(mdl_j["standardizer_state"])
            coef = np.asarray(mdl_j["coef"], dtype=np.float64).reshape(-1)
            inter = float(mdl_j["intercept"])
            load_sec = time.perf_counter() - t_load0
            x_in = std_obj.transform(x_raw_140_df[list(mdl_j["feature_names_in"])].to_numpy(dtype=np.float64))
            t_i0 = time.perf_counter()
            preds = x_in @ coef + inter
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
            t_s0 = time.perf_counter()
            _ = x_in[:1] @ coef + inter
            infer_ms_single = (time.perf_counter() - t_s0) * 1000.0

        elif adap == "catboost_reg":
            from catboost import CatBoostRegressor

            cb = CatBoostRegressor()
            cb.load_model(str(cand["weights_path"]))
            load_sec = time.perf_counter() - t_load0
            x_in = x_raw_140_df[list(cand["feature_ordering"])].to_numpy(dtype=np.float32)
            t_i0 = time.perf_counter()
            preds = np.asarray(cb.predict(x_in), dtype=np.float64).reshape(-1)
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
            t_s0 = time.perf_counter()
            _ = cb.predict(x_in[:1])
            infer_ms_single = (time.perf_counter() - t_s0) * 1000.0

        elif adap == "rain_persistence_cls":
            load_sec = time.perf_counter() - t_load0
            p24 = x_raw_140_df["precipitation_rolling_sum_24h"].to_numpy(dtype=np.float64)
            t_i0 = time.perf_counter()
            preds = np.clip(p24 / (p24 + 1.0), 0.01, 0.99)
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
            infer_ms_single = infer_ms_batch / 1000.0

        elif adap == "prevalence_cls":
            pay = _load_json(Path(cand["weights_path"]))
            load_sec = time.perf_counter() - t_load0
            t_i0 = time.perf_counter()
            preds = np.full(len(origins), float(pay["prevalence"]), dtype=np.float64)
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
            infer_ms_single = infer_ms_batch / 1000.0

        elif adap == "calendar_prob_cls":
            pay = _load_json(Path(cand["weights_path"]))
            tbl = np.asarray(pay["table_12x24"], dtype=np.float64)
            ts_o = pd.DatetimeIndex(pd.to_datetime(origins, utc=True))
            load_sec = time.perf_counter() - t_load0
            t_i0 = time.perf_counter()
            preds = tbl[ts_o.month.to_numpy() - 1, ts_o.hour.to_numpy()]
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
            infer_ms_single = infer_ms_batch / 1000.0

        elif adap == "linear_json_cls":
            mdl_j = _load_json(Path(cand["weights_path"]))
            std_obj = Standardizer.from_state(_load_json(Path(cand["extra"]["standardizer_path"])))
            coef = np.asarray(mdl_j["coef"], dtype=np.float64).reshape(-1)
            inter = float(mdl_j["intercept"])
            load_sec = time.perf_counter() - t_load0
            f_cols = list(mdl_j.get("feature_names_in") or std_obj.feature_names_in_ or x_raw_140_df.columns)
            x_in = std_obj.transform(x_raw_140_df[f_cols].to_numpy(dtype=np.float64))
            t_i0 = time.perf_counter()
            preds = stable_sigmoid(x_in @ coef + inter)
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
            t_s0 = time.perf_counter()
            _ = stable_sigmoid(x_in[:1] @ coef + inter)
            infer_ms_single = (time.perf_counter() - t_s0) * 1000.0

        elif adap == "lightgbm_txt_cls":
            import lightgbm as lgb

            booster = lgb.Booster(model_file=str(cand["weights_path"]))
            load_sec = time.perf_counter() - t_load0
            x_in = x_raw_140_df[list(cand["feature_ordering"])].to_numpy(dtype=np.float32)
            t_i0 = time.perf_counter()
            preds = np.clip(np.asarray(booster.predict(x_in), dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
            t_s0 = time.perf_counter()
            _ = booster.predict(x_in[:1])
            infer_ms_single = (time.perf_counter() - t_s0) * 1000.0

        elif adap == "sklearn_extratrees_cls":
            et = joblib.load(Path(cand["weights_path"]))
            load_sec = time.perf_counter() - t_load0
            x_in = x_raw_140_df[list(cand["feature_ordering"])].to_numpy(dtype=np.float32)
            t_i0 = time.perf_counter()
            preds = np.clip(et.predict_proba(x_in)[:, 1].astype(np.float64), 1e-6, 1.0 - 1e-6)
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
            t_s0 = time.perf_counter()
            _ = et.predict_proba(x_in[:1])
            infer_ms_single = (time.perf_counter() - t_s0) * 1000.0

        elif adap == "custom_mlp_npz":
            stem = Path(cand["weights_path"]).with_suffix("").with_suffix("")
            if task == "regression":
                mdl, meta = MLPRegressor.load_checkpoint(stem)
                x_raw_t = x_tab_reps[cand["input_representation"]].astype(np.float64)
                x_in = Standardizer.from_state(meta["input_standardizer_state"]).transform(x_raw_t) if meta.get("input_standardizer_state") is not None else x_raw_t
                load_sec = time.perf_counter() - t_load0
                t_i0 = time.perf_counter()
                preds = np.asarray(mdl.predict(x_in), dtype=np.float64).reshape(-1)
                infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
                t_s0 = time.perf_counter()
                _ = mdl.predict(x_in[:1])
                infer_ms_single = (time.perf_counter() - t_s0) * 1000.0
            else:
                mdl, meta = MLPClassifier.load_checkpoint(stem)
                x_raw_t = x_tab_reps[cand["input_representation"]].astype(np.float64)
                x_in = Standardizer.from_state(meta["input_standardizer_state"]).transform(x_raw_t) if meta.get("input_standardizer_state") is not None else x_raw_t
                load_sec = time.perf_counter() - t_load0
                t_i0 = time.perf_counter()
                preds = np.clip(np.asarray(mdl.predict_proba(x_in), dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
                infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(preds)) * 1000.0
                t_s0 = time.perf_counter()
                _ = mdl.predict_proba(x_in[:1])
                infer_ms_single = (time.perf_counter() - t_s0) * 1000.0

        elif adap == "torch_spatial_cnn":
            meta = _load_json(Path(cand["metadata_path"]))
            st_dict = torch.load(Path(cand["weights_path"]), map_location="cpu", weights_only=True)
            cinfo = cand["extra"]["t12_manifest_entry"]
            mdl, cfg = _build_t12_torch_model(cinfo, st_dict)
            mdl.load_state_dict(st_dict)
            mdl.eval()
            load_sec = time.perf_counter() - t_load0
            t_mean = float(meta.get("t_mean", 0.0))
            t_scale = float(meta.get("t_scale", 1.0))
            st_use = static_scaled if cfg["use_static"] else None
            x_sp = slice_spatiotemporal_windows(
                hourly_weather_std, origin_pos, 1, crop_size=cfg["crop"], static_scaled=st_use, dtype=np.float32
            )[:, 0]  # (N, C, H, W)
            out_chunks: list[np.ndarray] = []
            t_i0 = time.perf_counter()
            if cfg["kind"] == "flat_plus_tab":
                x_comb = np.concatenate(
                    [x_sp.reshape(len(x_sp), -1), x_tab_reps[cfg["tab_rep"]].astype(np.float32)], axis=1
                )[:, :, None, None]
                for i0 in range(0, len(x_comb), batch_size):
                    xb = torch.from_numpy(x_comb[i0 : i0 + batch_size])
                    out_chunks.append(mdl(xb).numpy().reshape(-1))
                infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(x_comb)) * 1000.0
                t_s0 = time.perf_counter()
                _ = mdl(torch.from_numpy(x_comb[:1]))
                infer_ms_single = (time.perf_counter() - t_s0) * 1000.0
            elif cfg["kind"] == "hybrid":
                x_tb = x_tab_reps[cfg["tab_rep"]].astype(np.float32)
                for i0 in range(0, len(x_sp), batch_size):
                    out_chunks.append(mdl(torch.from_numpy(x_sp[i0 : i0 + batch_size]), torch.from_numpy(x_tb[i0 : i0 + batch_size])).numpy().reshape(-1))
                infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(x_sp)) * 1000.0
                t_s0 = time.perf_counter()
                _ = mdl(torch.from_numpy(x_sp[:1]), torch.from_numpy(x_tb[:1]))
                infer_ms_single = (time.perf_counter() - t_s0) * 1000.0
            else:
                for i0 in range(0, len(x_sp), batch_size):
                    out_chunks.append(mdl(torch.from_numpy(x_sp[i0 : i0 + batch_size])).numpy().reshape(-1))
                infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(x_sp)) * 1000.0
                t_s0 = time.perf_counter()
                _ = mdl(torch.from_numpy(x_sp[:1]))
                infer_ms_single = (time.perf_counter() - t_s0) * 1000.0
            raw = np.concatenate(out_chunks).astype(np.float64)
            preds = (raw * t_scale + t_mean) if task == "regression" else stable_sigmoid(raw)

        elif adap == "torch_recurrent":
            meta = _load_json(Path(cand["metadata_path"]))
            st_dict = torch.load(Path(cand["weights_path"]), map_location="cpu", weights_only=True)
            mdl, cfg = _build_t13_torch_model(meta)
            mdl.load_state_dict(st_dict)
            mdl.eval()
            load_sec = time.perf_counter() - t_load0
            t_mean = float(meta.get("t_mean", 0.0))
            t_scale = float(meta.get("t_scale", 1.0))
            src = temporal_reps[cfg["rep_key"]]
            out_chunks = []
            t_i0 = time.perf_counter()
            x_tb = x_tab_reps[cfg["tabular_rep"]].astype(np.float32) if cfg["tabular_rep"] else None
            for i0 in range(0, len(origin_pos), batch_size):
                xs = torch.from_numpy(slice_causal_sequences(src, origin_pos[i0 : i0 + batch_size], cfg["lookback"], dtype=np.float32))
                if x_tb is not None:
                    out_chunks.append(mdl(xs, torch.from_numpy(x_tb[i0 : i0 + batch_size])).numpy().reshape(-1))
                else:
                    out_chunks.append(mdl(xs).numpy().reshape(-1))
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(origin_pos)) * 1000.0
            if measure_latency:
                xs1 = torch.from_numpy(slice_causal_sequences(src, origin_pos[:1], cfg["lookback"], dtype=np.float32))
                t_s0 = time.perf_counter()
                _ = mdl(xs1, torch.from_numpy(x_tb[:1])) if x_tb is not None else mdl(xs1)
                infer_ms_single = (time.perf_counter() - t_s0) * 1000.0
            raw = np.concatenate(out_chunks).astype(np.float64)
            if task == "regression":
                preds = raw * t_scale + t_mean + (legacy_temp_now if cfg["residual"] else 0.0)
            else:
                preds = stable_sigmoid(raw)

        elif adap == "torch_transformer":
            meta = _load_json(Path(cand["metadata_path"]))
            st_dict = torch.load(Path(cand["weights_path"]), map_location="cpu", weights_only=True)
            mdl, cfg = _build_t14_torch_model(meta)
            mdl.load_state_dict(st_dict)
            mdl.eval()
            load_sec = time.perf_counter() - t_load0
            t_mean = float(meta.get("t_mean", 0.0))
            t_scale = float(meta.get("t_scale", 1.0))
            spec = cfg["spec"]
            use_cal = bool(spec.append_calendar or spec.representation == "center_plus_summary_41_cal")
            base_rep = "center_plus_summary_37" if spec.representation == "center_plus_summary_41_cal" else spec.representation
            src = temporal_reps[base_rep]
            x_tb = x_tab_reps[spec.tabular_rep].astype(np.float32) if spec.tabular_rep else None
            out_chunks = []
            t_i0 = time.perf_counter()
            for i0 in range(0, len(origin_pos), batch_size):
                p_b = origin_pos[i0 : i0 + batch_size]
                xs_np = slice_causal_sequences(src, p_b, spec.lookback, dtype=np.float32)
                if use_cal:
                    cal_w = slice_causal_sequences(cal_hourly, p_b, spec.lookback, dtype=np.float32)
                    xs_np = np.concatenate([xs_np, cal_w], axis=2)
                xs = torch.from_numpy(xs_np)
                if x_tb is not None:
                    out_chunks.append(mdl(xs, torch.from_numpy(x_tb[i0 : i0 + batch_size])).numpy().reshape(-1))
                else:
                    out_chunks.append(mdl(xs).numpy().reshape(-1))
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(origin_pos)) * 1000.0
            if measure_latency:
                p1 = origin_pos[:1]
                xs1 = slice_causal_sequences(src, p1, spec.lookback, dtype=np.float32)
                if use_cal:
                    xs1 = np.concatenate([xs1, slice_causal_sequences(cal_hourly, p1, spec.lookback, dtype=np.float32)], axis=2)
                t_s0 = time.perf_counter()
                _ = mdl(torch.from_numpy(xs1), torch.from_numpy(x_tb[:1])) if x_tb is not None else mdl(torch.from_numpy(xs1))
                infer_ms_single = (time.perf_counter() - t_s0) * 1000.0
            raw = np.concatenate(out_chunks).astype(np.float64)
            if task == "regression":
                preds = raw * t_scale + t_mean + (legacy_temp_now if spec.residual_target else 0.0)
            else:
                preds = stable_sigmoid(raw)

        elif adap == "torch_spatiotemporal":
            meta = _load_json(Path(cand["metadata_path"]))
            st_dict = torch.load(Path(cand["weights_path"]), map_location="cpu", weights_only=True)
            mdl, cfg = _build_t15_torch_model(meta)
            mdl.load_state_dict(st_dict)
            mdl.eval()
            load_sec = time.perf_counter() - t_load0
            t_mean = float(meta.get("t_mean", 0.0))
            t_scale = float(meta.get("t_scale", 1.0))
            spec = cfg["spec"]
            st_use = static_scaled if spec.use_static else None
            x_tb = x_tab_reps[spec.tabular_rep].astype(np.float32) if spec.tabular_rep else None
            x_cal = cal_hourly[origin_pos].astype(np.float32) if spec.use_calendar else None
            out_chunks = []
            t_i0 = time.perf_counter()
            for i0 in range(0, len(origin_pos), batch_size):
                p_b = origin_pos[i0 : i0 + batch_size]
                xb = torch.from_numpy(slice_spatiotemporal_windows(hourly_weather_std, p_b, spec.lookback, crop_size=spec.crop_size, static_scaled=st_use, dtype=np.float32))
                cb = torch.from_numpy(x_cal[i0 : i0 + batch_size]) if x_cal is not None else None
                if spec.arch_kind.startswith("hybrid_"):
                    assert x_tb is not None
                    out_chunks.append(mdl(xb, torch.from_numpy(x_tb[i0 : i0 + batch_size]), cb).numpy().reshape(-1))
                elif spec.arch_kind in ("conv3d", "convlstm"):
                    out_chunks.append(mdl(xb).numpy().reshape(-1))
                else:
                    out_chunks.append(mdl(xb, cb).numpy().reshape(-1))
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(origin_pos)) * 1000.0
            if measure_latency:
                xb1 = torch.from_numpy(slice_spatiotemporal_windows(hourly_weather_std, origin_pos[:1], spec.lookback, crop_size=spec.crop_size, static_scaled=st_use, dtype=np.float32))
                cb1 = torch.from_numpy(x_cal[:1]) if x_cal is not None else None
                t_s0 = time.perf_counter()
                if spec.arch_kind.startswith("hybrid_"):
                    _ = mdl(xb1, torch.from_numpy(x_tb[:1]), cb1)
                elif spec.arch_kind in ("conv3d", "convlstm"):
                    _ = mdl(xb1)
                else:
                    _ = mdl(xb1, cb1)
                infer_ms_single = (time.perf_counter() - t_s0) * 1000.0
            raw = np.concatenate(out_chunks).astype(np.float64)
            if task == "regression":
                preds = raw * t_scale + t_mean + (legacy_temp_now if spec.residual_target else 0.0)
            else:
                preds = stable_sigmoid(raw)

        elif adap == "frozen_ensemble":
            assert component_results is not None
            members = list(cand["ensemble_members"])
            weights = dict(cand["ensemble_weights"])
            space = str(cand.get("ensemble_space", "mean"))
            load_sec = time.perf_counter() - t_load0
            t_i0 = time.perf_counter()
            if task == "regression":
                preds = np.zeros(len(origins), dtype=np.float64)
                for m in members:
                    preds += float(weights[m]) * np.asarray(component_results[m].predictions, dtype=np.float64)
            else:
                if space == "logit":
                    acc = np.zeros(len(origins), dtype=np.float64)
                    for m in members:
                        p = np.clip(np.asarray(component_results[m].predictions, dtype=np.float64), 1e-6, 1.0 - 1e-6)
                        acc += float(weights[m]) * np.log(p / (1.0 - p))
                    preds = stable_sigmoid(acc)
                else:
                    acc = np.zeros(len(origins), dtype=np.float64)
                    for m in members:
                        p = np.clip(np.asarray(component_results[m].predictions, dtype=np.float64), 1e-6, 1.0 - 1e-6)
                        acc += float(weights[m]) * p
                    preds = np.clip(acc, 1e-6, 1.0 - 1e-6)
            infer_ms_batch = (time.perf_counter() - t_i0) * 1000.0 / max(1, len(origins)) * 1000.0
            infer_ms_single = infer_ms_batch / 1000.0
        else:
            raise ValueError(f"Unsupported adapter_type={adap!r}")

    decisions = (preds >= float(thr)).astype(np.int64) if (task == "classification" and thr is not None) else None
    res = ForecastResult(
        model_id=mid,
        task=task,
        origins=origins,
        valid_timestamps=valid_timestamps,
        horizon_hours=24,
        predictions=preds,
        decisions=decisions,
        input_identity=cand["input_representation"],
        artifact_identity=str(cand.get("weights_sha256") or ""),
    )
    perf = {
        "model_id": mid,
        "load_sec": float(load_sec),
        "infer_ms_per_1k": float(infer_ms_batch),
        "infer_ms_single": float(infer_ms_single),
    }
    return res, perf
