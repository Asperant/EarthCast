"""Task 16 portable production bundle export, standalone bundle verification, 31-figure suite, and reports."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from earthcast.benchmark.contracts import TASK16_PRODUCTION_DIR, TASK16_REPORTS_DIR
from earthcast.benchmark_registry import _sha256_file, _write_json

TASK16_FIGURE_FILES: tuple[str, ...] = (
    "01_earthcast_complete_architecture.png",
    "02_model_family_development_timeline.png",
    "03_final_temporal_split_protocol.png",
    "04_holdout_data_coverage.png",
    "05_candidate_reproduction_accuracy.png",
    "06_pre_holdout_temperature_selection.png",
    "07_pre_holdout_precipitation_selection.png",
    "08_final_temperature_leaderboard.png",
    "09_final_precipitation_leaderboard.png",
    "10_primary_vs_challenger_temperature.png",
    "11_primary_vs_challenger_precipitation.png",
    "12_generalization_across_years.png",
    "13_temperature_forecast_timeseries.png",
    "14_temperature_error_distribution.png",
    "15_temperature_monthly_performance.png",
    "16_temperature_seasonal_performance.png",
    "17_precipitation_pr_curves.png",
    "18_precipitation_roc_curves.png",
    "19_probability_reliability.png",
    "20_precipitation_confusion_matrices.png",
    "21_precipitation_monthly_performance.png",
    "22_summer_precipitation_performance.png",
    "23_precipitation_intensity_performance.png",
    "24_weather_regime_performance.png",
    "25_distribution_shift_diagnostics.png",
    "26_calibration_drift.png",
    "27_paired_bootstrap_uncertainty.png",
    "28_inference_latency_comparison.png",
    "29_model_memory_and_size.png",
    "30_accuracy_efficiency_pareto.png",
    "31_final_model_selection_summary.png",
)


def _copy_model_artifact_into_bundle(cinfo: dict[str, Any], model_dir: Path) -> list[str]:
    copied: list[str] = []
    wp = Path(cinfo["weights_path"])
    mp = Path(cinfo["metadata_path"])
    sub = model_dir / cinfo["model_id"]
    sub.mkdir(parents=True, exist_ok=True)
    if wp.exists():
        dst_w = sub / wp.name
        shutil.copy2(wp, dst_w)
        copied.append(str(dst_w))
    if mp.exists():
        dst_m = sub / mp.name
        shutil.copy2(mp, dst_m)
        copied.append(str(dst_m))
    return copied


def export_production_bundles(
    *,
    reports_dir: Path = TASK16_REPORTS_DIR,
    production_dir: Path = TASK16_PRODUCTION_DIR,
) -> dict[str, Any]:
    """Export portable, self-contained, checksum-verified inference bundles for primary models."""
    import pandas as pd
    import sklearn
    import torch

    from earthcast.regional.config import CANONICAL_DYNAMIC_CHANNELS
    from earthcast.regional.grid import RegionalGridConfig
    STATIC_FEATURE_NAMES = ("relative_latitude", "relative_longitude", "scaled_elevation")

    manifest = json.loads((reports_dir / "frozen-holdout-manifest.json").read_text(encoding="utf-8"))
    prod_dec = json.loads((reports_dir / "production-model-decision.json").read_text(encoding="utf-8"))
    prep_src = Path("artifacts/modeling/task15/preprocessing_state.json")
    cal_src = Path("artifacts/modeling/task15/calibrator_bundle.json")
    static_src = Path("data/regional/spatiotemporal_cache/static_scaled.npy")
    m12_p = Path("reports/modeling/task12/frozen-selection-manifest.json")
    m12_cands = json.loads(m12_p.read_text(encoding="utf-8")).get("candidates", {}) if m12_p.exists() else {}

    prep_data = json.loads(prep_src.read_text(encoding="utf-8"))
    d140_cols = list(prep_data["tabular"]["sc140"]["feature_names_in"])
    b19_cols = list(prep_data["tabular"]["sc19"]["feature_names_in"])
    c87_cols = list(prep_data["tabular"]["sc87"]["feature_names_in"])
    grid = RegionalGridConfig()

    bundle_summary: dict[str, Any] = {}
    for target_key, mid in (
        ("temperature", manifest["primary_temperature_model"]),
        ("precipitation", manifest["primary_precipitation_model"]),
    ):
        bdir = production_dir / target_key
        if bdir.exists():
            shutil.rmtree(bdir)
        (bdir / "model").mkdir(parents=True, exist_ok=True)
        (bdir / "preprocessing").mkdir(parents=True, exist_ok=True)

        cinfo = manifest["candidates"][mid]
        dep_ids = list(cinfo.get("ensemble_members") or [])
        all_ids = [mid] + dep_ids if cinfo["adapter_type"] != "frozen_ensemble" else dep_ids
        comp_manifests: dict[str, Any] = {}
        for dep in all_ids:
            dep_info = manifest["candidates"][dep]
            _copy_model_artifact_into_bundle(dep_info, bdir / "model")
            dep_meta = json.loads(Path(dep_info["metadata_path"]).read_text(encoding="utf-8"))
            spec_d = dep_meta.get("spec_dict", {}) if isinstance(dep_meta.get("spec_dict"), dict) else {}
            lb_hrs = int(dep_info.get("lookback_hours") or spec_d.get("lookback") or (12 if dep_info["original_task"] == "task15" else 1))
            t12_entry = m12_cands.get(dep_info["original_model_id"]) if dep_info["original_task"] == "task12" else None
            arch_spec = {
                "model_id": dep,
                "original_task": dep_info["original_task"],
                "original_model_id": dep_info["original_model_id"],
                "adapter_type": dep_info["adapter_type"],
                "architecture_family": dep_info.get("architecture_family"),
                "lookback_hours": lb_hrs,
                "crop_size": int(dep_info.get("crop_size") or spec_d.get("crop_size") or (t12_entry or {}).get("crop_size") or 9),
                "use_static": bool(dep_info.get("use_static") if dep_info.get("use_static") is not None else spec_d.get("use_static", (t12_entry or {}).get("use_static", False))),
                "tabular_rep": dep_info.get("tabular_rep") or spec_d.get("tabular_rep") or (t12_entry or {}).get("tabular_rep"),
                "target_transform": {
                    "t_mean": float(dep_meta.get("t_mean", 0.0)),
                    "t_scale": float(dep_meta.get("t_scale", 1.0)),
                    "residual_target": False,
                },
                "t12_manifest_entry": t12_entry,
                "weights_file": Path(dep_info["weights_path"]).name,
                "metadata_file": Path(dep_info["metadata_path"]).name,
                "weights_sha256": dep_info["weights_sha256"],
                "metadata_sha256": dep_info["metadata_sha256"],
                "original_training_source_commit": dep_info.get("original_training_source_commit"),
            }
            _write_json(bdir / "model" / dep / "architecture_spec.json", arch_spec)
            comp_manifests[dep] = {
                "weights_sha256": dep_info["weights_sha256"],
                "metadata_sha256": dep_info["metadata_sha256"],
                "input_representation": dep_info.get("input_representation"),
                "lookback_hours": lb_hrs,
                "original_training_source_commit": dep_info.get("original_training_source_commit"),
            }

        shutil.copy2(prep_src, bdir / "preprocessing" / prep_src.name)
        if static_src.exists():
            shutil.copy2(static_src, bdir / "preprocessing" / "static_scaled.npy")
        if target_key == "precipitation" and cal_src.exists():
            shutil.copy2(cal_src, bdir / "preprocessing" / cal_src.name)

        _write_json(
            bdir / "preprocessing" / "feature_ordering.json",
            {
                "dynamic_channels_11": list(CANONICAL_DYNAMIC_CHANNELS),
                "static_channels_3": list(STATIC_FEATURE_NAMES),
                "calendar_features_4": ["hour_sin", "hour_cos", "doy_sin", "doy_cos"],
                "tabular_B_19": b19_cols,
                "tabular_C_87": c87_cols,
                "tabular_D_140": d140_cols,
            },
        )
        _write_json(
            bdir / "preprocessing" / "static_geographical_metadata.json",
            {
                "location_name": "Antalya",
                "center_latitude": grid.center_lat,
                "center_longitude": grid.center_lon,
                "grid_height": grid.grid_height,
                "grid_width": grid.grid_width,
                "spacing_deg": grid.lat_spacing,
                "latitudes_north_to_south": [float(v) for v in grid.latitudes],
                "longitudes_west_to_east": [float(v) for v in grid.longitudes],
                "static_channels": list(STATIC_FEATURE_NAMES),
            },
        )

        in_schema = {
            "target": target_key,
            "model_id": mid,
            "required_history_hours": 169,
            "max_lag_hours": 168,
            "required_sources": ["legacy_single_cell_169h", "regional_era5_9x9_12h", "static_3x9x9"]
            if target_key == "precipitation"
            else ["legacy_single_cell_169h", "regional_era5_9x9_1h", "static_3x9x9"],
            "dynamic_channels": list(CANONICAL_DYNAMIC_CHANNELS),
            "static_channels": list(STATIC_FEATURE_NAMES),
            "spatial_grid": [9, 9],
            "horizon_hours": 24,
        }
        out_schema = {
            "target": target_key,
            "units": "celsius" if target_key == "temperature" else "probability_[0,1]",
            "frozen_threshold_2023": cinfo.get("threshold_2023"),
            "accumulation_threshold_mm": 1.0 if target_key == "precipitation" else None,
        }
        b_manifest = {
            "bundle_version": "earthcast_prod_bundle_v1",
            "model_release": "earthcast-v1.0.0",
            "model_id": mid,
            "task": cinfo["task"],
            "adapter_type": cinfo["adapter_type"],
            "ensemble_members": cinfo.get("ensemble_members"),
            "ensemble_weights": cinfo.get("ensemble_weights"),
            "ensemble_space": cinfo.get("ensemble_space"),
            "threshold_2023": cinfo.get("threshold_2023"),
            "component_manifests": comp_manifests,
            "required_history_hours": 169,
            "original_training_source_commit": cinfo.get("original_training_source_commit"),
            "frozen_manifest_sha256": (reports_dir / "frozen-holdout-manifest.sha256").read_text(encoding="utf-8").strip(),
            "production_decision": prod_dec[f"{target_key}_production_candidate"],
            "versions": {
                "python": "3.10.12",
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
                "torch": torch.__version__,
            },
        }
        _write_json(bdir / "input-schema.json", in_schema)
        _write_json(bdir / "output-schema.json", out_schema)
        _write_json(bdir / "bundle-manifest.json", b_manifest)

        # Compute SHA-256 checksums for every file inside bundle
        checksums: dict[str, str] = {}
        for fpath in sorted(bdir.rglob("*")):
            if fpath.is_file() and fpath.name != "checksums.json":
                checksums[fpath.relative_to(bdir).as_posix()] = _sha256_file(fpath)
        _write_json(bdir / "checksums.json", checksums)
        bundle_summary[target_key] = {
            "bundle_dir": str(bdir),
            "model_id": mid,
            "file_count": len(checksums),
            "checksums_sha256": _sha256_file(bdir / "checksums.json"),
        }

    _write_json(reports_dir / "production-bundle-manifest.json", bundle_summary)
    return bundle_summary


def verify_production_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Verify every SHA-256, symlink absence, and safe relative path inside a portable production bundle; fail closed."""
    if bundle_dir.is_symlink():
        raise ValueError(f"Symlink bundle directory is not permitted: {bundle_dir}")
    b_root = bundle_dir.resolve()
    chk_p = b_root / "checksums.json"
    if not chk_p.exists() or chk_p.is_symlink():
        raise FileNotFoundError(f"Missing or symlink checksums.json in bundle {bundle_dir}")
    checksums = json.loads(chk_p.read_text(encoding="utf-8"))
    if not isinstance(checksums, dict) or not checksums:
        raise ValueError(f"Invalid or empty checksums.json in {bundle_dir}")
    for rel, exp_sha in checksums.items():
        rel_p = Path(rel)
        if rel_p.is_absolute() or ".." in rel_p.parts:
            raise ValueError(f"Unsafe relative path in bundle checksums: {rel!r}")
        raw_fp = b_root / rel_p
        if raw_fp.is_symlink():
            raise ValueError(f"Symlink file not permitted in bundle: {rel!r}")
        fp = raw_fp.resolve()
        try:
            fp.relative_to(b_root)
        except ValueError as exc:
            raise ValueError(f"Path traversal detected in bundle: {rel!r}") from exc
        if not fp.exists() or not fp.is_file():
            raise FileNotFoundError(f"Missing bundle file {fp}")
        act = _sha256_file(fp)
        if act != exp_sha:
            raise ValueError(f"Bundle checksum mismatch for {rel}: {act} != {exp_sha}")
    b_man = json.loads((b_root / "bundle-manifest.json").read_text(encoding="utf-8"))
    return {
        "verified": True,
        "bundle_manifest": b_man,
        "files_checked": len(checksums),
        "checksums_sha256": _sha256_file(chk_p),
        "checksums": checksums,
    }


def _save(fig: matplotlib.figure.Figure, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def generate_task16_figures(payload: dict[str, Any], fig_dir: Path) -> list[str]:
    """Generate all 31 Task 16 figures exclusively from persisted measured payload."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.9, "font.size": 9.5})
    out: list[str] = []

    df_reg = pd.DataFrame(payload["reg_leaderboard"])
    df_cls = pd.DataFrame(payload["cls_leaderboard"])
    df_mon = pd.DataFrame(payload["monthly"])
    df_sea = pd.DataFrame(payload["seasonal"])
    df_regm = pd.DataFrame(payload["regimes"])
    df_sum = pd.DataFrame(payload["summer"])
    df_cal = pd.DataFrame(payload["calibration"])
    df_boot = pd.DataFrame(payload["bootstrap"])
    df_inf = pd.DataFrame(payload["inference"])
    df_repro = pd.DataFrame(payload["reproduction"])
    prim_r = payload["primary_reg"]
    prim_c = payload["primary_cls"]

    # 1. Complete Architecture
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.axis("off")
    boxes = [
        (0.03, 0.35, 0.20, 0.42, "#ebf8ff", "#2b6cb0", "Stage A: Audit & Freeze\nTasks 03–15 Artifacts\n2023/2024 Pre-Selection"),
        (0.28, 0.35, 0.20, 0.42, "#e6fffa", "#2c7a7b", "Authorized 2025 Gate\nOpen-Meteo ERA5 9x9\n& Legacy 2025 JSON"),
        (0.53, 0.35, 0.20, 0.42, "#faf5ff", "#6b46c1", "Zero-Fit Holdout Eval\nUnified Inference API\n8,736 Origins (2025)"),
        (0.78, 0.35, 0.20, 0.42, "#fff5f5", "#c53030", "Production Bundles\nTemperature & Rain\nTask 17 Ready"),
    ]
    for x, y, w, h, fc, ec, txt in boxes:
        ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=2.0))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontweight="bold", fontsize=8.8)
    for x in (0.23, 0.48, 0.73):
        ax.annotate("", xy=(x + 0.05, 0.56), xytext=(x, 0.56), arrowprops=dict(arrowstyle="->", lw=2, color="#2d3748"))
    ax.set_title("EarthCast Task 16: Unified Benchmark, Independent 2025 Holdout & Production Decision", fontweight="bold")
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[0]))

    # 2. Model Family Timeline
    fam_best = df_reg.groupby("original_task")["rmse_2025"].min().reset_index().sort_values("original_task")
    fig, ax = plt.subplots(figsize=(8.2, 4.0))
    ax.plot(fam_best["original_task"], fam_best["rmse_2025"], marker="o", linewidth=2.2, color="#2b6cb0")
    ax.set_ylabel("Best 2025 Holdout RMSE (deg C)")
    ax.set_title("Model Family Evolution Across Tasks 03–15 (2025 Holdout)")
    ax.grid(True, alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[1]))

    # 3. Temporal Split Protocol
    fig, ax = plt.subplots(figsize=(9.0, 2.8))
    splits = [("Train 2015–2022\n(69,936 origins)", 0, 8, "#2b6cb0"), ("Dev 2023\n(8,736)", 8, 1, "#2f855a"), ("Compare 2024\n(8,760)", 9, 1, "#d69e2e"), ("Holdout 2025\n(8,736)", 10, 1, "#c53030")]
    for lbl, st, w, col in splits:
        ax.barh(["EarthCast"], [w], left=[st], color=col, height=0.45)
        ax.text(st + w / 2, 0, lbl, ha="center", va="center", color="white", fontweight="bold", fontsize=8.5)
    ax.set_xlim(0, 11)
    ax.set_xlabel("Years (2015–2025)")
    ax.set_title("Strict Temporal Partitioning & Holdout Protocol")
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[2]))

    # 4. Holdout Data Coverage
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.bar(df_mon["month"].astype(str), df_mon["n_samples"], color="#2b6cb0", label="Total Origins")
    ax.bar(df_mon["month"].astype(str), df_mon["rain_pos_count"], color="#319795", label="Rain >= 1.0mm Origins")
    ax.set_xlabel("2025 Month")
    ax.set_ylabel("Forecast Origins")
    ax.set_title("2025 Holdout Monthly Coverage & Precipitation Prevalence (N=8,736)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[3]))

    # 5. Candidate Reproduction Accuracy
    re_valid = df_repro.dropna(subset=["abs_diff_2023"]).head(15)
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    ax.barh(re_valid["model_id"], re_valid["abs_diff_2023"].clip(lower=1e-12), color="#2f855a")
    ax.set_xscale("log")
    ax.axvline(1e-4, color="#c53030", linestyle="--", label="1e-4 Tolerance")
    ax.set_xlabel("Abs 2023 Metric Diff (Log Scale)")
    ax.set_title("Pre-Holdout 2023 Reproduction Verification Across Eligible Models")
    ax.legend()
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[4]))

    # 6. Pre-Holdout Temperature Selection (0.5*(2023+2024))
    top_r = df_reg.dropna(subset=["rmse_2023", "rmse_2024"]).copy()
    top_r["agg"] = 0.5 * (top_r["rmse_2023"] + top_r["rmse_2024"])
    top_r = top_r.sort_values("agg").head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    cols = ["#c53030" if m == prim_r else "#2b6cb0" for m in top_r["model_id"]]
    ax.barh(top_r["model_id"], top_r["agg"], color=cols)
    ax.set_xlabel("Pre-Holdout Mean Annual RMSE: 0.5*(RMSE_2023 + RMSE_2024) (deg C)")
    ax.set_title("Stage A Temperature Candidate Selection (Red = Selected Primary)")
    ax.grid(axis="x", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[5]))

    # 7. Pre-Holdout Precipitation Selection (0.5*(2023+2024))
    top_c = df_cls.dropna(subset=["ap_2023", "ap_2024"]).copy()
    top_c["agg"] = 0.5 * (top_c["ap_2023"] + top_c["ap_2024"])
    top_c = top_c.sort_values("agg", ascending=False).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    cols = ["#c53030" if m == prim_c else "#2c7a7b" for m in top_c["model_id"]]
    ax.barh(top_c["model_id"], top_c["agg"], color=cols)
    ax.set_xlabel("Pre-Holdout Mean Annual AP: 0.5*(AP_2023 + AP_2024)")
    ax.set_title("Stage A Precipitation Candidate Selection (Red = Selected Primary)")
    ax.grid(axis="x", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[6]))

    # 8. Final Temperature Leaderboard 2025
    sr = df_reg.sort_values("rmse_2025", ascending=False)
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    cols = ["#c53030" if m == prim_r else ("#dd6b20" if bool(b) else "#4a5568") for m, b in zip(sr["model_id"], sr["is_challenger"])]
    ax.barh(sr["model_id"], sr["rmse_2025"], color=cols)
    ax.set_xlabel("2025 Holdout RMSE (deg C)")
    ax.set_title("Final 2025 Independent Holdout Temperature Leaderboard (Red=Primary, Orange=Challenger)")
    ax.grid(axis="x", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[7]))

    # 9. Final Precipitation Leaderboard 2025
    sc = df_cls.sort_values("ap_2025", ascending=True)
    fig, ax = plt.subplots(figsize=(9.2, 5.8))
    cols = ["#c53030" if m == prim_c else ("#dd6b20" if bool(b) else "#2c7a7b") for m, b in zip(sc["model_id"], sc["is_challenger"])]
    ax.barh(sc["model_id"], sc["ap_2025"], color=cols)
    ax.set_xlabel("2025 Holdout Average Precision (AP)")
    ax.set_title("Final 2025 Independent Holdout Precipitation Leaderboard (Red=Primary, Orange=Challenger)")
    ax.grid(axis="x", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[8]))

    # 10. Primary vs Challenger Temperature
    pvc_r = df_reg[df_reg["is_primary"] | df_reg["is_challenger"]].sort_values("rmse_2025", ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.barh(pvc_r["model_id"], pvc_r["rmse_2025"], color=["#c53030" if m == prim_r else "#2b6cb0" for m in pvc_r["model_id"]])
    ax.set_xlabel("2025 Holdout RMSE (deg C)")
    ax.set_title("Primary Temperature Model vs Predeclared Challengers (2025)")
    ax.grid(axis="x", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[9]))

    # 11. Primary vs Challenger Precipitation
    pvc_c = df_cls[df_cls["is_primary"] | df_cls["is_challenger"]].sort_values("ap_2025", ascending=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    ax.barh(pvc_c["model_id"], pvc_c["ap_2025"], color=["#c53030" if m == prim_c else "#2c7a7b" for m in pvc_c["model_id"]])
    ax.set_xlabel("2025 Holdout Average Precision (AP)")
    ax.set_title("Primary Precipitation Model vs Predeclared Challengers (2025)")
    ax.grid(axis="x", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[10]))

    # 12. Generalization Across Years (2023 -> 2024 -> 2025)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for _, row in pvc_r.head(5).iterrows():
        ax1.plot(["2023 Dev", "2024 Cmp", "2025 Holdout"], [row["rmse_2023"], row["rmse_2024"], row["rmse_2025"]], marker="o", label=row["model_id"][:20])
    ax1.set_ylabel("RMSE (deg C)")
    ax1.set_title("Temperature Generalization 2023–2025")
    ax1.legend(fontsize=7.5)
    ax1.grid(True, alpha=0.3)
    for _, row in pvc_c.tail(5).iterrows():
        ax2.plot(["2023 Dev", "2024 Cmp", "2025 Holdout"], [row["ap_2023"], row["ap_2024"], row["ap_2025"]], marker="s", label=row["model_id"][:20])
    ax2.set_ylabel("Average Precision (AP)")
    ax2.set_title("Precipitation Generalization 2023–2025")
    ax2.legend(fontsize=7.5)
    ax2.grid(True, alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[11]))

    # 13. Temperature Timeseries Sample (2025)
    ts_s = payload["sample_timeseries"]
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    ax.plot(ts_s["y_true"], label="Observed Legacy 2025", color="#1a202c", linewidth=1.6)
    ax.plot(ts_s["primary"], label=f"Primary ({prim_r})", color="#c53030", linewidth=1.4, linestyle="--")
    ax.set_xlabel("Sample Hours (First 240h of 2025 Holdout)")
    ax.set_ylabel("Temperature (deg C)")
    ax.set_title("2025 Holdout Sample Forecast Trajectory")
    ax.legend()
    ax.grid(True, alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[12]))

    # 14. Temperature Error Distribution (2025)
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    ax.hist(payload["primary_reg_errors_sample"], bins=40, color="#2b6cb0", alpha=0.85)
    ax.axvline(0.0, color="#c53030", linestyle="--")
    ax.set_xlabel("Residual (y_true - y_pred) deg C")
    ax.set_ylabel("Count (2025 Sample)")
    ax.set_title(f"2025 Holdout Error Distribution ({prim_r})")
    ax.grid(True, alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[13]))

    # 15 & 16. Monthly & Seasonal Temperature Performance
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(df_mon["month"], df_mon["primary_reg_rmse"], marker="o", color="#2b6cb0", linewidth=2.0)
    ax.set_xticks(df_mon["month"])
    ax.set_xlabel("2025 Month")
    ax.set_ylabel("RMSE (deg C)")
    ax.set_title(f"2025 Monthly Temperature RMSE ({prim_r})")
    ax.grid(True, alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[14]))

    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax.bar(df_sea["season"], df_sea["primary_reg_rmse"], color="#2b6cb0")
    ax.set_ylabel("2025 RMSE (deg C)")
    ax.set_title(f"2025 Seasonal Temperature RMSE ({prim_r})")
    ax.grid(axis="y", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[15]))

    # 17 & 18. PR & ROC Curves (sampled coordinates)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for cname, pts in payload["pr_curves"].items():
        ax.plot(pts["recall"], pts["precision"], linewidth=1.8, label=cname)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("2025 Holdout Precision-Recall Curves")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[16]))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for cname, pts in payload["roc_curves"].items():
        ax.plot(pts["fpr"], pts["tpr"], linewidth=1.8, label=cname)
    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("2025 Holdout ROC Curves")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[17]))

    # 19. Probability Reliability
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="black", label="Perfect Calibration")
    for cname, pts in payload["reliability_curves"].items():
        ax.plot(pts["mean_pred"], pts["frac_pos"], marker="o", linewidth=1.6, label=cname)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Frequency (2025)")
    ax.set_title("2025 Holdout Probability Calibration Reliability (Diagnostic)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[18]))

    # 20. Confusion Matrix (Primary Classifier)
    pr_row = df_cls[df_cls["model_id"] == prim_c].iloc[0]
    cm = np.array([[int(pr_row["tn_2025"]), int(pr_row["fp_2025"])], [int(pr_row["fn_2025"]), int(pr_row["tp_2025"])]])
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred Dry", "Pred Rain"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual Dry", "Actual Rain"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontweight="bold", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(f"2025 Confusion Matrix ({prim_c})")
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[19]))

    # 21. Monthly Precipitation AP
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ap_vals = [float(v) if pd.notna(v) else 0.0 for v in df_mon["primary_cls_ap"]]
    ax.bar(df_mon["month"].astype(str), ap_vals, color="#2c7a7b")
    ax.set_xlabel("2025 Month")
    ax.set_ylabel("Average Precision (AP)")
    ax.set_title(f"2025 Monthly Precipitation AP ({prim_c})")
    ax.grid(axis="y", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[20]))

    # 22. Summer JJA Precipitation Comparison
    jja_sub = df_sum[df_sum["stratum"] == "JJA Summer 2025"]
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.barh(jja_sub["model_id"], jja_sub["ap"].fillna(0.0), color="#d69e2e")
    ax.set_xlabel("2025 JJA Average Precision")
    ax.set_title("Summer (JJA) Precipitation AP Across Primary & Challengers (2025)")
    ax.grid(axis="x", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[21]))

    # 23. Precipitation Performance by Seasonal Prevalence / Recall
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.bar(df_sea["season"], df_sea["primary_cls_ap"].fillna(0.0), color="#2c7a7b")
    ax.set_ylabel("2025 Seasonal AP")
    ax.set_title(f"2025 Seasonal Precipitation AP ({prim_c})")
    ax.grid(axis="y", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[22]))

    # 24. Weather Regime Performance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    rx = np.arange(len(df_regm))
    ax1.bar(rx, df_regm["primary_reg_rmse"].fillna(0.0), color="#2b6cb0")
    ax1.set_xticks(rx)
    ax1.set_xticklabels(df_regm["regime_name"], rotation=20, ha="right", fontsize=8)
    ax1.set_ylabel("2025 RMSE (deg C)")
    ax1.set_title("2025 Regime Temperature RMSE")
    ax2.bar(rx, df_regm["primary_cls_ap"].fillna(0.0), color="#2c7a7b")
    ax2.set_xticks(rx)
    ax2.set_xticklabels(df_regm["regime_name"], rotation=20, ha="right", fontsize=8)
    ax2.set_ylabel("2025 AP")
    ax2.set_title("2025 Regime Precipitation AP")
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[23]))

    # 25. Distribution Shift Diagnostics (Regimes)
    sh = payload["shift"]
    fig, ax = plt.subplots(figsize=(8.0, 3.8))
    rkeys = list(sh["holdout_2025_regime_proportions"].keys())
    rvals = list(sh["holdout_2025_regime_proportions"].values())
    kx = np.arange(len(rkeys))
    ax.bar(kx, rvals, color="#6b46c1")
    ax.set_xticks(kx)
    ax.set_xticklabels(rkeys, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("2025 Fraction")
    ax.set_title(f"2025 Weather Regime Proportions (Rain Prev={sh['holdout_2025_rain_prevalence']:.3f})")
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[24]))

    # 26. Calibration Drift Across Years
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(["2023 Dev", "2024 Cmp", "2025 Holdout"], [sh["calibration_ece_2023"] or 0.0, sh["calibration_ece_2024"] or 0.0, sh["calibration_ece_2025"]], marker="o", linewidth=2.0, color="#c53030")
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_title(f"Calibration Drift 2023–2025 ({prim_c})")
    ax.grid(True, alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[25]))

    # 27. Paired Block Bootstrap Uncertainty
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    labels_b = [f"{r['comparison']} ({int(r['block_length_hours'])}h)" for _, r in df_boot.iterrows()]
    y_b = np.arange(len(labels_b))
    pts = df_boot["point_diff_a_minus_b"].to_numpy(dtype=np.float64)
    lo = np.maximum(0.0, pts - df_boot["ci_95_low"].to_numpy(dtype=np.float64))
    hi = np.maximum(0.0, df_boot["ci_95_high"].to_numpy(dtype=np.float64) - pts)
    ax.errorbar(pts, y_b, xerr=np.vstack([lo, hi]), fmt="o", color="#1e4e8c", capsize=4)
    ax.axvline(0.0, color="#c53030", linestyle="--")
    ax.set_yticks(y_b); ax.set_yticklabels(labels_b, fontsize=7.8)
    ax.set_xlabel("Paired Difference (A - B) with 95% Block-Bootstrap CI (1000 Reps)")
    ax.set_title("2025 Holdout Paired Timestamp-Aware Block Bootstrap")
    ax.grid(axis="x", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[26]))

    # 28. Inference Latency Comparison
    top_inf = df_inf.sort_values("infer_ms_per_1k", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.barh(top_inf["model_id"], top_inf["infer_ms_per_1k"], color="#dd6b20")
    ax.set_xlabel("Batch Inference Latency (ms / 1,000 samples)")
    ax.set_title("CPU Inference Latency Across Final Candidates")
    ax.grid(axis="x", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[27]))

    # 29. Model Memory & Artifact Size
    top_sz = df_inf.sort_values("artifact_size_kb", ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.barh(top_sz["model_id"], top_sz["artifact_size_kb"], color="#4a5568")
    ax.set_xlabel("Serialized Artifact Size (KiB)")
    ax.set_title("Model Artifact Sizes Across Final Candidates")
    ax.grid(axis="x", alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[28]))

    # 30. Accuracy-Efficiency Pareto
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax1.scatter(df_reg["infer_ms_per_1k"], df_reg["rmse_2025"], color="#2b6cb0", alpha=0.8)
    ax1.set_xscale("log")
    ax1.set_xlabel("Latency (ms/1k, Log)")
    ax1.set_ylabel("2025 RMSE (deg C)")
    ax1.set_title("Temperature Accuracy vs Latency")
    ax1.grid(True, alpha=0.3)
    ax2.scatter(df_cls["infer_ms_per_1k"], df_cls["ap_2025"], color="#2c7a7b", alpha=0.8)
    ax2.set_xscale("log")
    ax2.set_xlabel("Latency (ms/1k, Log)")
    ax2.set_ylabel("2025 AP")
    ax2.set_title("Precipitation Accuracy vs Latency")
    ax2.grid(True, alpha=0.3)
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[29]))

    # 31. Final Model Selection Summary
    fig, ax = plt.subplots(figsize=(9.0, 3.8))
    ax.axis("off")
    r_p = df_reg[df_reg["model_id"] == prim_r].iloc[0]
    c_p = df_cls[df_cls["model_id"] == prim_c].iloc[0]
    txt = (
        f"EarthCast Production Candidates (Frozen Stage A Selection — Unchanged After 2025)\n\n"
        f"Temperature Primary: {prim_r}\n"
        f"  2023 Dev RMSE: {r_p['rmse_2023']:.4f} C | 2024 Cmp RMSE: {r_p['rmse_2024']:.4f} C | 2025 Holdout RMSE: {r_p['rmse_2025']:.4f} C (MAE={r_p['mae_2025']:.4f} C, R2={r_p['r2_2025']:.4f})\n\n"
        f"Precipitation Primary: {prim_c}\n"
        f"  2023 Dev AP: {c_p['ap_2023']:.4f} | 2024 Cmp AP: {c_p['ap_2024']:.4f} | 2025 Holdout AP: {c_p['ap_2025']:.4f} (AUC={c_p['roc_auc_2025']:.4f}, ECE={c_p['ece_2025']:.4f})"
    )
    ax.text(0.03, 0.5, txt, va="center", ha="left", fontsize=9.8, family="monospace", bbox=dict(boxstyle="round,pad=0.8", facecolor="#f7fafc", edgecolor="#2b6cb0", lw=1.5))
    ax.set_title("Final Pre-Selected Primary Production Models & 2025 Holdout Performance", fontweight="bold")
    out.append(_save(fig, fig_dir / TASK16_FIGURE_FILES[30]))

    return out


def regenerate_task16_figures_from_reports(reports_dir: Path = TASK16_REPORTS_DIR) -> list[str]:
    payload = json.loads((reports_dir / "figure-payload.json").read_text(encoding="utf-8"))
    return generate_task16_figures(payload, reports_dir / "figures")


def write_task16_markdown_reports(reports_dir: Path = TASK16_REPORTS_DIR) -> None:
    """Write summary.md and scientific-limitations.md strictly from persisted Task 16 CSV/JSON results."""
    df_reg = pd.read_csv(reports_dir / "final-regression-leaderboard.csv")
    df_cls = pd.read_csv(reports_dir / "final-classification-leaderboard.csv")
    prod = json.loads((reports_dir / "production-model-decision.json").read_text(encoding="utf-8"))
    align = json.loads((reports_dir / "holdout-target-alignment.json").read_text(encoding="utf-8"))
    pr = prod["temperature_production_candidate"]
    pc = prod["precipitation_production_candidate"]

    summary_md = f"""# EarthCast Task 16 — Unified Benchmark & Independent 2025 Holdout Summary

## 1. Frozen Protocol & Holdout Scope
- **Protocol**: Two-stage separation (Stage A pre-holdout audit, 2023/2024 reproduction, and selection freeze -> Stage B authorized 2025 regional ERA5 acquisition + zero-fit evaluation).
- **Holdout Dataset**: `data/regional/holdout/era5_9x9_2025.zarr` (`(8760, 11, 9, 9)` continuous UTC) aligned with canonical 2025 legacy targets over **{align['n_origins']}** origins (`{align['first_origin_utc']}` .. `{align['last_origin_utc']}`, positive rain origins: **{align['positive_origins_count']}**, prevalence: **{align['positive_prevalence']:.4f}**).
- **Primary Selection Policy**: Pre-holdout equal-year mean (`0.5*(M_2023 + M_2024)`), unchanged after 2025 scoring (`primary_selection_unchanged_after_holdout = true`).

## 2. Independent 2025 Holdout Results
- **Preselected Primary Temperature Model**: `{pr['model_id']}` -> **2025 RMSE = {pr['holdout_2025_rmse']:.4f} °C** (`MAE = {pr['holdout_2025_mae']:.4f} °C`, `R² = {pr['holdout_2025_r2']:.4f}`).
- **Preselected Primary Precipitation Model**: `{pc['model_id']}` -> **2025 AP = {pc['holdout_2025_ap']:.4f}** (`ROC-AUC = {pc['holdout_2025_roc_auc']:.4f}`, `ECE = {pc['holdout_2025_ece']:.4f}`, frozen threshold `{pc['frozen_threshold_2023']}`).
- **Top Observed 2025 Regression Challengers**: `{df_reg.iloc[0]['model_id']}` (`{df_reg.iloc[0]['rmse_2025']:.4f} °C`), `{df_reg.iloc[1]['model_id']}` (`{df_reg.iloc[1]['rmse_2025']:.4f} °C`).
- **Top Observed 2025 Classification Challengers**: `{df_cls.iloc[0]['model_id']}` (`{df_cls.iloc[0]['ap_2025']:.4f} AP`), `{df_cls.iloc[1]['model_id']}` (`{df_cls.iloc[1]['ap_2025']:.4f} AP`).
"""
    (reports_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    lim_md = """# EarthCast Scientific & Operational Limitations

1. **Retrospective ERA5 Reanalysis**: Models were trained and evaluated on consistent historical ERA5 reanalysis (`2015–2025`), not live operational numerical weather prediction (NWP) or real-time observation streams where ERA5 availability lags behind real time.
2. **Single Region & Surface Variables**: The study covers Antalya (`37.0°N, 30.75°E`, `9×9` `0.25°` grid) using surface-level meteorological variables without upper-air pressure levels or operational NWP ensemble fields.
3. **Legacy DEM vs Native Grid Offset**: Legacy single-cell targets use `53 m` DEM-adjusted Open-Meteo series, whereas the `9×9` regional grid uses native `elevation=nan` ERA5 coordinates; legacy current-temperature residual baselines are preserved explicitly.
4. **Overlapping 24h Horizons & One Independent Year**: Hourly forecast origins share overlapping 24-hour target windows (mitigated via `24h` and `168h` contiguous block bootstrap), and `2025` represents a single independent holdout year (`2024` was reused during architecture development).
5. **Summer Convective Rain & Operational Readiness**: Convective `JJA` precipitation remains recall-limited globally; portable production bundles are verified for retrospective offline inference, while operational serving contracts and monitoring belong to Task 17.
"""
    (reports_dir / "scientific-limitations.md").write_text(lim_md, encoding="utf-8")
