"""End-to-end leakage-safe Task 06 unsupervised learning, regime discovery, and PCA experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from scipy.cluster.hierarchy import linkage as scipy_linkage
from sklearn.cluster import DBSCAN as SklearnDBSCAN
from sklearn.cluster import AgglomerativeClustering as SklearnAgglomerative
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.metrics import calinski_harabasz_score as sk_ch
from sklearn.metrics import davies_bouldin_score as sk_db
from sklearn.metrics import silhouette_score as sk_sil

from earthcast.classification_data import (
    DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    DEFAULT_CLASSIFICATION_TRAIN_PATH,
    DEFAULT_CLASSIFICATION_VAL_PATH,
    validate_classification_paths_before_read,
)
from earthcast.classification_experiments import _validate_classification_frames
from earthcast.classification_metrics import evaluate_classification
from earthcast.clustering_metrics import (
    adjusted_rand_index,
    evaluate_clustering,
    normalized_mutual_info,
)
from earthcast.experiments import (
    CURRENT_CONDITION_FEATURES,
    DEFAULT_SPLIT_MANIFEST_PATH,
    TRUSTED_REGRESSION_FINGERPRINTS,
    FeatureGroupSpec,
    load_feature_manifest,
    load_split_manifest,
    validate_input_paths_before_read,
    validate_split_frames,
)
from earthcast.metrics import evaluate_predictions
from earthcast.models.baselines import ClimatologyModel, PersistenceModel
from earthcast.models.dbscan import DBSCAN, compute_k_distances
from earthcast.models.hierarchical import AgglomerativeClustering
from earthcast.models.kmeans import KMeans
from earthcast.models.knn import KNNClassifier
from earthcast.models.linear_regression import NumPyLinearRegression
from earthcast.models.logistic_regression import LogisticRegression
from earthcast.models.naive_bayes import GaussianNaiveBayes
from earthcast.models.pca import NumPyPCA, covariance_eigendecomposition_pca
from earthcast.models.regularized_regression import RidgeRegression
from earthcast.optimization.adam import Adam
from earthcast.preprocessing import Standardizer
from earthcast.unsupervised_visualization import generate_unsupervised_figures

DEFAULT_REG_TRAIN_PATH = Path("data/prepared/train_24h.parquet")
DEFAULT_REG_VAL_PATH = Path("data/prepared/validation_24h.parquet")
DEFAULT_FEATURE_MANIFEST = Path("reports/features/feature-manifest.json")
DEFAULT_REPORTS_DIR = Path("reports/modeling/task06")
DEFAULT_ARTIFACTS_DIR = Path("artifacts/modeling/task06")

CALENDAR_FEATURES = frozenset(
    {
        "hour_of_day",
        "day_of_week",
        "day_of_year",
        "month",
        "hour_of_day_sin",
        "hour_of_day_cos",
        "day_of_week_sin",
        "day_of_week_cos",
        "month_sin",
        "month_cos",
        "day_of_year_sin",
        "day_of_year_cos",
        "season_winter",
        "season_spring",
        "season_summer",
        "season_autumn",
    }
)


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert NumPy objects and non-finite floats for strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if np.isfinite(val) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_json(payload), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _git_provenance() -> dict[str, Any]:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
        ).stdout
        tracked_dirty = [
            line for line in status.splitlines() if line and not line.startswith("??")
        ]
        diff_text = subprocess.run(
            ["git", "diff", "HEAD"], check=True, capture_output=True, text=True
        ).stdout
        diff_sha = hashlib.sha256(diff_text.encode("utf-8")).hexdigest() if diff_text else None
        return {
            "git_commit": head,
            "git_tracked_tree_clean": len(tracked_dirty) == 0,
            "git_tracked_dirty_files": tracked_dirty,
            "git_diff_sha256": diff_sha,
        }
    except (subprocess.SubprocessError, OSError):
        return {
            "git_commit": None,
            "git_tracked_tree_clean": None,
            "git_tracked_dirty_files": [],
            "git_diff_sha256": None,
        }


def build_unsupervised_feature_groups(manifest: dict[str, Any]) -> list[FeatureGroupSpec]:
    """Construct Task 06 feature representations U1..U4 validated against the manifest."""
    allowlist = tuple(item["feature_name"] for item in manifest["features"])
    allowset = set(allowlist)

    u1 = tuple(CURRENT_CONDITION_FEATURES)

    # U2: Current conditions + 24h/168h trailing rolling summaries & 24h changes (no calendar)
    u2_list: list[str] = list(u1)
    for col in allowlist:
        if col in CALENDAR_FEATURES or col in u1:
            continue
        if (
            col.endswith("_rolling_mean_24h")
            or col.endswith("_rolling_std_24h")
            or col.endswith("_rolling_max_24h")
            or col.endswith("_rolling_min_24h")
            or col.endswith("_rolling_sum_24h")
            or col.endswith("_rolling_mean_168h")
            or col.endswith("_rolling_sum_168h")
            or col.endswith("_change_24h")
        ):
            u2_list.append(col)
    u2 = tuple(u2_list)

    u3 = allowlist
    u4 = tuple(col for col in allowlist if col not in CALENDAR_FEATURES)

    groups = [
        FeatureGroupSpec(
            key="U1_current_conditions",
            label="U1: Current meteorological conditions",
            description="11 current-origin ERA5 weather and circular wind vector features.",
            features=u1,
        ),
        FeatureGroupSpec(
            key="U2_historical_meteorology",
            label="U2: Current + trailing 24h/168h meteorological summaries",
            description=(
                "Trailing 24h/168h rolling summaries and 24h changes across temperature, humidity, "
                "pressure, precipitation, wind, cloud cover, and radiation without calendar labels."
            ),
            features=u2,
        ),
        FeatureGroupSpec(
            key="U3_full_features",
            label="U3: Full 140 engineered features",
            description="All 140 allowlisted features including calendar/season indicators.",
            features=u3,
        ),
        FeatureGroupSpec(
            key="U4_calendar_free_full",
            label="U4: Calendar-free full meteorological features",
            description=(
                "All 124 non-calendar engineered features (excluding hour/day/month/season indicators) "
                "to isolate synoptic and thermodynamic weather regimes."
            ),
            features=u4,
        ),
    ]
    for grp in groups:
        unknown = [c for c in grp.features if c not in allowset]
        if unknown:
            raise ValueError(f"Group '{grp.key}' has unknown features: {unknown}")
        if len(set(grp.features)) != len(grp.features):
            raise ValueError(f"Group '{grp.key}' contains duplicate feature names.")
    return groups


def _time_stratified_indices(n_total: int, max_samples: int) -> np.ndarray:
    """Deterministic evenly spaced chronological indices preserving seasonal/annual coverage."""
    if n_total <= max_samples:
        return np.arange(n_total, dtype=np.int64)
    return np.unique(np.linspace(0, n_total - 1, num=max_samples, dtype=np.int64))


def _stratified_binary_indices(y: np.ndarray, max_samples: int, seed: int = 42) -> np.ndarray:
    if len(y) <= max_samples:
        return np.arange(len(y), dtype=np.int64)
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = max(1, int(round(max_samples * (len(pos_idx) / len(y)))))
    n_neg = max(1, max_samples - n_pos)
    c_pos = rng.choice(pos_idx, size=min(n_pos, len(pos_idx)), replace=False)
    c_neg = rng.choice(neg_idx, size=min(n_neg, len(neg_idx)), replace=False)
    return np.sort(np.concatenate([c_pos, c_neg])).astype(np.int64)


def _apply_log1p_precip(frame: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Apply bounded log1p transformation to precipitation-unit columns only."""
    arr = frame[cols].to_numpy(dtype=np.float64, copy=True)
    for j, name in enumerate(cols):
        if "precipitation" in name:
            arr[:, j] = np.log1p(np.maximum(0.0, arr[:, j]))
    return arr


def _describe_regime(
    row: dict[str, Any],
    global_temp_mean: float,
    global_rh_mean: float,
    global_cloud_mean: float,
    global_precip_mean: float,
) -> str:
    """Assign objective meteorological label strictly from training-period physical statistics."""
    t = float(row["temp_mean_c"])
    rh = float(row["rh_mean_pct"])
    cc = float(row["cloud_cover_mean_pct"])
    pr = float(row["precip_mean_mm_h"])
    ws = float(row["wind_speed_mean_kmh"])

    if pr > max(2.0 * global_precip_mean, 0.15) or (cc > 65.0 and rh > 75.0):
        return "Cool-Humid Cyclonic / Rainy" if t <= global_temp_mean else "Mild Overcast Humid"
    if t >= global_temp_mean + 4.0 and rh < global_rh_mean - 5.0 and cc < 25.0:
        return "Hot Dry Clear Summer"
    if t >= global_temp_mean + 2.0 and cc < 30.0:
        return "Warm Clear Daytime" if row["shortwave_mean_wm2"] > 200.0 else "Warm Humid Calm"
    if t <= global_temp_mean - 3.5 and cc < 45.0:
        return "Cool Crisp Dry"
    if ws >= 12.0:
        return "Breezy Transitional"
    if cc >= global_cloud_mean + 10.0:
        return "Mild Cloudy Transitional"
    return "Temperate Clear / Fair"


def classify_regime_transitions(
    origins: pd.DatetimeIndex, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition observations into valid transition, valid persistent, and unknown-previous masks."""
    n = len(labels)
    if len(origins) != n:
        raise ValueError(f"origins length ({len(origins)}) != labels length ({n}).")
    valid_transition = np.zeros(n, dtype=bool)
    valid_persistent = np.zeros(n, dtype=bool)
    if n > 1:
        adj_mask = np.asarray((origins[1:] - origins[:-1]) == pd.Timedelta(hours=1), dtype=bool)
        same_regime = labels[1:] == labels[:-1]
        valid_transition[1:] = adj_mask & (~same_regime)
        valid_persistent[1:] = adj_mask & same_regime
    unknown_previous = ~(valid_transition | valid_persistent)
    return valid_transition, valid_persistent, unknown_previous


def _compute_regime_transitions(
    origins: pd.DatetimeIndex, labels: np.ndarray, k: int
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Compute strict 1-hour transition counts/probabilities respecting actual timestamp gaps."""
    counts = np.zeros((k, k), dtype=np.int64)
    deltas = origins[1:] - origins[:-1]
    adj_mask = deltas == pd.Timedelta(hours=1)
    n_adj = int(np.sum(adj_mask))
    n_gaps = int(len(deltas) - n_adj)

    for idx in np.where(adj_mask)[0]:
        counts[int(labels[idx]), int(labels[idx + 1])] += 1

    row_sums = counts.sum(axis=1, keepdims=True)
    probs = np.where(row_sums > 0, counts / np.maximum(1, row_sums), 0.0)

    # Regime run durations respecting timestamp gaps
    runs: dict[int, list[int]] = {rid: [] for rid in range(k)}
    cur_reg = int(labels[0])
    cur_len = 1
    for idx in range(1, len(labels)):
        if bool(adj_mask[idx - 1]) and int(labels[idx]) == cur_reg:
            cur_len += 1
        else:
            runs[cur_reg].append(cur_len)
            cur_reg = int(labels[idx])
            cur_len = 1
    runs[cur_reg].append(cur_len)

    rows = []
    for i in range(k):
        for j in range(k):
            rows.append(
                {
                    "from_regime": i,
                    "to_regime": j,
                    "count": int(counts[i, j]),
                    "transition_probability": float(probs[i, j]),
                }
            )

    duration_stats = {
        str(rid): {
            "run_count": int(len(r_list)),
            "mean_hours": float(np.mean(r_list)) if r_list else 0.0,
            "median_hours": float(np.median(r_list)) if r_list else 0.0,
            "max_hours": int(np.max(r_list)) if r_list else 0,
        }
        for rid, r_list in runs.items()
    }
    return pd.DataFrame(rows), probs, {
        "adjacent_1h_pairs": n_adj,
        "skipped_gap_boundaries": n_gaps,
        "duration_hours_by_regime": duration_stats,
    }


def _select_best_threshold_dev(y_dev: np.ndarray, probs_dev: np.ndarray) -> float:
    grid = np.round(np.arange(0.15, 0.851, 0.025), 3)
    best_t = 0.5
    best_f1 = -1.0
    for t in grid:
        pred = (probs_dev >= t).astype(np.int64)
        f1 = float(evaluate_classification(y_dev, pred)["f1"])
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_t = float(t)
    return best_t


def _subspace_residual_frobenius(Vt_a: np.ndarray, Vt_b: np.ndarray) -> float:
    """Projection matrix discrepancy ||V_a^T V_a - V_b^T V_b||_F invariant to signs/rotations."""
    p_a = Vt_a.T @ Vt_a
    p_b = Vt_b.T @ Vt_b
    return float(np.linalg.norm(p_a - p_b, ord="fro"))


def run_unsupervised_experiments(
    *,
    reg_train_path: Path = DEFAULT_REG_TRAIN_PATH,
    reg_val_path: Path = DEFAULT_REG_VAL_PATH,
    reg_split_manifest_path: Path = DEFAULT_SPLIT_MANIFEST_PATH,
    cls_train_path: Path = DEFAULT_CLASSIFICATION_TRAIN_PATH,
    cls_val_path: Path = DEFAULT_CLASSIFICATION_VAL_PATH,
    cls_split_manifest_path: Path = DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    feature_manifest_path: Path = DEFAULT_FEATURE_MANIFEST,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    artifacts_dir: Path = DEFAULT_ARTIFACTS_DIR,
    quick: bool = False,
    require_canonical_paths: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute complete Task 06 unsupervised learning, PCA, and downstream experiments."""
    t_pipeline_start = time.perf_counter()
    tracemalloc.start()

    # 1. Pre-read holdout & fingerprint validation for BOTH regression and classification splits
    reg_manifest = (
        load_split_manifest(reg_split_manifest_path) if reg_split_manifest_path.exists() else None
    )
    use_default_reg = (reg_train_path == DEFAULT_REG_TRAIN_PATH) and (
        reg_val_path == DEFAULT_REG_VAL_PATH
    )
    reg_tr_res, reg_va_res = validate_input_paths_before_read(
        reg_train_path,
        reg_val_path,
        split_manifest=reg_manifest,
        expected_train_sha256=TRUSTED_REGRESSION_FINGERPRINTS["train"] if use_default_reg else None,
        expected_val_sha256=TRUSTED_REGRESSION_FINGERPRINTS["validation"] if use_default_reg else None,
        require_canonical_paths=require_canonical_paths,
    )

    cls_manifest = (
        json.loads(cls_split_manifest_path.read_text(encoding="utf-8"))
        if cls_split_manifest_path.exists()
        else None
    )
    cls_exp_tr_sha = (
        cls_manifest.get("output_files", {}).get("train", {}).get("sha256")
        if cls_manifest is not None
        else None
    )
    cls_exp_va_sha = (
        cls_manifest.get("output_files", {}).get("validation", {}).get("sha256")
        if cls_manifest is not None
        else None
    )
    cls_tr_res, cls_va_res = validate_classification_paths_before_read(
        cls_train_path,
        cls_val_path,
        split_manifest=cls_manifest,
        expected_train_sha256=cls_exp_tr_sha,
        expected_val_sha256=cls_exp_va_sha,
        require_canonical_paths=require_canonical_paths,
    )

    feature_manifest = load_feature_manifest(feature_manifest_path)
    feature_columns = [item["feature_name"] for item in feature_manifest["features"]]
    u_groups = build_unsupervised_feature_groups(feature_manifest)
    u_group_map = {g.key: g for g in u_groups}

    reg_tr_raw = pd.read_parquet(reg_tr_res)
    reg_va_raw = pd.read_parquet(reg_va_res)
    validate_split_frames(
        reg_tr_raw,
        reg_va_raw,
        horizon_hours=24,
        target_column="target_temperature_24h",
        allowlist=feature_columns,
        split_manifest=reg_manifest,
        forbidden_years=(2025,),
    )

    cls_tr_raw = pd.read_parquet(cls_tr_res)
    cls_va_raw = pd.read_parquet(cls_va_res)
    cls_tr_df, cls_dev_2023, cls_eval_2024 = _validate_classification_frames(
        cls_tr_raw,
        cls_va_raw,
        feature_columns,
        split_manifest=cls_manifest,
    )

    reg_va_orig = pd.to_datetime(reg_va_raw["forecast_origin"], utc=True)
    reg_va_targ = pd.to_datetime(reg_va_raw["target_timestamp"], utc=True)
    reg_dev_2023 = reg_va_raw.loc[
        (reg_va_orig.dt.year == 2023) & (reg_va_targ.dt.year == 2023)
    ].reset_index(drop=True)
    reg_eval_2024 = reg_va_raw.loc[
        (reg_va_orig.dt.year == 2024) & (reg_va_targ.dt.year == 2024)
    ].reset_index(drop=True)

    # Confirm exact forecast-origin alignment across regression and classification splits
    if not reg_tr_raw["forecast_origin"].equals(cls_tr_df["forecast_origin"]):
        raise ValueError("Train origin mismatch between regression and classification datasets.")
    if not reg_dev_2023["forecast_origin"].equals(cls_dev_2023["forecast_origin"]):
        raise ValueError("2023 dev origin mismatch between regression and classification datasets.")
    if not reg_eval_2024["forecast_origin"].equals(cls_eval_2024["forecast_origin"]):
        raise ValueError("2024 eval origin mismatch between regression and classification datasets.")

    train_df = reg_tr_raw.reset_index(drop=True)
    dev_df = reg_dev_2023
    eval_df = reg_eval_2024

    y_reg_tr = train_df["target_temperature_24h"].to_numpy(dtype=np.float64)
    y_reg_dev = dev_df["target_temperature_24h"].to_numpy(dtype=np.float64)
    y_reg_eval = eval_df["target_temperature_24h"].to_numpy(dtype=np.float64)

    y_cls_tr = cls_tr_df["target_rain_24h"].to_numpy(dtype=np.int64)
    y_cls_dev = cls_dev_2023["target_rain_24h"].to_numpy(dtype=np.int64)
    y_cls_eval = cls_eval_2024["target_rain_24h"].to_numpy(dtype=np.int64)

    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    _write_json(
        reports_dir / "feature-groups.json",
        {
            "manifest_feature_count": len(feature_columns),
            "excluded_calendar_features_in_u4": sorted(CALENDAR_FEATURES),
            "groups": [
                {
                    "key": g.key,
                    "label": g.label,
                    "description": g.description,
                    "feature_count": len(g.features),
                    "features": list(g.features),
                }
                for g in u_groups
            ],
        },
    )

    # Fit train-only Standardizers for U1..U4 + U4_log1p
    scalers: dict[str, Standardizer] = {}
    X_tr_std: dict[str, np.ndarray] = {}
    X_dev_std: dict[str, np.ndarray] = {}
    X_eval_std: dict[str, np.ndarray] = {}
    for g in u_groups:
        cols = list(g.features)
        sc = Standardizer().fit(train_df[cols].to_numpy(dtype=np.float64), feature_names=cols)
        scalers[g.key] = sc
        X_tr_std[g.key] = sc.transform(train_df[cols].to_numpy(dtype=np.float64))
        X_dev_std[g.key] = sc.transform(dev_df[cols].to_numpy(dtype=np.float64))
        X_eval_std[g.key] = sc.transform(eval_df[cols].to_numpy(dtype=np.float64))

    u4_cols = list(u_group_map["U4_calendar_free_full"].features)
    sc_u4_log1p = Standardizer().fit(_apply_log1p_precip(train_df, u4_cols), feature_names=u4_cols)
    X_tr_u4_log1p = sc_u4_log1p.transform(_apply_log1p_precip(train_df, u4_cols))

    scalers["U3_full_features"].save(artifacts_dir / "standardizer_u3.json")
    scalers["U4_calendar_free_full"].save(artifacts_dir / "standardizer_u4.json")

    sil_sample_size = 600 if quick else 4000
    n_dbscan_sub = 600 if quick else 4000
    n_hier_sub = 250 if quick else 1200

    # 2. K-Means Experiments (Training only!)
    k_grid = [2, 4, 5, 8] if quick else [2, 3, 4, 5, 6, 7, 8, 10, 12]
    kmeans_rows: list[dict[str, Any]] = []
    clustering_lb_rows: list[dict[str, Any]] = []

    X_u4_tr = X_tr_std["U4_calendar_free_full"]
    for k_val in k_grid:
        km = KMeans(
            n_clusters=k_val, init="k-means++", n_init=3 if quick else 5, max_iter=200, random_state=seed
        ).fit(X_u4_tr, feature_names=u4_cols)
        ev = evaluate_clustering(
            X_u4_tr,
            km.labels_,
            centroids=km.cluster_centers_,
            silhouette_sample_size=sil_sample_size,
            seed=seed,
        )
        min_sz = min(ev["cluster_sizes"].values())
        max_sz = max(ev["cluster_sizes"].values())
        kmeans_rows.append(
            {
                "experiment": "k_sweep_u4",
                "representation": "U4_calendar_free_full",
                "n_clusters": k_val,
                "init": "k-means++",
                "seed": seed,
                "inertia": km.inertia_,
                "silhouette": ev["silhouette"],
                "davies_bouldin": ev["davies_bouldin"],
                "calinski_harabasz": ev["calinski_harabasz"],
                "n_iter": km.n_iter_,
                "converged": km.converged_,
                "reseeded_empty": km.reseeded_empty_clusters_,
                "min_cluster_fraction": float(min_sz / len(X_u4_tr)),
                "max_cluster_fraction": float(max_sz / len(X_u4_tr)),
                "fit_duration_sec": km.fit_duration_sec_,
            }
        )
        clustering_lb_rows.append(
            {
                "algorithm": "KMeans",
                "representation": "U4_calendar_free_full",
                "config": f"K={k_val}, k-means++",
                "n_clusters": k_val,
                "noise_fraction": 0.0,
                "evaluated_samples": len(X_u4_tr),
                "silhouette": ev["silhouette"],
                "davies_bouldin": ev["davies_bouldin"],
                "calinski_harabasz": ev["calinski_harabasz"],
                "inertia": km.inertia_,
                "fit_duration_sec": km.fit_duration_sec_,
            }
        )

    # Random vs K-Means++ initialization comparison across K=[3,5,8] and seeds=[42,123,777]
    init_k_grid = [4, 5] if quick else [3, 5, 8]
    seeds = [42, 123, 777]
    for k_val in init_k_grid:
        for init_m in ("k-means++", "random"):
            for s in seeds:
                km_i = KMeans(
                    n_clusters=k_val, init=init_m, n_init=1, max_iter=200, random_state=s
                ).fit(X_u4_tr)
                ev_i = evaluate_clustering(
                    X_u4_tr,
                    km_i.labels_,
                    centroids=km_i.cluster_centers_,
                    silhouette_sample_size=sil_sample_size,
                    seed=seed,
                )
                kmeans_rows.append(
                    {
                        "experiment": "init_comparison",
                        "representation": "U4_calendar_free_full",
                        "n_clusters": k_val,
                        "init": init_m,
                        "seed": s,
                        "inertia": km_i.inertia_,
                        "silhouette": ev_i["silhouette"],
                        "davies_bouldin": ev_i["davies_bouldin"],
                        "calinski_harabasz": ev_i["calinski_harabasz"],
                        "n_iter": km_i.n_iter_,
                        "converged": km_i.converged_,
                        "reseeded_empty": km_i.reseeded_empty_clusters_,
                        "min_cluster_fraction": float(min(ev_i["cluster_sizes"].values()) / len(X_u4_tr)),
                        "max_cluster_fraction": float(max(ev_i["cluster_sizes"].values()) / len(X_u4_tr)),
                        "fit_duration_sec": km_i.fit_duration_sec_,
                    }
                )

    # Feature representation comparison at K=5 (U1, U2, U3, U4, U4_log1p_precip)
    rep_arrays = [
        ("U1_current_conditions", X_tr_std["U1_current_conditions"]),
        ("U2_historical_meteorology", X_tr_std["U2_historical_meteorology"]),
        ("U3_full_features", X_tr_std["U3_full_features"]),
        ("U4_calendar_free_full", X_u4_tr),
        ("U4_log1p_precip", X_tr_u4_log1p),
    ]
    for rep_name, X_rep in rep_arrays:
        km_r = KMeans(n_clusters=5, init="k-means++", n_init=3, max_iter=200, random_state=seed).fit(X_rep)
        ev_r = evaluate_clustering(
            X_rep,
            km_r.labels_,
            centroids=km_r.cluster_centers_,
            silhouette_sample_size=sil_sample_size,
            seed=seed,
        )
        kmeans_rows.append(
            {
                "experiment": "representation_comparison",
                "representation": rep_name,
                "n_clusters": 5,
                "init": "k-means++",
                "seed": seed,
                "inertia": km_r.inertia_,
                "silhouette": ev_r["silhouette"],
                "davies_bouldin": ev_r["davies_bouldin"],
                "calinski_harabasz": ev_r["calinski_harabasz"],
                "n_iter": km_r.n_iter_,
                "converged": km_r.converged_,
                "reseeded_empty": km_r.reseeded_empty_clusters_,
                "min_cluster_fraction": float(min(ev_r["cluster_sizes"].values()) / len(X_rep)),
                "max_cluster_fraction": float(max(ev_r["cluster_sizes"].values()) / len(X_rep)),
                "fit_duration_sec": km_r.fit_duration_sec_,
            }
        )

    kmeans_df = pd.DataFrame(kmeans_rows)
    kmeans_df.to_csv(reports_dir / "kmeans-results.csv", index=False)

    # Select final regime K strictly from training K-sweep under predeclared criteria:
    # converged=True, min_cluster_fraction >= 0.03, K >= 4 (granularity), max Silhouette
    eligible = kmeans_df[
        (kmeans_df["experiment"] == "k_sweep_u4")
        & (kmeans_df["n_clusters"] >= 4)
        & (kmeans_df["min_cluster_fraction"] >= 0.03)
        & (kmeans_df["converged"])
    ]
    if eligible.empty:
        selected_k = 4
    else:
        selected_k = int(eligible.sort_values("silhouette", ascending=False).iloc[0]["n_clusters"])

    final_kmeans = KMeans(
        n_clusters=selected_k,
        init="k-means++",
        n_init=5 if quick else 10,
        max_iter=300,
        random_state=seed,
    ).fit(
        X_u4_tr,
        feature_names=u4_cols,
        metadata={
            "model_identity": f"task06_kmeans_u4_k{selected_k}",
            "preprocessing": "train_only_standardizer_u4",
            "selection_scope": "2015-2022 training only",
            "selection_criterion": "K>=4, min_cluster_fraction>=0.03, max train Silhouette",
        },
    )
    final_kmeans.save(artifacts_dir / "kmeans_weather_regimes.json")
    reloaded_km = KMeans.load(artifacts_dir / "kmeans_weather_regimes.json")
    km_reload_diff = float(np.max(np.abs(reloaded_km.transform(X_eval_std["U4_calendar_free_full"]) - final_kmeans.transform(X_eval_std["U4_calendar_free_full"]))))

    # 3. Cluster Stability (Seeds 42, 123, 777 + Chronological Halves + Time-Stratified Subsample)
    km_123 = KMeans(n_clusters=selected_k, init="k-means++", n_init=5, random_state=123).fit(X_u4_tr)
    km_777 = KMeans(n_clusters=selected_k, init="k-means++", n_init=5, random_state=777).fit(X_u4_tr)

    mid_idx = len(X_u4_tr) // 2
    km_block1 = KMeans(n_clusters=selected_k, init="k-means++", n_init=5, random_state=seed).fit(X_u4_tr[:mid_idx])
    km_block2 = KMeans(n_clusters=selected_k, init="k-means++", n_init=5, random_state=seed).fit(X_u4_tr[mid_idx:])
    sub_stab_idx = _time_stratified_indices(len(X_u4_tr), max_samples=max(200, len(X_u4_tr) // 6))
    km_sub = KMeans(n_clusters=selected_k, init="k-means++", n_init=5, random_state=seed).fit(X_u4_tr[sub_stab_idx])

    stability_comparisons = [
        {
            "comparison": "Seed 42 vs Seed 123 (full train)",
            "ari": adjusted_rand_index(final_kmeans.labels_, km_123.labels_),
            "nmi": normalized_mutual_info(final_kmeans.labels_, km_123.labels_),
        },
        {
            "comparison": "Seed 42 vs Seed 777 (full train)",
            "ari": adjusted_rand_index(final_kmeans.labels_, km_777.labels_),
            "nmi": normalized_mutual_info(final_kmeans.labels_, km_777.labels_),
        },
        {
            "comparison": "Seed 123 vs Seed 777 (full train)",
            "ari": adjusted_rand_index(km_123.labels_, km_777.labels_),
            "nmi": normalized_mutual_info(km_123.labels_, km_777.labels_),
        },
        {
            "comparison": "Block 1 (2015–18) vs Full Centroids",
            "ari": adjusted_rand_index(final_kmeans.labels_, km_block1.predict(X_u4_tr)),
            "nmi": normalized_mutual_info(final_kmeans.labels_, km_block1.predict(X_u4_tr)),
        },
        {
            "comparison": "Block 2 (2019–22) vs Full Centroids",
            "ari": adjusted_rand_index(final_kmeans.labels_, km_block2.predict(X_u4_tr)),
            "nmi": normalized_mutual_info(final_kmeans.labels_, km_block2.predict(X_u4_tr)),
        },
        {
            "comparison": "Time-Stratified 1/6 vs Full",
            "ari": adjusted_rand_index(final_kmeans.labels_, km_sub.predict(X_u4_tr)),
            "nmi": normalized_mutual_info(final_kmeans.labels_, km_sub.predict(X_u4_tr)),
        },
    ]
    stability_payload = {"selected_k": selected_k, "comparisons": stability_comparisons}
    _write_json(reports_dir / "cluster-stability.json", stability_payload)

    # 4. PCA From Scratch (140 standardized features + unscaled comparison + U1 cov eigendecomp check)
    X_u3_tr = X_tr_std["U3_full_features"]
    X_u3_dev = X_dev_std["U3_full_features"]
    X_u3_eval = X_eval_std["U3_full_features"]
    u3_cols = list(u_group_map["U3_full_features"].features)

    pca_full = NumPyPCA(n_components=None).fit(
        X_u3_tr,
        feature_names=u3_cols,
        metadata={"model_identity": "task06_pca_u3_full", "preprocessing": "train_only_standardizer_u3"},
    )
    pca_full.save(artifacts_dir / "pca_u3_full.json")
    reloaded_pca = NumPyPCA.load(artifacts_dir / "pca_u3_full.json")
    pca_reload_diff = float(np.max(np.abs(reloaded_pca.transform(X_u3_eval) - pca_full.transform(X_u3_eval))))

    X_u3_raw_tr = train_df[u3_cols].to_numpy(dtype=np.float64)
    pca_unscaled = NumPyPCA(n_components=None).fit(X_u3_raw_tr)

    cum_scaled = pca_full.cumulative_explained_variance_ratio_
    cum_unscaled = pca_unscaled.cumulative_explained_variance_ratio_
    var_thresholds = {}
    for pct, thr in (("80%", 0.80), ("90%", 0.90), ("95%", 0.95), ("99%", 0.99)):
        hits = np.where(cum_scaled >= thr - 1e-12)[0]
        var_thresholds[pct] = int(hits[0] + 1) if len(hits) > 0 else len(cum_scaled)

    pca_ev_df = pd.DataFrame(
        {
            "component": np.arange(1, len(cum_scaled) + 1),
            "singular_value": pca_full.singular_values_,
            "explained_variance": pca_full.explained_variance_,
            "explained_variance_ratio": pca_full.explained_variance_ratio_,
            "cumulative_explained_variance": cum_scaled,
            "unscaled_cumulative_explained_variance": cum_unscaled,
        }
    )

    k_sweep_pca = [2, 5, 10, 20, 35, 50, 75, 100, 132, 140]
    pca_sweep_rows = []
    for k_c in k_sweep_pca:
        p_k = NumPyPCA(n_components=k_c).fit(X_u3_tr)
        pca_sweep_rows.append(
            {
                "n_components": k_c,
                "explained_variance_retained": float(p_k.cumulative_explained_variance_ratio_[-1]),
                "train_recon_mse": p_k.reconstruction_mse(X_u3_tr),
                "dev_2023_recon_mse": p_k.reconstruction_mse(X_u3_dev),
                "fit_duration_sec": p_k.fit_duration_sec_,
            }
        )
    pca_sweep_df = pd.DataFrame(pca_sweep_rows)
    pca_sweep_df.to_csv(reports_dir / "pca-results.csv", index=False)

    loadings_rows = []
    for pc_idx in range(5):
        for f_idx, feat_name in enumerate(u3_cols):
            loadings_rows.append(
                {
                    "component": f"PC{pc_idx + 1}",
                    "feature": feat_name,
                    "loading": float(pca_full.components_[pc_idx, f_idx]),
                }
            )
    loadings_df = pd.DataFrame(loadings_rows)
    loadings_df.to_csv(reports_dir / "pca-loadings.csv", index=False)

    # Educational U1 covariance eigendecomposition comparison
    cov_u1 = covariance_eigendecomposition_pca(X_tr_std["U1_current_conditions"])
    svd_u1 = NumPyPCA().fit(X_tr_std["U1_current_conditions"])
    cov_vs_svd_ev_diff = float(np.max(np.abs(cov_u1["explained_variance"] - svd_u1.explained_variance_)))
    cov_vs_svd_subspace = _subspace_residual_frobenius(cov_u1["components"][:5], svd_u1.components_[:5])

    # 5. DBSCAN & Hierarchical Clustering on Bounded Time-Stratified Subsets
    sub_idx_db = _time_stratified_indices(len(train_df), max_samples=n_dbscan_sub)
    pca_u4_20 = NumPyPCA(n_components=20).fit(X_u4_tr)
    Z_u4_20_sub = pca_u4_20.transform(X_u4_tr[sub_idx_db])
    Z_u4_10_sub = Z_u4_20_sub[:, :10]
    X_u1_sub = X_tr_std["U1_current_conditions"][sub_idx_db]

    k_dist_u1 = compute_k_distances(X_u1_sub, k=10)
    k_dist_p10 = compute_k_distances(Z_u4_10_sub, k=10)
    k_dist_p20 = compute_k_distances(Z_u4_20_sub, k=10)
    k_dist_curves = {
        "U1 (11D)": k_dist_u1,
        "U4 PCA-10 (10D)": k_dist_p10,
        "U4 PCA-20 (20D)": k_dist_p20,
    }
    chosen_eps = {
        "U1 (11D)": float(np.percentile(k_dist_u1, 80)),
        "U4 PCA-10 (10D)": float(np.percentile(k_dist_p10, 80)),
        "U4 PCA-20 (20D)": float(np.percentile(k_dist_p20, 80)),
    }

    dbscan_rows = []
    for rep_name, X_rep_sub, k_d_arr in (
        ("U1_11D", X_u1_sub, k_dist_u1),
        ("U4_PCA10", Z_u4_10_sub, k_dist_p10),
        ("U4_PCA20", Z_u4_20_sub, k_dist_p20),
    ):
        eps_candidates = sorted(
            {
                round(float(np.percentile(k_d_arr, q)), 2)
                for q in ((55, 80, 92) if quick else (45, 65, 80, 92))
            }
        )
        ms_grid = [5, 15] if quick else [5, 15, 30]
        for ms in ms_grid:
            for eps_v in eps_candidates:
                if eps_v <= 0.0:
                    eps_v = 0.5
                db = DBSCAN(eps=eps_v, min_samples=ms).fit(X_rep_sub)
                ev_db = evaluate_clustering(X_rep_sub, db.labels_, ignore_noise=True)
                sk_db_ref = SklearnDBSCAN(eps=eps_v, min_samples=ms).fit(X_rep_sub)
                ari_ref = adjusted_rand_index(db.labels_, sk_db_ref.labels_)
                dbscan_rows.append(
                    {
                        "representation": rep_name,
                        "eps": eps_v,
                        "min_samples": ms,
                        "n_clusters": ev_db["n_clusters"],
                        "noise_count": ev_db["noise_count"],
                        "noise_fraction": ev_db["noise_fraction"],
                        "evaluated_samples": ev_db["evaluated_samples"],
                        "silhouette_non_noise": ev_db["silhouette"],
                        "davies_bouldin_non_noise": ev_db["davies_bouldin"],
                        "calinski_harabasz_non_noise": ev_db["calinski_harabasz"],
                        "ari_vs_sklearn": ari_ref,
                        "fit_duration_sec": db.fit_duration_sec_,
                    }
                )
    dbscan_df = pd.DataFrame(dbscan_rows)
    dbscan_df.to_csv(reports_dir / "dbscan-results.csv", index=False)

    # Best representative DBSCAN row for clustering leaderboard
    valid_db = dbscan_df[dbscan_df["n_clusters"] >= 2]
    if not valid_db.empty:
        best_db_row = valid_db.sort_values("silhouette_non_noise", ascending=False).iloc[0]
        clustering_lb_rows.append(
            {
                "algorithm": "DBSCAN",
                "representation": str(best_db_row["representation"]),
                "config": f"eps={best_db_row['eps']}, min_samples={int(best_db_row['min_samples'])}",
                "n_clusters": int(best_db_row["n_clusters"]),
                "noise_fraction": float(best_db_row["noise_fraction"]),
                "evaluated_samples": int(best_db_row["evaluated_samples"]),
                "silhouette": best_db_row["silhouette_non_noise"],
                "davies_bouldin": best_db_row["davies_bouldin_non_noise"],
                "calinski_harabasz": best_db_row["calinski_harabasz_non_noise"],
                "inertia": float("nan"),
                "fit_duration_sec": float(best_db_row["fit_duration_sec"]),
            }
        )

    # Hierarchical Clustering on bounded subset (n_hier_sub)
    sub_idx_h = _time_stratified_indices(len(train_df), max_samples=n_hier_sub)
    Z_u4_10_h = pca_u4_20.transform(X_u4_tr[sub_idx_h])[:, :10]
    X_u1_h = X_tr_std["U1_current_conditions"][sub_idx_h]

    hier_rows = []
    ward_linkage_mat: np.ndarray | None = None
    for rep_h, X_h in (("U1_11D", X_u1_h), ("U4_PCA10", Z_u4_10_h)):
        for lnk in ("single", "complete", "average", "ward"):
            hc = AgglomerativeClustering(n_clusters=selected_k, linkage=lnk, max_samples=max(4000, n_hier_sub)).fit(X_h)
            ev_h = evaluate_clustering(X_h, hc.labels_)
            sk_hc = SklearnAgglomerative(n_clusters=selected_k, linkage=lnk).fit(X_h)
            sp_Z = scipy_linkage(X_h, method=lnk)
            max_dist_diff = float(np.max(np.abs(hc.distances_ - sp_Z[:, 2])))
            ari_sk = adjusted_rand_index(hc.labels_, sk_hc.labels_)
            nmi_sk = normalized_mutual_info(hc.labels_, sk_hc.labels_)
            hier_rows.append(
                {
                    "representation": rep_h,
                    "linkage": lnk,
                    "n_clusters": selected_k,
                    "subset_size": int(len(X_h)),
                    "silhouette": ev_h["silhouette"],
                    "davies_bouldin": ev_h["davies_bouldin"],
                    "calinski_harabasz": ev_h["calinski_harabasz"],
                    "final_merge_distance": float(hc.distances_[-1]),
                    "max_merge_dist_diff_vs_scipy": max_dist_diff,
                    "ari_vs_sklearn": ari_sk,
                    "nmi_vs_sklearn": nmi_sk,
                    "fit_duration_sec": hc.fit_duration_sec_,
                }
            )
            if rep_h == "U4_PCA10" and lnk == "ward":
                ward_linkage_mat = hc.linkage_matrix_
                clustering_lb_rows.append(
                    {
                        "algorithm": "Hierarchical (Ward)",
                        "representation": rep_h,
                        "config": f"K={selected_k}, ward (n={len(X_h)})",
                        "n_clusters": selected_k,
                        "noise_fraction": 0.0,
                        "evaluated_samples": int(len(X_h)),
                        "silhouette": ev_h["silhouette"],
                        "davies_bouldin": ev_h["davies_bouldin"],
                        "calinski_harabasz": ev_h["calinski_harabasz"],
                        "inertia": float("nan"),
                        "fit_duration_sec": hc.fit_duration_sec_,
                    }
                )
    assert ward_linkage_mat is not None
    pd.DataFrame(hier_rows).to_csv(reports_dir / "hierarchical-results.csv", index=False)
    pd.DataFrame(clustering_lb_rows).to_csv(reports_dir / "clustering-leaderboard.csv", index=False)

    # 6. Weather Regime Discovery Profiles & Temporal Analysis
    reg_tr_labels = final_kmeans.labels_
    assert reg_tr_labels is not None
    reg_dev_labels = final_kmeans.predict(X_dev_std["U4_calendar_free_full"])
    reg_eval_labels = final_kmeans.predict(X_eval_std["U4_calendar_free_full"])

    g_temp_mean = float(train_df["temperature_2m"].mean())
    g_rh_mean = float(train_df["relative_humidity_2m"].mean())
    g_cloud_mean = float(train_df["cloud_cover"].mean())
    g_precip_mean = float(train_df["precipitation"].mean())

    tr_origins = pd.DatetimeIndex(pd.to_datetime(train_df["forecast_origin"], utc=True))
    pd.DatetimeIndex(pd.to_datetime(dev_df["forecast_origin"], utc=True))
    eval_origins = pd.DatetimeIndex(pd.to_datetime(eval_df["forecast_origin"], utc=True))

    profile_rows = []
    raw_names_seen: dict[str, int] = {}
    regime_names: dict[int, str] = {}
    dists_tr = final_kmeans.transform(X_u4_tr)

    for rid in range(selected_k):
        mask = reg_tr_labels == rid
        sub = train_df.loc[mask]
        sin_m = float(sub["wind_direction_sin"].mean())
        cos_m = float(sub["wind_direction_cos"].mean())
        circ_deg = float((np.degrees(np.arctan2(sin_m, cos_m)) + 360.0) % 360.0)
        nearest_idx = int(np.where(mask)[0][np.argmin(dists_tr[mask, rid])])
        farthest_idx = int(np.where(mask)[0][np.argmax(dists_tr[mask, rid])])
        row = {
            "regime_id": rid,
            "train_count": int(np.sum(mask)),
            "train_share_pct": float(100.0 * np.mean(mask)),
            "temp_mean_c": float(sub["temperature_2m"].mean()),
            "temp_std_c": float(sub["temperature_2m"].std(ddof=0)),
            "rh_mean_pct": float(sub["relative_humidity_2m"].mean()),
            "dew_point_mean_c": float(sub["dew_point_2m"].mean()),
            "pressure_surf_mean_hpa": float(sub["surface_pressure"].mean()),
            "pressure_msl_mean_hpa": float(sub["pressure_msl"].mean()),
            "precip_mean_mm_h": float(sub["precipitation"].mean()),
            "precip_nonzero_pct": float(100.0 * np.mean(sub["precipitation"] > 0.0)),
            "wind_speed_mean_kmh": float(sub["wind_speed_10m"].mean()),
            "wind_dir_circ_deg": circ_deg,
            "cloud_cover_mean_pct": float(sub["cloud_cover"].mean()),
            "shortwave_mean_wm2": float(sub["shortwave_radiation"].mean()),
            "mean_utc_hour": float(tr_origins[mask].hour.to_numpy().mean()),
            "dev_2023_share_pct": float(100.0 * np.mean(reg_dev_labels == rid)),
            "eval_2024_share_pct": float(100.0 * np.mean(reg_eval_labels == rid)),
            "typical_origin_utc": pd.Timestamp(train_df.loc[nearest_idx, "forecast_origin"]).isoformat(),
            "typical_temp_c": float(train_df.loc[nearest_idx, "temperature_2m"]),
            "unusual_origin_utc": pd.Timestamp(train_df.loc[farthest_idx, "forecast_origin"]).isoformat(),
            "unusual_dist": float(dists_tr[farthest_idx, rid]),
        }
        base_desc = _describe_regime(row, g_temp_mean, g_rh_mean, g_cloud_mean, g_precip_mean)
        raw_names_seen[base_desc] = raw_names_seen.get(base_desc, 0) + 1
        final_desc = base_desc if raw_names_seen[base_desc] == 1 else f"{base_desc} #{raw_names_seen[base_desc]}"
        row["regime_name"] = final_desc
        regime_names[rid] = final_desc
        profile_rows.append(row)

    profiles_df = pd.DataFrame(profile_rows)
    profiles_df.to_csv(reports_dir / "weather-regime-profiles.csv", index=False)

    split_share_rows = []
    for sp_name, lbls in (
        ("train_2015_2022", reg_tr_labels),
        ("dev_2023", reg_dev_labels),
        ("eval_2024", reg_eval_labels),
    ):
        for rid in range(selected_k):
            split_share_rows.append(
                {
                    "split": sp_name,
                    "regime_id": rid,
                    "regime_label": f"R{rid}: {regime_names[rid]}",
                    "share_pct": float(100.0 * np.mean(lbls == rid)),
                }
            )
    split_share_df = pd.DataFrame(split_share_rows)

    monthly_reg_rows = []
    tr_months = tr_origins.month.to_numpy()
    for m in range(1, 13):
        m_mask = tr_months == m
        if not np.any(m_mask):
            continue
        for rid in range(selected_k):
            monthly_reg_rows.append(
                {
                    "month": m,
                    "regime_id": rid,
                    "share_pct": float(100.0 * np.mean(reg_tr_labels[m_mask] == rid)),
                }
            )
    monthly_reg_df = pd.DataFrame(monthly_reg_rows)

    trans_df, trans_mat, trans_meta = _compute_regime_transitions(tr_origins, reg_tr_labels, selected_k)
    trans_df.to_csv(reports_dir / "weather-regime-transitions.csv", index=False)

    # 7. Reference Comparisons (KMeans, PCA, Clustering Metrics vs sklearn)
    km_sample = X_u4_tr[:2000]
    explicit_init = km_sample[:selected_k].copy()
    km_ctrl = KMeans(n_clusters=selected_k, init=explicit_init, n_init=1, max_iter=100, tol=1e-6).fit(km_sample)
    sk_km_ctrl = SklearnKMeans(n_clusters=selected_k, init=explicit_init, n_init=1, max_iter=100, tol=1e-6, algorithm="lloyd").fit(km_sample)

    sk_pca_ref = SklearnPCA(n_components=35).fit(X_u3_tr)
    our_pca_35 = NumPyPCA(n_components=35).fit(X_u3_tr)

    sil_sub = _time_stratified_indices(len(X_u4_tr), max_samples=min(800, len(X_u4_tr)))
    our_ev_ref = evaluate_clustering(X_u4_tr[sil_sub], reg_tr_labels[sil_sub])

    ref_comparison = {
        "kmeans_controlled_identical_init": {
            "ari_vs_sklearn": adjusted_rand_index(km_ctrl.labels_, sk_km_ctrl.labels_),
            "nmi_vs_sklearn": normalized_mutual_info(km_ctrl.labels_, sk_km_ctrl.labels_),
            "inertia_rel_diff": float(abs(km_ctrl.inertia_ - sk_km_ctrl.inertia_) / max(1.0, sk_km_ctrl.inertia_)),
        },
        "pca_35_vs_sklearn": {
            "max_explained_variance_ratio_diff": float(
                np.max(np.abs(our_pca_35.explained_variance_ratio_ - sk_pca_ref.explained_variance_ratio_))
            ),
            "subspace_projection_frobenius_diff": _subspace_residual_frobenius(
                our_pca_35.components_, sk_pca_ref.components_
            ),
            "reconstruction_mse_2024_abs_diff": float(
                abs(
                    our_pca_35.reconstruction_mse(X_u3_eval)
                    - float(np.mean((X_u3_eval - sk_pca_ref.inverse_transform(sk_pca_ref.transform(X_u3_eval))) ** 2))
                )
            ),
        },
        "pca_u1_cov_eig_vs_svd": {
            "max_explained_variance_diff": cov_vs_svd_ev_diff,
            "top5_subspace_frobenius_diff": cov_vs_svd_subspace,
        },
        "clustering_metrics_vs_sklearn": {
            "silhouette_abs_diff": float(abs(our_ev_ref["silhouette"] - sk_sil(X_u4_tr[sil_sub], reg_tr_labels[sil_sub]))),
            "davies_bouldin_abs_diff": float(abs(our_ev_ref["davies_bouldin"] - sk_db(X_u4_tr[sil_sub], reg_tr_labels[sil_sub]))),
            "calinski_harabasz_rel_diff": float(
                abs(our_ev_ref["calinski_harabasz"] - sk_ch(X_u4_tr[sil_sub], reg_tr_labels[sil_sub]))
                / max(1.0, sk_ch(X_u4_tr[sil_sub], reg_tr_labels[sil_sub]))
            ),
        },
        "dbscan_max_ari_vs_sklearn": float(dbscan_df["ari_vs_sklearn"].max()),
        "hierarchical_max_merge_dist_diff_vs_scipy": float(pd.DataFrame(hier_rows)["max_merge_dist_diff_vs_scipy"].max()),
    }
    _write_json(reports_dir / "reference-comparison.json", ref_comparison)

    # 8. Downstream Supervised Section 15: PCA Temperature Regression (2023 Selection -> 2024 Frozen)
    pers = PersistenceModel(horizon_hours=24, temperature_column="temperature_2m").fit(train_df)
    pers_dev = pers.predict(dev_df)
    pers_eval = pers.predict(eval_df)
    clim = ClimatologyModel(horizon_hours=24, target_timestamp_column="target_timestamp", target_value_column="target_temperature_24h").fit(train_df)
    clim_dev = clim.predict(dev_df)
    clim_eval = clim.predict(eval_df)

    # Full 140F Non-PCA OLS and Ridge baselines evaluated cleanly on exact 2023 and 2024
    pca_reg_rows = []
    for base_name, _model_obj in (
        ("Persistence (Non-PCA)", pers),
        ("Climatology (Non-PCA)", clim),
    ):
        ev23 = evaluate_predictions(y_reg_dev, pers_dev if "Pers" in base_name else clim_dev, y_persistence=pers_dev, y_climatology=clim_dev)
        ev24 = evaluate_predictions(y_reg_eval, pers_eval if "Pers" in base_name else clim_eval, y_persistence=pers_eval, y_climatology=clim_eval)
        pca_reg_rows.append(
            {
                "model_label": base_name,
                "feature_space": "Baseline",
                "n_components": 1,
                "explained_variance_retained": float("nan"),
                "alpha": float("nan"),
                "train_rmse": float("nan"),
                "dev_2023_rmse": ev23["rmse"],
                "eval_2024_rmse": ev24["rmse"],
                "eval_2024_mae": ev24["mae"],
                "eval_2024_r2": ev24["r2"],
                "eval_2024_mbe": ev24["mbe"],
                "eval_2024_skill_pers": ev24["skill_persistence"],
                "fit_duration_sec": 0.0,
                "infer_duration_sec": 0.0,
            }
        )

    full_ols = NumPyLinearRegression().fit(X_u3_tr, y_reg_tr)
    t_inf0 = time.perf_counter()
    ols_eval_p = full_ols.predict(X_u3_eval)
    ols_inf_s = time.perf_counter() - t_inf0
    ev23_ols = evaluate_predictions(y_reg_dev, full_ols.predict(X_u3_dev), y_persistence=pers_dev, y_climatology=clim_dev)
    ev24_ols = evaluate_predictions(y_reg_eval, ols_eval_p, y_persistence=pers_eval, y_climatology=clim_eval)
    pca_reg_rows.append(
        {
            "model_label": "Full 140F OLS (Non-PCA)",
            "feature_space": "Original_140",
            "n_components": 140,
            "explained_variance_retained": 1.0,
            "alpha": 0.0,
            "train_rmse": evaluate_predictions(y_reg_tr, full_ols.predict(X_u3_tr))["rmse"],
            "dev_2023_rmse": ev23_ols["rmse"],
            "eval_2024_rmse": ev24_ols["rmse"],
            "eval_2024_mae": ev24_ols["mae"],
            "eval_2024_r2": ev24_ols["r2"],
            "eval_2024_mbe": ev24_ols["mbe"],
            "eval_2024_skill_pers": ev24_ols["skill_persistence"],
            "fit_duration_sec": float(getattr(full_ols, "fit_duration_sec_", 0.0)),
            "infer_duration_sec": ols_inf_s,
        }
    )

    full_ridge = RidgeRegression(alpha=0.01, solver="analytical").fit(X_u3_tr, y_reg_tr)
    t_inf0 = time.perf_counter()
    ridge_eval_p = full_ridge.predict(X_u3_eval)
    ridge_inf_s = time.perf_counter() - t_inf0
    ev23_ridge = evaluate_predictions(y_reg_dev, full_ridge.predict(X_u3_dev), y_persistence=pers_dev, y_climatology=clim_dev)
    ev24_ridge = evaluate_predictions(y_reg_eval, ridge_eval_p, y_persistence=pers_eval, y_climatology=clim_eval)
    pca_reg_rows.append(
        {
            "model_label": "Full 140F Ridge (a=0.01, Non-PCA)",
            "feature_space": "Original_140",
            "n_components": 140,
            "explained_variance_retained": 1.0,
            "alpha": 0.01,
            "train_rmse": evaluate_predictions(y_reg_tr, full_ridge.predict(X_u3_tr))["rmse"],
            "dev_2023_rmse": ev23_ridge["rmse"],
            "eval_2024_rmse": ev24_ridge["rmse"],
            "eval_2024_mae": ev24_ridge["mae"],
            "eval_2024_r2": ev24_ridge["r2"],
            "eval_2024_mbe": ev24_ridge["mbe"],
            "eval_2024_skill_pers": ev24_ridge["skill_persistence"],
            "fit_duration_sec": float(getattr(full_ridge, "fit_duration_sec_", 0.0)),
            "infer_duration_sec": ridge_inf_s,
        }
    )

    reg_k_list = [5, 10, 20, 35, 50, 75, 100, 132] if not quick else [5, 20, 50]
    Z_u3_tr_all = pca_full.transform(X_u3_tr)
    Z_u3_dev_all = pca_full.transform(X_u3_dev)
    Z_u3_eval_all = pca_full.transform(X_u3_eval)

    best_pca_reg_k = reg_k_list[-1]
    best_pca_reg_rmse23 = float("inf")
    best_pca_reg_alpha = 0.01

    for k_c in reg_k_list:
        Zk_tr = Z_u3_tr_all[:, :k_c]
        Zk_dev = Z_u3_dev_all[:, :k_c]
        Zk_eval = Z_u3_eval_all[:, :k_c]
        ev_ret = float(cum_scaled[k_c - 1])

        ols_k = NumPyLinearRegression().fit(Zk_tr, y_reg_tr)
        t_inf0 = time.perf_counter()
        p24_ols = ols_k.predict(Zk_eval)
        inf_s = time.perf_counter() - t_inf0
        m23 = evaluate_predictions(y_reg_dev, ols_k.predict(Zk_dev), y_persistence=pers_dev, y_climatology=clim_dev)
        m24 = evaluate_predictions(y_reg_eval, p24_ols, y_persistence=pers_eval, y_climatology=clim_eval)
        pca_reg_rows.append(
            {
                "model_label": "NumPy OLS (PCA)",
                "feature_space": "PCA",
                "n_components": k_c,
                "explained_variance_retained": ev_ret,
                "alpha": 0.0,
                "train_rmse": evaluate_predictions(y_reg_tr, ols_k.predict(Zk_tr))["rmse"],
                "dev_2023_rmse": m23["rmse"],
                "eval_2024_rmse": m24["rmse"],
                "eval_2024_mae": m24["mae"],
                "eval_2024_r2": m24["r2"],
                "eval_2024_mbe": m24["mbe"],
                "eval_2024_skill_pers": m24["skill_persistence"],
                "fit_duration_sec": float(getattr(ols_k, "fit_duration_sec_", 0.0)),
                "infer_duration_sec": inf_s,
            }
        )

        # Ridge alpha selection strictly on 2023 dev
        best_a, best_r23, best_rk = 0.01, float("inf"), None
        for a_val in (1e-4, 1e-2, 1.0):
            rk = RidgeRegression(alpha=a_val, solver="analytical").fit(Zk_tr, y_reg_tr)
            r23 = evaluate_predictions(y_reg_dev, rk.predict(Zk_dev))["rmse"]
            if r23 < best_r23:
                best_r23, best_a, best_rk = r23, a_val, rk
        assert best_rk is not None
        t_inf0 = time.perf_counter()
        p24_rk = best_rk.predict(Zk_eval)
        inf_s = time.perf_counter() - t_inf0
        m23 = evaluate_predictions(y_reg_dev, best_rk.predict(Zk_dev), y_persistence=pers_dev, y_climatology=clim_dev)
        m24 = evaluate_predictions(y_reg_eval, p24_rk, y_persistence=pers_eval, y_climatology=clim_eval)
        pca_reg_rows.append(
            {
                "model_label": "Ridge 2023-Selected (PCA)",
                "feature_space": "PCA",
                "n_components": k_c,
                "explained_variance_retained": ev_ret,
                "alpha": best_a,
                "train_rmse": evaluate_predictions(y_reg_tr, best_rk.predict(Zk_tr))["rmse"],
                "dev_2023_rmse": m23["rmse"],
                "eval_2024_rmse": m24["rmse"],
                "eval_2024_mae": m24["mae"],
                "eval_2024_r2": m24["r2"],
                "eval_2024_mbe": m24["mbe"],
                "eval_2024_skill_pers": m24["skill_persistence"],
                "fit_duration_sec": float(getattr(best_rk, "fit_duration_sec_", 0.0)),
                "infer_duration_sec": inf_s,
            }
        )
        if m23["rmse"] < best_pca_reg_rmse23:
            best_pca_reg_rmse23 = m23["rmse"]
            best_pca_reg_k = k_c
            best_pca_reg_alpha = best_a

    pca_reg_df = pd.DataFrame(pca_reg_rows)
    pca_reg_df.to_csv(reports_dir / "pca-regression-results.csv", index=False)

    # 9. Downstream Supervised Section 16: PCA Precipitation Classification (2023 Selection -> 2024 Frozen)
    cls_k_list = [5, 10, 20, 35, 50, 75, 100] if not quick else [5, 20, 50]
    cls_epochs = 10 if quick else 35
    pca_cls_rows = []

    # Consistent KNN training subset across Original 140F & PCA runs
    knn_sub_idx = _stratified_binary_indices(y_cls_tr, max_samples=800 if quick else 10000, seed=seed)

    def _run_cls_benchmark(
        *,
        space_name: str,
        n_comp: int,
        Xtr_s: np.ndarray,
        Xdev_s: np.ndarray,
        Xeval_s: np.ndarray,
        run_knn: bool,
    ) -> None:
        # A. LogisticRegression (select l2 & threshold strictly on 2023)
        best_l2, best_ll23, best_lr = 1e-3, float("inf"), None
        for lam in ([1e-4, 1e-3] if quick else [1e-4, 1e-3, 1e-2]):
            m = LogisticRegression(
                l2_lambda=lam,
                optimizer=Adam(learning_rate=0.01),
                batch_size=512,
                max_epochs=cls_epochs,
                tol=1e-6,
                seed=seed,
            ).fit(Xtr_s, y_cls_tr)
            ll23 = evaluate_classification(y_cls_dev, m.predict(Xdev_s), y_prob=m.predict_proba(Xdev_s))["log_loss"]
            if ll23 < best_ll23:
                best_ll23, best_l2, best_lr = ll23, lam, m
        assert best_lr is not None
        p_dev = best_lr.predict_proba(Xdev_s)
        p_eval = best_lr.predict_proba(Xeval_s)
        t_star = _select_best_threshold_dev(y_cls_dev, p_dev)
        ev23 = evaluate_classification(y_cls_dev, (p_dev >= t_star).astype(int), y_prob=p_dev)
        ev24 = evaluate_classification(y_cls_eval, (p_eval >= t_star).astype(int), y_prob=p_eval)
        ev24_def = evaluate_classification(y_cls_eval, (p_eval >= 0.5).astype(int), y_prob=p_eval)
        pca_cls_rows.append(
            {
                "model_family": "LogisticRegression",
                "feature_space": space_name,
                "n_components": n_comp,
                "train_scope": "full_train",
                "selected_hyperparam": f"l2={best_l2}",
                "threshold_2023_tuned": t_star,
                "dev_2023_pr_auc": ev23["average_precision"],
                "eval_2024_pr_auc": ev24["average_precision"],
                "eval_2024_roc_auc": ev24["roc_auc"],
                "eval_2024_f1_tuned": ev24["f1"],
                "eval_2024_f1_t050": ev24_def["f1"],
                "eval_2024_precision": ev24["precision"],
                "eval_2024_recall": ev24["recall"],
                "eval_2024_bacc": ev24["balanced_accuracy"],
                "eval_2024_mcc": ev24["mcc"],
                "eval_2024_log_loss": ev24["log_loss"],
                "eval_2024_brier": ev24["brier_score"],
                "eval_2024_ece": ev24["ece"],
            }
        )

        # B. GaussianNaiveBayes (test decorrelation effect vs correlated original features)
        best_vs, best_nb_ll23, best_nb = 1e-9, float("inf"), None
        for vs in (1e-9, 1e-6, 1e-3):
            nb = GaussianNaiveBayes(var_smoothing=vs).fit(Xtr_s, y_cls_tr)
            ll23 = evaluate_classification(y_cls_dev, nb.predict(Xdev_s), y_prob=nb.predict_proba(Xdev_s))["log_loss"]
            if ll23 < best_nb_ll23:
                best_nb_ll23, best_vs, best_nb = ll23, vs, nb
        assert best_nb is not None
        p_dev_nb = best_nb.predict_proba(Xdev_s)
        p_eval_nb = best_nb.predict_proba(Xeval_s)
        t_nb = _select_best_threshold_dev(y_cls_dev, p_dev_nb)
        ev23_nb = evaluate_classification(y_cls_dev, (p_dev_nb >= t_nb).astype(int), y_prob=p_dev_nb)
        ev24_nb = evaluate_classification(y_cls_eval, (p_eval_nb >= t_nb).astype(int), y_prob=p_eval_nb)
        ev24_nb_def = evaluate_classification(y_cls_eval, (p_eval_nb >= 0.5).astype(int), y_prob=p_eval_nb)
        pca_cls_rows.append(
            {
                "model_family": "GaussianNaiveBayes",
                "feature_space": space_name,
                "n_components": n_comp,
                "train_scope": "full_train",
                "selected_hyperparam": f"var_smoothing={best_vs}",
                "threshold_2023_tuned": t_nb,
                "dev_2023_pr_auc": ev23_nb["average_precision"],
                "eval_2024_pr_auc": ev24_nb["average_precision"],
                "eval_2024_roc_auc": ev24_nb["roc_auc"],
                "eval_2024_f1_tuned": ev24_nb["f1"],
                "eval_2024_f1_t050": ev24_nb_def["f1"],
                "eval_2024_precision": ev24_nb["precision"],
                "eval_2024_recall": ev24_nb["recall"],
                "eval_2024_bacc": ev24_nb["balanced_accuracy"],
                "eval_2024_mcc": ev24_nb["mcc"],
                "eval_2024_log_loss": ev24_nb["log_loss"],
                "eval_2024_brier": ev24_nb["brier_score"],
                "eval_2024_ece": ev24_nb["ece"],
            }
        )

        # C. KNNClassifier (Euclidean, distance weighted, K tuned on 2023 using identical subset)
        if run_knn:
            k_knn_cands = [11, 21, 51] if not quick else [11, 21]
            knn_base = KNNClassifier(
                n_neighbors=max(k_knn_cands), metric="euclidean", weights="distance", chunk_size=256, train_chunk_size=2048
            ).fit(Xtr_s[knn_sub_idx], y_cls_tr[knn_sub_idx])
            d_knn_dev, i_knn_dev = knn_base.kneighbors(Xdev_s)
            best_k_knn, best_pr_knn = k_knn_cands[0], -1.0
            for kk in k_knn_cands:
                pk = knn_base.predict_proba_from_neighbors(d_knn_dev, i_knn_dev, n_neighbors=kk, weights="distance")
                prk = float(evaluate_classification(y_cls_dev, (pk >= 0.5).astype(int), y_prob=pk)["average_precision"])
                if prk > best_pr_knn:
                    best_pr_knn, best_k_knn = prk, kk
            p_dev_k = knn_base.predict_proba_from_neighbors(d_knn_dev, i_knn_dev, n_neighbors=best_k_knn, weights="distance")
            best_knn_obj = KNNClassifier(n_neighbors=best_k_knn, metric="euclidean", weights="distance").fit(
                Xtr_s[knn_sub_idx], y_cls_tr[knn_sub_idx]
            )
            p_eval_k = best_knn_obj.predict_proba(Xeval_s)
            t_k = _select_best_threshold_dev(y_cls_dev, p_dev_k)
            ev23_k = evaluate_classification(y_cls_dev, (p_dev_k >= t_k).astype(int), y_prob=p_dev_k)
            ev24_k = evaluate_classification(y_cls_eval, (p_eval_k >= t_k).astype(int), y_prob=p_eval_k)
            ev24_k_def = evaluate_classification(y_cls_eval, (p_eval_k >= 0.5).astype(int), y_prob=p_eval_k)
            pca_cls_rows.append(
                {
                    "model_family": "KNNClassifier",
                    "feature_space": space_name,
                    "n_components": n_comp,
                    "train_scope": f"stratified_subset_n={len(knn_sub_idx)}",
                    "selected_hyperparam": f"K={best_k_knn}, euc, dist",
                    "threshold_2023_tuned": t_k,
                    "dev_2023_pr_auc": ev23_k["average_precision"],
                    "eval_2024_pr_auc": ev24_k["average_precision"],
                    "eval_2024_roc_auc": ev24_k["roc_auc"],
                    "eval_2024_f1_tuned": ev24_k["f1"],
                    "eval_2024_f1_t050": ev24_k_def["f1"],
                    "eval_2024_precision": ev24_k["precision"],
                    "eval_2024_recall": ev24_k["recall"],
                    "eval_2024_bacc": ev24_k["balanced_accuracy"],
                    "eval_2024_mcc": ev24_k["mcc"],
                    "eval_2024_log_loss": ev24_k["log_loss"],
                    "eval_2024_brier": ev24_k["brier_score"],
                    "eval_2024_ece": ev24_k["ece"],
                }
            )

    _run_cls_benchmark(
        space_name="Original_140",
        n_comp=140,
        Xtr_s=X_u3_tr,
        Xdev_s=X_u3_dev,
        Xeval_s=X_u3_eval,
        run_knn=True,
    )
    for k_c in cls_k_list:
        _run_cls_benchmark(
            space_name="PCA",
            n_comp=k_c,
            Xtr_s=Z_u3_tr_all[:, :k_c],
            Xdev_s=Z_u3_dev_all[:, :k_c],
            Xeval_s=Z_u3_eval_all[:, :k_c],
            run_knn=(k_c in (10, 20, 35, 50)),
        )

    pca_cls_df = pd.DataFrame(pca_cls_rows)
    pca_cls_df.to_csv(reports_dir / "pca-classification-results.csv", index=False)

    # 10. Section 17: Cluster-Based Feature Augmentation (A: Orig, B: +OneHot, C: +Distances, D: PCA + Regime)
    def _one_hot(labels: np.ndarray, k: int) -> np.ndarray:
        oh = np.zeros((len(labels), k), dtype=np.float64)
        oh[np.arange(len(labels)), labels] = 1.0
        return oh

    oh_tr = _one_hot(reg_tr_labels, selected_k)
    oh_dev = _one_hot(reg_dev_labels, selected_k)
    oh_eval = _one_hot(reg_eval_labels, selected_k)

    dist_sc = Standardizer().fit(dists_tr)
    d_tr_std = dist_sc.transform(dists_tr)
    d_dev_std = dist_sc.transform(final_kmeans.transform(X_dev_std["U4_calendar_free_full"]))
    d_eval_std = dist_sc.transform(final_kmeans.transform(X_eval_std["U4_calendar_free_full"]))

    aug_configs = [
        ("A_original_140", "A: Original 140", X_u3_tr, X_u3_dev, X_u3_eval),
        ("B_orig_plus_onehot", "B: Orig + Cluster OneHot", np.hstack([X_u3_tr, oh_tr]), np.hstack([X_u3_dev, oh_dev]), np.hstack([X_u3_eval, oh_eval])),
        ("C_orig_plus_distances", "C: Orig + Centroid Dists", np.hstack([X_u3_tr, d_tr_std]), np.hstack([X_u3_dev, d_dev_std]), np.hstack([X_u3_eval, d_eval_std])),
        (
            "D_pca_plus_regime",
            f"D: PCA({best_pca_reg_k}) + Regime",
            np.hstack([Z_u3_tr_all[:, :best_pca_reg_k], oh_tr, d_tr_std]),
            np.hstack([Z_u3_dev_all[:, :best_pca_reg_k], oh_dev, d_dev_std]),
            np.hstack([Z_u3_eval_all[:, :best_pca_reg_k], oh_eval, d_eval_std]),
        ),
    ]

    aug_rows = []
    for key_a, lbl_a, Xa_tr, Xa_dev, Xa_eval in aug_configs:
        # Temperature Regression (Ridge alpha tuned on 2023)
        best_ar, best_rm23, best_rmod = 0.01, float("inf"), None
        for a_v in (1e-3, 1e-2, 1e-1, 1.0):
            rmod = RidgeRegression(alpha=a_v, solver="analytical").fit(Xa_tr, y_reg_tr)
            r23 = evaluate_predictions(y_reg_dev, rmod.predict(Xa_dev))["rmse"]
            if r23 < best_rm23:
                best_rm23, best_ar, best_rmod = r23, a_v, rmod
        assert best_rmod is not None
        r_ev24 = evaluate_predictions(y_reg_eval, best_rmod.predict(Xa_eval), y_persistence=pers_eval, y_climatology=clim_eval)
        aug_rows.append(
            {
                "task": "temperature_regression",
                "representation_key": key_a,
                "representation_label": lbl_a,
                "n_features": int(Xa_tr.shape[1]),
                "selected_hyperparam": f"alpha={best_ar}",
                "dev_2023_primary_metric": best_rm23,
                "eval_2024_primary_metric": r_ev24["rmse"],
                "eval_2024_secondary_metric": r_ev24["mae"],
                "eval_2024_r2_or_roc": r_ev24["r2"],
            }
        )

        # Precipitation Classification (LogReg L2 & threshold tuned on 2023)
        best_l2a, best_lla23, best_lmod = 1e-3, float("inf"), None
        for lam in ([1e-4, 1e-3] if quick else [1e-4, 1e-3, 1e-2]):
            lmod = LogisticRegression(
                l2_lambda=lam, optimizer=Adam(learning_rate=0.01), batch_size=512, max_epochs=cls_epochs, tol=1e-6, seed=seed
            ).fit(Xa_tr, y_cls_tr)
            ll23 = evaluate_classification(y_cls_dev, lmod.predict(Xa_dev), y_prob=lmod.predict_proba(Xa_dev))["log_loss"]
            if ll23 < best_lla23:
                best_lla23, best_l2a, best_lmod = ll23, lam, lmod
        assert best_lmod is not None
        pa_dev = best_lmod.predict_proba(Xa_dev)
        pa_eval = best_lmod.predict_proba(Xa_eval)
        ta = _select_best_threshold_dev(y_cls_dev, pa_dev)
        ca_ev23 = evaluate_classification(y_cls_dev, (pa_dev >= ta).astype(int), y_prob=pa_dev)
        ca_ev24 = evaluate_classification(y_cls_eval, (pa_eval >= ta).astype(int), y_prob=pa_eval)
        aug_rows.append(
            {
                "task": "precipitation_classification",
                "representation_key": key_a,
                "representation_label": lbl_a,
                "n_features": int(Xa_tr.shape[1]),
                "selected_hyperparam": f"l2={best_l2a}, thr={ta:.3f}",
                "dev_2023_primary_metric": ca_ev23["average_precision"],
                "eval_2024_primary_metric": ca_ev24["average_precision"],
                "eval_2024_secondary_metric": ca_ev24["f1"],
                "eval_2024_r2_or_roc": ca_ev24["roc_auc"],
            }
        )

    aug_df = pd.DataFrame(aug_rows)
    aug_df.to_csv(reports_dir / "cluster-augmentation-results.csv", index=False)

    # 11. Section 18: Weather Regime Error Analysis (Temperature Ridge 140F & Classification LogReg 140F)
    full_logreg_140 = LogisticRegression(
        l2_lambda=1e-4, optimizer=Adam(learning_rate=0.01), batch_size=512, max_epochs=cls_epochs, tol=1e-6, seed=seed
    ).fit(X_u3_tr, y_cls_tr)
    full_logreg_140.save(artifacts_dir / "downstream_logreg_u3.json")
    full_ridge.save(artifacts_dir / "downstream_ridge_u3.json")

    prob_eval_140 = full_logreg_140.predict_proba(X_u3_eval)
    pred_eval_140 = (prob_eval_140 >= 0.5).astype(np.int64)

    regime_err_rows = []
    summer_mask_2024 = np.asarray(eval_origins.month.isin([6, 7, 8]), dtype=bool)
    summer_rain_by_regime = {}
    for rid in range(selected_k):
        m = reg_eval_labels == rid
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        ev_reg = evaluate_predictions(y_reg_eval[m], ridge_eval_p[m])
        y_sub_c = y_cls_eval[m]
        p_sub_c = prob_eval_140[m]
        yhat_sub_c = pred_eval_140[m]
        pos_cnt = int(np.sum(y_sub_c == 1))
        summer_rain_by_regime[str(rid)] = {
            "regime_name": regime_names[rid],
            "summer_total_hours": int(np.sum(m & summer_mask_2024)),
            "summer_rain_events": int(np.sum(y_cls_eval[m & summer_mask_2024] == 1)),
        }
        ev_cls = evaluate_classification(y_sub_c, yhat_sub_c, y_prob=p_sub_c)
        n_neg_r = ev_cls["tn"] + ev_cls["fp"]
        n_pos_r = ev_cls["tp"] + ev_cls["fn"]
        regime_err_rows.append(
            {
                "regime_id": rid,
                "regime_name": regime_names[rid],
                "count": cnt,
                "pos_count": pos_cnt,
                "pos_prevalence": float(pos_cnt / cnt),
                "reg_rmse": ev_reg["rmse"],
                "reg_mae": ev_reg["mae"],
                "reg_mbe": ev_reg["mbe"],
                "cls_ap": ev_cls["average_precision"],
                "cls_precision": ev_cls["precision"],
                "cls_recall": ev_cls["recall"],
                "cls_f1": ev_cls["f1"],
                "cls_fpr": float(ev_cls["fp"] / n_neg_r) if n_neg_r > 0 else float("nan"),
                "cls_fnr": float(ev_cls["fn"] / n_pos_r) if n_pos_r > 0 else float("nan"),
                "cls_brier": ev_cls["brier_score"],
            }
        )

    # Transition vs persistent-regime error comparison on 2024 (excluding unknown-previous hours)
    is_transition_2024, is_persistent_2024, is_unknown_prev_2024 = classify_regime_transitions(
        eval_origins, reg_eval_labels
    )
    trans_err_2024 = evaluate_predictions(y_reg_eval[is_transition_2024], ridge_eval_p[is_transition_2024]) if np.any(is_transition_2024) else {"rmse": None, "mae": None}
    pers_err_2024 = evaluate_predictions(y_reg_eval[is_persistent_2024], ridge_eval_p[is_persistent_2024]) if np.any(is_persistent_2024) else {"rmse": None, "mae": None}

    regime_err_df = pd.DataFrame(regime_err_rows)
    _write_json(
        reports_dir / "regime-error-analysis.json",
        {
            "evaluation_period": "eval_2024 (8,760 samples)",
            "temperature_model": "RidgeRegression(alpha=0.01, U3_140F)",
            "classification_model": "LogisticRegression(l2=1e-4, U3_140F, t=0.50)",
            "by_regime": regime_err_rows,
            "summer_2024_rain_by_regime": summer_rain_by_regime,
            "regime_transition_vs_persistent_2024": {
                "transition_hours_count": int(np.sum(is_transition_2024)),
                "transition_reg_rmse": trans_err_2024["rmse"],
                "transition_reg_mae": trans_err_2024["mae"],
                "persistent_hours_count": int(np.sum(is_persistent_2024)),
                "persistent_reg_rmse": pers_err_2024["rmse"],
                "persistent_reg_mae": pers_err_2024["mae"],
                "unknown_previous_hours_count": int(np.sum(is_unknown_prev_2024)),
            },
        },
    )

    # 12. Generate all 22 figures
    pca_u4_2d = NumPyPCA(n_components=2).fit(X_u4_tr)
    z_u4_sample = pca_u4_2d.transform(X_u4_tr[sub_idx_db])
    ts_df_2023 = pd.DataFrame(
        {
            "forecast_origin": dev_df["forecast_origin"],
            "temperature_2m": dev_df["temperature_2m"],
            "regime_id": reg_dev_labels,
        }
    )
    full_lr_pr_2024 = float(
        pca_cls_df[
            (pca_cls_df["model_family"] == "LogisticRegression")
            & (pca_cls_df["feature_space"] == "Original_140")
        ]["eval_2024_pr_auc"].iloc[0]
    )

    generated_figs = generate_unsupervised_figures(
        figures_dir=figures_dir,
        kmeans_df=kmeans_df,
        selected_k=selected_k,
        stability=stability_payload,
        z_sample=z_u4_sample,
        regime_labels_sample=reg_tr_labels[sub_idx_db],
        regime_names=regime_names,
        pc_var_ratios=(
            float(pca_u4_2d.explained_variance_ratio_[0]),
            float(pca_u4_2d.explained_variance_ratio_[1]),
        ),
        profiles_df=profiles_df,
        split_share_df=split_share_df,
        monthly_df=monthly_reg_df,
        trans_matrix=trans_mat,
        ts_df_2023=ts_df_2023,
        k_dist_curves=k_dist_curves,
        chosen_eps=chosen_eps,
        dbscan_df=dbscan_df,
        ward_linkage_matrix=ward_linkage_mat,
        pca_ev_df=pca_ev_df,
        cum_scaled=cum_scaled,
        cum_unscaled=cum_unscaled,
        var_thresholds=var_thresholds,
        loadings_df=loadings_df,
        pca_sweep_df=pca_sweep_df,
        pca_reg_df=pca_reg_df,
        baseline_2024_rmse=float(ev24_ridge["rmse"]),
        pca_cls_df=pca_cls_df,
        full_logreg_pr_2024=full_lr_pr_2024,
        aug_df=aug_df,
        regime_err_df=regime_err_df,
    )

    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    total_elapsed_sec = time.perf_counter() - t_pipeline_start

    # 13. Provenance & Experiment Config
    prov = _git_provenance()
    cfg_body = {
        "quick_mode": quick,
        "seed": seed,
        "selected_k": selected_k,
        "silhouette_sample_size": sil_sample_size,
        "dbscan_subset_size": n_dbscan_sub,
        "hierarchical_subset_size": n_hier_sub,
        "knn_subset_size": int(len(knn_sub_idx)),
        "pca_var_thresholds": var_thresholds,
        "best_pca_reg_k": best_pca_reg_k,
        "best_pca_reg_alpha": best_pca_reg_alpha,
    }
    config_sha = hashlib.sha256(json.dumps(cfg_body, sort_keys=True).encode("utf-8")).hexdigest()
    non_converged_km = int((~kmeans_df["converged"]).sum())
    exp_config = {
        "provenance": {
            **prov,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "datasets": {
            "reg_train_path": str(reg_tr_res),
            "reg_train_sha256": _sha256_file(reg_tr_res),
            "reg_val_path": str(reg_va_res),
            "reg_val_sha256": _sha256_file(reg_va_res),
            "cls_train_path": str(cls_tr_res),
            "cls_train_sha256": _sha256_file(cls_tr_res),
            "cls_val_path": str(cls_va_res),
            "cls_val_sha256": _sha256_file(cls_va_res),
            "sample_counts": {
                "train_2015_2022": int(len(train_df)),
                "dev_2023": int(len(dev_df)),
                "eval_2024": int(len(eval_df)),
                "year_isolated_combined": int(len(dev_df) + len(eval_df)),
            },
        },
        "hyperparameters_and_budgets": cfg_body,
        "config_sha256": config_sha,
        "computational_budget": {
            "total_elapsed_sec": total_elapsed_sec,
            "peak_traced_memory_mb": float(peak_mem_bytes / (1024.0 * 1024.0)),
            "non_converged_kmeans_runs": non_converged_km,
            "transition_accounting": trans_meta,
        },
        "serialization_verification": {
            "kmeans_transform_max_abs_diff": km_reload_diff,
            "pca_transform_max_abs_diff": pca_reload_diff,
        },
        "generated_figures": [p.name for p in generated_figs],
        "holdout_policy": "2025 data was never opened, hashed, predicted, or evaluated.",
    }
    _write_json(reports_dir / "experiment-config.json", exp_config)

    # 14. Write summary.md
    reg_lines = [
        "| Regime | Name | Train % | 2023 % | 2024 % | Temp (°C) | RH (%) | MSLP (hPa) | Cloud (%) | Precip (mm/h) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in profiles_df.iterrows():
        reg_lines.append(
            f"| R{int(r['regime_id'])} | {r['regime_name']} | {r['train_share_pct']:.2f}% | "
            f"{r['dev_2023_share_pct']:.2f}% | {r['eval_2024_share_pct']:.2f}% | "
            f"{r['temp_mean_c']:.2f} | {r['rh_mean_pct']:.1f} | {r['pressure_msl_mean_hpa']:.1f} | "
            f"{r['cloud_cover_mean_pct']:.1f} | {r['precip_mean_mm_h']:.3f} |"
        )

    summary_md = f"""# EarthCast Task 06: Weather Regime Discovery & PCA Dimensionality Reduction

## 1. Chronological Protocol & Evaluation Accounting

- **Training (`2015–2022`)**: {len(train_df):,} origins. Used exclusively to fit `Standardizer`, `KMeans`, `DBSCAN`, `AgglomerativeClustering`, `NumPyPCA`, regime profiles, and downstream models.
- **Development Selection (`dev_2023`)**: {len(dev_df):,} intra-year 2023 origins. Used for downstream `alpha`, `l2_lambda`, `K`, and threshold tuning.
- **Frozen Internal Comparison (`eval_2024`)**: {len(eval_df):,} intra-year 2024 origins. Evaluated once with frozen configurations. Note: 2024 is an internal comparison split, not an untouched holdout test set.
- **Holdout (`2025`)**: Strictly untouched and blocked prior to file reads.

## 2. Discovered Weather Regimes (`K={selected_k}`, `U4_calendar_free_full`, 124 Features)

{chr(10).join(reg_lines)}

- **Stability (`K={selected_k}`)**: Seed `42 vs 123` ARI = {stability_comparisons[0]['ari']:.4f}, NMI = {stability_comparisons[0]['nmi']:.4f}; `2015–18` block vs full ARI = {stability_comparisons[3]['ari']:.4f}.
- **1h Adjacent Transitions**: `{trans_meta['adjacent_1h_pairs']:,}` valid 1h consecutive pairs (`{trans_meta['skipped_gap_boundaries']}` boundary/gap jumps excluded).

## 3. PCA Dimensionality Reduction (`U3_full_features`, 140 Features)

- Minimum components retaining training variance thresholds: **80%: `k={var_thresholds['80%']}`**, **90%: `k={var_thresholds['90%']}`**, **95%: `k={var_thresholds['95%']}`**, **99%: `k={var_thresholds['99%']}`**.
- Full `140F` Ridge (`alpha=0.01`) achieves **2024 RMSE = {ev24_ridge['rmse']:.4f} °C** vs PCA `{best_pca_reg_k}F` Ridge **2024 RMSE = {float(pca_reg_df[(pca_reg_df['model_label']=='Ridge 2023-Selected (PCA)') & (pca_reg_df['n_components']==best_pca_reg_k)]['eval_2024_rmse'].iloc[0]):.4f} °C**.
- Numerical/Reference parity: KMeans controlled ARI vs `sklearn` = {ref_comparison['kmeans_controlled_identical_init']['ari_vs_sklearn']:.4f}; PCA-35 projection Frobenius diff = {ref_comparison['pca_35_vs_sklearn']['subspace_projection_frobenius_diff']:.3e}; save/load `max_abs_diff` = `{km_reload_diff:.3e}` (KMeans) / `{pca_reload_diff:.3e}` (PCA).
- Total runtime: `{total_elapsed_sec:.2f}s`; Peak traced memory: `{peak_mem_bytes / (1024.0 * 1024.0):.1f} MB`.
"""
    (reports_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    return {
        "reports_dir": str(reports_dir),
        "artifacts_dir": str(artifacts_dir),
        "selected_k": selected_k,
        "pca_var_thresholds": var_thresholds,
        "figure_count": len(generated_figs),
        "total_elapsed_sec": total_elapsed_sec,
        "peak_memory_mb": float(peak_mem_bytes / (1024.0 * 1024.0)),
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Task 06 unsupervised learning & PCA experiments.")
    parser.add_argument("--reg-train-path", type=Path, default=DEFAULT_REG_TRAIN_PATH)
    parser.add_argument("--reg-val-path", type=Path, default=DEFAULT_REG_VAL_PATH)
    parser.add_argument("--reg-split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST_PATH)
    parser.add_argument("--cls-train-path", type=Path, default=DEFAULT_CLASSIFICATION_TRAIN_PATH)
    parser.add_argument("--cls-val-path", type=Path, default=DEFAULT_CLASSIFICATION_VAL_PATH)
    parser.add_argument("--cls-split-manifest", type=Path, default=DEFAULT_CLASSIFICATION_SPLIT_MANIFEST)
    parser.add_argument("--feature-manifest", type=Path, default=DEFAULT_FEATURE_MANIFEST)
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_REPORTS_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Run reduced grids/subsets for fast verification.")
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _build_arg_parser().parse_args(argv)
    use_canonical = (
        args.reg_train_path == DEFAULT_REG_TRAIN_PATH
        and args.reg_val_path == DEFAULT_REG_VAL_PATH
        and args.cls_train_path == DEFAULT_CLASSIFICATION_TRAIN_PATH
        and args.cls_val_path == DEFAULT_CLASSIFICATION_VAL_PATH
    )
    res = run_unsupervised_experiments(
        reg_train_path=args.reg_train_path,
        reg_val_path=args.reg_val_path,
        reg_split_manifest_path=args.reg_split_manifest,
        cls_train_path=args.cls_train_path,
        cls_val_path=args.cls_val_path,
        cls_split_manifest_path=args.cls_split_manifest,
        feature_manifest_path=args.feature_manifest,
        reports_dir=args.reports_dir,
        artifacts_dir=args.artifacts_dir,
        quick=args.quick,
        require_canonical_paths=use_canonical,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
