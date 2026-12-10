"""Explainability, walk-forward validation, feature grouping, and block bootstrap uncertainty for Task 07."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from earthcast.classification_metrics import average_precision_score, brier_score_loss
from earthcast.experiments import (
    CURRENT_CONDITION_FEATURES,
    CYCLICAL_CALENDAR_FEATURES,
    FeatureGroupSpec,
    load_feature_manifest,
)
from earthcast.metrics import mean_absolute_error, root_mean_squared_error


EXPLAINABILITY_GROUP_ORDER = [
    "Current temperature",
    "Temperature history",
    "Humidity",
    "Pressure",
    "Precipitation",
    "Cloud cover",
    "Wind",
    "Radiation",
    "Calendar",
    "Weather regime",
]


def assign_explainability_group(feature_name: str) -> str:
    """Map an engineered feature or regime augmentation column into one of 10 physical groups."""
    if feature_name.startswith("regime_"):
        return "Weather regime"
    if feature_name in {"temperature_2m", "dew_point_2m"}:
        return "Current temperature"
    if feature_name.startswith("temperature_2m_") or feature_name.startswith("temperature_change_") or feature_name.startswith("dew_point_2m_"):
        return "Temperature history"
    if "humidity" in feature_name:
        return "Humidity"
    if "pressure" in feature_name:
        return "Pressure"
    if "precipitation" in feature_name:
        return "Precipitation"
    if "cloud_cover" in feature_name:
        return "Cloud cover"
    if "wind" in feature_name:
        return "Wind"
    if "shortwave_radiation" in feature_name:
        return "Radiation"
    return "Calendar"


def build_task07_feature_groups(manifest: dict[str, Any]) -> list[FeatureGroupSpec]:
    """Construct Task 07 feature allowlists A–D from the canonical 140-feature manifest."""
    allowlist = tuple(item["feature_name"] for item in manifest["features"])
    allowset = set(allowlist)

    a_cols = tuple(c for c in CURRENT_CONDITION_FEATURES if c in allowset)
    b_cols = tuple(
        list(a_cols) + [c for c in CYCLICAL_CALENDAR_FEATURES if c in allowset and c not in a_cols]
    )

    from earthcast.classification_experiments import build_classification_feature_groups

    cls_groups = {g.key: g for g in build_classification_feature_groups(manifest)}
    c_cols = cls_groups["C_meteo_history"].features
    d_cols = allowlist

    return [
        FeatureGroupSpec(
            key="A_current_11",
            label="A: Current meteorological conditions (11F)",
            description="11 current-origin ERA5 variables and circular wind components.",
            features=a_cols,
        ),
        FeatureGroupSpec(
            key="B_current_calendar_19",
            label="B: Current conditions + cyclical calendar (19F)",
            description="11 current meteorological features plus 8 cyclical calendar features.",
            features=b_cols,
        ),
        FeatureGroupSpec(
            key="C_meteo_history_87",
            label="C: Historical meteorological features (87F)",
            description="87 meteorological current, lag, rolling, and change features excluding raw calendar labels.",
            features=c_cols,
        ),
        FeatureGroupSpec(
            key="D_full_140",
            label="D: Full engineered feature set (140F)",
            description="Complete 140-feature manifest allowlist.",
            features=d_cols,
        ),
    ]


def _permute_array(X: np.ndarray, cols: list[int], rng: np.random.Generator, *, mode: str, block_size: int) -> np.ndarray:
    """Return copy of X with specified columns permuted either row-wise or by contiguous blocks."""
    X_perm = X.copy()
    n = X.shape[0]
    if mode == "row":
        perm = rng.permutation(n)
        for c in cols:
            X_perm[:, c] = X[perm, c]
        return X_perm
    if mode == "block":
        blocks = [np.arange(s, min(n, s + block_size)) for s in range(0, n, block_size)]
        b_order = rng.permutation(len(blocks))
        idx = np.concatenate([blocks[i] for i in b_order])
        for c in cols:
            X_perm[:, c] = X[idx, c]
        return X_perm
    raise ValueError(f"Unsupported permutation mode: '{mode}'.")


def compute_permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    *,
    task: str,
    mode: str = "row",
    block_size: int = 24,
    n_repeats: int = 3,
    seed: int = 42,
    top_k_indices: list[int] | None = None,
) -> pd.DataFrame:
    """Compute row or block permutation importance on RMSE (regression) or AP (classification)."""
    rng = np.random.default_rng(seed)
    base_pred = predict_fn(X)
    if task == "regression":
        base_score = root_mean_squared_error(y, base_pred)
    elif task == "classification":
        base_score = average_precision_score(y, base_pred)
    else:
        raise ValueError(f"Unsupported task '{task}'.")

    indices = list(range(len(feature_names))) if top_k_indices is None else list(top_k_indices)
    rows = []
    for col_idx in indices:
        deltas = []
        for _ in range(n_repeats):
            X_p = _permute_array(X, [col_idx], rng, mode=mode, block_size=block_size)
            p_pred = predict_fn(X_p)
            if task == "regression":
                sc = root_mean_squared_error(y, p_pred)
                deltas.append(float(sc - base_score))  # positive => worse RMSE when permuted
            else:
                sc = average_precision_score(y, p_pred)
                deltas.append(float(base_score - sc))  # positive => AP drop when permuted
        rows.append(
            {
                "feature_index": int(col_idx),
                "feature_name": str(feature_names[col_idx]),
                "physical_group": assign_explainability_group(str(feature_names[col_idx])),
                "mode": mode,
                "baseline_score": float(base_score),
                "importance_mean": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas)),
            }
        )
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def compute_grouped_permutation_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    *,
    task: str,
    mode: str = "block",
    block_size: int = 24,
    n_repeats: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Permute all features within each physical meteorological group simultaneously."""
    rng = np.random.default_rng(seed)
    base_pred = predict_fn(X)
    if task == "regression":
        base_score = root_mean_squared_error(y, base_pred)
    elif task == "classification":
        base_score = average_precision_score(y, base_pred)
    else:
        raise ValueError(f"Unsupported task '{task}'.")

    grp_cols: dict[str, list[int]] = {g: [] for g in EXPLAINABILITY_GROUP_ORDER}
    for j, name in enumerate(feature_names):
        g = assign_explainability_group(str(name))
        grp_cols.setdefault(g, []).append(j)

    rows = []
    for g_name in EXPLAINABILITY_GROUP_ORDER:
        cols = grp_cols.get(g_name, [])
        if not cols:
            continue
        deltas = []
        for _ in range(n_repeats):
            X_p = _permute_array(X, cols, rng, mode=mode, block_size=block_size)
            p_pred = predict_fn(X_p)
            if task == "regression":
                deltas.append(float(root_mean_squared_error(y, p_pred) - base_score))
            else:
                deltas.append(float(base_score - average_precision_score(y, p_pred)))
        rows.append(
            {
                "physical_group": g_name,
                "feature_count": int(len(cols)),
                "mode": mode,
                "baseline_score": float(base_score),
                "importance_mean": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas)),
            }
        )
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def compute_shap_summary(
    model: Any,
    X_sample: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    *,
    model_label: str,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Compute bounded TreeExplainer mean |SHAP| summary if compatible, returning exact blocker on failure."""
    try:
        import shap  # type: ignore

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            # Binary classifier list [neg, pos]
            arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0], dtype=np.float64)
        else:
            arr = np.asarray(shap_vals, dtype=np.float64)
            if arr.ndim == 3:
                arr = arr[:, :, 1 if arr.shape[2] > 1 else 0]
        mean_abs = np.mean(np.abs(arr), axis=0)
        mean_signed = np.mean(arr, axis=0)
        df = pd.DataFrame(
            {
                "model_label": model_label,
                "feature_name": [str(f) for f in feature_names],
                "physical_group": [assign_explainability_group(str(f)) for f in feature_names],
                "mean_abs_shap": mean_abs,
                "mean_signed_shap": mean_signed,
            }
        ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
        return df, {
            "available": True,
            "model_label": model_label,
            "sample_size": int(X_sample.shape[0]),
            "shap_version": str(getattr(shap, "__version__", "unknown")),
            "blocker": None,
        }
    except Exception as exc:
        return None, {
            "available": False,
            "model_label": model_label,
            "sample_size": int(X_sample.shape[0]),
            "blocker": f"{type(exc).__name__}: {exc}",
        }


def paired_block_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    metric: str,
    block_length: int,
    n_replicates: int = 300,
    seed: int = 42,
    timestamps: pd.DatetimeIndex | np.ndarray | list[Any] | None = None,
    require_contiguous_hourly: bool = True,
    expected_step_hours: float = 1.0,
) -> dict[str, Any]:
    """Paired moving-block bootstrap for metric difference (Model A - Model B) on hourly series."""
    n = len(y_true)
    if n < block_length:
        raise ValueError(f"Series length ({n}) must be >= block_length ({block_length}).")
    if metric not in {"rmse", "mae", "ap", "brier"}:
        raise ValueError(f"Unsupported bootstrap metric '{metric}'.")

    timestamp_verified = False
    valid_starts: np.ndarray | None = None
    if timestamps is not None:
        ts_idx = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
        if len(ts_idx) != n:
            raise ValueError(f"timestamps length ({len(ts_idx)}) must match y_true length ({n}).")
        if block_length == 1:
            valid_starts = np.arange(n, dtype=np.int64)
            timestamp_verified = True
        else:
            step_h = np.diff(ts_idx.view("int64")) / 3.6e12
            step_ok = np.abs(step_h - float(expected_step_hours)) <= 1e-6
            cs = np.concatenate([[0], np.cumsum(step_ok.astype(np.int64))])
            need = block_length - 1
            valid_mask = (cs[need : len(step_ok) + 1] - cs[: len(step_ok) - need + 1]) == need
            valid_starts = np.nonzero(valid_mask)[0].astype(np.int64)
            if len(valid_starts) == 0:
                if require_contiguous_hourly:
                    raise ValueError(
                        f"Timestamps are non-contiguous at {expected_step_hours}h resolution; "
                        f"zero contiguous {block_length}h blocks exist (refusing to treat row gaps as contiguous hours)."
                    )
            else:
                timestamp_verified = True

    def _eval_metric(yt: np.ndarray, yp: np.ndarray) -> float:
        if metric == "rmse":
            return root_mean_squared_error(yt, yp)
        if metric == "mae":
            return mean_absolute_error(yt, yp)
        if metric == "ap":
            return average_precision_score(yt, yp)
        return brier_score_loss(yt, yp)

    val_a = _eval_metric(y_true, pred_a)
    val_b = _eval_metric(y_true, pred_b)
    point_diff = float(val_a - val_b)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / float(block_length)))
    max_start = n - block_length

    diffs = []
    for _ in range(n_replicates):
        if valid_starts is not None and len(valid_starts) > 0:
            starts = rng.choice(valid_starts, size=n_blocks, replace=True)
        else:
            starts = rng.integers(0, max_start + 1, size=n_blocks, dtype=np.int64)
        idx = np.concatenate([np.arange(s, s + block_length) for s in starts])[:n]
        yt_s = y_true[idx]
        if metric == "ap" and len(np.unique(yt_s)) < 2:
            continue
        da = _eval_metric(yt_s, pred_a[idx])
        db = _eval_metric(yt_s, pred_b[idx])
        diffs.append(float(da - db))

    diffs_arr = np.asarray(diffs, dtype=np.float64)
    return {
        "metric": metric,
        "block_length_hours": int(block_length),
        "timestamp_verified": bool(timestamp_verified),
        "contiguous_block_starts": int(len(valid_starts)) if valid_starts is not None else int(max_start + 1),
        "n_replicates_requested": int(n_replicates),
        "n_replicates_valid": int(len(diffs_arr)),
        "model_a_point": float(val_a),
        "model_b_point": float(val_b),
        "point_diff_a_minus_b": point_diff,
        "bootstrap_mean_diff": float(np.mean(diffs_arr)),
        "bootstrap_std_diff": float(np.std(diffs_arr, ddof=1)),
        "ci_95_low": float(np.quantile(diffs_arr, 0.025)),
        "ci_95_high": float(np.quantile(diffs_arr, 0.975)),
    }


def extract_walk_forward_fold_indices(
    origins: pd.DatetimeIndex,
    targets: pd.DatetimeIndex,
    eval_year: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return strictly boundary-isolated (train_idx, eval_idx) for an intra-period walk-forward year.

    Training observations must have BOTH forecast_origin.year < eval_year AND
    target_timestamp.year < eval_year so no 24h target crosses into eval_year.
    Evaluation observations must have BOTH forecast_origin.year == eval_year AND
    target_timestamp.year == eval_year.
    """
    orig_y = origins.year.to_numpy()
    targ_y = targets.year.to_numpy()
    tr_mask = (orig_y < eval_year) & (targ_y < eval_year)
    ev_mask = (orig_y == eval_year) & (targ_y == eval_year)
    return np.where(tr_mask)[0], np.where(ev_mask)[0]
