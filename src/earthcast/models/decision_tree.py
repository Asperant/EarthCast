"""CART-style Decision Tree Regressor and Classifier implemented from scratch in NumPy."""

from __future__ import annotations

import heapq
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.preprocessing import NotFittedError, _coerce_feature_matrix


@dataclass
class _TreeNode:
    node_id: int
    depth: int
    n_samples: int
    weighted_n_samples: float
    impurity: float
    value: np.ndarray  # scalar [pred] for regression or class probability/count vector
    is_leaf: bool = True
    feature_index: int = -1
    threshold: float = 0.0
    impurity_decrease: float = 0.0
    left_id: int = -1
    right_id: int = -1

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": int(self.node_id),
            "depth": int(self.depth),
            "n_samples": int(self.n_samples),
            "weighted_n_samples": float(self.weighted_n_samples),
            "impurity": float(self.impurity),
            "value": [float(v) for v in self.value],
            "is_leaf": bool(self.is_leaf),
            "feature_index": int(self.feature_index),
            "threshold": float(self.threshold),
            "impurity_decrease": float(self.impurity_decrease),
            "left_id": int(self.left_id),
            "right_id": int(self.right_id),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> _TreeNode:
        return cls(
            node_id=int(data["node_id"]),
            depth=int(data["depth"]),
            n_samples=int(data["n_samples"]),
            weighted_n_samples=float(data["weighted_n_samples"]),
            impurity=float(data["impurity"]),
            value=np.asarray(data["value"], dtype=np.float64),
            is_leaf=bool(data["is_leaf"]),
            feature_index=int(data["feature_index"]),
            threshold=float(data["threshold"]),
            impurity_decrease=float(data["impurity_decrease"]),
            left_id=int(data["left_id"]),
            right_id=int(data["right_id"]),
        )


def _validate_sample_weights(sample_weight: ArrayLike | None, n_samples: int) -> np.ndarray:
    if sample_weight is None:
        return np.ones(n_samples, dtype=np.float64)
    w = np.asarray(sample_weight, dtype=np.float64)
    if w.ndim != 1 or w.shape[0] != n_samples:
        raise ValueError(f"sample_weight must be 1D of length {n_samples}; got shape {w.shape}.")
    if not np.isfinite(w).all() or (w < 0.0).any():
        raise ValueError("sample_weight must contain finite non-negative numbers.")
    if float(np.sum(w)) <= 0.0:
        raise ValueError("Total sample_weight must be strictly positive.")
    return w


def _resolve_max_features(max_features: int | float | str | None, n_features: int) -> int:
    if max_features is None:
        return n_features
    if isinstance(max_features, str):
        if max_features == "sqrt":
            return max(1, int(np.floor(np.sqrt(n_features))))
        if max_features == "log2":
            return max(1, int(np.floor(np.log2(n_features))))
        raise ValueError(f"Unsupported max_features string: '{max_features}'.")
    if isinstance(max_features, bool):
        raise ValueError("max_features cannot be a boolean.")
    if isinstance(max_features, (int, np.integer)):
        mf = int(max_features)
        if mf < 1 or mf > n_features:
            raise ValueError(f"Integer max_features must lie in [1, {n_features}]; got {mf}.")
        return mf
    if isinstance(max_features, (float, np.floating)):
        frac = float(max_features)
        if not np.isfinite(frac) or not (0.0 < frac <= 1.0):
            raise ValueError(f"Float max_features must lie in (0, 1]; got {frac}.")
        return max(1, int(np.ceil(frac * n_features)))
    raise ValueError(f"Unsupported max_features type: {type(max_features).__name__}.")


def gini_impurity(counts: np.ndarray) -> float:
    """Compute Gini impurity from non-negative weighted class counts."""
    tot = float(np.sum(counts))
    if tot <= 0.0:
        return 0.0
    p = counts / tot
    return float(max(0.0, 1.0 - float(np.sum(p * p))))


def entropy_impurity(counts: np.ndarray) -> float:
    """Compute Shannon entropy (base 2) from non-negative weighted class counts."""
    tot = float(np.sum(counts))
    if tot <= 0.0:
        return 0.0
    p = counts / tot
    nz = p > 0.0
    return float(max(0.0, -float(np.sum(p[nz] * np.log2(p[nz])))))


class _BaseCARTTree:
    """Shared CART tree builder, traversal, feature importance, and JSON serialization."""

    def __init__(
        self,
        *,
        criterion: str,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        min_impurity_decrease: float = 0.0,
        max_leaf_nodes: int | None = None,
        max_bins: int | None = None,
        random_state: int | None = None,
    ) -> None:
        if max_depth is not None and int(max_depth) < 1:
            raise ValueError(f"max_depth must be >= 1 or None; got {max_depth}.")
        if int(min_samples_split) < 2:
            raise ValueError(f"min_samples_split must be >= 2; got {min_samples_split}.")
        if int(min_samples_leaf) < 1:
            raise ValueError(f"min_samples_leaf must be >= 1; got {min_samples_leaf}.")
        if float(min_impurity_decrease) < 0.0 or not np.isfinite(min_impurity_decrease):
            raise ValueError(
                f"min_impurity_decrease must be finite and >= 0.0; got {min_impurity_decrease}."
            )
        if max_leaf_nodes is not None and int(max_leaf_nodes) < 2:
            raise ValueError(f"max_leaf_nodes must be >= 2 or None; got {max_leaf_nodes}.")
        if max_bins is not None and int(max_bins) < 2:
            raise ValueError(f"max_bins must be >= 2 or None; got {max_bins}.")

        self.criterion = criterion
        self.max_depth = int(max_depth) if max_depth is not None else None
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.min_impurity_decrease = float(min_impurity_decrease)
        self.max_leaf_nodes = int(max_leaf_nodes) if max_leaf_nodes is not None else None
        self.max_bins = int(max_bins) if max_bins is not None else None
        self.random_state = random_state

        self.nodes_: list[_TreeNode] = []
        self.n_features_in_: int | None = None
        self.n_samples_seen_: int | None = None
        self.feature_names_in_: tuple[str, ...] | None = None
        self.feature_importances_: np.ndarray | None = None
        self.tree_depth_: int = 0
        self.n_leaves_: int = 0
        self.n_nodes_: int = 0
        self.fit_duration_sec_: float = 0.0
        self.metadata_: dict[str, Any] = {}

    @property
    def is_fitted_(self) -> bool:
        return len(self.nodes_) > 0 and self.n_features_in_ is not None

    def _precompute_bins(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, list[np.ndarray]] | None:
        """Optionally discretize features once per fit into quantile bin indices and thresholds."""
        if self.max_bins is None:
            return None
        n_samples, n_features = X.shape
        binned = np.zeros((n_samples, n_features), dtype=np.int32)
        bin_thresholds: list[np.ndarray] = []
        q_grid = np.linspace(0.0, 1.0, self.max_bins + 1)[1:-1]

        for j in range(n_features):
            col = X[:, j]
            c_min = float(np.min(col))
            c_max = float(np.max(col))
            if c_min == c_max:
                bin_thresholds.append(np.empty(0, dtype=np.float64))
                continue
            cuts = np.unique(np.quantile(col, q_grid))
            # Filter cuts strictly inside (c_min, c_max)
            cuts = cuts[(cuts > c_min) & (cuts < c_max)]
            if len(cuts) == 0:
                mid = c_min + 0.5 * (c_max - c_min)
                cuts = np.array([mid], dtype=np.float64)
            binned[:, j] = np.searchsorted(cuts, col, side="right").astype(np.int32)
            bin_thresholds.append(cuts.astype(np.float64))
        return binned, bin_thresholds

    def _evaluate_best_split_for_node(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        idx: np.ndarray,
        total_weight: float,
        rng: np.random.Generator,
        n_feat_sub: int,
        binned_data: tuple[np.ndarray, list[np.ndarray]] | None,
    ) -> tuple[int, float, float, np.ndarray, np.ndarray] | None:
        """Find best split (feature_idx, threshold, gain_weighted_frac, left_idx, right_idx)."""
        raise NotImplementedError

    def _make_leaf_node(
        self, node_id: int, depth: int, idx: np.ndarray, y: np.ndarray, w: np.ndarray
    ) -> _TreeNode:
        raise NotImplementedError

    def _fit_tree(
        self,
        X: pd.DataFrame | ArrayLike,
        y_arr: np.ndarray,
        *,
        sample_weight: ArrayLike | None = None,
        feature_names: tuple[str, ...] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        t0 = time.perf_counter()
        explicit_names = tuple(feature_names) if feature_names is not None else None
        X_arr, inferred_names = _coerce_feature_matrix(X)
        n_samples, n_features = X_arr.shape
        if y_arr.shape[0] != n_samples:
            raise ValueError(f"X rows ({n_samples}) != y length ({y_arr.shape[0]}).")
        w_arr = _validate_sample_weights(sample_weight, n_samples)

        if explicit_names is not None:
            if len(explicit_names) != n_features:
                raise ValueError("feature_names length does not match X columns.")
            resolved_names: tuple[str, ...] | None = explicit_names
        else:
            resolved_names = inferred_names

        n_feat_sub = _resolve_max_features(self.max_features, n_features)
        rng = np.random.default_rng(self.random_state)
        total_weight = float(np.sum(w_arr))
        binned_data = self._precompute_bins(X_arr)

        self.nodes_ = []
        all_idx = np.arange(n_samples, dtype=np.int64)
        root = self._make_leaf_node(0, 0, all_idx, y_arr, w_arr)
        self.nodes_.append(root)

        if self.max_leaf_nodes is None:
            # Depth-first stack expansion
            stack: list[tuple[int, np.ndarray]] = [(0, all_idx)]
            while stack:
                node_id, idx = stack.pop()
                node = self.nodes_[node_id]
                if not self._can_split_node(node, len(idx)):
                    continue
                split = self._evaluate_best_split_for_node(
                    X_arr, y_arr, w_arr, idx, total_weight, rng, n_feat_sub, binned_data
                )
                if split is None:
                    continue
                feat_idx, thresh, imp_dec, left_idx, right_idx = split
                if imp_dec < self.min_impurity_decrease - 1e-15:
                    continue
                left_id = len(self.nodes_)
                left_node = self._make_leaf_node(left_id, node.depth + 1, left_idx, y_arr, w_arr)
                self.nodes_.append(left_node)
                right_id = len(self.nodes_)
                right_node = self._make_leaf_node(right_id, node.depth + 1, right_idx, y_arr, w_arr)
                self.nodes_.append(right_node)

                node.is_leaf = False
                node.feature_index = feat_idx
                node.threshold = thresh
                node.impurity_decrease = imp_dec
                node.left_id = left_id
                node.right_id = right_id

                stack.append((right_id, right_idx))
                stack.append((left_id, left_idx))
        else:
            # Best-first expansion by weighted impurity decrease up to max_leaf_nodes
            tie_seq = 0
            heap_items: list[tuple[float, int, int, int, float, float, np.ndarray, np.ndarray]] = []
            if self._can_split_node(root, len(all_idx)):
                sp = self._evaluate_best_split_for_node(
                    X_arr, y_arr, w_arr, all_idx, total_weight, rng, n_feat_sub, binned_data
                )
                if sp is not None and sp[2] >= self.min_impurity_decrease - 1e-15:
                    heapq.heappush(
                        heap_items, (-sp[2], tie_seq, 0, sp[0], sp[1], sp[2], sp[3], sp[4])
                    )
                    tie_seq += 1

            cur_leaves = 1
            while heap_items and cur_leaves < self.max_leaf_nodes:
                _, _, node_id, feat_idx, thresh, imp_dec, left_idx, right_idx = heapq.heappop(
                    heap_items
                )
                node = self.nodes_[node_id]
                left_id = len(self.nodes_)
                left_node = self._make_leaf_node(left_id, node.depth + 1, left_idx, y_arr, w_arr)
                self.nodes_.append(left_node)
                right_id = len(self.nodes_)
                right_node = self._make_leaf_node(right_id, node.depth + 1, right_idx, y_arr, w_arr)
                self.nodes_.append(right_node)

                node.is_leaf = False
                node.feature_index = feat_idx
                node.threshold = thresh
                node.impurity_decrease = imp_dec
                node.left_id = left_id
                node.right_id = right_id
                cur_leaves += 1

                for cid, cidx, cnode in ((left_id, left_idx, left_node), (right_id, right_idx, right_node)):
                    if self._can_split_node(cnode, len(cidx)):
                        csp = self._evaluate_best_split_for_node(
                            X_arr, y_arr, w_arr, cidx, total_weight, rng, n_feat_sub, binned_data
                        )
                        if csp is not None and csp[2] >= self.min_impurity_decrease - 1e-15:
                            heapq.heappush(
                                heap_items,
                                (-csp[2], tie_seq, cid, csp[0], csp[1], csp[2], csp[3], csp[4]),
                            )
                            tie_seq += 1

        importances = np.zeros(n_features, dtype=np.float64)
        max_d = 0
        leaves = 0
        for nd in self.nodes_:
            if nd.depth > max_d:
                max_d = nd.depth
            if nd.is_leaf:
                leaves += 1
            else:
                importances[nd.feature_index] += nd.impurity_decrease

        imp_sum = float(np.sum(importances))
        if imp_sum > 0.0:
            importances = importances / imp_sum

        self.n_features_in_ = n_features
        self.n_samples_seen_ = n_samples
        self.feature_names_in_ = resolved_names
        self.feature_importances_ = importances
        self.tree_depth_ = max_d
        self.n_leaves_ = leaves
        self.n_nodes_ = len(self.nodes_)
        self.fit_duration_sec_ = time.perf_counter() - t0
        self.metadata_ = dict(metadata) if metadata is not None else {}

    def _can_split_node(self, node: _TreeNode, n_idx: int) -> bool:
        if node.impurity <= 1e-15:
            return False
        if n_idx < self.min_samples_split:
            return False
        if n_idx < 2 * self.min_samples_leaf:
            return False
        if self.max_depth is not None and node.depth >= self.max_depth:
            return False
        return True

    def _traverse_leaf_ids(self, X_arr: np.ndarray) -> np.ndarray:
        """Vectorized slice traversal returning leaf node ID for every row."""
        n_samples = X_arr.shape[0]
        leaf_ids = np.empty(n_samples, dtype=np.int64)
        stack: list[tuple[int, np.ndarray]] = [(0, np.arange(n_samples, dtype=np.int64))]
        while stack:
            nid, idx = stack.pop()
            if idx.size == 0:
                continue
            nd = self.nodes_[nid]
            if nd.is_leaf:
                leaf_ids[idx] = nid
            else:
                go_left = X_arr[idx, nd.feature_index] <= nd.threshold
                if np.any(go_left):
                    stack.append((nd.left_id, idx[go_left]))
                if np.any(~go_left):
                    stack.append((nd.right_id, idx[~go_left]))
        return leaf_ids

    def apply(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        """Return the leaf node ID for each sample in X."""
        if not self.is_fitted_:
            raise NotFittedError(f"{type(self).__name__} must be fitted before apply.")
        X_arr, _ = _coerce_feature_matrix(
            X,
            expected_feature_names=self.feature_names_in_ if isinstance(X, pd.DataFrame) else None,
            expected_n_features=self.n_features_in_,
        )
        return self._traverse_leaf_ids(X_arr)

    def _base_state(self) -> dict[str, Any]:
        return {
            "class_name": type(self).__name__,
            "criterion": self.criterion,
            "max_depth": self.max_depth,
            "min_samples_split": self.min_samples_split,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "min_impurity_decrease": self.min_impurity_decrease,
            "max_leaf_nodes": self.max_leaf_nodes,
            "max_bins": self.max_bins,
            "random_state": self.random_state,
            "n_features_in": self.n_features_in_,
            "n_samples_seen": self.n_samples_seen_,
            "feature_names_in": list(self.feature_names_in_) if self.feature_names_in_ else None,
            "feature_importances": (
                self.feature_importances_.tolist() if self.feature_importances_ is not None else None
            ),
            "tree_depth": self.tree_depth_,
            "n_leaves": self.n_leaves_,
            "n_nodes": self.n_nodes_,
            "fit_duration_sec": self.fit_duration_sec_,
            "metadata": self.metadata_,
            "nodes": [n.to_dict() for n in self.nodes_],
        }

    def save(self, path: Path | str) -> Path:
        if not self.is_fitted_:
            raise NotFittedError(f"{type(self).__name__} must be fitted before saving.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_state(), indent=2), encoding="utf-8")  # type: ignore[attr-defined]
        return target


class DecisionTreeRegressor(_BaseCARTTree):
    """CART-style regression tree minimizing weighted squared error / variance."""

    VALID_CRITERIA = ("squared_error", "variance_reduction")

    def __init__(
        self,
        *,
        criterion: str = "squared_error",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        min_impurity_decrease: float = 0.0,
        max_leaf_nodes: int | None = None,
        max_bins: int | None = None,
        random_state: int | None = None,
    ) -> None:
        if criterion not in self.VALID_CRITERIA:
            raise ValueError(
                f"DecisionTreeRegressor criterion must be one of {self.VALID_CRITERIA}; got '{criterion}'."
            )
        super().__init__(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            min_impurity_decrease=min_impurity_decrease,
            max_leaf_nodes=max_leaf_nodes,
            max_bins=max_bins,
            random_state=random_state,
        )

    def _make_leaf_node(
        self, node_id: int, depth: int, idx: np.ndarray, y: np.ndarray, w: np.ndarray
    ) -> _TreeNode:
        y_n = y[idx]
        w_n = w[idx]
        w_sum = float(np.sum(w_n))
        mean_val = float(np.sum(w_n * y_n) / w_sum)
        diff = y_n - mean_val
        mse = float(np.sum(w_n * diff * diff) / w_sum)
        return _TreeNode(
            node_id=node_id,
            depth=depth,
            n_samples=int(len(idx)),
            weighted_n_samples=w_sum,
            impurity=mse,
            value=np.array([mean_val], dtype=np.float64),
        )

    def _evaluate_best_split_for_node(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        idx: np.ndarray,
        total_weight: float,
        rng: np.random.Generator,
        n_feat_sub: int,
        binned_data: tuple[np.ndarray, list[np.ndarray]] | None,
    ) -> tuple[int, float, float, np.ndarray, np.ndarray] | None:
        n_node = len(idx)
        n_features = X.shape[1]
        feat_candidates = (
            np.arange(n_features, dtype=np.int64)
            if n_feat_sub == n_features
            else np.sort(rng.choice(n_features, size=n_feat_sub, replace=False))
        )

        y_n = y[idx]
        w_n = w[idx]
        w_tot = float(np.sum(w_n))
        y_mean = float(np.sum(w_n * y_n) / w_tot)
        y_c = y_n - y_mean
        wy_c = w_n * y_c

        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0
        min_leaf = self.min_samples_leaf

        if binned_data is None:
            for j in feat_candidates:
                col = X[idx, j]
                c_min = float(np.min(col))
                c_max = float(np.max(col))
                if c_min == c_max:
                    continue
                order = np.argsort(col, kind="mergesort")
                x_s = col[order]
                w_s = w_n[order]
                wy_s = wy_c[order]

                valid_step = x_s[1:] > x_s[:-1]
                # Enforce min_samples_leaf on left and right splits
                if min_leaf > 1:
                    valid_step[: min_leaf - 1] = False
                    valid_step[n_node - min_leaf :] = False
                if not np.any(valid_step):
                    continue

                pos = np.where(valid_step)[0]
                cum_w = np.cumsum(w_s)
                cum_wy = np.cumsum(wy_s)

                w_l = cum_w[pos]
                w_r = w_tot - w_l
                ok = (w_l > 0.0) & (w_r > 0.0)
                if not np.any(ok):
                    continue
                pos = pos[ok]
                w_l = w_l[ok]
                w_r = w_r[ok]
                s_l = cum_wy[pos]
                # Because y_c is centered around node mean, sum_tot == 0 -> s_r = -s_l
                proxy = (s_l * s_l) / w_l + (s_l * s_l) / w_r
                local_best = int(np.argmax(proxy))
                gain = float(proxy[local_best] / total_weight)
                if gain > best_gain + 1e-12:
                    p_idx = int(pos[local_best])
                    best_gain = gain
                    best_feat = int(j)
                    best_thresh = float(x_s[p_idx] + 0.5 * (x_s[p_idx + 1] - x_s[p_idx]))
        else:
            binned, bin_thresholds = binned_data
            for j in feat_candidates:
                cuts = bin_thresholds[j]
                if len(cuts) == 0:
                    continue
                b_n = binned[idx, j]
                n_bins = len(cuts) + 1
                cnt_b = np.bincount(b_n, minlength=n_bins)
                w_b = np.bincount(b_n, weights=w_n, minlength=n_bins)
                wy_b = np.bincount(b_n, weights=wy_c, minlength=n_bins)

                cum_cnt = np.cumsum(cnt_b[:-1])
                cum_w = np.cumsum(w_b[:-1])
                cum_wy = np.cumsum(wy_b[:-1])
                w_r = w_tot - cum_w
                cnt_r = n_node - cum_cnt
                ok = (cum_cnt >= min_leaf) & (cnt_r >= min_leaf) & (cum_w > 0.0) & (w_r > 0.0)
                if not np.any(ok):
                    continue
                proxy = np.where(ok, (cum_wy * cum_wy) / np.maximum(1e-30, cum_w) + (cum_wy * cum_wy) / np.maximum(1e-30, w_r), -1.0)
                local_best = int(np.argmax(proxy))
                gain = float(proxy[local_best] / total_weight)
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feat = int(j)
                    best_thresh = float(cuts[local_best])

        if best_feat < 0 or best_gain <= 0.0:
            return None

        col_best = X[idx, best_feat]
        go_left = col_best <= best_thresh
        left_idx = idx[go_left]
        right_idx = idx[~go_left]
        if len(left_idx) < min_leaf or len(right_idx) < min_leaf:
            return None
        return best_feat, best_thresh, best_gain, left_idx, right_idx

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        sample_weight: ArrayLike | None = None,
        feature_names: tuple[str, ...] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DecisionTreeRegressor:
        y_arr = np.asarray(y, dtype=np.float64)
        if y_arr.ndim != 1 or y_arr.size == 0:
            raise ValueError(f"y must be a non-empty 1D array; got shape {y_arr.shape}.")
        if not np.isfinite(y_arr).all():
            raise ValueError("y contains NaN or infinite values.")
        self._fit_tree(
            X, y_arr, sample_weight=sample_weight, feature_names=feature_names, metadata=metadata
        )
        return self

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        if not self.is_fitted_:
            raise NotFittedError("DecisionTreeRegressor must be fitted before predict.")
        leaf_ids = self.apply(X)
        leaf_vals = np.array([nd.value[0] for nd in self.nodes_], dtype=np.float64)
        return leaf_vals[leaf_ids]

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_:
            raise NotFittedError("DecisionTreeRegressor must be fitted before serialization.")
        return self._base_state()

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> DecisionTreeRegressor:
        model = cls(
            criterion=str(state["criterion"]),
            max_depth=state["max_depth"],
            min_samples_split=int(state["min_samples_split"]),
            min_samples_leaf=int(state["min_samples_leaf"]),
            max_features=state["max_features"],
            min_impurity_decrease=float(state["min_impurity_decrease"]),
            max_leaf_nodes=state["max_leaf_nodes"],
            max_bins=state["max_bins"],
            random_state=state["random_state"],
        )
        model.nodes_ = [_TreeNode.from_dict(d) for d in state["nodes"]]
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        imp = state.get("feature_importances")
        model.feature_importances_ = np.asarray(imp, dtype=np.float64) if imp is not None else None
        model.tree_depth_ = int(state["tree_depth"])
        model.n_leaves_ = int(state["n_leaves"])
        model.n_nodes_ = int(state["n_nodes"])
        model.fit_duration_sec_ = float(state.get("fit_duration_sec", 0.0))
        model.metadata_ = dict(state.get("metadata", {}))
        return model

    @classmethod
    def load(cls, path: Path | str) -> DecisionTreeRegressor:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))


class DecisionTreeClassifier(_BaseCARTTree):
    """CART-style classification tree using Gini impurity or Entropy / Information Gain."""

    VALID_CRITERIA = ("gini", "entropy", "information_gain")

    def __init__(
        self,
        *,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = None,
        min_impurity_decrease: float = 0.0,
        max_leaf_nodes: int | None = None,
        max_bins: int | None = None,
        random_state: int | None = None,
    ) -> None:
        if criterion not in self.VALID_CRITERIA:
            raise ValueError(
                f"DecisionTreeClassifier criterion must be one of {self.VALID_CRITERIA}; got '{criterion}'."
            )
        super().__init__(
            criterion=criterion,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            min_impurity_decrease=min_impurity_decrease,
            max_leaf_nodes=max_leaf_nodes,
            max_bins=max_bins,
            random_state=random_state,
        )
        self.classes_: np.ndarray | None = None
        self.n_classes_: int = 0

    def _impurity_vec(self, counts: np.ndarray, totals: np.ndarray) -> np.ndarray:
        """Vectorized Gini or Entropy computation along axis=-1."""
        safe_tot = np.maximum(1e-30, totals)[..., None]
        probs = counts / safe_tot
        if self.criterion == "gini":
            return np.maximum(0.0, 1.0 - np.sum(probs * probs, axis=-1))
        # entropy / information_gain
        with np.errstate(divide="ignore", invalid="ignore"):
            log_p = np.where(probs > 0.0, np.log2(np.maximum(1e-300, probs)), 0.0)
        return np.maximum(0.0, -np.sum(probs * log_p, axis=-1))

    def _make_leaf_node(
        self, node_id: int, depth: int, idx: np.ndarray, y: np.ndarray, w: np.ndarray
    ) -> _TreeNode:
        y_n = y[idx].astype(np.int64)
        w_n = w[idx]
        counts = np.bincount(y_n, weights=w_n, minlength=self.n_classes_).astype(np.float64)
        w_sum = float(np.sum(counts))
        probs = counts / w_sum
        imp = gini_impurity(counts) if self.criterion == "gini" else entropy_impurity(counts)
        return _TreeNode(
            node_id=node_id,
            depth=depth,
            n_samples=int(len(idx)),
            weighted_n_samples=w_sum,
            impurity=imp,
            value=probs,
        )

    def _evaluate_best_split_for_node(
        self,
        X: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        idx: np.ndarray,
        total_weight: float,
        rng: np.random.Generator,
        n_feat_sub: int,
        binned_data: tuple[np.ndarray, list[np.ndarray]] | None,
    ) -> tuple[int, float, float, np.ndarray, np.ndarray] | None:
        n_node = len(idx)
        n_features = X.shape[1]
        feat_candidates = (
            np.arange(n_features, dtype=np.int64)
            if n_feat_sub == n_features
            else np.sort(rng.choice(n_features, size=n_feat_sub, replace=False))
        )

        y_n = y[idx].astype(np.int64)
        w_n = w[idx]
        tot_counts = np.bincount(y_n, weights=w_n, minlength=self.n_classes_).astype(np.float64)
        w_tot = float(np.sum(tot_counts))
        parent_imp = gini_impurity(tot_counts) if self.criterion == "gini" else entropy_impurity(tot_counts)

        # Build (n_node, n_classes) weighted indicator matrix once for node
        WY = np.zeros((n_node, self.n_classes_), dtype=np.float64)
        WY[np.arange(n_node), y_n] = w_n

        best_gain = 0.0
        best_feat = -1
        best_thresh = 0.0
        min_leaf = self.min_samples_leaf

        if binned_data is None:
            for j in feat_candidates:
                col = X[idx, j]
                c_min = float(np.min(col))
                c_max = float(np.max(col))
                if c_min == c_max:
                    continue
                order = np.argsort(col, kind="mergesort")
                x_s = col[order]
                wy_s = WY[order]

                valid_step = x_s[1:] > x_s[:-1]
                if min_leaf > 1:
                    valid_step[: min_leaf - 1] = False
                    valid_step[n_node - min_leaf :] = False
                if not np.any(valid_step):
                    continue

                pos = np.where(valid_step)[0]
                cum_wy = np.cumsum(wy_s, axis=0)
                cnt_l = cum_wy[pos]
                w_l = np.sum(cnt_l, axis=1)
                w_r = w_tot - w_l
                ok = (w_l > 0.0) & (w_r > 0.0)
                if not np.any(ok):
                    continue
                pos = pos[ok]
                cnt_l = cnt_l[ok]
                w_l = w_l[ok]
                w_r = w_r[ok]
                cnt_r = tot_counts[None, :] - cnt_l

                imp_l = self._impurity_vec(cnt_l, w_l)
                imp_r = self._impurity_vec(cnt_r, w_r)
                child_imp = (w_l * imp_l + w_r * imp_r) / w_tot
                ig = parent_imp - child_imp
                local_best = int(np.argmax(ig))
                gain = float((w_tot / total_weight) * ig[local_best])
                if gain > best_gain + 1e-12:
                    p_idx = int(pos[local_best])
                    best_gain = gain
                    best_feat = int(j)
                    best_thresh = float(x_s[p_idx] + 0.5 * (x_s[p_idx + 1] - x_s[p_idx]))
        else:
            binned, bin_thresholds = binned_data
            for j in feat_candidates:
                cuts = bin_thresholds[j]
                if len(cuts) == 0:
                    continue
                b_n = binned[idx, j]
                n_bins = len(cuts) + 1
                cnt_b = np.bincount(b_n, minlength=n_bins)
                wy_b = np.zeros((n_bins, self.n_classes_), dtype=np.float64)
                for c in range(self.n_classes_):
                    wy_b[:, c] = np.bincount(b_n, weights=WY[:, c], minlength=n_bins)

                cum_cnt = np.cumsum(cnt_b[:-1])
                cnt_r_all = n_node - cum_cnt
                cnt_l = np.cumsum(wy_b[:-1], axis=0)
                w_l = np.sum(cnt_l, axis=1)
                w_r = w_tot - w_l
                ok = (cum_cnt >= min_leaf) & (cnt_r_all >= min_leaf) & (w_l > 0.0) & (w_r > 0.0)
                if not np.any(ok):
                    continue
                cnt_r = tot_counts[None, :] - cnt_l
                imp_l = self._impurity_vec(cnt_l, w_l)
                imp_r = self._impurity_vec(cnt_r, w_r)
                child_imp = (w_l * imp_l + w_r * imp_r) / np.maximum(1e-30, w_tot)
                ig = np.where(ok, parent_imp - child_imp, -1.0)
                local_best = int(np.argmax(ig))
                gain = float((w_tot / total_weight) * ig[local_best])
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feat = int(j)
                    best_thresh = float(cuts[local_best])

        if best_feat < 0 or best_gain <= 0.0:
            return None

        col_best = X[idx, best_feat]
        go_left = col_best <= best_thresh
        left_idx = idx[go_left]
        right_idx = idx[~go_left]
        if len(left_idx) < min_leaf or len(right_idx) < min_leaf:
            return None
        return best_feat, best_thresh, best_gain, left_idx, right_idx

    def fit(
        self,
        X: pd.DataFrame | ArrayLike,
        y: ArrayLike,
        *,
        sample_weight: ArrayLike | None = None,
        feature_names: tuple[str, ...] | list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DecisionTreeClassifier:
        y_raw = np.asarray(y)
        if y_raw.ndim != 1 or y_raw.size == 0:
            raise ValueError(f"y must be a non-empty 1D array; got shape {y_raw.shape}.")
        try:
            y_f = y_raw.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError("y must contain numeric class labels.") from exc
        if not np.isfinite(y_f).all():
            raise ValueError("y contains NaN or infinite values.")

        classes, y_encoded = np.unique(y_raw, return_inverse=True)
        self.classes_ = classes
        self.n_classes_ = int(len(classes))
        self._fit_tree(
            X,
            y_encoded.astype(np.float64),
            sample_weight=sample_weight,
            feature_names=feature_names,
            metadata=metadata,
        )
        return self

    def predict_proba(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        if not self.is_fitted_ or self.classes_ is None:
            raise NotFittedError("DecisionTreeClassifier must be fitted before predict_proba.")
        leaf_ids = self.apply(X)
        leaf_probs = np.vstack([nd.value for nd in self.nodes_])
        return leaf_probs[leaf_ids]

    def predict(self, X: pd.DataFrame | ArrayLike) -> np.ndarray:
        probs = self.predict_proba(X)
        assert self.classes_ is not None
        return self.classes_[np.argmax(probs, axis=1)]

    def to_state(self) -> dict[str, Any]:
        if not self.is_fitted_ or self.classes_ is None:
            raise NotFittedError("DecisionTreeClassifier must be fitted before serialization.")
        state = self._base_state()
        state["classes"] = [int(c) if isinstance(c, (int, np.integer)) else float(c) for c in self.classes_]
        return state

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> DecisionTreeClassifier:
        model = cls(
            criterion=str(state["criterion"]),
            max_depth=state["max_depth"],
            min_samples_split=int(state["min_samples_split"]),
            min_samples_leaf=int(state["min_samples_leaf"]),
            max_features=state["max_features"],
            min_impurity_decrease=float(state["min_impurity_decrease"]),
            max_leaf_nodes=state["max_leaf_nodes"],
            max_bins=state["max_bins"],
            random_state=state["random_state"],
        )
        model.classes_ = np.asarray(state["classes"])
        model.n_classes_ = int(len(model.classes_))
        model.nodes_ = [_TreeNode.from_dict(d) for d in state["nodes"]]
        model.n_features_in_ = int(state["n_features_in"])
        model.n_samples_seen_ = int(state["n_samples_seen"])
        names = state.get("feature_names_in")
        model.feature_names_in_ = tuple(names) if names is not None else None
        imp = state.get("feature_importances")
        model.feature_importances_ = np.asarray(imp, dtype=np.float64) if imp is not None else None
        model.tree_depth_ = int(state["tree_depth"])
        model.n_leaves_ = int(state["n_leaves"])
        model.n_nodes_ = int(state["n_nodes"])
        model.fit_duration_sec_ = float(state.get("fit_duration_sec", 0.0))
        model.metadata_ = dict(state.get("metadata", {}))
        return model

    @classmethod
    def load(cls, path: Path | str) -> DecisionTreeClassifier:
        return cls.from_state(json.loads(Path(path).read_text(encoding="utf-8")))
