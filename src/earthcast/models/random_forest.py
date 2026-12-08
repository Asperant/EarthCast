"""Random Forest Regressor and Classifier reusing custom CART trees and Bagging."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from earthcast.models.bagging import BaggingClassifier, BaggingRegressor


def _mean_pairwise_correlation(preds_2d: np.ndarray) -> float:
    """Compute mean off-diagonal Pearson correlation across estimator predictions (M x N)."""
    m = preds_2d.shape[0]
    if m < 2:
        return float("nan")
    centered = preds_2d - np.mean(preds_2d, axis=1, keepdims=True)
    stds = np.sqrt(np.sum(centered * centered, axis=1))
    valid = stds > 1e-12
    if int(np.sum(valid)) < 2:
        return float("nan")
    normed = centered[valid] / stds[valid, None]
    corr = normed @ normed.T
    k = corr.shape[0]
    tri = np.triu_indices(k, k=1)
    return float(np.mean(corr[tri]))


class RandomForestRegressor(BaggingRegressor):
    """Random Forest regressor with bootstrap sampling and per-split feature subsampling."""

    def __init__(
        self,
        *,
        n_estimators: int = 25,
        max_samples: int | float = 1.0,
        bootstrap: bool = True,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = 1.0,
        criterion: str = "squared_error",
        max_bins: int | None = None,
        oob_score: bool = True,
        random_state: int | None = 42,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_samples=max_samples,
            bootstrap=bootstrap,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            criterion=criterion,
            max_bins=max_bins,
            oob_score=oob_score,
            random_state=random_state,
        )

    def compute_tree_prediction_correlation(self, X: pd.DataFrame | ArrayLike) -> float:
        """Estimate average pairwise Pearson correlation across individual tree predictions."""
        preds = self.predict_individual(X)
        return _mean_pairwise_correlation(preds)


class RandomForestClassifier(BaggingClassifier):
    """Random Forest classifier with bootstrap sampling and per-split feature subsampling."""

    def __init__(
        self,
        *,
        n_estimators: int = 25,
        max_samples: int | float = 1.0,
        bootstrap: bool = True,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        criterion: str = "gini",
        max_bins: int | None = None,
        oob_score: bool = True,
        random_state: int | None = 42,
    ) -> None:
        super().__init__(
            n_estimators=n_estimators,
            max_samples=max_samples,
            bootstrap=bootstrap,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            criterion=criterion,
            max_bins=max_bins,
            oob_score=oob_score,
            random_state=random_state,
        )

    def compute_tree_prediction_correlation(self, X: pd.DataFrame | ArrayLike) -> float:
        """Estimate average pairwise Pearson correlation of positive-class tree probabilities."""
        probs = self.predict_individual_proba(X)
        pos_idx = 1 if probs.shape[2] > 1 else 0
        return _mean_pairwise_correlation(probs[:, :, pos_idx])
