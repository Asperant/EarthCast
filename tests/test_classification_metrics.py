from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score as sk_ap
from sklearn.metrics import balanced_accuracy_score as sk_bacc
from sklearn.metrics import brier_score_loss as sk_brier
from sklearn.metrics import confusion_matrix as sk_cm
from sklearn.metrics import f1_score as sk_f1
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.metrics import matthews_corrcoef as sk_mcc
from sklearn.metrics import precision_score as sk_prec
from sklearn.metrics import recall_score as sk_rec
from sklearn.metrics import roc_auc_score as sk_roc_auc

from earthcast.classification_metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    binary_log_loss,
    brier_score_loss,
    calibration_curve_bins,
    confusion_matrix_array,
    confusion_matrix_counts,
    evaluate_classification,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve_points,
    precision_score,
    recall_score,
    roc_auc_score,
    specificity_score,
    trapezoidal_pr_auc,
)


def test_threshold_metrics_and_confusion_matrix_match_sklearn() -> None:
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 0], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 0], dtype=np.int64)

    counts = confusion_matrix_counts(y_true, y_pred)
    assert counts == {"tn": 4, "fp": 2, "fn": 1, "tp": 3}
    np.testing.assert_array_equal(confusion_matrix_array(y_true, y_pred), sk_cm(y_true, y_pred))

    assert accuracy_score(y_true, y_pred) == pytest.approx(0.7)
    assert precision_score(y_true, y_pred) == pytest.approx(sk_prec(y_true, y_pred))
    assert recall_score(y_true, y_pred) == pytest.approx(sk_rec(y_true, y_pred))
    assert specificity_score(y_true, y_pred) == pytest.approx(4.0 / 6.0)
    assert balanced_accuracy_score(y_true, y_pred) == pytest.approx(sk_bacc(y_true, y_pred))
    assert f1_score(y_true, y_pred) == pytest.approx(sk_f1(y_true, y_pred))
    assert matthews_corrcoef(y_true, y_pred) == pytest.approx(sk_mcc(y_true, y_pred))


def test_roc_auc_and_ap_match_sklearn_with_tied_scores() -> None:
    y_true = np.array([0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0], dtype=np.int64)
    # Intentionally include tied scores across different classes
    y_prob = np.array([0.1, 0.8, 0.4, 0.4, 0.9, 0.2, 0.8, 0.4, 0.3, 0.7, 0.2, 0.1])

    assert roc_auc_score(y_true, y_prob) == pytest.approx(sk_roc_auc(y_true, y_prob), abs=1e-12)
    assert average_precision_score(y_true, y_prob) == pytest.approx(sk_ap(y_true, y_prob), abs=1e-12)
    assert brier_score_loss(y_true, y_prob) == pytest.approx(sk_brier(y_true, y_prob), abs=1e-12)
    assert binary_log_loss(y_true, y_prob) == pytest.approx(sk_log_loss(y_true, y_prob), abs=1e-12)

    precisions, recalls, _ = precision_recall_curve_points(y_true, y_prob)
    trap_auc = trapezoidal_pr_auc(y_true, y_prob)
    assert 0.0 <= trap_auc <= 1.0
    assert recalls[-1] == pytest.approx(0.0)
    assert recalls[0] == pytest.approx(1.0)


def test_calibration_curve_bins_and_evaluate_summary() -> None:
    y_true = np.array([0, 0, 0, 1, 0, 1, 1, 1], dtype=np.int64)
    y_prob = np.array([0.05, 0.10, 0.15, 0.20, 0.75, 0.80, 0.90, 0.95])
    cal = calibration_curve_bins(y_true, y_prob, n_bins=5)
    assert 0.0 <= cal["ece"] <= 1.0
    assert sum(b["count"] for b in cal["bins"]) == len(y_true)

    ev = evaluate_classification(y_true, (y_prob >= 0.5).astype(int), y_prob=y_prob)
    assert ev["roc_auc"] == pytest.approx(sk_roc_auc(y_true, y_prob), abs=1e-12)
    assert ev["average_precision"] == pytest.approx(sk_ap(y_true, y_prob), abs=1e-12)
    assert ev["ece"] == pytest.approx(cal["ece"], abs=1e-12)

    # Score-only model (e.g. LinearSVM): probabilistic fields are None
    ev_score = evaluate_classification(y_true, (y_prob >= 0.5).astype(int), y_score=y_prob - 0.5)
    assert ev_score["log_loss"] is None
    assert ev_score["brier_score"] is None
    assert ev_score["roc_auc"] == pytest.approx(sk_roc_auc(y_true, y_prob), abs=1e-12)


def test_invalid_inputs_and_degenerate_targets() -> None:
    from earthcast.classification_metrics import roc_curve_points

    with pytest.raises(ValueError, match="non-empty"):
        accuracy_score([], [])
    with pytest.raises(ValueError, match="matching y_true shape"):
        precision_score([0, 1], [0])
    with pytest.raises(ValueError, match="binary"):
        recall_score([0, 2], [0, 1])
    assert np.isnan(roc_auc_score([0, 0, 0], [0.1, 0.2, 0.3]))
    assert np.isnan(average_precision_score([0, 0, 0], [0.7, 0.8, 0.9]))
    assert average_precision_score([1, 1, 1], [0.7, 0.8, 0.9]) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="both positive and negative"):
        roc_curve_points([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="positive target"):
        precision_recall_curve_points([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        binary_log_loss([0, 1], [-0.1, 0.5])
