from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from earthcast.preprocessing import NotFittedError, Standardizer


def test_standardizer_fits_train_only_and_matches_sklearn(tmp_path) -> None:
    rng = np.random.default_rng(7)
    X_train = rng.normal(loc=[15.0, 1013.0, 0.0], scale=[5.0, 6.0, 1.0], size=(120, 3))
    X_train[:, 2] = 42.0  # constant zero-variance feature
    X_val = rng.normal(loc=[30.0, 990.0, 99.0], scale=[8.0, 10.0, 1.0], size=(40, 3))
    X_val[:, 2] = 42.0

    scaler = Standardizer().fit(X_train, feature_names=["temp", "press", "const"])
    sk = StandardScaler().fit(X_train)

    assert scaler.mean_ == pytest.approx(sk.mean_)
    assert scaler.scale_ == pytest.approx(sk.scale_)
    assert list(scaler.constant_mask_) == [False, False, True]

    Z_train = scaler.transform(X_train)
    Z_val = scaler.transform(X_val)
    assert Z_train.dtype == np.float64
    assert np.allclose(Z_train[:, :2].mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(Z_train[:, :2].std(axis=0, ddof=0), 1.0, atol=1e-12)
    assert np.all(Z_train[:, 2] == 0.0)
    assert np.allclose(Z_val, sk.transform(X_val), atol=1e-12)

    # Validation values must not change scaler statistics
    mean_before = scaler.mean_.copy()
    scale_before = scaler.scale_.copy()
    _ = scaler.transform(X_val * 500.0)
    assert np.array_equal(scaler.mean_, mean_before)
    assert np.array_equal(scaler.scale_, scale_before)

    # Inverse transform round-trip
    assert np.allclose(scaler.inverse_transform(Z_val), X_val, atol=1e-12)

    # Save / load consistency
    saved = scaler.save(tmp_path / "scaler.json")
    loaded = Standardizer.load(saved)
    assert np.array_equal(loaded.transform(X_val), Z_val)


def test_standardizer_validation_and_feature_ordering() -> None:
    scaler = Standardizer()
    with pytest.raises(NotFittedError):
        scaler.transform(np.array([[1.0, 2.0]]))

    train_df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [10.0, 20.0, 30.0]})
    scaler.fit(train_df)

    # Wrong column order must raise ValueError
    with pytest.raises(ValueError, match="order"):
        scaler.transform(train_df[["b", "a"]])

    # Wrong feature count must raise ValueError
    with pytest.raises(ValueError, match="Expected 2 features"):
        scaler.transform(np.array([[1.0, 2.0, 3.0]]))

    # NaN / inf must be rejected
    with pytest.raises(ValueError, match="NaN or infinite"):
        scaler.fit(np.array([[1.0, np.nan], [2.0, 3.0]]))
    with pytest.raises(ValueError, match="NaN or infinite"):
        scaler.transform(np.array([[1.0, np.inf]]))
