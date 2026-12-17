from __future__ import annotations

import numpy as np
import pytest

from earthcast.models.iterative_regression import compute_linear_objective_and_grads
from earthcast.optimization import (
    Adam,
    GradientDescent,
    Momentum,
    RMSProp,
    finite_difference_gradient_check,
    iter_batches,
)


def test_gradient_descent_single_step_and_reset() -> None:
    gd = GradientDescent(learning_rate=0.1)
    params = [np.array([2.0, -4.0]), np.array([1.0])]
    grads = [np.array([1.5, -2.0]), np.array([0.5])]
    updated = gd.step(params, grads)
    assert gd.update_count == 1
    assert updated[0] == pytest.approx([1.85, -3.8])
    assert updated[1] == pytest.approx([0.95])
    gd.reset()
    assert gd.update_count == 0
    assert gd.state == {}


def test_momentum_exact_first_two_updates() -> None:
    mom = Momentum(learning_rate=0.1, beta=0.9)
    p0 = [np.array([1.0, 2.0])]
    g1 = [np.array([0.5, -1.0])]
    # Step 1: v1 = [0.5, -1.0], p1 = [1.0 - 0.05, 2.0 + 0.1] = [0.95, 2.1]
    p1 = mom.step(p0, g1)
    assert p1[0] == pytest.approx([0.95, 2.1])

    g2 = [np.array([1.0, 0.0])]
    # Step 2: v2 = 0.9*[0.5, -1.0] + [1.0, 0.0] = [1.45, -0.9], p2 = p1 - 0.1*v2
    p2 = mom.step(p1, g2)
    assert p2[0] == pytest.approx([0.95 - 0.145, 2.1 + 0.09])


def test_rmsprop_exact_first_update() -> None:
    rms = RMSProp(learning_rate=0.01, decay_rate=0.9, epsilon=1e-8)
    p0 = [np.array([3.0])]
    g1 = [np.array([2.0])]
    # s1 = 0.1 * 4.0 = 0.4; step = 0.01 * 2.0 / (sqrt(0.4) + 1e-8)
    expected = 3.0 - 0.01 * 2.0 / (np.sqrt(0.4) + 1e-8)
    p1 = rms.step(p0, g1)
    assert p1[0] == pytest.approx([expected])


def test_adam_exact_updates_and_update_count_bias_correction() -> None:
    adam = Adam(learning_rate=0.1, beta1=0.9, beta2=0.999, epsilon=1e-8)
    p0 = [np.array([1.0])]
    g1 = [np.array([2.0])]
    # Update 1: m1 = 0.1*2 = 0.2, v1 = 0.001*4 = 0.004
    # m_hat = 0.2 / (1 - 0.9) = 2.0, v_hat = 0.004 / (1 - 0.999) = 4.0
    # step = 0.1 * 2.0 / (sqrt(4.0) + 1e-8) = 0.1 * 2.0 / (2.0 + 1e-8)
    p1 = adam.step(p0, g1)
    expected_p1 = 1.0 - 0.1 * 2.0 / (2.0 + 1e-8)
    assert adam.update_count == 1
    assert p1[0] == pytest.approx([expected_p1], abs=1e-12)

    # Update 2 must use t = 2 (update_count), not epoch=1
    g2 = [np.array([2.0])]
    p2 = adam.step(p1, g2)
    m2 = 0.9 * 0.2 + 0.1 * 2.0
    v2 = 0.999 * 0.004 + 0.001 * 4.0
    m_hat2 = m2 / (1.0 - 0.9 ** 2)
    v_hat2 = v2 / (1.0 - 0.999 ** 2)
    expected_p2 = expected_p1 - 0.1 * m_hat2 / (np.sqrt(v_hat2) + 1e-8)
    assert adam.update_count == 2
    assert p2[0] == pytest.approx([expected_p2], abs=1e-12)


def test_optimizer_validation_and_batch_determinism() -> None:
    with pytest.raises(ValueError):
        GradientDescent(learning_rate=0.0)
    with pytest.raises(ValueError):
        Momentum(learning_rate=0.01, beta=1.0)
    with pytest.raises(ValueError):
        RMSProp(learning_rate=0.01, decay_rate=-0.1)
    with pytest.raises(ValueError):
        Adam(learning_rate=0.01, epsilon=0.0)

    gd = GradientDescent(0.01)
    with pytest.raises(ValueError, match="NaN or infinite"):
        gd.step([np.array([1.0])], [np.array([np.nan])])
    with pytest.raises(ValueError, match="Shape mismatch"):
        gd.step([np.array([1.0, 2.0])], [np.array([1.0])])

    b1 = list(iter_batches(10, batch_size=3, shuffle=True, rng=np.random.default_rng(7)))
    b2 = list(iter_batches(10, batch_size=3, shuffle=True, rng=np.random.default_rng(7)))
    for a, b in zip(b1, b2):
        assert np.array_equal(a, b)


def test_finite_difference_gradient_checks_and_l1_kink_handling() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(30, 4))
    y = rng.normal(loc=10.0, scale=2.0, size=30)
    w = np.array([0.4, -0.7, 0.2, 1.1])
    b = -0.5

    for l2 in (0.0, 0.5):
        _, gw, gb = compute_linear_objective_and_grads(X, y, w, b, l2_lambda=l2)
        res = finite_difference_gradient_check(
            lambda p, _l2=l2: compute_linear_objective_and_grads(X, y, p[0], float(p[1][0]), l2_lambda=_l2)[0],
            [w, np.array([b])],
            [gw, np.array([gb])],
        )
        assert res["max_abs_error"] < 1e-7
        assert res["max_rel_error"] < 1e-6

    # L1 kink at w[0] == 0.0 must be excluded rather than treated as ordinary derivative
    w_kink = np.array([0.0, -0.7, 0.2, 1.1])
    alpha = 0.2
    _, gw_loss, gb_loss = compute_linear_objective_and_grads(X, y, w_kink, b)
    gw_sub = gw_loss + alpha * np.sign(w_kink)
    res_l1 = finite_difference_gradient_check(
        lambda p: compute_linear_objective_and_grads(X, y, p[0], float(p[1][0]))[0] + alpha * float(np.sum(np.abs(p[0]))),
        [w_kink, np.array([b])],
        [gw_sub, np.array([gb_loss])],
        non_smooth_mask=[np.abs(w_kink) <= 1e-6, np.array([False])],
    )
    assert res_l1["excluded_nondifferentiable_elements"] == 1
    assert res_l1["max_abs_error"] < 1e-7
