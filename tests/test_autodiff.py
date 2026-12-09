from __future__ import annotations

import numpy as np
import pytest

from earthcast.autodiff import (
    Tensor,
    autodiff_gradcheck,
    binary_cross_entropy_with_logits,
    collect_gradients,
    compare_with_pytorch,
    half_mse_loss,
    inspect_graph,
    l2_regularization,
    mae_loss,
    mse_loss,
    optimizer_step,
    sum_to_shape,
    to_dot,
    topological_order,
    zero_grad,
)
from earthcast.models.iterative_regression import compute_linear_objective_and_grads
from earthcast.models.logistic_regression import compute_logistic_objective_and_grads, compute_sample_weights
from earthcast.optimization import Adam, GradientDescent, Momentum, RMSProp


def test_tensor_construction_validation_and_mutation_policy() -> None:
    s = Tensor(3, requires_grad=True, label="scalar")
    assert s.shape == ()
    assert s.ndim == 0
    assert s.dtype == np.float64
    assert s.is_leaf is True
    assert s.item() == 3.0

    m = Tensor([[1, 2], [3, 4]], requires_grad=False)
    assert m.shape == (2, 2)
    assert m.ndim == 2
    assert m.grad is None
    assert m.data.flags.writeable is False
    with pytest.raises((ValueError, TypeError)):
        m.data[0, 0] = 99.0
    with pytest.raises(RuntimeError, match="Direct reassignment"):
        m.data = np.ones((2, 2))
    with pytest.raises(ValueError, match="single-element"):
        m.item()

    arr_copy = m.numpy()
    arr_copy[0, 0] = -100.0
    assert m.data[0, 0] == 1.0

    y = (s * 2.0).detach()
    assert y.requires_grad is False
    assert y.is_leaf is True
    with pytest.raises(RuntimeError, match="requires_grad=False"):
        y.backward()

    for bad in ([np.nan, 1.0], [np.inf], ["abc"], [True, False], [1 + 2j]):
        with pytest.raises((ValueError, TypeError)):
            Tensor(bad)

    s.backward()
    assert s.grad is not None and float(s.grad) == 1.0
    s.zero_grad()
    assert s.grad is None


def test_computational_graph_shared_branches_deep_chain_and_repeated_backward() -> None:
    # Prompt Section 6 exact example: z = x * w + b; loss = z ** 2
    x = Tensor(2.0, requires_grad=True, label="x")
    w = Tensor(3.0, requires_grad=True, label="w")
    b = Tensor(1.0, requires_grad=True, label="b")
    z = x * w + b
    loss = z ** 2
    assert z.item() == 7.0
    assert loss.item() == 49.0
    assert loss.is_leaf is False
    loss.backward()
    assert float(x.grad) == pytest.approx(42.0)
    assert float(w.grad) == pytest.approx(28.0)
    assert float(b.grad) == pytest.approx(14.0)
    # Intermediates keep grad as None; ephemeral buffers do not retain stale grads
    assert z.grad is None

    # Repeated backward accumulates cleanly on leaf without multiplying intermediate grads
    loss.backward()
    assert float(x.grad) == pytest.approx(84.0)
    assert float(w.grad) == pytest.approx(56.0)
    assert float(b.grad) == pytest.approx(28.0)

    # Shared intermediate node: a = x * x; y = a + a -> dy/dx = 4x
    x2 = Tensor(3.5, requires_grad=True)
    a = x2 * x2
    y = a + a
    y.backward()
    assert float(x2.grad) == pytest.approx(4.0 * 3.5)

    # Disconnected input stays grad=None
    orphan = Tensor(5.0, requires_grad=True)
    assert orphan not in topological_order(y)
    assert orphan.grad is None

    # Deep chain > default Python recursion limit (1200 ops) must not hit RecursionError
    cur = Tensor(1.0005, requires_grad=True)
    root_deep = cur
    for _ in range(1200):
        root_deep = root_deep * 0.9999 + 0.0001
    root_deep.backward()
    assert np.isfinite(float(cur.grad))
    assert float(cur.grad) == pytest.approx(0.9999 ** 1200, rel=1e-9)

    spec = inspect_graph(loss)
    assert spec["node_count"] >= 5
    dot = to_dot(loss, name="example")
    assert "digraph" in dot and "->" in dot


def test_non_scalar_backward_and_shape_validation() -> None:
    x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = x * 2.0
    with pytest.raises(ValueError, match="explicit upstream gradient"):
        y.backward()
    with pytest.raises(ValueError, match="shape"):
        y.backward(np.ones((2, 2)))
    y.backward(np.array([1.0, -2.0, 0.5]))
    np.testing.assert_allclose(x.grad, np.array([2.0, -4.0, 1.0]))


def test_all_operations_gradcheck_and_pytorch_parity() -> None:
    rng = np.random.default_rng(42)

    # 1. Arithmetic including reverse Python operators
    def fn_arith(a: Tensor, b: Tensor) -> Tensor:
        return ((2.0 + a) * (3.0 - b) + (1.0 / (a + 4.0)) - (b ** 2)).sum()

    a_np = np.array([[1.2, -0.5], [0.7, 2.1]])
    b_np = np.array([[0.3, 1.4], [-1.1, 0.8]])
    res = autodiff_gradcheck(fn_arith, [Tensor(a_np, True), Tensor(b_np, True)])
    assert res["passed"] is True and res["max_rel_error"] < 1e-7

    pt_arith = compare_with_pytorch(
        fn_arith,
        lambda a, b: ((2.0 + a) * (3.0 - b) + (1.0 / (a + 4.0)) - (b ** 2)).sum(),
        [a_np, b_np],
    )
    assert pt_arith["available"] and pt_arith["passed"]

    # 2. Elementwise smooth & piecewise functions
    pos_np = np.array([0.4, 1.3, 2.2])
    mix_np = np.array([-1.5, -0.2, 0.8, 2.3])

    def fn_elem(p: Tensor, m: Tensor) -> Tensor:
        part1 = (p.exp() + p.log() + p.log1p() + p.sqrt()).sum()
        part2 = (m.tanh() + m.sigmoid() + m.relu() + m.leaky_relu(0.1) + m.softplus()).mean()
        return part1 + part2

    elem_chk = autodiff_gradcheck(fn_elem, [Tensor(pos_np, True), Tensor(mix_np, True)])
    assert elem_chk["passed"] and elem_chk["max_rel_error"] < 1e-7

    import torch
    import torch.nn.functional as F

    pt_elem = compare_with_pytorch(
        fn_elem,
        lambda p, m: (p.exp() + p.log() + torch.log1p(p) + p.sqrt()).sum()
        + (torch.tanh(m) + torch.sigmoid(m) + F.relu(m) + F.leaky_relu(m, 0.1) + F.softplus(m)).mean(),
        [pos_np, mix_np],
    )
    assert pt_elem["available"] and pt_elem["passed"]

    # Non-differentiable conventions at zero: ReLU(0)'=0, leaky_relu(0)'=slope, abs(0)'=0
    z0 = Tensor([-1.0, 0.0, 2.0], requires_grad=True)
    z0.relu().sum().backward()
    np.testing.assert_allclose(z0.grad, [0.0, 0.0, 1.0])
    z0.zero_grad()
    z0.leaky_relu(0.2).sum().backward()
    np.testing.assert_allclose(z0.grad, [0.2, 0.2, 1.0])
    z0.zero_grad()
    z0.abs().sum().backward()
    np.testing.assert_allclose(z0.grad, [-1.0, 0.0, 1.0])

    # Domain errors
    with pytest.raises(ValueError, match="division by zero"):
        _ = Tensor(1.0) / Tensor(0.0)
    with pytest.raises(ValueError, match="log requires"):
        Tensor([1.0, 0.0]).log()
    with pytest.raises(ValueError, match="log1p requires"):
        Tensor([-1.0]).log1p()
    with pytest.raises(ValueError, match="sqrt requires"):
        Tensor([-0.1]).sqrt()
    with pytest.raises(ValueError, match="undefined at 0.0"):
        Tensor([0.0], requires_grad=True).sqrt().sum().backward()
    with pytest.raises(ValueError, match="negative base"):
        _ = Tensor([-2.0], requires_grad=True) ** 0.5

    # 3. Reductions, shape ops, slicing, repeated indexing, and matmul
    X_np = rng.normal(size=(4, 3, 2))

    def fn_shape_red(x: Tensor) -> Tensor:
        r = x.reshape(4, 6).transpose(1, 0).unsqueeze(0).squeeze(0)
        s = r.sum(axis=1, keepdims=True)
        m = r.mean(axis=0, keepdims=False)
        return (s ** 2).sum() + (m * 1.5).sum()

    chk_shape = autodiff_gradcheck(fn_shape_red, [Tensor(X_np, True)])
    assert chk_shape["passed"] and chk_shape["max_rel_error"] < 1e-7

    # Repeated indexing accumulation
    vec_np = np.array([1.0, 2.0, 3.0, 4.0])
    vec = Tensor(vec_np, requires_grad=True)
    sel = vec[[0, 0, 2, 0]]
    sel.sum().backward()
    np.testing.assert_allclose(vec.grad, np.array([3.0, 0.0, 1.0, 0.0]))

    # Matmul variants (1D@1D, 2D@2D, 2D@1D, 1D@2D, batched 3D@3D)
    a3 = rng.normal(size=(2, 3, 4))
    b3 = rng.normal(size=(1, 4, 5))
    pt_mm = compare_with_pytorch(
        lambda x, y: (x @ y).sum(),
        lambda x, y: (x @ y).sum(),
        [a3, b3],
    )
    assert pt_mm["available"] and pt_mm["passed"]

    v1, v2 = rng.normal(size=(5,)), rng.normal(size=(5,))
    pt_dot = compare_with_pytorch(lambda x, y: x @ y, lambda x, y: x @ y, [v1, v2])
    assert pt_dot["available"] and pt_dot["passed"]


def test_broadcasting_and_sum_to_shape() -> None:
    rng = np.random.default_rng(9)
    X_np = rng.normal(size=(32, 10))
    W_np = rng.normal(size=(10, 16))
    b_np = rng.normal(size=(16,))

    X = Tensor(X_np, requires_grad=False)
    W = Tensor(W_np, requires_grad=True)
    b = Tensor(b_np, requires_grad=True)
    Y = X @ W + b
    Y.sum().backward()
    assert b.grad is not None and b.grad.shape == (16,)
    np.testing.assert_allclose(b.grad, np.full((16,), 32.0))

    # Multi-rank & singleton broadcasting: (1, 4, 1) with (2, 3, 1, 5) -> broadcast shape (2, 3, 4, 5)
    a_np = rng.normal(size=(1, 4, 1))
    c_np = rng.normal(size=(2, 3, 1, 5))
    pt_bc = compare_with_pytorch(
        lambda x, y: ((x * y) + (y - x)).sum(),
        lambda x, y: ((x * y) + (y - x)).sum(),
        [a_np, c_np],
    )
    assert pt_bc["available"] and pt_bc["passed"]
    reduced = sum_to_shape(np.ones((2, 3, 4, 5)), (1, 4, 1))
    assert reduced.shape == (1, 4, 1)
    assert reduced[0, 0, 0] == pytest.approx(2.0 * 3.0 * 5.0)


def test_losses_extreme_logits_analytical_and_pytorch_parity() -> None:
    rng = np.random.default_rng(17)
    X_np = rng.normal(size=(24, 5))
    y_reg_np = rng.normal(size=(24,))
    y_cls_np = rng.integers(0, 2, size=(24,)).astype(np.float64)
    w_np = rng.normal(size=(5,))
    b_np = 0.25

    # Analytical vs Autodiff Linear + L2 (half MSE)
    obj_ana, gw_ana, gb_ana = compute_linear_objective_and_grads(X_np, y_reg_np, w_np, b_np, l2_lambda=0.05)
    W = Tensor(w_np, requires_grad=True)
    b = Tensor(b_np, requires_grad=True)
    X_t = Tensor(X_np, requires_grad=False)
    y_t = Tensor(y_reg_np, requires_grad=False)
    loss_reg = half_mse_loss(X_t @ W + b, y_t) + l2_regularization(W, 0.05)
    loss_reg.backward()
    assert loss_reg.item() == pytest.approx(obj_ana, abs=1e-13)
    np.testing.assert_allclose(W.grad, gw_ana, atol=1e-12, rtol=1e-12)
    assert float(b.grad) == pytest.approx(gb_ana, abs=1e-13)

    # Analytical vs Autodiff Logistic Regression (weighted + L2)
    sw_np = compute_sample_weights(y_cls_np.astype(np.int64), "balanced")
    obj_l, gw_l, gb_l = compute_logistic_objective_and_grads(
        X_np, y_cls_np, w_np, b_np, l2_lambda=0.02, sample_weights=sw_np
    )
    W.zero_grad()
    b.zero_grad()
    loss_cls = binary_cross_entropy_with_logits(X_t @ W + b, y_cls_np, sample_weights=sw_np) + l2_regularization(W, 0.02)
    loss_cls.backward()
    assert loss_cls.item() == pytest.approx(obj_l, abs=1e-13)
    np.testing.assert_allclose(W.grad, gw_l, atol=1e-12, rtol=1e-12)
    assert float(b.grad) == pytest.approx(gb_l, abs=1e-13)

    # Extreme logits BCE stability (Task 08 Section 11 exact test vector)
    ext_logits = np.array([-1000.0, -100.0, -10.0, 0.0, 10.0, 100.0, 1000.0])
    ext_y = np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0])
    z_t = Tensor(ext_logits, requires_grad=True)
    bce_ext = binary_cross_entropy_with_logits(z_t, ext_y)
    bce_ext.backward()
    assert np.isfinite(bce_ext.item())
    assert np.isfinite(z_t.grad).all()
    import torch
    import torch.nn.functional as F

    pt_bce = compare_with_pytorch(
        lambda z: binary_cross_entropy_with_logits(z, ext_y),
        lambda z: F.binary_cross_entropy_with_logits(z, torch.tensor(ext_y, dtype=torch.float64)),
        [ext_logits],
    )
    assert pt_bce["available"] and pt_bce["passed"]

    # MAE and MSE scalar gradcheck (away from exact zero residual)
    pred_np = np.array([1.5, -0.8, 2.3])
    tgt_np = np.array([0.2, 0.4, 1.1])
    assert autodiff_gradcheck(lambda p: mse_loss(p, tgt_np), [Tensor(pred_np, True)])["passed"]
    assert autodiff_gradcheck(lambda p: mae_loss(p, tgt_np), [Tensor(pred_np, True)])["passed"]

    # No gradient flows through target Tensor
    t_param = Tensor(tgt_np, requires_grad=True)
    mse_loss(Tensor(pred_np, requires_grad=True), t_param).backward()
    assert t_param.grad is None


def test_optimizer_adapter_multistep_and_adam_equivalence() -> None:
    rng = np.random.default_rng(7)
    X_np = rng.normal(size=(40, 3))
    true_w = np.array([2.5, -1.2, 0.7])
    true_b = -0.4
    y_np = X_np @ true_w + true_b

    for opt_factory in (
        lambda: GradientDescent(learning_rate=0.1),
        lambda: Momentum(learning_rate=0.05, beta=0.9),
        lambda: RMSProp(learning_rate=0.05),
        lambda: Adam(learning_rate=0.1),
    ):
        opt_ad = opt_factory()
        opt_man = opt_factory()
        W_ad = Tensor(np.zeros(3), requires_grad=True)
        b_ad = Tensor(0.0, requires_grad=True)
        params = [W_ad, b_ad]
        w_man = np.zeros(3, dtype=np.float64)
        b_man = np.array(0.0, dtype=np.float64)

        id_w, id_b = id(W_ad), id(b_ad)
        X_t = Tensor(X_np, requires_grad=False)
        for step_idx in range(1, 16):
            zero_grad(params)
            loss = half_mse_loss(X_t @ W_ad + b_ad, y_np)
            loss.backward()
            optimizer_step(params, opt_ad)
            assert id(W_ad) == id_w and id(b_ad) == id_b
            assert W_ad.is_leaf and b_ad.is_leaf
            assert opt_ad.update_count == step_idx

            _, gw, gb = compute_linear_objective_and_grads(X_np, y_np, w_man, float(b_man))
            w_man, b_man = opt_man.step([w_man, b_man], [gw, np.array(gb, dtype=np.float64)])

        np.testing.assert_allclose(W_ad.data, w_man, atol=1e-13, rtol=1e-13)
        assert b_ad.item() == pytest.approx(float(b_man), abs=1e-13)

    # Missing backward or invalid grad rejected cleanly
    w_bad = Tensor([1.0, 2.0], requires_grad=True)
    with pytest.raises(ValueError, match="grad=None"):
        collect_gradients([w_bad])


def test_stale_computational_graph_rejected_without_partial_grads() -> None:
    # Exact Section 3A scalar test case
    x = Tensor(2.0, requires_grad=True)
    y = x ** 2
    y.backward()
    opt = GradientDescent(learning_rate=0.1)
    optimizer_step([x], opt)
    x.zero_grad()
    with pytest.raises(RuntimeError, match="stale"):
        y.backward()
    assert x.grad is None

    # Shared intermediate graph becomes stale after parameter update
    xs = Tensor(3.0, requires_grad=True)
    a = xs * xs
    ys = a + a
    ys.backward()
    optimizer_step([xs], GradientDescent(learning_rate=0.05))
    xs.zero_grad()
    with pytest.raises(RuntimeError, match="stale"):
        ys.backward()
    assert xs.grad is None

    # Matmul + bias graph: updating W only must reject backward without partially mutating b.grad
    X = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=False)
    W = Tensor([[0.5], [-0.5]], requires_grad=True)
    b = Tensor([0.1], requires_grad=True)
    loss = ((X @ W) + b).sum()
    loss.backward()
    b_grad_before = b.grad.copy()
    optimizer_step([W], GradientDescent(learning_rate=0.1))
    with pytest.raises(RuntimeError, match="stale"):
        loss.backward()
    np.testing.assert_allclose(b.grad, b_grad_before, atol=0.0, rtol=0.0)


def test_gradient_accumulation_overflow_is_rejected_atomically() -> None:
    # 1. Forward stays finite (0.0), while two backward branch contributions sum past float64 max
    x = Tensor(0.5, requires_grad=True)
    y = (x * 1.2e308) + ((x - 1.0) * 1.2e308)
    with pytest.raises(ValueError, match="Non-finite accumulated gradient"):
        y.backward()
    assert x.grad is None

    # 2. Existing finite leaf gradient + new finite contribution overflowing across sibling leaves
    w1 = Tensor(1.0, requires_grad=True, label="w1")
    w2 = Tensor(0.0, requires_grad=True, label="w2")
    w1.grad = np.array(5.0, dtype=np.float64)
    w2.grad = np.array(1e308, dtype=np.float64)
    loss = w1 + (w2 * 1e308)
    with pytest.raises(ValueError, match="Non-finite accumulated leaf gradient"):
        loss.backward()
    # Neither w1.grad nor w2.grad may be partially corrupted on failure
    assert float(w1.grad) == 5.0
    assert float(w2.grad) == 1e308


def test_optimizer_step_rejects_duplicate_and_invalid_updates_atomically() -> None:
    p1 = Tensor([1.0, 2.0], requires_grad=True)
    p2 = Tensor([3.0], requires_grad=True)
    loss = (p1 ** 2).sum() + (p2 ** 2).sum()
    loss.backward()

    opt = Adam(learning_rate=0.1)
    optimizer_step([p1, p2], opt)
    assert opt.update_count == 1
    p1_before = p1.numpy()
    p2_before = p2.numpy()

    # Duplicate Tensor identity must be rejected before altering optimizer state or p1/p2
    loss2 = (p1 ** 2).sum() + (p2 ** 2).sum()
    loss2.backward()
    with pytest.raises(ValueError, match="Duplicate Tensor reference"):
        optimizer_step([p1, p2, p1], opt)
    assert opt.update_count == 1
    np.testing.assert_allclose(p1.data, p1_before, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(p2.data, p2_before, atol=0.0, rtol=0.0)

    # Missing grad on second parameter must not partially update first parameter or optimizer state
    p2.zero_grad()
    with pytest.raises(ValueError, match="grad=None"):
        optimizer_step([p1, p2], opt)
    assert opt.update_count == 1
    np.testing.assert_allclose(p1.data, p1_before, atol=0.0, rtol=0.0)


def test_optimizer_transactional_rollback_on_overflow_and_invalid_step() -> None:
    from earthcast.optimization.base import Optimizer

    # Test Momentum, RMSProp, and Adam rollback on post-update overflow
    for opt_cls, kwargs, state_keys in (
        (Momentum, {"learning_rate": 1e307, "beta": 0.9}, ("velocity",)),
        (RMSProp, {"learning_rate": 1e307, "decay_rate": 0.9}, ("sq_avg",)),
        (Adam, {"learning_rate": 1e307, "beta1": 0.9, "beta2": 0.999}, ("m", "v")),
    ):
        opt = opt_cls(**kwargs)
        p1 = Tensor([1.0, 2.0], requires_grad=True)
        p2 = Tensor([1e307], requires_grad=True)

        # First valid step initializes internal moment buffers
        p1.grad = np.array([0.0, 0.0], dtype=np.float64)
        p2.grad = np.array([1e-300], dtype=np.float64)
        optimizer_step([p1, p2], opt)
        assert opt.update_count == 1

        p1_val = p1.numpy()
        p2_val = p2.numpy()
        v1, v2 = p1._version, p2._version
        snap_state = {k: [arr.copy() for arr in opt.state[k]] for k in state_keys}

        # Second step overflows p2 (or produces invalid step) -> full rollback
        p1.grad = np.array([1e200, 1e200], dtype=np.float64)
        p2.grad = np.array([-1e308], dtype=np.float64)
        with pytest.raises(ValueError, match="overflowed|non-finite"):
            optimizer_step([p1, p2], opt)

        assert opt.update_count == 1
        assert p1._version == v1 and p2._version == v2
        np.testing.assert_allclose(p1.data, p1_val, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(p2.data, p2_val, atol=0.0, rtol=0.0)
        for k in state_keys:
            for arr_now, arr_old in zip(opt.state[k], snap_state[k]):
                np.testing.assert_allclose(arr_now, arr_old, atol=0.0, rtol=0.0)

    # Test custom Optimizer that mutates state directly in overridden step() before returning bad shape
    class _BrokenCustomOpt(Optimizer):
        def __init__(self) -> None:
            super().__init__(learning_rate=0.1)
            self.state["acc"] = [np.array([1.0])]

        def step(self, params, grads):
            self.update_count += 1
            self.state["acc"][0] += 99.0
            return [np.zeros((99,))]

        def _apply_update(self, params, grads):
            return params

    broken = _BrokenCustomOpt()
    p = Tensor([2.0], requires_grad=True)
    p.grad = np.array([0.5], dtype=np.float64)
    ver_before = p._version
    with pytest.raises(ValueError, match="shape"):
        optimizer_step([p], broken)
    assert broken.update_count == 0
    assert float(broken.state["acc"][0][0]) == 1.0
    assert p._version == ver_before
    assert float(p.data[0]) == 2.0



