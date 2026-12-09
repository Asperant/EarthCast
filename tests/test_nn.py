"""Comprehensive unit and reference-parity tests for earthcast.nn, MLPRegressor, MLPClassifier, and MultiTaskMLP."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from earthcast.autodiff import Tensor, autodiff_gradcheck, half_mse_loss, mse_loss, no_grad, optimizer_step
from earthcast.models.mlp import MLPClassifier, MLPRegressor
from earthcast.models.multitask_mlp import MultiTaskMLP, MultiTaskWeatherModule
from earthcast.nn import (
    Identity,
    LeakyReLU,
    Linear,
    Module,
    Parameter,
    ReLU,
    Sequential,
    Sigmoid,
    Softplus,
    Tanh,
    Trainer,
    build_mlp_backbone,
    compute_activation_diagnostics,
    compute_fans,
    he_normal_init,
    initialize_weights,
    load_inference_checkpoint,
    save_inference_checkpoint,
    track_persistent_inactivity,
    xavier_uniform_init,
    zeros_init,
)
from earthcast.optimization import Adam, GradientDescent


class _EmptyModule(Module):
    def forward(self, x: Tensor) -> Tensor:
        return x


class _SharedParamModule(Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1 = Linear(4, 4, bias=False, seed=11)
        self.l2 = Linear(4, 4, bias=False, seed=22)
        # Explicitly tie weights between l1 and l2
        self.l2.weight = self.l1.weight
        self.head = Linear(4, 1, bias=True, seed=33)

    def forward(self, x: Tensor) -> Tensor:
        h = self.l1(x).tanh()
        h = self.l2(h).relu()
        return self.head(h)


def test_module_registration_deduplication_mode_and_state_dict() -> None:
    empty = _EmptyModule()
    assert empty.parameters() == []
    assert list(empty.named_parameters()) == []
    assert empty.parameter_count() == 0

    shared = _SharedParamModule()
    named = list(shared.named_parameters())
    assert [n for n, _ in named] == ["l1.weight", "head.weight", "head.bias"]
    params = shared.parameters()
    assert len(params) == 3
    assert shared.parameter_count() == 4 * 4 + 4 * 1 + 1

    # Shared parameter works seamlessly with optimizer_step because parameters() deduplicates
    x = Tensor(np.ones((3, 4)), requires_grad=False)
    loss = (shared(x) ** 2).mean()
    loss.backward()
    opt = Adam(learning_rate=0.05)
    optimizer_step(shared.parameters(), opt)
    assert opt.update_count == 1

    # Train/eval propagation across nested modules
    shared.eval()
    assert shared.training is False
    assert shared.l1.training is False
    assert shared.head.training is False
    shared.train()
    assert shared.training is True and shared.l2.training is True

    # State validation & restoration
    sd = shared.state_dict()
    with pytest.raises(ValueError, match="mismatch"):
        shared.load_state_dict({"l1.weight": sd["l1.weight"]}, strict=True)
    bad_shape = dict(sd)
    bad_shape["head.bias"] = np.zeros((2,))
    with pytest.raises(ValueError, match="shape mismatch"):
        shared.load_state_dict(bad_shape, strict=True)
    # Failed load_state_dict must not partially mutate weights
    before_l1 = shared.l1.weight.numpy()
    bad_nan = dict(sd)
    bad_nan["head.bias"] = np.array([np.nan])
    with pytest.raises(ValueError, match="non-finite"):
        shared.load_state_dict(bad_nan, strict=True)
    np.testing.assert_allclose(shared.l1.weight.data, before_l1, atol=0.0, rtol=0.0)


def test_linear_sequential_parameter_count_no_grad_and_pytorch_parity() -> None:
    import torch
    import torch.nn as nn

    # Exact Section 6 architecture: 140 -> 128 -> 64 -> 32 -> 1 => 28,417 params
    net = build_mlp_backbone(140, (128, 64, 32), 1, activation="relu", init_method="he_normal", seed=42)
    assert net.parameter_count() == 28_417

    # Nested Sequential and activation modules
    nested = Sequential(
        Sequential(Linear(5, 4, seed=1), ReLU(), LeakyReLU(0.1)),
        Sequential(Linear(4, 3, seed=2), Tanh(), Sigmoid(), Softplus(), Identity()),
        Linear(3, 1, bias=False, seed=3),
    )
    assert nested.parameter_count() == (5 * 4 + 4) + (4 * 3 + 3) + (3 * 1)
    nested.eval()
    assert all(m.training is False for m in nested.modules())

    # Inference under no_grad retains zero computational graph dependencies
    with no_grad():
        out_inf = nested(Tensor(np.ones((6, 5)), requires_grad=False))
    assert out_inf.requires_grad is False
    assert out_inf._children == ()
    assert out_inf._backward is None

    # Compare Linear forward + backward against torch.nn.Linear (accounting for transposed weight)
    rng = np.random.default_rng(77)
    X_np = rng.normal(size=(12, 6))
    lin = Linear(6, 4, bias=True, init_method="xavier_uniform", seed=9)
    X_t = Tensor(X_np, requires_grad=True)
    y_ad = lin(X_t)
    (y_ad ** 2).mean().backward()

    th_lin = nn.Linear(6, 4, bias=True, dtype=torch.float64)
    with torch.no_grad():
        th_lin.weight.copy_(torch.tensor(lin.weight.numpy().T, dtype=torch.float64))
        assert lin.bias is not None
        th_lin.bias.copy_(torch.tensor(lin.bias.numpy(), dtype=torch.float64))
    X_th = torch.tensor(X_np, dtype=torch.float64, requires_grad=True)
    y_th = th_lin(X_th)
    (y_th ** 2).mean().backward()

    np.testing.assert_allclose(y_ad.numpy(), y_th.detach().numpy(), atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(X_t.grad, X_th.grad.numpy(), atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(lin.weight.grad, th_lin.weight.grad.numpy().T, atol=1e-13, rtol=1e-12)
    assert lin.bias is not None
    np.testing.assert_allclose(lin.bias.grad, th_lin.bias.grad.numpy(), atol=1e-13, rtol=1e-12)


def test_weight_initialization_methods_and_scaling() -> None:
    assert compute_fans((140, 128)) == (140, 128)
    z = zeros_init((4, 3))
    assert z.shape == (4, 3) and np.all(z == 0.0)

    xu = xavier_uniform_init((100, 50), seed=42)
    bound = np.sqrt(6.0 / 150.0)
    assert np.all(xu >= -bound) and np.all(xu <= bound)
    np.testing.assert_allclose(xu, xavier_uniform_init((100, 50), seed=42), atol=0.0, rtol=0.0)

    hn = he_normal_init((1000, 200), seed=7)
    expected_std = np.sqrt(2.0 / 1000.0)
    assert abs(float(np.std(hn)) - expected_std) < 0.002

    for bad_method in ("unknown",):
        with pytest.raises(ValueError, match="Unsupported initialization"):
            initialize_weights((4, 4), method=bad_method)
    with pytest.raises(ValueError, match=">= 1"):
        compute_fans((0, 4))


def test_manual_backprop_vs_autodiff_finite_diff_and_pytorch() -> None:
    import torch
    import torch.nn.functional as F

    rng = np.random.default_rng(123)
    X_np = rng.normal(size=(10, 5))
    y_reg = rng.normal(size=(10,))
    y_cls = rng.integers(0, 2, size=(10,)).astype(np.float64)

    # 1. Two-layer Regression (Tanh + MSE)
    W1_np = rng.normal(scale=0.3, size=(5, 4))
    b1_np = rng.normal(scale=0.1, size=(4,))
    W2_np = rng.normal(scale=0.3, size=(4, 1))
    b2_np = rng.normal(scale=0.1, size=(1,))

    # Manual forward + chain rule backprop
    n = float(X_np.shape[0])
    Z1 = X_np @ W1_np + b1_np
    A1 = np.tanh(Z1)
    Z2 = A1 @ W2_np + b2_np
    pred = Z2.reshape(-1)
    manual_loss = float(np.mean((pred - y_reg) ** 2))
    dZ2 = (2.0 / n) * (pred - y_reg)[:, None]
    dW2_man = A1.T @ dZ2
    db2_man = np.sum(dZ2, axis=0)
    dA1 = dZ2 @ W2_np.T
    dZ1 = dA1 * (1.0 - A1 ** 2)
    dW1_man = X_np.T @ dZ1
    db1_man = np.sum(dZ1, axis=0)

    # EarthCast Autodiff
    W1 = Parameter(W1_np)
    b1 = Parameter(b1_np)
    W2 = Parameter(W2_np)
    b2 = Parameter(b2_np)
    loss_ad = mse_loss((((Tensor(X_np, False) @ W1) + b1).tanh() @ W2 + b2).reshape(-1), y_reg)
    loss_ad.backward()

    assert loss_ad.item() == pytest.approx(manual_loss, abs=1e-14)
    for ad_p, man_g in zip((W1, b1, W2, b2), (dW1_man, db1_man, dW2_man, db2_man)):
        np.testing.assert_allclose(ad_p.grad, man_g, atol=1e-13, rtol=1e-12)

    # Central Finite Differences
    fd = autodiff_gradcheck(
        lambda w1, bb1, w2, bb2: mse_loss((((Tensor(X_np, False) @ w1) + bb1).tanh() @ w2 + bb2).reshape(-1), y_reg),
        [Tensor(W1_np, True), Tensor(b1_np, True), Tensor(W2_np, True), Tensor(b2_np, True)],
        epsilon=1e-6,
        atol=1e-7,
        rtol=1e-6,
    )
    assert fd["passed"]

    # PyTorch float64 autograd
    th_W1 = torch.tensor(W1_np, dtype=torch.float64, requires_grad=True)
    th_b1 = torch.tensor(b1_np, dtype=torch.float64, requires_grad=True)
    th_W2 = torch.tensor(W2_np, dtype=torch.float64, requires_grad=True)
    th_b2 = torch.tensor(b2_np, dtype=torch.float64, requires_grad=True)
    th_loss = torch.mean(((torch.tanh(torch.tensor(X_np, dtype=torch.float64) @ th_W1 + th_b1) @ th_W2 + th_b2).reshape(-1) - torch.tensor(y_reg, dtype=torch.float64)) ** 2)
    th_loss.backward()
    for ad_p, th_p in zip((W1, b1, W2, b2), (th_W1, th_b1, th_W2, th_b2)):
        np.testing.assert_allclose(ad_p.grad, th_p.grad.numpy(), atol=1e-13, rtol=1e-12)

    # 2. Binary Classification (Tanh + BCE-with-logits) manual vs Autodiff vs PyTorch
    Z1c = X_np @ W1_np + b1_np
    A1c = np.tanh(Z1c)
    Z2c = (A1c @ W2_np + b2_np).reshape(-1)
    p_sig = 1.0 / (1.0 + np.exp(-Z2c))
    dZ2c = ((p_sig - y_cls) / n)[:, None]
    dW2_c = A1c.T @ dZ2c
    db2_c = np.sum(dZ2c, axis=0)
    dZ1c = (dZ2c @ W2_np.T) * (1.0 - A1c ** 2)
    dW1_c = X_np.T @ dZ1c
    db1_c = np.sum(dZ1c, axis=0)

    from earthcast.autodiff import binary_cross_entropy_with_logits

    for p in (W1, b1, W2, b2):
        p.zero_grad()
    loss_cls_ad = binary_cross_entropy_with_logits(
        (((Tensor(X_np, False) @ W1) + b1).tanh() @ W2 + b2).reshape(-1), y_cls
    )
    loss_cls_ad.backward()
    for ad_p, man_g in zip((W1, b1, W2, b2), (dW1_c, db1_c, dW2_c, db2_c)):
        np.testing.assert_allclose(ad_p.grad, man_g, atol=1e-13, rtol=1e-12)

    th_cls_loss = F.binary_cross_entropy_with_logits(
        (torch.tanh(torch.tensor(X_np, dtype=torch.float64) @ th_W1 + th_b1) @ th_W2 + th_b2).reshape(-1),
        torch.tensor(y_cls, dtype=torch.float64),
    )
    for tp in (th_W1, th_b1, th_W2, th_b2):
        tp.grad.zero_()
    th_cls_loss.backward()
    for ad_p, th_p in zip((W1, b1, W2, b2), (th_W1, th_b1, th_W2, th_b2)):
        np.testing.assert_allclose(ad_p.grad, th_p.grad.numpy(), atol=1e-13, rtol=1e-12)


def test_trainer_partial_batch_early_stopping_and_resumable_checkpoint(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    # 10 samples with batch_size=4 tests partial last batch [4, 4, 2]
    X_tr = rng.normal(size=(10, 3))
    y_tr = 2.0 * X_tr[:, 0] - 1.0 * X_tr[:, 1] + 0.5
    X_dev = rng.normal(size=(8, 3))
    y_dev = 2.0 * X_dev[:, 0] - 1.0 * X_dev[:, 1] + 0.5

    net = build_mlp_backbone(3, (8,), 1, activation="relu", seed=42)
    trainer = Trainer(
        net,
        Adam(learning_rate=0.05),
        lambda p, t: half_mse_loss(p.reshape(-1), t),
        batch_size=4,
        max_epochs=6,
        seed=42,
        patience=5,
    )
    # Verify partial-batch weighted average matches exact full evaluation
    ev_batched, preds_b = trainer.evaluate_dataset(X_tr, y_tr, eval_batch_size=4)
    with no_grad():
        ev_full = half_mse_loss(net(Tensor(X_tr, False)).reshape(-1), y_tr).item()
    assert ev_batched == pytest.approx(ev_full, abs=1e-14)
    assert preds_b.shape == (10, 1)

    # Train 3 epochs with checkpoint, then resume to epoch 6 and compare against uninterrupted 6-epoch run
    ckpt_base = tmp_path / "resume_model"
    net1 = build_mlp_backbone(3, (8,), 1, activation="relu", seed=42)
    t1 = Trainer(
        net1, Adam(0.05), lambda p, t: half_mse_loss(p.reshape(-1), t),
        batch_size=4, max_epochs=3, seed=42, patience=10,
    )
    t1.fit(X_tr, y_tr, X_dev=X_dev, y_dev=y_dev, save_checkpoint_path=ckpt_base)

    net2 = build_mlp_backbone(3, (8,), 1, activation="relu", seed=42)
    t2 = Trainer(
        net2, Adam(0.05), lambda p, t: half_mse_loss(p.reshape(-1), t),
        batch_size=4, max_epochs=6, seed=42, patience=10,
    )
    res_resumed = t2.fit(X_tr, y_tr, X_dev=X_dev, y_dev=y_dev, resume_checkpoint=ckpt_base)

    net_unint = build_mlp_backbone(3, (8,), 1, activation="relu", seed=42)
    t_unint = Trainer(
        net_unint, Adam(0.05), lambda p, t: half_mse_loss(p.reshape(-1), t),
        batch_size=4, max_epochs=6, seed=42, patience=10,
    )
    res_unint = t_unint.fit(X_tr, y_tr, X_dev=X_dev, y_dev=y_dev)

    assert res_resumed["best_epoch"] == res_unint["best_epoch"]
    for k in net_unint.state_dict():
        np.testing.assert_allclose(net2.state_dict()[k], net_unint.state_dict()[k], atol=1e-14, rtol=1e-13)


def test_synthetic_xor_nonlinear_regression_pytorch_and_multitask_checkpoints(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    # 1. XOR: Linear classifier fails; 2-layer MLP learns 100%
    X_xor = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y_xor = np.array([0, 1, 1, 0], dtype=np.int64)

    lin_xor = MLPClassifier(hidden_dims=(), optimizer=Adam(0.1), batch_size=None, max_epochs=200, patience=None, seed=42)
    lin_xor.fit(X_xor, y_xor)
    lin_acc = float(np.mean(lin_xor.predict(X_xor) == y_xor))
    assert lin_acc <= 0.75

    mlp_xor = MLPClassifier(
        hidden_dims=(8,), activation="tanh", init_method="xavier_normal",
        optimizer=Adam(0.1), batch_size=None, max_epochs=300, patience=None, seed=42,
    )
    mlp_xor.fit(X_xor, y_xor)
    assert float(np.mean(mlp_xor.predict(X_xor) == y_xor)) == 1.0

    # 2. Nonlinear regression y = sin(x) + 0.25 * x^2
    rng = np.random.default_rng(19)
    x_tr = np.linspace(-3.0, 3.0, 160)[:, None]
    y_tr = np.sin(x_tr[:, 0]) + 0.25 * (x_tr[:, 0] ** 2)
    x_ev = rng.uniform(-3.0, 3.0, size=(80, 1))
    y_ev = np.sin(x_ev[:, 0]) + 0.25 * (x_ev[:, 0] ** 2)

    lin_reg = MLPRegressor(hidden_dims=(), optimizer=Adam(0.05), batch_size=32, max_epochs=120, patience=None, seed=42)
    lin_reg.fit(x_tr, y_tr)
    lin_rmse = float(np.sqrt(np.mean((lin_reg.predict(x_ev) - y_ev) ** 2)))

    nl_reg = MLPRegressor(
        hidden_dims=(32, 16), activation="tanh", init_method="xavier_normal",
        optimizer=Adam(0.03), batch_size=32, max_epochs=200, patience=None, seed=42,
    )
    nl_reg.fit(x_tr, y_tr)
    nl_rmse = float(np.sqrt(np.mean((nl_reg.predict(x_ev) - y_ev) ** 2)))
    assert nl_rmse < 0.1 and nl_rmse < lin_rmse * 0.2

    # Save & reload inference checkpoint
    ckpt_reg = tmp_path / "mlp_reg"
    nl_reg.save_checkpoint(ckpt_reg)
    reloaded_reg, meta_reg = MLPRegressor.load_checkpoint(ckpt_reg)
    assert meta_reg["checkpoint_type"] == "inference"
    np.testing.assert_allclose(nl_reg.predict(x_ev), reloaded_reg.predict(x_ev), atol=0.0, rtol=0.0)

    # 3. Controlled PyTorch float64 multi-step training trajectory parity
    X_pt = rng.normal(size=(24, 4))
    y_pt = rng.normal(size=(24,))
    ad_model = build_mlp_backbone(4, (6,), 1, activation="tanh", init_method="xavier_uniform", seed=42)
    th_l1 = nn.Linear(4, 6, dtype=torch.float64)
    th_l2 = nn.Linear(6, 1, dtype=torch.float64)
    with torch.no_grad():
        sd_ad = ad_model.state_dict()
        th_l1.weight.copy_(torch.tensor(sd_ad["0.weight"].T))
        th_l1.bias.copy_(torch.tensor(sd_ad["0.bias"]))
        th_l2.weight.copy_(torch.tensor(sd_ad["2.weight"].T))
        th_l2.bias.copy_(torch.tensor(sd_ad["2.bias"]))

    ad_opt = Adam(learning_rate=0.02, beta1=0.9, beta2=0.999, epsilon=1e-8)
    th_opt = torch.optim.Adam(list(th_l1.parameters()) + list(th_l2.parameters()), lr=0.02, betas=(0.9, 0.999), eps=1e-8)

    for _ in range(8):
        ad_model.zero_grad()
        loss_ad = half_mse_loss(ad_model(Tensor(X_pt, False)).reshape(-1), y_pt)
        loss_ad.backward()
        optimizer_step(ad_model.parameters(), ad_opt)

        th_opt.zero_grad()
        th_out = th_l2(torch.tanh(th_l1(torch.tensor(X_pt, dtype=torch.float64)))).reshape(-1)
        loss_th = 0.5 * torch.mean((th_out - torch.tensor(y_pt, dtype=torch.float64)) ** 2)
        loss_th.backward()
        th_opt.step()

    with no_grad():
        ad_pred = ad_model(Tensor(X_pt, False)).numpy().reshape(-1)
    with torch.no_grad():
        th_pred = th_l2(torch.tanh(th_l1(torch.tensor(X_pt, dtype=torch.float64)))).numpy().reshape(-1)
    np.testing.assert_allclose(ad_pred, th_pred, atol=1e-12, rtol=1e-12)

    # 4. MultiTaskMLP joint training & checkpoint reload parity
    yt_mt = 15.0 + 2.0 * X_pt[:, 0] - X_pt[:, 1]
    yr_mt = (X_pt[:, 0] + 0.5 * X_pt[:, 2] > 0.0).astype(np.int64)
    mt = MultiTaskMLP(hidden_dims=(8, 4), max_epochs=15, batch_size=12, patience=None, seed=42)
    mt.fit(X_pt, yt_mt, yr_mt)
    assert mt.fit_summary_["shared_parameter_count"] > 0
    assert mt.fit_summary_["temp_head_parameter_count"] == 5
    assert mt.fit_summary_["rain_head_parameter_count"] == 5

    ckpt_mt = tmp_path / "mt_mlp"
    mt.save_checkpoint(ckpt_mt)
    mt_reloaded, _ = MultiTaskMLP.load_checkpoint(ckpt_mt)
    tp0, rp0 = mt.predict(X_pt)
    tp1, rp1 = mt_reloaded.predict(X_pt)
    np.testing.assert_allclose(tp0, tp1, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(rp0, rp1, atol=0.0, rtol=0.0)


def test_activation_diagnostics_distinguishes_zero_vs_inactive_neurons() -> None:
    lin = Linear(2, 2, bias=True, seed=1)
    lin.weight._apply_optimizer_update(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert lin.bias is not None
    lin.bias._apply_optimizer_update(np.array([0.0, 0.0]))
    net = Sequential(lin, ReLU())

    # Each neuron fires on one sample, is zero on the other -> zero_activation=0.5, inactive_neuron=0.0
    X_alt = np.array([[1.0, -1.0], [-1.0, 2.0]])
    d_alt = compute_activation_diagnostics(net, X_alt, return_inactive_masks=True)
    relu_alt = d_alt["layers"][1]
    assert relu_alt["zero_activation_fraction"] == pytest.approx(0.5)
    assert relu_alt["inactive_neuron_fraction"] == pytest.approx(0.0)
    assert relu_alt["inactive_neuron_count"] == 0
    assert "does not prove permanent neuron death" in relu_alt["sample_inactivity_note"]

    # Unit 1 is negative on ALL samples -> zero_activation=0.5, inactive_neuron=0.5 (1/2)
    X_dead1 = np.array([[1.0, -1.0], [2.0, -2.0]])
    d_dead1 = compute_activation_diagnostics(net, X_dead1, return_inactive_masks=True)
    relu_d1 = d_dead1["layers"][1]
    assert relu_d1["zero_activation_fraction"] == pytest.approx(0.5)
    assert relu_d1["inactive_neuron_fraction"] == pytest.approx(0.5)
    assert relu_d1["inactive_neuron_count"] == 1

    # Multi-epoch persistent inactivity intersection across masks
    pers = track_persistent_inactivity([d_alt["inactive_masks"][1], d_dead1["inactive_masks"][1]])
    assert pers["persistent_inactive_neuron_count"] == 0
    assert pers["persistent_inactive_neuron_fraction"] == pytest.approx(0.0)

    pers2 = track_persistent_inactivity([d_dead1["inactive_masks"][1], d_dead1["inactive_masks"][1]])
    assert pers2["persistent_inactive_neuron_count"] == 1
    assert pers2["persistent_inactive_neuron_fraction"] == pytest.approx(0.5)


def test_trainer_stop_conditions_distinction() -> None:
    rng = np.random.default_rng(11)
    X_tr = rng.normal(size=(16, 2))
    y_tr = 3.0 * X_tr[:, 0] - 2.0 * X_tr[:, 1]
    X_dev = rng.normal(size=(8, 2))
    y_dev = 3.0 * X_dev[:, 0] - 2.0 * X_dev[:, 1]

    # 1. Completing max_epochs without loss_tol -> completed_budget=True, converged=False
    net_b = build_mlp_backbone(2, (), 1, seed=42)
    res_budget = Trainer(
        net_b, Adam(0.01), lambda p, t: half_mse_loss(p.reshape(-1), t),
        batch_size=None, max_epochs=2, patience=None, seed=42,
    ).fit(X_tr, y_tr)
    assert res_budget["status"] == "completed_budget"
    assert res_budget["stop_reason"] == "max_epochs_reached"
    assert res_budget["completed_budget"] is True
    assert res_budget["training_completed"] is True
    assert res_budget["converged"] is False
    assert res_budget["early_stopped"] is False
    assert res_budget["diverged"] is False

    # 2. Early stopping -> early_stopped=True, converged=False
    net_e = build_mlp_backbone(2, (8,), 1, seed=42)
    res_es = Trainer(
        net_e, Adam(1e-7), lambda p, t: half_mse_loss(p.reshape(-1), t),
        batch_size=None, max_epochs=10, patience=1, min_delta=1.0, seed=42,
    ).fit(X_tr, y_tr, X_dev=X_dev, y_dev=y_dev)
    assert res_es["status"] == "early_stopped"
    assert res_es["stop_reason"] == "early_stopping"
    assert res_es["early_stopped"] is True
    assert res_es["training_completed"] is True
    assert res_es["converged"] is False
    assert res_es["completed_budget"] is False

    # 3. Explicit convergence criterion (loss_tol) -> converged=True
    net_c = build_mlp_backbone(2, (), 1, seed=42)
    res_conv = Trainer(
        net_c, GradientDescent(1e-8), lambda p, t: half_mse_loss(p.reshape(-1), t),
        batch_size=None, max_epochs=10, patience=None, loss_tol=1e-2, seed=42,
    ).fit(X_tr, y_tr)
    assert res_conv["status"] == "converged"
    assert res_conv["stop_reason"] == "converged_loss_tolerance"
    assert res_conv["converged"] is True
    assert res_conv["training_completed"] is True

    # 4. Numerical divergence -> diverged=True, training_completed=False
    net_d = build_mlp_backbone(2, (8,), 1, seed=42)
    res_div = Trainer(
        net_d, GradientDescent(50.0), lambda p, t: half_mse_loss(p.reshape(-1), t),
        batch_size=None, max_epochs=5, patience=None, seed=42,
    ).fit(X_tr, y_tr)
    assert res_div["status"] == "diverged"
    assert res_div["diverged"] is True
    assert res_div["converged"] is False
    assert res_div["training_completed"] is False


def test_trainer_validation_and_resume_compatibility_checks(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    X_tr = rng.normal(size=(12, 3))
    y_tr = rng.normal(size=(12,))
    X_dev = rng.normal(size=(6, 3))
    y_dev = rng.normal(size=(6,))

    net = build_mlp_backbone(3, (4,), 1, seed=42)
    trainer = Trainer(net, Adam(0.01), lambda p, t: half_mse_loss(p.reshape(-1), t), max_epochs=3, patience=None)

    with pytest.raises(ValueError, match="non-finite|NaN"):
        X_bad = X_tr.copy()
        X_bad[0, 0] = np.nan
        trainer.fit(X_bad, y_tr)
    with pytest.raises(ValueError, match="sample_weights"):
        trainer.fit(X_tr, y_tr, sample_weights=np.full((12,), -1.0))
    with pytest.raises(ValueError, match="sample_weights"):
        trainer.fit(X_tr, y_tr, sample_weights=np.zeros((12,)))
    with pytest.raises(ValueError, match="both"):
        trainer.fit(X_tr, y_tr, X_dev=X_dev)
    with pytest.raises(ValueError, match="eval_batch_size"):
        trainer.evaluate_dataset(X_tr, y_tr, eval_batch_size=0)
    with pytest.raises(ValueError, match="Monitored development metric must be finite"):
        trainer.fit(X_tr, y_tr, X_dev=X_dev, y_dev=y_dev, eval_metric_fn=lambda _y, _p: float("nan"))

    # Save valid training checkpoint then reject mismatched optimizer/architecture/features on resume
    ckpt = tmp_path / "compat_ckpt"
    trainer.fit(
        X_tr,
        y_tr,
        save_checkpoint_path=ckpt,
        architecture={"hidden": [4]},
        feature_ordering=["f0", "f1", "f2"],
    )

    net_r = build_mlp_backbone(3, (4,), 1, seed=42)
    with pytest.raises(ValueError, match="optimizer"):
        Trainer(
            net_r, GradientDescent(0.01), lambda p, t: half_mse_loss(p.reshape(-1), t), max_epochs=5
        ).fit(X_tr, y_tr, resume_checkpoint=ckpt)
    with pytest.raises(ValueError, match="architecture"):
        Trainer(
            net_r, Adam(0.01), lambda p, t: half_mse_loss(p.reshape(-1), t), max_epochs=5
        ).fit(X_tr, y_tr, resume_checkpoint=ckpt, architecture={"hidden": [8]})
    with pytest.raises(ValueError, match="feature_ordering"):
        Trainer(
            net_r, Adam(0.01), lambda p, t: half_mse_loss(p.reshape(-1), t), max_epochs=5
        ).fit(X_tr, y_tr, resume_checkpoint=ckpt, feature_ordering=["f2", "f1", "f0"])


def test_module_persistent_and_non_persistent_buffers(tmp_path: Path) -> None:
    class _BufferedChild(Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = Parameter(np.ones((2, 2)))
            self.register_buffer("running_mean", np.zeros((2,)), persistent=True)
            self.register_buffer("step_cnt", np.array([3], dtype=np.int64), persistent=True)
            self.register_buffer("scratch", np.ones((2,)), persistent=False)

        def forward(self, x: Tensor) -> Tensor:
            return x @ self.w + Tensor(self.running_mean, requires_grad=False)

    class _BufferedParent(Module):
        def __init__(self) -> None:
            super().__init__()
            self.c1 = _BufferedChild()
            self.c2 = self.c1  # Shared child module deduplication
            self.head = Linear(2, 1, seed=7)

        def forward(self, x: Tensor) -> Tensor:
            return self.head(self.c1(x))

    parent = _BufferedParent()
    assert [n for n, _ in parent.named_parameters()] == ["c1.w", "head.weight", "head.bias"]
    assert [n for n, _ in parent.named_buffers()] == ["c1.running_mean", "c1.step_cnt", "c1.scratch"]
    assert len(parent.buffers()) == 3

    sd = parent.state_dict()
    assert "c1.running_mean" in sd and "c1.step_cnt" in sd and "c1.scratch" not in sd
    assert sd["c1.step_cnt"].dtype == np.int64

    # Atomic failure on bad buffer shape leaves parameters and buffers untouched
    parent.c1.running_mean = np.array([1.5, -2.5])
    sd_updated = parent.state_dict()
    bad_sd = dict(sd_updated)
    bad_sd["c1.running_mean"] = np.zeros((99,))
    with pytest.raises(ValueError, match="buffer shape mismatch"):
        parent.load_state_dict(bad_sd, strict=True)
    np.testing.assert_allclose(parent.c1.running_mean, np.array([1.5, -2.5]))

    # Checkpoint preservation of persistent buffers
    ckpt_base = tmp_path / "buf_ckpt"
    save_inference_checkpoint(
        ckpt_base,
        model=parent,
        architecture={"type": "buffered_test"},
        feature_ordering=["f0", "f1"],
    )
    parent2 = _BufferedParent()
    parent2.c1.running_mean = np.array([9.0, 9.0])
    parent2.c1.step_cnt = np.array([99], dtype=np.int64)
    load_inference_checkpoint(ckpt_base, model=parent2)
    np.testing.assert_allclose(parent2.c1.running_mean, np.array([1.5, -2.5]))
    assert int(parent2.c1.step_cnt[0]) == 3
