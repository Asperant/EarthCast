"""Comprehensive verification and PyTorch parity tests for Task 10 neural components."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as th_nn
import torch.nn.functional as F

from earthcast.autodiff import Tensor, autodiff_gradcheck, half_mse_loss, no_grad
from earthcast.models.mlp import MLPClassifier, MLPRegressor
from earthcast.models.multitask_mlp import MultiTaskMLP
from earthcast.nn import (
    GELU,
    BatchNorm1d,
    CosineAnnealingLR,
    Dropout,
    ExponentialLR,
    LayerNorm,
    Linear,
    LinearWarmupLR,
    ReduceLROnPlateau,
    ResidualBlock,
    Sequential,
    SiLU,
    StepLR,
    Trainer,
    WarmupCosineLR,
    build_adamw_weight_decays,
    build_mlp_backbone,
    clip_grad_norm,
    clip_grad_value,
    make_activation,
)
from earthcast.optimization import Adam, AdamW


def test_dropout_scaling_eval_identity_rng_and_pytorch_parity() -> None:
    rng = np.random.default_rng(11)
    X_np = rng.normal(loc=2.0, scale=0.5, size=(500, 20))
    do = Dropout(p=0.25, seed=99)

    # Invalid dropout probabilities rejected
    for bad_p in (-0.1, 1.0, 1.5, float("nan"), True):
        with pytest.raises(ValueError):
            Dropout(p=bad_p)  # type: ignore[arg-type]

    # Empirical drop fraction and inverted expected magnitude preservation
    do.train()
    out = do(Tensor(X_np, requires_grad=False)).numpy()
    zero_frac = float(np.mean(out == 0.0))
    assert abs(zero_frac - 0.25) < 0.03
    assert abs(float(np.mean(out)) - float(np.mean(X_np))) < 0.15

    # p=0 behaves as identity even in training mode
    do0 = Dropout(p=0.0, seed=7)
    do0.train()
    np.testing.assert_allclose(do0(Tensor(X_np, False)).numpy(), X_np, atol=0.0, rtol=0.0)

    # eval() behaves as identity
    do.eval()
    np.testing.assert_allclose(do(Tensor(X_np, False)).numpy(), X_np, atol=0.0, rtol=0.0)

    # Matched-mask gradient parity against PyTorch float64
    do.train()
    x_small = X_np[:6, :4]
    mask = (rng.random(x_small.shape) >= 0.25).astype(np.float64)
    xt = Tensor(x_small, requires_grad=True)
    y_ec = do(xt, mask=mask)
    (y_ec ** 2).mean().backward()

    x_th = torch.tensor(x_small, dtype=torch.float64, requires_grad=True)
    y_th = x_th * torch.tensor(mask / (1.0 - 0.25), dtype=torch.float64)
    (y_th ** 2).mean().backward()
    np.testing.assert_allclose(y_ec.numpy(), y_th.detach().numpy(), atol=1e-13, rtol=1e-12)
    np.testing.assert_allclose(xt.grad, x_th.grad.numpy(), atol=1e-13, rtol=1e-12)


def test_batchnorm1d_pytorch_parity_constants_and_single_sample_policy() -> None:
    rng = np.random.default_rng(23)
    X_np = rng.normal(loc=3.0, scale=2.5, size=(12, 5))

    bn = BatchNorm1d(5, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True)
    th_bn = th_nn.BatchNorm1d(5, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True, dtype=torch.float64)

    bn.train()
    th_bn.train()
    for _ in range(3):
        x_b = rng.normal(loc=-1.0, scale=1.8, size=(10, 5))
        xt = Tensor(x_b, requires_grad=True)
        bn.zero_grad()
        out_ec = bn(xt)
        (out_ec ** 2 + out_ec).mean().backward()

        x_th = torch.tensor(x_b, dtype=torch.float64, requires_grad=True)
        th_bn.zero_grad()
        out_th = th_bn(x_th)
        (out_th ** 2 + out_th).mean().backward()

        np.testing.assert_allclose(out_ec.numpy(), out_th.detach().numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(xt.grad, x_th.grad.numpy(), atol=1e-12, rtol=1e-12)
        assert bn.weight is not None and bn.bias is not None
        assert th_bn.weight.grad is not None and th_bn.bias.grad is not None
        np.testing.assert_allclose(bn.weight.grad, th_bn.weight.grad.numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(bn.bias.grad, th_bn.bias.grad.numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(bn.running_mean, th_bn.running_mean.numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(bn.running_var, th_bn.running_var.numpy(), atol=1e-12, rtol=1e-12)
        assert int(bn.num_batches_tracked[0]) == int(th_bn.num_batches_tracked.item())

    # Training requires N >= 2
    with pytest.raises(ValueError, match="batch_size >= 2"):
        bn(Tensor(X_np[:1], False))

    # eval() uses frozen running stats and supports single-sample N=1 without mutating buffers
    rm_snap = bn.running_mean.copy()
    rv_snap = bn.running_var.copy()
    cnt_snap = int(bn.num_batches_tracked[0])
    bn.eval()
    th_bn.eval()
    out_ev_ec = bn(Tensor(X_np[:1], False)).numpy()
    out_ev_th = th_bn(torch.tensor(X_np[:1], dtype=torch.float64)).detach().numpy()
    np.testing.assert_allclose(out_ev_ec, out_ev_th, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(bn.running_mean, rm_snap, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(bn.running_var, rv_snap, atol=0.0, rtol=0.0)
    assert int(bn.num_batches_tracked[0]) == cnt_snap

    # Constant input batch stays finite (epsilon stabilizes zero variance)
    bn.train()
    X_const = np.full((6, 5), 4.25, dtype=np.float64)
    out_const = bn(Tensor(X_const, False)).numpy()
    np.testing.assert_allclose(out_const, np.zeros((6, 5)), atol=1e-14)

    # Invalid input shape rejected
    with pytest.raises(ValueError, match="2D input"):
        bn(Tensor(np.ones((5,)), False))


def test_layernorm_2d_3d_gradients_and_pytorch_parity() -> None:
    rng = np.random.default_rng(31)
    for shape, norm_shape in (((8, 6), 6), ((4, 3, 5), (3, 5))):
        X_np = rng.normal(loc=2.0, scale=3.0, size=shape)
        ln = LayerNorm(norm_shape, eps=1e-5, elementwise_affine=True)
        th_ln = th_nn.LayerNorm(norm_shape, eps=1e-5, elementwise_affine=True, dtype=torch.float64)

        assert ln.buffers() == []
        ln.train()
        xt = Tensor(X_np, requires_grad=True)
        y_ec = ln(xt)
        (y_ec ** 2).mean().backward()

        x_th = torch.tensor(X_np, dtype=torch.float64, requires_grad=True)
        y_th = th_ln(x_th)
        (y_th ** 2).mean().backward()

        np.testing.assert_allclose(y_ec.numpy(), y_th.detach().numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(xt.grad, x_th.grad.numpy(), atol=1e-12, rtol=1e-12)
        assert ln.weight is not None and ln.bias is not None
        assert th_ln.weight.grad is not None and th_ln.bias.grad is not None
        np.testing.assert_allclose(ln.weight.grad, th_ln.weight.grad.numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(ln.bias.grad, th_ln.bias.grad.numpy(), atol=1e-12, rtol=1e-12)

        # Cross-sample independence & train/eval equivalence
        ln.eval()
        y_eval = ln(Tensor(X_np[:1], False)).numpy()
        np.testing.assert_allclose(y_eval, y_ec.numpy()[:1], atol=1e-13, rtol=1e-13)


def test_modern_activations_extreme_inputs_gradcheck_and_pytorch_parity() -> None:
    x_vec = np.array([-1000.0, -100.0, -5.0, -0.75, 0.0, 0.85, 5.0, 100.0, 1000.0])
    for name, mod_cls, th_fn in (
        ("silu", SiLU, F.silu),
        ("gelu", GELU, lambda z: F.gelu(z, approximate="tanh")),
    ):
        assert type(make_activation(name)) is mod_cls
        mod = mod_cls()
        xt = Tensor(x_vec, requires_grad=True)
        yt = mod(xt)
        yt.sum().backward()
        assert np.isfinite(yt.numpy()).all() and np.isfinite(xt.grad).all()

        x_th = torch.tensor(x_vec, dtype=torch.float64, requires_grad=True)
        y_th = th_fn(x_th)
        y_th.sum().backward()
        np.testing.assert_allclose(yt.numpy(), y_th.detach().numpy(), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(xt.grad, x_th.grad.numpy(), atol=1e-12, rtol=1e-12)

        # Central finite-difference gradcheck on moderate inputs
        fd = autodiff_gradcheck(lambda z, _mod=mod: _mod(z).sum(), [Tensor(np.array([-2.1, -0.3, 0.4, 1.9]), True)])
        assert fd["passed"]


def test_residual_block_identity_projection_and_serialization(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X_np = rng.normal(size=(16, 6))

    rb_id = ResidualBlock(6, 6, activation="gelu", norm_type="layernorm", norm_position="pre", dropout_p=0.1, seed=42)
    rb_proj = ResidualBlock(6, 4, hidden_dim=8, activation="silu", norm_type="batchnorm", norm_position="post", dropout_p=0.0, seed=7)
    net = Sequential(rb_id, rb_proj, Linear(4, 1, seed=11))

    # Nested parameter & buffer registration works cleanly
    assert len(net.parameters()) > 6
    assert len(net.buffers()) == 6  # two BatchNorm1d modules inside rb_proj (inner + out), 3 buffers each

    xt = Tensor(X_np, requires_grad=True)
    loss = (net(xt) ** 2).mean()
    loss.backward()
    assert np.isfinite(xt.grad).all()

    # Check high-level Residual MLPRegressor save/load exact parity
    reg = MLPRegressor(
        hidden_dims=(8, 8),
        activation="gelu",
        norm_type="layernorm",
        norm_position="pre",
        use_residual_blocks=True,
        dropout_p=0.1,
        max_epochs=3,
        batch_size=8,
        patience=None,
        seed=42,
    ).fit(X_np, rng.normal(size=(16,)))
    ckpt = tmp_path / "res_mlp_reg"
    reg.save_checkpoint(ckpt)
    reloaded, _ = MLPRegressor.load_checkpoint(ckpt)
    np.testing.assert_allclose(reg.predict(X_np), reloaded.predict(X_np), atol=0.0, rtol=0.0)


def test_adamw_decoupled_decay_grouping_and_pytorch_parity() -> None:
    rng = np.random.default_rng(55)
    # 1. Verify decoupled AdamW differs from Adam + L2 gradient penalty when adaptive scaling differs
    w_init = np.array([[2.0, -3.0], [1.5, -0.5]], dtype=np.float64)
    g = np.array([[10.0, 0.01], [-0.5, 4.0]], dtype=np.float64)
    opt_aw = AdamW(learning_rate=0.05, weight_decay=0.1)
    opt_a = Adam(learning_rate=0.05)
    p_aw = opt_aw.step([w_init.copy()], [g])[0]
    p_l2 = opt_a.step([w_init.copy()], [g + 0.1 * w_init])[0]
    assert not np.allclose(p_aw, p_l2)

    # 2. Parameter grouping excludes biases & normalization parameters
    model = Sequential(Linear(4, 3), BatchNorm1d(3), LayerNorm(3), Linear(3, 1))
    decays = build_adamw_weight_decays(model, 0.05)
    names = [n for n, _ in model.named_parameters()]
    assert decays == [0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.05, 0.0], list(zip(names, decays))

    # 3. Multi-step exact match against torch.optim.AdamW (float64)
    w0 = rng.normal(size=(5, 4))
    b0 = rng.normal(size=(4,))
    th_w = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
    th_b = torch.tensor(b0, dtype=torch.float64, requires_grad=True)
    ec_opt = AdamW(learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8, weight_decay=0.05, param_weight_decays=[0.05, 0.0])
    th_opt = torch.optim.AdamW(
        [{"params": [th_w], "weight_decay": 0.05}, {"params": [th_b], "weight_decay": 0.0}],
        lr=0.01, betas=(0.9, 0.999), eps=1e-8,
    )
    pw, pb = w0.copy(), b0.copy()
    for _ in range(6):
        gw = rng.normal(size=(5, 4))
        gb = rng.normal(size=(4,))
        pw, pb = ec_opt.step([pw, pb], [gw, gb])
        th_w.grad = torch.tensor(gw, dtype=torch.float64)
        th_b.grad = torch.tensor(gb, dtype=torch.float64)
        th_opt.step()
        th_opt.zero_grad()
    np.testing.assert_allclose(pw, th_w.detach().numpy(), atol=1e-14, rtol=1e-13)
    np.testing.assert_allclose(pb, th_b.detach().numpy(), atol=1e-14, rtol=1e-13)

    # State round-trip
    st = ec_opt.get_state()
    ec_opt2 = AdamW(**{k: v for k, v in st["config"].items() if k != "name"})
    ec_opt2.load_state(st)
    assert ec_opt2.update_count == 6
    gw2 = rng.normal(size=(5, 4))
    gb2 = rng.normal(size=(4,))
    pw_a, pb_a = ec_opt.step([pw.copy(), pb.copy()], [gw2, gb2])
    pw_b, pb_b = ec_opt2.step([pw.copy(), pb.copy()], [gw2, gb2])
    np.testing.assert_allclose(pw_a, pw_b, atol=0.0, rtol=0.0)
    np.testing.assert_allclose(pb_a, pb_b, atol=0.0, rtol=0.0)


def test_schedulers_pytorch_parity_and_state_restore() -> None:
    # StepLR, ExponentialLR, CosineAnnealingLR parity
    for th_cls, th_kw, ec_cls, ec_kw in (
        (torch.optim.lr_scheduler.StepLR, {"step_size": 2, "gamma": 0.5}, StepLR, {"step_size": 2, "gamma": 0.5}),
        (torch.optim.lr_scheduler.ExponentialLR, {"gamma": 0.9}, ExponentialLR, {"gamma": 0.9}),
        (torch.optim.lr_scheduler.CosineAnnealingLR, {"T_max": 8, "eta_min": 1e-4}, CosineAnnealingLR, {"t_max": 8, "eta_min": 1e-4}),
    ):
        opt_ec = Adam(0.02)
        sch_ec = ec_cls(opt_ec, **ec_kw)
        p = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
        opt_th = torch.optim.Adam([p], lr=0.02)
        sch_th = th_cls(opt_th, **th_kw)
        for step_idx in range(1, 9):
            opt_th.step()
            sch_th.step()
            lr_ec = sch_ec.step()
            assert lr_ec == pytest.approx(sch_th.get_last_lr()[0], abs=1e-14)
            if step_idx == 4:
                saved = sch_ec.state_dict()

        # Check checkpoint state restoration continues identically
        opt_r = Adam(0.02)
        sch_r = ec_cls(opt_r, **ec_kw)
        sch_r.load_state_dict(saved)
        assert sch_r.current_lr == pytest.approx(saved["current_lr"], abs=1e-15)

    # ReduceLROnPlateau requires metric and matches PyTorch
    opt_p = Adam(0.01)
    rp = ReduceLROnPlateau(opt_p, mode="min", factor=0.5, patience=1, threshold=1e-4, min_lr=1e-5)
    with pytest.raises(ValueError, match="requires a finite monitored metric"):
        rp.step(None)
    p = torch.nn.Parameter(torch.ones(2, dtype=torch.float64))
    opt_tp = torch.optim.Adam([p], lr=0.01)
    rp_th = torch.optim.lr_scheduler.ReduceLROnPlateau(opt_tp, mode="min", factor=0.5, patience=1, threshold=1e-4, min_lr=1e-5)
    for val in (1.0, 1.0, 1.0, 0.5, 0.5, 0.5):
        rp.step(val)
        rp_th.step(val)
        assert opt_p.learning_rate == pytest.approx(opt_tp.param_groups[0]["lr"], abs=1e-15)

    # WarmupCosineLR & LinearWarmupLR exact warmup bounds
    opt_w = Adam(0.01)
    wc = WarmupCosineLR(opt_w, warmup_steps=3, total_steps=7, eta_min=0.001, start_factor=0.2)
    assert opt_w.learning_rate == pytest.approx(0.002)
    for _ in range(3):
        wc.step()
    assert opt_w.learning_rate == pytest.approx(0.01)
    for _ in range(4):
        wc.step()
    assert opt_w.learning_rate == pytest.approx(0.001)

    lw = LinearWarmupLR(Adam(0.01), warmup_steps=2, start_factor=0.5)
    assert lw.step() == pytest.approx(0.0075)
    assert lw.step() == pytest.approx(0.01)


def test_gradient_clipping_pytorch_parity_and_trainer_resume_equivalence(tmp_path: Path) -> None:
    # 1. Global norm clipping vs torch.nn.utils.clip_grad_norm_
    rng = np.random.default_rng(71)
    a_np = rng.normal(scale=4.0, size=(3, 4))
    b_np = rng.normal(scale=3.0, size=(4,))
    ta = Tensor(np.zeros((3, 4)), requires_grad=True)
    tb = Tensor(np.zeros((4,)), requires_grad=True)
    ta.grad = a_np.copy()
    tb.grad = b_np.copy()
    clip_res = clip_grad_norm([ta, tb], max_norm=1.5)
    assert clip_res["clipped"] is True
    assert clip_res["post_clip_norm"] <= 1.5 + 1e-12

    pa = torch.nn.Parameter(torch.zeros((3, 4), dtype=torch.float64))
    pb = torch.nn.Parameter(torch.zeros((4,), dtype=torch.float64))
    pa.grad = torch.tensor(a_np, dtype=torch.float64)
    pb.grad = torch.tensor(b_np, dtype=torch.float64)
    torch.nn.utils.clip_grad_norm_([pa, pb], max_norm=1.5)
    np.testing.assert_allclose(ta.grad, pa.grad.numpy(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(tb.grad, pb.grad.numpy(), atol=1e-12, rtol=1e-12)

    # Value clipping bounds & explicit NaN rejection
    ta.grad = np.array([[5.0, -5.0, 0.2, 0.0], [1.0, 2.0, -3.0, 4.0], [0.0, 0.0, 0.0, 0.0]])
    clip_grad_value([ta], clip_value=1.25)
    assert float(np.max(np.abs(ta.grad))) == pytest.approx(1.25)
    with pytest.raises(ValueError, match="NaN or infinite"):
        ta.grad = np.full((3, 4), np.nan)
    ta._grad = np.full((3, 4), np.nan)
    with pytest.raises(ValueError, match="non-finite gradient"):
        clip_grad_norm([ta], max_norm=1.0)
    with pytest.raises(ValueError, match="non-finite gradient"):
        clip_grad_value([ta], clip_value=1.0)

    # 2. Exact interrupted-vs-uninterrupted resume equivalence WITH Dropout + BatchNorm1d + AdamW + StepLR
    X_tr = rng.normal(size=(24, 5))
    y_tr = 2.0 * X_tr[:, 0] - X_tr[:, 1] + 0.3
    X_dev = rng.normal(size=(10, 5))
    y_dev = 2.0 * X_dev[:, 0] - X_dev[:, 1] + 0.3

    def _make_setup():
        m = build_mlp_backbone(5, (8, 6), 1, activation="gelu", norm_type="batchnorm", dropout_p=0.2, seed=42)
        o = AdamW(learning_rate=0.02, weight_decay=0.01)
        s = StepLR(o, step_size=2, gamma=0.5)
        return m, o, s

    ckpt = tmp_path / "full_resume"
    m1, o1, s1 = _make_setup()
    Trainer(m1, o1, lambda p, t: half_mse_loss(p.reshape(-1), t), batch_size=8, max_epochs=3, seed=42, patience=10, max_grad_norm=5.0, scheduler=s1).fit(
        X_tr, y_tr, X_dev=X_dev, y_dev=y_dev, save_checkpoint_path=ckpt, architecture={"type": "bn_do_res"}, feature_ordering=[f"f{i}" for i in range(5)]
    )
    m2, o2, s2 = _make_setup()
    res_resumed = Trainer(m2, o2, lambda p, t: half_mse_loss(p.reshape(-1), t), batch_size=8, max_epochs=6, seed=42, patience=10, max_grad_norm=5.0, scheduler=s2).fit(
        X_tr, y_tr, X_dev=X_dev, y_dev=y_dev, resume_checkpoint=ckpt, architecture={"type": "bn_do_res"}, feature_ordering=[f"f{i}" for i in range(5)]
    )

    m_u, o_u, s_u = _make_setup()
    res_unint = Trainer(m_u, o_u, lambda p, t: half_mse_loss(p.reshape(-1), t), batch_size=8, max_epochs=6, seed=42, patience=10, max_grad_norm=5.0, scheduler=s_u).fit(
        X_tr, y_tr, X_dev=X_dev, y_dev=y_dev
    )

    assert res_resumed["best_epoch"] == res_unint["best_epoch"]
    assert res_resumed["final_lr"] == pytest.approx(res_unint["final_lr"], abs=1e-15)
    assert res_resumed["clipped_updates"] == res_unint["clipped_updates"]
    for k in m_u.state_dict():
        np.testing.assert_allclose(m2.state_dict()[k], m_u.state_dict()[k], atol=1e-13, rtol=1e-12)

    # Confirm evaluation mode leaves BatchNorm buffers & Dropout untouched
    with no_grad():
        bn_mod = next(mod for mod in m_u.modules() if isinstance(mod, BatchNorm1d))
        assert bn_mod.running_mean is not None
        rm_before = bn_mod.running_mean.copy()
        m_u.eval()
        p_eval_a = m_u(Tensor(X_dev, False)).numpy()
        p_eval_b = m_u(Tensor(X_dev, False)).numpy()
        np.testing.assert_allclose(p_eval_a, p_eval_b, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(bn_mod.running_mean, rm_before, atol=0.0, rtol=0.0)


def test_multitask_gradient_alignment_and_classifier_checkpoint_with_norm(tmp_path: Path) -> None:
    rng = np.random.default_rng(91)
    X = rng.normal(size=(24, 6))
    yt = 10.0 + 1.5 * X[:, 0] - X[:, 1]
    yr = (X[:, 0] + 0.5 * X[:, 2] > 0.0).astype(np.int64)

    mt = MultiTaskMLP(
        hidden_dims=(8, 8),
        activation="silu",
        norm_type="layernorm",
        dropout_p=0.1,
        use_residual_blocks=True,
        optimizer=AdamW(0.01, weight_decay=1e-3),
        max_epochs=4,
        batch_size=8,
        patience=None,
        seed=42,
    ).fit(X, yt, yr)

    align = mt.compute_task_gradient_alignment(X[:12], yt[:12], yr[:12])
    assert -1.0 <= align["shared_cosine_similarity"] <= 1.0
    assert align["temp_shared_grad_norm"] > 0.0 and align["rain_shared_grad_norm"] > 0.0
    # Gradients must be cleared cleanly after alignment check
    assert all(p.grad is None for p in mt.network_.parameters())

    cls = MLPClassifier(
        hidden_dims=(8, 8),
        activation="gelu",
        norm_type="batchnorm",
        dropout_p=0.1,
        optimizer=AdamW(0.01, weight_decay=1e-3),
        scheduler_config={"name": "cosine_annealing", "t_max": 4, "eta_min": 1e-4},
        max_epochs=4,
        batch_size=8,
        patience=None,
        seed=42,
    ).fit(X, yr)
    ckpt = tmp_path / "cls_bn"
    cls.save_checkpoint(ckpt)
    cls_rel, _ = MLPClassifier.load_checkpoint(ckpt)
    np.testing.assert_allclose(cls.predict_proba(X), cls_rel.predict_proba(X), atol=0.0, rtol=0.0)
