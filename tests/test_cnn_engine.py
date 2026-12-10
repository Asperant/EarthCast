"""Deterministic tests for custom 2D convolution, pooling, BatchNorm2d, spatial CNNs, and PyTorch parity."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn as torch_nn

from earthcast.autodiff import (
    Tensor,
    autodiff_gradcheck,
    avg_pool2d,
    compute_conv2d_output_shape,
    concatenate,
    conv2d,
    conv2d_naive_backward_reference,
    conv2d_naive_reference,
    global_avg_pool2d,
    half_mse_loss,
    max_pool2d,
    optimizer_step,
)
from earthcast.models.hybrid_cnn import HybridCNNClassifier, HybridCNNRegressor
from earthcast.models.spatial_cnn import (
    SpatialCNNClassifier,
    SpatialCNNNet,
    SpatialCNNRegressor,
    StaticFeatureScaler,
    TorchSpatialCNNNet,
    compute_receptive_field,
    extract_spatial_crop,
    sync_custom_cnn_to_torch,
)
from earthcast.nn import (
    AvgPool2d,
    BatchNorm2d,
    Conv2d,
    Flatten,
    GlobalAveragePool2d,
    MaxPool2d,
    SpatialAggregator,
    SpatialResidualBlock,
    Trainer,
    build_adamw_weight_decays,
    compute_fans,
    load_inference_checkpoint,
    save_inference_checkpoint,
)
from earthcast.optimization import Adam, AdamW
from earthcast.regional.grid import RegionalGridConfig


def test_conv2d_hand_calculated_naive_finite_diff_and_pytorch_parity() -> None:
    # Hand-calculated 1x1x3x3 with 2x2 kernel, stride=1, padding=0, bias=0.5
    x_hand = np.arange(1.0, 10.0, dtype=np.float64).reshape(1, 1, 3, 3)
    w_hand = np.array([[[[1.0, 0.0], [0.0, -1.0]]]], dtype=np.float64)
    b_hand = np.array([0.5], dtype=np.float64)
    y_hand = conv2d(Tensor(x_hand), Tensor(w_hand), Tensor(b_hand))
    # Top-left: 1*1 - 5*1 + 0.5 = -3.5; all 2x2 corners equal -3.5
    assert y_hand.shape == (1, 1, 2, 2)
    assert np.allclose(y_hand.numpy(), -3.5)

    # Naive reference + finite differences + PyTorch float64 parity across varied geometries
    rng = np.random.default_rng(7)
    configs = [
        ((2, 3, 7, 9), (4, 3, 3, 5), (1, 1), (0, 0), (1, 1), True),
        ((2, 2, 6, 8), (3, 2, 2, 3), (2, 1), (1, 2), (1, 1), False),
        ((2, 3, 8, 7), (2, 3, 3, 3), (1, 2), (2, 1), (2, 2), True),
    ]
    for x_sh, w_sh, stride, padding, dilation, use_bias in configs:
        x_np = rng.normal(size=x_sh).astype(np.float64)
        w_np = rng.normal(size=w_sh).astype(np.float64)
        b_np = rng.normal(size=(w_sh[0],)).astype(np.float64) if use_bias else None

        tx = Tensor(x_np, requires_grad=True)
        tw = Tensor(w_np, requires_grad=True)
        tb = Tensor(b_np, requires_grad=True) if b_np is not None else None
        out = conv2d(tx, tw, tb, stride=stride, padding=padding, dilation=dilation)
        assert out.shape == compute_conv2d_output_shape(
            x_sh, w_sh, stride=stride, padding=padding, dilation=dilation
        )

        # Forward parity vs naive reference
        ref_out = conv2d_naive_reference(
            x_np, w_np, b_np, stride=stride, padding=padding, dilation=dilation
        )
        assert np.allclose(out.numpy(), ref_out, atol=1e-13, rtol=1e-13)

        # Backward parity vs naive VJP reference
        g_up = rng.normal(size=out.shape).astype(np.float64)
        out.backward(g_up)
        ref_dx, ref_dw, ref_db = conv2d_naive_backward_reference(
            g_up, x_np, w_np, has_bias=use_bias, stride=stride, padding=padding, dilation=dilation
        )
        assert np.allclose(tx.grad, ref_dx, atol=1e-12, rtol=1e-12)
        assert np.allclose(tw.grad, ref_dw, atol=1e-12, rtol=1e-12)
        if use_bias:
            assert np.allclose(tb.grad, ref_db, atol=1e-12, rtol=1e-12)

        # PyTorch float64 parity
        px = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        pw = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
        pb = torch.tensor(b_np, dtype=torch.float64, requires_grad=True) if b_np is not None else None
        p_out = torch.nn.functional.conv2d(px, pw, pb, stride=stride, padding=padding, dilation=dilation)
        assert np.allclose(out.numpy(), p_out.detach().numpy(), atol=1e-13, rtol=1e-13)
        p_out.backward(torch.tensor(g_up, dtype=torch.float64))
        assert np.allclose(tx.grad, px.grad.numpy(), atol=1e-12, rtol=1e-12)
        assert np.allclose(tw.grad, pw.grad.numpy(), atol=1e-12, rtol=1e-12)
        if use_bias:
            assert np.allclose(tb.grad, pb.grad.numpy(), atol=1e-12, rtol=1e-12)

    # Central finite-difference verification on compact tensor
    x_fd = Tensor(rng.normal(size=(1, 2, 5, 5)), requires_grad=True)
    w_fd = Tensor(rng.normal(size=(2, 2, 3, 3)), requires_grad=True)
    b_fd = Tensor(rng.normal(size=(2,)), requires_grad=True)
    res_fd = autodiff_gradcheck(
        lambda x_t, w_t, b_t: (conv2d(x_t, w_t, b_t, stride=1, padding=1, dilation=1) ** 2).sum(),
        (x_fd, w_fd, b_fd),
        epsilon=1e-6,
        atol=1e-7,
        rtol=1e-6,
    )
    assert res_fd["passed"] is True


def test_conv2d_shared_weights_stale_graph_and_invalid_configs() -> None:
    rng = np.random.default_rng(13)
    w_shared = Tensor(rng.normal(size=(2, 2, 3, 3)), requires_grad=True)
    x = Tensor(rng.normal(size=(2, 2, 5, 5)), requires_grad=True)
    # Branched graph sharing w_shared across two paths
    loss = (conv2d(x, w_shared, padding=1) + conv2d(x * 0.5, w_shared, padding=1)).sum()
    loss.backward()
    assert w_shared.grad is not None and np.all(np.isfinite(w_shared.grad))

    # Stale graph must raise RuntimeError after optimizer update
    opt = Adam(learning_rate=0.01)
    optimizer_step([w_shared], opt)
    with pytest.raises(RuntimeError, match="stale|version"):
        loss.backward()

    # Invalid hyperparameters & shapes rejected cleanly
    with pytest.raises(ValueError, match="stride"):
        conv2d(x, w_shared, stride=0)
    with pytest.raises(ValueError, match="padding"):
        conv2d(x, w_shared, padding=-1)
    with pytest.raises(ValueError, match="dilation"):
        conv2d(x, w_shared, dilation=0)
    with pytest.raises(ValueError, match="exceeds padded input"):
        conv2d(Tensor(np.ones((1, 2, 2, 2))), w_shared, padding=0)
    with pytest.raises(ValueError, match="in_channels"):
        conv2d(Tensor(np.ones((1, 4, 5, 5))), w_shared)
    with pytest.raises(ValueError, match="4D"):
        conv2d(Tensor(np.ones((2, 5, 5))), w_shared)


def test_pooling_operations_and_pytorch_parity() -> None:
    rng = np.random.default_rng(29)
    # 1. Overlapping MaxPool2d with padding + tied maxima test
    x_ties = np.array(
        [[[[1.0, 5.0, 5.0, 2.0], [3.0, 4.0, 5.0, 1.0], [2.0, 2.0, 3.0, 4.0], [0.0, 1.0, 2.0, 3.0]]]],
        dtype=np.float64,
    )
    tx_ties = Tensor(x_ties, requires_grad=True)
    out_ties = max_pool2d(tx_ties, kernel_size=2, stride=1, padding=0)
    px_ties = torch.tensor(x_ties, dtype=torch.float64, requires_grad=True)
    pout_ties = torch.nn.functional.max_pool2d(px_ties, kernel_size=2, stride=1, padding=0)
    assert np.allclose(out_ties.numpy(), pout_ties.detach().numpy())
    g_up = rng.normal(size=out_ties.shape)
    out_ties.backward(g_up)
    pout_ties.backward(torch.tensor(g_up, dtype=torch.float64))
    assert np.allclose(tx_ties.grad, px_ties.grad.numpy(), atol=1e-13)

    # 2. MaxPool2d with padding=1 (negative inputs verify -inf pad policy)
    x_neg = -np.abs(rng.normal(size=(2, 3, 5, 5))) - 1.0
    tx_n = Tensor(x_neg, requires_grad=True)
    px_n = torch.tensor(x_neg, dtype=torch.float64, requires_grad=True)
    out_n = max_pool2d(tx_n, kernel_size=3, stride=2, padding=1)
    pout_n = torch.nn.functional.max_pool2d(px_n, kernel_size=3, stride=2, padding=1)
    assert np.allclose(out_n.numpy(), pout_n.detach().numpy(), atol=1e-13)
    out_n.sum().backward()
    pout_n.sum().backward()
    assert np.allclose(tx_n.grad, px_n.grad.numpy(), atol=1e-13)

    # 3. AvgPool2d overlapping windows, count_include_pad=True and False
    for inc_pad in (True, False):
        x_a = rng.normal(size=(2, 3, 6, 7))
        tx_a = Tensor(x_a, requires_grad=True)
        px_a = torch.tensor(x_a, dtype=torch.float64, requires_grad=True)
        out_a = avg_pool2d(tx_a, kernel_size=3, stride=2, padding=1, count_include_pad=inc_pad)
        pout_a = torch.nn.functional.avg_pool2d(px_a, kernel_size=3, stride=2, padding=1, count_include_pad=inc_pad)
        assert np.allclose(out_a.numpy(), pout_a.detach().numpy(), atol=1e-13)
        g_a = rng.normal(size=out_a.shape)
        out_a.backward(g_a)
        pout_a.backward(torch.tensor(g_a, dtype=torch.float64))
        assert np.allclose(tx_a.grad, px_a.grad.numpy(), atol=1e-13)

    # 4. GlobalAveragePool2d & nn pooling wrappers
    tx_g = Tensor(rng.normal(size=(3, 4, 5, 5)), requires_grad=True)
    gp = GlobalAveragePool2d()(tx_g)
    assert gp.shape == (3, 4)
    assert np.allclose(gp.numpy(), tx_g.numpy().mean(axis=(2, 3)))
    gp.sum().backward()
    assert np.allclose(tx_g.grad, np.full((3, 4, 5, 5), 1.0 / 25.0))


def test_batchnorm2d_conv2d_module_residual_concat_and_pytorch_trajectory() -> None:
    # Convolutional fan_in / fan_out check
    assert compute_fans((16, 11, 3, 3)) == (11 * 9, 16 * 9)

    # Differentiable concatenate finite-difference check
    rng = np.random.default_rng(33)
    t1 = Tensor(rng.normal(size=(3, 4)), requires_grad=True)
    t2 = Tensor(rng.normal(size=(3, 5)), requires_grad=True)
    gc = autodiff_gradcheck(
        lambda a, b: (concatenate([a, b], axis=1) ** 2).sum(),
        (t1, t2),
        epsilon=1e-6,
        atol=1e-7,
    )
    assert gc["passed"] is True

    # BatchNorm2d parity vs torch.nn.BatchNorm2d (forward, grads, running stats, eval mode)
    bn_c = BatchNorm2d(4, eps=1e-5, momentum=0.1)
    bn_t = torch_nn.BatchNorm2d(4, eps=1e-5, momentum=0.1).to(torch.float64)
    x_bn = rng.normal(loc=2.0, scale=1.5, size=(5, 4, 6, 6))
    tx_b = Tensor(x_bn, requires_grad=True)
    px_b = torch.tensor(x_bn, dtype=torch.float64, requires_grad=True)
    y_c = bn_c(tx_b)
    y_t = bn_t(px_b)
    assert np.allclose(y_c.numpy(), y_t.detach().numpy(), atol=1e-12)
    g_bn = rng.normal(size=y_c.shape)
    y_c.backward(g_bn)
    y_t.backward(torch.tensor(g_bn, dtype=torch.float64))
    assert np.allclose(tx_b.grad, px_b.grad.numpy(), atol=1e-12)
    assert np.allclose(bn_c.weight.grad, bn_t.weight.grad.numpy(), atol=1e-12)
    assert np.allclose(bn_c.bias.grad, bn_t.bias.grad.numpy(), atol=1e-12)
    assert np.allclose(bn_c.running_mean, bn_t.running_mean.numpy(), atol=1e-12)
    assert np.allclose(bn_c.running_var, bn_t.running_var.numpy(), atol=1e-12)

    # Eval mode preserves running stats & allows single-sample (1, 4, 1, 1) inference
    rm_before = bn_c.running_mean.copy()
    bn_c.eval()
    bn_t.eval()
    x_single = rng.normal(size=(1, 4, 1, 1))
    assert np.allclose(bn_c(Tensor(x_single)).numpy(), bn_t(torch.tensor(x_single)).detach().numpy(), atol=1e-12)
    assert np.allclose(bn_c.running_mean, rm_before)
    bn_c.train()
    with pytest.raises(ValueError, match="N \\* H \\* W >= 2"):
        bn_c(Tensor(x_single))

    # Full CNN multi-step PyTorch trajectory parity (float64) with Adam + SpatialResidualBlock + BatchNorm2d
    c_net = SpatialCNNNet(
        3, 5, 5, out_features=1, architecture="residual_cnn", conv_channels=(4, 6), use_batchnorm=True, aggregation="center_gap", seed=42
    )
    t_net = TorchSpatialCNNNet(
        3, 5, 5, out_features=1, architecture="residual_cnn", conv_channels=(4, 6), use_batchnorm=True, aggregation="center_gap"
    ).to(torch.float64)
    sync_custom_cnn_to_torch(c_net, t_net)

    # AdamW weight decay policy excludes BatchNorm2d scale/shift and biases
    decays = build_adamw_weight_decays(c_net, weight_decay=0.01)
    assert any(d == 0.0 for d in decays) and any(d == 0.01 for d in decays)

    opt_c = Adam(learning_rate=0.01, beta1=0.9, beta2=0.999, epsilon=1e-8)
    opt_t = torch.optim.Adam(t_net.parameters(), lr=0.01, betas=(0.9, 0.999), eps=1e-8)

    X_traj = rng.normal(size=(8, 3, 5, 5))
    y_traj = rng.normal(size=(8,))
    for _ in range(3):
        c_net.zero_grad()
        loss_c = half_mse_loss(c_net(Tensor(X_traj, requires_grad=False)).reshape(-1), y_traj)
        loss_c.backward()
        optimizer_step(c_net.parameters(), opt_c)

        opt_t.zero_grad()
        loss_t = 0.5 * torch.mean((t_net(torch.tensor(X_traj, dtype=torch.float64)).reshape(-1) - torch.tensor(y_traj, dtype=torch.float64)) ** 2)
        loss_t.backward()
        opt_t.step()
        assert abs(loss_c.item() - float(loss_t.item())) < 1e-12

    c_net.eval()
    t_net.eval()
    x_eval = rng.normal(size=(4, 3, 5, 5))
    assert np.allclose(c_net(Tensor(x_eval)).numpy(), t_net(torch.tensor(x_eval)).detach().numpy(), atol=1e-11)


def test_synthetic_spatial_learning_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(101)
    # Task A: Horizontal vs vertical pattern classification (center pixel has zero information!)
    def _make_stripes(n: int, rgen: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        X = rgen.normal(0.0, 0.1, size=(n, 1, 5, 5))
        y = np.zeros(n, dtype=np.int64)
        for i in range(n):
            shift = int(rgen.integers(0, 5))
            if i % 2 == 0:
                X[i, 0, shift, :] += 2.0  # Horizontal bar
                y[i] = 0
            else:
                X[i, 0, :, shift] += 2.0  # Vertical bar
                y[i] = 1
        return X, y

    X_tr, y_tr = _make_stripes(160, rng)
    X_ev, y_ev = _make_stripes(60, np.random.default_rng(202))
    cnn_cls = SpatialCNNClassifier(
        architecture="norm_cnn",
        conv_channels=(6, 8),
        aggregation="gap",
        head_hidden_dim=8,
        optimizer=Adam(0.02),
        batch_size=32,
        max_epochs=12,
        patience=None,
        seed=42,
    ).fit(X_tr, y_tr, X_dev=X_ev, y_dev=y_ev)
    acc = float(np.mean(cnn_cls.predict(X_ev) == y_ev))
    assert acc >= 0.90

    # Save & reload checkpoint and verify identical predictions
    assert cnn_cls.network_ is not None
    ckpt_base = tmp_path / "cnn_cls"
    save_inference_checkpoint(
        ckpt_base,
        model=cnn_cls.network_,
        architecture={"type": "SpatialCNNClassifier"},
        feature_ordering=["pattern"],
    )
    net_reload = SpatialCNNNet(1, 5, 5, out_features=1, architecture="norm_cnn", conv_channels=(6, 8), aggregation="gap", head_hidden_dim=8, seed=999)
    load_inference_checkpoint(ckpt_base, model=net_reload)
    net_reload.eval()
    assert np.allclose(cnn_cls.predict_logits(X_ev), net_reload(Tensor(X_ev)).numpy().reshape(-1), atol=1e-12)

    # Task B: Continuous neighbor-dependent spatial regression + HybridCNNRegressor
    X_reg = rng.normal(size=(120, 2, 5, 5))
    # Target explicitly depends on 3x3 neighbor average around center minus corner difference
    y_reg = np.mean(X_reg[:, 0, 1:4, 1:4], axis=(1, 2)) + 0.5 * np.mean(X_reg[:, 1, :, :], axis=(1, 2))
    cnn_reg = SpatialCNNRegressor(
        architecture="small_cnn",
        conv_channels=(6, 8),
        aggregation="center_gap",
        head_hidden_dim=8,
        optimizer=Adam(0.02),
        batch_size=32,
        max_epochs=15,
        patience=None,
        seed=42,
    ).fit(X_reg[:90], y_reg[:90], X_dev=X_reg[90:], y_dev=y_reg[90:])
    preds_r = cnn_reg.predict(X_reg[90:])
    assert float(np.sqrt(np.mean((preds_r - y_reg[90:]) ** 2))) < 0.25

    X_tab = rng.normal(size=(120, 4))
    y_hyb = y_reg + 0.7 * X_tab[:, 0]
    hyb_reg = HybridCNNRegressor(
        conv_channels=(4, 6),
        spatial_embed_dim=6,
        tabular_hidden_dims=(6,),
        fusion_hidden_dims=(6,),
        optimizer=Adam(0.025),
        batch_size=32,
        max_epochs=30,
        patience=None,
    ).fit(X_reg[:90], X_tab[:90], y_hyb[:90], X_spatial_dev=X_reg[90:], X_tab_dev=X_tab[90:], y_dev=y_hyb[90:])
    preds_h = hyb_reg.predict(X_reg[90:], X_tab[90:])
    assert float(np.sqrt(np.mean((preds_h - y_hyb[90:]) ** 2))) < 0.35

    # Helper checks: crop geometry, static scaling, receptive field
    g = RegionalGridConfig()
    crop_3 = extract_spatial_crop(np.arange(81).reshape(1, 1, 9, 9), 3)
    assert crop_3.shape == (1, 1, 3, 3) and int(crop_3[0, 0, 1, 1]) == 40
    lat2d, lon2d = g.coordinate_mesh()
    st_arr = np.stack([lat2d, lon2d, np.linspace(0, 1000, 81).reshape(9, 9)], axis=0)
    sc = StaticFeatureScaler().fit(st_arr, g).transform(st_arr)
    assert sc.shape == (3, 9, 9) and np.isclose(sc[0, 4, 4], 0.0) and np.isclose(sc[1, 4, 4], 0.0)
    rf = compute_receptive_field([{"kernel_size": 3, "padding": 1}, {"kernel_size": 3, "padding": 1}], input_height=9, input_width=9)
    assert rf["final_receptive_field"] == [5, 5] and rf["effective_grid_coverage_fraction"] == pytest.approx(25.0 / 81.0)
