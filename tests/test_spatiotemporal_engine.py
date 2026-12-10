"""Strict float64 mathematical parity, finite-difference, and checkpoint tests for Task 15 custom modules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from earthcast.autodiff import (
    Tensor,
    autodiff_gradcheck,
    conv3d,
    conv3d_naive_reference,
    global_avg_pool3d,
    mse_loss,
)
from earthcast.models.spatiotemporal import (
    ConvLSTMForecastNet,
    FactorizedSpatiotemporalAttentionNet,
    SpatiotemporalCNNGRU,
    SpatiotemporalCNNGRURegressor,
    SpatiotemporalCNNLSTM,
    SpatiotemporalCNNTransformer,
    SpatiotemporalCNNTransformerRegressor,
    TorchConvLSTMForecastNet,
    TorchFactorizedSpatiotemporalAttentionNet,
    TorchSpatiotemporalCNNGRU,
    TorchSpatiotemporalCNNLSTM,
    TorchSpatiotemporalCNNTransformer,
    sync_custom_cnn_recurrent_to_torch,
    sync_custom_cnn_transformer_to_torch,
    sync_custom_convlstm_forecast_to_torch,
    sync_custom_factorized_to_torch,
)
from earthcast.models.spatiotemporal_fusion import (
    HybridSpatiotemporalMLPNet,
    MultiTaskSpatiotemporalNet,
    TorchHybridSpatiotemporalNet,
    TorchMultiTaskSpatiotemporalNet,
    sync_custom_hybrid_spatiotemporal_to_torch,
    sync_custom_multitask_spatiotemporal_to_torch,
)
from earthcast.nn import (
    Conv3d,
    ConvLSTM,
    ConvLSTMCell,
    SharedSpatialEncoder,
    Small3DCNN,
    TorchConvLSTM,
    TorchSharedSpatialEncoder,
    TorchSmall3DCNN,
    sync_custom_3dcnn_to_torch,
    sync_custom_convlstm_to_torch,
    sync_custom_spatial_encoder_to_torch,
)
from earthcast.optimization import AdamW


def test_conv3d_naive_pytorch_and_finite_differences() -> None:
    rng = np.random.default_rng(11)
    x_np = rng.normal(0.0, 1.0, size=(2, 3, 5, 4, 4))
    w_np = rng.normal(0.0, 0.3, size=(4, 3, 3, 3, 3))
    b_np = rng.normal(0.0, 0.1, size=(4,))

    for stride, padding in (((1, 1, 1), (1, 1, 1)), ((2, 1, 2), (0, 1, 1))):
        ref_naive = conv3d_naive_reference(x_np, w_np, b_np, stride=stride, padding=padding)
        x_c = Tensor(x_np.copy(), requires_grad=True)
        w_c = Tensor(w_np.copy(), requires_grad=True)
        b_c = Tensor(b_np.copy(), requires_grad=True)
        out_c = conv3d(x_c, w_c, b_c, stride=stride, padding=padding)
        assert np.max(np.abs(out_c._data - ref_naive)) < 1e-12

        x_pt = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        w_pt = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
        b_pt = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)
        out_pt = torch.nn.functional.conv3d(x_pt, w_pt, b_pt, stride=stride, padding=padding)
        assert np.max(np.abs(out_c._data - out_pt.detach().numpy())) < 1e-12

        loss_c = (out_c * out_c).mean()
        loss_pt = (out_pt * out_pt).mean()
        loss_c.backward()
        loss_pt.backward()
        assert x_c.grad is not None and w_c.grad is not None and b_c.grad is not None
        assert np.max(np.abs(x_c.grad - x_pt.grad.numpy())) < 1e-12
        assert np.max(np.abs(w_c.grad - w_pt.grad.numpy())) < 1e-12
        assert np.max(np.abs(b_c.grad - b_pt.grad.numpy())) < 1e-12

    # Central finite difference check + Small3DCNN module parity
    x_fd = Tensor(x_np[:, :2, :4, :3, :3].copy(), requires_grad=True)
    w_fd = Tensor(w_np[:2, :2, :2, :2, :2].copy(), requires_grad=True)
    b_fd = Tensor(b_np[:2].copy(), requires_grad=True)
    gc = autodiff_gradcheck(lambda a, b, c: global_avg_pool3d(conv3d(a, b, c)).sum(), (x_fd, w_fd, b_fd))
    assert gc["passed"] is True

    m_c = Small3DCNN(3, channels=(4, 6), seed=19)
    m_p = TorchSmall3DCNN(3, channels=(4, 6)).double()
    sync_custom_3dcnn_to_torch(m_c, m_p)
    x_seq = rng.normal(0.0, 1.0, size=(2, 4, 3, 5, 5))
    xc = Tensor(x_seq.copy(), requires_grad=True)
    xp = torch.tensor(x_seq, dtype=torch.float64, requires_grad=True)
    yc = m_c(xc)
    yp = m_p(xp)
    assert np.max(np.abs(yc._data - yp.detach().numpy())) < 1e-12
    (yc * yc).mean().backward()
    (yp * yp).mean().backward()
    assert xc.grad is not None
    assert np.max(np.abs(xc.grad - xp.grad.numpy())) < 1e-12


def test_shared_spatial_encoder_float64_parity_and_eval_bn() -> None:
    rng = np.random.default_rng(21)
    for norm_type in ("groupnorm", "batchnorm"):
        x_np = rng.normal(0.0, 1.0, size=(2, 4, 5, 5, 5))
        enc_c = SharedSpatialEncoder(5, hidden_channels=(8, 12), embed_dim=10, norm_type=norm_type, spatial_agg="center_gap", seed=7)
        enc_p = TorchSharedSpatialEncoder(5, hidden_channels=(8, 12), embed_dim=10, norm_type=norm_type, spatial_agg="center_gap").double()
        sync_custom_spatial_encoder_to_torch(enc_c, enc_p)
        enc_c.train()
        enc_p.train()
        xc = Tensor(x_np.copy(), requires_grad=True)
        xp = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
        oc = enc_c(xc)
        op = enc_p(xp)
        assert np.max(np.abs(oc._data - op.detach().numpy())) < 1e-12
        oc.sum().backward()
        op.sum().backward()
        assert xc.grad is not None
        assert np.max(np.abs(xc.grad - xp.grad.numpy())) < 1e-12
        assert np.max(np.abs(enc_c.conv1.weight.grad - enc_p.conv1.weight.grad.numpy())) < 1e-11
        # Verify BatchNorm eval frozen running stats match identically too
        enc_c.eval()
        enc_p.eval()
        x2 = rng.normal(0.5, 0.8, size=(1, 4, 5, 5, 5))
        assert np.max(np.abs(enc_c(Tensor(x2, requires_grad=False))._data - enc_p(torch.tensor(x2, dtype=torch.float64)).detach().numpy())) < 1e-12


def test_convlstm_pytorch_parity_init_state_grads_and_truncated_bptt() -> None:
    rng = np.random.default_rng(31)
    x_np = rng.normal(0.0, 0.8, size=(2, 4, 3, 5, 5))
    h0_np = rng.normal(0.0, 0.3, size=(2, 4, 5, 5))
    c0_np = rng.normal(0.0, 0.3, size=(2, 4, 5, 5))

    cl_c = ConvLSTM(3, 4, kernel_size=3, forget_bias=1.0, seed=5)
    cl_p = TorchConvLSTM(3, 4, kernel_size=3, forget_bias=1.0).double()
    sync_custom_convlstm_to_torch(cl_c, cl_p)

    xc = Tensor(x_np.copy(), requires_grad=True)
    h0c = Tensor(h0_np.copy(), requires_grad=True)
    c0c = Tensor(c0_np.copy(), requires_grad=True)
    xp = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    h0p = torch.tensor(h0_np, dtype=torch.float64, requires_grad=True)
    c0p = torch.tensor(c0_np, dtype=torch.float64, requires_grad=True)

    seq_c, (hnc, cnc) = cl_c(xc, (h0c, c0c))
    seq_p, (hnp, cnp) = cl_p(xp, (h0p, c0p))
    assert seq_c is not None and seq_p is not None
    assert np.max(np.abs(seq_c._data - seq_p.detach().numpy())) < 1e-12
    assert np.max(np.abs(hnc._data - hnp.detach().numpy())) < 1e-12
    assert np.max(np.abs(cnc._data - cnp.detach().numpy())) < 1e-12

    ((hnc * hnc).mean() + (cnc * cnc).mean()).backward()
    ((hnp * hnp).mean() + (cnp * cnp).mean()).backward()
    assert xc.grad is not None and h0c.grad is not None and c0c.grad is not None
    assert np.max(np.abs(xc.grad - xp.grad.numpy())) < 1e-12
    assert np.max(np.abs(h0c.grad - h0p.grad.numpy())) < 1e-12
    assert np.max(np.abs(c0c.grad - c0p.grad.numpy())) < 1e-12
    assert np.max(np.abs(cl_c.cell.conv.weight.grad - cl_p.cell.conv.weight.grad.numpy())) < 1e-11

    # Finite difference check on ConvLSTMCell
    cell_c = ConvLSTMCell(2, 2, kernel_size=3, seed=3)
    x_sm = Tensor(rng.normal(0.0, 0.5, size=(1, 2, 3, 3)), requires_grad=True)
    gc = autodiff_gradcheck(lambda z: cell_c(z)[0].sum(), (x_sm,))
    assert gc["passed"] is True

    # Truncated BPTT preserves forward state values while cutting gradients cleanly before boundary
    cl_full = ConvLSTM(3, 4, kernel_size=3, truncated_bptt_steps=None, seed=9)
    cl_tbptt = ConvLSTM(3, 4, kernel_size=3, truncated_bptt_steps=2, seed=9)
    xf = Tensor(x_np.copy(), requires_grad=True)
    xt = Tensor(x_np.copy(), requires_grad=True)
    sf, _ = cl_full(xf)
    st, _ = cl_tbptt(xt)
    assert sf is not None and st is not None
    assert np.max(np.abs(sf._data - st._data)) < 1e-14
    st[:, -1].sum().backward()
    assert xt.grad is not None
    assert np.max(np.abs(xt.grad[:, :2])) == 0.0
    assert float(np.linalg.norm(xt.grad[:, 2:])) > 0.0


def test_all_spatiotemporal_and_fusion_models_float64_parity_and_adamw_steps() -> None:
    rng = np.random.default_rng(43)
    x_seq = rng.normal(0.0, 0.9, size=(3, 4, 5, 5, 5))
    x_tab = rng.normal(0.0, 0.9, size=(3, 7))
    x_cal = rng.normal(0.0, 0.9, size=(3, 4))
    y_t = rng.normal(0.0, 1.0, size=(3, 1))
    y_r = np.array([[0.0], [1.0], [1.0]], dtype=np.float64)

    pairs = [
        (
            SpatiotemporalCNNGRU(5, spatial_hidden=(6, 8), embed_dim=8, hidden_size=8, head_hidden_dim=8, cal_dim=4, dropout_p=0.0, seed=1),
            TorchSpatiotemporalCNNGRU(5, spatial_hidden=(6, 8), embed_dim=8, hidden_size=8, head_hidden_dim=8, cal_dim=4, dropout_p=0.0),
            sync_custom_cnn_recurrent_to_torch,
            True,
        ),
        (
            SpatiotemporalCNNLSTM(5, spatial_hidden=(6, 8), embed_dim=8, hidden_size=8, head_hidden_dim=8, dropout_p=0.0, seed=2),
            TorchSpatiotemporalCNNLSTM(5, spatial_hidden=(6, 8), embed_dim=8, hidden_size=8, head_hidden_dim=8, dropout_p=0.0),
            sync_custom_cnn_recurrent_to_torch,
            False,
        ),
        (
            SpatiotemporalCNNTransformer(5, spatial_hidden=(6, 8), embed_dim=8, num_heads=2, num_layers=1, d_ff=16, head_hidden_dim=8, cal_dim=4, dropout_p=0.0, seed=3),
            TorchSpatiotemporalCNNTransformer(5, spatial_hidden=(6, 8), embed_dim=8, num_heads=2, num_layers=1, d_ff=16, head_hidden_dim=8, cal_dim=4, dropout_p=0.0),
            sync_custom_cnn_transformer_to_torch,
            True,
        ),
        (
            ConvLSTMForecastNet(5, hidden_channels=6, seed=4),
            TorchConvLSTMForecastNet(5, hidden_channels=6),
            sync_custom_convlstm_forecast_to_torch,
            False,
        ),
        (
            FactorizedSpatiotemporalAttentionNet(5, grid_height=5, grid_width=5, embed_dim=8, num_heads=2, d_ff=16, cal_dim=4, dropout_p=0.0, seed=5),
            TorchFactorizedSpatiotemporalAttentionNet(5, grid_height=5, grid_width=5, embed_dim=8, num_heads=2, d_ff=16, cal_dim=4, dropout_p=0.0),
            sync_custom_factorized_to_torch,
            True,
        ),
    ]

    for c_mod, p_mod, sync_fn, use_cal in pairs:
        sync_fn(c_mod, p_mod, dtype=torch.float64)
        c_mod.eval()
        p_mod.eval()
        xc = Tensor(x_seq.copy(), requires_grad=True)
        xp = torch.tensor(x_seq, dtype=torch.float64, requires_grad=True)
        if use_cal:
            yc = c_mod(xc, Tensor(x_cal.copy(), requires_grad=False))
            yp = p_mod(xp, torch.tensor(x_cal, dtype=torch.float64))
        else:
            yc = c_mod(xc)
            yp = p_mod(xp)
        assert np.max(np.abs(yc._data - yp.detach().numpy())) < 1e-11, type(c_mod).__name__
        loss_c = mse_loss(yc, Tensor(y_t, requires_grad=False))
        loss_p = torch.nn.functional.mse_loss(yp, torch.tensor(y_t, dtype=torch.float64))
        loss_c.backward()
        loss_p.backward()
        assert xc.grad is not None
        assert np.max(np.abs(xc.grad - xp.grad.numpy())) < 1e-11, type(c_mod).__name__

    # Hybrid & MultiTask parity + 3 AdamW optimizer steps parity
    hyb_c = HybridSpatiotemporalMLPNet(st_kind="cnn_gru", in_channels=5, tabular_features=7, embed_dim=8, hidden_size=8, tabular_hidden_dims=(10, 6), fusion_hidden_dims=(8,), seed=6)
    hyb_p = TorchHybridSpatiotemporalNet(st_kind="cnn_gru", in_channels=5, tabular_features=7, embed_dim=8, hidden_size=8, tabular_hidden_dims=(10, 6), fusion_hidden_dims=(8,), dropout_p=0.0)
    sync_custom_hybrid_spatiotemporal_to_torch(hyb_c, hyb_p, dtype=torch.float64)
    hyb_c.eval()
    hyb_p.eval()
    xc = Tensor(x_seq.copy(), requires_grad=True)
    xtc = Tensor(x_tab.copy(), requires_grad=True)
    xp = torch.tensor(x_seq, dtype=torch.float64, requires_grad=True)
    xtp = torch.tensor(x_tab, dtype=torch.float64, requires_grad=True)
    yhc = hyb_c(xc, xtc)
    yhp = hyb_p(xp, xtp)
    assert np.max(np.abs(yhc._data - yhp.detach().numpy())) < 1e-11
    mse_loss(yhc, Tensor(y_t, requires_grad=False)).backward()
    torch.nn.functional.mse_loss(yhp, torch.tensor(y_t, dtype=torch.float64)).backward()
    assert xc.grad is not None and xtc.grad is not None
    assert np.max(np.abs(xc.grad - xp.grad.numpy())) < 1e-11
    assert np.max(np.abs(xtc.grad - xtp.grad.numpy())) < 1e-11

    mt_c = MultiTaskSpatiotemporalNet(5, embed_dim=8, hidden_size=8, head_hidden_dim=8, seed=8)
    mt_p = TorchMultiTaskSpatiotemporalNet(5, embed_dim=8, hidden_size=8, head_hidden_dim=8, dropout_p=0.0)
    sync_custom_multitask_spatiotemporal_to_torch(mt_c, mt_p, dtype=torch.float64)
    mt_c.eval()
    mt_p.eval()
    ptc, prc = mt_c(Tensor(x_seq.copy(), requires_grad=False))
    ptp, prp = mt_p(torch.tensor(x_seq, dtype=torch.float64))
    assert np.max(np.abs(ptc._data - ptp.detach().numpy())) < 1e-11
    assert np.max(np.abs(prc._data - prp.detach().numpy())) < 1e-11

    # Multiple-step AdamW parity on CNN-Transformer
    ct_c = SpatiotemporalCNNTransformer(5, spatial_hidden=(6, 8), embed_dim=8, num_heads=2, num_layers=1, d_ff=16, head_hidden_dim=8, dropout_p=0.0, seed=10)
    ct_p = TorchSpatiotemporalCNNTransformer(5, spatial_hidden=(6, 8), embed_dim=8, num_heads=2, num_layers=1, d_ff=16, head_hidden_dim=8, dropout_p=0.0)
    sync_custom_cnn_transformer_to_torch(ct_c, ct_p, dtype=torch.float64)
    opt_c = AdamW(learning_rate=1e-2, weight_decay=0.0)
    opt_p = torch.optim.AdamW(ct_p.parameters(), lr=1e-2, weight_decay=0.0)
    from earthcast.autodiff import optimizer_step, zero_grad

    for _ in range(3):
        zero_grad(ct_c.parameters())
        opt_p.zero_grad()
        yc_s = ct_c(Tensor(x_seq, requires_grad=False))
        yp_s = ct_p(torch.tensor(x_seq, dtype=torch.float64))
        assert np.max(np.abs(yc_s._data - yp_s.detach().numpy())) < 1e-11
        mse_loss(yc_s, Tensor(y_t, requires_grad=False)).backward()
        torch.nn.functional.mse_loss(yp_s, torch.tensor(y_t, dtype=torch.float64)).backward()
        optimizer_step(ct_c.parameters(), opt_c)
        opt_p.step()


def test_custom_spatiotemporal_estimators_fit_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    x = rng.normal(0.0, 1.0, size=(24, 4, 3, 5, 5))
    y = 2.0 * x[:, -1, 0, 2, 2] - 1.0 * x[:, 0, 1, 1, 1]
    for cls, name in (
        (SpatiotemporalCNNGRURegressor, "st_gru"),
        (SpatiotemporalCNNTransformerRegressor, "st_tr"),
    ):
        est = cls(embed_dim=8, hidden_size=8, batch_size=8, max_epochs=2, patience=2, seed=42).fit(x[:16], y[:16], X_dev=x[16:], y_dev=y[16:])
        p1 = est.predict(x[16:])
        est.save_checkpoint(tmp_path / name)
        est_l, _ = cls.load_checkpoint(tmp_path / name)
        p2 = est_l.predict(x[16:])
        assert np.allclose(p1, p2, atol=1e-12)
