"""Comprehensive autodiff, BPTT, PyTorch float64 parity, and temporal causality tests for Task 13."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn as torch_nn

from earthcast.autodiff import Tensor, bmm, sequence_mean, sequence_sum, split, stack, swapaxes, unbind
from earthcast.models.hybrid_recurrent import (
    HybridRecurrentMLPNet,
    TorchHybridRecurrentMLPNet,
    sync_custom_hybrid_recurrent_to_torch,
)
from earthcast.models.recurrent import (
    GRUClassifier,
    LSTMRegressor,
    RNNRegressor,
    RecurrentEncoderNet,
    TorchRecurrentNet,
    sync_custom_recurrent_to_torch,
)
from earthcast.nn import GRU, LSTM, RNN, GRUCell, LSTMCell, RNNCell, manual_rnn_bptt_reference, orthogonal_init
from earthcast.optimization import Adam
from earthcast.regional.config import CANONICAL_DYNAMIC_CHANNELS
from earthcast.regional.normalization import RegionalChannelNormalizer
from earthcast.regional.temporal import (
    build_regional_temporal_representations,
    compute_hourly_regional_summary,
    iter_lazy_sequence_batches,
    load_temporal_feature_cache,
    map_origins_to_hourly_indices,
    save_temporal_feature_cache,
    slice_causal_sequences,
    TorchSequenceDataset,
    validate_hourly_continuity_and_holdout,
)


def _central_fd(fn, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = arr.astype(np.float64).copy()
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(x[idx])
        x[idx] = orig + eps
        f_pos = float(fn(x))
        x[idx] = orig - eps
        f_neg = float(fn(x))
        x[idx] = orig
        grad[idx] = (f_pos - f_neg) / (2.0 * eps)
        it.iternext()
    return grad


def test_autodiff_sequence_operations_and_orthogonal_init() -> None:
    rng = np.random.default_rng(7)
    a_np = rng.normal(size=(2, 3, 4))
    b_np = rng.normal(size=(2, 4, 5))

    # stack / unbind / split / swapaxes / sequence reductions
    t0 = Tensor(a_np[:, 0, :], requires_grad=True)
    t1 = Tensor(a_np[:, 1, :], requires_grad=True)
    t2 = Tensor(a_np[:, 2, :], requires_grad=True)
    st = stack([t0, t1, t2], axis=1)
    assert st.shape == (2, 3, 4)
    chunks = split(st, [1, 2], axis=1)
    sw = swapaxes(bmm(st, Tensor(b_np, requires_grad=True)), 1, 2)
    loss = sequence_sum(sw, axis=2).sum() + sequence_mean(chunks[1], axis=1).sum()
    loss.backward()

    # Verify against PyTorch
    p0 = torch.tensor(a_np[:, 0, :], dtype=torch.float64, requires_grad=True)
    p1 = torch.tensor(a_np[:, 1, :], dtype=torch.float64, requires_grad=True)
    p2 = torch.tensor(a_np[:, 2, :], dtype=torch.float64, requires_grad=True)
    pb = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)
    pst = torch.stack([p0, p1, p2], dim=1)
    pchunks = torch.split(pst, [1, 2], dim=1)
    psw = torch.bmm(pst, pb).swapaxes(1, 2)
    ploss = psw.sum(dim=2).sum() + pchunks[1].mean(dim=1).sum()
    ploss.backward()

    np.testing.assert_allclose(st.numpy(), pst.detach().numpy(), rtol=0, atol=1e-14)
    np.testing.assert_allclose(t0.grad, p0.grad.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(t1.grad, p1.grad.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(t2.grad, p2.grad.numpy(), rtol=0, atol=1e-13)
    assert len(unbind(st, axis=1)) == 3

    # orthogonal init check (square and rectangular)
    q_sq = orthogonal_init((16, 16), seed=42)
    np.testing.assert_allclose(q_sq.T @ q_sq, np.eye(16), atol=1e-13)
    q_tall = orthogonal_init((12, 6), gain=1.5, seed=42)
    np.testing.assert_allclose(q_tall.T @ q_tall, (1.5**2) * np.eye(6), atol=1e-13)


def test_rnn_manual_bptt_finite_diff_and_pytorch_parity() -> None:
    rng = np.random.default_rng(11)
    bsz, seq_len, in_dim, hid_dim = 3, 5, 4, 3
    x_np = rng.normal(size=(bsz, seq_len, in_dim))
    h0_np = rng.normal(size=(bsz, hid_dim))
    w_out_g = rng.normal(size=(bsz, seq_len, hid_dim))
    w_hn_g = rng.normal(size=(bsz, hid_dim))

    rnn = RNN(in_dim, hid_dim, num_layers=1, nonlinearity="tanh", seed=42)
    cell = rnn.cells[0]
    x_t = Tensor(x_np, requires_grad=True)
    h0_t = Tensor(h0_np[None, :, :], requires_grad=True)
    out_t, hn_t = rnn(x_t, h0_t)
    loss = (out_t * Tensor(w_out_g)).sum() + (hn_t[0] * Tensor(w_hn_g)).sum()
    loss.backward()

    # 1. Explicit manual NumPy BPTT reference
    ref = manual_rnn_bptt_reference(
        x_np,
        cell.weight_ih._data,
        cell.weight_hh._data,
        cell.bias_ih._data,
        cell.bias_hh._data,
        h0_np,
        grad_output=w_out_g,
        grad_h_n=w_hn_g,
        nonlinearity="tanh",
    )
    np.testing.assert_allclose(out_t.numpy(), ref["outputs"], atol=1e-14)
    np.testing.assert_allclose(hn_t.numpy()[0], ref["h_n"], atol=1e-14)
    np.testing.assert_allclose(x_t.grad, ref["grad_x"], atol=1e-13)
    np.testing.assert_allclose(h0_t.grad[0], ref["grad_h_0"], atol=1e-13)
    np.testing.assert_allclose(cell.weight_ih.grad, ref["grad_weight_ih"], atol=1e-13)
    np.testing.assert_allclose(cell.weight_hh.grad, ref["grad_weight_hh"], atol=1e-13)
    np.testing.assert_allclose(cell.bias_ih.grad, ref["grad_bias_ih"], atol=1e-13)
    np.testing.assert_allclose(cell.bias_hh.grad, ref["grad_bias_hh"], atol=1e-13)

    # 2. Central finite difference check on weight_hh
    def _loss_whh(w_cand: np.ndarray) -> float:
        orig = cell.weight_hh._data.copy()
        cell.weight_hh._data = w_cand.copy()
        o, h = rnn(Tensor(x_np), Tensor(h0_np[None, :, :]))
        val = float((o * Tensor(w_out_g)).sum().item() + (h[0] * Tensor(w_hn_g)).sum().item())
        cell.weight_hh._data = orig
        return val

    fd_whh = _central_fd(_loss_whh, cell.weight_hh._data)
    np.testing.assert_allclose(cell.weight_hh.grad, fd_whh, atol=1e-7)

    # 3. PyTorch float64 parity (stacked 2-layer RNN)
    rnn2 = RNN(in_dim, hid_dim, num_layers=2, nonlinearity="tanh", seed=42)
    pt_rnn2 = torch_nn.RNN(in_dim, hid_dim, num_layers=2, batch_first=True, nonlinearity="tanh").double()
    with torch.no_grad():
        for l_i in range(2):
            c_l = rnn2.cells[l_i]
            getattr(pt_rnn2, f"weight_ih_l{l_i}").copy_(torch.tensor(c_l.weight_ih._data.T, dtype=torch.float64))
            getattr(pt_rnn2, f"weight_hh_l{l_i}").copy_(torch.tensor(c_l.weight_hh._data.T, dtype=torch.float64))
            getattr(pt_rnn2, f"bias_ih_l{l_i}").copy_(torch.tensor(c_l.bias_ih._data, dtype=torch.float64))
            getattr(pt_rnn2, f"bias_hh_l{l_i}").copy_(torch.tensor(c_l.bias_hh._data, dtype=torch.float64))

    h0_2 = rng.normal(size=(2, bsz, hid_dim))
    xc = Tensor(x_np, requires_grad=True)
    hc = Tensor(h0_2, requires_grad=True)
    oc, hnc = rnn2(xc, hc)
    (oc.sum() + hnc[-1].sum()).backward()

    xp = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    hp = torch.tensor(h0_2, dtype=torch.float64, requires_grad=True)
    op, hnp = pt_rnn2(xp, hp)
    (op.sum() + hnp[-1].sum()).backward()

    np.testing.assert_allclose(oc.numpy(), op.detach().numpy(), atol=1e-13)
    np.testing.assert_allclose(hnc.numpy(), hnp.detach().numpy(), atol=1e-13)
    np.testing.assert_allclose(xc.grad, xp.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(hc.grad, hp.grad.numpy(), atol=1e-12)
    for l_i in range(2):
        np.testing.assert_allclose(rnn2.cells[l_i].weight_hh.grad, getattr(pt_rnn2, f"weight_hh_l{l_i}").grad.numpy().T, atol=1e-12)


@pytest.mark.parametrize("cell_kind", ["lstm", "gru"])
def test_lstm_and_gru_cell_sequence_pytorch_parity(cell_kind: str) -> None:
    rng = np.random.default_rng(29)
    bsz, seq_len, in_dim, hid_dim = 3, 6, 4, 5
    x_np = rng.normal(size=(bsz, seq_len, in_dim))
    h0_np = rng.normal(size=(2, bsz, hid_dim))
    c0_np = rng.normal(size=(2, bsz, hid_dim))

    if cell_kind == "lstm":
        net = RecurrentEncoderNet(in_dim, hid_dim, 1, cell_type="lstm", num_layers=2, aggregation="last_mean", head_hidden_dim=4, seed=42)
        pt = TorchRecurrentNet(in_dim, hid_dim, 1, cell_type="lstm", num_layers=2, aggregation="last_mean", head_hidden_dim=4)
    else:
        net = RecurrentEncoderNet(in_dim, hid_dim, 1, cell_type="gru", num_layers=2, aggregation="mean", head_hidden_dim=4, seed=42)
        pt = TorchRecurrentNet(in_dim, hid_dim, 1, cell_type="gru", num_layers=2, aggregation="mean", head_hidden_dim=4)

    sync_custom_recurrent_to_torch(net, pt, dtype=torch.float64)
    net.eval()
    pt.eval()

    # Check single-cell forget bias only applied once on LSTM
    if cell_kind == "lstm":
        lc = net.encoder.cells[0]
        assert isinstance(lc, LSTMCell)
        np.testing.assert_allclose(lc.bias_ih._data[hid_dim : 2 * hid_dim], np.ones(hid_dim))
        np.testing.assert_allclose(lc.bias_hh._data[hid_dim : 2 * hid_dim], np.zeros(hid_dim))

    xc = Tensor(x_np, requires_grad=True)
    hx_c = (Tensor(h0_np, requires_grad=True), Tensor(c0_np, requires_grad=True)) if cell_kind == "lstm" else Tensor(h0_np, requires_grad=True)
    yc = net(xc, hx_c)
    ((yc - Tensor(np.ones_like(yc._data))) ** 2).mean().backward()

    xp = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    hx_p = (
        torch.tensor(h0_np, dtype=torch.float64, requires_grad=True),
        torch.tensor(c0_np, dtype=torch.float64, requires_grad=True),
    ) if cell_kind == "lstm" else torch.tensor(h0_np, dtype=torch.float64, requires_grad=True)
    yp = pt(xp, hx_p)
    ((yp - 1.0) ** 2).mean().backward()

    np.testing.assert_allclose(yc.numpy(), yp.detach().numpy(), atol=1e-13)
    np.testing.assert_allclose(xc.grad, xp.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(net.encoder.cells[0].weight_hh.grad, getattr(pt.encoder, "weight_hh_l0").grad.numpy().T, atol=1e-12)
    np.testing.assert_allclose(net.encoder.cells[1].bias_ih.grad, getattr(pt.encoder, "bias_ih_l1").grad.numpy(), atol=1e-12)


def test_truncated_bptt_and_long_graph_stability() -> None:
    rng = np.random.default_rng(17)
    x_np = rng.normal(size=(2, 6, 3))
    target = rng.normal(size=(2, 3))

    full_lstm = LSTM(3, 3, num_layers=1, truncate_steps=None, seed=42)
    tbptt_lstm = LSTM(3, 3, num_layers=1, truncate_steps=2, seed=42)
    tbptt_lstm.load_state_dict(full_lstm.state_dict(), strict=True)

    # Forward values must be identical across truncation boundaries
    xf = Tensor(x_np, requires_grad=True)
    xt = Tensor(x_np, requires_grad=True)
    out_f, (hn_f, cn_f) = full_lstm(xf)
    out_t, (hn_t, cn_t) = tbptt_lstm(xt)
    np.testing.assert_allclose(out_f.numpy(), out_t.numpy(), atol=1e-14)
    np.testing.assert_allclose(hn_f.numpy(), hn_t.numpy(), atol=1e-14)
    np.testing.assert_allclose(cn_f.numpy(), cn_t.numpy(), atol=1e-14)

    # Objective on final timestep t=5 only: with truncate_steps=2, boundary after t=1 and t=3,
    # so gradients into inputs at t < 4 must be exactly zero!
    ((hn_t[0] - Tensor(target)) ** 2).sum().backward()
    np.testing.assert_allclose(xt.grad[:, :4, :], 0.0, atol=1e-15)
    assert np.linalg.norm(xt.grad[:, 4:, :]) > 0.0

    # Shared parameter registration uniqueness and long L=48 graph without RecursionError
    assert len(list(tbptt_lstm.parameters())) == 4
    long_gru = GRU(3, 4, seed=42)
    x_long = Tensor(rng.normal(size=(2, 48, 3)), requires_grad=True)
    ol, _ = long_gru(x_long)
    ol.mean().backward()
    assert np.isfinite(x_long.grad).all()


def test_recurrent_wrappers_checkpoints_and_hybrid_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(33)
    x_seq = rng.normal(size=(36, 8, 5))
    x_tab = rng.normal(size=(36, 10))
    y_reg = 2.0 * x_seq[:, -1, 0] - 0.5 * x_seq[:, 2, 1] + 0.2 * rng.normal(size=36)
    y_cls = (y_reg > np.median(y_reg)).astype(np.int64)

    reg = LSTMRegressor(hidden_size=8, head_hidden_dim=8, optimizer=Adam(0.01), batch_size=12, max_epochs=3, patience=None, seed=42)
    reg.fit(x_seq[:24], y_reg[:24], X_dev=x_seq[24:], y_dev=y_reg[24:])
    preds_before = reg.predict(x_seq[24:])
    ckpt_base = tmp_path / "lstm_reg"
    reg.save_checkpoint(ckpt_base)
    reloaded, _ = LSTMRegressor.load_checkpoint(ckpt_base)
    np.testing.assert_allclose(preds_before, reloaded.predict(x_seq[24:]), atol=1e-13)

    cls = GRUClassifier(hidden_size=8, head_hidden_dim=8, optimizer=Adam(0.01), batch_size=12, max_epochs=3, patience=None, seed=42)
    cls.fit(x_seq[:24], y_cls[:24], X_dev=x_seq[24:], y_dev=y_cls[24:])
    p_cls = cls.predict_proba(x_seq[24:])
    assert np.all((p_cls > 0.0) & (p_cls < 1.0))

    # Hybrid Recurrent + Tabular float64 parity vs TorchHybridRecurrentMLPNet
    hy_c = HybridRecurrentMLPNet(seq_input_size=5, tabular_features=10, hidden_size=8, seq_embed_dim=6, tabular_hidden_dims=(8,), fusion_hidden_dims=(6,), seed=42)
    hy_p = TorchHybridRecurrentMLPNet(seq_input_size=5, tabular_features=10, hidden_size=8, seq_embed_dim=6, tabular_hidden_dims=(8,), fusion_hidden_dims=(6,))
    sync_custom_hybrid_recurrent_to_torch(hy_c, hy_p, dtype=torch.float64)
    hy_c.eval()
    hy_p.eval()
    xs_t = Tensor(x_seq[:4], requires_grad=True)
    xt_t = Tensor(x_tab[:4], requires_grad=True)
    out_hc = hy_c({"sequence": xs_t, "tabular": xt_t})
    out_hc.sum().backward()

    xs_p = torch.tensor(x_seq[:4], dtype=torch.float64, requires_grad=True)
    xt_p = torch.tensor(x_tab[:4], dtype=torch.float64, requires_grad=True)
    out_hp = hy_p(xs_p, xt_p)
    out_hp.sum().backward()
    np.testing.assert_allclose(out_hc.numpy(), out_hp.detach().numpy(), atol=1e-13)
    np.testing.assert_allclose(xt_t.grad, xt_p.grad.numpy(), atol=1e-12)
    np.testing.assert_allclose(xs_t.grad, xs_p.grad.numpy(), atol=1e-12)


def test_temporal_causality_circular_wind_scaler_and_cache_integrity(tmp_path: Path) -> None:
    # Build continuous timeline 2022-12-20 through 2023-01-10 (no 2025+)
    ts = pd.date_range("2022-12-20T00:00:00Z", "2023-01-10T23:00:00Z", freq="1h")
    n_t = len(ts)
    rng = np.random.default_rng(101)
    raw = rng.normal(15.0, 2.0, size=(n_t, 11, 9, 9)).astype(np.float32)
    raw[:, 3] = rng.exponential(0.3, size=(n_t, 9, 9)).astype(np.float32)  # nonnegative precip
    # Circular wind check at step 0: half +10 deg, half 350 deg -> mean cos > 0.9, mean sin ~ 0.0
    ang = np.deg2rad(np.where(np.arange(81).reshape(9, 9) % 2 == 0, 10.0, 350.0))
    raw[0, 7] = np.sin(ang).astype(np.float32)
    raw[0, 8] = np.cos(ang).astype(np.float32)

    summ = compute_hourly_regional_summary(raw, channel_names=CANONICAL_DYNAMIC_CHANNELS)
    assert summ.shape == (n_t, 26)
    assert abs(float(summ[0, 22])) < 0.05  # sin mean near 0
    assert float(summ[0, 23]) > 0.95       # cos mean near +1 (never arithmetic 180 deg)

    norm = RegionalChannelNormalizer().fit_from_array(
        raw,
        ts,
        dataset_fingerprint="syn_fp",
    )
    rep_a = build_regional_temporal_representations(raw, ts, norm, dataset_fingerprint="syn_fp")

    # Mutate 2023+ observations strictly: train-only scaler stats must remain IDENTICAL, and pre-2023 windows must not change!
    raw_mut = raw.copy()
    post_2023 = np.asarray(ts >= pd.Timestamp("2023-01-01T00:00:00Z"))
    raw_mut[post_2023] = 99.0
    rep_b = build_regional_temporal_representations(raw_mut, ts, norm, dataset_fingerprint="syn_fp")
    assert rep_a["summary_scaler_state"]["mean"] == rep_b["summary_scaler_state"]["mean"]
    assert rep_a["summary_scaler_state"]["std"] == rep_b["summary_scaler_state"]["std"]
    pre_idx = np.array([150, 200], dtype=np.int64)
    np.testing.assert_allclose(
        slice_causal_sequences(rep_a["center_plus_summary_37"], pre_idx, 24),
        slice_causal_sequences(rep_b["center_plus_summary_37"], pre_idx, 24),
        atol=1e-6,
    )

    # Missing-hour and 2025+ holdout rejection before data use
    bad_ts = ts.delete(10)
    with pytest.raises(ValueError, match="Missing or irregular"):
        validate_hourly_continuity_and_holdout(bad_ts)
    holdout_ts = pd.date_range("2024-12-31T20:00:00Z", "2025-01-01T02:00:00Z", freq="1h")
    with pytest.raises(PermissionError, match="2025\\+ holdout"):
        validate_hourly_continuity_and_holdout(holdout_ts)

    # Lazy PyTorch Dataset & batch iterator alignment check across L in (1, 6, 24, 168)
    origins = ts[200:240]
    pos = map_origins_to_hourly_indices(ts, origins, max_lookback_hours=168)
    targets = np.arange(len(pos), dtype=np.float32)
    for L in (1, 6, 24, 168):
        ds_pt = TorchSequenceDataset(rep_a["center_11"], pos, targets, lookback_hours=L)
        x0, y0 = ds_pt[5]
        assert x0.shape == (L, 11)
        np.testing.assert_allclose(x0[-1].numpy(), rep_a["center_11"][pos[5]], atol=1e-6)
        assert float(y0) == float(targets[5])
        batches = list(iter_lazy_sequence_batches(rep_a["center_11"], pos, targets, lookback_hours=L, batch_size=16, shuffle=False))
        assert sum(len(b["target"]) for b in batches) == len(pos)

    # Cache integrity check
    c_dir = tmp_path / "temporal_cache"
    save_temporal_feature_cache(c_dir, rep_a)
    reloaded = load_temporal_feature_cache(c_dir, expected_dataset_fingerprint="syn_fp", expected_timestamps_sha256=rep_a["timestamps_sha256"])
    np.testing.assert_allclose(reloaded["center_plus_summary_37"], rep_a["center_plus_summary_37"], atol=1e-6)
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        load_temporal_feature_cache(c_dir, expected_dataset_fingerprint="wrong_fp")
