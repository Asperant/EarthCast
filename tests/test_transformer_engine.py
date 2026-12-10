"""Unit and mathematical verification tests for Task 14 Softmax, Attention, Transformers, and Hybrids."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from earthcast.autodiff import (
    Tensor,
    build_causal_mask,
    build_key_padding_mask,
    combine_attention_masks,
    log_softmax,
    masked_softmax,
    no_grad,
    optimizer_step,
    scaled_dot_product_attention,
    softmax,
)
from earthcast.models import (
    GRUAttentionClassifier,
    GRUAttentionNet,
    GRUAttentionRegressor,
    HybridTransformerClassifier,
    HybridTransformerMLPNet,
    HybridTransformerRegressor,
    TemporalTransformerNet,
    TorchGRUAttentionNet,
    TorchHybridTransformerMLPNet,
    TorchTemporalTransformerNet,
    TransformerClassifier,
    TransformerRegressor,
    sync_custom_gru_attn_to_torch,
    sync_custom_hybrid_transformer_to_torch,
    sync_custom_transformer_to_torch,
)
from earthcast.nn import (
    LearnedAttentionPooling,
    LearnedPositionalEncoding,
    MultiHeadAttention,
    SinusoidalPositionalEncoding,
    TransformerDecoder,
    TransformerEncoder,
    compute_cyclic_calendar_encoding,
)
from earthcast.optimization import Adam, AdamW


def _central_fd(fn, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = arr.astype(np.float64).copy()
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        orig = float(x[idx])
        x[idx] = orig + eps
        fp = float(fn(x))
        x[idx] = orig - eps
        fn_v = float(fn(x))
        x[idx] = orig
        grad[idx] = (fp - fn_v) / (2.0 * eps)
        it.iternext()
    return grad


def test_softmax_log_softmax_stability_masks_and_gradients() -> None:
    rng = np.random.default_rng(101)
    x_np = rng.normal(size=(3, 4, 5))
    up_np = rng.normal(size=(3, 4, 5))

    # 1. Exact normalization, translation invariance, extreme logits, uniform logits
    tx = Tensor(x_np, requires_grad=True)
    p = softmax(tx, axis=-1)
    assert np.allclose(np.sum(p.numpy(), axis=-1), 1.0, atol=1e-13)
    p_shift = softmax(Tensor(x_np + 1250.0, requires_grad=False), axis=-1)
    assert np.max(np.abs(p.numpy() - p_shift.numpy())) < 1e-13

    p_neg = softmax(Tensor(np.array([[-1e4, -1e4 + 1.0, -1e4 + 2.0]])), axis=-1)
    assert np.all(np.isfinite(p_neg.numpy())) and np.isclose(p_neg.numpy().sum(), 1.0, atol=1e-13)

    p_uni = softmax(Tensor(np.full((2, 4), 7.5)), axis=1)
    assert np.allclose(p_uni.numpy(), 0.25, atol=1e-14)

    # 2. Gradient parity against PyTorch + central finite differences
    (p * Tensor(up_np)).sum().backward()
    pt_x = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    pt_p = torch.softmax(pt_x, dim=-1)
    (pt_p * torch.tensor(up_np, dtype=torch.float64)).sum().backward()
    assert np.max(np.abs(p.numpy() - pt_p.detach().numpy())) < 1e-14
    assert np.max(np.abs(tx.grad - pt_x.grad.numpy())) < 1e-14

    fd_sm = _central_fd(lambda a: float((softmax(Tensor(a), axis=1).numpy() * up_np).sum()), x_np)
    tx2 = Tensor(x_np, requires_grad=True)
    (softmax(tx2, axis=1) * Tensor(up_np)).sum().backward()
    assert np.max(np.abs(tx2.grad - fd_sm)) < 1e-8

    # 3. log_softmax parity
    tx_ls = Tensor(x_np, requires_grad=True)
    ls = log_softmax(tx_ls, axis=1)
    (ls * Tensor(up_np)).sum().backward()
    pt_x2 = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    pt_ls = torch.log_softmax(pt_x2, dim=1)
    (pt_ls * torch.tensor(up_np, dtype=torch.float64)).sum().backward()
    assert np.max(np.abs(ls.numpy() - pt_ls.detach().numpy())) < 1e-14
    assert np.max(np.abs(tx_ls.grad - pt_x2.grad.numpy())) < 1e-13

    # 4. Masked softmax: True=allowed, False=excluded, exact 0 prob & 0 grad on excluded entries
    mask = np.array(
        [
            [True, True, False, False],
            [True, False, True, True],
        ]
    )
    xm = Tensor([[1.0, 2.0, 50.0, 100.0], [0.5, 99.0, -1.0, 0.2]], requires_grad=True)
    pm = masked_softmax(xm, mask=mask, axis=-1)
    assert np.all(pm.numpy()[~mask] == 0.0)
    upm = np.array([[1.0, -0.5, 99.0, -99.0], [0.2, 10.0, 0.4, -0.3]])
    (pm * Tensor(upm)).sum().backward()
    assert np.all(xm.grad[~mask] == 0.0)

    # 5. Fully masked row rejection & invalid axis/inputs
    bad_mask = np.array([[True, True], [False, False]])
    with pytest.raises(ValueError, match="Fully masked"):
        softmax(Tensor([[1.0, 2.0], [3.0, 4.0]]), axis=-1, mask=bad_mask)
    with pytest.raises(ValueError, match="out of bounds"):
        softmax(tx, axis=5)
    with pytest.raises(TypeError):
        softmax(tx, axis=True)  # type: ignore[arg-type]


def test_scaled_dot_product_attention_masks_and_pytorch_parity() -> None:
    rng = np.random.default_rng(202)
    b, h, l_q, l_k, dk, dv = 2, 3, 4, 6, 5, 7
    q_np = rng.normal(size=(b, h, l_q, dk))
    k_np = rng.normal(size=(b, h, l_k, dk))
    v_np = rng.normal(size=(b, h, l_k, dv))
    # Combine causal-like lower mask & key padding (last column all padding)
    key_pad = np.array([[True, True, True, True, False, False], [True, True, True, True, True, False]])
    c_mask = build_causal_mask(l_q, l_k)
    full_mask = combine_attention_masks(c_mask, build_key_padding_mask(key_pad))

    qt, kt, vt = Tensor(q_np, requires_grad=True), Tensor(k_np, requires_grad=True), Tensor(v_np, requires_grad=True)
    out, weights = scaled_dot_product_attention(qt, kt, vt, mask=full_mask, return_weights=True)
    assert out.shape == (b, h, l_q, dv)
    assert weights.shape == (b, h, l_q, l_k)
    # Column 5 is padding everywhere -> zero attention probability and zero gradient in K[:, :, 5] and V[:, :, 5]
    assert np.all(weights.numpy()[:, :, :, 5] == 0.0)

    up = rng.normal(size=out.shape)
    (out * Tensor(up)).sum().backward()
    assert np.all(kt.grad[:, :, 5, :] == 0.0)
    assert np.all(vt.grad[:, :, 5, :] == 0.0)

    # PyTorch SDPA parity (PyTorch boolean attn_mask: True = ALLOWED)
    pq = torch.tensor(q_np, dtype=torch.float64, requires_grad=True)
    pk = torch.tensor(k_np, dtype=torch.float64, requires_grad=True)
    pv = torch.tensor(v_np, dtype=torch.float64, requires_grad=True)
    pmask = torch.tensor(np.broadcast_to(full_mask, (b, h, l_q, l_k)).copy(), dtype=torch.bool)
    p_out = torch.nn.functional.scaled_dot_product_attention(pq, pk, pv, attn_mask=pmask)
    (p_out * torch.tensor(up, dtype=torch.float64)).sum().backward()

    assert np.max(np.abs(out.numpy() - p_out.detach().numpy())) < 1e-13
    assert np.max(np.abs(qt.grad - pq.grad.numpy())) < 1e-13
    assert np.max(np.abs(kt.grad - pk.grad.numpy())) < 1e-13
    assert np.max(np.abs(vt.grad - pv.grad.numpy())) < 1e-13

    # Shared tensor self-attention gradient accumulation + no_grad
    xs = Tensor(rng.normal(size=(2, 3, 5, 4)), requires_grad=True)
    so = scaled_dot_product_attention(xs, xs, xs)
    so.sum().backward()
    assert xs.grad is not None and np.isfinite(xs.grad).all()
    with no_grad():
        ng_out = scaled_dot_product_attention(xs, xs, xs)
        assert not ng_out.requires_grad


def test_mha_positional_transformer_encoder_decoder_pytorch_parity_and_trajectory(tmp_path: Path) -> None:
    rng = np.random.default_rng(303)
    # 1. Positional encodings: odd d_model, forecast_relative [-L+1..0], learnable gradients, cyclic calendar
    pe_odd = SinusoidalPositionalEncoding(d_model=9, max_len=32, forecast_relative=True)
    x_odd = Tensor(np.zeros((2, 5, 9)), requires_grad=False)
    o_odd = pe_odd(x_odd)
    # Last timestep corresponds to relative position 0 -> sin(0)=0, cos(0)=1
    assert np.allclose(o_odd.numpy()[0, -1, 0::2], 0.0, atol=1e-14)
    assert np.allclose(o_odd.numpy()[0, -1, 1::2], 1.0, atol=1e-14)

    pe_learn = LearnedPositionalEncoding(d_model=8, max_len=16, forecast_relative=True, seed=12)
    x_l = Tensor(rng.normal(size=(2, 6, 8)), requires_grad=True)
    pe_learn(x_l).sum().backward()
    assert np.all(pe_learn.weight.grad[:10] == 0.0)
    assert np.allclose(pe_learn.weight.grad[10:], 2.0)

    cal = compute_cyclic_calendar_encoding(pd.date_range("2024-06-15T00:00:00Z", periods=24, freq="h", tz="UTC"))
    assert cal.shape == (24, 4) and np.allclose(cal[:, 0] ** 2 + cal[:, 1] ** 2, 1.0, atol=1e-6)

    # 2. TemporalTransformerNet Pre-Norm & Post-Norm + GRUAttentionNet + HybridTransformerMLPNet float64 PyTorch parity
    x_seq = rng.normal(size=(3, 7, 6))
    x_tab = rng.normal(size=(3, 5))
    for nf in (True, False):
        for pe_m in ("none", "sinusoidal", "learned"):
            for ag_m in ("last_mean", "attn_pool"):
                c_net = TemporalTransformerNet(
                    6, d_model=8, num_heads=2, num_layers=2, d_ff=16, positional_encoding=pe_m, aggregation=ag_m, norm_first=nf, dropout_p=0.0, seed=55
                )
                t_net = TorchTemporalTransformerNet(
                    6, d_model=8, num_heads=2, num_layers=2, d_ff=16, positional_encoding=pe_m, aggregation=ag_m, norm_first=nf, dropout_p=0.0
                )
                sync_custom_transformer_to_torch(c_net, t_net, dtype=torch.float64)
                c_net.eval()
                t_net.eval()

                xc = Tensor(x_seq, requires_grad=True)
                yc, attn_c = c_net(xc, return_attention=True)
                ((yc - 0.5) ** 2).mean().backward()

                xp = torch.tensor(x_seq, dtype=torch.float64, requires_grad=True)
                yp, attn_p = t_net(xp, return_attention=True)
                ((yp - 0.5) ** 2).mean().backward()

                assert np.max(np.abs(yc.numpy() - yp.detach().numpy())) < 1e-12
                assert np.max(np.abs(xc.grad - xp.grad.numpy())) < 1e-12
                assert np.max(np.abs(attn_c[0].numpy() - attn_p[0].detach().numpy())) < 1e-13

    # Multi-step AdamW optimization parity between TemporalTransformerNet & PyTorch
    c_tr = TemporalTransformerNet(6, d_model=8, num_heads=2, num_layers=1, d_ff=16, positional_encoding="learned", aggregation="attn_pool", dropout_p=0.0, seed=7)
    t_tr = TorchTemporalTransformerNet(6, d_model=8, num_heads=2, num_layers=1, d_ff=16, positional_encoding="learned", aggregation="attn_pool", dropout_p=0.0)
    sync_custom_transformer_to_torch(c_tr, t_tr, dtype=torch.float64)
    c_opt = AdamW(learning_rate=1e-3, weight_decay=1e-2)
    t_opt = torch.optim.AdamW(t_tr.parameters(), lr=1e-3, weight_decay=1e-2, eps=1e-8)
    for step_i in range(4):
        yb = np.full((3, 1), 0.25 * (step_i + 1), dtype=np.float64)
        c_tr.zero_grad()
        lc = ((c_tr(Tensor(x_seq)) - Tensor(yb)) ** 2).mean()
        lc.backward()
        optimizer_step(list(c_tr.parameters()), c_opt)

        t_opt.zero_grad()
        lt = ((t_tr(torch.tensor(x_seq, dtype=torch.float64)) - torch.tensor(yb, dtype=torch.float64)) ** 2).mean()
        lt.backward()
        t_opt.step()
        assert abs(float(lc.item()) - float(lt.item())) < 1e-11

    # GRUAttentionNet parity
    ga_c = GRUAttentionNet(6, hidden_size=6, aggregation="last_attn", dropout_p=0.0, seed=19)
    ga_p = TorchGRUAttentionNet(6, hidden_size=6, aggregation="last_attn", dropout_p=0.0)
    sync_custom_gru_attn_to_torch(ga_c, ga_p, dtype=torch.float64)
    xg_c = Tensor(x_seq, requires_grad=True)
    yg_c, wg_c = ga_c(xg_c, return_weights=True)
    yg_c.sum().backward()
    xg_p = torch.tensor(x_seq, dtype=torch.float64, requires_grad=True)
    yg_p, wg_p = ga_p(xg_p, return_weights=True)
    yg_p.sum().backward()
    assert np.max(np.abs(yg_c.numpy() - yg_p.detach().numpy())) < 1e-12
    assert np.max(np.abs(wg_c.numpy() - wg_p.detach().numpy())) < 1e-12
    assert np.max(np.abs(xg_c.grad - xg_p.grad.numpy())) < 1e-12

    # HybridTransformerMLPNet parity
    hy_c = HybridTransformerMLPNet(seq_input_size=6, tabular_features=5, d_model=8, num_heads=2, dropout_p=0.0, seed=21)
    hy_p = TorchHybridTransformerMLPNet(seq_input_size=6, tabular_features=5, d_model=8, num_heads=2, dropout_p=0.0)
    sync_custom_hybrid_transformer_to_torch(hy_c, hy_p, dtype=torch.float64)
    hy_c.eval()
    hy_p.eval()
    hxs_c, hxt_c = Tensor(x_seq, requires_grad=True), Tensor(x_tab, requires_grad=True)
    hy_oc = hy_c((hxs_c, hxt_c))
    hy_oc.sum().backward()
    hxs_p = torch.tensor(x_seq, dtype=torch.float64, requires_grad=True)
    hxt_p = torch.tensor(x_tab, dtype=torch.float64, requires_grad=True)
    hy_op = hy_p(hxs_p, hxt_p)
    hy_op.sum().backward()
    assert np.max(np.abs(hy_oc.numpy() - hy_op.detach().numpy())) < 1e-12
    assert np.max(np.abs(hxs_c.grad - hxs_p.grad.numpy())) < 1e-12
    assert np.max(np.abs(hxt_c.grad - hxt_p.grad.numpy())) < 1e-12

    # 3. TransformerDecoder causal + cross-attention verification & memory gradient propagation
    dec = TransformerDecoder(num_layers=1, d_model=8, num_heads=2, d_ff=16, dropout=0.0, norm_first=True, seed=31)
    enc = TransformerEncoder(num_layers=1, d_model=8, num_heads=2, d_ff=16, dropout=0.0, norm_first=True, seed=32)
    src_e = Tensor(rng.normal(size=(2, 7, 8)), requires_grad=True)
    tgt_d = Tensor(rng.normal(size=(2, 4, 8)), requires_grad=True)
    mem = enc(src_e)
    d_out, d_w = dec(tgt_d, mem, tgt_is_causal=True, return_weights=True)
    d_out.sum().backward()
    # Future upper triangular self-attention weights must be exact zero
    sa_w = d_w[0]["self_attn"].numpy()
    assert np.all(sa_w[:, :, np.triu(np.ones((4, 4), dtype=bool), k=1)] == 0.0)
    assert src_e.grad is not None and np.linalg.norm(src_e.grad) > 0.0

    # 4. Estimator training + checkpoint reload equivalence + Hybrid estimators
    x_tr = rng.normal(size=(48, 8, 4))
    y_tr = 1.5 * x_tr[:, 0, 0] - 0.8 * x_tr[:, -1, 1] + 0.1 * rng.normal(size=48)
    y_cl = (x_tr[:, 0, 0] > x_tr[:, -1, 0]).astype(np.int64)
    reg_est = TransformerRegressor(
        d_model=8, num_heads=2, num_layers=1, d_ff=16, head_hidden_dim=8, max_epochs=6, patience=None, batch_size=16, seed=42
    ).fit(x_tr, y_tr, X_dev=x_tr[:16], y_dev=y_tr[:16])
    cls_est = TransformerClassifier(
        d_model=8, num_heads=2, num_layers=1, d_ff=16, head_hidden_dim=8,
        optimizer=AdamW(learning_rate=1e-2), max_epochs=25, patience=None, batch_size=16, seed=42
    ).fit(x_tr, y_cl)
    assert np.mean(cls_est.predict(x_tr) == y_cl) >= 0.70

    ckpt_b = tmp_path / "tr_reg_ckpt"
    reg_est.save_checkpoint(ckpt_b)
    reg_rel, _ = TransformerRegressor.load_checkpoint(ckpt_b)
    assert np.max(np.abs(reg_est.predict(x_tr[:12]) - reg_rel.predict(x_tr[:12]))) == 0.0

    ga_reg = GRUAttentionRegressor(hidden_size=8, head_hidden_dim=8, max_epochs=3, patience=None, batch_size=16, seed=42).fit(x_tr, y_tr)
    ga_cls = GRUAttentionClassifier(hidden_size=8, head_hidden_dim=8, max_epochs=3, patience=None, batch_size=16, seed=42).fit(x_tr, y_cl)
    assert ga_reg.predict(x_tr[:5]).shape == (5,) and ga_cls.predict_proba(x_tr[:5]).shape == (5,)

    xt_tr = rng.normal(size=(48, 5))
    h_reg = HybridTransformerRegressor(d_model=8, num_heads=2, seq_embed_dim=8, max_epochs=3, patience=None, batch_size=16, seed=42).fit(x_tr, xt_tr, y_tr)
    h_cls = HybridTransformerClassifier(d_model=8, num_heads=2, seq_embed_dim=8, max_epochs=3, patience=None, batch_size=16, seed=42).fit(x_tr, xt_tr, y_cl)
    assert h_reg.predict(x_tr[:5], xt_tr[:5]).shape == (5,) and h_cls.predict_proba(x_tr[:5], xt_tr[:5]).shape == (5,)

    # 5. LearnedAttentionPooling standalone gradient & finite check
    pool = LearnedAttentionPooling(d_model=6, seed=9)
    xp_p = Tensor(rng.normal(size=(2, 5, 6)), requires_grad=True)
    po, pw = pool(xp_p, key_padding_mask=np.array([[True, True, True, False, False], [True, True, False, False, False]]), return_weights=True)
    assert np.all(pw.numpy()[0, 3:] == 0.0) and np.all(pw.numpy()[1, 2:] == 0.0)
    po.sum().backward()
    assert np.all(xp_p.grad[0, 3:] == 0.0)
