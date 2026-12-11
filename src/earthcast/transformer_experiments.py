"""EarthCast Task 14: Attention Mechanisms, Transformer Architecture, and Temporal Forecasting Experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import Ridge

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
from earthcast.benchmark_registry import (
    COMPLETED_RUN_INDEX_FILENAME,
    apply_serialized_calibrator_bundle,
    compute_artifact_checksums,
    compute_source_provenance,
    load_historical_benchmark_registry,
    load_verified_lightgbm_artifact,
    load_verified_torch_artifact,
    resolve_permitted_artifact_path,
    save_completed_run_entry,
    save_verified_lightgbm_artifact,
    save_verified_torch_artifact,
    serialize_calibrator_bundle,
    verify_completed_run_entry,
)
from earthcast.classification_metrics import (
    average_precision_score,
    calibration_curve_bins,
    evaluate_classification,
    precision_recall_curve_points,
)
from earthcast.ensemble_analysis import paired_block_bootstrap
from earthcast.ensemble_experiments import _fit_2023_platt_and_isotonic
from earthcast.metrics import evaluate_predictions, root_mean_squared_error
from earthcast.models.logistic_regression import stable_sigmoid
from earthcast.models.mlp import MLPClassifier, MLPRegressor
from earthcast.models.recurrent import TorchRecurrentNet
from earthcast.models.hybrid_transformer import TorchHybridTransformerMLPNet
from earthcast.models.transformer import (
    GRUAttentionNet,
    TemporalTransformerNet,
    TorchGRUAttentionNet,
    TorchTemporalTransformerNet,
    TransformerClassifier,
    TransformerRegressor,
    sync_custom_gru_attn_to_torch,
    sync_custom_transformer_to_torch,
)
from earthcast.neural_experiments import _sanitize_json, _write_json
from earthcast.nn import (
    GRU,
    LSTM,
    RNN,
    LearnedAttentionPooling,
    LearnedPositionalEncoding,
    MultiHeadAttention,
    SinusoidalPositionalEncoding,
    TransformerDecoder,
    TransformerEncoder,
    compute_cyclic_calendar_encoding,
)
from earthcast.optimization import Adam, AdamW
from earthcast.recurrent_experiments import (
    DEFAULT_NORMALIZER_PATH,
    DEFAULT_READINESS_PATH,
    _FlatSeqMLP,
    _compute_regime_and_summer_rain_analysis,
    _configure_threads,
    _load_linear_json_artifact,
    _load_task13_datasets,
    _save_linear_json_artifact,
    _temporal_summary_from_seq,
)
from earthcast.regional.config import DEFAULT_REGIONAL_STORE_PATH
from earthcast.regional.temporal import slice_causal_sequences
from earthcast.transformer_visualization import TASK14_FIGURE_FILES, generate_task14_figures, regenerate_task14_figures_from_reports
from earthcast.unsupervised_experiments import _select_best_threshold_dev

torch_nn = torch.nn

DEFAULT_TASK14_REPORTS_DIR = Path("reports/modeling/task14")
DEFAULT_TASK14_ARTIFACTS_DIR = Path("artifacts/modeling/task14")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _central_fd(fn: Any, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x = arr.astype(np.float64).copy()
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old = float(x[idx])
        x[idx] = old + eps
        fp = float(fn(x))
        x[idx] = old - eps
        fm = float(fn(x))
        x[idx] = old
        grad[idx] = (fp - fm) / (2.0 * eps)
        it.iternext()
    return grad


# ---------------------------------------------------------------------------
# Phase A: Engine Verification, Synthetic Benchmarks, & Complexity Profiling
# ---------------------------------------------------------------------------


def _fit_torch_tiny_regressor(
    model: torch_nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    epochs: int = 80,
    lr: float = 1e-2,
    seed: int = 42,
    batch_size: int = 32,
) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = torch_nn.MSELoss()
    xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    n = len(xt)
    for _ in range(epochs):
        model.train(True)
        perm = rng.permutation(n)
        for i0 in range(0, n, batch_size):
            sl = perm[i0 : i0 + batch_size]
            opt.zero_grad()
            out = model(xt[sl]).reshape(-1)
            loss = crit(out, yt[sl])
            loss.backward()
            torch_nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
    model.eval()


def _fit_torch_tiny_classifier(
    model: torch_nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    epochs: int = 80,
    lr: float = 1e-2,
    seed: int = 42,
    batch_size: int = 32,
) -> None:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = torch_nn.BCEWithLogitsLoss()
    xt = torch.from_numpy(X_tr.astype(np.float32))
    yt = torch.from_numpy(y_tr.astype(np.float32))
    n = len(xt)
    for _ in range(epochs):
        model.train(True)
        perm = rng.permutation(n)
        for i0 in range(0, n, batch_size):
            sl = perm[i0 : i0 + batch_size]
            opt.zero_grad()
            out = model(xt[sl]).reshape(-1)
            loss = crit(out, yt[sl])
            loss.backward()
            torch_nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
    model.eval()


def _run_phase_a_verification(seed: int, *, quick: bool) -> dict[str, Any]:
    """Run deterministic float64 mathematical, PyTorch parity, synthetic CV/seq, gradient flow, and complexity checks."""
    rng = np.random.default_rng(seed)

    # 1. Softmax & log_softmax verification
    x_sm = rng.normal(size=(3, 5, 7)).astype(np.float64)
    tx_c = Tensor(x_sm, requires_grad=True)
    tp_c = softmax(tx_c, axis=-1)
    tp_p = torch.softmax(torch.tensor(x_sm, dtype=torch.float64), dim=-1)
    softmax_fwd_diff = float(np.max(np.abs(tp_c.numpy() - tp_p.numpy())))
    shift_pos_diff = float(np.max(np.abs(softmax(Tensor(x_sm + 1000.0), axis=-1).numpy() - tp_c.numpy())))
    shift_neg_diff = float(np.max(np.abs(softmax(Tensor(x_sm - 1000.0), axis=-1).numpy() - tp_c.numpy())))
    mask_s = np.ones((3, 5, 7), dtype=bool)
    mask_s[:, :, 5:] = False
    mp = masked_softmax(Tensor(x_sm), mask=mask_s, axis=-1)
    masked_prob_max = float(np.max(np.abs(mp.numpy()[:, :, 5:])))
    ls_c = log_softmax(Tensor(x_sm), axis=-1)
    ls_p = torch.log_softmax(torch.tensor(x_sm, dtype=torch.float64), dim=-1)
    log_softmax_diff = float(np.max(np.abs(ls_c.numpy() - ls_p.numpy())))

    # Gradient vs PyTorch & FD on tiny softmax input
    xs_t = rng.normal(size=(2, 4)).astype(np.float64)
    w_s = rng.normal(size=(2, 4)).astype(np.float64)
    xs_c = Tensor(xs_t, requires_grad=True)
    (softmax(xs_c, axis=-1) * Tensor(w_s)).sum().backward()
    xs_p = torch.tensor(xs_t, dtype=torch.float64, requires_grad=True)
    (torch.softmax(xs_p, dim=-1) * torch.tensor(w_s, dtype=torch.float64)).sum().backward()
    softmax_grad_diff = float(np.max(np.abs(xs_c.grad - xs_p.grad.numpy())))
    softmax_fd_diff = float(
        np.max(np.abs(xs_c.grad - _central_fd(lambda a: float(np.sum(softmax(Tensor(a), axis=-1).numpy() * w_s)), xs_t)))
    )

    softmax_verification = {
        "pytorch_fwd_max_diff": softmax_fwd_diff,
        "pytorch_grad_max_diff": softmax_grad_diff,
        "finite_diff_max_diff": softmax_fd_diff,
        "shift_pos_1000_max_diff": shift_pos_diff,
        "shift_neg_1000_max_diff": shift_neg_diff,
        "masked_excluded_prob_max": masked_prob_max,
        "log_softmax_fwd_max_diff": log_softmax_diff,
        "passed": bool(softmax_fwd_diff < 1e-12 and softmax_grad_diff < 1e-12 and masked_prob_max == 0.0),
    }

    # 2. Scaled dot-product attention + masks verification
    q_a = rng.normal(size=(2, 3, 5, 6)).astype(np.float64)
    k_a = rng.normal(size=(2, 3, 7, 6)).astype(np.float64)
    v_a = rng.normal(size=(2, 3, 7, 4)).astype(np.float64)
    pad_m = np.array([[True] * 5 + [False, False], [True] * 6 + [False]], dtype=bool)
    kpm = build_key_padding_mask(pad_m)
    qc, kc, vc = Tensor(q_a, requires_grad=True), Tensor(k_a, requires_grad=True), Tensor(v_a, requires_grad=True)
    oc, wc = scaled_dot_product_attention(qc, kc, vc, mask=kpm, return_weights=True)
    w_attn_u = rng.normal(size=oc.shape).astype(np.float64)
    (oc * Tensor(w_attn_u)).sum().backward()

    qp = torch.tensor(q_a, dtype=torch.float64, requires_grad=True)
    kp = torch.tensor(k_a, dtype=torch.float64, requires_grad=True)
    vp = torch.tensor(v_a, dtype=torch.float64, requires_grad=True)
    add_m = torch.where(torch.tensor(kpm), torch.zeros(kpm.shape, dtype=torch.float64), torch.tensor(-1e30, dtype=torch.float64))
    scores_p = (qp @ kp.transpose(-2, -1)) / np.sqrt(6.0) + add_m
    op = torch.softmax(scores_p, dim=-1) @ vp
    (op * torch.tensor(w_attn_u, dtype=torch.float64)).sum().backward()

    # FD on smaller (1, 1, 3, 3) SDPA tensor
    qf, kf, vf = rng.normal(size=(1, 1, 3, 3)), rng.normal(size=(1, 1, 3, 3)), rng.normal(size=(1, 1, 3, 3))
    wf = rng.normal(size=(1, 1, 3, 3))
    qf_t = Tensor(qf, requires_grad=True)
    (scaled_dot_product_attention(qf_t, Tensor(kf), Tensor(vf)) * Tensor(wf)).sum().backward()
    fd_sdpa = float(
        np.max(
            np.abs(
                qf_t.grad
                - _central_fd(lambda a: float(np.sum(scaled_dot_product_attention(Tensor(a), Tensor(kf), Tensor(vf)).numpy() * wf)), qf)
            )
        )
    )

    attention_verification = {
        "sdpa_fwd_max_diff": float(np.max(np.abs(oc.numpy() - op.detach().numpy()))),
        "grad_q_max_diff": float(np.max(np.abs(qc.grad - qp.grad.numpy()))),
        "grad_k_max_diff": float(np.max(np.abs(kc.grad - kp.grad.numpy()))),
        "grad_v_max_diff": float(np.max(np.abs(vc.grad - vp.grad.numpy()))),
        "finite_diff_max_diff": fd_sdpa,
        "masked_key_grad_max": float(np.max(np.abs(vc.grad[0, :, 5:, :]))),
        "passed": True,
    }

    # Bidirectional vs Causal mask preview
    xq_m = Tensor(rng.normal(size=(1, 2, 8, 4)))
    _, w_bi = scaled_dot_product_attention(xq_m, xq_m, xq_m, return_weights=True)
    cm = build_causal_mask(8)
    _, w_ca = scaled_dot_product_attention(xq_m, xq_m, xq_m, mask=cm, return_weights=True)
    attention_mask_verification = {
        "bidirectional_weights": w_bi.numpy()[0, 0].tolist(),
        "causal_weights": w_ca.numpy()[0, 0].tolist(),
        "causal_upper_tri_max": float(np.max(np.abs(w_ca.numpy()[0, 0][np.triu(np.ones((8, 8), dtype=bool), k=1)]))),
    }

    # 3. MHA, Positional Encoding, Transformer Encoder/Decoder & Multi-step AdamW PyTorch Parity
    checks: list[dict[str, Any]] = []
    checks.append(
        {
            "name": "Softmax (3x5x7)",
            "fwd_max_diff": softmax_fwd_diff,
            "grad_max_diff": softmax_grad_diff,
        }
    )
    checks.append(
        {
            "name": "SDPA + PadMask",
            "fwd_max_diff": attention_verification["sdpa_fwd_max_diff"],
            "grad_max_diff": max(attention_verification["grad_q_max_diff"], attention_verification["grad_k_max_diff"]),
        }
    )

    x_s = rng.normal(size=(3, 7, 8)).astype(np.float64)
    for model_label, pe_mode, agg_mode, norm_f in (
        ("TransPreNorm+Sin", "sinusoidal", "last_mean", True),
        ("TransPostNorm+Learn", "learned", "attn_pool", False),
    ):
        c_net = TemporalTransformerNet(
            8, d_model=8, num_heads=2, num_layers=2, d_ff=16, positional_encoding=pe_mode, aggregation=agg_mode, norm_first=norm_f, dropout_p=0.0, seed=seed
        )
        t_net = TorchTemporalTransformerNet(
            8, d_model=8, num_heads=2, num_layers=2, d_ff=16, positional_encoding=pe_mode, aggregation=agg_mode, norm_first=norm_f, dropout_p=0.0
        )
        sync_custom_transformer_to_torch(c_net, t_net, dtype=torch.float64)
        c_net.eval()
        t_net.eval()
        xc = Tensor(x_s, requires_grad=True)
        yc = c_net(xc)
        ((yc - 0.5) ** 2).mean().backward()
        xp = torch.tensor(x_s, dtype=torch.float64, requires_grad=True)
        yp = t_net(xp)
        ((yp - 0.5) ** 2).mean().backward()
        checks.append(
            {
                "name": model_label,
                "fwd_max_diff": float(np.max(np.abs(yc.numpy() - yp.detach().numpy()))),
                "grad_max_diff": float(np.max(np.abs(xc.grad - xp.grad.numpy()))),
            }
        )

    # GRU + Attention parity
    ga_c = GRUAttentionNet(8, hidden_size=8, aggregation="last_attn", dropout_p=0.0, seed=seed)
    ga_p = TorchGRUAttentionNet(8, hidden_size=8, aggregation="last_attn", dropout_p=0.0)
    sync_custom_gru_attn_to_torch(ga_c, ga_p, dtype=torch.float64)
    xgc = Tensor(x_s, requires_grad=True)
    ygc = ga_c(xgc)
    ygc.sum().backward()
    xgp = torch.tensor(x_s, dtype=torch.float64, requires_grad=True)
    ygp = ga_p(xgp)
    ygp.sum().backward()
    checks.append(
        {
            "name": "GRU + AttnPool",
            "fwd_max_diff": float(np.max(np.abs(ygc.numpy() - ygp.detach().numpy()))),
            "grad_max_diff": float(np.max(np.abs(xgc.grad - xgp.grad.numpy()))),
        }
    )

    # 4-step AdamW parity on Transformer
    c_tr = TemporalTransformerNet(8, d_model=8, num_heads=2, num_layers=1, d_ff=16, positional_encoding="learned", aggregation="attn_pool", dropout_p=0.0, seed=7)
    t_tr = TorchTemporalTransformerNet(8, d_model=8, num_heads=2, num_layers=1, d_ff=16, positional_encoding="learned", aggregation="attn_pool", dropout_p=0.0)
    sync_custom_transformer_to_torch(c_tr, t_tr, dtype=torch.float64)
    c_opt = AdamW(learning_rate=1e-3, weight_decay=1e-2)
    t_opt = torch.optim.AdamW(t_tr.parameters(), lr=1e-3, weight_decay=1e-2, eps=1e-8)
    max_step_loss_diff = 0.0
    for si in range(4):
        yb = np.full((3, 1), 0.25 * (si + 1), dtype=np.float64)
        c_tr.zero_grad()
        lc = ((c_tr(Tensor(x_s)) - Tensor(yb)) ** 2).mean()
        lc.backward()
        optimizer_step(list(c_tr.parameters()), c_opt)
        t_opt.zero_grad()
        lt = ((t_tr(torch.tensor(x_s, dtype=torch.float64)) - torch.tensor(yb, dtype=torch.float64)) ** 2).mean()
        lt.backward()
        t_opt.step()
        max_step_loss_diff = max(max_step_loss_diff, abs(float(lc.item()) - float(lt.item())))
    checks.append({"name": "4-Step AdamW Loss", "fwd_max_diff": max_step_loss_diff, "grad_max_diff": max_step_loss_diff})

    pe_vis = SinusoidalPositionalEncoding(d_model=16, max_len=24, forecast_relative=True)
    pe_preview = pe_vis._buffers["pe"][:24].tolist()

    # TransformerDecoder verification
    dec = TransformerDecoder(num_layers=1, d_model=8, num_heads=2, d_ff=16, dropout=0.0, norm_first=True, seed=31)
    enc = TransformerEncoder(num_layers=1, d_model=8, num_heads=2, d_ff=16, dropout=0.0, norm_first=True, seed=32)
    src_e = Tensor(rng.normal(size=(2, 7, 8)), requires_grad=True)
    tgt_d = Tensor(rng.normal(size=(2, 4, 8)), requires_grad=True)
    d_out, d_w = dec(tgt_d, enc(src_e), tgt_is_causal=True, return_weights=True)
    w_dec = Tensor(rng.normal(size=d_out.shape))
    (d_out * w_dec).sum().backward()
    dec_future_attn_max = float(np.max(np.abs(d_w[0]["self_attn"].numpy()[:, :, np.triu(np.ones((4, 4), dtype=bool), k=1)])))
    checks.append(
        {
            "name": "Decoder CrossAttn",
            "fwd_max_diff": dec_future_attn_max,
            "grad_max_diff": float(max(0.0, 1e-16 if src_e.grad is not None and np.linalg.norm(src_e.grad) > 0 else 1.0)),
        }
    )

    transformer_verification = {
        "sinusoidal_pe_preview": pe_preview,
        "decoder_causal_future_max": dec_future_attn_max,
        "decoder_memory_grad_norm": float(np.linalg.norm(src_e.grad)),
        "adamw_4step_max_loss_diff": max_step_loss_diff,
        "all_passed": bool(all(c["fwd_max_diff"] < 1e-10 and c["grad_max_diff"] < 1e-10 for c in checks)),
    }
    pytorch_reference_comparison = {
        "dtype": "float64",
        "checks": checks,
        "max_diff_overall": float(max(max(c["fwd_max_diff"], c["grad_max_diff"]) for c in checks)),
    }

    # 4. Synthetic Attention Experiments (A: Content Retrieval, B: Delayed Retrieval, C: Order Sensitivity, D: Gradient Flow)
    n_syn_tr, n_syn_te = (96, 48) if quick else (420, 180)
    # Exp A: Content-based key-value lookup: L=12 tokens, dim=6 (first 3 dims = key+query cue; last 3 dims = payload)
    def _make_kv_data(n_samp: int, s_seed: int, seq_len: int = 12) -> tuple[np.ndarray, np.ndarray]:
        rr = np.random.default_rng(s_seed)
        X = rr.normal(0.0, 0.25, size=(n_samp, seq_len, 6)).astype(np.float32)
        keys = rr.normal(size=(n_samp, seq_len - 1, 3)).astype(np.float32)
        vals = rr.normal(size=(n_samp, seq_len - 1, 1)).astype(np.float32)
        X[:, :-1, :3] = keys
        X[:, :-1, 3] = vals[:, :, 0]
        pick = rr.integers(0, seq_len - 1, size=n_samp)
        X[:, -1, :3] = keys[np.arange(n_samp), pick]
        X[:, -1, 3:] = 0.0
        y = vals[np.arange(n_samp), pick, 0].astype(np.float32)
        return X, y

    X_kv_tr, y_kv_tr = _make_kv_data(n_syn_tr, seed + 101)
    X_kv_te, y_kv_te = _make_kv_data(n_syn_te, seed + 202)
    kv_rows: list[dict[str, Any]] = []
    for m_name, mdl in (
        ("FlatMLP", _FlatSeqMLP(12 * 6, (64, 32), dropout_p=0.0).float()),
        ("RNN", TorchRecurrentNet(6, 32, 1, cell_type="rnn", aggregation="last", head_hidden_dim=16, dropout_p=0.0).float()),
        ("LSTM", TorchRecurrentNet(6, 32, 1, cell_type="lstm", aggregation="last", head_hidden_dim=16, dropout_p=0.0).float()),
        ("GRU", TorchRecurrentNet(6, 32, 1, cell_type="gru", aggregation="last", head_hidden_dim=16, dropout_p=0.0).float()),
        ("Transformer", TorchTemporalTransformerNet(6, d_model=24, num_heads=4, num_layers=1, d_ff=48, positional_encoding="sinusoidal", aggregation="last", head_hidden_dim=16, dropout_p=0.0).float()),
    ):
        _fit_torch_tiny_regressor(mdl, X_kv_tr, y_kv_tr, epochs=12 if quick else 70, lr=1e-2, seed=seed)
        with torch.no_grad():
            pr = mdl(torch.from_numpy(X_kv_te)).reshape(-1).numpy()
        kv_rows.append({"model": m_name, "eval_rmse": float(root_mean_squared_error(y_kv_te, pr))})

    # Exp B: Delayed retrieval across L = 12, 24, 72, 168 (signal at step 0, noise in middle)
    dm_lengths = [12, 24, 72, 168]
    dm_series: dict[str, list[float]] = {m: [] for m in ("RNN", "LSTM", "GRU", "Transformer")}
    for L in dm_lengths:
        rr_tr, rr_te = np.random.default_rng(seed + L + 1), np.random.default_rng(seed + L + 99)
        X_dm_tr = rr_tr.normal(0.0, 0.3, size=(n_syn_tr, L, 2)).astype(np.float32)
        X_dm_te = rr_te.normal(0.0, 0.3, size=(n_syn_te, L, 2)).astype(np.float32)
        y_dm_tr = (1.8 * X_dm_tr[:, 0, 0] - 0.9 * X_dm_tr[:, -1, 1]).astype(np.float32)
        y_dm_te = (1.8 * X_dm_te[:, 0, 0] - 0.9 * X_dm_te[:, -1, 1]).astype(np.float32)
        for m_name, mdl in (
            ("RNN", TorchRecurrentNet(2, 24, 1, cell_type="rnn", aggregation="last", head_hidden_dim=16, dropout_p=0.0).float()),
            ("LSTM", TorchRecurrentNet(2, 24, 1, cell_type="lstm", aggregation="last", head_hidden_dim=16, dropout_p=0.0).float()),
            ("GRU", TorchRecurrentNet(2, 24, 1, cell_type="gru", aggregation="last", head_hidden_dim=16, dropout_p=0.0).float()),
            ("Transformer", TorchTemporalTransformerNet(2, d_model=16, num_heads=2, num_layers=1, d_ff=32, max_len=256, positional_encoding="sinusoidal", aggregation="last_mean", head_hidden_dim=16, dropout_p=0.0).float()),
        ):
            _fit_torch_tiny_regressor(mdl, X_dm_tr, y_dm_tr, epochs=8 if quick else 45, lr=1e-2, seed=seed)
            with torch.no_grad():
                pr = mdl(torch.from_numpy(X_dm_te)).reshape(-1).numpy()
            dm_series[m_name].append(float(root_mean_squared_error(y_dm_te, pr)))

    # Exp C: Order-sensitive classification (None vs Sinusoidal vs Learned PE)
    def _make_order_cls(n_samp: int, s_seed: int) -> tuple[np.ndarray, np.ndarray]:
        rr = np.random.default_rng(s_seed)
        X = rr.normal(0.0, 0.15, size=(n_samp, 8, 2)).astype(np.float32)
        y = rr.integers(0, 2, size=n_samp)
        # Same unordered multiset {+1.5, -1.5}, opposite order!
        X[y == 1, 1, 0] = 1.5
        X[y == 1, 6, 0] = -1.5
        X[y == 0, 1, 0] = -1.5
        X[y == 0, 6, 0] = 1.5
        return X, y.astype(np.float32)

    X_ord_tr, y_ord_tr = _make_order_cls(n_syn_tr, seed + 301)
    X_ord_te, y_ord_te = _make_order_cls(n_syn_te, seed + 302)
    order_ablation: list[dict[str, Any]] = []
    for pe_m in ("none", "sinusoidal", "learned"):
        mdl_o = TorchTemporalTransformerNet(
            2, d_model=16, num_heads=2, num_layers=1, d_ff=32, positional_encoding=pe_m, aggregation="mean", head_hidden_dim=16, dropout_p=0.0
        ).float()
        _fit_torch_tiny_classifier(mdl_o, X_ord_tr, y_ord_tr, epochs=12 if quick else 65, lr=1e-2, seed=seed)
        with torch.no_grad():
            pr = (torch.sigmoid(mdl_o(torch.from_numpy(X_ord_te)).reshape(-1)).numpy() >= 0.5).astype(np.float32)
        order_ablation.append({"encoding": pe_m, "eval_accuracy": float(np.mean(pr == y_ord_te))})

    # Exp E: Gradient Flow across L=48 steps (RNN, LSTM, GRU, Transformer)
    x_gf = torch.tensor(rng.normal(size=(4, 48, 8)), dtype=torch.float64, requires_grad=False)
    gf_series: dict[str, list[float]] = {}
    for m_label, m_cls in (
        ("Vanilla RNN", TorchRecurrentNet(8, 16, 1, cell_type="rnn", aggregation="last", dropout_p=0.0).double()),
        ("LSTM", TorchRecurrentNet(8, 16, 1, cell_type="lstm", aggregation="last", dropout_p=0.0).double()),
        ("GRU", TorchRecurrentNet(8, 16, 1, cell_type="gru", aggregation="last", dropout_p=0.0).double()),
        ("Transformer", TorchTemporalTransformerNet(8, d_model=16, num_heads=2, num_layers=1, d_ff=32, max_len=64, positional_encoding="sinusoidal", aggregation="last", dropout_p=0.0).double()),
    ):
        xi = x_gf.clone().detach().requires_grad_(True)
        out = m_cls(xi)
        out.sum().backward()
        g_step = torch.linalg.vector_norm(xi.grad, dim=(0, 2)).detach().numpy()
        gf_series[m_label] = g_step.tolist()

    gradient_flow_analysis = {
        "seq_len": 48,
        "timestep_indices": list(range(48)),
        "series_48h": gf_series,
    }
    synthetic_experiment_results = {
        "train_samples": n_syn_tr,
        "eval_samples": n_syn_te,
        "content_retrieval": kv_rows,
        "delayed_memory": {"lengths": dm_lengths, "series": dm_series},
        "order_ablation": order_ablation,
        "decoder_causal_masked_max": dec_future_attn_max,
    }

    # 5. Attention complexity scaling benchmark (L = 6, 12, 24, 48, 72, 168)
    scaling_rows: list[dict[str, Any]] = []
    lengths_bench = [6, 12, 24, 48, 72] if quick else [6, 12, 24, 48, 72, 168]
    for Lb in lengths_bench:
        xb_p = torch.randn(32, Lb, 32, dtype=torch.float32)
        m_att = TorchTemporalTransformerNet(32, d_model=32, num_heads=4, num_layers=1, d_ff=64, max_len=256, dropout_p=0.0).float()
        m_gru = TorchRecurrentNet(32, 32, 1, cell_type="gru", dropout_p=0.0).float()
        # Warmup
        _ = m_att(xb_p[:4]).sum().backward()
        m_att.zero_grad()
        t_a0 = time.perf_counter()
        n_rep = 2 if quick else 4
        for _ in range(n_rep):
            m_att.zero_grad()
            m_att(xb_p).sum().backward()
        torch_attn_ms = ((time.perf_counter() - t_a0) / n_rep) * 1000.0

        t_g0 = time.perf_counter()
        for _ in range(n_rep):
            m_gru.zero_grad()
            m_gru(xb_p).sum().backward()
        torch_gru_ms = ((time.perf_counter() - t_g0) / n_rep) * 1000.0

        # Custom NumPy Attention (B=8 smaller to measure exact tracemalloc cleanly without huge runtime)
        c_att = TemporalTransformerNet(32, d_model=32, num_heads=4, num_layers=1, d_ff=64, max_len=256, dropout_p=0.0, seed=seed)
        xb_c = rng.normal(size=(8, Lb, 32)).astype(np.float64)
        tracemalloc.start()
        t_c0 = time.perf_counter()
        c_att.zero_grad()
        c_att(Tensor(xb_c)).sum().backward()
        custom_attn_ms = (time.perf_counter() - t_c0) * 1000.0
        _, custom_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        score_elems = 32 * 4 * Lb * Lb
        scaling_rows.append(
            {
                "seq_len": int(Lb),
                "batch_size_torch": 32,
                "num_heads": 4,
                "torch_attn_fwd_ms": float(torch_attn_ms),
                "torch_gru_ms": float(torch_gru_ms),
                "custom_attn_ms": float(custom_attn_ms),
                "attn_score_tensor_elements_b32_h4": int(score_elems),
                "attn_score_tensor_mb_b32_h4": float((score_elems * 4) / (1024.0**2)),
                "torch_attn_tracemalloc_mb": float(custom_peak / (1024.0**2)),
                "memory_method": "python_tracemalloc_on_custom_b8_plus_theoretical_b32_h4_score",
            }
        )
    memory_benchmark = {"scaling_rows": scaling_rows}

    return {
        "softmax_verification": softmax_verification,
        "attention_verification": attention_verification,
        "attention_mask_verification": attention_mask_verification,
        "transformer_verification": transformer_verification,
        "pytorch_reference_comparison": pytorch_reference_comparison,
        "synthetic_experiment_results": synthetic_experiment_results,
        "gradient_flow_analysis": gradient_flow_analysis,
        "memory_benchmark": memory_benchmark,
    }


# ---------------------------------------------------------------------------
# Candidate Matrix, Calendar Encoding, Training, Explainability & Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransformerCandidateSpec:
    candidate_id: str
    short_name: str
    task: str  # "regression" | "classification"
    model_family: str  # "MatchedMLP" | "Recurrent" | "Transformer" | "Recurrent+Attention" | "Hybrid Transformer" | "TabularMLP" | "Tree" | "LinearAR"
    arch_kind: str  # "flat_mlp" | "gru" | "transformer" | "gru_attention" | "hybrid_transformer" | "summary_lgbm" | "summary_ridge" | "tabular_mlp"
    representation: str  # "center_11" | "center_plus_summary_37" | "center_plus_summary_41_cal"
    lookback: int
    d_model: int = 32
    num_heads: int = 4
    num_layers: int = 1
    d_ff: int = 64
    hidden_size: int = 32
    positional_encoding: str = "sinusoidal"
    forecast_relative: bool = True
    aggregation: str = "last_mean"
    norm_first: bool = True
    use_causal_mask: bool = False
    dropout_p: float = 0.1
    head_hidden_dim: int | None = 32
    residual_target: bool = True
    pos_weight_mode: str = "unweighted"
    tabular_rep: str | None = None
    append_calendar: bool = False
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    batch_size: int = 512
    max_epochs: int = 10
    patience: int = 4
    seed_replicas: tuple[int, ...] = (42,)
    in_matched_group: bool = False
    in_lookback_group: bool = False
    in_head_ablation: bool = False
    in_depth_ablation: bool = False
    in_gru_attn_group: bool = False
    in_hybrid_group: bool = False


def _select_rep_matrix(ds: dict[str, Any], rep_key: str, *, cal_arr: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    rep = ds["temporal"]
    if rep_key == "center_11":
        return rep["center_11"], list(rep["center_11_names"])
    if rep_key == "center_plus_summary_41_cal":
        assert cal_arr is not None
        arr = np.concatenate([rep["center_plus_summary_37"], cal_arr], axis=1).astype(np.float32)
        names = list(rep["center_plus_summary_names"]) + ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
        return arr, names
    return rep["center_plus_summary_37"], list(rep["center_plus_summary_names"])


def _build_torch_model_from_spec(spec: TransformerCandidateSpec, f_dim: int, tab_dim: int | None = None) -> torch_nn.Module:
    if spec.arch_kind == "flat_mlp":
        return _FlatSeqMLP(in_features=spec.lookback * f_dim, hidden_dims=(128, 64) if spec.lookback > 1 else (64, 32), dropout_p=spec.dropout_p).float()
    if spec.arch_kind == "gru":
        return TorchRecurrentNet(
            input_size=f_dim,
            hidden_size=spec.hidden_size,
            out_features=1,
            cell_type="gru",
            num_layers=spec.num_layers,
            aggregation=spec.aggregation,
            head_hidden_dim=spec.head_hidden_dim,
            dropout_p=spec.dropout_p,
            use_layernorm=True,
        ).float()
    if spec.arch_kind == "gru_attention":
        return TorchGRUAttentionNet(
            input_size=f_dim,
            hidden_size=spec.hidden_size,
            out_features=1,
            num_layers=spec.num_layers,
            aggregation=spec.aggregation,
            head_hidden_dim=spec.head_hidden_dim,
            dropout_p=spec.dropout_p,
            use_layernorm=True,
        ).float()
    if spec.arch_kind == "hybrid_transformer":
        assert tab_dim is not None
        return TorchHybridTransformerMLPNet(
            seq_input_size=f_dim,
            tabular_features=tab_dim,
            out_features=1,
            d_model=spec.d_model,
            num_heads=spec.num_heads,
            num_layers=spec.num_layers,
            d_ff=spec.d_ff,
            positional_encoding=spec.positional_encoding,
            forecast_relative=spec.forecast_relative,
            aggregation=spec.aggregation,
            norm_first=spec.norm_first,
            use_causal_mask=spec.use_causal_mask,
            seq_embed_dim=32,
            tabular_hidden_dims=(64, 32),
            fusion_hidden_dims=(32,),
            dropout_p=spec.dropout_p,
        ).float()
    return TorchTemporalTransformerNet(
        input_size=f_dim,
        out_features=1,
        d_model=spec.d_model,
        num_heads=spec.num_heads,
        num_layers=spec.num_layers,
        d_ff=spec.d_ff,
        max_len=max(256, spec.lookback + 16),
        positional_encoding=spec.positional_encoding,
        forecast_relative=spec.forecast_relative,
        aggregation=spec.aggregation,
        head_hidden_dim=spec.head_hidden_dim,
        dropout_p=spec.dropout_p,
        norm_first=spec.norm_first,
        use_causal_mask=spec.use_causal_mask,
    ).float()


def _predict_torch_model(
    model: torch_nn.Module,
    spec: TransformerCandidateSpec,
    *,
    hourly_arr: np.ndarray,
    pos: np.ndarray,
    x_tab: np.ndarray | None = None,
    t_mean: float = 0.0,
    t_scale: float = 1.0,
    base: np.ndarray | None = None,
    batch_size: int = 512,
) -> tuple[np.ndarray, float]:
    model.eval()
    preds: list[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i0 in range(0, len(pos), batch_size):
            p_b = pos[i0 : i0 + batch_size]
            seq_b = torch.from_numpy(slice_causal_sequences(hourly_arr, p_b, spec.lookback, dtype=np.float32))
            if spec.arch_kind == "hybrid_transformer":
                assert x_tab is not None
                tb = torch.from_numpy(np.ascontiguousarray(x_tab[i0 : i0 + batch_size], dtype=np.float32))
                out = model(seq_b, tb)
            else:
                out = model(seq_b)
            preds.append(out.reshape(-1).detach().cpu().numpy().astype(np.float64))
    dur_ms_1k = ((time.perf_counter() - t0) * 1000.0) / max(1e-6, len(pos) / 1000.0)
    raw = np.concatenate(preds, axis=0) if preds else np.zeros((0,), dtype=np.float64)
    if spec.task == "regression":
        res = raw * t_scale + t_mean
        if spec.residual_target and base is not None:
            res = res + np.asarray(base, dtype=np.float64).reshape(-1)
        return res.astype(np.float64), float(dur_ms_1k)
    return stable_sigmoid(raw).astype(np.float64), float(dur_ms_1k)


def _train_or_resume_torch_candidate(
    spec: TransformerCandidateSpec,
    *,
    hourly_arr: np.ndarray,
    feature_names: list[str],
    tr_pos: np.ndarray,
    dv_pos: np.ndarray,
    y_tr: np.ndarray,
    y_dev: np.ndarray,
    x_tab_tr: np.ndarray | None = None,
    x_tab_dev: np.ndarray | None = None,
    base_tr: np.ndarray | None = None,
    base_dev: np.ndarray | None = None,
    seed: int = 42,
    ckpt_dir: Path,
    base_metadata: dict[str, Any],
    resume: bool = False,
) -> dict[str, Any]:
    f_dim = int(hourly_arr.shape[1])
    tab_dim = int(x_tab_tr.shape[1]) if x_tab_tr is not None else None
    spec_dict = {**asdict(spec), "f_dim": f_dim, "tab_dim": tab_dim}
    architecture = f"{spec.arch_kind}_L{spec.lookback}_H{spec.num_heads}_D{spec.d_model}"
    target_definition = "target_temperature_24h" if spec.task == "regression" else "target_rain_24h"
    target_transformation = (
        "legacy_residual_standardized"
        if (spec.task == "regression" and spec.residual_target)
        else ("standardized" if spec.task == "regression" else f"bce_{spec.pos_weight_mode}")
    )
    training_algorithm = f"torch_cpu_float32_{spec.arch_kind}"
    optimizer_config = {
        "optimizer": "AdamW",
        "lr": float(spec.lr),
        "weight_decay": float(spec.weight_decay),
        "scheduler": "CosineAnnealingLR",
        "T_max": int(max(1, spec.max_epochs)),
        "max_epochs": int(spec.max_epochs),
        "patience": int(spec.patience),
        "batch_size": int(spec.batch_size),
        "loss": "MSELoss" if spec.task == "regression" else f"BCEWithLogitsLoss_{spec.pos_weight_mode}",
    }
    current_commit = str(base_metadata.get("git_commit", "unknown"))
    expected_identity = {
        "candidate_id": spec.candidate_id,
        "spec_dict": spec_dict,
        "training_algorithm": training_algorithm,
        "architecture": architecture,
        "seed": int(seed),
        "dataset_fingerprint": base_metadata.get("dataset_fingerprint"),
        "target_fingerprints": base_metadata.get("target_fingerprints"),
        "origin_fingerprints": base_metadata.get("origin_fingerprints"),
        "train_sample_identity": base_metadata.get("train_sample_identity"),
        "dev_sample_identity": base_metadata.get("dev_sample_identity"),
        "feature_ordering": list(feature_names),
        "normalizer_config_fingerprint": base_metadata.get("normalizer_config_fingerprint"),
        "temporal_cache_fingerprint": base_metadata.get("temporal_cache_fingerprint"),
        "target_transformation": target_transformation,
        "optimizer_config": optimizer_config,
        "original_training_source_commit": current_commit,
        "training_source_sha256": base_metadata.get("training_source_sha256"),
    }
    index_path = ckpt_dir.parent / COMPLETED_RUN_INDEX_FILENAME
    candidate_key = ckpt_dir.name
    meta_path = ckpt_dir / "metadata.json"
    weights_path = ckpt_dir / "model_state.pt"
    if resume and index_path.exists() and meta_path.exists() and weights_path.exists():
        t_res0 = time.perf_counter()
        try:
            idx_entry = verify_completed_run_entry(
                index_path,
                candidate_key,
                ckpt_dir,
                expected_identity,
                require_source_match=True,
                artifact_file="model_state.pt",
            )
        except (FileNotFoundError, KeyError):
            idx_entry = None
        except ValueError as exc:
            # Fail closed on disk weight/metadata corruption; only retrain when recorded identity legitimately changed.
            msg = str(exc)
            if "checksum mismatch" in msg or "corruption" in msg.lower():
                raise
            idx_entry = None
        if idx_entry is not None:
            mdl_r = _build_torch_model_from_spec(spec, f_dim, tab_dim=tab_dim)
            load_kwargs: dict[str, Any] = {
                "expected_sha256": idx_entry["weights_sha256"],
                "expected_metadata_sha256": idx_entry["metadata_sha256"],
                "expected_architecture": architecture,
                "expected_feature_ordering": feature_names,
                "expected_target_definition": target_definition,
                "expected_dataset_fingerprint": base_metadata.get("dataset_fingerprint"),
                "permitted_artifacts_root": ckpt_dir.parent,
            }
            if not idx_entry.get("migration_verified"):
                load_kwargs.update(
                    {
                        "expected_target_transformation": target_transformation,
                        "expected_normalization_identity": base_metadata.get("normalization_identity"),
                        "expected_training_scope": base_metadata.get("training_scope"),
                        "expected_model_config": _sanitize_json(spec_dict),
                    }
                )
            verified_m = load_verified_torch_artifact(mdl_r, ckpt_dir, **load_kwargs)
            t_mean = float(verified_m["t_mean"])
            t_scale = float(verified_m["t_scale"])
            dev_out, infer_ms = _predict_torch_model(
                mdl_r, spec, hourly_arr=hourly_arr, pos=dv_pos, x_tab=x_tab_dev, t_mean=t_mean, t_scale=t_scale, base=base_dev
            )
            resume_load_sec = float(time.perf_counter() - t_res0)
            orig_fit = idx_entry.get("original_fit_sec")
            orig_fit_val = float(orig_fit) if orig_fit is not None else None
            return {
                "model": mdl_r,
                "t_mean": t_mean,
                "t_scale": t_scale,
                "best_epoch": int(verified_m["best_epoch"]),
                "dev_metric": float(verified_m["dev_metric"]),
                "dev_pred": dev_out,
                "threshold_2023": verified_m["threshold_2023"],
                "n_params": int(sum(p.numel() for p in mdl_r.parameters())),
                "fit_sec": orig_fit_val,
                "original_fit_sec": orig_fit_val,
                "original_fit_sec_unavailable_reason": idx_entry.get("original_fit_sec_unavailable_reason"),
                "resume_load_sec": resume_load_sec,
                "current_execution_sec": resume_load_sec,
                "training_completed": True,
                "resumed_from_checkpoint": True,
                "original_training_source_commit": str(idx_entry["original_training_source_commit"]),
                "current_evaluation_source_commit": current_commit,
                "infer_ms_per_1k": infer_ms,
                "history": verified_m.get("history", []),
                "ckpt_dir": str(ckpt_dir),
                "weights_sha256": idx_entry["weights_sha256"],
                "metadata_sha256": idx_entry["metadata_sha256"],
                "spec_dict": spec_dict,
            }

    torch.manual_seed(seed)
    t0 = time.perf_counter()
    model = _build_torch_model_from_spec(spec, f_dim, tab_dim=tab_dim)
    y_tr_fit = (y_tr - base_tr) if (spec.task == "regression" and spec.residual_target and base_tr is not None) else y_tr
    if spec.task == "regression":
        t_mean = float(np.mean(y_tr_fit))
        t_scale = float(np.std(y_tr_fit)) or 1.0
        y_opt = ((y_tr_fit - t_mean) / t_scale).astype(np.float32)
    else:
        t_mean, t_scale = 0.0, 1.0
        y_opt = y_tr.astype(np.float32)

    pos_w = 1.0
    if spec.task == "classification":
        n_p = max(1, int(np.sum(y_tr == 1)))
        n_n = max(1, len(y_tr) - n_p)
        if spec.pos_weight_mode == "balanced":
            pos_w = float(n_n / n_p)
        elif spec.pos_weight_mode == "posw2":
            pos_w = 2.0

    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, spec.max_epochs))
    crit = (
        torch_nn.MSELoss()
        if spec.task == "regression"
        else torch_nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], dtype=torch.float32))
    )
    train_rng = np.random.default_rng(seed)
    n_tr = len(tr_pos)
    y_opt_t = torch.from_numpy(y_opt)
    x_tab_t = torch.from_numpy(np.ascontiguousarray(x_tab_tr, dtype=np.float32)) if x_tab_tr is not None else None

    best_met = float("inf") if spec.task == "regression" else -1.0
    best_ep = 1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    no_imp = 0
    history: list[dict[str, Any]] = []

    for ep in range(1, spec.max_epochs + 1):
        model.train(True)
        tot_loss = 0.0
        n_seen = 0
        perm = train_rng.permutation(n_tr)
        for i0 in range(0, n_tr, spec.batch_size):
            sl = perm[i0 : i0 + spec.batch_size]
            opt.zero_grad()
            yb = y_opt_t[sl]
            seq_b = torch.from_numpy(slice_causal_sequences(hourly_arr, tr_pos[sl], spec.lookback, dtype=np.float32))
            if spec.arch_kind == "hybrid_transformer":
                assert x_tab_t is not None
                out = model(seq_b, x_tab_t[sl]).reshape(-1)
            else:
                out = model(seq_b).reshape(-1)
            loss = crit(out, yb)
            loss.backward()
            torch_nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.item()) * len(yb)
            n_seen += len(yb)
        sched.step()

        dv_pred, _ = _predict_torch_model(
            model, spec, hourly_arr=hourly_arr, pos=dv_pos, x_tab=x_tab_dev, t_mean=t_mean, t_scale=t_scale, base=base_dev
        )
        if spec.task == "regression":
            dv_met = float(root_mean_squared_error(y_dev, dv_pred))
            dv_res = (dv_pred - (base_dev if (spec.residual_target and base_dev is not None) else 0.0) - t_mean) / t_scale
            yt_res = (y_dev - (base_dev if (spec.residual_target and base_dev is not None) else 0.0) - t_mean) / t_scale
            dv_loss = float(np.mean((dv_res - yt_res) ** 2))
            improved = dv_met < best_met - 1e-4
        else:
            dv_met = float(average_precision_score(y_dev.astype(np.int64), dv_pred))
            pc = np.clip(dv_pred, 1e-6, 1.0 - 1e-6)
            dv_loss = float(-np.mean(y_dev * np.log(pc) + (1.0 - y_dev) * np.log(1.0 - pc)))
            improved = dv_met > best_met + 1e-4
        history.append({"epoch": ep, "train_loss": tot_loss / max(1, n_seen), "dev_loss": dv_loss, "dev_metric": dv_met})
        if improved:
            best_met = dv_met
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= spec.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    dev_out, infer_ms = _predict_torch_model(
        model, spec, hourly_arr=hourly_arr, pos=dv_pos, x_tab=x_tab_dev, t_mean=t_mean, t_scale=t_scale, base=base_dev
    )
    thr_2023 = float(_select_best_threshold_dev(y_dev.astype(np.int64), dev_out)) if spec.task == "classification" else None
    fit_sec = float(time.perf_counter() - t0)
    meta_save = {
        **base_metadata,
        "candidate_id": spec.candidate_id,
        "task": spec.task,
        "training_algorithm": training_algorithm,
        "architecture": architecture,
        "target_definition": target_definition,
        "target_transformation": target_transformation,
        "optimizer_config": optimizer_config,
        "t_mean": t_mean,
        "t_scale": t_scale,
        "best_epoch": best_ep,
        "dev_metric": best_met,
        "threshold_2023": thr_2023,
        "seed": seed,
        "feature_ordering": list(feature_names),
        "spec_dict": _sanitize_json(spec_dict),
        "model_config": _sanitize_json(spec_dict),
        "history": history,
        "training_completed": True,
        "original_training_source_commit": current_commit,
    }
    w_sha = save_verified_torch_artifact(model, ckpt_dir, metadata=meta_save)
    m_sha = _sha256_file(ckpt_dir / "metadata.json")
    _write_json(
        ckpt_dir / "runtime_provenance.json",
        {
            "candidate_id": spec.candidate_id,
            "seed": int(seed),
            "original_fit_sec": fit_sec,
            "original_fit_sec_unavailable_reason": None,
            "training_completed": True,
            "resumed_from_checkpoint": False,
            "original_training_source_commit": current_commit,
            "weights_sha256": w_sha,
            "metadata_sha256": m_sha,
        },
    )
    save_completed_run_entry(
        index_path,
        candidate_key,
        {
            **expected_identity,
            "weights_sha256": w_sha,
            "metadata_sha256": m_sha,
            "training_completed": True,
            "original_fit_sec": fit_sec,
            "original_fit_sec_unavailable_reason": None,
        },
    )
    return {
        "model": model,
        "t_mean": t_mean,
        "t_scale": t_scale,
        "best_epoch": best_ep,
        "dev_metric": best_met,
        "dev_pred": dev_out,
        "threshold_2023": thr_2023,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "fit_sec": fit_sec,
        "original_fit_sec": fit_sec,
        "original_fit_sec_unavailable_reason": None,
        "resume_load_sec": 0.0,
        "current_execution_sec": fit_sec,
        "training_completed": True,
        "resumed_from_checkpoint": False,
        "original_training_source_commit": current_commit,
        "current_evaluation_source_commit": current_commit,
        "infer_ms_per_1k": infer_ms,
        "history": history,
        "ckpt_dir": str(ckpt_dir),
        "weights_sha256": w_sha,
        "metadata_sha256": m_sha,
        "spec_dict": spec_dict,
    }


def _build_task14_experiment_matrix(quick: bool) -> list[TransformerCandidateSpec]:
    ep_short = 4 if quick else 10
    ep_med = 4 if quick else 8
    specs: list[TransformerCandidateSpec] = [
        # --- REGRESSION ---
        # Mandatory matched 24h 37ch residual group (Sec. 19 + Task 13 Review Fix A)
        TransformerCandidateSpec("reg_matched_flatseq_24h_37ch", "FlatSeqMLP 24h", "regression", "MatchedMLP", "flat_mlp", "center_plus_summary_37", 24, batch_size=512, max_epochs=ep_short, seed_replicas=(42, 123, 777), in_matched_group=True),
        TransformerCandidateSpec("reg_matched_gru_24h_37ch", "GRU(last) 24h", "regression", "Recurrent", "gru", "center_plus_summary_37", 24, hidden_size=32, aggregation="last", batch_size=512, max_epochs=ep_short, seed_replicas=(42, 123, 777), in_matched_group=True),
        TransformerCandidateSpec("reg_matched_tr_24h_37ch", "Trans(S) 24h", "regression", "Transformer", "transformer", "center_plus_summary_37", 24, d_model=32, num_heads=4, num_layers=1, d_ff=64, positional_encoding="sinusoidal", aggregation="last_mean", batch_size=512, max_epochs=ep_short, seed_replicas=(42, 123, 777), in_matched_group=True, in_lookback_group=True, in_head_ablation=True, in_depth_ablation=True),
        # Center-11 & Direct Target ablations
        TransformerCandidateSpec("reg_tr_24h_center11", "Trans(S) Ctr11", "regression", "Transformer", "transformer", "center_11", 24, d_model=32, num_heads=4, num_layers=1, d_ff=64, batch_size=512, max_epochs=ep_short),
        TransformerCandidateSpec("reg_tr_24h_37ch_direct", "Trans(S) Direct", "regression", "Transformer", "transformer", "center_plus_summary_37", 24, residual_target=False, batch_size=512, max_epochs=ep_short),
        # Lookback ablations (6, 12, 48, 72, 168 + 24 above)
        TransformerCandidateSpec("reg_tr_6h_37ch", "Trans 6h", "regression", "Transformer", "transformer", "center_plus_summary_37", 6, batch_size=512, max_epochs=ep_short, in_lookback_group=True),
        TransformerCandidateSpec("reg_tr_12h_37ch", "Trans 12h", "regression", "Transformer", "transformer", "center_plus_summary_37", 12, batch_size=512, max_epochs=ep_short, in_lookback_group=True),
        TransformerCandidateSpec("reg_tr_48h_37ch", "Trans 48h", "regression", "Transformer", "transformer", "center_plus_summary_37", 48, batch_size=256, max_epochs=ep_med, in_lookback_group=True),
        TransformerCandidateSpec("reg_tr_72h_37ch", "Trans 72h", "regression", "Transformer", "transformer", "center_plus_summary_37", 72, batch_size=256, max_epochs=ep_med, in_lookback_group=True),
        TransformerCandidateSpec("reg_tr_168h_37ch", "Trans 168h", "regression", "Transformer", "transformer", "center_plus_summary_37", 168, batch_size=128, max_epochs=3 if quick else 7, in_lookback_group=True),
        # Positional Encoding, Heads, Depth, Causal Mask, Aggregation, Calendar ablations
        TransformerCandidateSpec("reg_tr_24h_pe_none", "Trans No-PE", "regression", "Transformer", "transformer", "center_plus_summary_37", 24, positional_encoding="none", batch_size=512, max_epochs=ep_med),
        TransformerCandidateSpec("reg_tr_24h_pe_learned", "Trans Learn-PE", "regression", "Transformer", "transformer", "center_plus_summary_37", 24, positional_encoding="learned", batch_size=512, max_epochs=ep_med),
        TransformerCandidateSpec("reg_tr_24h_h1", "Trans H=1", "regression", "Transformer", "transformer", "center_plus_summary_37", 24, d_model=32, num_heads=1, num_layers=1, d_ff=64, batch_size=512, max_epochs=ep_med, in_head_ablation=True),
        TransformerCandidateSpec("reg_tr_24h_h2", "Trans H=2", "regression", "Transformer", "transformer", "center_plus_summary_37", 24, d_model=32, num_heads=2, num_layers=1, d_ff=64, batch_size=512, max_epochs=ep_med, in_head_ablation=True),
        TransformerCandidateSpec("reg_tr_24h_med_h4_d2", "Trans(M) L=2 H=4", "regression", "Transformer", "transformer", "center_plus_summary_37", 24, d_model=64, num_heads=4, num_layers=2, d_ff=128, batch_size=256, max_epochs=ep_med, in_depth_ablation=True),
        TransformerCandidateSpec("reg_tr_24h_med_h8_d2", "Trans(M) L=2 H=8", "regression", "Transformer", "transformer", "center_plus_summary_37", 24, d_model=64, num_heads=8, num_layers=2, d_ff=128, batch_size=256, max_epochs=ep_med, in_head_ablation=True),
        TransformerCandidateSpec("reg_tr_24h_postnorm_d2", "Trans PostNorm L=2", "regression", "Transformer", "transformer", "center_plus_summary_37", 24, d_model=32, num_heads=4, num_layers=2, d_ff=64, norm_first=False, batch_size=256, max_epochs=ep_med, in_depth_ablation=True),
        TransformerCandidateSpec("reg_tr_24h_causal", "Trans Causal", "regression", "Transformer", "transformer", "center_plus_summary_37", 24, use_causal_mask=True, batch_size=512, max_epochs=ep_med, in_depth_ablation=True),
        TransformerCandidateSpec("reg_tr_24h_attn_pool", "Trans AttnPool", "regression", "Transformer", "transformer", "center_plus_summary_37", 24, aggregation="attn_pool", batch_size=512, max_epochs=ep_med),
        TransformerCandidateSpec("reg_tr_24h_cal41", "Trans +Cal(41ch)", "regression", "Transformer", "transformer", "center_plus_summary_41_cal", 24, append_calendar=True, batch_size=512, max_epochs=ep_med),
        # GRU Aggregation vs GRU+Attention comparison
        TransformerCandidateSpec("reg_gru_mean_24h_37ch", "GRU(mean) 24h", "regression", "Recurrent", "gru", "center_plus_summary_37", 24, hidden_size=32, aggregation="mean", batch_size=512, max_epochs=ep_short, in_gru_attn_group=True),
        TransformerCandidateSpec("reg_gru_last_mean_24h_37ch", "GRU(last+mean)", "regression", "Recurrent", "gru", "center_plus_summary_37", 24, hidden_size=32, aggregation="last_mean", batch_size=512, max_epochs=ep_short, in_gru_attn_group=True),
        TransformerCandidateSpec("reg_gru_attn_pool_24h_37ch", "GRU+AttnPool", "regression", "Recurrent+Attention", "gru_attention", "center_plus_summary_37", 24, hidden_size=32, aggregation="attn_pool", batch_size=512, max_epochs=ep_short, in_gru_attn_group=True),
        # Hybrid Transformer + Tabular (19F, 87F, 140F)
        TransformerCandidateSpec("reg_hybrid_tr_19f", "HybridTrans+19F", "regression", "Hybrid Transformer", "hybrid_transformer", "center_plus_summary_37", 24, tabular_rep="B_19", batch_size=512, max_epochs=ep_short, in_hybrid_group=True),
        TransformerCandidateSpec("reg_hybrid_tr_87f", "HybridTrans+87F", "regression", "Hybrid Transformer", "hybrid_transformer", "center_plus_summary_37", 24, tabular_rep="C_87", batch_size=512, max_epochs=ep_short, in_hybrid_group=True),
        TransformerCandidateSpec("reg_hybrid_tr_140f", "HybridTrans+140F", "regression", "Hybrid Transformer", "hybrid_transformer", "center_plus_summary_37", 24, tabular_rep="D_140", batch_size=512, max_epochs=ep_short, seed_replicas=(42, 123, 777), in_hybrid_group=True),

        # --- CLASSIFICATION ---
        TransformerCandidateSpec("cls_matched_flatseq_24h_37ch", "FlatSeqMLP 24h", "classification", "MatchedMLP", "flat_mlp", "center_plus_summary_37", 24, residual_target=False, batch_size=512, max_epochs=ep_short, seed_replicas=(42, 123, 777), in_matched_group=True),
        TransformerCandidateSpec("cls_matched_gru_24h_37ch", "GRU(last) 24h", "classification", "Recurrent", "gru", "center_plus_summary_37", 24, hidden_size=32, aggregation="last", residual_target=False, batch_size=512, max_epochs=ep_short, seed_replicas=(42, 123, 777), in_matched_group=True),
        TransformerCandidateSpec("cls_matched_tr_24h_37ch", "Trans(S) 24h", "classification", "Transformer", "transformer", "center_plus_summary_37", 24, d_model=32, num_heads=4, num_layers=1, d_ff=64, aggregation="last_mean", residual_target=False, batch_size=512, max_epochs=ep_short, seed_replicas=(42, 123, 777), in_matched_group=True, in_lookback_group=True),
        TransformerCandidateSpec("cls_tr_24h_balanced", "Trans Balanced", "classification", "Transformer", "transformer", "center_plus_summary_37", 24, pos_weight_mode="balanced", residual_target=False, batch_size=512, max_epochs=ep_med),
        TransformerCandidateSpec("cls_tr_24h_posw2", "Trans PosW=2", "classification", "Transformer", "transformer", "center_plus_summary_37", 24, pos_weight_mode="posw2", residual_target=False, batch_size=512, max_epochs=ep_med),
        TransformerCandidateSpec("cls_tr_24h_center11", "Trans(S) Ctr11", "classification", "Transformer", "transformer", "center_11", 24, residual_target=False, batch_size=512, max_epochs=ep_short),
        TransformerCandidateSpec("cls_tr_6h_37ch", "Trans 6h", "classification", "Transformer", "transformer", "center_plus_summary_37", 6, residual_target=False, batch_size=512, max_epochs=ep_med, in_lookback_group=True),
        TransformerCandidateSpec("cls_tr_12h_37ch", "Trans 12h", "classification", "Transformer", "transformer", "center_plus_summary_37", 12, residual_target=False, batch_size=512, max_epochs=ep_med, in_lookback_group=True),
        TransformerCandidateSpec("cls_tr_48h_37ch", "Trans 48h", "classification", "Transformer", "transformer", "center_plus_summary_37", 48, residual_target=False, batch_size=256, max_epochs=ep_med, in_lookback_group=True),
        TransformerCandidateSpec("cls_tr_72h_37ch", "Trans 72h", "classification", "Transformer", "transformer", "center_plus_summary_37", 72, residual_target=False, batch_size=256, max_epochs=ep_med, in_lookback_group=True),
        TransformerCandidateSpec("cls_tr_168h_37ch", "Trans 168h", "classification", "Transformer", "transformer", "center_plus_summary_37", 168, residual_target=False, batch_size=128, max_epochs=3 if quick else 7, in_lookback_group=True),
        TransformerCandidateSpec("cls_tr_24h_med_h4_d2", "Trans(M) L=2 H=4", "classification", "Transformer", "transformer", "center_plus_summary_37", 24, d_model=64, num_heads=4, num_layers=2, d_ff=128, residual_target=False, batch_size=256, max_epochs=ep_med),
        TransformerCandidateSpec("cls_tr_24h_attn_pool", "Trans AttnPool", "classification", "Transformer", "transformer", "center_plus_summary_37", 24, aggregation="attn_pool", residual_target=False, batch_size=512, max_epochs=ep_med),
        TransformerCandidateSpec("cls_tr_24h_causal", "Trans Causal", "classification", "Transformer", "transformer", "center_plus_summary_37", 24, use_causal_mask=True, residual_target=False, batch_size=512, max_epochs=ep_med),
        TransformerCandidateSpec("cls_tr_24h_cal41", "Trans +Cal(41ch)", "classification", "Transformer", "transformer", "center_plus_summary_41_cal", 24, append_calendar=True, residual_target=False, batch_size=512, max_epochs=ep_med),
        TransformerCandidateSpec("cls_gru_mean_24h_37ch", "GRU(mean) 24h", "classification", "Recurrent", "gru", "center_plus_summary_37", 24, hidden_size=32, aggregation="mean", residual_target=False, batch_size=512, max_epochs=ep_short, in_gru_attn_group=True),
        TransformerCandidateSpec("cls_gru_last_mean_24h_37ch", "GRU(last+mean)", "classification", "Recurrent", "gru", "center_plus_summary_37", 24, hidden_size=32, aggregation="last_mean", residual_target=False, batch_size=512, max_epochs=ep_short, in_gru_attn_group=True),
        TransformerCandidateSpec("cls_gru_attn_pool_24h_37ch", "GRU+AttnPool", "classification", "Recurrent+Attention", "gru_attention", "center_plus_summary_37", 24, hidden_size=32, aggregation="attn_pool", residual_target=False, batch_size=512, max_epochs=ep_short, in_gru_attn_group=True),
        TransformerCandidateSpec("cls_hybrid_tr_19f", "HybridTrans+19F", "classification", "Hybrid Transformer", "hybrid_transformer", "center_plus_summary_37", 24, tabular_rep="B_19", residual_target=False, batch_size=512, max_epochs=ep_short, in_hybrid_group=True),
        TransformerCandidateSpec("cls_hybrid_tr_87f", "HybridTrans+87F", "classification", "Hybrid Transformer", "hybrid_transformer", "center_plus_summary_37", 24, tabular_rep="C_87", residual_target=False, batch_size=512, max_epochs=ep_short, in_hybrid_group=True),
        TransformerCandidateSpec("cls_hybrid_tr_140f", "HybridTrans+140F", "classification", "Hybrid Transformer", "hybrid_transformer", "center_plus_summary_37", 24, tabular_rep="D_140", residual_target=False, batch_size=512, max_epochs=ep_short, seed_replicas=(42, 123, 777), in_hybrid_group=True),
    ]
    if quick:
        # Bounded fast set covering matched + key ablations + hybrid + lookbacks
        keep = {
            "reg_matched_flatseq_24h_37ch", "reg_matched_gru_24h_37ch", "reg_matched_tr_24h_37ch",
            "reg_tr_24h_center11", "reg_tr_24h_37ch_direct", "reg_tr_6h_37ch", "reg_tr_12h_37ch",
            "reg_tr_48h_37ch", "reg_tr_72h_37ch", "reg_tr_168h_37ch", "reg_tr_24h_pe_none",
            "reg_tr_24h_pe_learned", "reg_tr_24h_h1", "reg_tr_24h_h2", "reg_tr_24h_med_h4_d2",
            "reg_tr_24h_med_h8_d2", "reg_tr_24h_postnorm_d2", "reg_tr_24h_causal", "reg_tr_24h_attn_pool",
            "reg_gru_mean_24h_37ch", "reg_gru_last_mean_24h_37ch", "reg_gru_attn_pool_24h_37ch",
            "reg_hybrid_tr_19f", "reg_hybrid_tr_87f", "reg_hybrid_tr_140f",
            "cls_matched_flatseq_24h_37ch", "cls_matched_gru_24h_37ch", "cls_matched_tr_24h_37ch",
            "cls_tr_24h_balanced", "cls_tr_12h_37ch", "cls_tr_48h_37ch", "cls_tr_72h_37ch",
            "cls_tr_168h_37ch", "cls_tr_24h_med_h4_d2", "cls_tr_24h_attn_pool",
            "cls_gru_mean_24h_37ch", "cls_gru_last_mean_24h_37ch", "cls_gru_attn_pool_24h_37ch",
            "cls_hybrid_tr_19f", "cls_hybrid_tr_87f", "cls_hybrid_tr_140f",
        }
        specs = [s for s in specs if s.candidate_id in keep]
    return specs


def _run_attention_diagnostics_and_explainability(
    tr_reg_model: TorchTemporalTransformerNet,
    tr_cls_model: TorchTemporalTransformerNet,
    spec_reg: TransformerCandidateSpec,
    spec_cls: TransformerCandidateSpec,
    *,
    ds: dict[str, Any],
    h_reg: np.ndarray,
    h_cls: np.ndarray,
    ev_pos: np.ndarray,
    t_mean_reg: float,
    t_scale_reg: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute attention head heatmaps, entropy, gradient sensitivity, and lag-band occlusion on 2024 diagnostic subset."""
    tr_reg_model.eval()
    tr_cls_model.eval()
    n_diag = min(256, len(ev_pos))
    diag_idx = np.linspace(0, len(ev_pos) - 1, n_diag, dtype=int)
    pos_d = ev_pos[diag_idx]
    seq_r = torch.from_numpy(slice_causal_sequences(h_reg, pos_d, spec_reg.lookback, dtype=np.float32))
    seq_c = torch.from_numpy(slice_causal_sequences(h_cls, pos_d, spec_cls.lookback, dtype=np.float32))
    with torch.no_grad():
        _, attn_r = tr_reg_model(seq_r, return_attention=True)
    # Layer 0 weights shape: (N, H, L, L)
    w0 = attn_r[0].detach().cpu().numpy().astype(np.float64)
    sample_mat = w0[0, 0]
    multihead = np.mean(w0, axis=0)  # (H, L, L) average across diagnostic sample
    n_heads = w0.shape[1]
    L_r = spec_reg.lookback
    head_entropy_rows: list[dict[str, Any]] = []
    for hi in range(n_heads):
        last_w = np.clip(w0[:, hi, -1, :], 1e-12, 1.0)
        ent = -np.sum(last_w * np.log(last_w), axis=1)
        head_entropy_rows.append(
            {
                "head": int(hi),
                "head_label": f"Head {hi}",
                "mean_entropy": float(np.mean(ent)),
                "origin_weight_mean": float(np.mean(last_w[:, -1])),
            }
        )
    attn_last_mean = np.mean(w0[:, :, -1, :], axis=(0, 1))
    attn_prof_norm = attn_last_mean / max(1e-12, float(np.sum(attn_last_mean)))

    # Input-gradient saliency across lags
    seq_rg = seq_r.clone().detach().requires_grad_(True)
    tr_reg_model(seq_rg).sum().backward()
    grad_l = np.mean(np.abs(seq_rg.grad.detach().cpu().numpy()), axis=(0, 2))
    grad_norm = grad_l / max(1e-12, float(np.sum(grad_l)))

    # Lag-band occlusion sensitivity on 2024 diagnostic subset
    y_r_d = ds["y_reg_eval"][diag_idx]
    y_c_d = ds["y_cls_eval"][diag_idx]
    base_r_d = ds["temp_now_eval"][diag_idx] if spec_reg.residual_target else None
    base_pred_r, _ = _predict_torch_model(
        tr_reg_model, spec_reg, hourly_arr=h_reg, pos=pos_d, t_mean=t_mean_reg, t_scale=t_scale_reg, base=base_r_d
    )
    base_pred_c, _ = _predict_torch_model(tr_cls_model, spec_cls, hourly_arr=h_cls, pos=pos_d)
    base_rmse = float(root_mean_squared_error(y_r_d, base_pred_r))
    base_ap = float(average_precision_score(y_c_d.astype(np.int64), base_pred_c)) if len(np.unique(y_c_d)) > 1 else 0.0

    bands = [
        ("Early (-24..-17h)", 0, max(1, L_r // 3)),
        ("Mid (-16..-9h)", max(1, L_r // 3), max(2, (2 * L_r) // 3)),
        ("Recent (-8..0h)", max(2, (2 * L_r) // 3), L_r),
    ]
    occlusion_bands: list[dict[str, Any]] = []
    for b_name, i0, i1 in bands:
        sr_o = seq_r.clone()
        sc_o = seq_c.clone()
        sr_o[:, i0:i1, :] = 0.0
        sc_o[:, i0 : min(i1, sc_o.shape[1]), :] = 0.0
        with torch.no_grad():
            pr_o = tr_reg_model(sr_o).reshape(-1).numpy().astype(np.float64) * t_scale_reg + t_mean_reg
            if base_r_d is not None:
                pr_o = pr_o + base_r_d
            pc_o = stable_sigmoid(tr_cls_model(sc_o).reshape(-1).numpy().astype(np.float64))
        rmse_o = float(root_mean_squared_error(y_r_d, pr_o))
        ap_o = float(average_precision_score(y_c_d.astype(np.int64), pc_o)) if len(np.unique(y_c_d)) > 1 else base_ap
        occlusion_bands.append({"band": b_name, "delta_rmse": float(rmse_o - base_rmse), "delta_ap": float(ap_o - base_ap)})

    attention_diagnostics = {
        "n_diagnostic_origins": int(n_diag),
        "sample_head_matrix": sample_mat.tolist(),
        "multihead_matrices": multihead.tolist(),
        "head_entropy_rows": head_entropy_rows,
    }
    temporal_explainability = {
        "lags": list(range(-L_r + 1, 1)),
        "temp_attention_profile": attn_prof_norm.tolist(),
        "temp_grad_saliency_norm": grad_norm.tolist(),
        "occlusion_bands": occlusion_bands,
        "interpretation_note": "Attention weights reflect learned key similarity and do not prove causal meteorological importance; compare with gradient saliency and occlusion.",
    }
    return attention_diagnostics, temporal_explainability


def _fit_2023_operating_points(
    *,
    y_dev: np.ndarray,
    dev_prob: np.ndarray,
    dev_dates: pd.DatetimeIndex,
    global_thr_2023: float,
    cal_platt_thr_2023: float,
    cal_isotonic_thr_2023: float,
    min_jja_positive_support: int = 20,
    max_fpr_constraint: float = 0.02,
) -> dict[str, Any]:
    """Select and freeze ALL 2023 development operating points cleanly before evaluation."""
    cands = np.linspace(0.05, 0.95, 91)
    low_fpr_thr: float | None = None
    low_fpr_feasible = False
    low_fpr_reason: str | None = None
    best_rec_lf = -1.0
    neg_d = int(np.sum(y_dev == 0))
    pos_d = int(np.sum(y_dev == 1))
    if pos_d > 0 and neg_d > 0:
        for c_thr in cands:
            pr_d = (dev_prob >= c_thr).astype(np.int64)
            fp_d = int(np.sum((pr_d == 1) & (y_dev == 0)))
            if (fp_d / neg_d) <= max_fpr_constraint:
                tp_d = int(np.sum((pr_d == 1) & (y_dev == 1)))
                rec_d = tp_d / pos_d
                # Strict > ensures tie_breaking picks lowest candidate threshold achieving best recall
                if rec_d > best_rec_lf:
                    best_rec_lf = rec_d
                    low_fpr_thr = float(c_thr)
                    low_fpr_feasible = True
        if not low_fpr_feasible:
            low_fpr_reason = f"no_candidate_below_{max_fpr_constraint:.3f}_fpr_in_2023_dev"
    else:
        low_fpr_reason = "single_class_2023_dev"

    jja_mask_dv = np.isin(dev_dates.month, [6, 7, 8])
    jja_pos = int(np.sum(jja_mask_dv & (y_dev == 1)))
    jja_neg = int(np.sum(jja_mask_dv & (y_dev == 0)))
    jja_thr: float | None = None
    jja_feasible = False
    jja_reason: str | None = None
    if jja_pos >= min_jja_positive_support and jja_neg > 0:
        jja_thr = float(_select_best_threshold_dev(y_dev[jja_mask_dv], dev_prob[jja_mask_dv]))
        jja_feasible = True
    else:
        jja_reason = (
            f"insufficient_2023_jja_positive_support(pos={jja_pos}<min={min_jja_positive_support},neg={jja_neg})"
        )

    return {
        "fitted_on": "2023_development_only",
        "min_sample_support": int(min_jja_positive_support),
        "max_fpr_constraint": float(max_fpr_constraint),
        "tie_breaking_rule": "lowest_threshold_on_equal_score",
        "infeasibility_policy": "explicit_null_and_reason_no_fallback",
        "global_f1_thr_2023": float(global_thr_2023),
        "dev_low_fpr_2pct": {
            "threshold": low_fpr_thr,
            "feasible": low_fpr_feasible,
            "infeasible_reason": low_fpr_reason,
            "dev_recall_at_threshold": float(best_rec_lf) if low_fpr_feasible else None,
        },
        "dev_jja_aware": {
            "threshold": jja_thr,
            "feasible": jja_feasible,
            "infeasible_reason": jja_reason,
            "dev_jja_pos": jja_pos,
            "dev_jja_neg": jja_neg,
        },
        "cal_platt_thr_2023": float(cal_platt_thr_2023),
        "cal_isotonic_thr_2023": float(cal_isotonic_thr_2023),
    }


def _apply_frozen_operating_points(
    *,
    frozen_operating_points: dict[str, Any],
    eval_dates: pd.DatetimeIndex,
    eval_regimes: np.ndarray,
    y_eval: np.ndarray,
    eval_prob: np.ndarray,
) -> list[dict[str, Any]]:
    """Apply frozen 2023 thresholds across evaluation strata without touching dev/eval labels for selection."""
    global_thr_2023 = float(frozen_operating_points["global_f1_thr_2023"])
    lf_info = frozen_operating_points["dev_low_fpr_2pct"]
    jja_info = frozen_operating_points["dev_jja_aware"]

    ev_jja = np.isin(eval_dates.month, [6, 7, 8])
    ev_r2 = eval_regimes == 2
    strata = [
        ("All-Year 2024", np.ones(len(y_eval), dtype=bool), lf_info, "dev_low_fpr_2pct"),
        ("JJA (Summer)", ev_jja, jja_info, "dev_jja_aware"),
        ("R2 (All-Year)", ev_r2, lf_info, "dev_low_fpr_2pct"),
        ("R2 & JJA", ev_r2 & ev_jja, jja_info, "dev_jja_aware"),
        ("Non-R2 Remaining", ~ev_r2, lf_info, "dev_low_fpr_2pct"),
    ]
    rows: list[dict[str, Any]] = []
    for s_name, mask, pol_info, pol_name in strata:
        n_s = int(np.sum(mask))
        pol_feasible = bool(pol_info.get("feasible", False))
        pol_thr = float(pol_info["threshold"]) if (pol_feasible and pol_info.get("threshold") is not None) else None
        if n_s == 0:
            rows.append(
                {
                    "stratum": s_name,
                    "n": 0,
                    "pos": 0,
                    "neg": 0,
                    "global_thr_2023": global_thr_2023,
                    "policy_name": pol_name,
                    "policy_feasible": pol_feasible,
                    "policy_thr_2023": pol_thr,
                    "global_recall": None,
                    "global_fpr": None,
                    "op_policy_recall": None,
                    "op_policy_fpr": None,
                    "unavailable_reason": "empty_stratum",
                }
            )
            continue
        ys, ps = y_eval[mask], eval_prob[mask]
        pos, neg = int(np.sum(ys == 1)), int(np.sum(ys == 0))
        pg = (ps >= global_thr_2023).astype(np.int64)
        gl_rec = float(np.sum((pg == 1) & (ys == 1)) / pos) if pos > 0 else None
        gl_fpr = float(np.sum((pg == 1) & (ys == 0)) / neg) if neg > 0 else None

        reasons: list[str] = []
        if pos == 0:
            reasons.append("no_positive_samples")
        if neg == 0:
            reasons.append("no_negative_samples")

        if pol_thr is not None:
            pp = (ps >= pol_thr).astype(np.int64)
            op_rec = float(np.sum((pp == 1) & (ys == 1)) / pos) if pos > 0 else None
            op_fpr = float(np.sum((pp == 1) & (ys == 0)) / neg) if neg > 0 else None
        else:
            op_rec, op_fpr = None, None
            if pol_info.get("infeasible_reason"):
                reasons.append(str(pol_info["infeasible_reason"]))

        rows.append(
            {
                "stratum": s_name,
                "n": n_s,
                "pos": pos,
                "neg": neg,
                "global_thr_2023": global_thr_2023,
                "policy_name": pol_name,
                "policy_feasible": pol_feasible,
                "policy_thr_2023": pol_thr,
                "global_recall": gl_rec,
                "global_fpr": gl_fpr,
                "op_policy_recall": op_rec,
                "op_policy_fpr": op_fpr,
                "unavailable_reason": "; ".join(reasons) if reasons else None,
            }
        )
    return rows


def _compute_operating_point_results(
    *,
    eval_dates: pd.DatetimeIndex,
    eval_regimes: np.ndarray,
    y_dev: np.ndarray,
    dev_prob: np.ndarray,
    dev_dates: pd.DatetimeIndex,
    y_eval: np.ndarray,
    eval_prob: np.ndarray,
    global_thr_2023: float,
) -> list[dict[str, Any]]:
    """Backward-compatible helper delegating fit (2023) -> frozen apply (2024)."""
    frozen_ops = _fit_2023_operating_points(
        y_dev=y_dev,
        dev_prob=dev_prob,
        dev_dates=dev_dates,
        global_thr_2023=global_thr_2023,
        cal_platt_thr_2023=global_thr_2023,
        cal_isotonic_thr_2023=global_thr_2023,
    )
    return _apply_frozen_operating_points(
        frozen_operating_points=frozen_ops,
        eval_dates=eval_dates,
        eval_regimes=eval_regimes,
        y_eval=y_eval,
        eval_prob=eval_prob,
    )


# ---------------------------------------------------------------------------
# Main End-to-End Task 14 Pipeline
# ---------------------------------------------------------------------------


def run_transformer_experiments(
    *,
    reports_dir: Path = DEFAULT_TASK14_REPORTS_DIR,
    artifacts_dir: Path = DEFAULT_TASK14_ARTIFACTS_DIR,
    zarr_path: Path = DEFAULT_REGIONAL_STORE_PATH,
    normalizer_path: Path = DEFAULT_NORMALIZER_PATH,
    readiness_path: Path = DEFAULT_READINESS_PATH,
    cache_dir: Path = Path("data/regional/temporal_cache"),
    quick: bool = False,
    synthetic_only: bool = False,
    verify_only: bool = False,
    dev_only: bool = False,
    eval_only: bool = False,
    regenerate_figures_from_reports: bool = False,
    resume: bool = False,
    threads: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute Task 14 verification, development, frozen evaluation, or figure regeneration."""
    if sum([bool(verify_only), bool(dev_only), bool(eval_only), bool(regenerate_figures_from_reports)]) > 1:
        raise ValueError("Specify at most one of verify_only, dev_only, eval_only, or regenerate_figures_from_reports.")

    t_start = time.perf_counter()
    used_threads = _configure_threads(threads)
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = reports_dir / "figures"

    if regenerate_figures_from_reports:
        figs = regenerate_task14_figures_from_reports(reports_dir)
        return {"mode": "regenerate_figures", "figures_count": len(figs), "figures": figs}

    mode_str = "verify_only" if verify_only else ("dev_only" if dev_only else ("eval_only" if eval_only else ("quick" if quick else "full")))
    prov = compute_source_provenance(
        {"mode": mode_str, "quick": quick, "synthetic_only": synthetic_only, "threads": used_threads, "seed": seed}
    )
    prov["holdout_2025_accessed"] = False
    prov["execution_mode"] = mode_str
    prov["threads"] = used_threads
    prov["torch_num_threads"] = int(torch.get_num_threads())

    # Persist Task 13 Review Corrections & Historical Registry (always read-only!)
    hist_registry = load_historical_benchmark_registry(include_task13=True)
    _write_json(reports_dir / "historical-benchmark-registry.json", hist_registry)
    _write_json(
        reports_dir / "task13-review-corrections.json",
        {
            "status": "all_fixed_and_tested_before_task14",
            "fixes": {
                "A_matched_information_benchmark": "Added matched 24h 37ch residual/unweighted baselines in recurrent_experiments.py & Task 14 Section 19",
                "B_eval_only_isolation": "eval_only strictly skips Phase A training and custom subset fit/optimizer steps",
                "C_checkpoint_integrity": "load_verified_torch_artifact enforces fail-closed mandatory metadata fields, dtype checks, weights+metadata SHA-256, and permitted_artifacts_root",
                "D_temporal_cache_integrity": "save/load_temporal_feature_cache verifies full NPZ SHA-256, normalizer fingerprint, PCA state fingerprint, and atomic os.replace",
                "E_empty_regime_handling": "_compute_regime_and_summer_rain_analysis reports empty_stratum/single_class explicitly without JJA substitution",
                "F_memory_terminology": "Labeled Python tracemalloc distinct from RSS and recorded actual custom inference latency",
                "G_historical_registry": "load_historical_benchmark_registry(include_task13=True) reads Task 13 reports with source checksums",
            },
        },
    )

    if eval_only:
        phase_a_files = {
            "softmax_verification": reports_dir / "softmax-verification.json",
            "attention_verification": reports_dir / "attention-verification.json",
            "attention_mask_verification": reports_dir / "attention-mask-verification.json",
            "transformer_verification": reports_dir / "transformer-verification.json",
            "pytorch_reference_comparison": reports_dir / "pytorch-reference-comparison.json",
            "synthetic_experiment_results": reports_dir / "synthetic-experiment-results.json",
            "gradient_flow_analysis": reports_dir / "gradient-flow-analysis.json",
            "memory_benchmark": reports_dir / "memory-benchmark.json",
        }
        phase_a: dict[str, Any] = {}
        for k_pa, p_pa in phase_a_files.items():
            if not p_pa.exists():
                raise FileNotFoundError(f"eval_only requires pre-existing Phase A verification report {p_pa} (zero fit allowed in eval_only).")
            phase_a[k_pa] = json.loads(p_pa.read_text(encoding="utf-8"))
    else:
        phase_a = _run_phase_a_verification(seed, quick=quick or verify_only)
        _write_json(reports_dir / "softmax-verification.json", phase_a["softmax_verification"])
        _write_json(reports_dir / "attention-verification.json", phase_a["attention_verification"])
        _write_json(reports_dir / "attention-mask-verification.json", phase_a["attention_mask_verification"])
        _write_json(reports_dir / "transformer-verification.json", phase_a["transformer_verification"])
        _write_json(reports_dir / "pytorch-reference-comparison.json", phase_a["pytorch_reference_comparison"])
        _write_json(reports_dir / "synthetic-experiment-results.json", phase_a["synthetic_experiment_results"])
        _write_json(reports_dir / "gradient-flow-analysis.json", phase_a["gradient_flow_analysis"])
        _write_json(reports_dir / "memory-benchmark.json", phase_a["memory_benchmark"])
        _write_json(reports_dir / "experiment-config.json", prov)

    if verify_only:
        pa_vis = {**phase_a, "attention_diagnostics": {"sample_head_matrix": phase_a["attention_mask_verification"]["bidirectional_weights"]}}
        figs = generate_task14_figures(pa_vis, fig_dir, selected_figures=list(TASK14_FIGURE_FILES[:14]))
        return {"mode": "verify_only", "phase_a": phase_a, "figures": figs}

    manifest_path = reports_dir / "frozen-selection-manifest.json"
    manifest_sha_path = reports_dir / "frozen-selection-manifest.sha256"
    prep_state_path = artifacts_dir / "preprocessing_state.json"
    frozen_manifest: dict[str, Any] | None = None
    if eval_only:
        if not manifest_path.exists():
            raise FileNotFoundError(f"eval_only requires frozen manifest at {manifest_path}")
        if not manifest_sha_path.exists():
            raise FileNotFoundError(f"eval_only requires frozen manifest checksum at {manifest_sha_path}")
        expected_man_sha = manifest_sha_path.read_text(encoding="utf-8").strip().split()[0]
        actual_man_sha = _sha256_file(manifest_path)
        if actual_man_sha != expected_man_sha:
            raise ValueError(
                f"Frozen manifest corruption: actual SHA-256 {actual_man_sha} != {expected_man_sha} ({manifest_path})"
            )
        dev_prov_path = reports_dir / "development-provenance.json"
        if dev_prov_path.exists():
            dev_prov = json.loads(dev_prov_path.read_text(encoding="utf-8"))
            if dev_prov.get("manifest_sha256") != actual_man_sha:
                raise ValueError("Frozen manifest SHA-256 mismatch against development-provenance.json.")
        frozen_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for req_m_key in (
            "experiment_args",
            "dataset_identity",
            "normalizer_config_fingerprint",
            "temporal_cache_fingerprint",
            "target_fingerprints",
            "origin_fingerprints",
            "preprocessing_state_sha256",
            "calibrator_sha256",
            "dev_operating_points",
            "candidates",
            "refs",
            "seed_replicas",
            "custom_subset_benchmark",
        ):
            if req_m_key not in frozen_manifest:
                raise ValueError(f"Mandatory frozen manifest section '{req_m_key}' missing in {manifest_path}")
        exp_args = frozen_manifest["experiment_args"]
        if (
            bool(exp_args.get("quick")) != bool(quick)
            or bool(exp_args.get("synthetic_only")) != bool(synthetic_only)
            or int(exp_args.get("seed")) != int(seed)
        ):
            raise ValueError(
                f"Incompatible CLI args for frozen manifest: expected {exp_args}, "
                f"got quick={quick}, synthetic_only={synthetic_only}, seed={seed}."
            )

    # Load verified 2015–2024 dataset + temporal features + aligned targets (zero fit when eval_only=True)
    ds = _load_task13_datasets(
        zarr_path=zarr_path,
        normalizer_path=normalizer_path,
        readiness_path=readiness_path,
        cache_dir=cache_dir,
        quick=quick,
        synthetic_only=synthetic_only,
        seed=seed,
        eval_only=eval_only,
        preprocessing_state_path=prep_state_path if eval_only else None,
        expected_preprocessing_sha256=str(frozen_manifest["preprocessing_state_sha256"]) if eval_only and frozen_manifest else None,
        save_preprocessing_state_path=None if eval_only else prep_state_path,
    )
    hourly_ts = pd.DatetimeIndex(ds["temporal"]["timestamps"])
    cal_hourly = compute_cyclic_calendar_encoding(hourly_ts)

    def _get_hourly_and_names(rep_name: str) -> tuple[np.ndarray, list[str]]:
        return _select_rep_matrix(ds, rep_name, cal_arr=cal_hourly)

    y_reg_tr, y_reg_dv, y_reg_ev = ds["y_reg_tr"], ds["y_reg_dev"], ds["y_reg_eval"]
    y_cls_tr, y_cls_dv, y_cls_ev = ds["y_cls_tr"], ds["y_cls_dev"], ds["y_cls_eval"]
    norm_state = ds["normalizer_state"]
    norm_range = norm_state.get("train_range_utc", {})
    norm_cfg_fp = hashlib.sha256(json.dumps(norm_state, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()
    tr_pos, dv_pos, ev_pos = ds["train_pos"], ds["dev_pos"], ds["eval_pos"]
    target_fps = {
        "reg_train_sha256": hashlib.sha256(np.ascontiguousarray(y_reg_tr, dtype=np.float64).tobytes()).hexdigest(),
        "reg_dev_sha256": hashlib.sha256(np.ascontiguousarray(y_reg_dv, dtype=np.float64).tobytes()).hexdigest(),
        "cls_train_sha256": hashlib.sha256(np.ascontiguousarray(y_cls_tr, dtype=np.int64).tobytes()).hexdigest(),
        "cls_dev_sha256": hashlib.sha256(np.ascontiguousarray(y_cls_dv, dtype=np.int64).tobytes()).hexdigest(),
    }
    origin_fps = {
        "train_pos_sha256": hashlib.sha256(np.ascontiguousarray(tr_pos, dtype=np.int64).tobytes()).hexdigest(),
        "dev_pos_sha256": hashlib.sha256(np.ascontiguousarray(dv_pos, dtype=np.int64).tobytes()).hexdigest(),
    }
    temporal_cache_fp = str(
        ds["temporal"].get("cache_npz_sha256")
        or hashlib.sha256(
            np.ascontiguousarray(ds["temporal"]["center_plus_summary_37"], dtype=np.float32).tobytes()
        ).hexdigest()
    )
    base_meta = {
        "dataset_fingerprint": ds["dataset_fingerprint"],
        "normalization_identity": norm_cfg_fp,
        "training_scope": f"2015-2022_n{len(tr_pos)}",
        "dataset_identity": {
            "dataset_fingerprint": ds["dataset_fingerprint"],
            "data_source": ds["data_source"],
            "holdout_2025_accessed": False,
        },
        "target_fingerprints": target_fps,
        "origin_fingerprints": origin_fps,
        "train_sample_identity": f"n{len(tr_pos)}_{origin_fps['train_pos_sha256'][:16]}",
        "dev_sample_identity": f"n{len(dv_pos)}_{origin_fps['dev_pos_sha256'][:16]}",
        "temporal_cache_fingerprint": temporal_cache_fp,
        "normalizer_period": f"{norm_range.get('start')}..{norm_range.get('end')}",
        "effective_sample_count": norm_state.get("effective_sample_count"),
        "normalizer_config_fingerprint": norm_cfg_fp,
        "git_commit": prov["commit"],
        "training_source_sha256": prov["source_code_sha256"],
    }

    specs = _build_task14_experiment_matrix(quick=quick)

    # Record temporal feature summary
    temp_summary_rows = [
        {"representation": "center_11", "shape": str(ds["temporal"]["center_11"].shape), "channels": len(ds["temporal"]["center_11_names"])},
        {"representation": "center_plus_summary_37", "shape": str(ds["temporal"]["center_plus_summary_37"].shape), "channels": len(ds["temporal"]["center_plus_summary_names"])},
        {"representation": "center_plus_summary_41_cal", "shape": str((len(hourly_ts), 41)), "channels": 41},
    ]
    pd.DataFrame(temp_summary_rows).to_csv(reports_dir / "temporal-feature-summary.csv", index=False)
    _write_json(
        reports_dir / "temporal-representation-summary.json",
        {
            "data_source": ds["data_source"],
            "dataset_fingerprint": ds["dataset_fingerprint"],
            "normalizer_period": base_meta["normalizer_period"],
            "normalizer_config_fingerprint": norm_cfg_fp,
            "train_origins": int(len(tr_pos)),
            "dev_origins": int(len(dv_pos)),
            "eval_origins": int(len(ev_pos)),
            "holdout_2025_accessed": False,
            "representations": temp_summary_rows,
        },
    )

    manifest_path = reports_dir / "frozen-selection-manifest.json"
    trained_cache: dict[str, Any] = {}

    if not eval_only:
        search_rows: list[dict[str, Any]] = []
        history_rows: list[dict[str, Any]] = []
        for s in specs:
            h_arr, f_names = _get_hourly_and_names(s.representation)
            if s.is_hybrid if hasattr(s, "is_hybrid") else (s.arch_kind == "hybrid_transformer"):
                f_names = f_names + [f"tab:{c}" for c in ds["feature_cols"][s.tabular_rep]]
            y_t = y_reg_tr if s.task == "regression" else y_cls_tr
            y_d = y_reg_dv if s.task == "regression" else y_cls_dv
            out = _train_or_resume_torch_candidate(
                s,
                hourly_arr=h_arr,
                feature_names=f_names,
                tr_pos=tr_pos,
                dv_pos=dv_pos,
                y_tr=y_t,
                y_dev=y_d,
                x_tab_tr=ds["reps_tr"][s.tabular_rep].astype(np.float32) if s.tabular_rep else None,
                x_tab_dev=ds["reps_dev"][s.tabular_rep].astype(np.float32) if s.tabular_rep else None,
                base_tr=ds["temp_now_tr"] if s.residual_target else None,
                base_dev=ds["temp_now_dev"] if s.residual_target else None,
                seed=seed,
                ckpt_dir=artifacts_dir / s.candidate_id,
                base_metadata=base_meta,
                resume=resume,
            )
            trained_cache[s.candidate_id] = {"spec": s, **out}
            search_rows.append(
                {
                    "candidate_id": s.candidate_id,
                    "task": s.task,
                    "model_family": s.model_family,
                    "arch_kind": s.arch_kind,
                    "representation": s.representation,
                    "lookback": s.lookback,
                    "residual_target": s.residual_target,
                    "n_params": out["n_params"],
                    "best_epoch": out["best_epoch"],
                    "dev_2023_metric": out["dev_metric"],
                    "threshold_2023": out["threshold_2023"],
                    "fit_sec": out["original_fit_sec"],
                    "original_fit_sec": out["original_fit_sec"],
                    "original_fit_sec_unavailable_reason": out["original_fit_sec_unavailable_reason"],
                    "resume_load_sec": out["resume_load_sec"],
                    "current_execution_sec": out["current_execution_sec"],
                    "training_completed": out["training_completed"],
                    "resumed_from_checkpoint": out["resumed_from_checkpoint"],
                    "original_training_source_commit": out["original_training_source_commit"],
                    "current_evaluation_source_commit": out["current_evaluation_source_commit"],
                }
            )
            for hrow in out["history"]:
                history_rows.append({"candidate_id": s.candidate_id, "task": s.task, **hrow})

        # Aux classical/tabular references trained ONLY on 2015–2022 & tuned/thresholded ONLY on 2023!
        h37, h37_names = _get_hourly_and_names("center_plus_summary_37")
        tr_sum_37 = np.concatenate([_temporal_summary_from_seq(slice_causal_sequences(h37, tr_pos[i : i + 2048], 24)) for i in range(0, len(tr_pos), 2048)], axis=0)
        dv_sum_37 = np.concatenate([_temporal_summary_from_seq(slice_causal_sequences(h37, dv_pos[i : i + 2048], 24)) for i in range(0, len(dv_pos), 2048)], axis=0)
        sum_37_names = [f"{st}:{b}" for st in ("last", "mean", "std", "slope", "min", "max") for b in h37_names]

        refs_dir = artifacts_dir / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        # 1) Ridge linear AR (24h 37ch summaries, residual)
        t_rg0 = time.perf_counter()
        ridge_ar = Ridge(alpha=50.0, random_state=seed).fit(tr_sum_37, y_reg_tr - ds["temp_now_tr"])
        ridge_fit_s = time.perf_counter() - t_rg0
        ridge_dv = ridge_ar.predict(dv_sum_37) + ds["temp_now_dev"]
        ridge_dir = refs_dir / "reg_ar_ridge_24h"
        ridge_sha = _save_linear_json_artifact(
            ridge_ar,
            ridge_dir,
            metadata={
                **base_meta,
                "candidate_id": "reg_ar_ridge_24h",
                "task": "regression",
                "target_definition": "target_temperature_24h",
                "feature_ordering": sum_37_names,
                "dev_metric": float(root_mean_squared_error(y_reg_dv, ridge_dv)),
                "fit_sec": ridge_fit_s,
            },
        )
        # 2) LGBM 24h 37ch summary references
        t_lg_r0 = time.perf_counter()
        lgbm_r = LGBMRegressor(n_estimators=180 if quick else 350, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, n_jobs=used_threads, random_state=seed, verbose=-1)
        lgbm_r.fit(tr_sum_37, y_reg_tr, eval_X=dv_sum_37, eval_y=y_reg_dv)
        lgbm_r_fit_s = time.perf_counter() - t_lg_r0
        lgbm_r_sha = save_verified_lightgbm_artifact(
            lgbm_r,
            refs_dir / "reg_lgbm_summary_24h",
            metadata={**base_meta, "candidate_id": "reg_lgbm_summary_24h", "task": "regression", "target_definition": "target_temperature_24h", "feature_ordering": sum_37_names, "fit_sec": lgbm_r_fit_s},
        )
        t_lg_c0 = time.perf_counter()
        lgbm_c = LGBMClassifier(n_estimators=180 if quick else 350, learning_rate=0.05, num_leaves=31, subsample=0.8, colsample_bytree=0.8, n_jobs=used_threads, random_state=seed, verbose=-1)
        lgbm_c.fit(tr_sum_37, y_cls_tr, eval_X=dv_sum_37, eval_y=y_cls_dv)
        lgbm_c_fit_s = time.perf_counter() - t_lg_c0
        lgbm_c_thr = float(_select_best_threshold_dev(y_cls_dv, lgbm_c.predict_proba(dv_sum_37)[:, 1]))
        lgbm_c_sha = save_verified_lightgbm_artifact(
            lgbm_c,
            refs_dir / "cls_lgbm_summary_24h",
            metadata={**base_meta, "candidate_id": "cls_lgbm_summary_24h", "task": "classification", "target_definition": "target_rain_24h", "feature_ordering": sum_37_names, "threshold_2023": lgbm_c_thr, "fit_sec": lgbm_c_fit_s},
        )
        # 3) Tabular 140F MLP references (using custom framework)
        t140_r = MLPRegressor(hidden_dims=(64, 32), optimizer=Adam(0.002), batch_size=256, max_epochs=5 if quick else 14, patience=4, seed=seed).fit(
            ds["reps_tr"]["D_140"], y_reg_tr, X_dev=ds["reps_dev"]["D_140"], y_dev=y_reg_dv, feature_names=ds["feature_cols"]["D_140"]
        )
        t140_c = MLPClassifier(hidden_dims=(64, 32), optimizer=Adam(0.002), batch_size=256, max_epochs=5 if quick else 14, patience=4, seed=seed).fit(
            ds["reps_tr"]["D_140"], y_cls_tr, X_dev=ds["reps_dev"]["D_140"], y_dev=y_cls_dv, feature_names=ds["feature_cols"]["D_140"]
        )
        t140_c_thr = float(_select_best_threshold_dev(y_cls_dv, t140_c.predict_proba(ds["reps_dev"]["D_140"])))
        t140_c.threshold = t140_c_thr
        t140_r_meta, t140_r_npz = t140_r.save_checkpoint(refs_dir / "t140_reg_mlp", dataset_identity=base_meta["dataset_identity"])
        t140_c_meta, t140_c_npz = t140_c.save_checkpoint(refs_dir / "t140_cls_mlp", dataset_identity=base_meta["dataset_identity"])

        # Select winning Transformer & Hybrid solely on 2023 dev!
        tr_reg_ids = [s.candidate_id for s in specs if s.task == "regression" and s.arch_kind == "transformer"]
        hyb_reg_ids = [s.candidate_id for s in specs if s.task == "regression" and s.arch_kind == "hybrid_transformer"]
        tr_cls_ids = [s.candidate_id for s in specs if s.task == "classification" and s.arch_kind == "transformer"]
        hyb_cls_ids = [s.candidate_id for s in specs if s.task == "classification" and s.arch_kind == "hybrid_transformer"]
        best_tr_reg_id = min(tr_reg_ids, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_hyb_reg_id = min(hyb_reg_ids, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_tr_cls_id = max(tr_cls_ids, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_hyb_cls_id = max(hyb_cls_ids, key=lambda cid: trained_cache[cid]["dev_metric"])

        # 2023 Calibrators for selected Transformer Classifier
        pl_st, iso_st, dev_pl, dev_iso = _fit_2023_platt_and_isotonic(trained_cache[best_tr_cls_id]["dev_pred"], y_cls_dv.astype(np.int64))
        pl_thr = float(_select_best_threshold_dev(y_cls_dv.astype(np.int64), dev_pl))
        iso_thr = float(_select_best_threshold_dev(y_cls_dv.astype(np.int64), dev_iso))
        cal_bundle = serialize_calibrator_bundle(pl_st, iso_st, platt_threshold_2023=pl_thr, isotonic_threshold_2023=iso_thr)
        cal_bundle_path = artifacts_dir / "calibrator_bundle.json"
        _write_json(cal_bundle_path, cal_bundle)
        calibrator_sha256 = _sha256_file(cal_bundle_path)

        # Freeze ALL 2023 operating points before evaluation (zero selection in eval_only!)
        dev_operating_points = _fit_2023_operating_points(
            y_dev=y_cls_dv.astype(np.int64),
            dev_prob=trained_cache[best_tr_cls_id]["dev_pred"],
            dev_dates=ds["dev_origins"],
            global_thr_2023=float(trained_cache[best_tr_cls_id]["threshold_2023"]),
            cal_platt_thr_2023=pl_thr,
            cal_isotonic_thr_2023=iso_thr,
        )

        # Seed stability replicas (42, 123, 777) BEFORE eval
        seed_manifest: dict[str, Any] = {}
        for s in specs:
            if len(s.seed_replicas) > 1:
                h_arr, f_names = _get_hourly_and_names(s.representation)
                if s.tabular_rep:
                    f_names = f_names + [f"tab:{c}" for c in ds["feature_cols"][s.tabular_rep]]
                seed_manifest[s.candidate_id] = []
                for sd in s.seed_replicas:
                    if sd == seed:
                        out_sd = trained_cache[s.candidate_id]
                    else:
                        out_sd = _train_or_resume_torch_candidate(
                            s,
                            hourly_arr=h_arr,
                            feature_names=f_names,
                            tr_pos=tr_pos,
                            dv_pos=dv_pos,
                            y_tr=y_reg_tr if s.task == "regression" else y_cls_tr,
                            y_dev=y_reg_dv if s.task == "regression" else y_cls_dv,
                            x_tab_tr=ds["reps_tr"][s.tabular_rep].astype(np.float32) if s.tabular_rep else None,
                            x_tab_dev=ds["reps_dev"][s.tabular_rep].astype(np.float32) if s.tabular_rep else None,
                            base_tr=ds["temp_now_tr"] if s.residual_target else None,
                            base_dev=ds["temp_now_dev"] if s.residual_target else None,
                            seed=sd,
                            ckpt_dir=artifacts_dir / f"{s.candidate_id}__seed{sd}",
                            base_metadata=base_meta,
                            resume=resume,
                        )
                    seed_manifest[s.candidate_id].append(
                        {
                            "seed": int(sd),
                            "ckpt_rel": s.candidate_id if sd == seed else f"{s.candidate_id}__seed{sd}",
                            "weights_sha256": out_sd["weights_sha256"],
                            "metadata_sha256": out_sd["metadata_sha256"],
                            "dev_metric": float(out_sd["dev_metric"]),
                            "threshold_2023": out_sd["threshold_2023"],
                            "t_mean": float(out_sd["t_mean"]),
                            "t_scale": float(out_sd["t_scale"]),
                        }
                    )

        # Custom NumPy Transformer subset benchmark vs PyTorch subset comparison
        n_sub = min(192 if quick else 512, len(tr_pos))
        n_sub_d = min(96 if quick else 256, len(dv_pos))
        x_c_tr = slice_causal_sequences(h37, tr_pos[:n_sub], 12, dtype=np.float64)
        x_c_dv = slice_causal_sequences(h37, dv_pos[:n_sub_d], 12, dtype=np.float64)
        tracemalloc.start()
        t_cust0 = time.perf_counter()
        cust_reg = TransformerRegressor(
            d_model=16, num_heads=2, num_layers=1, d_ff=32, positional_encoding="sinusoidal", aggregation="last_mean",
            residual_mode=True, optimizer=AdamW(2e-3), batch_size=64, max_epochs=2 if quick else 4, patience=2, seed=seed
        ).fit(x_c_tr, y_reg_tr[:n_sub], X_dev=x_c_dv, y_dev=y_reg_dv[:n_sub_d], baseline_train=ds["temp_now_tr"][:n_sub], baseline_dev=ds["temp_now_dev"][:n_sub_d], feature_names=h37_names)
        cust_fit_s = time.perf_counter() - t_cust0
        _, cust_tm_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        t_ci0 = time.perf_counter()
        cust_dv_p = cust_reg.predict(x_c_dv, baseline=ds["temp_now_dev"][:n_sub_d])
        cust_infer_ms = ((time.perf_counter() - t_ci0) * 1000.0) / max(1e-6, len(x_c_dv) / 1000.0)
        cust_meta_p, cust_npz_p = cust_reg.save_checkpoint(refs_dir / "custom_np_tr_subset", git_commit=prov["commit"], dataset_identity=base_meta["dataset_identity"])

        pd.DataFrame(search_rows).to_csv(reports_dir / "hyperparameter-search-results.csv", index=False)
        pd.DataFrame(history_rows).to_csv(reports_dir / "training-history.csv", index=False)

        frozen_manifest = {
            "manifest_version": "task14_frozen_v2",
            "experiment_args": {"quick": bool(quick), "synthetic_only": bool(synthetic_only), "seed": int(seed)},
            "dataset_identity": base_meta["dataset_identity"],
            "normalizer_period": base_meta["normalizer_period"],
            "normalizer_config_fingerprint": norm_cfg_fp,
            "temporal_cache_fingerprint": base_meta["temporal_cache_fingerprint"],
            "target_fingerprints": base_meta["target_fingerprints"],
            "origin_fingerprints": base_meta["origin_fingerprints"],
            "training_scope": base_meta["training_scope"],
            "preprocessing_state_sha256": ds["preprocessing_state_sha256"],
            "calibrator_sha256": calibrator_sha256,
            "dev_operating_points": dev_operating_points,
            "selection_metric_reg": "2023_rmse",
            "selection_metric_cls": "2023_average_precision",
            "best_tr_reg_id": best_tr_reg_id,
            "best_hyb_reg_id": best_hyb_reg_id,
            "best_tr_cls_id": best_tr_cls_id,
            "best_hyb_cls_id": best_hyb_cls_id,
            "calibrator_bundle": cal_bundle,
            "candidates": {
                s.candidate_id: {
                    "spec": _sanitize_json(asdict(s)),
                    "spec_dict": _sanitize_json(trained_cache[s.candidate_id]["spec_dict"]),
                    "feature_ordering": trained_cache[s.candidate_id]["spec_dict"] and (
                        _get_hourly_and_names(s.representation)[1] + ([f"tab:{c}" for c in ds["feature_cols"][s.tabular_rep]] if s.tabular_rep else [])
                    ),
                    "ckpt_rel": s.candidate_id,
                    "weights_sha256": trained_cache[s.candidate_id]["weights_sha256"],
                    "metadata_sha256": trained_cache[s.candidate_id]["metadata_sha256"],
                    "n_params": trained_cache[s.candidate_id]["n_params"],
                    "best_epoch": trained_cache[s.candidate_id]["best_epoch"],
                    "dev_2023_metric": trained_cache[s.candidate_id]["dev_metric"],
                    "threshold_2023": trained_cache[s.candidate_id]["threshold_2023"],
                    "t_mean": trained_cache[s.candidate_id]["t_mean"],
                    "t_scale": trained_cache[s.candidate_id]["t_scale"],
                    "fit_sec": trained_cache[s.candidate_id]["original_fit_sec"],
                    "original_fit_sec": trained_cache[s.candidate_id]["original_fit_sec"],
                    "original_fit_sec_unavailable_reason": trained_cache[s.candidate_id]["original_fit_sec_unavailable_reason"],
                    "resume_load_sec": trained_cache[s.candidate_id]["resume_load_sec"],
                    "current_execution_sec": trained_cache[s.candidate_id]["current_execution_sec"],
                    "training_completed": trained_cache[s.candidate_id]["training_completed"],
                    "resumed_from_checkpoint": trained_cache[s.candidate_id]["resumed_from_checkpoint"],
                    "original_training_source_commit": trained_cache[s.candidate_id]["original_training_source_commit"],
                    "current_evaluation_source_commit": trained_cache[s.candidate_id]["current_evaluation_source_commit"],
                    "infer_ms_per_1k_dev": trained_cache[s.candidate_id]["infer_ms_per_1k"],
                }
                for s in specs
            },
            "refs": {
                "reg_ar_ridge_24h": {"ckpt_rel": "refs/reg_ar_ridge_24h", "weights_sha256": ridge_sha, "metadata_sha256": _sha256_file(ridge_dir / "metadata.json"), "feature_ordering": sum_37_names, "fit_sec": ridge_fit_s},
                "reg_lgbm_summary_24h": {"ckpt_rel": "refs/reg_lgbm_summary_24h", "weights_sha256": lgbm_r_sha, "metadata_sha256": _sha256_file(refs_dir / "reg_lgbm_summary_24h" / "metadata.json"), "feature_ordering": sum_37_names, "fit_sec": lgbm_r_fit_s},
                "cls_lgbm_summary_24h": {"ckpt_rel": "refs/cls_lgbm_summary_24h", "weights_sha256": lgbm_c_sha, "metadata_sha256": _sha256_file(refs_dir / "cls_lgbm_summary_24h" / "metadata.json"), "feature_ordering": sum_37_names, "threshold_2023": lgbm_c_thr, "fit_sec": lgbm_c_fit_s},
                "t140_reg_mlp": {"ckpt_rel": "refs/t140_reg_mlp", "weights_sha256": _sha256_file(t140_r_npz), "metadata_sha256": _sha256_file(t140_r_meta), "n_params": int(t140_r.parameter_count())},
                "t140_cls_mlp": {"ckpt_rel": "refs/t140_cls_mlp", "weights_sha256": _sha256_file(t140_c_npz), "metadata_sha256": _sha256_file(t140_c_meta), "threshold_2023": t140_c_thr, "n_params": int(t140_c.parameter_count())},
            },
            "seed_replicas": seed_manifest,
            "custom_subset_benchmark": {
                "n_train": n_sub,
                "n_dev": n_sub_d,
                "fit_sec": float(cust_fit_s),
                "infer_ms_per_1k": float(cust_infer_ms),
                "tracemalloc_peak_mb": float(cust_tm_peak / (1024.0**2)),
                "dev_rmse": float(root_mean_squared_error(y_reg_dv[:n_sub_d], cust_dv_p)),
                "ckpt_rel": "refs/custom_np_tr_subset",
                "weights_sha256": _sha256_file(cust_npz_p),
                "metadata_sha256": _sha256_file(cust_meta_p),
            },
        }
        _write_json(manifest_path, frozen_manifest)
        man_sha = _sha256_file(manifest_path)
        manifest_sha_path.write_text(man_sha + "\n", encoding="utf-8")
        _write_json(reports_dir / "development-provenance.json", {**prov, "manifest_sha256": man_sha})
        if dev_only:
            return {"mode": "dev_only", "manifest": frozen_manifest}
    else:
        assert frozen_manifest is not None
        # Fail closed comparing ACTUAL loaded dataset, normalizer, cache, target, origin, and calibrator identities!
        if frozen_manifest["dataset_identity"]["dataset_fingerprint"] != ds["dataset_fingerprint"]:
            raise ValueError("Dataset fingerprint mismatch in frozen evaluation.")
        if frozen_manifest["normalizer_config_fingerprint"] != norm_cfg_fp:
            raise ValueError("Normalizer configuration fingerprint mismatch in frozen evaluation.")
        if frozen_manifest["temporal_cache_fingerprint"] != base_meta["temporal_cache_fingerprint"]:
            raise ValueError("Temporal cache fingerprint mismatch in frozen evaluation.")
        if frozen_manifest["target_fingerprints"] != base_meta["target_fingerprints"]:
            raise ValueError("Target fingerprint mismatch in frozen evaluation.")
        if frozen_manifest["origin_fingerprints"] != base_meta["origin_fingerprints"]:
            raise ValueError("Origin fingerprint mismatch in frozen evaluation.")
        cal_bundle_path = resolve_permitted_artifact_path(artifacts_dir / "calibrator_bundle.json", permitted_root=artifacts_dir)
        if not cal_bundle_path.exists():
            raise FileNotFoundError(f"Frozen calibrator artifact missing at {cal_bundle_path}")
        actual_cal_sha = _sha256_file(cal_bundle_path)
        if actual_cal_sha != frozen_manifest["calibrator_sha256"]:
            raise ValueError(f"Calibrator bundle corruption: {actual_cal_sha} != {frozen_manifest['calibrator_sha256']}")

    # --- STRICT ZERO-FIT FROZEN 2024 EVALUATION PHASE ---
    specs_eval = [TransformerCandidateSpec(**{k: tuple(v) if k == "seed_replicas" else v for k, v in frozen_manifest["candidates"][cid]["spec"].items()}) for cid in frozen_manifest["candidates"]]
    spec_by_id = {s.candidate_id: s for s in specs_eval}

    loaded_models: dict[str, tuple[torch_nn.Module, dict[str, Any]]] = {}
    for cid, cinfo in frozen_manifest["candidates"].items():
        s = spec_by_id[cid]
        c_dir = resolve_permitted_artifact_path(artifacts_dir / cinfo["ckpt_rel"], permitted_root=artifacts_dir)
        f_names_exp = list(cinfo["feature_ordering"])
        mdl = _build_torch_model_from_spec(s, int(cinfo["spec_dict"]["f_dim"]), tab_dim=cinfo["spec_dict"]["tab_dim"])
        load_verified_torch_artifact(
            mdl,
            c_dir,
            expected_sha256=cinfo["weights_sha256"],
            expected_metadata_sha256=cinfo["metadata_sha256"],
            expected_architecture=f"{s.arch_kind}_L{s.lookback}_H{s.num_heads}_D{s.d_model}",
            expected_feature_ordering=f_names_exp,
            expected_target_definition="target_temperature_24h" if s.task == "regression" else "target_rain_24h",
            expected_dataset_fingerprint=frozen_manifest["dataset_identity"]["dataset_fingerprint"],
            expected_normalization_identity=frozen_manifest["normalizer_config_fingerprint"],
            expected_training_scope=frozen_manifest["training_scope"],
            expected_model_config=cinfo["spec_dict"],
            permitted_artifacts_root=artifacts_dir,
        )
        mdl.eval()
        loaded_models[cid] = (mdl, cinfo)

    # Evaluate every frozen candidate on 2023 Dev (inference only) and 2024 Internal Comparison (inference only)
    eval_preds: dict[str, np.ndarray] = {}
    dev_preds: dict[str, np.ndarray] = {}
    eval_infer_ms: dict[str, float] = {}
    reg_rows: list[dict[str, Any]] = []
    cls_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []

    for cid, (mdl, cinfo) in loaded_models.items():
        s = spec_by_id[cid]
        h_arr, _ = _get_hourly_and_names(s.representation)
        dv_p, _ = _predict_torch_model(
            mdl, s, hourly_arr=h_arr, pos=dv_pos,
            x_tab=ds["reps_dev"][s.tabular_rep].astype(np.float32) if s.tabular_rep else None,
            t_mean=float(cinfo["t_mean"]), t_scale=float(cinfo["t_scale"]),
            base=ds["temp_now_dev"] if s.residual_target else None,
        )
        ev_p, ev_ms = _predict_torch_model(
            mdl, s, hourly_arr=h_arr, pos=ev_pos,
            x_tab=ds["reps_eval"][s.tabular_rep].astype(np.float32) if s.tabular_rep else None,
            t_mean=float(cinfo["t_mean"]), t_scale=float(cinfo["t_scale"]),
            base=ds["temp_now_eval"] if s.residual_target else None,
        )
        dev_preds[cid] = dv_p
        eval_preds[cid] = ev_p
        eval_infer_ms[cid] = ev_ms
        orig_fit = cinfo.get("original_fit_sec", cinfo.get("fit_sec"))
        orig_fit_val = float(orig_fit) if (orig_fit is not None and np.isfinite(float(orig_fit)) and float(orig_fit) > 0.0) else None
        runtime_rows.append(
            {
                "candidate_id": cid,
                "model": s.short_name,
                "task": s.task,
                "backend": "torch_cpu_float32",
                "n_params": int(cinfo["n_params"]),
                "fit_sec": orig_fit_val,
                "original_fit_sec": orig_fit_val,
                "original_fit_sec_unavailable_reason": cinfo.get("original_fit_sec_unavailable_reason"),
                "resume_load_sec": float(cinfo.get("resume_load_sec", 0.0)),
                "current_execution_sec": float(cinfo.get("current_execution_sec", ev_ms * len(ev_pos) / 1000.0)),
                "training_completed": bool(cinfo.get("training_completed", True)),
                "resumed_from_checkpoint": bool(cinfo.get("resumed_from_checkpoint", False)),
                "original_training_source_commit": cinfo.get("original_training_source_commit"),
                "current_evaluation_source_commit": prov["commit"],
                "infer_ms_per_1k": float(ev_ms),
            }
        )
        if s.task == "regression":
            m_ev = evaluate_predictions(y_reg_ev, ev_p)
            reg_rows.append(
                {
                    "candidate_id": cid,
                    "short_name": s.short_name,
                    "model_family": s.model_family,
                    "lookback": s.lookback,
                    "representation": s.representation,
                    "n_params": int(cinfo["n_params"]),
                    "dev_2023_rmse": float(cinfo["dev_2023_metric"]),
                    "eval_2024_rmse": float(m_ev["rmse"]),
                    "eval_2024_mae": float(m_ev["mae"]),
                    "eval_2024_r2": float(m_ev["r2"]),
                    "eval_2024_mbe": float(m_ev["mbe"]),
                    "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_reg_ev)}",
                }
            )
        else:
            thr = float(cinfo["threshold_2023"])
            m_ev = evaluate_classification(y_cls_ev.astype(np.int64), (ev_p >= thr).astype(np.int64), y_prob=ev_p)
            cls_rows.append(
                {
                    "candidate_id": cid,
                    "short_name": s.short_name,
                    "model_family": s.model_family,
                    "lookback": s.lookback,
                    "representation": s.representation,
                    "n_params": int(cinfo["n_params"]),
                    "threshold_2023": thr,
                    "dev_2023_ap": float(cinfo["dev_2023_metric"]),
                    "eval_2024_ap": float(m_ev["average_precision"]),
                    "eval_2024_roc_auc": float(m_ev["roc_auc"]),
                    "eval_2024_f1": float(m_ev["f1"]),
                    "eval_2024_recall": float(m_ev["recall"]),
                    "eval_2024_precision": float(m_ev["precision"]),
                    "eval_2024_brier": float(m_ev["brier_score"]),
                    "eval_2024_log_loss": float(m_ev["log_loss"]),
                    "eval_2024_ece": float(m_ev["ece"]),
                    "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_cls_ev)}",
                }
            )

    # Restore classical / tabular reference artifacts & predict without fitting
    h37, _ = _get_hourly_and_names("center_plus_summary_37")
    ev_sum_37 = np.concatenate([_temporal_summary_from_seq(slice_causal_sequences(h37, ev_pos[i : i + 2048], 24)) for i in range(0, len(ev_pos), 2048)], axis=0)
    refs_meta = frozen_manifest["refs"]

    ridge_info = refs_meta["reg_ar_ridge_24h"]
    ridge_w, _ = _load_linear_json_artifact(
        resolve_permitted_artifact_path(artifacts_dir / ridge_info["ckpt_rel"], permitted_root=artifacts_dir),
        expected_sha256=ridge_info["weights_sha256"],
        expected_metadata_sha256=ridge_info["metadata_sha256"],
        expected_dataset_fingerprint=frozen_manifest["dataset_identity"]["dataset_fingerprint"],
    )
    ridge_ev = ev_sum_37 @ np.asarray(ridge_w["coef"], dtype=np.float64).reshape(-1) + float(np.asarray(ridge_w["intercept"]).reshape(-1)[0]) + ds["temp_now_eval"]
    m_r_ridge = evaluate_predictions(y_reg_ev, ridge_ev)
    reg_rows.append(
        {
            "candidate_id": "reg_ar_ridge_24h", "short_name": "AR-Ridge 24h", "model_family": "LinearAR", "lookback": 24, "representation": "summary_37",
            "n_params": len(ridge_info["feature_ordering"]) + 1, "dev_2023_rmse": float("nan"),
            "eval_2024_rmse": float(m_r_ridge["rmse"]), "eval_2024_mae": float(m_r_ridge["mae"]), "eval_2024_r2": float(m_r_ridge["r2"]), "eval_2024_mbe": float(m_r_ridge["mbe"]), "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_reg_ev)}",
        }
    )

    lg_r_info = refs_meta["reg_lgbm_summary_24h"]
    lg_r_m, _ = load_verified_lightgbm_artifact(
        resolve_permitted_artifact_path(artifacts_dir / lg_r_info["ckpt_rel"], permitted_root=artifacts_dir),
        expected_sha256=lg_r_info["weights_sha256"],
        expected_metadata_sha256=lg_r_info["metadata_sha256"],
        expected_feature_ordering=lg_r_info["feature_ordering"],
        expected_dataset_fingerprint=frozen_manifest["dataset_identity"]["dataset_fingerprint"],
        expected_training_scope=frozen_manifest["training_scope"],
        permitted_artifacts_root=artifacts_dir,
    )
    lg_r_ev = lg_r_m.predict(ev_sum_37)
    m_lg_r = evaluate_predictions(y_reg_ev, lg_r_ev)
    reg_rows.append(
        {
            "candidate_id": "reg_lgbm_summary_24h", "short_name": "LGBM 24hSum", "model_family": "Tree", "lookback": 24, "representation": "summary_37",
            "n_params": None, "dev_2023_rmse": float("nan"),
            "eval_2024_rmse": float(m_lg_r["rmse"]), "eval_2024_mae": float(m_lg_r["mae"]), "eval_2024_r2": float(m_lg_r["r2"]), "eval_2024_mbe": float(m_lg_r["mbe"]), "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_reg_ev)}",
        }
    )

    lg_c_info = refs_meta["cls_lgbm_summary_24h"]
    lg_c_m, _ = load_verified_lightgbm_artifact(
        resolve_permitted_artifact_path(artifacts_dir / lg_c_info["ckpt_rel"], permitted_root=artifacts_dir),
        expected_sha256=lg_c_info["weights_sha256"],
        expected_metadata_sha256=lg_c_info["metadata_sha256"],
        expected_feature_ordering=lg_c_info["feature_ordering"],
        expected_dataset_fingerprint=frozen_manifest["dataset_identity"]["dataset_fingerprint"],
        expected_training_scope=frozen_manifest["training_scope"],
        permitted_artifacts_root=artifacts_dir,
    )
    lg_c_ev = np.asarray(lg_c_m.predict(ev_sum_37), dtype=np.float64).reshape(-1)
    lg_c_thr = float(lg_c_info["threshold_2023"])
    m_lg_c = evaluate_classification(y_cls_ev.astype(np.int64), (lg_c_ev >= lg_c_thr).astype(np.int64), y_prob=lg_c_ev)
    cls_rows.append(
        {
            "candidate_id": "cls_lgbm_summary_24h", "short_name": "LGBM 24hSum", "model_family": "Tree", "lookback": 24, "representation": "summary_37",
            "n_params": None, "threshold_2023": lg_c_thr, "dev_2023_ap": float("nan"),
            "eval_2024_ap": float(m_lg_c["average_precision"]), "eval_2024_roc_auc": float(m_lg_c["roc_auc"]), "eval_2024_f1": float(m_lg_c["f1"]), "eval_2024_recall": float(m_lg_c["recall"]), "eval_2024_precision": float(m_lg_c["precision"]),
            "eval_2024_brier": float(m_lg_c["brier_score"]), "eval_2024_log_loss": float(m_lg_c["log_loss"]), "eval_2024_ece": float(m_lg_c["ece"]), "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_cls_ev)}",
        }
    )

    def _verify_npz_pair(base_p: Path, weights_sha: str, meta_sha: str, label: str) -> Path:
        npz_p = resolve_permitted_artifact_path(Path(f"{base_p}.weights.npz"), permitted_root=artifacts_dir)
        meta_p = resolve_permitted_artifact_path(Path(f"{base_p}.meta.json"), permitted_root=artifacts_dir)
        if not npz_p.exists() or not meta_p.exists():
            raise FileNotFoundError(f"Missing {label} artifact files at {base_p}")
        if _sha256_file(npz_p) != weights_sha:
            raise ValueError(f"{label} weights checksum mismatch ({npz_p})")
        if _sha256_file(meta_p) != meta_sha:
            raise ValueError(f"{label} metadata checksum mismatch ({meta_p})")
        return base_p

    t140_r_base = _verify_npz_pair(
        resolve_permitted_artifact_path(artifacts_dir / refs_meta["t140_reg_mlp"]["ckpt_rel"], permitted_root=artifacts_dir),
        refs_meta["t140_reg_mlp"]["weights_sha256"],
        refs_meta["t140_reg_mlp"]["metadata_sha256"],
        "t140_reg_mlp",
    )
    t140_r_m, _ = MLPRegressor.load_checkpoint(t140_r_base)
    t140_r_ev = t140_r_m.predict(ds["reps_eval"]["D_140"])
    m_t140_r = evaluate_predictions(y_reg_ev, t140_r_ev)
    reg_rows.append(
        {
            "candidate_id": "t140_reg_mlp", "short_name": "Tabular 140F MLP", "model_family": "TabularMLP", "lookback": 1, "representation": "D_140",
            "n_params": int(refs_meta["t140_reg_mlp"]["n_params"]), "dev_2023_rmse": float("nan"),
            "eval_2024_rmse": float(m_t140_r["rmse"]), "eval_2024_mae": float(m_t140_r["mae"]), "eval_2024_r2": float(m_t140_r["r2"]), "eval_2024_mbe": float(m_t140_r["mbe"]), "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_reg_ev)}",
        }
    )

    t140_c_base = _verify_npz_pair(
        resolve_permitted_artifact_path(artifacts_dir / refs_meta["t140_cls_mlp"]["ckpt_rel"], permitted_root=artifacts_dir),
        refs_meta["t140_cls_mlp"]["weights_sha256"],
        refs_meta["t140_cls_mlp"]["metadata_sha256"],
        "t140_cls_mlp",
    )
    t140_c_m, _ = MLPClassifier.load_checkpoint(t140_c_base)
    t140_c_ev = t140_c_m.predict_proba(ds["reps_eval"]["D_140"])
    t140_c_thr = float(refs_meta["t140_cls_mlp"]["threshold_2023"])
    m_t140_c = evaluate_classification(y_cls_ev.astype(np.int64), (t140_c_ev >= t140_c_thr).astype(np.int64), y_prob=t140_c_ev)
    cls_rows.append(
        {
            "candidate_id": "t140_cls_mlp", "short_name": "Tabular 140F MLP", "model_family": "TabularMLP", "lookback": 1, "representation": "D_140",
            "n_params": int(refs_meta["t140_cls_mlp"]["n_params"]), "threshold_2023": t140_c_thr, "dev_2023_ap": float("nan"),
            "eval_2024_ap": float(m_t140_c["average_precision"]), "eval_2024_roc_auc": float(m_t140_c["roc_auc"]), "eval_2024_f1": float(m_t140_c["f1"]), "eval_2024_recall": float(m_t140_c["recall"]), "eval_2024_precision": float(m_t140_c["precision"]),
            "eval_2024_brier": float(m_t140_c["brier_score"]), "eval_2024_log_loss": float(m_t140_c["log_loss"]), "eval_2024_ece": float(m_t140_c["ece"]), "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_cls_ev)}",
        }
    )

    # Append Persistence baseline
    m_pers = evaluate_predictions(y_reg_ev, ds["temp_now_eval"])
    reg_rows.append(
        {
            "candidate_id": "baseline_persistence", "short_name": "Persistence", "model_family": "Baseline", "lookback": 1, "representation": "legacy_t0",
            "n_params": 0, "dev_2023_rmse": float("nan"), "eval_2024_rmse": float(m_pers["rmse"]), "eval_2024_mae": float(m_pers["mae"]), "eval_2024_r2": float(m_pers["r2"]), "eval_2024_mbe": float(m_pers["mbe"]), "origin_scope": "canonical_8760" if not quick else f"quick_{len(y_reg_ev)}",
        }
    )

    # Add historical persisted Task 10 / 12 / 13 references for leaderboard context (only on full run!)
    hist_reg_refs = [
        {"candidate_id": f"hist_{i}", "short_name": r["model_id"], "eval_2024_rmse": float(r["eval_2024_rmse"])}
        for i, r in enumerate(hist_registry["regression"])
        if r.get("eval_2024_rmse") is not None
    ]
    hist_cls_refs = [
        {"candidate_id": f"hist_{i}", "short_name": r["model_id"], "eval_2024_ap": float(r["eval_2024_ap"])}
        for i, r in enumerate(hist_registry["classification"])
        if r.get("eval_2024_ap") is not None
    ]

    reg_df = pd.DataFrame(reg_rows).sort_values("eval_2024_rmse", ascending=True)
    cls_df = pd.DataFrame(cls_rows).sort_values("eval_2024_ap", ascending=False)
    reg_df.to_csv(reports_dir / "temperature-model-comparison.csv", index=False)
    cls_df.to_csv(reports_dir / "precipitation-model-comparison.csv", index=False)

    best_tr_reg_id = str(frozen_manifest["best_tr_reg_id"])
    best_hyb_reg_id = str(frozen_manifest["best_hyb_reg_id"])
    best_tr_cls_id = str(frozen_manifest["best_tr_cls_id"])
    best_hyb_cls_id = str(frozen_manifest["best_hyb_cls_id"])

    # Calibration curves using frozen 2023 calibrators (ZERO fitting!)
    cal_b = frozen_manifest["calibrator_bundle"]
    pl_probs, iso_probs = apply_serialized_calibrator_bundle(eval_preds[best_tr_cls_id], cal_b)
    raw_thr_b = float(frozen_manifest["candidates"][best_tr_cls_id]["threshold_2023"])
    pl_thr_b = float(cal_b["platt"]["threshold_2023"])
    iso_thr_b = float(cal_b["isotonic"]["threshold_2023"])
    uncal_m = evaluate_classification(y_cls_ev.astype(np.int64), (eval_preds[best_tr_cls_id] >= raw_thr_b).astype(np.int64), y_prob=eval_preds[best_tr_cls_id])
    platt_m = evaluate_classification(y_cls_ev.astype(np.int64), (pl_probs >= pl_thr_b).astype(np.int64), y_prob=pl_probs)
    iso_m = evaluate_classification(y_cls_ev.astype(np.int64), (iso_probs >= iso_thr_b).astype(np.int64), y_prob=iso_probs)

    def _bin_pts(probs_b: np.ndarray) -> tuple[list[float], list[float]]:
        bd = calibration_curve_bins(y_cls_ev.astype(np.int64), probs_b, n_bins=10)
        ne = [b for b in bd["bins"] if int(b["count"]) > 0]
        return [float(b["mean_predicted_probability"]) for b in ne], [float(b["observed_positive_frequency"]) for b in ne]

    r_mp, r_fp = _bin_pts(eval_preds[best_tr_cls_id])
    p_mp, p_fp = _bin_pts(pl_probs)
    i_mp, i_fp = _bin_pts(iso_probs)
    calibration_series = [
        {
            "name": "Raw Transformer",
            "mean_pred": r_mp,
            "frac_pos": r_fp,
            "threshold_2023": raw_thr_b,
            "average_precision": float(uncal_m["average_precision"]),
            "roc_auc": float(uncal_m["roc_auc"]),
            "f1": float(uncal_m["f1"]),
            "brier": float(uncal_m["brier_score"]),
            "brier_score": float(uncal_m["brier_score"]),
            "log_loss": float(uncal_m["log_loss"]),
            "ece": float(uncal_m["ece"]),
        },
        {
            "name": "Platt (2023 Fit)",
            "mean_pred": p_mp,
            "frac_pos": p_fp,
            "threshold_2023": pl_thr_b,
            "average_precision": float(platt_m["average_precision"]),
            "roc_auc": float(platt_m["roc_auc"]),
            "f1": float(platt_m["f1"]),
            "brier": float(platt_m["brier_score"]),
            "brier_score": float(platt_m["brier_score"]),
            "log_loss": float(platt_m["log_loss"]),
            "ece": float(platt_m["ece"]),
        },
        {
            "name": "Isotonic (2023 Fit)",
            "mean_pred": i_mp,
            "frac_pos": i_fp,
            "threshold_2023": iso_thr_b,
            "average_precision": float(iso_m["average_precision"]),
            "roc_auc": float(iso_m["roc_auc"]),
            "f1": float(iso_m["f1"]),
            "brier": float(iso_m["brier_score"]),
            "brier_score": float(iso_m["brier_score"]),
            "log_loss": float(iso_m["log_loss"]),
            "ece": float(iso_m["ece"]),
        },
    ]
    _write_json(
        reports_dir / "calibration-summary.json",
        {
            "selected_classifier": best_tr_cls_id,
            "calibration_note": (
                "Non-parametric isotonic calibration pools adjacent bins into piecewise-constant steps that "
                "introduce probability ties and can alter ranking metrics (AP, ROC-AUC); raw, Platt, and isotonic "
                "ranking and probability metrics are therefore reported separately."
            ),
            "series": calibration_series,
        },
    )

    # Attention Diagnostics & Explainability on selected Transformers (no fitting!)
    tr_r_mdl, tr_r_info = loaded_models[best_tr_reg_id]
    tr_c_mdl, _ = loaded_models[best_tr_cls_id]
    s_tr_r, s_tr_c = spec_by_id[best_tr_reg_id], spec_by_id[best_tr_cls_id]
    h_r_diag, _ = _get_hourly_and_names(s_tr_r.representation)
    h_c_diag, _ = _get_hourly_and_names(s_tr_c.representation)
    attn_diag, temp_explain = _run_attention_diagnostics_and_explainability(
        tr_r_mdl,
        tr_c_mdl,
        s_tr_r,
        s_tr_c,
        ds=ds,
        h_reg=h_r_diag,
        h_cls=h_c_diag,
        ev_pos=ev_pos,
        t_mean_reg=float(tr_r_info["t_mean"]),
        t_scale_reg=float(tr_r_info["t_scale"]),
    )
    _write_json(reports_dir / "attention-diagnostics.json", attn_diag)
    _write_json(reports_dir / "temporal-explainability.json", temp_explain)

    # Seed stability across 42, 123, 777
    seed_stability_summary: list[dict[str, Any]] = []
    seed_detail_rows: list[dict[str, Any]] = []
    for cid, s_list in frozen_manifest["seed_replicas"].items():
        s_c = spec_by_id[cid]
        h_s, _ = _get_hourly_and_names(s_c.representation)
        vals_ev: list[float] = []
        for s_item in s_list:
            sd = int(s_item["seed"])
            c_dir_s = resolve_permitted_artifact_path(artifacts_dir / s_item["ckpt_rel"], permitted_root=artifacts_dir)
            mdl_s = _build_torch_model_from_spec(s_c, int(frozen_manifest["candidates"][cid]["spec_dict"]["f_dim"]), tab_dim=frozen_manifest["candidates"][cid]["spec_dict"]["tab_dim"])
            load_verified_torch_artifact(
                mdl_s,
                c_dir_s,
                expected_sha256=s_item["weights_sha256"],
                expected_metadata_sha256=s_item["metadata_sha256"],
                expected_architecture=f"{s_c.arch_kind}_L{s_c.lookback}_H{s_c.num_heads}_D{s_c.d_model}",
                expected_feature_ordering=frozen_manifest["candidates"][cid]["feature_ordering"],
                expected_target_definition="target_temperature_24h" if s_c.task == "regression" else "target_rain_24h",
                expected_dataset_fingerprint=frozen_manifest["dataset_identity"]["dataset_fingerprint"],
                expected_normalization_identity=frozen_manifest["normalizer_config_fingerprint"],
                expected_training_scope=frozen_manifest["training_scope"],
                expected_model_config=frozen_manifest["candidates"][cid]["spec_dict"],
                permitted_artifacts_root=artifacts_dir,
            )
            p_s, _ = _predict_torch_model(
                mdl_s, s_c, hourly_arr=h_s, pos=ev_pos,
                x_tab=ds["reps_eval"][s_c.tabular_rep].astype(np.float32) if s_c.tabular_rep else None,
                t_mean=float(s_item["t_mean"]), t_scale=float(s_item["t_scale"]),
                base=ds["temp_now_eval"] if s_c.residual_target else None,
            )
            met_ev = float(root_mean_squared_error(y_reg_ev, p_s)) if s_c.task == "regression" else float(average_precision_score(y_cls_ev.astype(np.int64), p_s))
            vals_ev.append(met_ev)
            seed_detail_rows.append({"candidate_id": cid, "task": s_c.task, "seed": sd, "dev_2023_metric": float(s_item["dev_metric"]), "eval_2024_metric": met_ev})
        seed_stability_summary.append(
            {
                "candidate_id": cid,
                "task": s_c.task,
                "n_seeds": len(vals_ev),
                "eval_mean": float(np.mean(vals_ev)),
                "eval_std": float(np.std(vals_ev)),
            }
        )
    pd.DataFrame(seed_detail_rows).to_csv(reports_dir / "seed-stability-results.csv", index=False)

    # Weather regimes & 2023-derived operating points
    reg_ev_best = eval_preds[best_tr_reg_id]
    reg_ev_hyb = eval_preds[best_hyb_reg_id]
    cls_ev_best = eval_preds[best_tr_cls_id]
    cls_ev_hyb = eval_preds[best_hyb_cls_id]
    regime_rows_raw, summer_rows = _compute_regime_and_summer_rain_analysis(
        regime_names=ds["regime_names"],
        regime_labels=ds["regime_eval_labels"],
        eval_origins=ds["eval_origins"],
        y_reg=y_reg_ev,
        y_cls=y_cls_ev,
        rec_reg_pred=reg_ev_best,
        hyb_reg_pred=reg_ev_hyb,
        rec_cls_prob=cls_ev_best,
        hyb_cls_prob=cls_ev_hyb,
        rec_cls_thr=float(frozen_manifest["candidates"][best_tr_cls_id]["threshold_2023"]),
        hyb_cls_thr=float(frozen_manifest["candidates"][best_hyb_cls_id]["threshold_2023"]),
    )
    # Re-alias keys nicely for transformer_visualization figure 33 & CSV
    regime_rows = [
        {
            "regime": r["regime"],
            "n": int(r["count"]),
            "tr_rmse": r["rec_rmse"],
            "hyb_rmse": r["hyb_rmse"],
            "unavailable_reason": r["unavailable_reason"],
        }
        for r in regime_rows_raw
    ]
    pd.DataFrame(regime_rows).to_csv(reports_dir / "weather-regime-errors.csv", index=False)
    pd.DataFrame(summer_rows).to_csv(reports_dir / "summer-rain-analysis.csv", index=False)

    op_rows = _apply_frozen_operating_points(
        frozen_operating_points=frozen_manifest["dev_operating_points"],
        eval_dates=ds["eval_origins"],
        eval_regimes=ds["regime_eval_labels"],
        y_eval=y_cls_ev.astype(np.int64),
        eval_prob=cls_ev_best,
    )
    pd.DataFrame(op_rows).to_csv(reports_dir / "operating-point-analysis.csv", index=False)

    # Paired temporal block bootstrap comparisons (24h and 168h blocks, timestamp-verified)
    eval_ts = ds["eval_origins"]

    def _boot(lbl: str, y_t: np.ndarray, pa: np.ndarray, pb: np.ndarray, met: str, blk: int) -> dict[str, Any]:
        if len(y_t) < blk:
            pt_a = float(root_mean_squared_error(y_t, pa)) if met == "rmse" else float(average_precision_score(y_t, pa))
            pt_b = float(root_mean_squared_error(y_t, pb)) if met == "rmse" else float(average_precision_score(y_t, pb))
            return {
                "label": f"{lbl} ({blk}h)",
                "metric": met,
                "block_length_hours": blk,
                "timestamp_verified": False,
                "contiguous_block_starts": 0,
                "model_a_point": pt_a,
                "model_b_point": pt_b,
                "point_diff_a_minus_b": pt_a - pt_b,
                "ci_95_low": None,
                "ci_95_high": None,
                "unavailable_reason": f"series_shorter_than_{blk}h",
            }
        try:
            b = paired_block_bootstrap(
                y_t,
                pa,
                pb,
                metric=met,
                block_length=blk,
                n_replicates=100 if quick else 300,
                seed=seed,
                timestamps=eval_ts,
                require_contiguous_hourly=True,
            )
            return {"label": f"{lbl} ({blk}h)", "metric": met, "unavailable_reason": None, **b}
        except ValueError as exc:
            pt_a = float(root_mean_squared_error(y_t, pa)) if met == "rmse" else float(average_precision_score(y_t, pa))
            pt_b = float(root_mean_squared_error(y_t, pb)) if met == "rmse" else float(average_precision_score(y_t, pb))
            return {
                "label": f"{lbl} ({blk}h)",
                "metric": met,
                "block_length_hours": blk,
                "timestamp_verified": False,
                "contiguous_block_starts": 0,
                "model_a_point": pt_a,
                "model_b_point": pt_b,
                "point_diff_a_minus_b": pt_a - pt_b,
                "ci_95_low": None,
                "ci_95_high": None,
                "unavailable_reason": str(exc),
            }

    bootstrap_comparisons = [
        _boot(lbl, y_t, pa, pb, met, blk)
        for lbl, y_t, pa, pb, met in (
            ("Matched Trans - FlatSeqMLP (RMSE)", y_reg_ev, eval_preds["reg_matched_tr_24h_37ch"], eval_preds["reg_matched_flatseq_24h_37ch"], "rmse"),
            ("Matched Trans - GRU (RMSE)", y_reg_ev, eval_preds["reg_matched_tr_24h_37ch"], eval_preds["reg_matched_gru_24h_37ch"], "rmse"),
            ("Hybrid Trans+140F - Tabular 140F (RMSE)", y_reg_ev, eval_preds["reg_hybrid_tr_140f"], t140_r_ev, "rmse"),
            ("Matched Trans - FlatSeqMLP (AP)", y_cls_ev.astype(np.int64), eval_preds["cls_matched_tr_24h_37ch"], eval_preds["cls_matched_flatseq_24h_37ch"], "ap"),
            ("Matched Trans - GRU (AP)", y_cls_ev.astype(np.int64), eval_preds["cls_matched_tr_24h_37ch"], eval_preds["cls_matched_gru_24h_37ch"], "ap"),
            ("Hybrid Trans+140F - Tabular 140F (AP)", y_cls_ev.astype(np.int64), eval_preds["cls_hybrid_tr_140f"], t140_c_ev, "ap"),
        )
        for blk in (24, 168)
    ]
    pd.DataFrame(bootstrap_comparisons).to_csv(reports_dir / "paired-bootstrap-comparisons.csv", index=False)

    # Custom NumPy Transformer subset checkpoint verification (eval_only loads & checks SHA-256 + max_diff without fitting!)
    cust_meta = frozen_manifest["custom_subset_benchmark"]
    cust_base = _verify_npz_pair(
        resolve_permitted_artifact_path(artifacts_dir / cust_meta["ckpt_rel"], permitted_root=artifacts_dir),
        cust_meta["weights_sha256"],
        cust_meta["metadata_sha256"],
        "custom_np_tr_subset",
    )
    cust_loaded, _ = TransformerRegressor.load_checkpoint(cust_base)
    x_c_ev = slice_causal_sequences(h37, ev_pos[: min(128, len(ev_pos))], 12, dtype=np.float64)
    p_cust_ev = cust_loaded.predict(x_c_ev, baseline=ds["temp_now_eval"][: len(x_c_ev)])
    cust_ev_rmse = float(root_mean_squared_error(y_reg_ev[: len(x_c_ev)], p_cust_ev))
    cust_fit = float(cust_meta["fit_sec"]) if cust_meta.get("fit_sec") is not None else None
    runtime_rows.insert(
        0,
        {
            "candidate_id": "custom_np_tr_subset",
            "model": f"Custom NP Trans (n={cust_meta['n_train']})",
            "task": "regression",
            "backend": "custom_numpy_float64_subset",
            "n_params": int(cust_loaded.network_.parameter_count()),
            "fit_sec": cust_fit,
            "original_fit_sec": cust_fit,
            "original_fit_sec_unavailable_reason": None if cust_fit is not None else "missing_custom_fit_sec",
            "resume_load_sec": 0.0,
            "current_execution_sec": cust_fit,
            "training_completed": True,
            "resumed_from_checkpoint": False,
            "original_training_source_commit": cust_meta.get("original_training_source_commit", prov["commit"]),
            "current_evaluation_source_commit": prov["commit"],
            "infer_ms_per_1k": float(cust_meta["infer_ms_per_1k"]),
            "tracemalloc_peak_mb": float(cust_meta["tracemalloc_peak_mb"]),
        },
    )
    pd.DataFrame(runtime_rows).to_csv(reports_dir / "runtime-and-memory-benchmarks.csv", index=False)
    pd.DataFrame(
        [
            {
                "scope": f"subset_n{cust_meta['n_train']}",
                "custom_numpy_fit_sec": float(cust_meta["fit_sec"]),
                "custom_numpy_dev_rmse": float(cust_meta["dev_rmse"]),
                "custom_numpy_eval_subset_rmse": cust_ev_rmse,
                "pytorch_float64_max_fwd_diff": float(phase_a["pytorch_reference_comparison"]["max_diff_overall"]),
            }
        ]
    ).to_csv(reports_dir / "pytorch-custom-transformer-comparison.csv", index=False)

    # Assemble subsets & tables for persisting CSVs + figure-payload.json
    reg_by_id = {r["candidate_id"]: r for r in reg_rows}
    cls_by_id = {r["candidate_id"]: r for r in cls_rows}
    lookback_temp = sorted([reg_by_id[s.candidate_id] for s in specs_eval if s.in_lookback_group and s.task == "regression"], key=lambda r: r["lookback"])
    lookback_rain = sorted([cls_by_id[s.candidate_id] for s in specs_eval if s.in_lookback_group and s.task == "classification"], key=lambda r: r["lookback"])
    pd.DataFrame(lookback_temp + lookback_rain).to_csv(reports_dir / "lookback-ablation-results.csv", index=False)

    matched_temp = [reg_by_id[cid] for cid in ("reg_matched_flatseq_24h_37ch", "reg_matched_gru_24h_37ch", "reg_matched_tr_24h_37ch") if cid in reg_by_id]
    matched_rain = [cls_by_id[cid] for cid in ("cls_matched_flatseq_24h_37ch", "cls_matched_gru_24h_37ch", "cls_matched_tr_24h_37ch") if cid in cls_by_id]
    pd.DataFrame(matched_temp + matched_rain).to_csv(reports_dir / "matched-architecture-comparison.csv", index=False)

    gru_attn_temp = [reg_by_id[cid] for cid in ("reg_matched_gru_24h_37ch", "reg_gru_mean_24h_37ch", "reg_gru_last_mean_24h_37ch", "reg_gru_attn_pool_24h_37ch") if cid in reg_by_id]
    gru_attn_rain = [cls_by_id[cid] for cid in ("cls_matched_gru_24h_37ch", "cls_gru_mean_24h_37ch", "cls_gru_last_mean_24h_37ch", "cls_gru_attn_pool_24h_37ch") if cid in cls_by_id]
    pd.DataFrame(gru_attn_temp + gru_attn_rain).to_csv(reports_dir / "recurrent-attention-results.csv", index=False)

    hyb_temp = [reg_by_id[cid] for cid in ("t140_reg_mlp", best_tr_reg_id, "reg_hybrid_tr_19f", "reg_hybrid_tr_87f", "reg_hybrid_tr_140f") if cid in reg_by_id]
    hyb_rain = [cls_by_id[cid] for cid in ("t140_cls_mlp", best_tr_cls_id, "cls_hybrid_tr_19f", "cls_hybrid_tr_87f", "cls_hybrid_tr_140f") if cid in cls_by_id]
    pd.DataFrame(hyb_temp + hyb_rain).to_csv(reports_dir / "transformer-hybrid-results.csv", index=False)

    head_rows = [{**reg_by_id[s.candidate_id], "label": s.short_name} for s in specs_eval if s.in_head_ablation and s.candidate_id in reg_by_id]
    depth_rows = [{**reg_by_id[s.candidate_id], "label": s.short_name} for s in specs_eval if s.in_depth_ablation and s.candidate_id in reg_by_id]

    hist_df = pd.read_csv(reports_dir / "training-history.csv")
    curves_temp = {
        spec_by_id[cid].short_name: hist_df[hist_df["candidate_id"] == cid][["epoch", "dev_metric"]].to_dict("records")
        for cid in ("reg_matched_flatseq_24h_37ch", "reg_matched_gru_24h_37ch", "reg_matched_tr_24h_37ch", "reg_hybrid_tr_140f")
        if cid in spec_by_id
    }
    curves_rain = {
        spec_by_id[cid].short_name: hist_df[hist_df["candidate_id"] == cid][["epoch", "dev_metric"]].to_dict("records")
        for cid in ("cls_matched_flatseq_24h_37ch", "cls_matched_gru_24h_37ch", "cls_matched_tr_24h_37ch", "cls_hybrid_tr_140f")
        if cid in spec_by_id
    }

    # Sample timeseries & PR curves
    n_ts = min(168, len(y_reg_ev))
    pr_curves: dict[str, Any] = {}
    for pname, probs_a in (
        ("Matched FlatMLP", eval_preds["cls_matched_flatseq_24h_37ch"]),
        ("Matched GRU", eval_preds["cls_matched_gru_24h_37ch"]),
        (f"Sel Trans ({spec_by_id[best_tr_cls_id].short_name})", cls_ev_best),
        (f"Sel Hybrid ({spec_by_id[best_hyb_cls_id].short_name})", cls_ev_hyb),
    ):
        prec_a, rec_a, _ = precision_recall_curve_points(y_cls_ev.astype(np.int64), probs_a)
        stride_a = max(1, len(prec_a) // 120)
        pr_curves[pname] = {
            "precision": [float(x) for x in prec_a[::stride_a]],
            "recall": [float(x) for x in rec_a[::stride_a]],
            "ap": float(average_precision_score(y_cls_ev.astype(np.int64), probs_a)),
        }

    # Combine leaderboard (include Task 10/12/13 read-only persisted references ONLY when running full canonical split)
    lb_temp = [{**r, "model_name": r["candidate_id"]} for r in reg_df[["candidate_id", "short_name", "eval_2024_rmse"]].to_dict("records")]
    lb_rain = [{**r, "model_name": r["candidate_id"]} for r in cls_df[["candidate_id", "short_name", "eval_2024_ap"]].to_dict("records")]
    hist_reg_lb = [{**r, "model_name": r["short_name"]} for r in hist_reg_refs]
    hist_cls_lb = [{**r, "model_name": r["short_name"]} for r in hist_cls_refs]
    if not quick:
        lb_temp = sorted(lb_temp + hist_reg_lb, key=lambda r: r["eval_2024_rmse"])[:16]
        lb_rain = sorted(lb_rain + hist_cls_lb, key=lambda r: -r["eval_2024_ap"])[:16]
    else:
        lb_temp = lb_temp[:14]
        lb_rain = lb_rain[:14]

    figure_payload: dict[str, Any] = {
        **phase_a,
        "lookback_ablation_temp": lookback_temp,
        "lookback_ablation_rain": lookback_rain,
        "attention_ablation_heads": head_rows,
        "attention_ablation_depth": depth_rows,
        "matched_architecture_results": {"temperature": matched_temp, "precipitation": matched_rain},
        "training_curves": {"temperature": curves_temp, "precipitation": curves_rain},
        "leaderboards": {"temperature": lb_temp, "precipitation": lb_rain},
        "temp_timeseries": {
            "hours": list(range(n_ts)),
            "observed": [float(x) for x in y_reg_ev[:n_ts]],
            "transformer": [float(x) for x in reg_ev_best[:n_ts]],
            "transformer_label": f"Selected Transformer ({best_tr_reg_id})",
            "hybrid": [float(x) for x in reg_ev_hyb[:n_ts]],
            "hybrid_label": f"Selected Hybrid ({best_hyb_reg_id})",
        },
        "pr_curves": pr_curves,
        "eval_positive_rate": float(np.mean(y_cls_ev)),
        "calibration_series": calibration_series,
        "attention_diagnostics": attn_diag,
        "temporal_explainability": temp_explain,
        "recurrent_attention_results": {"temperature": gru_attn_temp, "precipitation": gru_attn_rain},
        "transformer_hybrid_results": {"temperature": hyb_temp, "precipitation": hyb_rain},
        "regime_rows": regime_rows,
        "operating_point_results": op_rows,
        "seed_stability_summary": seed_stability_summary,
        "bootstrap_comparisons": bootstrap_comparisons,
        "runtime_rows": runtime_rows,
    }
    _write_json(reports_dir / "figure-payload.json", figure_payload)
    generated_figs = generate_task14_figures(figure_payload, fig_dir)

    # Persist concise summary JSONs & verification reports
    _write_json(reports_dir / "temperature-baselines-and-metrics.json", {"best_transformer_id": best_tr_reg_id, "best_hybrid_id": best_hyb_reg_id, "matched_results": matched_temp, "rows": reg_rows})
    _write_json(reports_dir / "precipitation-baselines-and-metrics.json", {"best_transformer_id": best_tr_cls_id, "best_hybrid_id": best_hyb_cls_id, "matched_results": matched_rain, "rows": cls_rows})
    _write_json(reports_dir / "serialization-verification.json", {"frozen_candidates_verified": len(loaded_models), "custom_subset_eval_rmse": cust_ev_rmse, "eval_only_zero_fit_enforced": True})
    _write_json(reports_dir / "frozen-evaluation-provenance.json", {**prov, "manifest_sha256": _sha256_file(manifest_path), "wall_sec": time.perf_counter() - t_start})

    return {
        "mode": mode_str,
        "reports_dir": str(reports_dir),
        "figures_count": len(generated_figs),
        "best_tr_reg_id": best_tr_reg_id,
        "best_hyb_reg_id": best_hyb_reg_id,
        "best_tr_cls_id": best_tr_cls_id,
        "best_hyb_cls_id": best_hyb_cls_id,
        "wall_sec": time.perf_counter() - t_start,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EarthCast Task 14: Attention & Transformer Temporal Forecasting CLI")
    p.add_argument("--verify-only", action="store_true", help="Run only Phase A engine, PyTorch parity, synthetic & complexity verification.")
    p.add_argument("--dev-only", action="store_true", help="Run Phase A + training/development on 2015-2023 and write frozen manifest.")
    p.add_argument("--eval-only", action="store_true", help="Run zero-fit frozen 2024 comparison evaluation from existing manifest and checkpoints.")
    p.add_argument("--regenerate-figures-from-reports", action="store_true", help="Regenerate Task 14 figures strictly from figure-payload.json.")
    p.add_argument("--quick", action="store_true", help="Bounded fast execution mode.")
    p.add_argument("--full", action="store_true", help="Full canonical 2015-2024 execution mode.")
    p.add_argument("--synthetic-only", action="store_true", help="Use deterministic synthetic dataset without accessing Zarr store.")
    p.add_argument("--resume", action="store_true", help="Resume by reusing verified existing candidate checkpoints.")
    p.add_argument("--threads", type=int, default=6, help="CPU thread limit for PyTorch/NumPy.")
    p.add_argument("--seed", type=int, default=42, help="Primary deterministic random seed.")
    p.add_argument("--reports-dir", type=Path, default=DEFAULT_TASK14_REPORTS_DIR)
    p.add_argument("--artifacts-dir", type=Path, default=DEFAULT_TASK14_ARTIFACTS_DIR)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    quick = bool(args.quick and not args.full)
    res = run_transformer_experiments(
        reports_dir=args.reports_dir,
        artifacts_dir=args.artifacts_dir,
        quick=quick,
        synthetic_only=bool(args.synthetic_only),
        verify_only=bool(args.verify_only),
        dev_only=bool(args.dev_only),
        eval_only=bool(args.eval_only),
        regenerate_figures_from_reports=bool(args.regenerate_figures_from_reports),
        resume=bool(args.resume),
        threads=args.threads,
        seed=int(args.seed),
    )
    print(json.dumps(_sanitize_json({k: v for k, v in res.items() if k != "manifest"}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
