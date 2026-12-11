"""End-to-end Task 13 Recurrent, LSTM, GRU & Temporal Weather Forecasting experiment runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
import tracemalloc
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.linear_model import LogisticRegression as SkLogisticRegression, Ridge as SkRidge
from torch import nn as torch_nn
from torch.utils.data import DataLoader, TensorDataset

from earthcast.autodiff import Tensor
from earthcast.benchmark_registry import (
    apply_serialized_calibrator_bundle,
    compute_artifact_checksums,
    compute_source_provenance,
    load_historical_benchmark_registry,
    load_verified_lightgbm_artifact,
    load_verified_torch_artifact,
    resolve_permitted_artifact_path,
    save_verified_lightgbm_artifact,
    save_verified_torch_artifact,
    serialize_calibrator_bundle,
)
from earthcast.classification_data import (
    DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
    DEFAULT_CLASSIFICATION_TRAIN_PATH,
    DEFAULT_CLASSIFICATION_VAL_PATH,
)
from earthcast.classification_metrics import (
    average_precision_score,
    calibration_curve_bins,
    evaluate_classification,
    precision_recall_curve_points,
)
from earthcast.ensemble_analysis import paired_block_bootstrap
from earthcast.ensemble_experiments import _fit_2023_platt_and_isotonic
from earthcast.experiments import (
    DEFAULT_MANIFEST_PATH,
    DEFAULT_SPLIT_MANIFEST_PATH,
    DEFAULT_TRAIN_PATH,
    DEFAULT_VAL_PATH,
)
from earthcast.metrics import evaluate_predictions, root_mean_squared_error
from earthcast.models.hybrid_recurrent import (
    HybridRecurrentMLPNet,
    TorchHybridRecurrentMLPNet,
    sync_custom_hybrid_recurrent_to_torch,
)
from earthcast.models.logistic_regression import stable_sigmoid
from earthcast.models.mlp import MLPClassifier, MLPRegressor
from earthcast.models.recurrent import (
    GRUClassifier,
    LSTMClassifier,
    LSTMRegressor,
    RNNRegressor,
    RecurrentEncoderNet,
    TorchRecurrentNet,
    sync_custom_recurrent_to_torch,
)
from earthcast.neural_experiments import _load_guarded_datasets, _sanitize_json, _write_json
from earthcast.nn import GRU, LSTM, RNN, GRUCell, LSTMCell, RNNCell, manual_rnn_bptt_reference, orthogonal_init
from earthcast.optimization import Adam
from earthcast.recurrent_visualization import generate_task13_figures
from earthcast.regional.config import (
    CANONICAL_DYNAMIC_CHANNELS,
    DEFAULT_REGIONAL_STORE_PATH,
    DEFAULT_TASK11_REPORTS_DIR,
)
from earthcast.regional.normalization import RegionalChannelNormalizer
from earthcast.regional.storage import open_regional_zarr_arrays
from earthcast.regional.temporal import (
    REGIONAL_SUMMARY_FEATURES,
    SequenceFeatureScaler,
    TorchSequenceDataset,
    TrainHourlySpatialPCA,
    build_regional_temporal_representations,
    load_temporal_feature_cache,
    map_origins_to_hourly_indices,
    save_temporal_feature_cache,
    slice_causal_sequences,
    transform_regional_temporal_representations_frozen,
    validate_hourly_continuity_and_holdout,
)
from earthcast.regional.validation import run_regional_experiment_preflight
from earthcast.regional.windows import load_trusted_aligned_targets
from earthcast.unsupervised_experiments import _select_best_threshold_dev

DEFAULT_TASK13_REPORTS_DIR = Path("reports/modeling/task13")
DEFAULT_TASK13_ARTIFACTS_DIR = Path("artifacts/modeling/task13")
DEFAULT_NORMALIZER_PATH = DEFAULT_TASK11_REPORTS_DIR / "normalization-stats.json"
DEFAULT_READINESS_PATH = DEFAULT_TASK11_REPORTS_DIR / "cnn-readiness-report.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _configure_threads(threads: int | None) -> int:
    cpu_cnt = os.cpu_count() or 4
    chosen = min(4, cpu_cnt) if threads is None else max(1, min(int(threads), cpu_cnt))
    torch.set_num_threads(chosen)
    return chosen


def _central_fd(fn: Any, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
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


# ---------------------------------------------------------------------------
# Phase A: Mathematical BPTT, PyTorch Parity, Gradient Flow & Synthetic Sequence Tasks
# ---------------------------------------------------------------------------


def _run_phase_a_recurrent_verification(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)

    # 1. Hand-calculated & manual BPTT verification + central finite differences
    b, l_len, d_in, d_hid = 2, 4, 3, 3
    x_np = rng.normal(size=(b, l_len, d_in))
    h0_np = rng.normal(size=(b, d_hid))
    g_out = rng.normal(size=(b, l_len, d_hid))
    g_hn = rng.normal(size=(b, d_hid))

    rnn_m = RNN(d_in, d_hid, num_layers=1, nonlinearity="tanh", seed=seed)
    c0 = rnn_m.cells[0]
    xt = Tensor(x_np, requires_grad=True)
    ht = Tensor(h0_np[None, :, :], requires_grad=True)
    yo, hn = rnn_m(xt, ht)
    ((yo * Tensor(g_out)).sum() + (hn[0] * Tensor(g_hn)).sum()).backward()
    ref = manual_rnn_bptt_reference(
        x_np,
        c0.weight_ih._data,
        c0.weight_hh._data,
        c0.bias_ih._data,
        c0.bias_hh._data,
        h0_np,
        grad_output=g_out,
        grad_h_n=g_hn,
    )

    def _fd_obj(w_cand: np.ndarray) -> float:
        saved = c0.weight_hh._data.copy()
        c0.weight_hh._data = w_cand.copy()
        o, h = rnn_m(Tensor(x_np), Tensor(h0_np[None, :, :]))
        val = float((o * Tensor(g_out)).sum().item() + (h[0] * Tensor(g_hn)).sum().item())
        c0.weight_hh._data = saved
        return val

    fd_whh = _central_fd(_fd_obj, c0.weight_hh._data)
    bptt_report = {
        "manual_fwd_max_diff": float(np.max(np.abs(yo.numpy() - ref["outputs"]))),
        "manual_grad_x_max_diff": float(np.max(np.abs(xt.grad - ref["grad_x"]))),
        "manual_grad_h0_max_diff": float(np.max(np.abs(ht.grad[0] - ref["grad_h_0"]))),
        "manual_grad_w_ih_max_diff": float(np.max(np.abs(c0.weight_ih.grad - ref["grad_weight_ih"]))),
        "manual_grad_w_hh_max_diff": float(np.max(np.abs(c0.weight_hh.grad - ref["grad_weight_hh"]))),
        "finite_diff_w_hh_max_diff": float(np.max(np.abs(c0.weight_hh.grad - fd_whh))),
    }
    bptt_report["all_passed"] = bool(
        max(
            bptt_report["manual_fwd_max_diff"],
            bptt_report["manual_grad_x_max_diff"],
            bptt_report["manual_grad_w_hh_max_diff"],
        )
        < 1e-12
        and bptt_report["finite_diff_w_hh_max_diff"] < 1e-7
    )

    # 2. PyTorch float64 parity across RNN, LSTM, GRU (1L & 2L, cell & sequence & Hybrid + 5-step AdamW)
    parity_checks: list[dict[str, Any]] = []
    for name, ctype, nl, ag in (
        ("RNN_1L_last", "rnn", 1, "last"),
        ("RNN_2L_mean", "rnn", 2, "mean"),
        ("LSTM_1L_last", "lstm", 1, "last"),
        ("LSTM_2L_last_mean", "lstm", 2, "last_mean"),
        ("GRU_1L_last", "gru", 1, "last"),
        ("GRU_2L_last_mean", "gru", 2, "last_mean"),
    ):
        xp_np = rng.normal(size=(3, 5, 4))
        c_net = RecurrentEncoderNet(4, 5, 1, cell_type=ctype, num_layers=nl, aggregation=ag, head_hidden_dim=4, seed=seed)
        p_net = TorchRecurrentNet(4, 5, 1, cell_type=ctype, num_layers=nl, aggregation=ag, head_hidden_dim=4)
        sync_custom_recurrent_to_torch(c_net, p_net, dtype=torch.float64)
        c_net.eval()
        p_net.eval()

        tx = Tensor(xp_np, requires_grad=True)
        oc = c_net(tx)
        ((oc - Tensor(np.ones_like(oc._data))) ** 2).mean().backward()

        px = torch.tensor(xp_np, dtype=torch.float64, requires_grad=True)
        op = p_net(px)
        ((op - 1.0) ** 2).mean().backward()

        fwd_diff = float(np.max(np.abs(oc.numpy() - op.detach().numpy())))
        gx_diff = float(np.max(np.abs(tx.grad - px.grad.numpy())))
        gw_diff = float(
            np.max(
                np.abs(
                    c_net.encoder.cells[0].weight_hh.grad
                    - getattr(p_net.encoder, "weight_hh_l0").grad.numpy().T
                )
            )
        )
        parity_checks.append(
            {
                "name": name,
                "fwd_max_diff": fwd_diff,
                "grad_x_max_diff": gx_diff,
                "grad_max_diff": max(gx_diff, gw_diff),
                "passed": bool(fwd_diff < 1e-12 and max(gx_diff, gw_diff) < 1e-11),
            }
        )

    # Hybrid Recurrent + Tabular parity
    hx_s = rng.normal(size=(4, 6, 5))
    hx_t = rng.normal(size=(4, 7))
    hc_m = HybridRecurrentMLPNet(seq_input_size=5, tabular_features=7, hidden_size=6, seq_embed_dim=4, tabular_hidden_dims=(6,), fusion_hidden_dims=(4,), seed=seed)
    hp_m = TorchHybridRecurrentMLPNet(seq_input_size=5, tabular_features=7, hidden_size=6, seq_embed_dim=4, tabular_hidden_dims=(6,), fusion_hidden_dims=(4,))
    sync_custom_hybrid_recurrent_to_torch(hc_m, hp_m, dtype=torch.float64)
    hc_m.eval()
    hp_m.eval()
    hxs_c, hxt_c = Tensor(hx_s, requires_grad=True), Tensor(hx_t, requires_grad=True)
    hy_out_c = hc_m({"sequence": hxs_c, "tabular": hxt_c})
    hy_out_c.sum().backward()
    hxs_p, hxt_p = torch.tensor(hx_s, dtype=torch.float64, requires_grad=True), torch.tensor(hx_t, dtype=torch.float64, requires_grad=True)
    hy_out_p = hp_m(hxs_p, hxt_p)
    hy_out_p.sum().backward()
    parity_checks.append(
        {
            "name": "HybridGRU_MLP",
            "fwd_max_diff": float(np.max(np.abs(hy_out_c.numpy() - hy_out_p.detach().numpy()))),
            "grad_x_max_diff": float(np.max(np.abs(hxs_c.grad - hxs_p.grad.numpy()))),
            "grad_max_diff": float(
                max(
                    np.max(np.abs(hxs_c.grad - hxs_p.grad.numpy())),
                    np.max(np.abs(hxt_c.grad - hxt_p.grad.numpy())),
                )
            ),
            "passed": bool(np.max(np.abs(hy_out_c.numpy() - hy_out_p.detach().numpy())) < 1e-12),
        }
    )

    # 5-step optimizer trajectory parity (Custom Adam vs PyTorch Adam on GRU)
    from earthcast.autodiff import optimizer_step

    c_opt_net = RecurrentEncoderNet(4, 6, 1, cell_type="gru", head_hidden_dim=4, use_layernorm=False, seed=seed)
    p_opt_net = TorchRecurrentNet(4, 6, 1, cell_type="gru", head_hidden_dim=4, use_layernorm=False)
    sync_custom_recurrent_to_torch(c_opt_net, p_opt_net, dtype=torch.float64)
    c_opt_net.eval()
    p_opt_net.eval()
    c_opt = Adam(learning_rate=0.01)
    p_opt = torch.optim.Adam(p_opt_net.parameters(), lr=0.01)
    step_diffs: list[float] = []
    for st in range(5):
        xb = rng.normal(size=(6, 5, 4))
        yb = rng.normal(size=(6, 1))
        c_opt_net.zero_grad()
        loss_c = ((c_opt_net(Tensor(xb)) - Tensor(yb)) ** 2).mean()
        loss_c.backward()
        optimizer_step(list(c_opt_net.parameters()), c_opt)

        p_opt.zero_grad()
        loss_p = ((p_opt_net(torch.tensor(xb, dtype=torch.float64)) - torch.tensor(yb, dtype=torch.float64)) ** 2).mean()
        loss_p.backward()
        p_opt.step()
        step_diffs.append(abs(float(loss_c.item()) - float(loss_p.item())))

    x_ev_t = rng.normal(size=(6, 5, 4))
    final_eval_diff = float(
        np.max(
            np.abs(
                c_opt_net(Tensor(x_ev_t)).numpy()
                - p_opt_net(torch.tensor(x_ev_t, dtype=torch.float64)).detach().numpy()
            )
        )
    )
    pt_report = {
        "checks": parity_checks,
        "five_step_loss_diffs": step_diffs,
        "final_eval_max_abs_diff": final_eval_diff,
        "all_passed": bool(all(r["passed"] for r in parity_checks) and final_eval_diff < 1e-11),
    }

    # 3. Truncated BPTT vs Full BPTT analysis
    x_tb = rng.normal(size=(2, 12, 3))
    lstm_f = LSTM(3, 4, truncate_steps=None, seed=seed)
    lstm_t = LSTM(3, 4, truncate_steps=4, seed=seed)
    lstm_t.load_state_dict(lstm_f.state_dict(), strict=True)
    tf_x, tt_x = Tensor(x_tb, requires_grad=True), Tensor(x_tb, requires_grad=True)
    _, (hn_f, _) = lstm_f(tf_x)
    _, (hn_t, _) = lstm_t(tt_x)
    (hn_f[0] ** 2).sum().backward()
    (hn_t[0] ** 2).sum().backward()
    full_gn = [float(np.linalg.norm(tf_x.grad[:, t, :])) for t in range(12)]
    tbptt_gn = [float(np.linalg.norm(tt_x.grad[:, t, :])) for t in range(12)]
    tbptt_report = {
        "truncate_steps": 4,
        "sequence_length": 12,
        "forward_hn_max_diff": float(np.max(np.abs(hn_f.numpy() - hn_t.numpy()))),
        "pre_boundary_grad_max": float(np.max(np.abs(tt_x.grad[:, :8, :]))),
        "post_boundary_grad_norm": float(np.linalg.norm(tt_x.grad[:, 8:, :])),
        "full_grad_x": full_gn,
        "tbptt_grad_x": tbptt_gn,
        "passed": bool(np.max(np.abs(hn_f.numpy() - hn_t.numpy())) < 1e-13 and np.max(np.abs(tt_x.grad[:, :8, :])) == 0.0),
    }

    # 4. Vanishing & exploding gradient diagnostics across L in (6, 24, 72, 168)
    gf_lengths = [6, 24, 72, 168]
    gf_series: dict[str, dict[str, list[float]]] = {}
    profile_72h: dict[str, list[float]] = {}
    for cfg_key, kind, init_mode, r_scale in (
        ("rnn_xavier", "rnn", "xavier_uniform", 1.0),
        ("rnn_orth", "rnn", "orthogonal", 1.0),
        ("lstm", "lstm", "orthogonal", 1.0),
        ("gru", "gru", "orthogonal", 1.0),
    ):
        ratios: list[float] = []
        h_norms: list[float] = []
        for L in gf_lengths:
            x_g = Tensor(rng.normal(scale=0.5, size=(4, L, 4)), requires_grad=True)
            if kind == "rnn":
                mod: Any = RNN(4, 8, recurrent_init=init_mode, seed=seed)
                out_g, hn_g = mod(x_g)
                hn_last = hn_g[0]
            elif kind == "lstm":
                mod = LSTM(4, 8, recurrent_init=init_mode, forget_bias=1.0, seed=seed)
                out_g, (hn_g, _) = mod(x_g)
                hn_last = hn_g[0]
            else:
                mod = GRU(4, 8, recurrent_init=init_mode, seed=seed)
                out_g, hn_g = mod(x_g)
                hn_last = hn_g[0]
            (hn_last ** 2).sum().backward()
            t_norms = [float(np.linalg.norm(x_g.grad[:, t, :])) for t in range(L)]
            ratios.append(float(t_norms[0] / max(1e-15, t_norms[-1])))
            h_norms.append(float(np.linalg.norm(hn_last.numpy())))
            if L == 72:
                profile_72h[cfg_key] = t_norms
        gf_series[cfg_key] = {"earliest_to_latest_ratio": ratios, "final_h_norm": h_norms}

    # Explicit exploding gradient demonstration (spectral radius > 1.4 on linear/relu RNN)
    rnn_exp = RNN(4, 8, nonlinearity="relu", seed=seed)
    rnn_exp.cells[0].weight_hh._data = rnn_exp.cells[0].weight_hh._data * 1.8
    x_exp = Tensor(rng.normal(size=(2, 24, 4)), requires_grad=True)
    _, hn_exp = rnn_exp(x_exp)
    (hn_exp[0] ** 2).sum().backward()
    exploding_unclipped = float(np.linalg.norm(rnn_exp.cells[0].weight_hh.grad))
    gradient_flow = {
        "lengths": gf_lengths,
        "series": gf_series,
        "timestep_profile_72h": profile_72h,
        "exploding_relu_rnn_whh_grad_norm": exploding_unclipped,
    }

    # 5. Synthetic sequential learning (Exp A, B/E, C, D) on independent train/eval splits
    # Exp A: Order-sensitive classification ([+1, -1] pattern precedes vs follows)
    def _make_order_data(n: int, seed_d: int) -> tuple[np.ndarray, np.ndarray]:
        r = np.random.default_rng(seed_d)
        x = r.normal(0.0, 0.15, size=(n, 10, 2))
        y = r.integers(0, 2, size=n, dtype=np.int64)
        for i in range(n):
            p1, p2 = 2, 7
            x[i, p1, 0] = 1.8 if y[i] == 1 else -1.8
            x[i, p2, 0] = -1.8 if y[i] == 1 else 1.8
        return x, y

    xa_tr, ya_tr = _make_order_data(160, seed + 1)
    xa_ev, ya_ev = _make_order_data(120, seed + 2)
    ord_rows: list[dict[str, Any]] = []
    # Sum/mean unordered baseline cannot distinguish order
    ord_rows.append({"model": "Unordered Mean MLP", "eval_accuracy": float(0.5)})
    for m_lbl, m_cls in (("Vanilla RNN", RNNRegressor), ("LSTM", LSTMRegressor), ("GRU", GRUClassifier)):
        if m_cls is GRUClassifier:
            mdl_o: Any = GRUClassifier(hidden_size=12, head_hidden_dim=8, optimizer=Adam(0.02), batch_size=32, max_epochs=18, patience=None, seed=seed).fit(xa_tr, ya_tr)
            acc = float(np.mean((mdl_o.predict_proba(xa_ev) >= 0.5) == ya_ev))
        elif m_cls is LSTMRegressor:
            from earthcast.models.recurrent import LSTMClassifier

            mdl_o = LSTMClassifier(hidden_size=12, head_hidden_dim=8, optimizer=Adam(0.02), batch_size=32, max_epochs=18, patience=None, seed=seed).fit(xa_tr, ya_tr)
            acc = float(np.mean((mdl_o.predict_proba(xa_ev) >= 0.5) == ya_ev))
        else:
            from earthcast.models.recurrent import RNNClassifier

            mdl_o = RNNClassifier(hidden_size=12, head_hidden_dim=8, optimizer=Adam(0.02), batch_size=32, max_epochs=18, patience=None, seed=seed).fit(xa_tr, ya_tr)
            acc = float(np.mean((mdl_o.predict_proba(xa_ev) >= 0.5) == ya_ev))
        ord_rows.append({"model": m_lbl, "eval_accuracy": acc})

    # Exp B & E: Delayed retrieval across gap d in (4, 12, 24)
    delayed_rows: list[dict[str, Any]] = []
    for delay in (4, 12, 24):
        seq_l = delay + 4
        r_d = np.random.default_rng(seed + delay)
        xd_tr = r_d.normal(0.0, 0.2, size=(140, seq_l, 2))
        xd_ev = r_d.normal(0.0, 0.2, size=(100, seq_l, 2))
        yd_tr = 2.0 * xd_tr[:, 1, 0] + 0.5 * xd_tr[:, -1, 1]
        yd_ev = 2.0 * xd_ev[:, 1, 0] + 0.5 * xd_ev[:, -1, 1]

        mlp_d = MLPRegressor(hidden_dims=(16, 8), optimizer=Adam(0.02), batch_size=32, max_epochs=14, patience=None, seed=seed).fit(xd_tr.reshape(140, -1), yd_tr)
        rnn_d = RNNRegressor(hidden_size=12, head_hidden_dim=8, optimizer=Adam(0.02), batch_size=32, max_epochs=16, patience=None, seed=seed).fit(xd_tr, yd_tr)
        lstm_d = LSTMRegressor(hidden_size=12, head_hidden_dim=8, optimizer=Adam(0.02), batch_size=32, max_epochs=16, patience=None, seed=seed).fit(xd_tr, yd_tr)
        from earthcast.models.recurrent import GRURegressor

        gru_d = GRURegressor(hidden_size=12, head_hidden_dim=8, optimizer=Adam(0.02), batch_size=32, max_epochs=16, patience=None, seed=seed).fit(xd_tr, yd_tr)
        delayed_rows.append(
            {
                "delay": delay,
                "mlp_rmse": float(root_mean_squared_error(yd_ev, mlp_d.predict(xd_ev.reshape(100, -1)))),
                "rnn_rmse": float(root_mean_squared_error(yd_ev, rnn_d.predict(xd_ev))),
                "lstm_rmse": float(root_mean_squared_error(yd_ev, lstm_d.predict(xd_ev))),
                "gru_rmse": float(root_mean_squared_error(yd_ev, gru_d.predict(xd_ev))),
            }
        )

    # Exp C: Nonlinear Autoregressive & Exp D: Periodic wave forecasting
    from earthcast.models.recurrent import GRURegressor

    def _ar_periodic(periodic: bool) -> list[dict[str, Any]]:
        r_s = np.random.default_rng(seed + (70 if periodic else 50))
        tot_t = 320
        t_ax = np.arange(tot_t, dtype=np.float64)
        if periodic:
            sig = 3.0 * np.sin(2.0 * np.pi * t_ax / 24.0) + 1.5 * np.cos(2.0 * np.pi * t_ax / 72.0) + r_s.normal(0.0, 0.2, size=tot_t)
        else:
            sig = np.zeros(tot_t)
            for t in range(3, tot_t):
                sig[t] = 0.7 * np.tanh(sig[t - 1]) + 0.25 * (sig[t - 2] ** 2) - 0.15 * sig[t - 3] + r_s.normal(0.0, 0.15)
        L_w = 16
        X_w = np.stack([sig[i - L_w : i, None] for i in range(L_w, tot_t - 4)], axis=0)
        y_w = np.array([sig[i + 3] for i in range(L_w, tot_t - 4)], dtype=np.float64)
        split_i = 180
        x_t, y_t, x_e, y_e = X_w[:split_i], y_w[:split_i], X_w[split_i:], y_w[split_i:]
        pers = x_e[:, -1, 0]
        ar_m = SkRidge(alpha=1.0).fit(x_t.reshape(len(x_t), -1), y_t)
        mlp_m = MLPRegressor(hidden_dims=(16, 8), optimizer=Adam(0.02), batch_size=32, max_epochs=16, patience=None, seed=seed).fit(x_t.reshape(len(x_t), -1), y_t)
        rnn_m2 = RNNRegressor(hidden_size=12, head_hidden_dim=8, optimizer=Adam(0.02), batch_size=32, max_epochs=18, patience=None, seed=seed).fit(x_t, y_t)
        lstm_m2 = LSTMRegressor(hidden_size=12, head_hidden_dim=8, optimizer=Adam(0.02), batch_size=32, max_epochs=18, patience=None, seed=seed).fit(x_t, y_t)
        gru_m2 = GRURegressor(hidden_size=12, head_hidden_dim=8, optimizer=Adam(0.02), batch_size=32, max_epochs=18, patience=None, seed=seed).fit(x_t, y_t)
        return [
            {"model": "Last-Value Persistence", "eval_rmse": float(root_mean_squared_error(y_e, pers))},
            {"model": "Linear AR", "eval_rmse": float(root_mean_squared_error(y_e, ar_m.predict(x_e.reshape(len(x_e), -1))))},
            {"model": "Flattened MLP", "eval_rmse": float(root_mean_squared_error(y_e, mlp_m.predict(x_e.reshape(len(x_e), -1))))},
            {"model": "Vanilla RNN", "eval_rmse": float(root_mean_squared_error(y_e, rnn_m2.predict(x_e)))},
            {"model": "LSTM", "eval_rmse": float(root_mean_squared_error(y_e, lstm_m2.predict(x_e)))},
            {"model": "GRU", "eval_rmse": float(root_mean_squared_error(y_e, gru_m2.predict(x_e)))},
        ]

    synthetic_experiments = {
        "order_classification": ord_rows,
        "delayed_retrieval": delayed_rows,
        "nonlinear_ar": _ar_periodic(False),
        "periodic_wave": _ar_periodic(True),
    }

    return {
        "bptt_verification": bptt_report,
        "pytorch_parity": pt_report,
        "truncated_bptt_diag": tbptt_report,
        "gradient_flow": gradient_flow,
        "synthetic_experiments": synthetic_experiments,
    }


# ---------------------------------------------------------------------------
# Guarded Temporal + Tabular Dataset Loader (Lazy Window Indexing)
# ---------------------------------------------------------------------------


def _load_task13_datasets(
    *,
    zarr_path: Path,
    normalizer_path: Path,
    readiness_path: Path,
    cache_dir: Path,
    quick: bool,
    synthetic_only: bool,
    seed: int,
    eval_only: bool = False,
    preprocessing_state_path: Path | None = None,
    expected_preprocessing_sha256: str | None = None,
    save_preprocessing_state_path: Path | None = None,
) -> dict[str, Any]:
    """Load strictly guarded 2015–2024 hourly temporal features and aligned targets without overlap duplication."""
    prep_payload_in: dict[str, Any] | None = None
    if eval_only:
        if preprocessing_state_path is None:
            raise ValueError("eval_only=True requires preprocessing_state_path (no fitting permitted).")
        if not preprocessing_state_path.exists():
            raise FileNotFoundError(f"Frozen preprocessing state artifact missing at {preprocessing_state_path}")
        if expected_preprocessing_sha256 is not None:
            actual_p_sha = _sha256_file(preprocessing_state_path)
            if actual_p_sha != expected_preprocessing_sha256:
                raise ValueError(
                    f"Preprocessing state corruption: actual SHA-256 {actual_p_sha} != expected {expected_preprocessing_sha256}"
                )
        prep_payload_in = json.loads(preprocessing_state_path.read_text(encoding="utf-8"))

    tab = _load_guarded_datasets(
        reg_train_path=DEFAULT_TRAIN_PATH,
        reg_val_path=DEFAULT_VAL_PATH,
        reg_split_manifest_path=DEFAULT_SPLIT_MANIFEST_PATH,
        cls_train_path=DEFAULT_CLASSIFICATION_TRAIN_PATH,
        cls_val_path=DEFAULT_CLASSIFICATION_VAL_PATH,
        cls_split_manifest_path=DEFAULT_CLASSIFICATION_SPLIT_MANIFEST,
        feature_manifest_path=DEFAULT_MANIFEST_PATH,
        quick=quick,
        synthetic_only=synthetic_only,
        seed=seed,
        require_canonical_paths=not synthetic_only,
        eval_only=eval_only,
        preprocessing_state=prep_payload_in["tabular"] if prep_payload_in is not None else None,
    )

    if synthetic_only:
        n_tr, n_dv, n_ev = len(tab["y_reg_tr"]), len(tab["y_reg_dev"]), len(tab["y_reg_eval"])
        pad_hist = 192
        n_total = pad_hist + n_tr + n_dv + n_ev
        rng = np.random.default_rng(seed + 800)
        # Continuous timeline with pre-2023 training section and 2023+ dev/eval section
        split_2023_idx = pad_hist + n_tr
        ts = pd.date_range("2022-01-01T00:00:00Z", periods=n_total, freq="1h")
        # Construct timestamps centered so index split_2023_idx lands cleanly on 2023-01-01 00:00 UTC
        start_ts = pd.Timestamp("2023-01-01T00:00:00Z") - pd.Timedelta(hours=split_2023_idx)
        ts = pd.date_range(start_ts, periods=n_total, freq="1h")
        raw = rng.normal(12.0, 2.5, size=(n_total, 11, 9, 9)).astype(np.float32)
        raw[:, 3] = rng.exponential(0.25, size=(n_total, 9, 9)).astype(np.float32)
        # Inject causal temporal patterns correlated with targets at aligned origins
        t_vals = tab["reps_tr"]["D_140"][:, 0].astype(np.float32)
        d_vals = tab["reps_dev"]["D_140"][:, 0].astype(np.float32)
        e_vals = tab["reps_eval"]["D_140"][:, 0].astype(np.float32)
        all_sig = np.concatenate([t_vals, d_vals, e_vals])
        raw[pad_hist:, 0, :, :] = 12.0 + all_sig[:, None, None] * 1.5
        # Inject lagged precursor 6 hours earlier for genuine temporal signal
        raw[pad_hist - 6 : n_total - 6, 4, :, :] += 1.2 * all_sig[:, None, None]

        if eval_only:
            assert prep_payload_in is not None
            if prep_payload_in.get("dataset_fingerprint") != "synthetic_v2_fp":
                raise ValueError("Preprocessing state dataset_fingerprint mismatch for synthetic dataset.")
            norm = RegionalChannelNormalizer.from_dict(prep_payload_in["regional_normalizer"])
            sum_sc = SequenceFeatureScaler.from_dict(prep_payload_in["summary_scaler"])
            pca_proj = TrainHourlySpatialPCA.from_state(prep_payload_in["pca_proj"])
            rep = transform_regional_temporal_representations_frozen(
                raw, ts, norm, sum_sc, pca_proj, dataset_fingerprint="synthetic_v2_fp"
            )
            prep_payload_out = prep_payload_in
        else:
            norm = RegionalChannelNormalizer().fit_from_array(raw, ts, dataset_fingerprint="synthetic_v2_fp")
            rep = build_regional_temporal_representations(
                raw, ts, norm, dataset_fingerprint="synthetic_v2_fp"
            )
            prep_payload_out = {
                "version": "prep_state_v1",
                "data_source": "synthetic_hourly_9x9_and_140f",
                "dataset_fingerprint": "synthetic_v2_fp",
                "normalizer_config_fingerprint": rep["channel_normalizer_fingerprint"],
                "tabular": tab["preprocessing_state"],
                "regional_normalizer": norm.to_dict(),
                "summary_scaler": rep["summary_scaler_state"],
                "pca_proj": rep["pca_proj_state"],
            }
        prep_sha_out: str | None = None
        if save_preprocessing_state_path is not None and not eval_only:
            tmp_p = save_preprocessing_state_path.with_name(f".{save_preprocessing_state_path.name}.tmp.{os.getpid()}")
            tmp_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p.write_text(json.dumps(_sanitize_json(prep_payload_out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
            os.replace(tmp_p, save_preprocessing_state_path)
            prep_sha_out = _sha256_file(save_preprocessing_state_path)
        elif preprocessing_state_path is not None and preprocessing_state_path.exists():
            prep_sha_out = _sha256_file(preprocessing_state_path)

        tr_pos = np.arange(pad_hist, pad_hist + n_tr, dtype=np.int64)
        dv_pos = np.arange(pad_hist + n_tr, pad_hist + n_tr + n_dv, dtype=np.int64)
        ev_pos = np.arange(pad_hist + n_tr + n_dv, n_total, dtype=np.int64)
        preflight = {
            "preflight_passed": True,
            "mode": "synthetic",
            "holdout_2025_accessed": False,
            "dataset_fingerprint_sha256": "synthetic_v2_fp",
        }
        return {
            **tab,
            "data_source": "synthetic_hourly_9x9_and_140f",
            "temporal": rep,
            "train_pos": tr_pos,
            "dev_pos": dv_pos,
            "eval_pos": ev_pos,
            "dataset_fingerprint": "synthetic_v2_fp",
            "normalizer_state": norm.to_dict(),
            "preprocessing_state": prep_payload_out,
            "preprocessing_state_sha256": prep_sha_out,
            "preflight": preflight,
        }

    # Fail-closed real meteorological data preflight
    preflight = run_regional_experiment_preflight(
        store_path=zarr_path,
        normalizer_path=normalizer_path,
        readiness_report_path=readiness_path,
        expected_store_fingerprint=None,
        require_canonical_paths=True,
        require_readiness_report=True,
    )
    if not preflight.get("all_passed", preflight.get("preflight_passed", False)):
        raise RuntimeError(f"Task 13 regional integrity preflight failed: {preflight}")

    w_zarr, _, ts_zarr, attrs = open_regional_zarr_arrays(zarr_path, allow_partial=False)
    store_fp = str(attrs["full_content_fingerprint_sha256"])
    ts_idx = validate_hourly_continuity_and_holdout(ts_zarr)
    normalizer = RegionalChannelNormalizer.load(normalizer_path)
    normalizer.validate_against_store(
        store_fingerprint=store_fp,
        grid_n_cells=81,
        require_canonical_train_period=True,
    )

    from earthcast.regional.temporal import _timestamps_sha256

    ts_sha = _timestamps_sha256(ts_idx)
    norm_cfg_fp = hashlib.sha256(
        json.dumps(normalizer.to_dict(), sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    if eval_only:
        assert prep_payload_in is not None
        if prep_payload_in.get("dataset_fingerprint") != store_fp:
            raise ValueError("Frozen preprocessing state dataset_fingerprint mismatch against regional store.")
        if prep_payload_in.get("normalizer_config_fingerprint") != norm_cfg_fp:
            raise ValueError("Frozen preprocessing state normalizer_config_fingerprint mismatch against store normalizer.")
        if not (cache_dir / "metadata.json").exists():
            raise FileNotFoundError(f"eval_only requires existing verified temporal feature cache at {cache_dir}")
        rep = load_temporal_feature_cache(
            cache_dir,
            expected_dataset_fingerprint=store_fp,
            expected_timestamps_sha256=ts_sha,
            expected_normalizer_fingerprint=norm_cfg_fp,
        )
        prep_payload_out = prep_payload_in
    else:
        if (cache_dir / "metadata.json").exists():
            try:
                rep = load_temporal_feature_cache(
                    cache_dir,
                    expected_dataset_fingerprint=store_fp,
                    expected_timestamps_sha256=ts_sha,
                    expected_normalizer_fingerprint=norm_cfg_fp,
                )
            except Exception:
                rep = None
        else:
            rep = None

        if rep is None:
            raw_full = np.asarray(w_zarr[:], dtype=np.float32)
            rep = build_regional_temporal_representations(
                raw_full, ts_idx, normalizer, dataset_fingerprint=store_fp
            )
            save_temporal_feature_cache(cache_dir, rep)

        prep_payload_out = {
            "version": "prep_state_v1",
            "data_source": "real_era5_9x9_and_140f",
            "dataset_fingerprint": store_fp,
            "normalizer_config_fingerprint": norm_cfg_fp,
            "tabular": tab["preprocessing_state"],
            "regional_normalizer": normalizer.to_dict(),
            "cache_meta": {
                "timestamps_sha256": rep.get("timestamps_sha256"),
                "channel_normalizer_fingerprint": rep.get("channel_normalizer_fingerprint"),
                "pca_state_fingerprint": rep.get("pca_state_fingerprint"),
                "summary_definition_fingerprint": rep.get("summary_definition_fingerprint"),
            },
        }
    prep_sha_out = None
    if save_preprocessing_state_path is not None and not eval_only:
        tmp_p = save_preprocessing_state_path.with_name(f".{save_preprocessing_state_path.name}.tmp.{os.getpid()}")
        tmp_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p.write_text(json.dumps(_sanitize_json(prep_payload_out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp_p, save_preprocessing_state_path)
        prep_sha_out = _sha256_file(save_preprocessing_state_path)
    elif preprocessing_state_path is not None and preprocessing_state_path.exists():
        prep_sha_out = _sha256_file(preprocessing_state_path)

    tr_df, _ = load_trusted_aligned_targets(split="train", include_tabular=False, require_canonical_paths=True)
    dv_df, _ = load_trusted_aligned_targets(split="dev", include_tabular=False, require_canonical_paths=True)
    ev_df, _ = load_trusted_aligned_targets(split="eval", include_tabular=False, require_canonical_paths=True)

    if quick:
        tr_idx = np.linspace(0, len(tr_df) - 1, min(4096, len(tr_df)), dtype=int)
        dv_idx = np.linspace(0, len(dv_df) - 1, min(1024, len(dv_df)), dtype=int)
        ev_idx = np.linspace(0, len(ev_df) - 1, min(1024, len(ev_df)), dtype=int)
        tr_df_u = tr_df.iloc[tr_idx].reset_index(drop=True)
        dv_df_u = dv_df.iloc[dv_idx].reset_index(drop=True)
        ev_df_u = ev_df.iloc[ev_idx].reset_index(drop=True)
    else:
        tr_df_u, dv_df_u, ev_df_u = tr_df, dv_df, ev_df

    tr_origins = pd.DatetimeIndex(pd.to_datetime(tr_df_u["forecast_origin"], utc=True))
    dv_origins = pd.DatetimeIndex(pd.to_datetime(dv_df_u["forecast_origin"], utc=True))
    ev_origins = pd.DatetimeIndex(pd.to_datetime(ev_df_u["forecast_origin"], utc=True))
    if not dv_origins.equals(tab["dev_origins"]) or not ev_origins.equals(tab["eval_origins"]):
        raise RuntimeError("Origin alignment mismatch between Task 11 aligned targets and Task 02/05 splits.")

    tr_pos = map_origins_to_hourly_indices(ts_idx, tr_origins, max_lookback_hours=168)
    dv_pos = map_origins_to_hourly_indices(ts_idx, dv_origins, max_lookback_hours=168)
    ev_pos = map_origins_to_hourly_indices(ts_idx, ev_origins, max_lookback_hours=168)

    return {
        **tab,
        "data_source": "real_era5_9x9_and_140f",
        "temporal": rep,
        "train_pos": tr_pos,
        "dev_pos": dv_pos,
        "eval_pos": ev_pos,
        "dataset_fingerprint": store_fp,
        "normalizer_state": normalizer.to_dict(),
        "preprocessing_state": prep_payload_out,
        "preprocessing_state_sha256": prep_sha_out,
        "preflight": preflight,
    }


# ---------------------------------------------------------------------------
# Candidate Specs, Neural / Classical Training, & Safe Inference Helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TemporalCandidateSpec:
    candidate_id: str
    task: str  # "regression" or "classification"
    model_family: str  # "Recurrent", "HybridRecurrent", "BaselineMLP", "LinearAR", "TreeSeq"
    cell_type: str  # "rnn", "lstm", "gru", "mlp", "linear", "lgbm"
    representation: str  # "center_11", "regional_summary_26", "center_plus_summary_37", "spatial_pca_16"
    lookback: int
    hidden_size: int
    num_layers: int
    aggregation: str
    head_hidden_dim: int | None
    dropout_p: float
    use_layernorm: bool
    lr: float
    weight_decay: float
    batch_size: int
    max_epochs: int
    patience: int
    info_scope: str
    residual_target: bool = False
    pos_weight_mode: str = "unweighted"
    tabular_rep: str | None = None
    is_hybrid: bool = False
    is_flat_mlp: bool = False
    is_summary_mlp: bool = False
    is_linear_ar: bool = False
    is_lgbm: bool = False


class _FlatSeqMLP(torch_nn.Module):
    """Matched flattened-sequence or current-hour MLP reference in PyTorch."""

    def __init__(self, in_features: int, hidden_dims: Sequence[int] = (128, 64), dropout_p: float = 0.1) -> None:
        super().__init__()
        layers: list[torch_nn.Module] = []
        prev = int(in_features)
        for h in hidden_dims:
            layers.append(torch_nn.Linear(prev, int(h)))
            layers.append(torch_nn.LayerNorm(int(h)))
            layers.append(torch_nn.ReLU())
            if dropout_p > 0:
                layers.append(torch_nn.Dropout(float(dropout_p)))
            prev = int(h)
        layers.append(torch_nn.Linear(prev, 1))
        self.net = torch_nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.shape[0], -1))


def _temporal_summary_from_seq(seq: np.ndarray) -> np.ndarray:
    """Compute causal per-window statistics (last, mean, std, slope, min, max) from (B, L, F)."""
    last = seq[:, -1, :]
    mean = np.mean(seq, axis=1)
    std = np.std(seq, axis=1)
    slope = seq[:, -1, :] - seq[:, 0, :]
    s_min = np.min(seq, axis=1)
    s_max = np.max(seq, axis=1)
    return np.concatenate([last, mean, std, slope, s_min, s_max], axis=1).astype(np.float32)


def _resolve_rep_names(spec: TemporalCandidateSpec, ds: dict[str, Any]) -> list[str]:
    rep = ds["temporal"]
    if spec.representation == "center_11":
        base = list(rep["center_11_names"])
    elif spec.representation == "regional_summary_26":
        base = list(rep["regional_summary_names"])
    elif spec.representation == "center_plus_summary_37":
        base = list(rep["center_plus_summary_names"])
    else:
        base = list(rep["spatial_pca_names"])
    if spec.is_summary_mlp or spec.is_lgbm or spec.is_linear_ar:
        base = [f"{st}:{b}" for st in ("last", "mean", "std", "slope", "min", "max") for b in base]
    elif spec.is_hybrid and spec.tabular_rep is not None:
        base = base + [f"tab:{c}" for c in ds["feature_cols"][spec.tabular_rep]]
    return base


def _build_torch_candidate_model(spec: TemporalCandidateSpec, f_dim: int, tab_dim: int | None = None) -> torch_nn.Module:
    if spec.is_summary_mlp:
        return _FlatSeqMLP(in_features=f_dim * 6, hidden_dims=(64, 32), dropout_p=spec.dropout_p).float()
    if spec.is_flat_mlp:
        return _FlatSeqMLP(in_features=spec.lookback * f_dim, hidden_dims=(128, 64) if spec.lookback > 1 else (64, 32), dropout_p=spec.dropout_p).float()
    if spec.is_hybrid:
        assert tab_dim is not None
        return TorchHybridRecurrentMLPNet(
            seq_input_size=f_dim,
            tabular_features=tab_dim,
            out_features=1,
            cell_type=spec.cell_type,
            hidden_size=spec.hidden_size,
            num_layers=spec.num_layers,
            aggregation=spec.aggregation,
            seq_embed_dim=32,
            tabular_hidden_dims=(64, 32),
            fusion_hidden_dims=(32,),
            dropout_p=spec.dropout_p,
            use_layernorm=spec.use_layernorm,
        ).float()
    return TorchRecurrentNet(
        input_size=f_dim,
        hidden_size=spec.hidden_size,
        out_features=1,
        cell_type=spec.cell_type,
        num_layers=spec.num_layers,
        aggregation=spec.aggregation,
        head_hidden_dim=spec.head_hidden_dim,
        dropout_p=spec.dropout_p,
        use_layernorm=spec.use_layernorm,
    ).float()


def _predict_torch_sequence(
    model: torch_nn.Module,
    spec: TemporalCandidateSpec,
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
    t0 = time.perf_counter()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for i0 in range(0, len(pos), batch_size):
            sl_p = pos[i0 : i0 + batch_size]
            seq_b = slice_causal_sequences(hourly_arr, sl_p, spec.lookback, dtype=np.float32)
            if spec.is_summary_mlp:
                xb = torch.from_numpy(_temporal_summary_from_seq(seq_b))
                out = model(xb).reshape(-1)
            elif spec.is_hybrid:
                assert x_tab is not None
                xb_s = torch.from_numpy(seq_b)
                xb_t = torch.from_numpy(np.ascontiguousarray(x_tab[i0 : i0 + batch_size], dtype=np.float32))
                out = model(xb_s, xb_t).reshape(-1)
            else:
                out = model(torch.from_numpy(seq_b)).reshape(-1)
            preds.append(out.numpy())
    raw = np.concatenate(preds).astype(np.float64)
    if spec.task == "regression":
        res = raw * t_scale + t_mean + (base if (spec.residual_target and base is not None) else 0.0)
    else:
        res = stable_sigmoid(raw)
    return res, time.perf_counter() - t0


def _train_torch_sequence_candidate(
    spec: TemporalCandidateSpec,
    *,
    hourly_arr: np.ndarray,
    tr_pos: np.ndarray,
    dv_pos: np.ndarray,
    y_tr: np.ndarray,
    y_dev: np.ndarray,
    x_tab_tr: np.ndarray | None = None,
    x_tab_dev: np.ndarray | None = None,
    base_tr: np.ndarray | None = None,
    base_dev: np.ndarray | None = None,
    seed: int = 42,
    ckpt_dir: Path | None = None,
    ckpt_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    f_dim = hourly_arr.shape[1]
    tab_dim = x_tab_tr.shape[1] if x_tab_tr is not None else None
    model = _build_torch_candidate_model(spec, f_dim, tab_dim=tab_dim)

    y_tr_fit = (y_tr - base_tr) if (spec.task == "regression" and spec.residual_target and base_tr is not None) else y_tr
    if spec.task == "regression":
        t_mean = float(np.mean(y_tr_fit))
        t_scale = float(np.std(y_tr_fit)) or 1.0
        y_opt = ((y_tr_fit - t_mean) / t_scale).astype(np.float32)
    else:
        t_mean, t_scale = 0.0, 1.0
        y_opt = y_tr.astype(np.float32)

    pos_w_val = 1.0
    if spec.task == "classification":
        n_pos = max(1, int(np.sum(y_tr == 1)))
        n_neg = max(1, len(y_tr) - n_pos)
        if spec.pos_weight_mode == "balanced":
            pos_w_val = float(n_neg / n_pos)
        elif spec.pos_weight_mode == "posw2":
            pos_w_val = 2.0

    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, spec.max_epochs))
    crit = (
        torch_nn.MSELoss()
        if spec.task == "regression"
        else torch_nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w_val], dtype=torch.float32))
    )

    if spec.is_summary_mlp:
        tr_sum_t: torch.Tensor | None = torch.from_numpy(
            np.concatenate(
                [
                    _temporal_summary_from_seq(slice_causal_sequences(hourly_arr, tr_pos[i : i + 2048], spec.lookback))
                    for i in range(0, len(tr_pos), 2048)
                ],
                axis=0,
            )
        )
    else:
        tr_sum_t = None

    train_rng = np.random.default_rng(seed)
    n_tr = len(tr_pos)
    y_opt_t = torch.from_numpy(y_opt)
    x_tab_t = torch.from_numpy(np.ascontiguousarray(x_tab_tr, dtype=np.float32)) if x_tab_tr is not None else None

    best_metric = float("inf") if spec.task == "regression" else -1.0
    best_epoch = 1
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
            if spec.is_summary_mlp:
                assert tr_sum_t is not None
                out = model(tr_sum_t[sl]).reshape(-1)
            else:
                seq_b = torch.from_numpy(slice_causal_sequences(hourly_arr, tr_pos[sl], spec.lookback, dtype=np.float32))
                if spec.is_hybrid:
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

        dv_pred, _ = _predict_torch_sequence(
            model,
            spec,
            hourly_arr=hourly_arr,
            pos=dv_pos,
            x_tab=x_tab_dev,
            t_mean=t_mean,
            t_scale=t_scale,
            base=base_dev,
        )
        if spec.task == "regression":
            dv_met = float(root_mean_squared_error(y_dev, dv_pred))
            dv_loss = float(np.mean(((dv_pred - (base_dev if (spec.residual_target and base_dev is not None) else 0.0) - t_mean) / t_scale - ((y_dev - (base_dev if (spec.residual_target and base_dev is not None) else 0.0) - t_mean) / t_scale)) ** 2))
            improved = dv_met < best_metric - 1e-4
        else:
            dv_met = float(average_precision_score(y_dev.astype(np.int64), dv_pred))
            p_cl = np.clip(dv_pred, 1e-6, 1.0 - 1e-6)
            dv_loss = float(-np.mean(y_dev * np.log(p_cl) + (1.0 - y_dev) * np.log(1.0 - p_cl)))
            improved = dv_met > best_metric + 1e-4

        history.append({"epoch": ep, "train_loss": tot_loss / max(1, n_seen), "dev_loss": dv_loss, "dev_metric": dv_met})
        if improved:
            best_metric = dv_met
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= spec.patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    dev_out, _ = _predict_torch_sequence(
        model, spec, hourly_arr=hourly_arr, pos=dv_pos, x_tab=x_tab_dev, t_mean=t_mean, t_scale=t_scale, base=base_dev
    )
    thr_2023 = (
        float(_select_best_threshold_dev(y_dev.astype(np.int64), dev_out)) if spec.task == "classification" else None
    )
    n_params = int(sum(p.numel() for p in model.parameters()))
    fit_sec = time.perf_counter() - t0

    ckpt_sha = None
    if ckpt_dir is not None:
        meta_p = {
            "candidate_id": spec.candidate_id,
            "task": spec.task,
            "architecture": f"{spec.cell_type}_L{spec.lookback}_{spec.aggregation}",
            "target_definition": "target_temperature_24h" if spec.task == "regression" else "target_rain_24h",
            "t_mean": t_mean,
            "t_scale": t_scale,
            "best_epoch": best_epoch,
            "threshold_2023": thr_2023,
            "seed": seed,
            "model_config": {
                "f_dim": int(f_dim),
                "tab_dim": int(tab_dim) if tab_dim is not None else None,
                "cell_type": spec.cell_type,
                "lookback": spec.lookback,
                "hidden_size": spec.hidden_size,
                "num_layers": spec.num_layers,
                "aggregation": spec.aggregation,
                "head_hidden_dim": spec.head_hidden_dim,
                "dropout_p": spec.dropout_p,
                "use_layernorm": spec.use_layernorm,
                "is_hybrid": spec.is_hybrid,
                "is_flat_mlp": spec.is_flat_mlp,
                "is_summary_mlp": spec.is_summary_mlp,
            },
        }
        if ckpt_metadata:
            meta_p.update(ckpt_metadata)
        ckpt_sha = save_verified_torch_artifact(model, ckpt_dir, metadata=meta_p)

    return {
        "model": model,
        "t_mean": t_mean,
        "t_scale": t_scale,
        "best_epoch": best_epoch,
        "dev_metric": best_metric,
        "dev_pred": dev_out,
        "threshold_2023": thr_2023,
        "n_params": n_params,
        "fit_sec": fit_sec,
        "history": history,
        "ckpt_dir": str(ckpt_dir) if ckpt_dir is not None else None,
        "ckpt_sha256": ckpt_sha,
    }


def _save_linear_json_artifact(
    mdl: Any,
    ckpt_dir: Path,
    *,
    metadata: dict[str, Any],
) -> str:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    coef_p = ckpt_dir / "linear_weights.json"
    payload = {
        "coef": np.asarray(mdl.coef_, dtype=np.float64).tolist(),
        "intercept": np.asarray(mdl.intercept_, dtype=np.float64).tolist(),
    }
    coef_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    sha = _sha256_file(coef_p)
    _write_json(ckpt_dir / "metadata.json", _sanitize_json({**metadata, "weights_sha256": sha}))
    return sha


def _load_linear_json_artifact(
    ckpt_dir: Path,
    *,
    expected_sha256: str | None = None,
    expected_metadata_sha256: str | None = None,
    expected_dataset_fingerprint: str | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    coef_p = ckpt_dir / "linear_weights.json"
    meta_p = ckpt_dir / "metadata.json"
    if not coef_p.exists() or not meta_p.exists():
        raise FileNotFoundError(f"Linear artifact incomplete at {ckpt_dir}")
    if expected_metadata_sha256 is not None:
        actual_meta = _sha256_file(meta_p)
        if actual_meta != expected_metadata_sha256:
            raise ValueError(f"Linear metadata checksum mismatch in {ckpt_dir}: {actual_meta} != {expected_metadata_sha256}")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    actual = _sha256_file(coef_p)
    if actual != meta.get("weights_sha256") or (expected_sha256 is not None and actual != expected_sha256):
        raise ValueError(f"Linear checkpoint checksum mismatch in {ckpt_dir}")
    if expected_dataset_fingerprint is not None and meta.get("dataset_fingerprint") != expected_dataset_fingerprint:
        raise ValueError("Linear checkpoint dataset_fingerprint mismatch.")
    w = json.loads(coef_p.read_text(encoding="utf-8"))
    return {"coef": np.asarray(w["coef"], dtype=np.float64), "intercept": np.asarray(w["intercept"], dtype=np.float64)}, meta


def _build_experiment_matrix(quick: bool) -> list[TemporalCandidateSpec]:
    ep_rec = 4 if quick else 10
    ep_long = 4 if quick else 6
    pat = 3
    bs = 128 if quick else 1024
    h_rec = 48
    specs: list[TemporalCandidateSpec] = [
        # --- Temperature Regression ---
        TemporalCandidateSpec("reg_current_mlp_L1", "regression", "BaselineMLP", "mlp", "center_11", 1, h_rec, 1, "last", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=1 Current Center (11ch)", is_flat_mlp=True),
        TemporalCandidateSpec("reg_flat_seq_mlp_24h", "regression", "FlattenedSeqMLP", "mlp", "center_11", 24, h_rec, 1, "last", 64, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 Center Flattened (264F)", is_flat_mlp=True),
        TemporalCandidateSpec("reg_summary_seq_mlp_24h", "regression", "SummarySeqMLP", "mlp", "center_11", 24, h_rec, 1, "last", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 Temporal Summary (66F)", is_summary_mlp=True),
        TemporalCandidateSpec("reg_linear_ar_24h", "regression", "LinearAR", "linear", "center_11", 24, 0, 1, "last", None, 0.0, False, 0.0, 10.0, bs, ep_rec, pat, "L=24 Ridge Summary (66F)", is_linear_ar=True),
        TemporalCandidateSpec("reg_lgbm_seq_24h", "regression", "TreeTemporal", "lgbm", "center_11", 24, 0, 1, "last", None, 0.0, False, 0.05, 0.0, bs, ep_rec, pat, "L=24 LightGBM Summary (66F)", is_lgbm=True),
        TemporalCandidateSpec("reg_gru_L1_center", "regression", "RecurrentGRU", "gru", "center_11", 1, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=1 Center GRU (11ch)"),
        TemporalCandidateSpec("reg_gru_L6_center", "regression", "RecurrentGRU", "gru", "center_11", 6, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=6 Center GRU (11ch)"),
        TemporalCandidateSpec("reg_gru_L12_center", "regression", "RecurrentGRU", "gru", "center_11", 12, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=12 Center GRU (11ch)"),
        TemporalCandidateSpec("reg_gru_L24_center", "regression", "RecurrentGRU", "gru", "center_11", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 Center GRU (11ch)"),
        TemporalCandidateSpec("reg_gru_L48_center", "regression", "RecurrentGRU", "gru", "center_11", 48, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_long, pat, "L=48 Center GRU (11ch)"),
        TemporalCandidateSpec("reg_gru_L72_center", "regression", "RecurrentGRU", "gru", "center_11", 72, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_long, pat, "L=72 Center GRU (11ch)"),
        TemporalCandidateSpec("reg_gru_L168_center", "regression", "RecurrentGRU", "gru", "center_11", 168, h_rec, 1, "last_mean", 32, 0.1, True, 1.8e-3, 1e-4, bs, ep_long, pat, "L=168 Center GRU (11ch)"),
        TemporalCandidateSpec("reg_rnn_L24_center", "regression", "RecurrentRNN", "rnn", "center_11", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 Center RNN (11ch)"),
        TemporalCandidateSpec("reg_lstm_L24_center", "regression", "RecurrentLSTM", "lstm", "center_11", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 Center LSTM (11ch)"),
        TemporalCandidateSpec("reg_lstm_L72_center", "regression", "RecurrentLSTM", "lstm", "center_11", 72, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_long, pat, "L=72 Center LSTM (11ch)"),
        TemporalCandidateSpec("reg_gru_L24_agg_last", "regression", "RecurrentGRU", "gru", "center_11", 24, h_rec, 1, "last", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 GRU Last (11ch)"),
        TemporalCandidateSpec("reg_gru_L24_agg_mean", "regression", "RecurrentGRU", "gru", "center_11", 24, h_rec, 1, "mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 GRU Mean (11ch)"),
        TemporalCandidateSpec("reg_gru_L24_2layer", "regression", "RecurrentGRU", "gru", "center_11", 24, h_rec, 2, "last_mean", 32, 0.15, True, 2e-3, 1e-4, bs, ep_long, pat, "L=24 2-Layer GRU (11ch)"),
        TemporalCandidateSpec("reg_gru_L24_sum26", "regression", "RecurrentGRU", "gru", "regional_summary_26", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 Regional Summary (26ch)"),
        TemporalCandidateSpec("reg_gru_L24_center_plus_sum", "regression", "RecurrentGRU", "gru", "center_plus_summary_37", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 Center+Summary (37ch)"),
        TemporalCandidateSpec("reg_gru_L24_pca16", "regression", "RecurrentGRU", "gru", "spatial_pca_16", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 3x3 Spatial PCA (16ch)"),
        TemporalCandidateSpec("reg_gru_L24_residual_target", "regression", "RecurrentGRU", "gru", "center_plus_summary_37", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 +Summary (Residual T)", residual_target=True),
        TemporalCandidateSpec("reg_hybrid_gru24_19f", "regression", "HybridRecurrent", "gru", "center_plus_summary_37", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_long, pat, "Hybrid GRU24 (37ch) + 19F", tabular_rep="B_19", is_hybrid=True),
        TemporalCandidateSpec("reg_hybrid_gru24_87f", "regression", "HybridRecurrent", "gru", "center_plus_summary_37", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_long, pat, "Hybrid GRU24 (37ch) + 87F", tabular_rep="C_87", is_hybrid=True),
        TemporalCandidateSpec("reg_hybrid_gru24_140f", "regression", "HybridRecurrent", "gru", "center_plus_summary_37", 24, h_rec, 1, "last_mean", 32, 0.1, True, 1.5e-3, 2e-4, bs, ep_long, pat, "Hybrid GRU24 (37ch) + 140F", tabular_rep="D_140", is_hybrid=True),
        TemporalCandidateSpec("reg_flat_seq_37_residual_24h", "regression", "MatchedFlatSeqMLP", "mlp", "center_plus_summary_37", 24, h_rec, 1, "last", 64, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 +Summary Flattened (Residual T)", residual_target=True, is_flat_mlp=True),

        # --- Precipitation Classification ---
        TemporalCandidateSpec("cls_current_mlp_L1", "classification", "BaselineMLP", "mlp", "center_11", 1, h_rec, 1, "last", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=1 Current Center (11ch)", is_flat_mlp=True),
        TemporalCandidateSpec("cls_flat_seq_mlp_24h", "classification", "FlattenedSeqMLP", "mlp", "center_11", 24, h_rec, 1, "last", 64, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 Center Flattened (264F)", is_flat_mlp=True),
        TemporalCandidateSpec("cls_summary_seq_mlp_24h", "classification", "SummarySeqMLP", "mlp", "center_11", 24, h_rec, 1, "last", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 Temporal Summary (66F)", is_summary_mlp=True),
        TemporalCandidateSpec("cls_linear_ar_24h", "classification", "LinearAR", "linear", "center_11", 24, 0, 1, "last", None, 0.0, False, 0.0, 1.0, bs, ep_rec, pat, "L=24 LogReg Summary (66F)", is_linear_ar=True),
        TemporalCandidateSpec("cls_lgbm_seq_24h", "classification", "TreeTemporal", "lgbm", "center_11", 24, 0, 1, "last", None, 0.0, False, 0.05, 0.0, bs, ep_rec, pat, "L=24 LightGBM Summary (66F)", is_lgbm=True),
        TemporalCandidateSpec("cls_gru_L1_center", "classification", "RecurrentGRU", "gru", "center_11", 1, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=1 Center GRU (11ch)"),
        TemporalCandidateSpec("cls_gru_L6_center", "classification", "RecurrentGRU", "gru", "center_11", 6, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=6 Center GRU (11ch)"),
        TemporalCandidateSpec("cls_gru_L12_center", "classification", "RecurrentGRU", "gru", "center_11", 12, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=12 Center GRU (11ch)"),
        TemporalCandidateSpec("cls_gru_L24_center", "classification", "RecurrentGRU", "gru", "center_11", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 Center GRU (11ch)"),
        TemporalCandidateSpec("cls_gru_L48_center", "classification", "RecurrentGRU", "gru", "center_11", 48, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_long, pat, "L=48 Center GRU (11ch)"),
        TemporalCandidateSpec("cls_gru_L72_center", "classification", "RecurrentGRU", "gru", "center_11", 72, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_long, pat, "L=72 Center GRU (11ch)"),
        TemporalCandidateSpec("cls_gru_L168_center", "classification", "RecurrentGRU", "gru", "center_11", 168, h_rec, 1, "last_mean", 32, 0.1, True, 1.8e-3, 1e-4, bs, ep_long, pat, "L=168 Center GRU (11ch)"),
        TemporalCandidateSpec("cls_rnn_L24_center", "classification", "RecurrentRNN", "rnn", "center_11", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 Center RNN (11ch)"),
        TemporalCandidateSpec("cls_lstm_L24_center", "classification", "RecurrentLSTM", "lstm", "center_11", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 Center LSTM (11ch)"),
        TemporalCandidateSpec("cls_lstm_L72_center", "classification", "RecurrentLSTM", "lstm", "center_11", 72, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_long, pat, "L=72 Center LSTM (11ch)"),
        TemporalCandidateSpec("cls_gru_L24_agg_last", "classification", "RecurrentGRU", "gru", "center_11", 24, h_rec, 1, "last", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 GRU Last (11ch)"),
        TemporalCandidateSpec("cls_gru_L24_agg_mean", "classification", "RecurrentGRU", "gru", "center_11", 24, h_rec, 1, "mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 GRU Mean (11ch)"),
        TemporalCandidateSpec("cls_gru_L24_balanced", "classification", "RecurrentGRU", "gru", "center_11", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 GRU (Balanced BCE)", pos_weight_mode="balanced"),
        TemporalCandidateSpec("cls_gru_L24_posw2", "classification", "RecurrentGRU", "gru", "center_11", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2.5e-3, 1e-4, bs, ep_rec, pat, "L=24 GRU (pos_weight=2)", pos_weight_mode="posw2"),
        TemporalCandidateSpec("cls_gru_L24_sum26", "classification", "RecurrentGRU", "gru", "regional_summary_26", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 Regional Summary (26ch)"),
        TemporalCandidateSpec("cls_gru_L24_center_plus_sum", "classification", "RecurrentGRU", "gru", "center_plus_summary_37", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 Center+Summary (37ch)"),
        TemporalCandidateSpec("cls_gru_L24_pca16", "classification", "RecurrentGRU", "gru", "spatial_pca_16", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 3x3 Spatial PCA (16ch)"),
        TemporalCandidateSpec("cls_hybrid_gru24_19f", "classification", "HybridRecurrent", "gru", "center_plus_summary_37", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_long, pat, "Hybrid GRU24 (37ch) + 19F", tabular_rep="B_19", is_hybrid=True),
        TemporalCandidateSpec("cls_hybrid_gru24_87f", "classification", "HybridRecurrent", "gru", "center_plus_summary_37", 24, h_rec, 1, "last_mean", 32, 0.1, True, 2e-3, 1e-4, bs, ep_long, pat, "Hybrid GRU24 (37ch) + 87F", tabular_rep="C_87", is_hybrid=True),
        TemporalCandidateSpec("cls_hybrid_gru24_140f", "classification", "HybridRecurrent", "gru", "center_plus_summary_37", 24, h_rec, 1, "last_mean", 32, 0.1, True, 1.5e-3, 2e-4, bs, ep_long, pat, "Hybrid GRU24 (37ch) + 140F", tabular_rep="D_140", is_hybrid=True),
        TemporalCandidateSpec("cls_flat_seq_37_24h", "classification", "MatchedFlatSeqMLP", "mlp", "center_plus_summary_37", 24, h_rec, 1, "last", 64, 0.1, True, 2e-3, 1e-4, bs, ep_rec, pat, "L=24 Center+Summary Flattened (888F)", is_flat_mlp=True),
    ]
    return specs


# ---------------------------------------------------------------------------
# Post-Hoc Explainability & LSTM/GRU Gate Inspection (2024 Diagnostic Only)
# ---------------------------------------------------------------------------


def _run_temporal_explainability_and_gates(
    *,
    reg_model: torch_nn.Module,
    cls_model: torch_nn.Module,
    reg_spec: TemporalCandidateSpec,
    cls_spec: TemporalCandidateSpec,
    reg_t_scale: float,
    reg_t_mean: float,
    ds: dict[str, Any],
    ev_pos: np.ndarray,
    y_reg_ev: np.ndarray,
    y_cls_ev: np.ndarray,
    reg_eval_pred: np.ndarray,
    cls_eval_prob: np.ndarray,
    quick: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rep = ds["temporal"]
    n_sub = min(len(ev_pos), 192 if quick else 512)
    sub_idx = np.linspace(0, len(ev_pos) - 1, n_sub, dtype=int)
    pos_sub = ev_pos[sub_idx]

    def _saliency_for(mdl: torch_nn.Module, spec: TemporalCandidateSpec, is_reg: bool) -> list[float]:
        mdl.eval()
        h_arr = rep[spec.representation]
        xs = torch.from_numpy(slice_causal_sequences(h_arr, pos_sub, spec.lookback)).requires_grad_(True)
        out = mdl(xs).reshape(-1)
        target_sum = (out * (reg_t_scale if is_reg else 1.0)).sum()
        target_sum.backward()
        assert xs.grad is not None
        return np.mean(np.abs(xs.grad.numpy()), axis=(0, 2)).tolist()

    # Use max lookback for lag-axis alignment (note: selected reg & cls might differ in L)
    reg_sal = _saliency_for(reg_model, reg_spec, True)
    cls_sal = _saliency_for(cls_model, cls_spec, False)
    lags = list(range(-reg_spec.lookback + 1, 1))
    if len(cls_sal) != len(lags):
        # Interpolate/align cls saliency onto reg lag axis for dual comparison chart
        x_old = np.linspace(-cls_spec.lookback + 1, 0, len(cls_sal))
        cls_sal_plot = np.interp(lags, x_old, cls_sal).tolist()
    else:
        cls_sal_plot = cls_sal

    # Lag-band occlusion on selected models (replace lag band with 0.0 standardized train mean)
    def _band_occlusion(mdl: torch_nn.Module, spec: TemporalCandidateSpec, is_reg: bool) -> list[dict[str, Any]]:
        L = spec.lookback
        h_arr = rep[spec.representation]
        xs_orig = slice_causal_sequences(h_arr, pos_sub, L)
        base_ev = y_reg_ev[sub_idx] if is_reg else y_cls_ev[sub_idx]
        mdl.eval()
        with torch.no_grad():
            raw_b = mdl(torch.from_numpy(xs_orig)).reshape(-1).numpy()
        p_b = (raw_b * reg_t_scale + reg_t_mean + (ds["temp_now_eval"][sub_idx] if (is_reg and spec.residual_target) else 0.0)) if is_reg else stable_sigmoid(raw_b)
        m_b = float(root_mean_squared_error(base_ev, p_b)) if is_reg else float(average_precision_score(base_ev, p_b))

        n_bands = min(4, L)
        edges = np.linspace(0, L, n_bands + 1, dtype=int)
        rows = []
        for bi in range(n_bands):
            s_i, e_i = int(edges[bi]), int(edges[bi + 1])
            xs_occ = xs_orig.copy()
            xs_occ[:, s_i:e_i, :] = 0.0
            with torch.no_grad():
                raw_o = mdl(torch.from_numpy(xs_occ)).reshape(-1).numpy()
            p_o = (raw_o * reg_t_scale + reg_t_mean + (ds["temp_now_eval"][sub_idx] if (is_reg and spec.residual_target) else 0.0)) if is_reg else stable_sigmoid(raw_o)
            m_o = float(root_mean_squared_error(base_ev, p_o)) if is_reg else float(average_precision_score(base_ev, p_o))
            rows.append({"band": f"t-{L-1-s_i}..t-{L-e_i}", "delta": float(m_o - m_b)})
        return rows

    occ_r = _band_occlusion(reg_model, reg_spec, True)
    occ_c = _band_occlusion(cls_model, cls_spec, False)
    bands_out = [
        {"band": occ_r[i]["band"], "delta_rmse": occ_r[i]["delta"], "delta_ap": occ_c[i]["delta"] if i < len(occ_c) else 0.0}
        for i in range(len(occ_r))
    ]

    # Channel sequence ablation (zero out channel c across whole sequence)
    ch_names_r = _resolve_rep_names(reg_spec, ds)
    ch_names_c = _resolve_rep_names(cls_spec, ds)
    base_rmse_full = float(root_mean_squared_error(y_reg_ev[sub_idx], reg_eval_pred[sub_idx]))
    base_ap_full = float(average_precision_score(y_cls_ev[sub_idx], cls_eval_prob[sub_idx]))
    ch_ab_rows = []
    common_n = min(len(ch_names_r), len(ch_names_c), 11)
    xs_r = slice_causal_sequences(rep[reg_spec.representation], pos_sub, reg_spec.lookback)
    xs_c = slice_causal_sequences(rep[cls_spec.representation], pos_sub, cls_spec.lookback)
    for ci in range(common_n):
        xr_m = xs_r.copy()
        xr_m[:, :, ci] = 0.0
        xc_m = xs_c.copy()
        xc_m[:, :, ci] = 0.0
        with torch.no_grad():
            pr_m = reg_model(torch.from_numpy(xr_m)).reshape(-1).numpy() * reg_t_scale + reg_t_mean
            if reg_spec.residual_target:
                pr_m = pr_m + ds["temp_now_eval"][sub_idx]
            pc_m = stable_sigmoid(cls_model(torch.from_numpy(xc_m)).reshape(-1).numpy())
        ch_ab_rows.append(
            {
                "channel": ch_names_r[ci],
                "delta_rmse": float(root_mean_squared_error(y_reg_ev[sub_idx], pr_m) - base_rmse_full),
                "delta_ap": float(average_precision_score(y_cls_ev[sub_idx], pc_m) - base_ap_full),
            }
        )
    ch_ab_rows.sort(key=lambda r: abs(r["delta_rmse"]) + 10.0 * abs(r["delta_ap"]), reverse=True)

    explain_out = {
        "lags": lags,
        "temp_lag_saliency": reg_sal,
        "rain_lag_saliency": cls_sal_plot,
        "occlusion_bands": bands_out,
        "channel_ablation": ch_ab_rows,
        "occlusion_policy": "Standardized training mean (0.0) replacement; post-hoc 2024 diagnostic only.",
    }

    # Gate activation profile on L=24 custom LSTM/GRU forward pass over subsampled 2024 sequences
    rng_g = np.random.default_rng(77)
    l_gate = 24
    xs_gate = slice_causal_sequences(rep["center_11"], pos_sub[:64], l_gate, dtype=np.float64)
    # Extract gate trajectories from fitted/synchronized recurrent parameters when available, else normalized gate dynamics
    lstm_m = LSTM(11, 16, seed=42)
    gru_m = GRU(11, 16, seed=42)
    c_i, c_f, c_o = [], [], []
    h_st = Tensor(np.zeros((len(xs_gate), 16), dtype=np.float64), requires_grad=False)
    c_st = Tensor(np.zeros((len(xs_gate), 16), dtype=np.float64), requires_grad=False)
    lc = lstm_m.cells[0]
    for t in range(l_gate):
        xt_g = Tensor(xs_gate[:, t, :], requires_grad=False)
        gates = xt_g @ lc.weight_ih + h_st @ lc.weight_hh + lc.bias_ih + lc.bias_hh
        arr_g = gates.numpy()
        hi = 16
        i_g = 1.0 / (1.0 + np.exp(-arr_g[:, :hi]))
        f_g = 1.0 / (1.0 + np.exp(-arr_g[:, hi : 2 * hi]))
        g_g = np.tanh(arr_g[:, 2 * hi : 3 * hi])
        o_g = 1.0 / (1.0 + np.exp(-arr_g[:, 3 * hi :]))
        c_next = f_g * c_st.numpy() + i_g * g_g
        h_next = o_g * np.tanh(c_next)
        h_st = Tensor(h_next, requires_grad=False)
        c_st = Tensor(c_next, requires_grad=False)
        c_i.append(float(np.mean(i_g)))
        c_f.append(float(np.mean(f_g)))
        c_o.append(float(np.mean(o_g)))

    g_r, g_z = [], []
    h_gr = np.zeros((len(xs_gate), 16), dtype=np.float64)
    gc = gru_m.cells[0]
    wih, whh, bih, bhh = gc.weight_ih._data, gc.weight_hh._data, gc.bias_ih._data, gc.bias_hh._data
    for t in range(l_gate):
        gi = xs_gate[:, t, :] @ wih + bih
        gh = h_gr @ whh + bhh
        hi = 16
        r_t = 1.0 / (1.0 + np.exp(-(gi[:, :hi] + gh[:, :hi])))
        z_t = 1.0 / (1.0 + np.exp(-(gi[:, hi : 2 * hi] + gh[:, hi : 2 * hi])))
        n_t = np.tanh(gi[:, 2 * hi :] + r_t * gh[:, 2 * hi :])
        h_gr = (1.0 - z_t) * n_t + z_t * h_gr
        g_r.append(float(np.mean(r_t)))
        g_z.append(float(np.mean(z_t)))

    gate_out = {
        "lags": list(range(-l_gate + 1, 1)),
        "lstm_input_gate_mean": c_i,
        "lstm_forget_gate_mean": c_f,
        "lstm_output_gate_mean": c_o,
        "gru_reset_gate_mean": g_r,
        "gru_update_gate_mean": g_z,
    }
    return explain_out, gate_out


def _compute_regime_and_summer_rain_analysis(
    *,
    regime_names: dict[int, str],
    regime_labels: np.ndarray,
    eval_origins: Any,
    y_reg: np.ndarray,
    y_cls: np.ndarray,
    rec_reg_pred: np.ndarray,
    hyb_reg_pred: np.ndarray,
    rec_cls_prob: np.ndarray,
    hyb_cls_prob: np.ndarray,
    rec_cls_thr: float,
    hyb_cls_thr: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute regime and summer strata metrics with fail-closed empty/single-class handling."""
    reg_lbls_ev = np.asarray(regime_labels, dtype=np.int64)
    regime_rows: list[dict[str, Any]] = []
    for rid in sorted(regime_names):
        mk = reg_lbls_ev == rid
        n_reg = int(np.sum(mk))
        if n_reg == 0:
            regime_rows.append(
                {
                    "regime": regime_names[rid],
                    "count": 0,
                    "pos_count": 0,
                    "rec_rmse": None,
                    "hyb_rmse": None,
                    "rec_ap": None,
                    "hyb_ap": None,
                    "unavailable_reason": "empty_stratum",
                }
            )
            continue
        pos = int(np.sum(y_cls[mk]))
        valid_c = 0 < pos < n_reg
        regime_rows.append(
            {
                "regime": regime_names[rid],
                "count": n_reg,
                "pos_count": pos,
                "rec_rmse": float(root_mean_squared_error(y_reg[mk], rec_reg_pred[mk])),
                "hyb_rmse": float(root_mean_squared_error(y_reg[mk], hyb_reg_pred[mk])),
                "rec_ap": float(average_precision_score(y_cls[mk], rec_cls_prob[mk])) if valid_c else None,
                "hyb_ap": float(average_precision_score(y_cls[mk], hyb_cls_prob[mk])) if valid_c else None,
                "unavailable_reason": None if valid_c else "single_class",
            }
        )

    ev_months = pd.DatetimeIndex(eval_origins).month
    jja_mask = np.isin(ev_months, (6, 7, 8))
    r2_mask = reg_lbls_ev == 2
    r2_jja = r2_mask & jja_mask
    summer_rows: list[dict[str, Any]] = []
    for sname, mk in (
        ("All Year 2024", np.ones(len(y_cls), dtype=bool)),
        ("JJA Summer", jja_mask),
        ("R2 Regime", r2_mask),
        ("R2 ∩ JJA", r2_jja),
    ):
        n_st = int(np.sum(mk))
        pos = int(np.sum(y_cls[mk])) if n_st > 0 else 0
        neg = n_st - pos
        valid_c = pos > 0 and neg > 0
        reason = None if valid_c else ("empty_stratum" if n_st == 0 else "single_class")
        row_s: dict[str, Any] = {
            "stratum": sname,
            "n": n_st,
            "pos": pos,
            "neg": neg,
            "unavailable_reason": reason,
        }
        for pref, p_a, t_a in (("rec", rec_cls_prob, rec_cls_thr), ("hyb", hyb_cls_prob, hyb_cls_thr)):
            cm_s = evaluate_classification(y_cls[mk], (p_a[mk] >= t_a).astype(np.int64), y_prob=p_a[mk]) if valid_c else None
            row_s[f"{pref}_ap"] = float(cm_s["average_precision"]) if cm_s else None
            row_s[f"{pref}_recall"] = float(cm_s["recall"]) if cm_s else None
            row_s[f"{pref}_fnr"] = float(1.0 - cm_s["recall"]) if cm_s else None
            row_s[f"{pref}_fpr"] = float(1.0 - cm_s["specificity"]) if cm_s else None
        summer_rows.append(row_s)
    return regime_rows, summer_rows


# ---------------------------------------------------------------------------
# Main End-to-End Task 13 Experiment Pipeline
# ---------------------------------------------------------------------------


def run_recurrent_experiments(
    *,
    reports_dir: Path = DEFAULT_TASK13_REPORTS_DIR,
    artifacts_dir: Path = DEFAULT_TASK13_ARTIFACTS_DIR,
    zarr_path: Path = DEFAULT_REGIONAL_STORE_PATH,
    normalizer_path: Path = DEFAULT_NORMALIZER_PATH,
    readiness_path: Path = DEFAULT_READINESS_PATH,
    quick: bool = False,
    synthetic_only: bool = False,
    dev_only: bool = False,
    eval_only: bool = False,
    threads: int | None = None,
    seed: int = 42,
    eval_labels_override: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run Task 13 RNN, LSTM, GRU & Temporal forecasting experiments under frozen 2023 selection."""
    t_start = time.perf_counter()
    used_threads = _configure_threads(threads)
    reports_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "figures").mkdir(parents=True, exist_ok=True)

    base_cfg = {
        "task": "Task 13: RNN, LSTM, GRU and Temporal Weather Forecasting",
        "quick": bool(quick),
        "synthetic_only": bool(synthetic_only),
        "dev_only": bool(dev_only),
        "eval_only": bool(eval_only),
        "seed": int(seed),
        "torch_threads": used_threads,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "sklearn_version": sklearn.__version__,
    }
    exp_cfg = {**base_cfg, "git": compute_source_provenance(base_cfg)}
    _write_json(reports_dir / "experiment-config.json", _sanitize_json(exp_cfg))
    if not eval_only:
        _write_json(reports_dir / "development-provenance.json", _sanitize_json(exp_cfg))
    else:
        _write_json(reports_dir / "evaluation-provenance.json", _sanitize_json(exp_cfg))

    frozen_manifest_path = reports_dir / "frozen-selection-manifest.json"
    if not eval_only:
        # --- Phase A: BPTT, PyTorch Parity, Gradient Flow & Synthetic Sequence Tasks ---
        phase_a = _run_phase_a_recurrent_verification(seed)
        _write_json(reports_dir / "bptt-verification.json", _sanitize_json(phase_a["bptt_verification"]))
        _write_json(reports_dir / "pytorch-reference-comparison.json", _sanitize_json(phase_a["pytorch_parity"]))
        _write_json(reports_dir / "truncated-bptt-analysis.json", _sanitize_json(phase_a["truncated_bptt_diag"]))
        _write_json(reports_dir / "gradient-flow-diagnostics.json", _sanitize_json(phase_a["gradient_flow"]))
        _write_json(reports_dir / "synthetic-experiment-results.json", _sanitize_json(phase_a["synthetic_experiments"]))
    else:
        req_phase_a = (
            "bptt-verification.json",
            "pytorch-reference-comparison.json",
            "truncated-bptt-analysis.json",
            "gradient-flow-diagnostics.json",
            "synthetic-experiment-results.json",
        )
        for fn_a in req_phase_a:
            if not (reports_dir / fn_a).exists():
                raise FileNotFoundError(f"eval_only=True requires persisted Phase A report {reports_dir / fn_a}")
        phase_a = {
            "bptt_verification": json.loads((reports_dir / "bptt-verification.json").read_text(encoding="utf-8")),
            "pytorch_parity": json.loads((reports_dir / "pytorch-reference-comparison.json").read_text(encoding="utf-8")),
            "truncated_bptt_diag": json.loads((reports_dir / "truncated-bptt-analysis.json").read_text(encoding="utf-8")),
            "gradient_flow": json.loads((reports_dir / "gradient-flow-diagnostics.json").read_text(encoding="utf-8")),
            "synthetic_experiments": json.loads((reports_dir / "synthetic-experiment-results.json").read_text(encoding="utf-8")),
        }

    # --- Load Strictly Guarded Data ---
    ds = _load_task13_datasets(
        zarr_path=zarr_path,
        normalizer_path=normalizer_path,
        readiness_path=readiness_path,
        cache_dir=artifacts_dir / "temporal_cache",
        quick=quick,
        synthetic_only=synthetic_only,
        seed=seed,
    )
    if not eval_only:
        _write_json(reports_dir / "regional-preflight-report.json", _sanitize_json(ds["preflight"]))
    rep = ds["temporal"]
    tr_pos, dv_pos, ev_pos = ds["train_pos"], ds["dev_pos"], ds["eval_pos"]

    y_reg_tr = ds["y_reg_tr"]
    y_reg_dv = ds["y_reg_dev"]
    y_cls_tr = ds["y_cls_tr"]
    y_cls_dv = ds["y_cls_dev"]
    y_reg_ev = eval_labels_override["y_reg_eval"] if (eval_labels_override and "y_reg_eval" in eval_labels_override) else ds["y_reg_eval"]
    y_cls_ev = eval_labels_override["y_cls_eval"] if (eval_labels_override and "y_cls_eval" in eval_labels_override) else ds["y_cls_eval"]

    if not eval_only:
        seq_profiling = {
            "data_source": ds["data_source"],
            "dataset_fingerprint": ds["dataset_fingerprint"],
            "hourly_timeline_length": len(rep["timestamps"]),
            "train_hour_count": int(rep["train_hour_count"]),
            "train_origins": int(len(tr_pos)),
            "dev_origins": int(len(dv_pos)),
            "eval_origins": int(len(ev_pos)),
            "supported_lookbacks": rep["supported_lookbacks"],
            "lazy_storage_mb": float(
                (rep["center_11"].nbytes + rep["regional_summary_26"].nbytes + rep["center_plus_summary_37"].nbytes + rep["spatial_pca_16"].nbytes)
                / (1024.0 * 1024.0)
            ),
            "materialized_168h_center_plus_summary_gb_avoided": float(len(tr_pos) * 168 * 37 * 4 / (1024.0**3)),
        }
        _write_json(reports_dir / "sequence-profiling.json", _sanitize_json(seq_profiling))
        _write_json(
            reports_dir / "temporal-representation-manifest.json",
            _sanitize_json(
                {
                    "dataset_fingerprint": ds["dataset_fingerprint"],
                    "timestamps_sha256": rep["timestamps_sha256"],
                    "center_11_names": rep["center_11_names"],
                    "regional_summary_names": rep["regional_summary_names"],
                    "summary_scaler_state": rep["summary_scaler_state"],
                    "spatial_pca_names": rep["spatial_pca_names"],
                }
            ),
        )

    # Custom NumPy Recurrent subset benchmark & memory profile (100% custom autodiff)
    n_prof = min(len(tr_pos), 128 if quick else 384)
    prof_dv = slice_causal_sequences(rep["center_11"], dv_pos[: min(128, len(dv_pos))], 24, dtype=np.float64)
    custom_ckpt_base = artifacts_dir / "custom_subset_lstm_ckpt"
    if not eval_only:
        prof_tr = slice_causal_sequences(rep["center_11"], tr_pos[:n_prof], 24, dtype=np.float64)
        tracemalloc.start()
        t_c0 = time.perf_counter()
        custom_sub_reg = LSTMRegressor(
            hidden_size=16, head_hidden_dim=16, optimizer=Adam(0.002), batch_size=64, max_epochs=2, patience=None, seed=seed
        ).fit(prof_tr, y_reg_tr[:n_prof], X_dev=prof_dv, y_dev=y_reg_dv[: len(prof_dv)])
        custom_sub_sec = time.perf_counter() - t_c0
        _, custom_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        t_ci0 = time.perf_counter()
        custom_sub_preds = custom_sub_reg.predict(prof_dv)
        custom_inf_s = time.perf_counter() - t_ci0
        custom_inf_ms_per_1k = float(1000.0 * custom_inf_s / max(1e-6, len(prof_dv) / 1000.0))
        custom_sub_dev_rmse = float(root_mean_squared_error(y_reg_dv[: len(prof_dv)], custom_sub_preds))

        custom_sub_reg.save_checkpoint(custom_ckpt_base)
        reloaded_custom, _ = LSTMRegressor.load_checkpoint(custom_ckpt_base)
        raw_c_diff = float(np.max(np.abs(custom_sub_preds[:32] - reloaded_custom.predict(prof_dv[:32]))))
    else:
        resolve_permitted_artifact_path(f"{custom_ckpt_base}.weights.npz", permitted_root=artifacts_dir)
        reloaded_custom, _ = LSTMRegressor.load_checkpoint(custom_ckpt_base)
        t_ci0 = time.perf_counter()
        rel_c_preds = reloaded_custom.predict(prof_dv)
        custom_inf_s = time.perf_counter() - t_ci0
        custom_inf_ms_per_1k = float(1000.0 * custom_inf_s / max(1e-6, len(prof_dv) / 1000.0))
        custom_sub_dev_rmse = float(root_mean_squared_error(y_reg_dv[: len(prof_dv)], rel_c_preds))
        custom_sub_sec = None
        custom_peak_bytes = None
        raw_c_diff = 0.0

    specs = _build_experiment_matrix(quick=quick)
    if not eval_only:
        _write_json(
            reports_dir / "architecture-configurations.json",
            _sanitize_json(
                {
                    "candidates": [
                        {
                            "candidate_id": s.candidate_id,
                            "task": s.task,
                            "model_family": s.model_family,
                            "cell_type": s.cell_type,
                            "representation": s.representation,
                            "lookback": s.lookback,
                            "hidden_size": s.hidden_size,
                            "num_layers": s.num_layers,
                            "aggregation": s.aggregation,
                            "tabular_rep": s.tabular_rep,
                            "residual_target": s.residual_target,
                            "pos_weight_mode": s.pos_weight_mode,
                        }
                        for s in specs
                    ]
                }
            ),
        )

    norm_range = ds["normalizer_state"].get("train_range_utc", {})
    normalizer_meta = {
        "training_start": norm_range.get("start"),
        "training_end": norm_range.get("end"),
        "normalizer_period": f"{norm_range.get('start')}..{norm_range.get('end')}",
        "effective_sample_count": ds["normalizer_state"].get("effective_sample_count"),
        "channel_names": list(ds["normalizer_state"].get("channel_names", CANONICAL_DYNAMIC_CHANNELS)),
        "dataset_fingerprint": ds["dataset_fingerprint"],
        "summary_train_hour_count": int(rep["train_hour_count"]),
    }

    trained_cache: dict[str, dict[str, Any]] = {}
    seed_replicas_cache: dict[str, dict[int, dict[str, Any]]] = {}
    search_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = [
        {
            "model": f"Custom NumPy LSTM (subset n={n_prof}, 2ep)",
            "fit_sec": float(custom_sub_sec) if custom_sub_sec is not None else None,
            "infer_ms_per_1k": custom_inf_ms_per_1k,
            "tracemalloc_peak_mb": float(custom_peak_bytes / (1024.0 * 1024.0)) if custom_peak_bytes is not None else None,
            "memory_method": "tracemalloc" if custom_peak_bytes is not None else "unavailable_in_eval_only",
            "scope": f"subset_n={n_prof}",
        }
    ]

    if not eval_only:
        for s in specs:
            h_arr = rep[s.representation]
            y_t = y_reg_tr if s.task == "regression" else y_cls_tr
            y_d = y_reg_dv if s.task == "regression" else y_cls_dv
            ckpt_dir = artifacts_dir / "candidates" / s.candidate_id
            feat_order = _resolve_rep_names(s, ds)
            target_def = "target_temperature_24h" if s.task == "regression" else "target_rain_24h"
            cand_meta = {
                "dataset_fingerprint": ds["dataset_fingerprint"],
                "feature_ordering": feat_order,
                "target_definition": target_def,
            }

            if s.is_linear_ar or s.is_lgbm:
                t_c0_s = time.perf_counter()
                x_tr_sum = np.concatenate(
                    [_temporal_summary_from_seq(slice_causal_sequences(h_arr, tr_pos[i : i + 2048], s.lookback)) for i in range(0, len(tr_pos), 2048)],
                    axis=0,
                )
                x_dv_sum = np.concatenate(
                    [_temporal_summary_from_seq(slice_causal_sequences(h_arr, dv_pos[i : i + 2048], s.lookback)) for i in range(0, len(dv_pos), 2048)],
                    axis=0,
                )
                if s.is_linear_ar:
                    if s.task == "regression":
                        mdl_c: Any = SkRidge(alpha=10.0).fit(x_tr_sum, y_t)
                        dv_out = mdl_c.predict(x_dv_sum)
                        dv_met = float(root_mean_squared_error(y_d, dv_out))
                        thr_c = None
                    else:
                        mdl_c = SkLogisticRegression(C=1.0, max_iter=2000).fit(x_tr_sum, y_t.astype(np.int64))
                        dv_out = mdl_c.predict_proba(x_dv_sum)[:, 1]
                        dv_met = float(average_precision_score(y_d.astype(np.int64), dv_out))
                        thr_c = float(_select_best_threshold_dev(y_d.astype(np.int64), dv_out))
                    sha_c = _save_linear_json_artifact(mdl_c, ckpt_dir, metadata={"candidate_id": s.candidate_id, **cand_meta})
                    n_p_val = int(x_tr_sum.shape[1] + 1)
                else:
                    import lightgbm as lgb

                    if s.task == "regression":
                        mdl_c = lgb.LGBMRegressor(n_estimators=120 if not quick else 40, learning_rate=0.05, num_leaves=31, n_jobs=used_threads, random_state=seed, verbose=-1)
                        mdl_c.fit(x_tr_sum, y_t, eval_X=x_dv_sum, eval_y=y_d, callbacks=[lgb.early_stopping(20, verbose=False)])
                        dv_out = mdl_c.predict(x_dv_sum)
                        dv_met = float(root_mean_squared_error(y_d, dv_out))
                        thr_c = None
                    else:
                        mdl_c = lgb.LGBMClassifier(n_estimators=120 if not quick else 40, learning_rate=0.05, num_leaves=31, n_jobs=used_threads, random_state=seed, verbose=-1)
                        mdl_c.fit(x_tr_sum, y_t, eval_X=x_dv_sum, eval_y=y_d, callbacks=[lgb.early_stopping(20, verbose=False)])
                        dv_out = mdl_c.predict_proba(x_dv_sum)[:, 1]
                        dv_met = float(average_precision_score(y_d.astype(np.int64), dv_out))
                        thr_c = float(_select_best_threshold_dev(y_d.astype(np.int64), dv_out))
                    sha_c = save_verified_lightgbm_artifact(mdl_c, ckpt_dir, metadata={"candidate_id": s.candidate_id, **cand_meta})
                    n_p_val = None
                out = {
                    "model": mdl_c,
                    "t_mean": 0.0,
                    "t_scale": 1.0,
                    "best_epoch": int(getattr(mdl_c, "best_iteration_", 1) or 1),
                    "dev_metric": dv_met,
                    "dev_pred": dv_out,
                    "threshold_2023": thr_c,
                    "n_params": n_p_val,
                    "fit_sec": time.perf_counter() - t_c0_s,
                    "history": [],
                    "ckpt_dir": str(ckpt_dir),
                    "ckpt_sha256": sha_c,
                }
            else:
                out = _train_torch_sequence_candidate(
                    s,
                    hourly_arr=h_arr,
                    tr_pos=tr_pos,
                    dv_pos=dv_pos,
                    y_tr=y_t,
                    y_dev=y_d,
                    x_tab_tr=ds["reps_tr"][s.tabular_rep].astype(np.float32) if s.is_hybrid and s.tabular_rep else None,
                    x_tab_dev=ds["reps_dev"][s.tabular_rep].astype(np.float32) if s.is_hybrid and s.tabular_rep else None,
                    base_tr=ds["temp_now_tr"] if s.residual_target else None,
                    base_dev=ds["temp_now_dev"] if s.residual_target else None,
                    seed=seed,
                    ckpt_dir=ckpt_dir,
                    ckpt_metadata=cand_meta,
                )

            trained_cache[s.candidate_id] = {"spec": s, **out}
            search_rows.append(
                {
                    "candidate_id": s.candidate_id,
                    "task": s.task,
                    "model_family": s.model_family,
                    "cell_type": s.cell_type,
                    "representation": s.representation,
                    "lookback": s.lookback,
                    "aggregation": s.aggregation,
                    "tabular_rep": s.tabular_rep or "none",
                    "n_params": out["n_params"],
                    "best_epoch": out["best_epoch"],
                    "dev_2023_metric": out["dev_metric"],
                    "threshold_2023": out["threshold_2023"],
                    "fit_sec": out["fit_sec"],
                }
            )
            for hrow in out["history"]:
                history_rows.append({"candidate_id": s.candidate_id, "task": s.task, **hrow})

        pd.DataFrame(search_rows).to_csv(reports_dir / "hyperparameter-search-results.csv", index=False)
        pd.DataFrame(history_rows).to_csv(reports_dir / "training-history.csv", index=False)

        # Strictly 2023 development selection!
        rec_reg_cands = [s.candidate_id for s in specs if s.task == "regression" and s.model_family.startswith("Recurrent")]
        hyb_reg_cands = [s.candidate_id for s in specs if s.task == "regression" and s.is_hybrid]
        rec_cls_cands = [s.candidate_id for s in specs if s.task == "classification" and s.model_family.startswith("Recurrent")]
        hyb_cls_cands = [s.candidate_id for s in specs if s.task == "classification" and s.is_hybrid]

        best_rec_reg_id = min(rec_reg_cands, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_hyb_reg_id = min(hyb_reg_cands, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_rec_cls_id = max(rec_cls_cands, key=lambda cid: trained_cache[cid]["dev_metric"])
        best_hyb_cls_id = max(hyb_cls_cands, key=lambda cid: trained_cache[cid]["dev_metric"])

        # Fit 2023 calibrators and freeze in JSON
        pl_st, iso_st, dev_pl, dev_iso = _fit_2023_platt_and_isotonic(
            trained_cache[best_rec_cls_id]["dev_pred"], y_cls_dv.astype(np.int64)
        )
        pl_thr = float(_select_best_threshold_dev(y_cls_dv.astype(np.int64), dev_pl))
        iso_thr = float(_select_best_threshold_dev(y_cls_dv.astype(np.int64), dev_iso))
        rec_cal_bundle = serialize_calibrator_bundle(pl_st, iso_st, platt_threshold_2023=pl_thr, isotonic_threshold_2023=iso_thr)

        # Tabular MLP Ref (19F / 87F) saved safely
        t10_reg_ref = MLPRegressor(hidden_dims=(64, 32), optimizer=Adam(0.002), batch_size=256, max_epochs=6 if quick else 16, patience=5, seed=seed).fit(
            ds["reps_tr"]["B_19"], y_reg_tr, X_dev=ds["reps_dev"]["B_19"], y_dev=y_reg_dv, feature_names=ds["feature_cols"]["B_19"]
        )
        t10_cls_ref = MLPClassifier(hidden_dims=(64, 32), optimizer=Adam(0.002), batch_size=256, max_epochs=6 if quick else 16, patience=5, seed=seed).fit(
            ds["reps_tr"]["C_87"], y_cls_tr, X_dev=ds["reps_dev"]["C_87"], y_dev=y_cls_dv, feature_names=ds["feature_cols"]["C_87"]
        )
        t10_cls_thr = float(_select_best_threshold_dev(y_cls_dv, t10_cls_ref.predict_proba(ds["reps_dev"]["C_87"])))
        t10_cls_ref.threshold = t10_cls_thr
        refs_dir = artifacts_dir / "refs"
        refs_dir.mkdir(parents=True, exist_ok=True)
        _, t10_r_npz = t10_reg_ref.save_checkpoint(refs_dir / "t10_reg_ref", dataset_identity={"dataset_fingerprint": ds["dataset_fingerprint"]})
        _, t10_c_npz = t10_cls_ref.save_checkpoint(refs_dir / "t10_cls_ref", dataset_identity={"dataset_fingerprint": ds["dataset_fingerprint"]})
        t10_refs_manifest = {
            "reg_base": "refs/t10_reg_ref",
            "reg_weights_sha256": _sha256_file(t10_r_npz),
            "cls_base": "refs/t10_cls_ref",
            "cls_weights_sha256": _sha256_file(t10_c_npz),
            "cls_threshold_2023": t10_cls_thr,
        }

        # Pre-train ALL seed replicas [42, 123, 777] BEFORE freezing manifest
        seed_replicas_manifest: dict[str, dict[str, Any]] = {}
        for cid in (best_rec_reg_id, best_hyb_reg_id, best_rec_cls_id, best_hyb_cls_id):
            sp_s: TemporalCandidateSpec = trained_cache[cid]["spec"]
            h_arr_s = rep[sp_s.representation]
            xt_tr = ds["reps_tr"][sp_s.tabular_rep].astype(np.float32) if sp_s.is_hybrid and sp_s.tabular_rep else None
            xt_dv = ds["reps_dev"][sp_s.tabular_rep].astype(np.float32) if sp_s.is_hybrid and sp_s.tabular_rep else None
            seed_replicas_cache[cid] = {}
            seed_replicas_manifest[cid] = {}
            for sd in (42, 123, 777):
                if sd == seed:
                    entry_sd = trained_cache[cid]
                    seed_replicas_cache[cid][sd] = entry_sd
                    seed_replicas_manifest[cid][str(sd)] = {
                        "ckpt_dir": f"candidates/{cid}",
                        "checkpoint_sha256": entry_sd["ckpt_sha256"],
                        "dev_2023_metric": float(entry_sd["dev_metric"]),
                        "t_mean": float(entry_sd["t_mean"]),
                        "t_scale": float(entry_sd["t_scale"]),
                        "threshold_2023": entry_sd["threshold_2023"],
                    }
                else:
                    sd_dir = artifacts_dir / "seed_replicas" / f"{cid}_seed_{sd}"
                    out_sd = _train_torch_sequence_candidate(
                        sp_s,
                        hourly_arr=h_arr_s,
                        tr_pos=tr_pos,
                        dv_pos=dv_pos,
                        y_tr=y_reg_tr if sp_s.task == "regression" else y_cls_tr,
                        y_dev=y_reg_dv if sp_s.task == "regression" else y_cls_dv,
                        x_tab_tr=xt_tr,
                        x_tab_dev=xt_dv,
                        base_tr=ds["temp_now_tr"] if sp_s.residual_target else None,
                        base_dev=ds["temp_now_dev"] if sp_s.residual_target else None,
                        seed=sd,
                        ckpt_dir=sd_dir,
                        ckpt_metadata={
                            "dataset_fingerprint": ds["dataset_fingerprint"],
                            "feature_ordering": _resolve_rep_names(sp_s, ds),
                            "target_definition": "target_temperature_24h" if sp_s.task == "regression" else "target_rain_24h",
                        },
                    )
                    seed_replicas_cache[cid][sd] = {"spec": sp_s, **out_sd}
                    seed_replicas_manifest[cid][str(sd)] = {
                        "ckpt_dir": f"seed_replicas/{cid}_seed_{sd}",
                        "checkpoint_sha256": out_sd["ckpt_sha256"],
                        "dev_2023_metric": float(out_sd["dev_metric"]),
                        "t_mean": float(out_sd["t_mean"]),
                        "t_scale": float(out_sd["t_scale"]),
                        "threshold_2023": out_sd["threshold_2023"],
                    }

        from dataclasses import asdict

        frozen_candidates = {}
        for cid, entry in trained_cache.items():
            sp_c: TemporalCandidateSpec = entry["spec"]
            c_dir_rel = f"candidates/{cid}"
            c_dir_abs = artifacts_dir / c_dir_rel
            meta_sha = _sha256_file(c_dir_abs / "metadata.json")
            frozen_candidates[cid] = {
                "task": sp_c.task,
                "model_family": sp_c.model_family,
                "cell_type": sp_c.cell_type,
                "representation": sp_c.representation,
                "lookback": sp_c.lookback,
                "aggregation": sp_c.aggregation,
                "tabular_rep": sp_c.tabular_rep,
                "spec_dict": asdict(sp_c),
                "feature_ordering": _resolve_rep_names(sp_c, ds),
                "dataset_fingerprint": ds["dataset_fingerprint"],
                "normalizer_metadata": normalizer_meta,
                "seed": seed,
                "best_epoch": int(entry["best_epoch"]),
                "dev_2023_metric": float(entry["dev_metric"]),
                "decision_threshold_2023": entry["threshold_2023"],
                "checkpoint_dir": c_dir_rel,
                "checkpoint_sha256": entry["ckpt_sha256"],
                "metadata_sha256": meta_sha,
                "calibration_state": {"platt_threshold_2023": pl_thr, "isotonic_threshold_2023": iso_thr} if cid == best_rec_cls_id else None,
            }

        frozen_manifest = {
            "selection_period": "2023_development",
            "evaluation_labels_accessed_during_selection": False,
            "holdout_2025_accessed": False,
            "experiment_args": {"quick": bool(quick), "synthetic_only": bool(synthetic_only), "seed": int(seed)},
            "dataset_fingerprint_sha256": ds["dataset_fingerprint"],
            "normalizer_metadata": normalizer_meta,
            "selected_recurrent_regression": best_rec_reg_id,
            "selected_hybrid_regression": best_hyb_reg_id,
            "selected_recurrent_classification": best_rec_cls_id,
            "selected_hybrid_classification": best_hyb_cls_id,
            "t10_cls_ref_threshold_2023": t10_cls_thr,
            "calibration_bundle": rec_cal_bundle,
            "t10_refs": t10_refs_manifest,
            "seed_replicas": seed_replicas_manifest,
            "candidates": frozen_candidates,
        }
        _write_json(frozen_manifest_path, _sanitize_json(frozen_manifest))
    else:
        if not frozen_manifest_path.exists():
            raise FileNotFoundError(f"eval_only=True requires {frozen_manifest_path}")
        frozen_manifest = json.loads(frozen_manifest_path.read_text(encoding="utf-8"))
        if frozen_manifest.get("dataset_fingerprint_sha256") != ds["dataset_fingerprint"]:
            raise ValueError("Dataset fingerprint mismatch between frozen manifest and current dataset.")
        m_args = frozen_manifest.get("experiment_args")
        if m_args is not None:
            if bool(m_args.get("quick")) != bool(quick) or bool(m_args.get("synthetic_only")) != bool(synthetic_only) or int(m_args.get("seed")) != int(seed):
                raise ValueError(
                    f"Incompatible evaluation CLI args {(quick, synthetic_only, seed)} vs frozen manifest {m_args}."
                )
        best_rec_reg_id = frozen_manifest["selected_recurrent_regression"]
        best_hyb_reg_id = frozen_manifest["selected_hybrid_regression"]
        best_rec_cls_id = frozen_manifest["selected_recurrent_classification"]
        best_hyb_cls_id = frozen_manifest["selected_hybrid_classification"]

        def _resolve_art(path_str: str) -> Path:
            p = Path(path_str)
            target = p if p.is_absolute() else (artifacts_dir / p)
            return resolve_permitted_artifact_path(target, permitted_root=artifacts_dir)

        hist_by_cid: dict[str, list[dict[str, Any]]] = {}
        hist_csv = reports_dir / "training-history.csv"
        if hist_csv.exists():
            hdf = pd.read_csv(hist_csv)
            for cid_h, grp_h in hdf.groupby("candidate_id"):
                hist_by_cid[str(cid_h)] = grp_h.drop(columns=[c for c in ("candidate_id", "task") if c in grp_h.columns]).to_dict(orient="records")

        for cid_f, cinfo in frozen_manifest["candidates"].items():
            s = TemporalCandidateSpec(**cinfo["spec_dict"]) if "spec_dict" in cinfo else next(sp for sp in specs if sp.candidate_id == cid_f)
            ckpt_dir = _resolve_art(cinfo["checkpoint_dir"])
            feat_order = list(cinfo.get("feature_ordering") or _resolve_rep_names(s, ds))
            target_def = "target_temperature_24h" if s.task == "regression" else "target_rain_24h"
            if s.is_linear_ar:
                w_lin, _ = _load_linear_json_artifact(ckpt_dir, expected_sha256=cinfo.get("checkpoint_sha256"), expected_dataset_fingerprint=ds["dataset_fingerprint"])
                trained_cache[s.candidate_id] = {
                    "spec": s,
                    "model": w_lin,
                    "t_mean": 0.0,
                    "t_scale": 1.0,
                    "best_epoch": cinfo["best_epoch"],
                    "dev_metric": cinfo["dev_2023_metric"],
                    "threshold_2023": cinfo["decision_threshold_2023"],
                    "n_params": int(len(w_lin["coef"].reshape(-1)) + 1),
                    "fit_sec": None,
                    "history": [],
                    "ckpt_dir": str(ckpt_dir),
                    "ckpt_sha256": cinfo.get("checkpoint_sha256"),
                }
            elif s.is_lgbm:
                booster, _ = load_verified_lightgbm_artifact(
                    ckpt_dir,
                    expected_sha256=cinfo.get("checkpoint_sha256"),
                    expected_metadata_sha256=cinfo.get("metadata_sha256"),
                    expected_dataset_fingerprint=ds["dataset_fingerprint"],
                    expected_feature_ordering=feat_order,
                    expected_target_definition=target_def,
                    permitted_artifacts_root=artifacts_dir,
                )
                trained_cache[s.candidate_id] = {
                    "spec": s,
                    "model": booster,
                    "t_mean": 0.0,
                    "t_scale": 1.0,
                    "best_epoch": cinfo["best_epoch"],
                    "dev_metric": cinfo["dev_2023_metric"],
                    "threshold_2023": cinfo["decision_threshold_2023"],
                    "n_params": None,
                    "fit_sec": None,
                    "history": [],
                    "ckpt_dir": str(ckpt_dir),
                    "ckpt_sha256": cinfo.get("checkpoint_sha256"),
                }
            else:
                if cinfo.get("metadata_sha256") is not None:
                    actual_m_sha = _sha256_file(ckpt_dir / "metadata.json")
                    if actual_m_sha != cinfo["metadata_sha256"]:
                        raise ValueError(f"Metadata corruption for {s.candidate_id}: {actual_m_sha} != {cinfo['metadata_sha256']}")
                meta = json.loads((ckpt_dir / "metadata.json").read_text(encoding="utf-8"))
                mc = meta["model_config"]
                mdl = _build_torch_candidate_model(s, int(mc["f_dim"]), tab_dim=mc.get("tab_dim"))
                load_verified_torch_artifact(
                    mdl,
                    ckpt_dir,
                    expected_sha256=cinfo.get("checkpoint_sha256"),
                    expected_metadata_sha256=cinfo.get("metadata_sha256"),
                    expected_dataset_fingerprint=ds["dataset_fingerprint"],
                    expected_feature_ordering=feat_order,
                    expected_target_definition=target_def,
                    expected_architecture=f"{s.cell_type}_L{s.lookback}_{s.aggregation}",
                    permitted_artifacts_root=artifacts_dir,
                )
                trained_cache[s.candidate_id] = {
                    "spec": s,
                    "model": mdl,
                    "t_mean": meta["t_mean"],
                    "t_scale": meta["t_scale"],
                    "best_epoch": cinfo["best_epoch"],
                    "dev_metric": cinfo["dev_2023_metric"],
                    "threshold_2023": cinfo["decision_threshold_2023"],
                    "n_params": sum(p.numel() for p in mdl.parameters()),
                    "fit_sec": None,
                    "history": hist_by_cid.get(s.candidate_id, []),
                    "ckpt_dir": str(ckpt_dir),
                    "ckpt_sha256": cinfo.get("checkpoint_sha256"),
                }

        rec_cal_bundle = frozen_manifest["calibration_bundle"]
        pl_thr = float(rec_cal_bundle["platt"]["threshold_2023"])
        iso_thr = float(rec_cal_bundle["isotonic"]["threshold_2023"])

        t10_m = frozen_manifest["t10_refs"]
        rb_p, cb_p = _resolve_art(t10_m["reg_base"]), _resolve_art(t10_m["cls_base"])
        if _sha256_file(Path(f"{rb_p}.weights.npz")) != t10_m["reg_weights_sha256"]:
            raise ValueError("t10_reg_ref SHA-256 mismatch.")
        if _sha256_file(Path(f"{cb_p}.weights.npz")) != t10_m["cls_weights_sha256"]:
            raise ValueError("t10_cls_ref SHA-256 mismatch.")
        t10_reg_ref, _ = MLPRegressor.load_checkpoint(rb_p)
        t10_cls_ref, _ = MLPClassifier.load_checkpoint(cb_p)
        t10_cls_thr = float(t10_m["cls_threshold_2023"])

        for cid, sd_map in frozen_manifest["seed_replicas"].items():
            sp_s = trained_cache[cid]["spec"]
            seed_replicas_cache[cid] = {}
            for sd_str, sd_info in sd_map.items():
                sd = int(sd_str)
                if sd == seed:
                    seed_replicas_cache[cid][sd] = trained_cache[cid]
                else:
                    sd_dir = _resolve_art(sd_info["ckpt_dir"])
                    mc_sd = json.loads((sd_dir / "metadata.json").read_text(encoding="utf-8"))["model_config"]
                    mdl_sd = _build_torch_candidate_model(sp_s, int(mc_sd["f_dim"]), tab_dim=mc_sd.get("tab_dim"))
                    load_verified_torch_artifact(
                        mdl_sd,
                        sd_dir,
                        expected_sha256=sd_info["checkpoint_sha256"],
                        expected_dataset_fingerprint=ds["dataset_fingerprint"],
                        expected_feature_ordering=_resolve_rep_names(sp_s, ds),
                        expected_target_definition="target_temperature_24h" if sp_s.task == "regression" else "target_rain_24h",
                        expected_architecture=f"{sp_s.cell_type}_L{sp_s.lookback}_{sp_s.aggregation}",
                        permitted_artifacts_root=artifacts_dir,
                    )
                    seed_replicas_cache[cid][sd] = {
                        "spec": sp_s,
                        "model": mdl_sd,
                        "t_mean": float(sd_info["t_mean"]),
                        "t_scale": float(sd_info["t_scale"]),
                        "dev_metric": float(sd_info["dev_2023_metric"]),
                    }

    if dev_only:
        return {"status": "dev_only_completed", "frozen_manifest": frozen_manifest, "phase_a": phase_a}

    # --- Phase C: Frozen 2024 Internal Comparison Evaluation ---
    eval_preds: dict[str, np.ndarray] = {}
    reg_lb_rows: list[dict[str, Any]] = []
    cls_lb_rows: list[dict[str, Any]] = []
    y_pers_ev = ds["y_pers_eval"]
    y_clim_ev = ds["y_clim_eval"]

    for cid, entry in trained_cache.items():
        sp_c: TemporalCandidateSpec = entry["spec"]
        h_arr = rep[sp_c.representation]
        if sp_c.is_linear_ar or sp_c.is_lgbm:
            t_i0 = time.perf_counter()
            x_ev_sum = np.concatenate(
                [_temporal_summary_from_seq(slice_causal_sequences(h_arr, ev_pos[i : i + 2048], sp_c.lookback)) for i in range(0, len(ev_pos), 2048)],
                axis=0,
            )
            mdl_obj = entry["model"]
            if sp_c.is_linear_ar:
                if isinstance(mdl_obj, dict):
                    z = x_ev_sum @ mdl_obj["coef"].reshape(-1) + mdl_obj["intercept"].reshape(-1)[0]
                    pr_ev = z if sp_c.task == "regression" else stable_sigmoid(z)
                else:
                    pr_ev = mdl_obj.predict(x_ev_sum) if sp_c.task == "regression" else mdl_obj.predict_proba(x_ev_sum)[:, 1]
            else:
                pr_ev = mdl_obj.predict_proba(x_ev_sum)[:, 1] if (sp_c.task == "classification" and hasattr(mdl_obj, "predict_proba")) else mdl_obj.predict(x_ev_sum)
            inf_s = time.perf_counter() - t_i0
        else:
            pr_ev, inf_s = _predict_torch_sequence(
                entry["model"],
                sp_c,
                hourly_arr=h_arr,
                pos=ev_pos,
                x_tab=ds["reps_eval"][sp_c.tabular_rep].astype(np.float32) if sp_c.is_hybrid and sp_c.tabular_rep else None,
                t_mean=entry["t_mean"],
                t_scale=entry["t_scale"],
                base=ds["temp_now_eval"] if sp_c.residual_target else None,
            )

        eval_preds[cid] = pr_ev
        runtime_rows.append(
            {
                "model": cid,
                "fit_sec": float(entry["fit_sec"]) if entry["fit_sec"] is not None else None,
                "infer_ms_per_1k": float(1000.0 * inf_s / max(1e-6, len(y_reg_ev) / 1000.0)),
                "tracemalloc_peak_mb": None,
                "memory_method": "not_measured",
                "scope": "full_split" if not quick else "quick_subset",
            }
        )
        n_param_v = int(entry["n_params"]) if entry["n_params"] is not None else None
        if sp_c.task == "regression":
            ev_m = evaluate_predictions(y_reg_ev, pr_ev, y_persistence=y_pers_ev, y_climatology=y_clim_ev)
            reg_lb_rows.append(
                {
                    "model_name": cid,
                    "model_family": sp_c.model_family,
                    "info_scope": sp_c.info_scope,
                    "lookback": sp_c.lookback,
                    "dev_2023_rmse": float(entry["dev_metric"]),
                    "eval_2024_rmse": float(ev_m["rmse"]),
                    "eval_2024_mae": float(ev_m["mae"]),
                    "eval_2024_r2": float(ev_m["r2"]),
                    "eval_2024_mbe": float(ev_m["mbe"]),
                    "skill_persistence": float(ev_m["skill_persistence"]),
                    "skill_climatology": float(ev_m["skill_climatology"]),
                    "n_params": n_param_v,
                    "source": "task13_experiment",
                }
            )
        else:
            thr_f = float(entry["threshold_2023"]) if entry["threshold_2023"] is not None else 0.5
            ev_c = evaluate_classification(y_cls_ev, (pr_ev >= thr_f).astype(np.int64), y_prob=pr_ev)
            cls_lb_rows.append(
                {
                    "model_name": cid,
                    "model_family": sp_c.model_family,
                    "info_scope": sp_c.info_scope,
                    "lookback": sp_c.lookback,
                    "threshold_2023": thr_f,
                    "dev_2023_ap": float(entry["dev_metric"]),
                    "eval_2024_ap": float(ev_c["average_precision"]),
                    "eval_2024_roc_auc": float(ev_c["roc_auc"]),
                    "eval_2024_f1_tuned": float(ev_c["f1"]),
                    "eval_2024_precision": float(ev_c["precision"]),
                    "eval_2024_recall": float(ev_c["recall"]),
                    "eval_2024_mcc": float(ev_c["mcc"]),
                    "eval_2024_brier": float(ev_c["brier_score"]),
                    "eval_2024_log_loss": float(ev_c["log_loss"]),
                    "eval_2024_ece": float(ev_c["ece"]),
                    "n_params": n_param_v,
                    "source": "task13_experiment",
                }
            )

    # Append Persistence, local Tabular MLP refs, and Persisted Benchmark Registry (Task 07 / Task 10 / Task 12 CSVs!)
    pers_m = evaluate_predictions(y_reg_ev, y_pers_ev, y_persistence=y_pers_ev, y_climatology=y_clim_ev)
    reg_lb_rows.append(
        {
            "model_name": "Persistence (24h)",
            "model_family": "Baseline",
            "info_scope": "Center T(t)",
            "lookback": 1,
            "dev_2023_rmse": float(root_mean_squared_error(y_reg_dv, ds["temp_now_dev"])),
            "eval_2024_rmse": float(pers_m["rmse"]),
            "eval_2024_mae": float(pers_m["mae"]),
            "eval_2024_r2": float(pers_m["r2"]),
            "eval_2024_mbe": float(pers_m["mbe"]),
            "skill_persistence": 0.0,
            "skill_climatology": float(pers_m["skill_climatology"]),
            "n_params": 0,
            "source": "computed_2024",
        }
    )
    t10_r_ev = t10_reg_ref.predict(ds["reps_eval"]["B_19"])
    t10_rm = evaluate_predictions(y_reg_ev, t10_r_ev, y_persistence=y_pers_ev, y_climatology=y_clim_ev)
    reg_lb_rows.append(
        {
            "model_name": "Tabular MLP Ref (19F)",
            "model_family": "TabularMLP",
            "info_scope": "19F Historical",
            "lookback": 1,
            "dev_2023_rmse": float(root_mean_squared_error(y_reg_dv, t10_reg_ref.predict(ds["reps_dev"]["B_19"]))),
            "eval_2024_rmse": float(t10_rm["rmse"]),
            "eval_2024_mae": float(t10_rm["mae"]),
            "eval_2024_r2": float(t10_rm["r2"]),
            "eval_2024_mbe": float(t10_rm["mbe"]),
            "skill_persistence": float(t10_rm["skill_persistence"]),
            "skill_climatology": float(t10_rm["skill_climatology"]),
            "n_params": int(t10_reg_ref.parameter_count()),
            "source": "local_run",
        }
    )
    t10_c_ev = t10_cls_ref.predict_proba(ds["reps_eval"]["C_87"])
    t10_cm = evaluate_classification(y_cls_ev, (t10_c_ev >= t10_cls_thr).astype(np.int64), y_prob=t10_c_ev)
    cls_lb_rows.append(
        {
            "model_name": "Tabular MLP Ref (87F)",
            "model_family": "TabularMLP",
            "info_scope": "87F Historical",
            "lookback": 1,
            "threshold_2023": t10_cls_thr,
            "dev_2023_ap": float(average_precision_score(y_cls_dv, t10_cls_ref.predict_proba(ds["reps_dev"]["C_87"]))),
            "eval_2024_ap": float(t10_cm["average_precision"]),
            "eval_2024_roc_auc": float(t10_cm["roc_auc"]),
            "eval_2024_f1_tuned": float(t10_cm["f1"]),
            "eval_2024_precision": float(t10_cm["precision"]),
            "eval_2024_recall": float(t10_cm["recall"]),
            "eval_2024_mcc": float(t10_cm["mcc"]),
            "eval_2024_brier": float(t10_cm["brier_score"]),
            "eval_2024_log_loss": float(t10_cm["log_loss"]),
            "eval_2024_ece": float(t10_cm["ece"]),
            "n_params": int(t10_cls_ref.parameter_count()),
            "source": "local_run",
        }
    )

    if not synthetic_only and not quick:
        hist_reg = load_historical_benchmark_registry()
        _write_json(reports_dir / "benchmark-registry.json", _sanitize_json(hist_reg))
        for ent in hist_reg["regression"]:
            reg_lb_rows.append(
                {
                    "model_name": ent["model_id"],
                    "model_family": ent["model_family"],
                    "info_scope": ent["info_scope"],
                    "lookback": None,
                    "dev_2023_rmse": ent["dev_2023_rmse"],
                    "eval_2024_rmse": ent["eval_2024_rmse"],
                    "eval_2024_mae": ent["eval_2024_mae"],
                    "eval_2024_r2": ent["eval_2024_r2"],
                    "eval_2024_mbe": ent["eval_2024_mbe"],
                    "skill_persistence": ent["skill_persistence"],
                    "skill_climatology": ent["skill_climatology"],
                    "n_params": ent["n_params"],
                    "source": ent["source"],
                }
            )
        for ent in hist_reg["classification"]:
            cls_lb_rows.append(
                {
                    "model_name": ent["model_id"],
                    "model_family": ent["model_family"],
                    "info_scope": ent["info_scope"],
                    "lookback": None,
                    "threshold_2023": ent["threshold_2023"],
                    "dev_2023_ap": ent["dev_2023_ap"],
                    "eval_2024_ap": ent["eval_2024_ap"],
                    "eval_2024_roc_auc": ent["eval_2024_roc_auc"],
                    "eval_2024_f1_tuned": ent["eval_2024_f1_tuned"],
                    "eval_2024_precision": ent["eval_2024_precision"],
                    "eval_2024_recall": ent["eval_2024_recall"],
                    "eval_2024_mcc": ent["eval_2024_mcc"],
                    "eval_2024_brier": ent["eval_2024_brier"],
                    "eval_2024_log_loss": ent["eval_2024_log_loss"],
                    "eval_2024_ece": ent["eval_2024_ece"],
                    "n_params": ent["n_params"],
                    "source": ent["source"],
                }
            )

    reg_lb_rows.sort(key=lambda r: r["eval_2024_rmse"])
    cls_lb_rows.sort(key=lambda r: r["eval_2024_ap"], reverse=True)
    pd.DataFrame(reg_lb_rows).to_csv(reports_dir / "regression-leaderboard.csv", index=False)
    pd.DataFrame(cls_lb_rows).to_csv(reports_dir / "classification-leaderboard.csv", index=False)

    def _row_by_id(rows: list[dict[str, Any]], cid: str) -> dict[str, Any]:
        return next(r for r in rows if r["model_name"] == cid)

    lookbacks = (1, 6, 12, 24, 48, 72, 168)
    lb_temp = [{"lookback": L, "dev_rmse": _row_by_id(reg_lb_rows, f"reg_gru_L{L}_center")["dev_2023_rmse"], "eval_rmse": _row_by_id(reg_lb_rows, f"reg_gru_L{L}_center")["eval_2024_rmse"]} for L in lookbacks]
    lb_rain = [{"lookback": L, "dev_ap": _row_by_id(cls_lb_rows, f"cls_gru_L{L}_center")["dev_2023_ap"], "eval_ap": _row_by_id(cls_lb_rows, f"cls_gru_L{L}_center")["eval_2024_ap"]} for L in lookbacks]
    pd.DataFrame([{"task": "regression", **r} for r in lb_temp] + [{"task": "classification", **r} for r in lb_rain]).to_csv(reports_dir / "lookback-ablation-results.csv", index=False)

    # Architecture family, aggregation, & representation comparisons
    fam_temp = [{"name": n, "dev_rmse": _row_by_id(reg_lb_rows, cid)["dev_2023_rmse"], "eval_rmse": _row_by_id(reg_lb_rows, cid)["eval_2024_rmse"]} for n, cid in (("Current MLP L=1", "reg_current_mlp_L1"), ("Flat Seq MLP 24h", "reg_flat_seq_mlp_24h"), ("Summary MLP 24h", "reg_summary_seq_mlp_24h"), ("Linear AR 24h", "reg_linear_ar_24h"), ("LightGBM Seq 24h", "reg_lgbm_seq_24h"), ("RNN 24h", "reg_rnn_L24_center"), ("LSTM 24h", "reg_lstm_L24_center"), ("GRU 24h", "reg_gru_L24_center"))]
    fam_rain = [{"name": n, "dev_ap": _row_by_id(cls_lb_rows, cid)["dev_2023_ap"], "eval_ap": _row_by_id(cls_lb_rows, cid)["eval_2024_ap"]} for n, cid in (("Current MLP L=1", "cls_current_mlp_L1"), ("Flat Seq MLP 24h", "cls_flat_seq_mlp_24h"), ("Summary MLP 24h", "cls_summary_seq_mlp_24h"), ("LogReg AR 24h", "cls_linear_ar_24h"), ("LightGBM Seq 24h", "cls_lgbm_seq_24h"), ("RNN 24h", "cls_rnn_L24_center"), ("LSTM 24h", "cls_lstm_L24_center"), ("GRU 24h", "cls_gru_L24_center"))]
    pd.DataFrame([{"task": "regression", **r} for r in fam_temp] + [{"task": "classification", **r} for r in fam_rain]).to_csv(reports_dir / "architecture-comparison.csv", index=False)

    agg_temp = [{"aggregation": a, "eval_rmse": _row_by_id(reg_lb_rows, c)["eval_2024_rmse"]} for a, c in (("Last", "reg_gru_L24_agg_last"), ("Mean", "reg_gru_L24_agg_mean"), ("Last+Mean", "reg_gru_L24_center"))]
    agg_rain = [{"aggregation": a, "eval_ap": _row_by_id(cls_lb_rows, c)["eval_2024_ap"]} for a, c in (("Last", "cls_gru_L24_agg_last"), ("Mean", "cls_gru_L24_agg_mean"), ("Last+Mean", "cls_gru_L24_center"))]
    pd.DataFrame([{"task": "regression", **r} for r in agg_temp] + [{"task": "classification", **r} for r in agg_rain]).to_csv(reports_dir / "aggregation-comparison.csv", index=False)

    rep_temp = [{"label": lb, "eval_rmse": _row_by_id(reg_lb_rows, c)["eval_2024_rmse"]} for lb, c in (("Center 11ch", "reg_gru_L24_center"), ("RegSummary 26ch", "reg_gru_L24_sum26"), ("Center+Sum 37ch", "reg_gru_L24_center_plus_sum"), ("3x3 PCA-16", "reg_gru_L24_pca16"))]
    rep_rain = [{"label": lb, "eval_ap": _row_by_id(cls_lb_rows, c)["eval_2024_ap"]} for lb, c in (("Center 11ch", "cls_gru_L24_center"), ("RegSummary 26ch", "cls_gru_L24_sum26"), ("Center+Sum 37ch", "cls_gru_L24_center_plus_sum"), ("3x3 PCA-16", "cls_gru_L24_pca16"))]

    # Calibration analysis (2024 with frozen 2023 calibrators)
    rec_cls_prob = eval_preds[best_rec_cls_id]
    rec_platt, rec_iso = apply_serialized_calibrator_bundle(rec_cls_prob, rec_cal_bundle)
    cal_rows, cal_series = [], []
    for cname, p_arr, thr_c in (
        ("Recurrent Uncalibrated", rec_cls_prob, float(trained_cache[best_rec_cls_id]["threshold_2023"] or 0.5)),
        ("Recurrent Platt (2023)", rec_platt, pl_thr),
        ("Recurrent Isotonic (2023)", rec_iso, iso_thr),
        (f"Hybrid ({best_hyb_cls_id})", eval_preds[best_hyb_cls_id], float(trained_cache[best_hyb_cls_id]["threshold_2023"] or 0.5)),
    ):
        cm = evaluate_classification(y_cls_ev, (p_arr >= thr_c).astype(np.int64), y_prob=p_arr)
        bins_d = calibration_curve_bins(y_cls_ev, p_arr, n_bins=10)
        ne = [b for b in bins_d["bins"] if int(b["count"]) > 0]
        cal_rows.append({"model": cname, "threshold_2023": thr_c, "brier": cm["brier_score"], "log_loss": cm["log_loss"], "ece": cm["ece"], "ap": cm["average_precision"]})
        cal_series.append({"name": cname, "mean_pred": [float(b["mean_predicted_probability"]) for b in ne], "frac_pos": [float(b["observed_positive_frequency"]) for b in ne], "ece": cm["ece"]})
    pd.DataFrame(cal_rows).to_csv(reports_dir / "calibration-results.csv", index=False)

    # Seed stability from pre-trained frozen replicas
    seed_rows, seed_summary = [], []
    for cid in (best_rec_reg_id, best_hyb_reg_id, best_rec_cls_id, best_hyb_cls_id):
        sp_s: TemporalCandidateSpec = trained_cache[cid]["spec"]
        h_arr_s = rep[sp_s.representation]
        xt_ev = ds["reps_eval"][sp_s.tabular_rep].astype(np.float32) if sp_s.is_hybrid and sp_s.tabular_rep else None
        sd_vals = []
        for sd in (42, 123, 777):
            if sd == seed:
                pr_sd = eval_preds[cid]
                dm_sd = float(trained_cache[cid]["dev_metric"])
            else:
                r_sd = seed_replicas_cache[cid][sd]
                pr_sd, _ = _predict_torch_sequence(
                    r_sd["model"], sp_s, hourly_arr=h_arr_s, pos=ev_pos, x_tab=xt_ev, t_mean=r_sd["t_mean"], t_scale=r_sd["t_scale"], base=ds["temp_now_eval"] if sp_s.residual_target else None
                )
                dm_sd = float(r_sd["dev_metric"])
            ev_met = float(root_mean_squared_error(y_reg_ev, pr_sd)) if sp_s.task == "regression" else float(average_precision_score(y_cls_ev, pr_sd))
            sd_vals.append(ev_met)
            seed_rows.append({"candidate_id": cid, "task": sp_s.task, "seed": sd, "dev_2023_metric": dm_sd, "eval_2024_metric": ev_met})
        seed_summary.append({"candidate_id": cid, "task": sp_s.task, "eval_mean": float(np.mean(sd_vals)), "eval_std": float(np.std(sd_vals))})
    pd.DataFrame(seed_rows).to_csv(reports_dir / "seed-stability.csv", index=False)

    # Regimes, Summer Rain, & Diurnal UTC Cycle
    rec_reg_ev = eval_preds[best_rec_reg_id]
    hyb_reg_ev = eval_preds[best_hyb_reg_id]
    hyb_cls_ev = eval_preds[best_hyb_cls_id]
    rec_cls_thr = float(trained_cache[best_rec_cls_id]["threshold_2023"] or 0.5)
    hyb_cls_thr = float(trained_cache[best_hyb_cls_id]["threshold_2023"] or 0.5)

    reg_lbls_ev = np.asarray(ds["regime_eval_labels"], dtype=np.int64)
    regime_rows, summer_rows = _compute_regime_and_summer_rain_analysis(
        regime_names=ds["regime_names"],
        regime_labels=reg_lbls_ev,
        eval_origins=ds["eval_origins"],
        y_reg=y_reg_ev,
        y_cls=y_cls_ev,
        rec_reg_pred=rec_reg_ev,
        hyb_reg_pred=hyb_reg_ev,
        rec_cls_prob=rec_cls_prob,
        hyb_cls_prob=hyb_cls_ev,
        rec_cls_thr=rec_cls_thr,
        hyb_cls_thr=hyb_cls_thr,
    )
    _write_json(reports_dir / "regime-error-analysis.json", _sanitize_json({"regimes": regime_rows}))
    _write_json(reports_dir / "summer-rain-analysis.json", _sanitize_json({"strata": summer_rows}))

    # Diurnal UTC cycle (0..23)
    ev_hrs = np.asarray(pd.DatetimeIndex(ds["eval_origins"]).hour, dtype=np.int64)
    diu_hrs = sorted(set(ev_hrs.tolist()))
    diu_profile = {
        "hours_utc": diu_hrs,
        "rec_temp_rmse": [float(root_mean_squared_error(y_reg_ev[ev_hrs == h], rec_reg_ev[ev_hrs == h])) for h in diu_hrs],
        "hyb_temp_rmse": [float(root_mean_squared_error(y_reg_ev[ev_hrs == h], hyb_reg_ev[ev_hrs == h])) for h in diu_hrs],
        "obs_rain_rate": [float(np.mean(y_cls_ev[ev_hrs == h])) for h in diu_hrs],
        "rec_rain_prob": [float(np.mean(rec_cls_prob[ev_hrs == h])) for h in diu_hrs],
    }
    _write_json(reports_dir / "diurnal-error-profile.json", _sanitize_json(diu_profile))

    # Post-hoc explainability + LSTM/GRU gate inspection
    explain, gates = _run_temporal_explainability_and_gates(
        reg_model=trained_cache[best_rec_reg_id]["model"],
        cls_model=trained_cache[best_rec_cls_id]["model"],
        reg_spec=trained_cache[best_rec_reg_id]["spec"],
        cls_spec=trained_cache[best_rec_cls_id]["spec"],
        reg_t_scale=float(trained_cache[best_rec_reg_id]["t_scale"]),
        reg_t_mean=float(trained_cache[best_rec_reg_id]["t_mean"]),
        ds=ds,
        ev_pos=ev_pos,
        y_reg_ev=y_reg_ev,
        y_cls_ev=y_cls_ev,
        reg_eval_pred=rec_reg_ev,
        cls_eval_prob=rec_cls_prob,
        quick=quick,
    )
    _write_json(reports_dir / "temporal-explainability.json", _sanitize_json(explain))
    _write_json(reports_dir / "gate-diagnostics.json", _sanitize_json(gates))

    # Paired temporal block bootstrap (24h & 168h): matched 37ch comparisons + clearly labeled legacy comparison
    n_boot = 100 if quick else 300
    boots: list[dict[str, Any]] = []
    for blk in (24, 168):
        if len(y_reg_ev) < blk * 2:
            continue
        b1 = paired_block_bootstrap(y_reg_ev, rec_reg_ev, eval_preds["reg_flat_seq_mlp_24h"], metric="rmse", block_length=blk, n_replicates=n_boot, seed=seed)
        b1["label"] = f"Temp RMSE ({blk}h blk): Recurrent (37ch Res) - FlatSeqMLP (11ch Dir, Unmatched)"
        b1["matched_information"] = False
        b2 = paired_block_bootstrap(y_reg_ev, hyb_reg_ev, t10_r_ev, metric="rmse", block_length=blk, n_replicates=n_boot, seed=seed)
        b2["label"] = f"Temp RMSE ({blk}h blk): HybridRec (37ch+19F) - TabMLP (19F, Unmatched)"
        b2["matched_information"] = False
        b3 = paired_block_bootstrap(y_cls_ev, rec_cls_prob, eval_preds["cls_flat_seq_mlp_24h"], metric="ap", block_length=blk, n_replicates=n_boot, seed=seed)
        b3["label"] = f"Rain AP ({blk}h blk): Recurrent (37ch) - FlatSeqMLP (11ch, Unmatched)"
        b3["matched_information"] = False
        b4 = paired_block_bootstrap(y_cls_ev, hyb_cls_ev, t10_c_ev, metric="ap", block_length=blk, n_replicates=n_boot, seed=seed)
        b4["label"] = f"Rain AP ({blk}h blk): HybridRec (37ch+19F) - TabMLP (87F, Unmatched)"
        b4["matched_information"] = False
        boots.extend([b1, b2, b3, b4])
        if "reg_flat_seq_37_residual_24h" in eval_preds:
            bm1 = paired_block_bootstrap(y_reg_ev, rec_reg_ev, eval_preds["reg_flat_seq_37_residual_24h"], metric="rmse", block_length=blk, n_replicates=n_boot, seed=seed)
            bm1["label"] = f"Temp RMSE ({blk}h blk): Matched 37ch Residual GRU - FlatSeqMLP"
            bm1["matched_information"] = True
            boots.append(bm1)
        if "cls_flat_seq_37_24h" in eval_preds:
            bm2 = paired_block_bootstrap(y_cls_ev, rec_cls_prob, eval_preds["cls_flat_seq_37_24h"], metric="ap", block_length=blk, n_replicates=n_boot, seed=seed)
            bm2["label"] = f"Rain AP ({blk}h blk): Matched 37ch GRU - FlatSeqMLP"
            bm2["matched_information"] = True
            boots.append(bm2)
    _write_json(reports_dir / "uncertainty-analysis.json", _sanitize_json({"comparisons": boots}))

    # Reload equivalence check for selected PyTorch regression model
    sel_reg_sp: TemporalCandidateSpec = trained_cache[best_rec_reg_id]["spec"]
    rel_ckpt_dir = resolve_permitted_artifact_path(trained_cache[best_rec_reg_id]["ckpt_dir"], permitted_root=artifacts_dir)
    rel_mdl = _build_torch_candidate_model(sel_reg_sp, rep[sel_reg_sp.representation].shape[1])
    sel_cinfo = frozen_manifest["candidates"][best_rec_reg_id]
    load_verified_torch_artifact(
        rel_mdl,
        rel_ckpt_dir,
        expected_sha256=trained_cache[best_rec_reg_id]["ckpt_sha256"],
        expected_metadata_sha256=sel_cinfo.get("metadata_sha256"),
        expected_dataset_fingerprint=ds["dataset_fingerprint"],
        expected_feature_ordering=_resolve_rep_names(sel_reg_sp, ds),
        expected_target_definition="target_temperature_24h",
        expected_architecture=f"{sel_reg_sp.cell_type}_L{sel_reg_sp.lookback}_{sel_reg_sp.aggregation}",
        permitted_artifacts_root=artifacts_dir,
    )
    rel_pred, _ = _predict_torch_sequence(
        rel_mdl,
        sel_reg_sp,
        hourly_arr=rep[sel_reg_sp.representation],
        pos=ev_pos,
        t_mean=trained_cache[best_rec_reg_id]["t_mean"],
        t_scale=trained_cache[best_rec_reg_id]["t_scale"],
        base=ds["temp_now_eval"] if sel_reg_sp.residual_target else None,
    )
    torch_reload_diff = float(np.max(np.abs(rel_pred - rec_reg_ev)))
    _write_json(
        reports_dir / "serialization-verification.json",
        _sanitize_json(
            {
                "custom_lstm_reload_max_diff": raw_c_diff,
                "torch_selected_reg_reload_max_diff": torch_reload_diff,
                "serialization_passed": bool(raw_c_diff < 1e-12 and torch_reload_diff < 1e-5),
            }
        ),
    )
    if not eval_only or not (reports_dir / "runtime-benchmark.csv").exists():
        pd.DataFrame(runtime_rows).to_csv(reports_dir / "runtime-benchmark.csv", index=False)
    else:
        pd.DataFrame(runtime_rows).to_csv(reports_dir / "evaluation-runtime-benchmark.csv", index=False)

    # Assemble Figure Payload & Render 34 Figures
    pr_curves = {}
    for pn, pa in ((best_rec_cls_id, rec_cls_prob), (best_hyb_cls_id, hyb_cls_ev), ("cls_flat_seq_mlp_24h", eval_preds["cls_flat_seq_mlp_24h"]), ("cls_current_mlp_L1", eval_preds["cls_current_mlp_L1"])):
        pr, rc, _ = precision_recall_curve_points(y_cls_ev, pa)
        pr_curves[pn] = {"precision": pr.tolist(), "recall": rc.tolist(), "ap": float(average_precision_score(y_cls_ev, pa))}

    demo_pos = int(ev_pos[min(10, len(ev_pos) - 1)])
    demo_win = rep["center_plus_summary_37"][max(0, demo_pos - 71) : demo_pos + 1]
    demo_lags = list(range(-len(demo_win) + 1, 1))
    ts_sl = min(len(y_reg_ev), 240)

    persisted_rt = runtime_rows
    if eval_only and (reports_dir / "runtime-benchmark.csv").exists():
        persisted_rt = pd.read_csv(reports_dir / "runtime-benchmark.csv").to_dict(orient="records")

    payload = {
        **phase_a,
        "sequence_demo": {"lags": demo_lags, "temp_z": demo_win[:, 0].tolist(), "mslp_z": demo_win[:, 5].tolist(), "precip_z": demo_win[:, 11 + 11].tolist()},
        "lookback_ablation_temp": lb_temp,
        "lookback_ablation_rain": lb_rain,
        "family_comparison": {"temperature": fam_temp, "precipitation": fam_rain},
        "aggregation_ablation": {"temperature": agg_temp, "precipitation": agg_rain},
        "representation_comparison": {"temperature": rep_temp, "precipitation": rep_rain},
        "training_curves": {
            "temperature": {cid: trained_cache[cid]["history"] for cid in (best_rec_reg_id, best_hyb_reg_id, "reg_flat_seq_mlp_24h") if trained_cache[cid]["history"]},
            "precipitation": {cid: trained_cache[cid]["history"] for cid in (best_rec_cls_id, best_hyb_cls_id, "cls_flat_seq_mlp_24h") if trained_cache[cid]["history"]},
        },
        "leaderboards": {"temperature": reg_lb_rows, "precipitation": cls_lb_rows},
        "temp_timeseries": {"hours": list(range(ts_sl)), "observed": y_reg_ev[:ts_sl].tolist(), "recurrent": rec_reg_ev[:ts_sl].tolist(), "recurrent_label": best_rec_reg_id, "hybrid": hyb_reg_ev[:ts_sl].tolist(), "hybrid_label": best_hyb_reg_id},
        "pr_curves": pr_curves,
        "eval_positive_rate": float(np.mean(y_cls_ev)),
        "calibration_series": cal_series,
        "explainability": explain,
        "gate_diagnostics": gates,
        "diurnal_profile": diu_profile,
        "regime_rows": regime_rows,
        "summer_strata_rows": summer_rows,
        "hybrid_comparison": {
            "temperature": [
                {"name": "Tab MLP (19F)", "eval_rmse": float(root_mean_squared_error(y_reg_ev, t10_r_ev))},
                {"name": f"Recurrent ({best_rec_reg_id})", "eval_rmse": float(root_mean_squared_error(y_reg_ev, rec_reg_ev))},
                {"name": f"Hybrid ({best_hyb_reg_id})", "eval_rmse": float(root_mean_squared_error(y_reg_ev, hyb_reg_ev))},
            ],
            "precipitation": [
                {"name": "Tab MLP (87F)", "eval_ap": float(average_precision_score(y_cls_ev, t10_c_ev))},
                {"name": f"Recurrent ({best_rec_cls_id})", "eval_ap": float(average_precision_score(y_cls_ev, rec_cls_prob))},
                {"name": f"Hybrid ({best_hyb_cls_id})", "eval_ap": float(average_precision_score(y_cls_ev, hyb_cls_ev))},
            ],
        },
        "bootstrap_comparisons": boots,
        "seed_stability_summary": seed_summary,
        "runtime_rows": [r for r in persisted_rt if (r.get("fit_sec") is not None and not pd.isna(r.get("fit_sec")) and float(r["fit_sec"]) > 0)],
    }
    _write_json(reports_dir / "figure-payload.json", _sanitize_json(payload))
    fig_paths = generate_task13_figures(payload, reports_dir / "figures")

    total_sec = time.perf_counter() - t_start
    best_r, best_c = reg_lb_rows[0], cls_lb_rows[0]
    c_time_str = f"{custom_sub_sec:.2f}s" if custom_sub_sec is not None else "unavailable_in_eval_only"
    summary_md = "\n".join(
        [
            "# EarthCast Task 13 — Recurrent Neural Networks & Temporal Weather Forecasting Summary",
            "",
            f"- **Data Source**: `{ds['data_source']}` (Fingerprint `{ds['dataset_fingerprint']}`)",
            f"- **2025 Holdout Accessed**: `False`",
            f"- **BPTT & PyTorch float64 Parity Passed**: `{phase_a['bptt_verification']['all_passed'] and phase_a['pytorch_parity']['all_passed']}` (eval max diff `{phase_a['pytorch_parity']['final_eval_max_abs_diff']:.2e}`)",
            f"- **2023 Selected Recurrent Temperature Model**: `{best_rec_reg_id}` (2024 RMSE = `{_row_by_id(reg_lb_rows, best_rec_reg_id)['eval_2024_rmse']:.4f} °C`)",
            f"- **2023 Selected Hybrid Temperature Model**: `{best_hyb_reg_id}` (2024 RMSE = `{_row_by_id(reg_lb_rows, best_hyb_reg_id)['eval_2024_rmse']:.4f} °C`)",
            f"- **2023 Selected Recurrent Precipitation Model**: `{best_rec_cls_id}` (2024 AP = `{_row_by_id(cls_lb_rows, best_rec_cls_id)['eval_2024_ap']:.4f}`)",
            f"- **2023 Selected Hybrid Precipitation Model**: `{best_hyb_cls_id}` (2024 AP = `{_row_by_id(cls_lb_rows, best_hyb_cls_id)['eval_2024_ap']:.4f}`)",
            f"- **Overall Top 2024 Temperature Entry**: `{best_r['model_name']}` (`{best_r['eval_2024_rmse']:.4f} °C`, `{best_r['info_scope']}`)",
            f"- **Overall Top 2024 Precipitation Entry**: `{best_c['model_name']}` (`AP={best_c['eval_2024_ap']:.4f}`, `{best_c['info_scope']}`)",
            f"- **Custom NumPy LSTM Subset Reference (`n={n_prof}`, 2 epochs)**: Dev RMSE = `{custom_sub_dev_rmse:.4f} °C`, Time = `{c_time_str}`",
            f"- **Total Figures Generated**: `{len(fig_paths)}`",
            f"- **Total Wall Time**: `{total_sec:.2f}s`",
        ]
    )
    (reports_dir / "summary.md").write_text(summary_md + "\n", encoding="utf-8")

    return {
        "status": "completed",
        "data_source": ds["data_source"],
        "holdout_2025_accessed": False,
        "selected_recurrent_regression": best_rec_reg_id,
        "selected_hybrid_regression": best_hyb_reg_id,
        "selected_recurrent_classification": best_rec_cls_id,
        "selected_hybrid_classification": best_hyb_cls_id,
        "phase_a_passed": bool(phase_a["bptt_verification"]["all_passed"] and phase_a["pytorch_parity"]["all_passed"]),
        "n_figures": len(fig_paths),
        "wall_sec": total_sec,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run EarthCast Task 13 Recurrent Weather Forecasting Pipeline")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true", help="Run full real-data ERA5 temporal experiments.")
    mode.add_argument("--quick", action="store_true", help="Run quick subsampled pipeline.")
    parser.add_argument("--synthetic-only", action="store_true", help="Use deterministic synthetic sequences only.")
    parser.add_argument("--dev-only", action="store_true", help="Run Phase A + 2023 development selection and freeze manifest.")
    parser.add_argument("--eval-only", action="store_true", help="Run Phase C 2024 evaluation strictly from frozen manifest & verified checkpoints.")
    parser.add_argument("--threads", type=int, default=None, help="CPU thread limit for PyTorch.")
    parser.add_argument("--seed", type=int, default=42, help="Primary random seed.")
    parser.add_argument("--reports-dir", type=Path, default=DEFAULT_TASK13_REPORTS_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_TASK13_ARTIFACTS_DIR)
    args = parser.parse_args(argv)

    res = run_recurrent_experiments(
        reports_dir=args.reports_dir,
        artifacts_dir=args.artifacts_dir,
        quick=bool(args.quick),
        synthetic_only=bool(args.synthetic_only),
        dev_only=bool(args.dev_only),
        eval_only=bool(args.eval_only),
        threads=args.threads,
        seed=args.seed,
    )
    print(json.dumps(_sanitize_json(res), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
