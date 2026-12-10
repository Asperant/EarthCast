"""Custom float64 recurrent neural network cells and sequence layers (RNN, LSTM, GRU) on EarthCast autodiff.

Weight layout follows EarthCast's row-vector Linear convention:
- ``weight_ih`` has shape ``(input_size, gates * hidden_size)`` so ``x_t @ weight_ih``
- ``weight_hh`` has shape ``(hidden_size, gates * hidden_size)`` so ``h_prev @ weight_hh``

This matches PyTorch's transposed weight storage (``(weight_ih_pt).T``, ``(weight_hh_pt).T``)
and preserves exact gate equations for ``RNNCell``, ``LSTMCell`` (gate order:
``input, forget, candidate, output``), and ``GRUCell`` (gate order: ``reset, update, new``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from earthcast.autodiff.operations import ensure_tensor, matmul, mul, relu, sigmoid, sub, tanh
from earthcast.autodiff.sequence import split, stack, unbind
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.dropout import Dropout
from earthcast.nn.initialization import initialize_weights, zeros_init
from earthcast.nn.module import Module
from earthcast.nn.parameter import Parameter
from earthcast.nn.sequential import Sequential


def _validate_positive_dim(val: int, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)) or int(val) < 1:
        raise ValueError(f"{name} must be an integer >= 1; got {val!r}.")
    return int(val)


def _init_gate_blocks(
    rows: int,
    hidden_size: int,
    n_gates: int,
    method: str,
    seed: int | None,
) -> np.ndarray:
    """Initialize gate weights per block so orthogonal/Xavier scaling applies per gate."""
    blocks = [
        initialize_weights(
            (rows, hidden_size),
            method=method,
            seed=(None if seed is None else int(seed) + idx * 31),
        )
        for idx in range(n_gates)
    ]
    return np.concatenate(blocks, axis=1).astype(np.float64)


class RNNCell(Module):
    """Elman vanilla RNN cell: ``h_t = act(x_t @ W_ih + h_prev @ W_hh + b_ih + b_hh)``."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        bias: bool = True,
        nonlinearity: str = "tanh",
        input_init: str = "xavier_uniform",
        recurrent_init: str = "orthogonal",
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        self.input_size = _validate_positive_dim(input_size, "input_size")
        self.hidden_size = _validate_positive_dim(hidden_size, "hidden_size")
        self.use_bias = bool(bias)
        nl = str(nonlinearity).lower()
        if nl not in ("tanh", "relu"):
            raise ValueError(f"nonlinearity must be 'tanh' or 'relu'; got {nonlinearity!r}.")
        self.nonlinearity = nl
        self.input_init = str(input_init)
        self.recurrent_init = str(recurrent_init)
        self.seed = seed

        self.weight_ih = Parameter(
            initialize_weights((self.input_size, self.hidden_size), method=self.input_init, seed=seed)
        )
        self.weight_hh = Parameter(
            initialize_weights(
                (self.hidden_size, self.hidden_size),
                method=self.recurrent_init,
                seed=None if seed is None else int(seed) + 17,
            )
        )
        if self.use_bias:
            self.bias_ih: Parameter | None = Parameter(zeros_init((self.hidden_size,)))
            self.bias_hh: Parameter | None = Parameter(zeros_init((self.hidden_size,)))
        else:
            self.bias_ih = None
            self.bias_hh = None

    def forward(self, x: Tensor, h_prev: Tensor | None = None) -> Tensor:
        xt = ensure_tensor(x)
        if xt.ndim != 2 or xt.shape[1] != self.input_size:
            raise ValueError(f"RNNCell expected 2D input (*, {self.input_size}); got {xt.shape}.")
        bsz = xt.shape[0]
        if h_prev is None:
            hp = Tensor(np.zeros((bsz, self.hidden_size), dtype=np.float64), requires_grad=False)
        else:
            hp = ensure_tensor(h_prev)
            if hp.shape != (bsz, self.hidden_size):
                raise ValueError(f"RNNCell h_prev shape {hp.shape} != expected {(bsz, self.hidden_size)}.")
        pre = matmul(xt, self.weight_ih) + matmul(hp, self.weight_hh)
        if self.use_bias and self.bias_ih is not None and self.bias_hh is not None:
            pre = pre + self.bias_ih + self.bias_hh
        return tanh(pre) if self.nonlinearity == "tanh" else relu(pre)


class LSTMCell(Module):
    """LSTM cell with PyTorch-compatible gate ordering ``[input, forget, candidate, output]``.

    Positive ``forget_bias`` is added strictly once to ``bias_ih[H : 2*H]`` while
    ``bias_hh`` is initialized to zeros, avoiding accidental double-counting.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        bias: bool = True,
        forget_bias: float = 1.0,
        input_init: str = "xavier_uniform",
        recurrent_init: str = "orthogonal",
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        self.input_size = _validate_positive_dim(input_size, "input_size")
        self.hidden_size = _validate_positive_dim(hidden_size, "hidden_size")
        self.use_bias = bool(bias)
        self.forget_bias = float(forget_bias)
        self.input_init = str(input_init)
        self.recurrent_init = str(recurrent_init)
        self.seed = seed

        h = self.hidden_size
        self.weight_ih = Parameter(_init_gate_blocks(self.input_size, h, 4, self.input_init, seed))
        self.weight_hh = Parameter(
            _init_gate_blocks(h, h, 4, self.recurrent_init, None if seed is None else int(seed) + 101)
        )
        if self.use_bias:
            b_ih = np.zeros((4 * h,), dtype=np.float64)
            b_ih[h : 2 * h] = self.forget_bias
            self.bias_ih: Parameter | None = Parameter(b_ih)
            self.bias_hh: Parameter | None = Parameter(zeros_init((4 * h,)))
        else:
            self.bias_ih = None
            self.bias_hh = None

    def forward(
        self,
        x: Tensor,
        state: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor]:
        xt = ensure_tensor(x)
        if xt.ndim != 2 or xt.shape[1] != self.input_size:
            raise ValueError(f"LSTMCell expected 2D input (*, {self.input_size}); got {xt.shape}.")
        bsz = xt.shape[0]
        if state is None:
            hp = Tensor(np.zeros((bsz, self.hidden_size), dtype=np.float64), requires_grad=False)
            cp = Tensor(np.zeros((bsz, self.hidden_size), dtype=np.float64), requires_grad=False)
        else:
            if not isinstance(state, tuple) or len(state) != 2:
                raise ValueError("LSTMCell state must be a (h_prev, c_prev) tuple.")
            hp = ensure_tensor(state[0])
            cp = ensure_tensor(state[1])
            if hp.shape != (bsz, self.hidden_size) or cp.shape != (bsz, self.hidden_size):
                raise ValueError(
                    f"LSTMCell state shapes {(hp.shape, cp.shape)} != expected {(bsz, self.hidden_size)}."
                )

        gates = matmul(xt, self.weight_ih) + matmul(hp, self.weight_hh)
        if self.use_bias and self.bias_ih is not None and self.bias_hh is not None:
            gates = gates + self.bias_ih + self.bias_hh

        raw_i, raw_f, raw_g, raw_o = split(gates, self.hidden_size, axis=1)
        i_t = sigmoid(raw_i)
        f_t = sigmoid(raw_f)
        g_t = tanh(raw_g)
        o_t = sigmoid(raw_o)
        c_t = mul(f_t, cp) + mul(i_t, g_t)
        h_t = mul(o_t, tanh(c_t))
        return h_t, c_t


class GRUCell(Module):
    """GRU cell matching PyTorch ``torch.nn.GRUCell`` gate ordering ``[reset, update, new]``.

    Note on convention: PyTorch computes ``n_t = tanh(x@W_xn + b_xn + r_t * (h_prev@W_hn + b_hn))``,
    applying ``r_t`` after the recurrent linear projection (unlike the variant ``(r_t * h_prev) @ W_hn + b_hn``).
    We adopt PyTorch semantics for exact mathematical parity.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        bias: bool = True,
        input_init: str = "xavier_uniform",
        recurrent_init: str = "orthogonal",
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        self.input_size = _validate_positive_dim(input_size, "input_size")
        self.hidden_size = _validate_positive_dim(hidden_size, "hidden_size")
        self.use_bias = bool(bias)
        self.input_init = str(input_init)
        self.recurrent_init = str(recurrent_init)
        self.seed = seed

        h = self.hidden_size
        self.weight_ih = Parameter(_init_gate_blocks(self.input_size, h, 3, self.input_init, seed))
        self.weight_hh = Parameter(
            _init_gate_blocks(h, h, 3, self.recurrent_init, None if seed is None else int(seed) + 101)
        )
        if self.use_bias:
            self.bias_ih: Parameter | None = Parameter(zeros_init((3 * h,)))
            self.bias_hh: Parameter | None = Parameter(zeros_init((3 * h,)))
        else:
            self.bias_ih = None
            self.bias_hh = None

    def forward(self, x: Tensor, h_prev: Tensor | None = None) -> Tensor:
        xt = ensure_tensor(x)
        if xt.ndim != 2 or xt.shape[1] != self.input_size:
            raise ValueError(f"GRUCell expected 2D input (*, {self.input_size}); got {xt.shape}.")
        bsz = xt.shape[0]
        if h_prev is None:
            hp = Tensor(np.zeros((bsz, self.hidden_size), dtype=np.float64), requires_grad=False)
        else:
            hp = ensure_tensor(h_prev)
            if hp.shape != (bsz, self.hidden_size):
                raise ValueError(f"GRUCell h_prev shape {hp.shape} != expected {(bsz, self.hidden_size)}.")

        gi = matmul(xt, self.weight_ih)
        gh = matmul(hp, self.weight_hh)
        if self.use_bias and self.bias_ih is not None and self.bias_hh is not None:
            gi = gi + self.bias_ih
            gh = gh + self.bias_hh

        gi_r, gi_z, gi_n = split(gi, self.hidden_size, axis=1)
        gh_r, gh_z, gh_n = split(gh, self.hidden_size, axis=1)

        r_t = sigmoid(gi_r + gh_r)
        z_t = sigmoid(gi_z + gh_z)
        n_t = tanh(gi_n + mul(r_t, gh_n))
        one = Tensor(np.ones((1,), dtype=np.float64), requires_grad=False)
        return mul(sub(one, z_t), n_t) + mul(z_t, hp)


def _check_seq_args(
    x: Tensor,
    input_size: int,
    hidden_size: int,
    num_layers: int,
    batch_first: bool,
    truncate_steps: int | None,
) -> tuple[Tensor, int, int, int]:
    xt = ensure_tensor(x)
    if xt.ndim != 3:
        raise ValueError(f"Recurrent sequence layer expects 3D input; got shape {xt.shape}.")
    seq_in = xt if batch_first else xt.transpose((1, 0, 2))
    bsz, seq_len, feat = seq_in.shape
    if feat != input_size:
        raise ValueError(f"Expected input feature dimension {input_size}; got {feat}.")
    if seq_len < 1:
        raise ValueError("Sequence length L must be >= 1.")
    if truncate_steps is not None:
        if isinstance(truncate_steps, bool) or not isinstance(truncate_steps, (int, np.integer)) or int(truncate_steps) < 1:
            raise ValueError(f"truncate_steps must be None or integer >= 1; got {truncate_steps!r}.")
    return seq_in, int(bsz), int(seq_len), int(hidden_size)


class _BaseRecurrentSequence(Module):
    """Shared stacked sequence driver with optional inter-layer dropout and Truncated BPTT."""

    def __init__(
        self,
        cell_kind: str,
        input_size: int,
        hidden_size: int,
        *,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = True,
        dropout: float = 0.0,
        nonlinearity: str = "tanh",
        forget_bias: float = 1.0,
        input_init: str = "xavier_uniform",
        recurrent_init: str = "orthogonal",
        truncate_steps: int | None = None,
        stateful: bool = False,
        seed: int | None = 42,
    ) -> None:
        super().__init__()
        self.cell_kind = cell_kind
        self.input_size = _validate_positive_dim(input_size, "input_size")
        self.hidden_size = _validate_positive_dim(hidden_size, "hidden_size")
        self.num_layers = _validate_positive_dim(num_layers, "num_layers")
        self.use_bias = bool(bias)
        self.batch_first = bool(batch_first)
        self.dropout_p = float(dropout)
        if not np.isfinite(self.dropout_p) or not (0.0 <= self.dropout_p < 1.0):
            raise ValueError(f"dropout must lie in [0, 1); got {dropout!r}.")
        self.truncate_steps = int(truncate_steps) if truncate_steps is not None else None
        self.stateful = bool(stateful)
        self.seed = seed
        self._cached_state: Any | None = None

        cells: list[Module] = []
        dropouts: list[Dropout] = []
        for layer_idx in range(self.num_layers):
            in_d = self.input_size if layer_idx == 0 else self.hidden_size
            l_seed = None if seed is None else int(seed) + layer_idx * 1009
            if cell_kind == "rnn":
                cell: Module = RNNCell(
                    in_d,
                    self.hidden_size,
                    bias=self.use_bias,
                    nonlinearity=nonlinearity,
                    input_init=input_init,
                    recurrent_init=recurrent_init,
                    seed=l_seed,
                )
            elif cell_kind == "lstm":
                cell = LSTMCell(
                    in_d,
                    self.hidden_size,
                    bias=self.use_bias,
                    forget_bias=forget_bias,
                    input_init=input_init,
                    recurrent_init=recurrent_init,
                    seed=l_seed,
                )
            elif cell_kind == "gru":
                cell = GRUCell(
                    in_d,
                    self.hidden_size,
                    bias=self.use_bias,
                    input_init=input_init,
                    recurrent_init=recurrent_init,
                    seed=l_seed,
                )
            else:
                raise ValueError(f"Unsupported recurrent kind {cell_kind!r}.")
            cells.append(cell)
            if layer_idx < self.num_layers - 1:
                dropouts.append(
                    Dropout(self.dropout_p, seed=(None if l_seed is None else l_seed + 503))
                )
        self.cells = Sequential(*cells)
        self.dropouts = Sequential(*dropouts)

    def reset_states(self) -> None:
        """Clear any cached hidden/cell states (only populated when stateful=True)."""
        self._cached_state = None

    def _run_sequence(
        self,
        x: Tensor,
        init_state: Any | None = None,
    ) -> tuple[Tensor, Any]:
        seq_in, bsz, seq_len, h_dim = _check_seq_args(
            x, self.input_size, self.hidden_size, self.num_layers, self.batch_first, self.truncate_steps
        )
        # Unbind time steps once per sequence: list of L tensors of shape (B, F)
        layer_inputs = list(unbind(seq_in, axis=1))

        if init_state is None:
            if self.stateful and self._cached_state is not None:
                init_resolved = self._cached_state
            else:
                init_resolved = None
        else:
            init_resolved = init_state

        if self.cell_kind == "lstm":
            if init_resolved is None:
                h_layers = [Tensor(np.zeros((bsz, h_dim), dtype=np.float64), requires_grad=False) for _ in range(self.num_layers)]
                c_layers = [Tensor(np.zeros((bsz, h_dim), dtype=np.float64), requires_grad=False) for _ in range(self.num_layers)]
            else:
                if not isinstance(init_resolved, tuple) or len(init_resolved) != 2:
                    raise ValueError("LSTM initial state must be (h_0, c_0).")
                h0 = ensure_tensor(init_resolved[0])
                c0 = ensure_tensor(init_resolved[1])
                expected_sh = (self.num_layers, bsz, h_dim)
                if h0.shape != expected_sh or c0.shape != expected_sh:
                    raise ValueError(f"LSTM init state shapes {(h0.shape, c0.shape)} != expected {expected_sh}.")
                h_layers = list(unbind(h0, axis=0))
                c_layers = list(unbind(c0, axis=0))
        else:
            if init_resolved is None:
                h_layers = [Tensor(np.zeros((bsz, h_dim), dtype=np.float64), requires_grad=False) for _ in range(self.num_layers)]
            else:
                h0 = ensure_tensor(init_resolved)
                expected_sh = (self.num_layers, bsz, h_dim)
                if h0.shape != expected_sh:
                    raise ValueError(f"Recurrent init state shape {h0.shape} != expected {expected_sh}.")
                h_layers = list(unbind(h0, axis=0))

        final_h: list[Tensor] = []
        final_c: list[Tensor] = []
        cur_seq = layer_inputs
        for l_idx in range(self.num_layers):
            cell = self.cells[l_idx]
            h_cur = h_layers[l_idx]
            c_cur = c_layers[l_idx] if self.cell_kind == "lstm" else None
            out_steps: list[Tensor] = []
            for t_idx in range(seq_len):
                # Truncated BPTT boundary: detach recurrent state between segments while keeping numerical value
                if self.truncate_steps is not None and t_idx > 0 and (t_idx % self.truncate_steps == 0):
                    h_cur = h_cur.detach()
                    if c_cur is not None:
                        c_cur = c_cur.detach()
                if self.cell_kind == "lstm":
                    assert c_cur is not None
                    h_cur, c_cur = cell(cur_seq[t_idx], (h_cur, c_cur))
                else:
                    h_cur = cell(cur_seq[t_idx], h_cur)
                out_steps.append(h_cur)

            final_h.append(h_cur)
            if c_cur is not None:
                final_c.append(c_cur)

            if l_idx < self.num_layers - 1:
                if self.dropout_p > 0.0 and self.training:
                    drop = self.dropouts[l_idx]
                    cur_seq = [drop(st) for st in out_steps]
                else:
                    cur_seq = out_steps
            else:
                cur_seq = out_steps

        out_tensor = stack(cur_seq, axis=1)
        if not self.batch_first:
            out_tensor = out_tensor.transpose((1, 0, 2))
        h_n = stack(final_h, axis=0)

        if self.cell_kind == "lstm":
            c_n = stack(final_c, axis=0)
            if self.stateful:
                self._cached_state = (h_n.detach(), c_n.detach())
            return out_tensor, (h_n, c_n)

        if self.stateful:
            self._cached_state = h_n.detach()
        return out_tensor, h_n


class RNN(_BaseRecurrentSequence):
    """Multi-layer Elman RNN sequence module (default ``batch_first=True``)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = True,
        dropout: float = 0.0,
        nonlinearity: str = "tanh",
        input_init: str = "xavier_uniform",
        recurrent_init: str = "orthogonal",
        truncate_steps: int | None = None,
        stateful: bool = False,
        seed: int | None = 42,
    ) -> None:
        super().__init__(
            "rnn",
            input_size,
            hidden_size,
            num_layers=num_layers,
            bias=bias,
            batch_first=batch_first,
            dropout=dropout,
            nonlinearity=nonlinearity,
            input_init=input_init,
            recurrent_init=recurrent_init,
            truncate_steps=truncate_steps,
            stateful=stateful,
            seed=seed,
        )

    def forward(self, x: Tensor, h_0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        return self._run_sequence(x, h_0)


class LSTM(_BaseRecurrentSequence):
    """Multi-layer LSTM sequence module (default ``batch_first=True``)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = True,
        dropout: float = 0.0,
        forget_bias: float = 1.0,
        input_init: str = "xavier_uniform",
        recurrent_init: str = "orthogonal",
        truncate_steps: int | None = None,
        stateful: bool = False,
        seed: int | None = 42,
    ) -> None:
        super().__init__(
            "lstm",
            input_size,
            hidden_size,
            num_layers=num_layers,
            bias=bias,
            batch_first=batch_first,
            dropout=dropout,
            forget_bias=forget_bias,
            input_init=input_init,
            recurrent_init=recurrent_init,
            truncate_steps=truncate_steps,
            stateful=stateful,
            seed=seed,
        )

    def forward(
        self,
        x: Tensor,
        hx: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        return self._run_sequence(x, hx)


class GRU(_BaseRecurrentSequence):
    """Multi-layer GRU sequence module (default ``batch_first=True``)."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = True,
        dropout: float = 0.0,
        input_init: str = "xavier_uniform",
        recurrent_init: str = "orthogonal",
        truncate_steps: int | None = None,
        stateful: bool = False,
        seed: int | None = 42,
    ) -> None:
        super().__init__(
            "gru",
            input_size,
            hidden_size,
            num_layers=num_layers,
            bias=bias,
            batch_first=batch_first,
            dropout=dropout,
            input_init=input_init,
            recurrent_init=recurrent_init,
            truncate_steps=truncate_steps,
            stateful=stateful,
            seed=seed,
        )

    def forward(self, x: Tensor, h_0: Tensor | None = None) -> tuple[Tensor, Tensor]:
        return self._run_sequence(x, h_0)


def manual_rnn_bptt_reference(
    x: np.ndarray,
    weight_ih: np.ndarray,
    weight_hh: np.ndarray,
    bias_ih: np.ndarray | None,
    bias_hh: np.ndarray | None,
    h_0: np.ndarray | None = None,
    *,
    grad_output: np.ndarray | None = None,
    grad_h_n: np.ndarray | None = None,
    nonlinearity: str = "tanh",
) -> dict[str, np.ndarray]:
    """Explicit analytical Backpropagation Through Time (BPTT) NumPy reference for single-layer RNN."""
    x_arr = np.asarray(x, dtype=np.float64)
    w_ih = np.asarray(weight_ih, dtype=np.float64)
    w_hh = np.asarray(weight_hh, dtype=np.float64)
    bsz, seq_len, _ = x_arr.shape
    h_dim = w_hh.shape[0]
    h_prev = np.zeros((bsz, h_dim), dtype=np.float64) if h_0 is None else np.asarray(h_0, dtype=np.float64)

    h_hist = [h_prev]
    pre_hist: list[np.ndarray] = []
    for t in range(seq_len):
        pre = x_arr[:, t, :] @ w_ih + h_hist[-1] @ w_hh
        if bias_ih is not None:
            pre = pre + bias_ih
        if bias_hh is not None:
            pre = pre + bias_hh
        pre_hist.append(pre)
        h_next = np.tanh(pre) if nonlinearity == "tanh" else np.maximum(0.0, pre)
        h_hist.append(h_next)

    outputs = np.stack(h_hist[1:], axis=1)
    grad_x = np.zeros_like(x_arr)
    grad_w_ih = np.zeros_like(w_ih)
    grad_w_hh = np.zeros_like(w_hh)
    grad_b_ih = np.zeros((h_dim,), dtype=np.float64) if bias_ih is not None else np.zeros((0,))
    grad_b_hh = np.zeros((h_dim,), dtype=np.float64) if bias_hh is not None else np.zeros((0,))
    grad_h_future = np.zeros((bsz, h_dim), dtype=np.float64) if grad_h_n is None else np.asarray(grad_h_n, dtype=np.float64).copy()

    for t in range(seq_len - 1, -1, -1):
        dh = grad_h_future.copy()
        if grad_output is not None:
            dh = dh + grad_output[:, t, :]
        if nonlinearity == "tanh":
            d_pre = dh * (1.0 - h_hist[t + 1] ** 2)
        else:
            d_pre = dh * (pre_hist[t] > 0.0).astype(np.float64)

        grad_x[:, t, :] = d_pre @ w_ih.T
        grad_w_ih += x_arr[:, t, :].T @ d_pre
        grad_w_hh += h_hist[t].T @ d_pre
        if bias_ih is not None:
            grad_b_ih += np.sum(d_pre, axis=0)
        if bias_hh is not None:
            grad_b_hh += np.sum(d_pre, axis=0)
        grad_h_future = d_pre @ w_hh.T

    out = {
        "outputs": outputs,
        "h_n": h_hist[-1],
        "grad_x": grad_x,
        "grad_h_0": grad_h_future,
        "grad_weight_ih": grad_w_ih,
        "grad_weight_hh": grad_w_hh,
    }
    if bias_ih is not None:
        out["grad_bias_ih"] = grad_b_ih
    if bias_hh is not None:
        out["grad_bias_hh"] = grad_b_hh
    return out
