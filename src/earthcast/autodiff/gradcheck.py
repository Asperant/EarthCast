"""Central finite-difference gradient verification and optional PyTorch autograd parity checks."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from earthcast.autodiff.tensor import Tensor


def autodiff_gradcheck(
    fn: Callable[..., Tensor],
    inputs: Sequence[Tensor],
    *,
    epsilon: float = 1e-6,
    atol: float = 1e-7,
    rtol: float = 1e-5,
    non_smooth_mask: Sequence[np.ndarray] | None = None,
    max_coords_per_tensor: int | None = None,
    seed: int = 42,
    upstream_gradient: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify reverse-mode Tensor gradients against central finite differences.

    For non-scalar outputs, supply ``upstream_gradient`` matching the output shape (or a
    deterministic unit seed is constructed when ``upstream_gradient is None`` and size > 1);
    finite differences differentiate ``sum(fn(*perturbed) * upstream_seed)``.
    """
    eps = float(epsilon)
    if not np.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"epsilon must be positive and finite; got {epsilon!r}.")
    if not inputs:
        raise ValueError("inputs must not be empty.")
    if non_smooth_mask is not None and len(non_smooth_mask) != len(inputs):
        raise ValueError("non_smooth_mask length must match inputs length.")

    for t in inputs:
        t.zero_grad()

    out = fn(*inputs)
    if upstream_gradient is not None:
        seed_grad = np.asarray(upstream_gradient, dtype=np.float64)
        out.backward(seed_grad)
    elif out.ndim == 0 or out.size == 1:
        seed_grad = np.ones(out.shape, dtype=np.float64)
        out.backward()
    else:
        rng_seed = np.random.default_rng(seed)
        seed_grad = rng_seed.normal(size=out.shape)
        out.backward(seed_grad)

    rng_coords = np.random.default_rng(seed)
    max_abs_error = 0.0
    max_rel_error = 0.0
    checked_count = 0
    excluded_count = 0
    per_tensor: list[dict[str, Any]] = []

    base_arrays = [t.numpy() for t in inputs]

    def _eval_scalar(arr_list: list[np.ndarray]) -> float:
        const_tensors = [Tensor(a, requires_grad=False) for a in arr_list]
        val = fn(*const_tensors)
        if val.ndim == 0 or val.size == 1:
            return val.item()
        return float(np.sum(val._data * seed_grad, dtype=np.float64))

    for idx, tensor in enumerate(inputs):
        if not tensor.requires_grad:
            continue
        if tensor.grad is None:
            raise AssertionError(f"Input tensor {idx} has requires_grad=True but grad is None.")
        ana_grad = tensor.grad
        mask = (
            np.asarray(non_smooth_mask[idx], dtype=bool)
            if non_smooth_mask is not None
            else np.zeros(tensor.shape, dtype=bool)
        )
        if mask.shape != tensor.shape:
            raise ValueError(f"non_smooth_mask[{idx}] shape {mask.shape} != {tensor.shape}.")

        eligible = [int(i) for i in range(tensor.size) if not mask.flat[i]]
        excluded_count += int(tensor.size - len(eligible))
        if max_coords_per_tensor is not None and len(eligible) > max_coords_per_tensor:
            chosen = np.sort(
                rng_coords.choice(np.asarray(eligible, dtype=np.int64), size=int(max_coords_per_tensor), replace=False)
            ).tolist()
        else:
            chosen = eligible

        t_abs = 0.0
        t_rel = 0.0
        for flat_idx in chosen:
            plus = [a.copy() for a in base_arrays]
            minus = [a.copy() for a in base_arrays]
            plus[idx].flat[flat_idx] += eps
            minus[idx].flat[flat_idx] -= eps

            num_val = (_eval_scalar(plus) - _eval_scalar(minus)) / (2.0 * eps)
            ana_val = float(ana_grad.flat[flat_idx])
            abs_err = abs(ana_val - num_val)
            rel_err = abs_err / max(1e-12, abs(ana_val), abs(num_val))

            max_abs_error = max(max_abs_error, abs_err)
            max_rel_error = max(max_rel_error, rel_err)
            t_abs = max(t_abs, abs_err)
            t_rel = max(t_rel, rel_err)
            checked_count += 1

        per_tensor.append(
            {
                "tensor_index": idx,
                "shape": list(tensor.shape),
                "checked_elements": len(chosen),
                "max_abs_error": t_abs,
                "max_rel_error": t_rel,
            }
        )

    passed = (checked_count > 0) and (max_abs_error <= atol or max_rel_error <= rtol)
    return {
        "epsilon": eps,
        "atol": float(atol),
        "rtol": float(rtol),
        "checked_elements": checked_count,
        "excluded_nondifferentiable_elements": excluded_count,
        "max_abs_error": max_abs_error,
        "max_rel_error": max_rel_error,
        "passed": bool(passed),
        "per_tensor": per_tensor,
    }


def compare_with_pytorch(
    fn_autodiff: Callable[..., Tensor],
    fn_torch: Callable[..., Any],
    np_inputs: Sequence[np.ndarray],
    *,
    requires_grad_mask: Sequence[bool] | None = None,
    upstream_gradient: np.ndarray | None = None,
    atol: float = 1e-10,
    rtol: float = 1e-8,
) -> dict[str, Any]:
    """Compare forward values and float64 gradients against ``torch.autograd``."""
    try:
        import torch
    except Exception as exc:
        return {"available": False, "blocker": f"{type(exc).__name__}: {exc}"}

    req_mask = [True] * len(np_inputs) if requires_grad_mask is None else list(requires_grad_mask)
    ad_inputs = [Tensor(a, requires_grad=r) for a, r in zip(np_inputs, req_mask)]
    ad_out = fn_autodiff(*ad_inputs)
    if upstream_gradient is not None:
        ad_out.backward(upstream_gradient)
    else:
        ad_out.backward()

    th_inputs = [
        torch.tensor(np.asarray(a, dtype=np.float64), dtype=torch.float64, requires_grad=r)
        for a, r in zip(np_inputs, req_mask)
    ]
    th_out = fn_torch(*th_inputs)
    if upstream_gradient is not None:
        th_out.backward(torch.tensor(np.asarray(upstream_gradient, dtype=np.float64), dtype=torch.float64))
    else:
        th_out.backward()

    ad_fwd = ad_out.numpy()
    th_fwd = th_out.detach().cpu().numpy().astype(np.float64)
    if ad_fwd.shape != th_fwd.shape:
        raise AssertionError(f"Forward shape mismatch: {ad_fwd.shape} != {th_fwd.shape}.")
    fwd_abs_diff = float(np.max(np.abs(ad_fwd - th_fwd)))

    max_grad_abs_diff = 0.0
    max_grad_rel_diff = 0.0
    grad_diffs: list[dict[str, Any]] = []
    for idx, (ad_t, th_t, req) in enumerate(zip(ad_inputs, th_inputs, req_mask)):
        if not req:
            continue
        assert ad_t.grad is not None and th_t.grad is not None
        g_ad = ad_t.grad
        g_th = th_t.grad.detach().cpu().numpy().astype(np.float64)
        if g_ad.shape != g_th.shape:
            raise AssertionError(f"Grad {idx} shape mismatch: {g_ad.shape} != {g_th.shape}.")
        diff = np.abs(g_ad - g_th)
        abs_d = float(np.max(diff))
        rel_d = float(np.max(diff / np.maximum(1e-12, np.maximum(np.abs(g_ad), np.abs(g_th)))))
        max_grad_abs_diff = max(max_grad_abs_diff, abs_d)
        max_grad_rel_diff = max(max_grad_rel_diff, rel_d)
        grad_diffs.append({"tensor_index": idx, "shape": list(g_ad.shape), "max_abs_diff": abs_d, "max_rel_diff": rel_d})

    passed = (fwd_abs_diff <= atol or np.allclose(ad_fwd, th_fwd, atol=atol, rtol=rtol)) and (
        max_grad_abs_diff <= atol or max_grad_rel_diff <= rtol
    )
    return {
        "available": True,
        "torch_version": str(torch.__version__),
        "forward_shape": list(ad_fwd.shape),
        "forward_max_abs_diff": fwd_abs_diff,
        "max_grad_abs_diff": max_grad_abs_diff,
        "max_grad_rel_diff": max_grad_rel_diff,
        "passed": bool(passed),
        "grad_diffs": grad_diffs,
    }
