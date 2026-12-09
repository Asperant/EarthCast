"""Dynamic directed acyclic computational graph traversal, inspection, and DOT export."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from earthcast.autodiff.tensor import Tensor

_GRAD_STATE = threading.local()


def is_grad_enabled() -> bool:
    """Return True when computational graph recording is currently enabled."""
    return bool(getattr(_GRAD_STATE, "enabled", True))


def set_grad_enabled(mode: bool) -> bool:
    """Set computational graph recording state and return the previous state."""
    prev = is_grad_enabled()
    _GRAD_STATE.enabled = bool(mode)
    return prev


class no_grad:
    """Context manager disabling computational graph recording during inference/validation."""

    def __init__(self) -> None:
        self._prev: bool = True

    def __enter__(self) -> no_grad:
        self._prev = set_grad_enabled(False)
        return self

    def __exit__(self, *_exc: Any) -> None:
        set_grad_enabled(self._prev)


def topological_order(root: Tensor) -> list[Tensor]:
    """Return computational graph nodes in deterministic topological order (leaves first, root last).

    Uses an explicit iterative stack rather than Python recursion so arbitrarily deep
    computational chains do not trigger ``RecursionError``.
    """
    visited: set[int] = set()
    order: list[Tensor] = []
    stack: list[tuple[Tensor, bool]] = [(root, False)]

    while stack:
        node, expanded = stack.pop()
        nid = id(node)
        if expanded:
            if nid not in visited:
                visited.add(nid)
                order.append(node)
            continue
        if nid in visited:
            continue
        stack.append((node, True))
        # Push children in reverse order so left-to-right determinism is preserved on pop
        for child in reversed(node._children):
            if id(child) not in visited:
                stack.append((child, False))
    return order


def _accumulate_grad(
    grad_buffers: dict[int, np.ndarray],
    target: Tensor,
    contribution: np.ndarray,
) -> None:
    """Accumulate gradient contribution into ephemeral per-pass backward buffer."""
    if not target.requires_grad:
        return
    arr = np.asarray(contribution, dtype=np.float64)
    if arr.shape != target.shape:
        raise ValueError(
            f"Gradient contribution shape {arr.shape} does not match target shape {target.shape}."
        )
    if not np.isfinite(arr).all():
        raise ValueError(
            f"Non-finite gradient detected during backward pass at op={target._op or 'leaf'}."
        )
    tid = id(target)
    if tid in grad_buffers:
        with np.errstate(over="ignore", invalid="ignore"):
            combined = grad_buffers[tid] + arr
        if not np.isfinite(combined).all():
            raise ValueError(
                f"Non-finite accumulated gradient detected during backward pass at op={target._op or 'leaf'}."
            )
        grad_buffers[tid] = combined
    else:
        grad_buffers[tid] = arr.copy()


def reverse_mode_backward(root: Tensor, gradient: np.ndarray | float | None = None) -> None:
    """Execute reverse-mode automatic differentiation starting at ``root``.

    Contract
    --------
    - Intermediate gradient buffers live strictly inside the ephemeral ``grad_buffers``
      dictionary for this traversal, preventing stale intermediate gradient multiplication
      across repeated ``backward()`` calls on the same graph.
    - Leaf tensors with ``requires_grad=True`` accumulate gradients into ``leaf.grad``.
    - Non-leaf intermediate tensors leave ``tensor.grad`` as ``None``.
    """
    if not root.requires_grad and not root._children:
        raise RuntimeError("Cannot call backward() on a constant Tensor with requires_grad=False.")

    if gradient is None:
        if root.ndim != 0 and root.size != 1:
            raise ValueError(
                f"backward() requires an explicit upstream gradient for non-scalar Tensor of shape {root.shape}."
            )
        upstream = np.ones(root.shape, dtype=np.float64)
    else:
        upstream = np.asarray(gradient, dtype=np.float64)
        if upstream.shape != root.shape:
            raise ValueError(
                f"Upstream gradient shape {upstream.shape} does not match Tensor shape {root.shape}."
            )
        if not np.isfinite(upstream).all():
            raise ValueError("Upstream gradient contains NaN or infinite values.")
        upstream = upstream.copy()

    topo = topological_order(root)
    for node in topo:
        if node._children:
            if len(node._child_versions) != len(node._children):
                raise RuntimeError("Computational graph operand version metadata is inconsistent.")
            for child, expected_ver in zip(node._children, node._child_versions):
                if child._version != expected_ver:
                    raise RuntimeError(
                        f"Computational graph is stale at op={node._op or 'node'}: "
                        f"operand version {child._version} != recorded forward version {expected_ver}. "
                        "Recompute the forward pass after parameter updates before calling backward()."
                    )

    grad_buffers: dict[int, np.ndarray] = {id(root): upstream}

    for node in reversed(topo):
        nid = id(node)
        if nid not in grad_buffers:
            continue
        node_grad = grad_buffers[nid]
        if node._backward is not None:
            node._backward(node_grad, grad_buffers)

    # Validate all leaf accumulations before mutating any leaf._grad so errors stay atomic.
    pending_leaf_grads: list[tuple[Tensor, np.ndarray]] = []
    for node in topo:
        if node.is_leaf and node.requires_grad:
            g = grad_buffers.get(id(node))
            if g is not None:
                if node._grad is None:
                    combined = g.copy()
                else:
                    with np.errstate(over="ignore", invalid="ignore"):
                        combined = node._grad + g
                if not np.isfinite(combined).all():
                    raise ValueError(
                        f"Non-finite accumulated leaf gradient detected for Tensor(label={node.label!r}, shape={node.shape})."
                    )
                pending_leaf_grads.append((node, combined))

    for node, final_grad in pending_leaf_grads:
        node._grad = final_grad


def inspect_graph(root: Tensor) -> dict[str, Any]:
    """Extract structured node/edge/depth metadata from the dynamic DAG rooted at ``root``."""
    topo = topological_order(root)
    id_to_idx = {id(n): idx for idx, n in enumerate(topo)}
    depths: dict[int, int] = {}
    edges: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    for node in topo:
        nid = id(node)
        parent_depths = [depths[id(c)] for c in node._children]
        depths[nid] = (max(parent_depths) + 1) if parent_depths else 0
        idx = id_to_idx[nid]
        parent_ids = [id_to_idx[id(c)] for c in node._children]
        nodes.append(
            {
                "node_id": idx,
                "label": node.label or (node._op if node._op else f"leaf_{idx}"),
                "op": node._op if node._op else "leaf",
                "shape": list(node.shape),
                "requires_grad": bool(node.requires_grad),
                "is_leaf": bool(node.is_leaf),
                "parents": parent_ids,
                "depth": depths[nid],
            }
        )
        for pid in parent_ids:
            edges.append({"source": pid, "target": idx})

    return {
        "node_count": len(nodes),
        "edge_count": len(edges),
        "max_depth": max((d for d in depths.values()), default=0),
        "nodes": nodes,
        "edges": edges,
    }


def to_dot(root: Tensor, *, name: str = "computational_graph") -> str:
    """Export the dynamic computational graph rooted at ``root`` in Graphviz DOT format."""
    spec = inspect_graph(root)
    lines = [f'digraph "{name}" {{', "  rankdir=LR;", '  node [shape=box, style=rounded, fontname="Helvetica"];']
    for nd in spec["nodes"]:
        nid = nd["node_id"]
        shape_str = str(tuple(nd["shape"]))
        op_str = nd["op"]
        lbl = nd["label"]
        role = "param/leaf" if nd["is_leaf"] and nd["requires_grad"] else ("const" if nd["is_leaf"] else op_str)
        fill = "#D9ECFF" if (nd["is_leaf"] and nd["requires_grad"]) else ("#F1F5F9" if nd["is_leaf"] else "#E6F4EA")
        text = f"{lbl}\\nop={role}\\nshape={shape_str}\\nreq_grad={nd['requires_grad']}"
        lines.append(f'  n{nid} [label="{text}", style="rounded,filled", fillcolor="{fill}"];')
    for edge in spec["edges"]:
        lines.append(f"  n{edge['source']} -> n{edge['target']};")
    lines.append("}")
    return "\n".join(lines) + "\n"
