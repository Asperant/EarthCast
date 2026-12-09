"""Trainable Parameter primitive built directly atop EarthCast float64 Tensor."""

from __future__ import annotations

from typing import Any

from earthcast.autodiff.tensor import ArrayLike, Tensor


class Parameter(Tensor):
    """Trainable leaf Tensor automatically registered when assigned on a ``Module``."""

    def __init__(
        self,
        data: ArrayLike,
        *,
        requires_grad: bool = True,
        label: str | None = None,
    ) -> None:
        super().__init__(data, requires_grad=bool(requires_grad), label=label)

    def __repr__(self) -> str:
        return f"Parameter(shape={self.shape}, requires_grad={self.requires_grad}, data={self._data!r})"

    def clone_detached(self) -> Parameter:
        """Create an independent Parameter copy with identical data and zero gradient."""
        return Parameter(self.numpy(), requires_grad=self.requires_grad, label=self.label)
