"""Sequential container module for ordered neural network composition."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from earthcast.nn.module import Module


class Sequential(Module):
    """Ordered container passing inputs sequentially through registered child Modules."""

    def __init__(self, *layers: Module) -> None:
        super().__init__()
        self._layer_names: list[str] = []
        for idx, layer in enumerate(layers):
            if not isinstance(layer, Module):
                raise TypeError(f"Sequential elements must be Module instances; got {type(layer).__name__} at index {idx}.")
            key = str(idx)
            self.register_module(key, layer)
            self._layer_names.append(key)

    def append(self, layer: Module) -> Sequential:
        if not isinstance(layer, Module):
            raise TypeError(f"Sequential.append expects a Module; got {type(layer).__name__}.")
        key = str(len(self._layer_names))
        self.register_module(key, layer)
        self._layer_names.append(key)
        return self

    def __len__(self) -> int:
        return len(self._layer_names)

    def __getitem__(self, index: int) -> Module:
        key = self._layer_names[index]
        mod = self._modules[key]
        assert mod is not None
        return mod

    def __iter__(self) -> Iterator[Module]:
        for key in self._layer_names:
            mod = self._modules[key]
            assert mod is not None
            yield mod

    def forward(self, x: Any) -> Any:
        out = x
        for layer in self:
            out = layer(out)
        return out

    def __repr__(self) -> str:
        inner = ",\n  ".join(f"({k}): {self._modules[k]!r}" for k in self._layer_names)
        return f"Sequential(\n  {inner}\n)" if inner else "Sequential()"
