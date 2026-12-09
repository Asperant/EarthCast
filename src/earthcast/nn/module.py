"""Lightweight PyTorch-inspired Module abstraction for EarthCast neural networks.

Supported Behaviors
-------------------
- Automatic recursive registration of ``Parameter`` and child ``Module`` attributes
- Deterministic insertion-ordered ``parameters()`` and ``named_parameters()``
- Identity-based deduplication for shared parameters across attributes/modules
- Recursive ``train(mode)`` / ``eval()`` mode propagation and ``zero_grad()``
- Validated ``state_dict()`` / ``load_state_dict(..., strict=True)`` restoration

Intentionally Omitted (Out of Scope)
------------------------------------
- Persistent non-parameter ``register_buffer`` state, forward/backward hooks,
  device placement (``.to()``), ``ModuleDict``/``ParameterList``, and ``torch.compile``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from earthcast.nn.parameter import Parameter


class Module:
    """Base class for all EarthCast neural network layers and models."""

    def __init__(self) -> None:
        object.__setattr__(self, "training", True)
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__} must implement forward().")

    def register_parameter(self, name: str, param: Parameter | None) -> None:
        if not name or "." in name:
            raise ValueError(f"Parameter name must be non-empty and contain no '.'; got {name!r}.")
        if param is not None and not isinstance(param, Parameter):
            raise TypeError(f"Expected Parameter or None for {name!r}; got {type(param).__name__}.")
        self._modules.pop(name, None)
        self._parameters[name] = param

    def register_module(self, name: str, module: Module | None) -> None:
        if not name or "." in name:
            raise ValueError(f"Module name must be non-empty and contain no '.'; got {name!r}.")
        if module is not None and not isinstance(module, Module):
            raise TypeError(f"Expected Module or None for {name!r}; got {type(module).__name__}.")
        self._parameters.pop(name, None)
        self._modules[name] = module

    def __setattr__(self, name: str, value: Any) -> None:
        params = self.__dict__.get("_parameters")
        mods = self.__dict__.get("_modules")
        if isinstance(value, Parameter):
            if params is None:
                raise AttributeError("Cannot assign Parameter before Module.__init__() is called.")
            self.__dict__.pop(name, None)
            self.register_parameter(name, value)
            return
        if isinstance(value, Module):
            if mods is None:
                raise AttributeError("Cannot assign Module before Module.__init__() is called.")
            self.__dict__.pop(name, None)
            self.register_module(name, value)
            return
        if params is not None and name in params:
            if value is None:
                params[name] = None
                return
            del params[name]
        if mods is not None and name in mods:
            if value is None:
                mods[name] = None
                return
            del mods[name]
        object.__setattr__(self, name, value)

    def __getattr__(self, name: str) -> Any:
        params = self.__dict__.get("_parameters")
        if params is not None and name in params:
            return params[name]
        mods = self.__dict__.get("_modules")
        if mods is not None and name in mods:
            return mods[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __delattr__(self, name: str) -> None:
        params = self.__dict__.get("_parameters", {})
        mods = self.__dict__.get("_modules", {})
        if name in params:
            del params[name]
        elif name in mods:
            del mods[name]
        else:
            object.__delattr__(self, name)

    def named_modules(
        self,
        prefix: str = "",
        *,
        memo: set[int] | None = None,
    ) -> Iterator[tuple[str, Module]]:
        """Yield ``(name, module)`` pairs recursively, deduplicating shared submodules."""
        seen = set() if memo is None else memo
        mid = id(self)
        if mid in seen:
            return
        seen.add(mid)
        yield prefix, self
        for name, mod in self._modules.items():
            if mod is None:
                continue
            sub_prefix = f"{prefix}.{name}" if prefix else name
            yield from mod.named_modules(sub_prefix, memo=seen)

    def modules(self) -> list[Module]:
        """Return unique modules in deterministic pre-order traversal."""
        return [mod for _, mod in self.named_modules()]

    def named_parameters(
        self,
        prefix: str = "",
        recurse: bool = True,
        *,
        memo: set[int] | None = None,
    ) -> Iterator[tuple[str, Parameter]]:
        """Yield ``(name, Parameter)`` pairs in stable order, deduplicating shared weights."""
        seen = set() if memo is None else memo
        for name, param in self._parameters.items():
            if param is None:
                continue
            pid = id(param)
            if pid in seen:
                continue
            seen.add(pid)
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, param
        if recurse:
            for mod_name, mod in self._modules.items():
                if mod is None:
                    continue
                sub_prefix = f"{prefix}.{mod_name}" if prefix else mod_name
                yield from mod.named_parameters(prefix=sub_prefix, recurse=True, memo=seen)

    def parameters(self, recurse: bool = True) -> list[Parameter]:
        """Return deduplicated trainable Parameters in deterministic registration order."""
        return [param for _, param in self.named_parameters(recurse=recurse)]

    def parameter_count(self, *, only_requires_grad: bool = False) -> int:
        """Return total scalar parameter count across unique registered Parameters."""
        return sum(
            p.size for p in self.parameters() if (not only_requires_grad or p.requires_grad)
        )

    def train(self, mode: bool = True) -> Module:
        """Set training mode recursively across all child modules."""
        flag = bool(mode)
        for mod in self.modules():
            object.__setattr__(mod, "training", flag)
        return self

    def eval(self) -> Module:
        """Set evaluation mode (``training=False``) recursively across all child modules."""
        return self.train(False)

    def zero_grad(self) -> None:
        """Clear accumulated gradients on all unique registered Parameters."""
        for param in self.parameters():
            param.zero_grad()

    def state_dict(self) -> dict[str, np.ndarray]:
        """Return a detached float64 copy of all unique named parameters."""
        return {name: param.numpy() for name, param in self.named_parameters()}

    def load_state_dict(self, state_dict: dict[str, Any], *, strict: bool = True) -> None:
        """Validate and atomically restore named parameters preserving Parameter object identities."""
        if not isinstance(state_dict, dict):
            raise TypeError(f"state_dict must be a dict; got {type(state_dict).__name__}.")
        named = dict(self.named_parameters())
        expected_keys = set(named.keys())
        provided_keys = set(state_dict.keys())
        if strict and expected_keys != provided_keys:
            missing = sorted(expected_keys - provided_keys)
            unexpected = sorted(provided_keys - expected_keys)
            raise ValueError(
                f"state_dict key mismatch (missing={missing}, unexpected={unexpected})."
            )

        validated: list[tuple[Parameter, np.ndarray]] = []
        for name, param in named.items():
            if name not in state_dict:
                continue
            arr = np.asarray(state_dict[name], dtype=np.float64)
            if arr.shape != param.shape:
                raise ValueError(
                    f"state_dict shape mismatch for '{name}': got {arr.shape}, expected {param.shape}."
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"state_dict parameter '{name}' contains non-finite values.")
            validated.append((param, arr.copy()))

        for param, arr in validated:
            param._apply_optimizer_update(arr)
            param.zero_grad()
