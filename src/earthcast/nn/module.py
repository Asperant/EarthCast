"""Lightweight PyTorch-inspired Module abstraction for EarthCast neural networks.

Supported Behaviors
-------------------
- Automatic recursive registration of ``Parameter`` and child ``Module`` attributes
- Explicit ``register_buffer(name, value, persistent=True)`` for non-trainable arrays
  (excluded from ``parameters()``, included in ``state_dict()`` when persistent)
- Deterministic insertion-ordered ``parameters()``, ``named_parameters()``,
  ``buffers()``, and ``named_buffers()``
- Identity-based deduplication for shared parameters, modules, and buffers
- Recursive ``train(mode)`` / ``eval()`` mode propagation and ``zero_grad()``
- Validated atomic ``state_dict()`` / ``load_state_dict(..., strict=True)`` restoration

Intentionally Omitted (Out of Scope)
------------------------------------
- Forward/backward hooks, device placement (``.to()``), ``ModuleDict``/``ParameterList``,
  and ``torch.compile``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from earthcast.autodiff.tensor import Tensor
from earthcast.nn.parameter import Parameter


def _coerce_buffer_array(value: Any, name: str) -> np.ndarray:
    if isinstance(value, Parameter):
        raise TypeError(f"Buffer '{name}' cannot be a trainable Parameter.")
    if isinstance(value, Tensor):
        if value.requires_grad:
            raise ValueError(f"Buffer '{name}' cannot track gradients (requires_grad=True).")
        arr = value.numpy()
    else:
        raw = np.asarray(value)
        if raw.dtype == np.object_ or raw.dtype == np.bool_:
            raise TypeError(f"Buffer '{name}' must have numeric dtype; got {raw.dtype}.")
        if np.issubdtype(raw.dtype, np.integer):
            arr = raw.astype(np.int64, copy=True)
        else:
            arr = raw.astype(np.float64, copy=True)
    if not np.isfinite(arr).all():
        raise ValueError(f"Buffer '{name}' contains non-finite values.")
    return arr


class Module:
    """Base class for all EarthCast neural network layers and models."""

    def __init__(self) -> None:
        object.__setattr__(self, "training", True)
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_non_persistent_buffers_set", set())

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"{type(self).__name__} must implement forward().")

    def register_parameter(self, name: str, param: Parameter | None) -> None:
        if not name or "." in name:
            raise ValueError(f"Parameter name must be non-empty and contain no '.'; got {name!r}.")
        if param is not None and not isinstance(param, Parameter):
            raise TypeError(f"Expected Parameter or None for {name!r}; got {type(param).__name__}.")
        if name in self._buffers:
            raise KeyError(f"Attribute '{name}' is already registered as a buffer.")
        self._modules.pop(name, None)
        self._parameters[name] = param

    def register_module(self, name: str, module: Module | None) -> None:
        if not name or "." in name:
            raise ValueError(f"Module name must be non-empty and contain no '.'; got {name!r}.")
        if module is not None and not isinstance(module, Module):
            raise TypeError(f"Expected Module or None for {name!r}; got {type(module).__name__}.")
        if name in self._buffers:
            raise KeyError(f"Attribute '{name}' is already registered as a buffer.")
        self._parameters.pop(name, None)
        self._modules[name] = module

    def register_buffer(
        self,
        name: str,
        value: np.ndarray | Tensor | int | float | None,
        persistent: bool = True,
    ) -> None:
        """Register a non-trainable numeric buffer array (optionally excluded from ``state_dict``)."""
        if not name or "." in name:
            raise ValueError(f"Buffer name must be non-empty and contain no '.'; got {name!r}.")
        if name in self._parameters or name in self._modules:
            raise KeyError(f"Attribute '{name}' conflicts with existing parameter or submodule.")
        self.__dict__.pop(name, None)
        arr = None if value is None else _coerce_buffer_array(value, name)
        self._buffers[name] = arr
        if persistent:
            self._non_persistent_buffers_set.discard(name)
        else:
            self._non_persistent_buffers_set.add(name)

    def __setattr__(self, name: str, value: Any) -> None:
        params = self.__dict__.get("_parameters")
        mods = self.__dict__.get("_modules")
        bufs = self.__dict__.get("_buffers")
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
        if bufs is not None and name in bufs:
            if value is None:
                bufs[name] = None
                return
            arr = _coerce_buffer_array(value, name)
            prev = bufs[name]
            if prev is not None and prev.shape == arr.shape and prev.dtype == arr.dtype:
                prev[...] = arr
            else:
                bufs[name] = arr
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
        bufs = self.__dict__.get("_buffers")
        if bufs is not None and name in bufs:
            return bufs[name]
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __delattr__(self, name: str) -> None:
        params = self.__dict__.get("_parameters", {})
        mods = self.__dict__.get("_modules", {})
        bufs = self.__dict__.get("_buffers", {})
        non_pers = self.__dict__.get("_non_persistent_buffers_set", set())
        if name in params:
            del params[name]
        elif name in mods:
            del mods[name]
        elif name in bufs:
            del bufs[name]
            non_pers.discard(name)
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

    def named_buffers(
        self,
        prefix: str = "",
        recurse: bool = True,
        *,
        persistent_only: bool = False,
        memo: set[int] | None = None,
        seen_modules: set[int] | None = None,
    ) -> Iterator[tuple[str, np.ndarray]]:
        """Yield ``(name, ndarray)`` buffer pairs recursively, deduplicating shared modules/buffers."""
        seen = set() if memo is None else memo
        mod_seen = set() if seen_modules is None else seen_modules
        if id(self) in mod_seen:
            return
        mod_seen.add(id(self))
        for name, buf in self._buffers.items():
            if buf is None:
                continue
            if persistent_only and name in self._non_persistent_buffers_set:
                continue
            bid = id(buf)
            if bid in seen:
                continue
            seen.add(bid)
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, buf
        if recurse:
            for mod_name, mod in self._modules.items():
                if mod is None:
                    continue
                sub_prefix = f"{prefix}.{mod_name}" if prefix else mod_name
                yield from mod.named_buffers(
                    prefix=sub_prefix,
                    recurse=True,
                    persistent_only=persistent_only,
                    memo=seen,
                    seen_modules=mod_seen,
                )

    def buffers(self, recurse: bool = True) -> list[np.ndarray]:
        """Return deduplicated registered buffer arrays in deterministic registration order."""
        return [buf for _, buf in self.named_buffers(recurse=recurse)]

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
        """Return detached copies of all unique parameters and persistent buffers."""
        out: dict[str, np.ndarray] = {
            name: param.numpy() for name, param in self.named_parameters()
        }
        for name, buf in self.named_buffers(persistent_only=True):
            out[name] = buf.copy()
        return out

    def load_state_dict(self, state_dict: dict[str, Any], *, strict: bool = True) -> None:
        """Validate and atomically restore parameters and persistent buffers."""
        if not isinstance(state_dict, dict):
            raise TypeError(f"state_dict must be a dict; got {type(state_dict).__name__}.")
        named_params = dict(self.named_parameters())
        named_bufs = dict(self.named_buffers(persistent_only=True))
        expected_keys = set(named_params.keys()) | set(named_bufs.keys())
        provided_keys = set(state_dict.keys())
        if strict and expected_keys != provided_keys:
            missing = sorted(expected_keys - provided_keys)
            unexpected = sorted(provided_keys - expected_keys)
            raise ValueError(
                f"state_dict key mismatch (missing={missing}, unexpected={unexpected})."
            )

        validated_params: list[tuple[Parameter, np.ndarray]] = []
        for name, param in named_params.items():
            if name not in state_dict:
                continue
            arr = np.asarray(state_dict[name], dtype=np.float64)
            if arr.shape != param.shape:
                raise ValueError(
                    f"state_dict shape mismatch for '{name}': got {arr.shape}, expected {param.shape}."
                )
            if not np.isfinite(arr).all():
                raise ValueError(f"state_dict parameter '{name}' contains non-finite values.")
            validated_params.append((param, arr.copy()))

        validated_bufs: list[tuple[np.ndarray, np.ndarray]] = []
        for name, buf in named_bufs.items():
            if name not in state_dict:
                continue
            raw = np.asarray(state_dict[name])
            if raw.shape != buf.shape:
                raise ValueError(
                    f"state_dict buffer shape mismatch for '{name}': got {raw.shape}, expected {buf.shape}."
                )
            if np.issubdtype(buf.dtype, np.integer):
                if not np.issubdtype(raw.dtype, np.number) or not np.isfinite(raw).all():
                    raise ValueError(f"state_dict integer buffer '{name}' has invalid values.")
                arr = raw.astype(buf.dtype, copy=True)
            else:
                arr = raw.astype(np.float64, copy=True)
                if not np.isfinite(arr).all():
                    raise ValueError(f"state_dict buffer '{name}' contains non-finite values.")
            validated_bufs.append((buf, arr))

        for param, arr in validated_params:
            param._apply_optimizer_update(arr)
            param.zero_grad()
        for buf, arr in validated_bufs:
            buf[...] = arr
