"""Reproducible float64 neural network weight initialization strategies."""

from __future__ import annotations

import math

import numpy as np


def compute_fans(shape: tuple[int, ...]) -> tuple[int, int]:
    """Compute ``(fan_in, fan_out)`` for 1D, 2D (in, out), or ND (out, in, *kernel) shapes."""
    if not shape or any(int(d) < 1 for d in shape):
        raise ValueError(f"Parameter shape dimensions must all be >= 1; got {shape!r}.")
    if len(shape) == 1:
        return int(shape[0]), int(shape[0])
    if len(shape) == 2:
        return int(shape[0]), int(shape[1])
    # Convolutional weight convention: (out_channels, in_channels, *kernel_spatial_dims)
    receptive = int(np.prod(shape[2:]))
    return int(shape[1]) * receptive, int(shape[0]) * receptive


def _resolve_rng(seed: int | None, rng: np.random.Generator | None) -> np.random.Generator:
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


def zeros_init(shape: tuple[int, ...], **_kwargs: object) -> np.ndarray:
    """Initialize parameters to float64 zeros."""
    compute_fans(shape)
    return np.zeros(shape, dtype=np.float64)


def normal_init(
    shape: tuple[int, ...],
    *,
    std: float = 0.01,
    seed: int | None = 42,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Initialize parameters from zero-mean normal distribution ``N(0, std^2)``."""
    compute_fans(shape)
    s = float(std)
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError(f"std must be positive and finite; got {std!r}.")
    gen = _resolve_rng(seed, rng)
    return gen.normal(loc=0.0, scale=s, size=shape).astype(np.float64)


def xavier_uniform_init(
    shape: tuple[int, ...],
    *,
    gain: float = 1.0,
    seed: int | None = 42,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Glorot/Xavier uniform initializer: ``U[-bound, bound]``, ``bound = gain * sqrt(6 / (fan_in + fan_out))``."""
    fan_in, fan_out = compute_fans(shape)
    g = float(gain)
    if not np.isfinite(g) or g <= 0.0:
        raise ValueError(f"gain must be positive and finite; got {gain!r}.")
    bound = g * math.sqrt(6.0 / float(fan_in + fan_out))
    gen = _resolve_rng(seed, rng)
    return gen.uniform(low=-bound, high=bound, size=shape).astype(np.float64)


def xavier_normal_init(
    shape: tuple[int, ...],
    *,
    gain: float = 1.0,
    seed: int | None = 42,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Glorot/Xavier normal initializer: ``N(0, std^2)``, ``std = gain * sqrt(2 / (fan_in + fan_out))``."""
    fan_in, fan_out = compute_fans(shape)
    g = float(gain)
    if not np.isfinite(g) or g <= 0.0:
        raise ValueError(f"gain must be positive and finite; got {gain!r}.")
    std = g * math.sqrt(2.0 / float(fan_in + fan_out))
    gen = _resolve_rng(seed, rng)
    return gen.normal(loc=0.0, scale=std, size=shape).astype(np.float64)


def he_uniform_init(
    shape: tuple[int, ...],
    *,
    seed: int | None = 42,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Kaiming/He uniform initializer for ReLU: ``U[-bound, bound]``, ``bound = sqrt(6 / fan_in)``."""
    fan_in, _ = compute_fans(shape)
    bound = math.sqrt(6.0 / float(fan_in))
    gen = _resolve_rng(seed, rng)
    return gen.uniform(low=-bound, high=bound, size=shape).astype(np.float64)


def he_normal_init(
    shape: tuple[int, ...],
    *,
    seed: int | None = 42,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Kaiming/He normal initializer for ReLU: ``N(0, 2 / fan_in)``."""
    fan_in, _ = compute_fans(shape)
    std = math.sqrt(2.0 / float(fan_in))
    gen = _resolve_rng(seed, rng)
    return gen.normal(loc=0.0, scale=std, size=shape).astype(np.float64)


def orthogonal_init(
    shape: tuple[int, ...],
    *,
    gain: float = 1.0,
    seed: int | None = 42,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Orthogonal matrix initialization via QR decomposition (matching Saxe et al. / torch.nn.init.orthogonal_)."""
    compute_fans(shape)
    if len(shape) < 2:
        raise ValueError(f"orthogonal_init requires at least 2 dimensions; got {shape!r}.")
    g = float(gain)
    if not np.isfinite(g) or g <= 0.0:
        raise ValueError(f"gain must be positive and finite; got {gain!r}.")
    rows = int(shape[0])
    cols = int(np.prod(shape[1:]))
    gen = _resolve_rng(seed, rng)
    flattened = gen.normal(loc=0.0, scale=1.0, size=(rows, cols)).astype(np.float64)
    if rows < cols:
        flattened = flattened.T
    q, r = np.linalg.qr(flattened)
    d = np.diag(r)
    ph = np.sign(d)
    ph[ph == 0.0] = 1.0
    q = q * ph
    if rows < cols:
        q = q.T
    return (g * q.reshape(shape)).astype(np.float64)


INITIALIZATION_METHODS = {
    "zeros": zeros_init,
    "normal": normal_init,
    "xavier_uniform": xavier_uniform_init,
    "xavier_normal": xavier_normal_init,
    "he_uniform": he_uniform_init,
    "he_normal": he_normal_init,
    "orthogonal": orthogonal_init,
}


def initialize_weights(
    shape: tuple[int, ...],
    method: str = "he_normal",
    *,
    seed: int | None = 42,
    rng: np.random.Generator | None = None,
    std: float = 0.01,
    gain: float = 1.0,
) -> np.ndarray:
    """Dispatch float64 weight initialization by canonical method name."""
    key = str(method).lower()
    if key not in INITIALIZATION_METHODS:
        raise ValueError(
            f"Unsupported initialization method {method!r}; expected one of {sorted(INITIALIZATION_METHODS)}."
        )
    if key == "zeros":
        return zeros_init(shape)
    if key == "normal":
        return normal_init(shape, std=std, seed=seed, rng=rng)
    if key in ("xavier_uniform", "xavier_normal", "orthogonal"):
        return INITIALIZATION_METHODS[key](shape, gain=gain, seed=seed, rng=rng)
    return INITIALIZATION_METHODS[key](shape, seed=seed, rng=rng)
