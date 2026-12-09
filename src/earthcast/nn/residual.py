"""Differentiable ResidualBlock for tabular MLPs with identity or projection shortcuts."""

from __future__ import annotations

from earthcast.autodiff.operations import ensure_tensor
from earthcast.autodiff.tensor import Tensor
from earthcast.nn.activations import Identity, make_activation
from earthcast.nn.dropout import Dropout
from earthcast.nn.layers import Linear
from earthcast.nn.module import Module
from earthcast.nn.normalization import BatchNorm1d, LayerNorm
from earthcast.nn.sequential import Sequential


def _make_norm(norm_type: str | None, features: int) -> Module | None:
    if norm_type is None or str(norm_type).lower() in ("none", ""):
        return None
    key = str(norm_type).lower()
    if key in ("batchnorm", "batchnorm1d", "bn"):
        return BatchNorm1d(features)
    if key in ("layernorm", "ln"):
        return LayerNorm(features)
    raise ValueError(f"Unsupported norm_type {norm_type!r}; expected None, 'batchnorm', or 'layernorm'.")


class ResidualBlock(Module):
    """Residual block ``Y = shortcut(X) + F(X)`` supporting post-norm and pre-norm layouts.

    Parameters
    ----------
    in_features:
        Input width.
    out_features:
        Output width. Defaults to ``in_features`` (identity shortcut). When
        ``out_features != in_features`` or ``use_projection=True``, a linear
        projection shortcut aligns dimensions.
    hidden_dim:
        Intermediate width inside the two-layer residual branch. Defaults to ``out_features``.
    activation:
        Canonical activation name passed to ``make_activation``.
    norm_type:
        ``None``, ``'batchnorm'``, or ``'layernorm'``.
    norm_position:
        ``'post'`` (Linear -> [Norm] -> Act -> [Dropout] -> Linear -> [Norm]) or
        ``'pre'`` ([Norm] -> Act -> Linear -> [Dropout] -> [Norm] -> Act -> Linear).
    dropout_p:
        Inverted dropout probability in ``[0.0, 1.0)``.
    init_method:
        Weight initialization passed to ``Linear`` layers.
    seed:
        Base deterministic seed offset for layers and dropout.
    use_projection:
        Explicit override for projection shortcut; automatically True when
        ``in_features != out_features``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int | None = None,
        *,
        hidden_dim: int | None = None,
        activation: str = "relu",
        norm_type: str | None = None,
        norm_position: str = "post",
        dropout_p: float = 0.0,
        init_method: str = "he_normal",
        seed: int = 42,
        use_projection: bool | None = None,
    ) -> None:
        super().__init__()
        in_d = int(in_features)
        out_d = in_d if out_features is None else int(out_features)
        hid_d = out_d if hidden_dim is None else int(hidden_dim)
        if in_d < 1 or out_d < 1 or hid_d < 1:
            raise ValueError("ResidualBlock feature widths must all be >= 1.")
        pos = str(norm_position).lower()
        if pos not in ("post", "pre"):
            raise ValueError(f"norm_position must be 'post' or 'pre'; got {norm_position!r}.")

        self.in_features = in_d
        self.out_features = out_d
        self.hidden_dim = hid_d
        self.norm_type = norm_type
        self.norm_position = pos
        self.dropout_p = float(dropout_p)

        use_proj = (in_d != out_d) if use_projection is None else bool(use_projection)
        self.use_projection = use_proj

        layers: list[Module] = []
        if pos == "pre":
            n1 = _make_norm(norm_type, in_d)
            if n1 is not None:
                layers.append(n1)
            layers.append(make_activation(activation))
            layers.append(
                Linear(in_d, hid_d, bias=True, init_method=init_method, seed=int(seed))
            )
            if self.dropout_p > 0.0:
                layers.append(Dropout(self.dropout_p, seed=int(seed) + 13))
            n2 = _make_norm(norm_type, hid_d)
            if n2 is not None:
                layers.append(n2)
            layers.append(make_activation(activation))
            layers.append(
                Linear(hid_d, out_d, bias=True, init_method=init_method, seed=int(seed) + 101)
            )
            if self.dropout_p > 0.0:
                layers.append(Dropout(self.dropout_p, seed=int(seed) + 113))
        else:
            use_bias_hidden = norm_type is None
            layers.append(
                Linear(in_d, hid_d, bias=use_bias_hidden, init_method=init_method, seed=int(seed))
            )
            n1 = _make_norm(norm_type, hid_d)
            if n1 is not None:
                layers.append(n1)
            layers.append(make_activation(activation))
            if self.dropout_p > 0.0:
                layers.append(Dropout(self.dropout_p, seed=int(seed) + 13))
            layers.append(
                Linear(hid_d, out_d, bias=use_bias_hidden, init_method=init_method, seed=int(seed) + 101)
            )
            n2 = _make_norm(norm_type, out_d)
            if n2 is not None:
                layers.append(n2)
            if self.dropout_p > 0.0:
                layers.append(Dropout(self.dropout_p, seed=int(seed) + 113))

        self.residual_branch = Sequential(*layers)
        if use_proj:
            self.shortcut: Module = Linear(
                in_d, out_d, bias=False, init_method=init_method, seed=int(seed) + 211
            )
        else:
            self.shortcut = Identity()

    def forward(self, x: Tensor) -> Tensor:
        xt = ensure_tensor(x)
        return self.shortcut(xt) + self.residual_branch(xt)

    def __repr__(self) -> str:
        return (
            f"ResidualBlock(in_features={self.in_features}, out_features={self.out_features}, "
            f"hidden_dim={self.hidden_dim}, norm_type={self.norm_type!r}, "
            f"norm_position={self.norm_position!r}, dropout_p={self.dropout_p})"
        )
