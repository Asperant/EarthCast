"""Reusable NumPy neural network engine built on EarthCast autodiff."""

from earthcast.autodiff import is_grad_enabled, no_grad
from earthcast.nn.activations import (
    GELU,
    Identity,
    LeakyReLU,
    ReLU,
    SiLU,
    Sigmoid,
    Softplus,
    Tanh,
    make_activation,
)
from earthcast.nn.checkpoint import (
    load_inference_checkpoint,
    load_training_checkpoint,
    save_inference_checkpoint,
    save_training_checkpoint,
)
from earthcast.nn.dropout import Dropout
from earthcast.nn.initialization import (
    INITIALIZATION_METHODS,
    compute_fans,
    he_normal_init,
    he_uniform_init,
    initialize_weights,
    normal_init,
    xavier_normal_init,
    xavier_uniform_init,
    zeros_init,
)
from earthcast.nn.layers import Linear
from earthcast.nn.module import Module
from earthcast.nn.normalization import BatchNorm1d, LayerNorm
from earthcast.nn.parameter import Parameter
from earthcast.nn.residual import ResidualBlock
from earthcast.nn.sequential import Sequential
from earthcast.nn.training import (
    Trainer,
    build_adamw_weight_decays,
    build_mlp_backbone,
    compute_activation_diagnostics,
    compute_layer_gradient_norms,
    compute_parameter_norm,
    compute_total_gradient_norm,
    predict_batched,
    track_persistent_inactivity,
)

__all__ = [
    "BatchNorm1d",
    "Dropout",
    "GELU",
    "INITIALIZATION_METHODS",
    "Identity",
    "LayerNorm",
    "LeakyReLU",
    "Linear",
    "Module",
    "Parameter",
    "ReLU",
    "ResidualBlock",
    "Sequential",
    "SiLU",
    "Sigmoid",
    "Softplus",
    "Tanh",
    "Trainer",
    "build_adamw_weight_decays",
    "build_mlp_backbone",
    "compute_activation_diagnostics",
    "compute_fans",
    "compute_layer_gradient_norms",
    "compute_parameter_norm",
    "compute_total_gradient_norm",
    "he_normal_init",
    "he_uniform_init",
    "initialize_weights",
    "is_grad_enabled",
    "load_inference_checkpoint",
    "load_training_checkpoint",
    "make_activation",
    "no_grad",
    "normal_init",
    "predict_batched",
    "save_inference_checkpoint",
    "save_training_checkpoint",
    "track_persistent_inactivity",
    "xavier_normal_init",
    "xavier_uniform_init",
    "zeros_init",
]
