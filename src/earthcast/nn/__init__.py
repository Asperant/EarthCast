"""Reusable NumPy neural network engine built on EarthCast autodiff."""

from earthcast.autodiff import is_grad_enabled, no_grad
from earthcast.nn.activations import (
    GELU,
    Identity,
    LeakyReLU,
    ReLU,
    Sigmoid,
    SiLU,
    Softplus,
    Tanh,
    make_activation,
)
from earthcast.nn.attention import (
    LearnedAttentionPooling,
    LearnedPositionalEncoding,
    MultiHeadAttention,
    SinusoidalPositionalEncoding,
    compute_cyclic_calendar_encoding,
    compute_sinusoidal_table,
)
from earthcast.nn.checkpoint import (
    load_inference_checkpoint,
    load_training_checkpoint,
    save_inference_checkpoint,
    save_training_checkpoint,
)
from earthcast.nn.clipping import clip_grad_norm, clip_grad_value, compute_stable_global_norm
from earthcast.nn.convlstm import (
    ConvLSTM,
    ConvLSTMCell,
    TorchConvLSTM,
    TorchConvLSTMCell,
    sync_custom_convlstm_to_torch,
)
from earthcast.nn.convolution import Conv2d
from earthcast.nn.convolution3d import (
    Conv3d,
    GlobalAvgPool3d,
    Small3DCNN,
    TorchSmall3DCNN,
    sync_custom_3dcnn_to_torch,
)
from earthcast.nn.dropout import Dropout
from earthcast.nn.initialization import (
    INITIALIZATION_METHODS,
    compute_fans,
    he_normal_init,
    he_uniform_init,
    initialize_weights,
    normal_init,
    orthogonal_init,
    xavier_normal_init,
    xavier_uniform_init,
    zeros_init,
)
from earthcast.nn.layers import Linear
from earthcast.nn.module import Module
from earthcast.nn.normalization import BatchNorm1d, LayerNorm
from earthcast.nn.parameter import Parameter
from earthcast.nn.pooling import AvgPool2d, Flatten, GlobalAveragePool2d, MaxPool2d
from earthcast.nn.recurrent import GRU, LSTM, RNN, GRUCell, LSTMCell, RNNCell, manual_rnn_bptt_reference
from earthcast.nn.residual import ResidualBlock
from earthcast.nn.schedulers import (
    CosineAnnealingLR,
    ExponentialLR,
    LinearWarmupLR,
    LRScheduler,
    ReduceLROnPlateau,
    StepLR,
    WarmupCosineLR,
    make_scheduler,
)
from earthcast.nn.sequential import Sequential
from earthcast.nn.spatial import BatchNorm2d, GroupNorm, SpatialAggregator, SpatialResidualBlock
from earthcast.nn.spatiotemporal import (
    SharedSpatialEncoder,
    TorchSharedSpatialEncoder,
    sync_custom_spatial_encoder_to_torch,
)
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
from earthcast.nn.transformer import (
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)

__all__ = [
    "AvgPool2d",
    "BatchNorm1d",
    "BatchNorm2d",
    "Conv2d",
    "Conv3d",
    "ConvLSTM",
    "ConvLSTMCell",
    "CosineAnnealingLR",
    "Dropout",
    "ExponentialLR",
    "Flatten",
    "GELU",
    "GRU",
    "GRUCell",
    "GlobalAveragePool2d",
    "GlobalAvgPool3d",
    "GroupNorm",
    "INITIALIZATION_METHODS",
    "Identity",
    "LRScheduler",
    "LSTM",
    "LSTMCell",
    "LayerNorm",
    "LeakyReLU",
    "LearnedAttentionPooling",
    "LearnedPositionalEncoding",
    "Linear",
    "LinearWarmupLR",
    "MaxPool2d",
    "Module",
    "MultiHeadAttention",
    "Parameter",
    "RNN",
    "RNNCell",
    "ReLU",
    "ReduceLROnPlateau",
    "ResidualBlock",
    "Sequential",
    "SharedSpatialEncoder",
    "SiLU",
    "Sigmoid",
    "SinusoidalPositionalEncoding",
    "Small3DCNN",
    "Softplus",
    "SpatialAggregator",
    "SpatialResidualBlock",
    "StepLR",
    "Tanh",
    "TorchConvLSTM",
    "TorchConvLSTMCell",
    "TorchSharedSpatialEncoder",
    "TorchSmall3DCNN",
    "Trainer",
    "TransformerDecoder",
    "TransformerDecoderLayer",
    "TransformerEncoder",
    "TransformerEncoderLayer",
    "WarmupCosineLR",
    "build_adamw_weight_decays",
    "build_mlp_backbone",
    "sync_custom_3dcnn_to_torch",
    "sync_custom_convlstm_to_torch",
    "sync_custom_spatial_encoder_to_torch",
    "clip_grad_norm",
    "clip_grad_value",
    "compute_activation_diagnostics",
    "compute_cyclic_calendar_encoding",
    "compute_fans",
    "compute_layer_gradient_norms",
    "compute_parameter_norm",
    "compute_sinusoidal_table",
    "compute_stable_global_norm",
    "compute_total_gradient_norm",
    "he_normal_init",
    "he_uniform_init",
    "initialize_weights",
    "is_grad_enabled",
    "load_inference_checkpoint",
    "load_training_checkpoint",
    "make_activation",
    "make_scheduler",
    "manual_rnn_bptt_reference",
    "no_grad",
    "normal_init",
    "orthogonal_init",
    "predict_batched",
    "save_inference_checkpoint",
    "save_training_checkpoint",
    "track_persistent_inactivity",
    "xavier_normal_init",
    "xavier_uniform_init",
    "zeros_init",
]
