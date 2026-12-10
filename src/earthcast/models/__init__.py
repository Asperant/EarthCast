"""Forecasting baseline, regression, classification, clustering, and PCA models."""

from earthcast.models.adaboost import BinaryAdaBoostClassifier
from earthcast.models.bagging import BaggingClassifier, BaggingRegressor
from earthcast.models.baselines import ClimatologyModel, PersistenceModel
from earthcast.models.classification_baselines import (
    CalendarProbabilityBaseline,
    HistoricalPrevalenceBaseline,
    MajorityClassBaseline,
    PrecipitationPersistenceBaseline,
)
from earthcast.models.dbscan import DBSCAN, compute_k_distances
from earthcast.models.decision_tree import DecisionTreeClassifier, DecisionTreeRegressor
from earthcast.models.gradient_boosting import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    compute_negative_gradient,
)
from earthcast.models.hierarchical import AgglomerativeClustering
from earthcast.models.hybrid_cnn import (
    HybridCNNClassifier,
    HybridCNNMLPNet,
    HybridCNNRegressor,
    TorchHybridCNNMLPNet,
)
from earthcast.models.hybrid_recurrent import (
    HybridRecurrentClassifier,
    HybridRecurrentMLPNet,
    HybridRecurrentRegressor,
    TorchHybridRecurrentMLPNet,
    sync_custom_hybrid_recurrent_to_torch,
)
from earthcast.models.hybrid_transformer import (
    HybridTransformerClassifier,
    HybridTransformerMLPNet,
    HybridTransformerRegressor,
    TorchHybridTransformerMLPNet,
    sync_custom_hybrid_transformer_to_torch,
)
from earthcast.models.iterative_regression import (
    IterativeLinearRegression,
    compute_gradient_lipschitz_constant,
    compute_linear_objective_and_grads,
)
from earthcast.models.kmeans import KMeans
from earthcast.models.knn import KNNClassifier
from earthcast.models.linear_regression import (
    NumPyLinearRegression,
    inspect_design_matrix_conditioning,
)
from earthcast.models.logistic_regression import (
    LogisticRegression,
    compute_logistic_objective_and_grads,
    compute_sample_weights,
    stable_sigmoid,
)
from earthcast.models.naive_bayes import GaussianNaiveBayes
from earthcast.models.pca import NumPyPCA, covariance_eigendecomposition_pca
from earthcast.models.random_forest import RandomForestClassifier, RandomForestRegressor
from earthcast.models.recurrent import (
    GRUClassifier,
    GRURegressor,
    LSTMClassifier,
    LSTMRegressor,
    RNNClassifier,
    RNNRegressor,
    RecurrentEncoderNet,
    TorchRecurrentNet,
    sync_custom_recurrent_to_torch,
)
from earthcast.models.regularized_regression import LassoRegression, RidgeRegression
from earthcast.models.spatial_cnn import (
    SpatialCNNClassifier,
    SpatialCNNNet,
    SpatialCNNRegressor,
    StaticFeatureScaler,
    TorchSpatialCNNNet,
    TorchSpatialResBlock,
    compute_receptive_field,
    extract_spatial_crop,
    sync_custom_cnn_to_torch,
)
from earthcast.models.svm import LinearSVM, compute_hinge_objective_and_subgrads
from earthcast.models.transformer import (
    GRUAttentionClassifier,
    GRUAttentionNet,
    GRUAttentionRegressor,
    TemporalTransformerNet,
    TorchGRUAttentionNet,
    TorchTemporalTransformerNet,
    TransformerClassifier,
    TransformerRegressor,
    sync_custom_gru_attn_to_torch,
    sync_custom_transformer_to_torch,
)

__all__ = [
    "AgglomerativeClustering",
    "BaggingClassifier",
    "BaggingRegressor",
    "BinaryAdaBoostClassifier",
    "CalendarProbabilityBaseline",
    "ClimatologyModel",
    "DBSCAN",
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GRUAttentionClassifier",
    "GRUAttentionNet",
    "GRUAttentionRegressor",
    "GRUClassifier",
    "GRURegressor",
    "GaussianNaiveBayes",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "HistoricalPrevalenceBaseline",
    "HybridCNNClassifier",
    "HybridCNNMLPNet",
    "HybridCNNRegressor",
    "HybridRecurrentClassifier",
    "HybridRecurrentMLPNet",
    "HybridRecurrentRegressor",
    "HybridTransformerClassifier",
    "HybridTransformerMLPNet",
    "HybridTransformerRegressor",
    "IterativeLinearRegression",
    "KMeans",
    "KNNClassifier",
    "LSTMClassifier",
    "LSTMRegressor",
    "LassoRegression",
    "LinearSVM",
    "LogisticRegression",
    "MajorityClassBaseline",
    "NumPyLinearRegression",
    "NumPyPCA",
    "PersistenceModel",
    "PrecipitationPersistenceBaseline",
    "RNNClassifier",
    "RNNRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
    "RecurrentEncoderNet",
    "RidgeRegression",
    "SpatialCNNClassifier",
    "SpatialCNNNet",
    "SpatialCNNRegressor",
    "StaticFeatureScaler",
    "TemporalTransformerNet",
    "TorchGRUAttentionNet",
    "TorchHybridCNNMLPNet",
    "TorchHybridRecurrentMLPNet",
    "TorchHybridTransformerMLPNet",
    "TorchRecurrentNet",
    "TorchSpatialCNNNet",
    "TorchSpatialResBlock",
    "TorchTemporalTransformerNet",
    "TransformerClassifier",
    "TransformerRegressor",
    "compute_gradient_lipschitz_constant",
    "compute_hinge_objective_and_subgrads",
    "compute_k_distances",
    "compute_linear_objective_and_grads",
    "compute_logistic_objective_and_grads",
    "compute_negative_gradient",
    "compute_receptive_field",
    "compute_sample_weights",
    "covariance_eigendecomposition_pca",
    "extract_spatial_crop",
    "inspect_design_matrix_conditioning",
    "stable_sigmoid",
    "sync_custom_cnn_to_torch",
    "sync_custom_gru_attn_to_torch",
    "sync_custom_hybrid_recurrent_to_torch",
    "sync_custom_hybrid_transformer_to_torch",
    "sync_custom_recurrent_to_torch",
    "sync_custom_transformer_to_torch",
]
