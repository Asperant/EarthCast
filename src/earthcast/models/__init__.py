"""Forecasting baseline, regression, classification, clustering, and PCA models."""

from earthcast.models.baselines import ClimatologyModel, PersistenceModel
from earthcast.models.classification_baselines import (
    CalendarProbabilityBaseline,
    HistoricalPrevalenceBaseline,
    MajorityClassBaseline,
    PrecipitationPersistenceBaseline,
)
from earthcast.models.dbscan import DBSCAN, compute_k_distances
from earthcast.models.hierarchical import AgglomerativeClustering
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
from earthcast.models.regularized_regression import LassoRegression, RidgeRegression
from earthcast.models.svm import LinearSVM, compute_hinge_objective_and_subgrads

__all__ = [
    "AgglomerativeClustering",
    "CalendarProbabilityBaseline",
    "ClimatologyModel",
    "DBSCAN",
    "GaussianNaiveBayes",
    "HistoricalPrevalenceBaseline",
    "IterativeLinearRegression",
    "KMeans",
    "KNNClassifier",
    "LassoRegression",
    "LinearSVM",
    "LogisticRegression",
    "MajorityClassBaseline",
    "NumPyLinearRegression",
    "NumPyPCA",
    "PersistenceModel",
    "PrecipitationPersistenceBaseline",
    "RidgeRegression",
    "compute_gradient_lipschitz_constant",
    "compute_hinge_objective_and_subgrads",
    "compute_k_distances",
    "compute_linear_objective_and_grads",
    "compute_logistic_objective_and_grads",
    "compute_sample_weights",
    "covariance_eigendecomposition_pca",
    "inspect_design_matrix_conditioning",
    "stable_sigmoid",
]
