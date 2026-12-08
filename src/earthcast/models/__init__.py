"""Forecasting baseline, iterative, regularized regression, and classification models."""

from earthcast.models.baselines import ClimatologyModel, PersistenceModel
from earthcast.models.classification_baselines import (
    CalendarProbabilityBaseline,
    HistoricalPrevalenceBaseline,
    MajorityClassBaseline,
    PrecipitationPersistenceBaseline,
)
from earthcast.models.iterative_regression import (
    IterativeLinearRegression,
    compute_gradient_lipschitz_constant,
    compute_linear_objective_and_grads,
)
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
from earthcast.models.regularized_regression import LassoRegression, RidgeRegression
from earthcast.models.svm import LinearSVM, compute_hinge_objective_and_subgrads

__all__ = [
    "CalendarProbabilityBaseline",
    "ClimatologyModel",
    "GaussianNaiveBayes",
    "HistoricalPrevalenceBaseline",
    "IterativeLinearRegression",
    "KNNClassifier",
    "LassoRegression",
    "LinearSVM",
    "LogisticRegression",
    "MajorityClassBaseline",
    "NumPyLinearRegression",
    "PersistenceModel",
    "PrecipitationPersistenceBaseline",
    "RidgeRegression",
    "compute_gradient_lipschitz_constant",
    "compute_hinge_objective_and_subgrads",
    "compute_linear_objective_and_grads",
    "compute_logistic_objective_and_grads",
    "compute_sample_weights",
    "inspect_design_matrix_conditioning",
    "stable_sigmoid",
]
