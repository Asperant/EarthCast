"""Forecasting baseline, iterative, and regularized linear regression models."""

from earthcast.models.baselines import ClimatologyModel, PersistenceModel
from earthcast.models.iterative_regression import (
    IterativeLinearRegression,
    compute_gradient_lipschitz_constant,
    compute_linear_objective_and_grads,
)
from earthcast.models.linear_regression import (
    NumPyLinearRegression,
    inspect_design_matrix_conditioning,
)
from earthcast.models.regularized_regression import LassoRegression, RidgeRegression

__all__ = [
    "ClimatologyModel",
    "IterativeLinearRegression",
    "LassoRegression",
    "NumPyLinearRegression",
    "PersistenceModel",
    "RidgeRegression",
    "compute_gradient_lipschitz_constant",
    "compute_linear_objective_and_grads",
    "inspect_design_matrix_conditioning",
]
