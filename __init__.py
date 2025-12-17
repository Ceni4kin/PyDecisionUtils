
"""
PyDecisionUtils package
-----------------------

A lightweight Python toolkit for decision making under uncertainty.
Provides tools for processing payoff matrices and applying classical
decision criteria (Wald, Maximax, Hurwicz, Laplace, Savage).

Public API:
    - DecisionProblem: main class to work with decision matrices.
"""

from .matrix import DecisionProblem, CriterionResult
from .criteria import (
    wald_criterion,
    maximax_criterion,
    hurwicz_criterion,
    laplace_criterion,
)
from .regret import (
    regret_matrix,
    savage_criterion,
)
from .visualization import plot_regret_heatmap

__all__ = [
    "DecisionProblem",
    "CriterionResult",
    "wald_criterion",
    "maximax_criterion",
    "hurwicz_criterion",
    "laplace_criterion",
    "regret_matrix",
    "savage_criterion",
    "plot_regret_heatmap",
]

