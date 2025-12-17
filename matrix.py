from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Dict

import numpy as np
import pandas as pd

from .criteria import (
    wald_criterion,
    maximax_criterion,
    hurwicz_criterion,
    laplace_criterion,
)
from .regret import regret_matrix, savage_criterion


def _to_dataframe(payoff_matrix: Any) -> pd.DataFrame:
    """
    Convert input payoff matrix to a pandas.DataFrame.

    Accepted types:
    - pandas.DataFrame
    - numpy.ndarray (2D)
    - list of lists / other 2D array-like

    This function does NOT do full validation, only conversion.
    """
    if isinstance(payoff_matrix, pd.DataFrame):
        return payoff_matrix.copy()

    if isinstance(payoff_matrix, np.ndarray):
        if payoff_matrix.ndim != 2:
            raise ValueError(
                f"Expected 2D numpy array for payoff matrix, got {payoff_matrix.ndim}D."
            )
        return pd.DataFrame(payoff_matrix)

    try:
        arr = np.array(payoff_matrix)
    except Exception as exc:  
        raise ValueError("Could not convert payoff_matrix to array-like object.") from exc

    if arr.ndim != 2:
        raise ValueError(
            f"Expected a 2D structure (rows × columns) for payoff matrix, got {arr.ndim}D."
        )

    return pd.DataFrame(arr)


def _ensure_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure that all values in the DataFrame are numeric and finite.

    Raises ValueError if:
    - Conversion to numeric fails.
    - There are NaN or infinite values.
    """
    try:
        numeric_df = df.apply(pd.to_numeric, errors="raise")
    except Exception as exc:  
        raise ValueError("Payoff matrix must contain only numeric values.") from exc

    values = numeric_df.to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Payoff matrix must not contain NaN or infinite values.")

    return numeric_df


def _apply_labels(
    df: pd.DataFrame,
    alternatives: Optional[Iterable[str]] = None,
    states: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Apply labels for alternatives (rows) and states of nature (columns).

    If labels are not provided, default ones are generated:
    - rows: A1, A2, ...
    - columns: s1, s2, ...
    """
    n_rows, n_cols = df.shape

    if alternatives is not None:
        alternatives = list(alternatives)
        if len(alternatives) != n_rows:
            raise ValueError(
                f"Number of alternatives ({len(alternatives)}) does not match "
                f"number of rows in payoff matrix ({n_rows})."
            )
        df.index = list(alternatives)
    else:
        df.index = [f"A{i + 1}" for i in range(n_rows)]

    if states is not None:
        states = list(states)
        if len(states) != n_cols:
            raise ValueError(
                f"Number of states ({len(states)}) does not match "
                f"number of columns in payoff matrix ({n_cols})."
            )
        df.columns = list(states)
    else:
        df.columns = [f"s{j + 1}" for j in range(n_cols)]

    return df


@dataclass
class CriterionResult:
    """
    Container for the result of a decision criterion.

    Attributes
    ----------
    criterion_name : str
        Human-readable name of the criterion.
    scores : pandas.Series
        Criterion score for each alternative.
    optimal_alternatives : list[str]
        Alternatives that satisfy the optimality rule
        (maximization or minimization, depending on the criterion).
    extra : dict, optional
        Optional extra data, e.g. regret matrix for Savage criterion.
    """

    criterion_name: str
    scores: pd.Series
    optimal_alternatives: List[str]
    extra: Optional[Dict[str, Any]] = None

    def summary(self) -> str:
        """Return a formatted text summary of the result."""
        lines = [f"Criterion: {self.criterion_name}"]
        lines.append("Scores:")
        for alt, value in self.scores.items():
            lines.append(f"  {alt}: {value}")
        lines.append("Optimal alternative(s): " + ", ".join(self.optimal_alternatives))
        return "\n".join(lines)

    def __str__(self) -> str: 
        return self.summary()


class DecisionProblem:
    """
    Represents a decision problem under uncertainty defined by a payoff matrix.

    The payoff matrix contains alternatives in rows and states of nature in columns.

    Parameters
    ----------
    payoff_matrix : pandas.DataFrame or numpy.ndarray or 2D array-like
        Matrix of payoffs.
    alternatives : iterable of str, optional
        Names of alternatives (row labels). If None, defaults to A1, A2, ...
    states : iterable of str, optional
        Names of states of nature (column labels). If None, defaults to s1, s2, ...
    name : str, optional
        Optional human-readable name of the decision problem.

    Raises
    ------
    ValueError
        If the matrix is empty, not 2D, contains non-numeric or missing values,
        or the labels do not match the matrix shape.
    """

    def __init__(
        self,
        payoff_matrix: Any,
        alternatives: Optional[Iterable[str]] = None,
        states: Optional[Iterable[str]] = None,
        name: Optional[str] = None,
    ) -> None:
        if payoff_matrix is None:
            raise ValueError("payoff_matrix must not be None.")

        df = _to_dataframe(payoff_matrix)

        if df.shape[0] == 0 or df.shape[1] == 0:
            raise ValueError("payoff_matrix must have at least one row and one column.")

        df = _ensure_numeric(df)
        df = _apply_labels(df, alternatives=alternatives, states=states)

        self._payoff: pd.DataFrame = df
        self.name: Optional[str] = name

    @property
    def payoff(self) -> pd.DataFrame:
        """
        Return a copy of the internal payoff matrix.

        The original matrix inside the object remains immutable from outside.
        """
        return self._payoff.copy()

    @property
    def alternatives(self) -> List[str]:
        """Return the list of alternative names (row labels)."""
        return list(self._payoff.index)

    @property
    def states(self) -> List[str]:
        """Return the list of state names (column labels)."""
        return list(self._payoff.columns)

    @property
    def shape(self) -> tuple[int, int]:
        """Return the shape of the payoff matrix as (n_alternatives, n_states)."""
        return self._payoff.shape

    def _build_result(
        self,
        criterion_name: str,
        scores: pd.Series,
        maximize: bool = True,
        extra: Optional[Dict[str, Any]] = None,
    ) -> CriterionResult:
        """
        Build a CriterionResult from raw scores.

        Parameters
        ----------
        criterion_name : str
            Name of the criterion.
        scores : pandas.Series
            Scores per alternative.
        maximize : bool, default True
            If True, choose alternatives with maximum score.
            If False, choose alternatives with minimum score.
        extra : dict, optional
            Any extra data to attach.
        """
        if maximize:
            best_value = scores.max()
            mask = scores == best_value
        else:
            best_value = scores.min()
            mask = scores == best_value

        optimal = list(scores.index[mask])
        return CriterionResult(
            criterion_name=criterion_name,
            scores=scores,
            optimal_alternatives=optimal,
            extra=extra,
        )

    def wald(self) -> CriterionResult:
        """
        Apply Wald (maximin) criterion.

        Strategy: for each alternative take the minimum payoff across all states,
        then select the alternative(s) with the maximum of these minima.
        """
        scores = wald_criterion(self._payoff)
        return self._build_result("Wald (maximin)", scores, maximize=True)

    def maximax(self) -> CriterionResult:
        """
        Apply Maximax (optimistic) criterion.

        Strategy: for each alternative take the maximum payoff, then choose
        the alternative(s) with the largest value.
        """
        scores = maximax_criterion(self._payoff)
        return self._build_result("Maximax (optimistic)", scores, maximize=True)

    def hurwicz(self, alpha: float = 0.5) -> CriterionResult:
        """
        Apply Hurwicz criterion with optimism index `alpha`.

        Parameters
        ----------
        alpha : float, default 0.5
            Optimism index in [0, 1].
            alpha = 1.0  -> fully optimistic (like Maximax),
            alpha = 0.0  -> fully pessimistic (like Wald).
        """
        if not (0.0 <= alpha <= 1.0):
            raise ValueError("alpha must be between 0 and 1 inclusive.")
        scores = hurwicz_criterion(self._payoff, alpha=alpha)
        return self._build_result(f"Hurwicz (alpha={alpha})", scores, maximize=True)

    def laplace(self) -> CriterionResult:
        """
        Apply Laplace criterion (equiprobable states).

        Strategy: assume all states of nature are equally likely and choose
        the alternative(s) with the highest mean payoff.
        """
        scores = laplace_criterion(self._payoff)
        return self._build_result("Laplace (equal probabilities)", scores, maximize=True)

    def savage(self) -> CriterionResult:
        """
        Apply Savage (minimax regret) criterion.

        Strategy:
        1. Build regret matrix (best payoff in each state minus actual payoff).
        2. For each alternative compute its maximum regret.
        3. Choose alternative(s) with minimal maximum regret.
        """
        reg = regret_matrix(self._payoff)
        scores = savage_criterion(self._payoff)
        return self._build_result(
            "Savage (minimax regret)",
            scores,
            maximize=False,  
            extra={"regret_matrix": reg},
        )

    def as_dataframe(self) -> pd.DataFrame:
        """Alias for `payoff` to make the intent explicit in user code."""
        return self.payoff

    def __repr__(self) -> str: 
        title = f"DecisionProblem(name={self.name!r})" if self.name else "DecisionProblem"
        return f"<{title} shape={self._payoff.shape}>"
