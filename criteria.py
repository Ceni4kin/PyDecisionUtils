from typing import Any

import pandas as pd


def _to_dataframe(data: Any) -> pd.DataFrame:
    """
    Internal helper: convert input to pandas.DataFrame.

    For now assumes that the data is already a valid 2D structure.
    Final validation will be done in DecisionProblem.
    """
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return pd.DataFrame(data)


def wald_criterion(payoff: Any) -> pd.Series:
    """
    Wald (maximin) criterion.

    Parameters
    ----------
    payoff : pandas.DataFrame or array-like
        Payoff matrix with alternatives in rows and states in columns.

    Returns
    -------
    pandas.Series
        For each alternative: its minimum payoff across all states.
    """
    df = _to_dataframe(payoff)
    return df.min(axis=1)


def maximax_criterion(payoff: Any) -> pd.Series:
    """
    Maximax (optimistic) criterion.

    Returns, for each alternative, its maximum payoff.
    """
    df = _to_dataframe(payoff)
    return df.max(axis=1)


def hurwicz_criterion(payoff: Any, alpha: float = 0.5) -> pd.Series:
    """
    Hurwicz criterion (pessimism–optimism).

    Parameters
    ----------
    payoff : pandas.DataFrame or array-like
    alpha : float, default 0.5
        Optimism index in [0, 1]. 1 = fully optimistic, 0 = fully pessimistic.

    Returns
    -------
    pandas.Series
        For each alternative: alpha * max + (1 - alpha) * min.
    """
    df = _to_dataframe(payoff)
    best = df.max(axis=1)
    worst = df.min(axis=1)
    return alpha * best + (1 - alpha) * worst


def laplace_criterion(payoff: Any) -> pd.Series:
    """
    Laplace criterion (equiprobable states).

    Returns
    -------
    pandas.Series
        Mean payoff for each alternative across all states.
    """
    df = _to_dataframe(payoff)
    return df.mean(axis=1)
