from typing import Any

import pandas as pd


def _to_dataframe(data: Any) -> pd.DataFrame:
    """
    Internal helper: convert input to pandas.DataFrame.
    """
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return pd.DataFrame(data)


def regret_matrix(payoff: Any) -> pd.DataFrame:
    """
    Build regret (risk) matrix for a given payoff matrix.

    Parameters
    ----------
    payoff : pandas.DataFrame or array-like
        Payoff matrix where rows are alternatives and columns are states.

    Returns
    -------
    pandas.DataFrame
        Regret matrix of the same shape: max payoff in each state minus actual payoff.
    """
    df = _to_dataframe(payoff)
    best_per_state = df.max(axis=0)          
    regrets = best_per_state - df           
    return regrets


def savage_criterion(payoff: Any) -> pd.Series:
    """
    Savage (minimax regret) criterion.

    Computes the regret matrix and, for each alternative,
    takes the maximum regret across all states.

    Returns
    -------
    pandas.Series
        For each alternative: its maximum regret.
    """
    reg = regret_matrix(payoff)
    return reg.max(axis=1)
