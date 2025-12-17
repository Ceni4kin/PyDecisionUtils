from __future__ import annotations

from typing import Any, Optional

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def _to_dataframe(data: Any) -> pd.DataFrame:
    """
    Internal helper: convert input matrix to a pandas.DataFrame.
    """
    if isinstance(data, pd.DataFrame):
        return data.copy()
    return pd.DataFrame(data)


def plot_regret_heatmap(
    regret_matrix: Any,
    title: str = "Regret matrix (minimax regret)",
    cmap: str = "Reds",
    annot: bool = True,
    fmt: str = ".0f",
    ax: Optional[plt.Axes] = None,
) -> plt.Axes:
    """
    Plot a heatmap for a regret (risk) matrix.

    Parameters
    ----------
    regret_matrix : pandas.DataFrame or array-like
        Regret matrix where rows are alternatives and columns are states of nature.
    title : str, optional
        Title of the plot.
    cmap : str, optional
        Matplotlib/Seaborn colormap name.
    annot : bool, optional
        If True, write the data value in each cell.
    fmt : str, optional
        String formatting code for annotations.
    ax : matplotlib.axes.Axes, optional
        Axis to draw the heatmap on. If None, a new figure and axis are created.

    Returns
    -------
    matplotlib.axes.Axes
        Axis with the plotted heatmap.
    """
    df = _to_dataframe(regret_matrix)

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))

    sns.heatmap(
        df,
        ax=ax,
        cmap=cmap,
        annot=annot,
        fmt=fmt,
        cbar=True,
    )
    ax.set_title(title)
    ax.set_xlabel("States of nature")
    ax.set_ylabel("Alternatives")

    plt.tight_layout()
    return ax
