# Спеціальні мови програмування — Розрахункова робота

## Тема: PyDecisionUtils — Python пакет для підтримки прийняття рішень в умовах невизначеності  
## Студент: Арсеній Беднарчук, Маркевич Остап.

## Overview

`PyDecisionUtils` is a lightweight educational Python package for decision making under uncertainty.  
It works with payoff matrices (alternatives × states of nature) and applies several classical
decision criteria from decision theory.

The package is intended for use in courses on decision theory, operations research and systems
analysis, as well as for small analytical experiments.

## Features

- Accept payoff matrices as:
  - `pandas.DataFrame`
  - `numpy.ndarray`
  - other 2D array-like objects
- Input validation:
  - non-empty matrix
  - correct 2D shape
  - numeric values only
  - no NaN or infinite values
- Automatic labeling of alternatives and states (e.g. A1, A2, …; s1, s2, …)
- Classical decision criteria:
  - **Wald (maximin)**
  - **Maximax (optimistic)**
  - **Hurwicz** (pessimism–optimism index)
  - **Laplace** (equiprobable states)
  - **Savage** (minimax regret, based on regret matrix)
- Unified result container (`CriterionResult`) with:
  - scores for each alternative
  - list of optimal alternatives
  - optional extra data (e.g. regret matrix)
- Simple visualization helper:
  - heatmap for regret matrix using `matplotlib` and `seaborn`

## Installation

The package is designed as a local educational project.

```bash
git clone <your-repo-url>.git
cd PyDecisionUtils
python -m venv venv
venv\Scripts\activate \
pip install -r requirements.txt

