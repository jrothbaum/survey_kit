"""
Imputing a category in steps (add_category(steps=...)): each step is an
expression that says which part of the categories one is in, such as
pl.col("education") >= 39.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ...utilities.dataframe import apply_expr


def step_codes(categories: pl.Series, steps: list) -> list[np.ndarray]:
    """For each step, a number for each of the categories: the same one if the step has them together."""
    name = categories.name
    df = categories.to_frame()
    out = []
    for i, step in enumerate(steps, 1):
        try:
            answer = apply_expr(df, "select", step.alias("___step___"))["___step___"]
        except Exception as error:
            raise ValueError(
                f"{name}: step {i} can't be worked out from the category alone. steps= can only use {name} "
                f"({type(error).__name__}: {error})"
            ) from error
        if answer.len() != df.height or answer.null_count():
            raise ValueError(f"{name}: step {i} has to have a value for every category, one by one")
        out.append(answer.rank("dense").to_numpy().astype(np.int64) - 1)
    return out


def split(cells: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """The categories' cells (0, 1, ...) once each one is split by a step's codes."""
    return np.unique(np.stack([cells, codes], axis=1), axis=0, return_inverse=True)[1].ravel()
