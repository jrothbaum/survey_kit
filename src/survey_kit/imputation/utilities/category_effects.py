"""
Categories as predictors in TwoSampleRegression, which saves its model as text
and uses it for another file.

Each category's coefficient is its difference from the average category, so it
doesn't matter how they're sorted, or which would have been left out.
"""

from __future__ import annotations

import numpy as np
import polars as pl

#   No answer is a category too
MISSING = "(missing)"


def as_text(column: pl.Series) -> pl.Series:
    """The same text for the same category in any file: 3 and 3.0 are both "3"."""
    if column.dtype.is_numeric():
        number = column.cast(pl.Float64)
        known = number.drop_nulls()
        column = number.cast(pl.Int64) if (known == known.floor()).all() else number
    return column.cast(pl.String).fill_null(MISSING)


def find_categories(column: pl.Series, min_n: int) -> tuple[list[str], bool]:
    """The donors' categories, and whether any were left out for having fewer than min_n people."""
    counts = as_text(column).alias("category").value_counts(name="n")
    kept = counts.filter(pl.col("n") >= min_n)
    return sorted(kept["category"].to_list()), kept.height < counts.height


def indicators(column: pl.Series, categories: list[str]) -> np.ndarray:
    """A 0/1 column for each category. Anyone in none of them is 0 in all, which is the average category."""
    text = as_text(column)
    return np.column_stack([np.empty((len(text), 0)), *((text == c).to_numpy().astype(float) for c in categories)])


def from_average(columns: np.ndarray) -> np.ndarray:
    """indicators() for a model without a penalty: one less, where the last category is -1 in every column."""
    return columns[:, :-1] - columns[:, -1:]


def with_last(coefficients: np.ndarray) -> np.ndarray:
    """Every category's coefficient, from those of from_average(). They add up to 0."""
    return np.append(coefficients, -np.sum(coefficients))


def coefficient_name(predictor: str, category: str) -> str:
    return f"{predictor} = {category}"
