"""
Imputing a category in steps (add_category(steps=...)): each step is an
expression that says which part of the categories one is in, such as
pl.col("education") >= 39.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np
import polars as pl
from narwhals.typing import IntoFrameT

from ...utilities.dataframe import NarwhalsType, apply_expr
from .group_sets import group_sets

if TYPE_CHECKING:
    from ..variable import Variable

ASKED, CELL = "___in_step___", "___cell___"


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


@dataclass
class StepModel:
    """
    A LightGBM model of an ordered category in steps: a Variable of its own,
    for its own column. Which category someone is in now says whether they're
    asked, and what the donors' answers are.
    """

    label: str
    variable: Variable
    #   For each of the categories: its answer, whether it's asked, and the lowest one that it's with so far
    categories: pl.Series
    target: np.ndarray
    asked: np.ndarray
    lowest: np.ndarray

    def add_to(self, df: IntoFrameT) -> IntoFrameT:
        """df with its columns."""
        nw_type = NarwhalsType(df)
        asked = pl.lit(True) if self.asked.all() else self._of_category(self.asked).fill_null(False)
        return nw_type.from_polars(
            nw_type.to_polars().lazy().collect().with_columns(
                self._of_category(self.target).alias(self.variable.impute_var),
                self._of_category(self.lowest).alias(CELL),
                asked.alias(ASKED),
            )
        )

    def remove_from(self, df: IntoFrameT) -> IntoFrameT:
        return nw.from_native(df).drop([self.variable.impute_var, CELL, ASKED]).to_native()

    def _of_category(self, new: np.ndarray) -> pl.Expr:
        current, old = pl.col(self.categories.name), self.categories
        if not old.dtype.is_numeric():
            current, old = current.cast(pl.String), old.cast(pl.String)
        return current.replace_strict(old, pl.Series(new), default=None)


def step_models(whole: Variable, donors: pl.Series) -> list[StepModel]:
    """
    The models of an ordered category in steps (add_category(steps=)), in the
    order they're used. Each step is a yes/no for the people it can still make a
    difference for, imputed like any other, and brings the donor's category,
    which says who's in the next one. With split_within, a last model for the
    category itself, with donors who had the same answers to all of the steps.
    """
    name = whole.impute_var
    order = {category: float(i) for i, category in enumerate(whole.parameters["categories"])}
    categories = donors.unique()
    is_text = not categories.dtype.is_numeric()
    ranks = (categories.cast(pl.String) if is_text else categories).replace_strict(order, return_dtype=pl.Float64)
    categories = categories.gather(ranks.arg_sort()).alias(name)
    #   Numbers are predicted as they are, and text by its place in the order
    values = (ranks.sort() if is_text else categories.cast(pl.Float64)).to_numpy()

    from ..variable import yes_no_parameters

    def _model(label: str, target: np.ndarray, asked: np.ndarray) -> StepModel:
        variable = deepcopy(whole)
        variable.impute_var = f"___{name}_{label}___"
        variable.step_of = (name, label)
        parameters = {k: v for k, v in whole.parameters.items() if k not in ("steps", "split_within", "categories")}
        donate_by = list(parameters.get("donate_by") or [])
        #   (each cell by its lowest category)
        lowest = np.array([values[cells == c].min() for c in cells])
        if len(np.unique(lowest[asked])) > 1:
            donate_by.append(CELL)
            variable.model = [*variable.model, CELL] if isinstance(variable.model, list) else f"{variable.model}+{CELL}"
        base = variable.sample.Where
        variable.sample = variable.sample._with(Where=nw.col(ASKED) if base is None else base & nw.col(ASKED))
        variable.group_refresh = [name, *whole.group_refresh]
        variable.parameters = {
            **parameters,
            "parameters": dict(parameters.get("parameters") or {}),
            "donate_list": [name, *(parameters.get("donate_list") or [])],
            "donate_by": donate_by,
        }
        if target.dtype == bool:
            variable.parameters = yes_no_parameters(variable.modeltype, variable.parameters)
            if group_sets(parameters.get("group_levels")) and variable.needs_polyagamma():
                #   (as for auto_group_categoricals: the predictions are only to find similar people)
                variable.parameters["parameters"]["objective"] = "regression"
        return StepModel(label, variable, categories, target, asked, lowest)

    models = []
    cells = np.zeros(len(categories), dtype=np.int64)
    for i, codes in enumerate(step_codes(categories, whole.parameters["steps"]), 1):
        after = split(cells, codes)
        asked = np.array([len(np.unique(after[cells == c])) > 1 for c in cells])
        if asked.any():
            models.append(_model(f"step_{i}", codes == 1, asked))
        cells = after
    asked = np.array([(cells == c).sum() > 1 for c in cells])
    if not cells.any():
        #   (none of the steps separated the donors' categories)
        asked[:] = True
    elif not whole.parameters.get("split_within"):
        asked[:] = False
    if asked.any():
        models.append(_model("within", values, asked))
    return models
