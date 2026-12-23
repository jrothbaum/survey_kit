"""Building the model matrix a formula needs, shared by the lasso and LightGBM wrappers."""

from __future__ import annotations

import narwhals as nw
from narwhals.typing import IntoFrameT

from ...utilities.dataframe import concat_wrapper
from ...utilities.formula_builder import FormulaBuilder, get_model_frame


def model_matrix_from_formula(
    fb: FormulaBuilder,
    df: IntoFrameT,
    y: str,
    weight: str,
    other_vars_to_keep: list[str] | None = None,
) -> tuple[IntoFrameT, list[str], str]:
    """
    The data for fitting fb's formula, its predictors and its outcome.

    When the formula needs a model matrix (fb.needs_model_matrix()), the data
    becomes that matrix (without a constant), alongside y, the weight and
    other_vars_to_keep from df; the predictors are the matrix's columns, and
    y defaults to the formula's left-hand side. Otherwise df is unchanged and
    the predictors are the formula's right-hand side columns.

    Returns
    -------
    (df, x, y)
    """
    if not fb.needs_model_matrix():
        return df, fb.columns_rhs, y

    fb.remove_constant()
    df_mm = get_model_frame(fb.formula, nw.from_native(df).lazy().collect().to_native())
    x = nw.from_native(df_mm).lazy().collect_schema().names()

    if y == "":
        y = fb.lhs()

    keep = []
    if y != "":
        keep.append(y)
    if weight != "" and weight not in x:
        keep.append(weight)
    if other_vars_to_keep:
        keep.extend(other_vars_to_keep)

    if set(keep).intersection(nw.from_native(df).collect_schema().names()):
        df = concat_wrapper(
            [
                nw.from_native(df).select(keep).lazy().collect().to_native(),
                nw.from_native(df_mm).lazy().collect().to_native(),
            ],
            how="horizontal",
        )
    else:
        df = df_mm

    return df, x, y
