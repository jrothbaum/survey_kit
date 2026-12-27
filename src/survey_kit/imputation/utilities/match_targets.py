"""
pmm's match_on (Parameters.pmm): the transformations of y whose predicted
means donors and recipients are matched on - y as is, its log, whether
it's over a cutoff, ...

Nothing here depends on the model. A model that supports match_on fits one
mean per entry on with_target()'s data, puts the predictions in
prediction_columns(), and _find_nearest_neighbor matches on all of them.
The donor's own y is what's donated, so an entry never has to be inverted.
"""

from __future__ import annotations

from typing import List, Union

import narwhals as nw
import numpy as np
import polars as pl
from narwhals.typing import IntoFrameT
from survey_kit_formula import model_matrix

from ...utilities.dataframe import NarwhalsType

#   (not str | nw.Expr: this one runs, and Python 3.9 doesn't have it)
MatchOn = List[Union[str, nw.Expr, pl.Expr, None]]

PREDICTION = "___prediction"


def check_match_on(match_on) -> MatchOn | None:
    """match_on as a list, or None if it's just y as is (the usual pmm)."""
    if match_on is None:
        return None
    if isinstance(match_on, (str, nw.Expr, pl.Expr)):
        match_on = [match_on]
    match_on = list(match_on)
    wrong = [x for x in match_on if x is not None and not isinstance(x, (str, nw.Expr, pl.Expr))]
    if wrong or not match_on:
        raise ValueError(
            "pmm: match_on is a list of formula strings, narwhals or polars expressions, or None for "
            f'the variable as is - e.g. [None, "log1p(y)"] or [None, pl.col("y").log1p()] '
            f"- got {wrong or 'an empty list'}"
        )
    return None if len(match_on) == 1 and match_on[0] is None else match_on


def prediction_columns(match_on: MatchOn) -> list[str]:
    """The prediction columns to match on, one per entry."""
    return [PREDICTION] + [f"{PREDICTION}_{i}" for i in range(2, len(match_on) + 1)]


def with_target(
    df: IntoFrameT, y: str, match_on: MatchOn, entry: int, check_values: bool = True
) -> IntoFrameT:
    """
    df with y replaced by match_on[entry], as a float (True/False is 0/1, so
    its predicted mean is a probability). Raises ValueError if that's
    missing or infinite for a donor, isn't one column, or uses other columns
    (check_values=False: only for the last two).
    """
    target = match_on[entry]
    if target is None:
        return df

    nw_type = NarwhalsType(df)
    df_pl = nw_type.to_polars().lazy().collect()
    #   Entries call it "y" (settings shared by several variables have to)
    #       or by its own name. It's the only column here, so an entry
    #       copied from another variable is an error.
    df_y = df_pl.select(pl.col(y).alias(name) for name in dict.fromkeys(["y", y]))
    try:
        if isinstance(target, str):
            values = np.asarray(model_matrix(f"~0+{target}", df_y))
            values = pl.DataFrame(values.reshape(len(values), -1).astype(float))
        elif isinstance(target, nw.Expr):
            values = nw.from_native(df_y).select(target).to_native()
        else:
            values = df_y.select(target)
    except Exception as e:
        raise ValueError(
            f"pmm for {y}: match_on[{entry}] ({target}) can't be calculated from {y} alone (call it y): {e}"
        ) from e
    if values.shape != (len(df_y), 1):
        raise ValueError(f"pmm for {y}: match_on[{entry}] ({target}) isn't one column with a value per row")
    values = values.to_series().alias(y)
    values = values.cast(pl.Float64)

    bad = ~values.is_finite().fill_null(False)
    if check_values and bad.any():
        donors = df_pl[y].filter(bad)
        raise ValueError(
            f"pmm for {y}: match_on[{entry}] is missing or infinite for {len(donors):,} donor(s), "
            f"with {y} from {donors.min()} to {donors.max()} (e.g. the log of 0 or of a negative number)"
        )
    return nw_type.from_polars(df_pl.with_columns(values))
