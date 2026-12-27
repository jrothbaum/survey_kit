"""
Wide -> long reshape behind StatCalculator.to_long() and
MultipleImputation.to_long().

survey_kit stores estimates wide - key columns (Variable, by-groups) plus
one column per statistic, with SEs/df/missing information in parallel
frames of the same shape. The long form has one row per estimand:

    keys (str) + Statistic + estimate, se[, df, fmi]

so results from different analyses, methods or replications stack with
pl.concat(how="diagonal") and join to other estimates by key.
"""

from __future__ import annotations

import narwhals as nw
import polars as pl
from narwhals.typing import IntoFrameT

STATISTIC = "Statistic"


def _to_polars(df: IntoFrameT | None) -> pl.DataFrame | None:
    if df is None:
        return None
    return nw.from_native(df).lazy().collect().to_polars()


def estimates_long(
    keys: list[str],
    values: dict[str, IntoFrameT | None],
) -> pl.DataFrame:
    """
    Unpivot parallel wide frames into one long frame.

    Parameters
    ----------
    keys : list[str]
        Columns identifying an estimate. Cast to string so results with
        different by-group dtypes stack.
    values : dict[str, IntoFrameT | None]
        Output column name -> wide frame (same keys and statistic columns
        as the first one, which must be the point estimates). A None
        frame becomes an all-null column.

    Returns
    -------
    pl.DataFrame
        keys + Statistic + one column per entry of values. Cells with a
        null estimate (statistics not calculated for that row, e.g. a
        "|not0" statistic on a column it wasn't requested for) are
        dropped - they aren't estimands.
    """
    value_names = list(values)
    out = None
    for value_name, dfi in values.items():
        dfi = _to_polars(dfi)
        if dfi is None:
            continue
        stat_columns = [c for c in dfi.columns if c not in keys]
        long_i = (
            dfi.with_columns(pl.col(keys).cast(pl.String))
            .unpivot(
                on=stat_columns,
                index=keys,
                variable_name=STATISTIC,
                value_name=value_name,
            )
            .with_columns(pl.col(value_name).cast(pl.Float64))
        )
        if out is None:
            out = long_i
        else:
            out = out.join(long_i, on=keys + [STATISTIC], how="left", nulls_equal=True, maintain_order="left")

    for value_name in value_names:
        if value_name not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(value_name))

    return out.select(keys + [STATISTIC] + value_names).filter(
        pl.col(value_names[0]).is_not_null()
    )
