from __future__ import annotations

import narwhals as nw
from narwhals.typing import IntoFrameT

from ..utilities.inputs import list_input
from ..utilities.dataframe import (
    lazy_backend,
    safe_sum_cast,
    NarwhalsType,
)
from .. import logger


def tabulate(
    df: IntoFrameT,
    columns: str | list[str],
    weight: str = "",
    sum: str | None = None,
    by: str | list[str] | None = None,
    include_missing: bool = True,
    sort: bool = True,
    missing_label: str | None = None,
) -> IntoFrameT:
    """
    N-way (weighted) tabulation in long form: a group-by over every
    combination of `by` + `columns` actually present in the data, with
    the row count, the (weighted) count or sum, and each cell's share.

    Parameters
    ----------
    df : IntoFrameT
        Data to tabulate (any narwhals-supported backend).
    columns : str | list[str]
        The cell-defining columns - one row per observed combination of
        their values (within each `by` group).
    weight : str, optional
        Weight column. If set, the count (or `sum`) is weighted - the
        sum of weights (or of weight * `sum`) in each cell. By default ""
        (unweighted).
    sum : str | None, optional
        Aggregate the (weighted) sum of this column in each cell instead
        of a count, so `share` is each cell's share of the total of this
        column. Nulls in it contribute nothing to the sum (but the row
        still counts toward `n`). By default None (count rows).
    by : str | list[str] | None, optional
        Share denominator groups - shares sum to 1 within each
        combination of these columns. They're also part of the group-by
        (listed first in the output), so they don't need repeating in
        `columns`. By default None (shares sum to 1 over the whole table).
    include_missing : bool, optional
        Whether null values of `by`/`columns` form their own cells (kept
        as null, not relabeled, so dtypes are unchanged). If False, rows
        with a null in any of them are dropped before tabulating (and so
        from every share's denominator too). By default True.
    sort : bool, optional
        Sort the output by `by` + `columns` (nulls last). By default True.
    missing_label : str | None, optional
        If set, the `by`/`columns` key columns are cast to String and a
        null cell (include_missing) is labeled with this value instead of
        null - so the cell has a real key that survives the joins in
        replicate-weight SEs and multiple imputation. Every key column is
        cast, whether or not it has a null in this data, so the output
        schema is the same across replicates/implicates (an Int64 group
        1/2 comes out "1"/"2"). A real value equal to the label would be
        merged with the missing cell. StatCalculator.from_function sets
        it to "(missing)" when tabulate is the delegate. By default None
        (nulls stay null and key dtypes are unchanged).

    Returns
    -------
    IntoFrameT
        Eager frame of the caller's own backend with columns:
        `by` + `columns` (original names/dtypes), then
        "n" (raw row count, always unweighted), then the aggregated value -
        named for exactly what it is: "count", "count (weighted)",
        "sum ({sum})", or "sum ({sum}, weighted)" - then "share" (that
        value divided by its total within the `by` group).
    """
    columns = list_input(columns)
    by = list_input(by) if by is not None else []

    if len(columns) == 0:
        message = "tabulate(): columns must name at least one column"
        logger.error(message)
        raise ValueError(message)

    #   by first (it's the outer grouping), then columns, order-preserving
    #       dedupe so a column passed in both isn't grouped on twice.
    group_cols = list(dict.fromkeys(by + columns))

    value_name = _value_column_name(weight=weight, sum=sum)
    output_names = ["n", value_name, "share"]

    nw_type = NarwhalsType(df)
    nw_type_original = nw_type

    #   The group-by aggregations go through polars for any other backend,
    #       then convert back at the end: pyarrow and DuckDB can't take the
    #       weighted sums in their group_by, and pandas is slow at it.
    if nw_type.backend != "polars":
        df = nw_type.to_polars()
        nw_type = NarwhalsType(df)

    df = lazy_backend(nw.from_native(df), nw_type)
    schema_names = df.collect_schema().names()

    needed = group_cols + [c for c in (weight, sum) if c]
    missing_cols = [c for c in needed if c not in schema_names]
    if missing_cols:
        message = f"tabulate(): column(s) not in df: {missing_cols}"
        logger.error(message)
        raise ValueError(message)

    clashes = [c for c in group_cols if c in output_names]
    if clashes:
        message = (
            f"tabulate(): grouping column(s) {clashes} collide with output "
            f"column names {output_names} - rename them first"
        )
        logger.error(message)
        raise ValueError(message)

    df = df.select(list(dict.fromkeys(needed)))

    if not include_missing:
        df = df.filter(*[~nw.col(c).is_null() for c in group_cols])

    #   Avoid Int32 overflow when summing integer weights/values (the same
    #       guard calculate_by applies to its weight).
    sum_cast_cols = [c for c in (weight, sum) if c]
    if sum_cast_cols:
        df = lazy_backend(
            nw.from_native(safe_sum_cast(df=df.to_native(), columns=sum_cast_cols)),
            nw_type,
        )

    if sum is not None:
        value_expr = nw.col(sum)
        if weight != "":
            value_expr = value_expr * nw.col(weight)
        value_expr = value_expr.sum()
    elif weight != "":
        value_expr = nw.col(weight).sum()
    else:
        #   Unweighted count - same as "n" (kept as its own column so the
        #       output schema is identical whether or not weight is set).
        value_expr = nw.len().cast(nw.Int64)

    df_out = df.group_by(group_cols, drop_null_keys=False).agg(
        nw.len().cast(nw.Int64).alias("n"),
        value_expr.alias(value_name),
    )

    if len(by):
        denominator = nw.col(value_name).sum().over(*by)
    else:
        denominator = nw.col(value_name).sum()
    df_out = df_out.with_columns(
        (nw.col(value_name).cast(nw.Float64) / denominator).alias("share")
    )

    if sort:
        df_out = df_out.sort(group_cols, nulls_last=True)

    #   After the sort, so the labeled cells stay where the nulls sorted
    #       (last) rather than sorting as the label's text
    if missing_label is not None and include_missing:
        df_out = df_out.with_columns(
            [
                nw.col(c).cast(nw.String).fill_null(missing_label)
                for c in group_cols
            ]
        )

    df_out = df_out.select(group_cols + output_names).collect().to_native()

    if nw_type_original.backend != "polars":
        converted = nw_type_original.from_polars(df_out)
        if isinstance(converted, nw.LazyFrame) and nw_type_original.backend == "duckdb":
            #   A DuckDB relation stays one (collecting it gives pyarrow)
            converted = converted.to_native()
        elif isinstance(converted, (nw.LazyFrame, nw.DataFrame)):
            converted = converted.lazy().collect().to_native()
        df_out = converted

    return df_out


#   Every output value (n, count/sum, share) of a cell that isn't in the
#       data is 0, not undefined - StatCalculator.from_function reads this
#       so MI fills a cell missing from some implicates with 0 instead of
#       averaging over only the implicates that have it.
tabulate.missing_cells_are_zero = True
#   from_function's default missing_label for tabulate - a null cell needs
#       a real key to line up across replicates and implicates
tabulate.ses_missing_label = "(missing)"


def _value_column_name(weight: str, sum: str | None) -> str:
    if sum is not None:
        return f"sum ({sum}, weighted)" if weight != "" else f"sum ({sum})"
    return "count (weighted)" if weight != "" else "count"
