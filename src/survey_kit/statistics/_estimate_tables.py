"""
Display helpers shared by StatCalculator and MultipleImputation: rounding a
table of estimates, and laying out table_of_estimates' long table.
"""

from __future__ import annotations

from copy import deepcopy

import polars as pl
from narwhals.typing import IntoFrameT

from ..utilities.rounding import drb_round_table
from .rounding import Rounding


def round_table(
    df: IntoFrameT | None, rounding: Rounding, display_only: bool = False
) -> IntoFrameT | None:
    """Apply rounding's rules to df (None passes through)."""
    if df is None:
        return None
    return drb_round_table(
        df=df,
        columns=rounding.cols_round,
        columns_n=rounding.cols_n,
        columns_exclude=rounding.cols_exclude,
        round_all=rounding.round_all,
        digits=rounding.round_digits,
        display_only=display_only,
    )


def display_rounding(rounding: Rounding | None, round_output: bool | int) -> Rounding:
    """A copy of rounding (or the default rules) set to round_output's digits."""
    rounding = Rounding() if rounding is None else deepcopy(rounding)
    rounding.set_round_digits(round_output)
    return rounding


def estimates_and_ses_for_display(
    df_estimates: IntoFrameT | None,
    df_ses: IntoFrameT | None,
    rounding: Rounding | None,
    round_output: bool | int | None,
) -> tuple[IntoFrameT | None, IntoFrameT | None]:
    """The estimates and SEs, rounded for display when round_output is set."""
    if not round_output:
        return df_estimates, df_ses
    rounding = display_rounding(rounding, round_output)
    return (
        round_table(df_estimates, rounding=rounding, display_only=True),
        round_table(df_ses, rounding=rounding, display_only=True),
    )


def layout_table_of_estimates(
    df_display: pl.DataFrame | pl.LazyFrame,
    sort_vars: list[str],
    estimate_type_variable_name: str,
    variable_prefix: str,
    col_sort: str,
    col_row_index: str,
    round_output: bool | int | None,
    rounding: Rounding | None,
) -> pl.DataFrame | pl.LazyFrame:
    """
    The stacked estimate tables (each with col_sort giving its place in the
    order, and the first with col_row_index numbering its rows) as one table:
    each estimand's rows together in that order, the key columns shown only
    on its first row, optionally rounded for display and prefixed.
    """
    df_display = df_display.sort(sort_vars + [col_sort]).with_columns(
        pl.col(col_row_index).forward_fill()
    )
    df_display = df_display.sort([col_row_index] + [col_sort]).drop(col_row_index)

    #   Clear extraneous information
    with_clear = [
        pl.when(pl.col(col_sort) != 0)
        .then(pl.lit(""))
        .otherwise(pl.col(coli).cast(pl.String))
        .alias(coli)
        for coli in sort_vars
    ]

    select_order = sort_vars + [estimate_type_variable_name]
    remaining = []
    rename = {}
    for coli in df_display.collect_schema().names():
        if coli not in select_order and coli != col_sort:
            if variable_prefix != "":
                rename[coli] = f"{variable_prefix}{coli}"
            remaining.append(coli)

    df_display = df_display.with_columns(with_clear).select(select_order + remaining)

    if round_output:
        rounding = display_rounding(rounding, round_output)
        if (
            len(rounding.cols_n) == 0
            and len(rounding.cols_round) == 0
            and not rounding.round_all
        ):
            #   Nothing set to round, round all
            rounding.cols_round = remaining
        df_display = round_table(df_display, rounding=rounding, display_only=True)

    if len(rename):
        df_display = df_display.rename(rename)
    return df_display
