"""
Tabulate-style post-imputation diagnostics for non-numeric (string/
categorical) imputed variables - the categorical counterpart of the
numeric mean/std/quantile table Impute._post_impute_statistics builds.

Storage format (what Impute.df_category_stats/Implicate.df_category_stats
hold - long, one row per Variable x Value x Imputed group):
    Variable  str   - the imputed (or donated) column
    Value     str   - the category, cast to string (null = still missing)
    Imputed   int   - 0 = donors (observed), 1 = imputed recipients
    n         int   - raw row count
    count     num   - row count, or sum of weights when weighted
    share     f64   - count / its total within (Variable, Imputed[, By])
    weighted  bool  - whether count/share are weighted
    [By]      str   - by-group label, only when the Variable has a By

The functions below turn that long form into display tables.
"""

from __future__ import annotations

import narwhals as nw
import polars as pl
from narwhals.typing import IntoFrameT

from ...statistics.tabulate import tabulate

MAX_DISPLAY_CATEGORIES = 25

_MISSING_LABEL = "(missing)"
_OTHER_LABEL = "(other)"


def category_stats_long(
    df_summary: IntoFrameT,
    variables: list[str],
    weight: str = "",
) -> pl.DataFrame:
    """
    Tabulate each of `variables` by the 0/1 "Imputed" flag in df_summary
    (donors vs. imputed - the same frame _post_impute_statistics builds
    for its numeric table) into the long storage format above.
    """
    parts = []
    for vari in variables:
        df_tab = (
            nw.from_native(tabulate(df_summary, vari, by="Imputed", weight=weight))
            .lazy()
            .collect()
            .to_polars()
        )
        value_col = [c for c in df_tab.columns if c not in ("Imputed", vari, "n", "share")]
        parts.append(
            df_tab.select(
                pl.lit(vari).alias("Variable"),
                pl.col(vari).cast(pl.String).alias("Value"),
                pl.col("Imputed").cast(pl.Int64),
                pl.col("n"),
                pl.col(value_col[0]).cast(pl.Float64).alias("count"),
                pl.col("share"),
                pl.lit(weight != "").alias("weighted"),
            )
        )
    return pl.concat(parts, how="vertical")


def pool_category_stats(df_long: pl.DataFrame) -> pl.DataFrame:
    """
    Pool one Impute call's (or one iteration's) long rows to a single
    donors-vs-imputed tabulation per Variable, with shares recomputed:
      - Imputed rows are summed across every by-group and matching pass
        (they partition the recipients).
      - Donor rows are summed across by-groups (partitioned models fit
        each group against its own donors), but counted from ONE pass per
        by-group - HotDeck/StatMatch re-tabulate the same full donor pool
        on every matching pass, so summing passes would multiply it.
    Extra keys (e.g. "Iteration") are kept if present.
    """
    keys = [c for c in ("Iteration",) if c in df_long.columns]
    #   variable_number (the Variable's position in SRMI.variables, set by
    #       Implicate) keeps each Impute call's own pass counter separate
    #       when two Variables tabulate the same column in one iteration.
    by_cols = [c for c in ("By", "variable_number") if c in df_long.columns]
    df = df_long
    if "pass" in df.columns:
        first_pass = pl.col("pass").min().over(keys + ["Variable"] + by_cols)
        df = df.filter((pl.col("Imputed") == 1) | (pl.col("pass") == first_pass))

    group = keys + ["Variable", "Imputed", "Value"]
    return (
        df.group_by(group)
        .agg(
            pl.col("n").sum(),
            pl.col("count").sum(),
            pl.col("weighted").any(),
        )
        .with_columns(
            (
                pl.col("count")
                / pl.col("count").sum().over(keys + ["Variable", "Imputed"])
            ).alias("share")
        )
        .sort(group, nulls_last=True)
    )


def _display_value(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(pl.col("Value").fill_null(_MISSING_LABEL))


def _fold_to_top(
    df_wide: pl.DataFrame, rank_col: str, max_categories: int
) -> pl.DataFrame:
    """Keep the max_categories rows highest on rank_col; sum the rest into (other)."""
    if df_wide.height <= max_categories:
        return df_wide
    df_sorted = df_wide.sort(rank_col, descending=True, nulls_last=True)
    df_top = df_sorted.head(max_categories)
    df_rest = df_sorted.tail(df_wide.height - max_categories)
    numeric_cols = [c for c in df_wide.columns if c != "Value"]
    df_other = df_rest.select(
        pl.lit(_OTHER_LABEL).alias("Value"),
        *[pl.col(c).sum() for c in numeric_cols],
    )
    return pl.concat([df_top, df_other], how="vertical_relaxed")


def category_stats_wide(
    df_long: pl.DataFrame, max_categories: int = MAX_DISPLAY_CATEGORIES
) -> pl.DataFrame:
    """
    One variable's (one by-group's) long rows -> the donors vs. imputed
    display table: Value | n (donors) | % (donors) | n (imputed) |
    % (imputed) | diff (pp). Percent columns say "(weighted)" when they
    are. Categories beyond max_categories (ranked by donor n) are summed
    into an "(other)" row.
    """
    weighted = bool(df_long["weighted"].any())
    pct = "% (weighted)" if weighted else "%"

    def _side(imputed: int, label: str) -> pl.DataFrame:
        return _display_value(df_long.filter(pl.col("Imputed") == imputed)).select(
            "Value",
            pl.col("n").alias(f"n ({label})"),
            (pl.col("share") * 100).alias(f"{pct} ({label})"),
        )

    df_wide = (
        _side(0, "donors")
        .join(_side(1, "imputed"), on="Value", how="full", coalesce=True, maintain_order="left_right")
        .with_columns(pl.exclude("Value").fill_null(0))
    )
    df_wide = _fold_to_top(df_wide, "n (donors)", max_categories)
    pct_cols = [f"{pct} (donors)", f"{pct} (imputed)"]
    df_wide = df_wide.with_columns(
        (pl.col(pct_cols[1]) - pl.col(pct_cols[0])).alias("diff (pp)")
    ).with_columns(pl.col(pct_cols + ["diff (pp)"]).round(2))

    df_total = df_wide.select(
        pl.lit("Total").alias("Value"),
        pl.col("n (donors)").sum(),
        pl.col(f"{pct} (donors)").sum().round(2),
        pl.col("n (imputed)").sum(),
        pl.col(f"{pct} (imputed)").sum().round(2),
        pl.lit(None, dtype=pl.Float64).alias("diff (pp)"),
    )
    return pl.concat([df_wide, df_total], how="vertical_relaxed")


def category_shares_by_iteration(
    df_long_all: pl.DataFrame,
    variable: str,
    max_categories: int = MAX_DISPLAY_CATEGORIES,
) -> pl.DataFrame | None:
    """
    The categorical trace: for one variable, the % of IMPUTED rows in each
    category, one column per iteration ("it 1", "it 2", ...). Rows are
    pooled across by-groups/matching passes (see pool_category_stats) so
    there's one trace per variable. df_long_all needs an "Iteration"
    column. None if the variable never had any imputed rows.
    """
    df_pooled = _display_value(
        pool_category_stats(
            df_long_all.filter(pl.col("Variable") == variable)
        ).filter(pl.col("Imputed") == 1)
    ).with_columns((pl.col("share") * 100).alias("pct"))
    if df_pooled.height == 0:
        return None
    weighted = bool(df_pooled["weighted"].any())
    iterations = sorted(df_pooled["Iteration"].unique().to_list())
    df_wide = (
        df_pooled.with_columns(pl.format("it {}", pl.col("Iteration")).alias("it"))
        .pivot(on="it", index="Value", values="pct")
        .select(["Value"] + [f"it {i}" for i in iterations])
        .with_columns(pl.exclude("Value").fill_null(0))
    )
    df_wide = _fold_to_top(df_wide, f"it {iterations[-1]}", max_categories)
    df_wide = df_wide.with_columns(pl.exclude("Value").round(2))
    label = "% of imputed, weighted" if weighted else "% of imputed"
    return df_wide.rename({"Value": f"{variable} ({label})"})
