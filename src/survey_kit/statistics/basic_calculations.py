from __future__ import annotations


import narwhals as nw
import polars as pl
import narwhals.selectors as cs
from narwhals.typing import IntoFrameT

from ..utilities.inputs import list_input

from ..utilities.dataframe import (
    lazy_backend,
    _columns_original_order,
    safe_sum_cast,
    join_wrapper,
    concat_wrapper,
    fill_missing,
    column_names,
    NarwhalsType,
)

from ..utilities.compress import compress_df
from .. import logger


def calculate_by(
    df: IntoFrameT,
    column_stats: dict[str, list[str]],
    by: dict[str, list[str] | str] | list[list[str] | str] | None = None,
    weight: str = "",
    no_suffix: bool = False,
    quantile_interpolated: bool = False,
    quantile_interpolated_interval: int | float = 2_500,
    always_return_as_collection: bool = False,
    allow_slow_pandas: bool = False,
) -> dict[str, IntoFrameT] | list[IntoFrameT] | IntoFrameT:
    if by is None:
        by = []

    nw_type = NarwhalsType(df)
    nw_type_original = nw_type

    #   Convert pandas->polars, run calculations, -> pandas
    #       because the group-by aggregations are problematic for pandas
    if nw_type.backend == "pandas" and not allow_slow_pandas:
        #   logger.info("pandas->polars for calculation")
        df = nw_type.to_polars()
        nw_type = NarwhalsType(df)

    df = lazy_backend(nw.from_native(df), nw_type)

    columns_to_keep = []
    for coli in column_stats.keys():
        (coli, _, coli_original) = _check_special_modifiers(coli)
        # print(f"{coli}->{coli_original}")

        columns_to_keep.append(coli_original)

    if weight != "":
        columns_to_keep.append(weight)

    if by is None:
        by = dict(all=[])

    if type(by) is list:
        if all(type(itemi) is str for itemi in by):
            by = [by]

        by_for_loop = {i: byi for i, byi in enumerate(by)}

    else:
        by_for_loop = by

    for namei, byi in by_for_loop.items():
        if type(byi) is list:
            columns_to_keep.extend(byi)
        else:
            columns_to_keep.append(byi)

    #   De-dedup and set in original order from df - order-preserving
    #   dedupe (not list(set(...)), which would reorder based on
    #   Python's per-process string hash randomization).
    columns_to_keep = _columns_original_order(
        list(dict.fromkeys(columns_to_keep)), df.collect_schema().names()
    )

    #   Summary stats on booleans don't really work in polars or R
    df = df.select(columns_to_keep).with_columns(cs.boolean().cast(nw.Int8))

    df_out = {}
    if weight != "":
        df = lazy_backend(
            nw.from_native(safe_sum_cast(df=df.to_native(), columns=weight)), nw_type
        )
        weight_for_batched = weight
    else:
        #   _batched_gini/_batched_quantiles need an actual weight column to
        #   reference (they normalize by its own/group sum, so a constant
        #   works identically to _gini/_quantiles_actual's unweighted
        #   handling - see calculate_by's gini/quantile block below).
        weight_for_batched = "___unweighted_batched___"
        df = df.with_columns(nw.lit(1.0).alias(weight_for_batched))

    #   Construct the list of stats
    stats = []
    names_already = []

    share_stats = []

    for coli, stats_to_calculate in column_stats.items():
        stats_to_calculate = list_input(stats_to_calculate)
        for stati in stats_to_calculate:
            col_stat_info = _summary_by_column_stat(
                column=coli, statistic=stati, weight=weight
            )

            if col_stat_info.modifier == "share":
                share_stats.append(col_stat_info)

            if col_stat_info.need_sum_cast:
                df = lazy_backend(
                    nw.from_native(
                        safe_sum_cast(
                            df=df.to_native(), columns=col_stat_info.column_name
                        )
                    ),
                    nw_type,
                )

            if col_stat_info.stat_expr is not None:
                if col_stat_info.output_name not in names_already:
                    stats.append(col_stat_info.stat_expr)
                    names_already.append(col_stat_info.output_name)

    if len(share_stats):
        df_shares = df.select([stati.stat_expr for stati in share_stats]).collect()
        columns_share = df_shares.columns

        d_shares = {}
        row0 = df_shares.row(0)
        for j, colj in enumerate(columns_share):
            d_shares[colj] = row0[j]
        # print(d_shares)
        # d_shares = df_shares.to_polars().to_dicts()[0]
        # print(d_shares)

    df_out = {}
    for bynamei, byi in by_for_loop.items():
        if len(byi):
            df_byi = df.group_by(byi).agg(stats).sort(byi)
        else:
            df_byi = df.select(stats)

        if len(share_stats):
            with_share = []

            for col_stat_infoi in share_stats:
                namei = col_stat_infoi.output_name
                with_share.append(
                    (nw.col(namei) / nw.lit(d_shares[namei])).alias(namei)
                )

            df_byi = df_byi.with_columns(with_share)

        df_join = []

        #   gini and quantile stats each need a per-value sort/cumulative
        #   pass - _batched_gini/_batched_quantiles(_interpolated) do that
        #   computation across every requested column in a single
        #   pass/collect, rather than one .collect() per column/modifier
        #   combination - reused here as a "batch of one" weight to get
        #   the same speedup for the plain point-estimate path.
        (_, quantile_stats, gini_stats, _has_unbatchable) = (
            _split_batchable_column_stats(column_stats)
        )

        if len(quantile_stats):
            if quantile_interpolated:
                batched_q = _batched_quantiles_interpolated(
                    df,
                    column_stats=quantile_stats,
                    by_cols=byi,
                    weight_list=[weight_for_batched],
                    batch_size=1,
                    interpolated_interval=quantile_interpolated_interval,
                )
            else:
                batched_q = _batched_quantiles(
                    df,
                    column_stats=quantile_stats,
                    by_cols=byi,
                    weight_list=[weight_for_batched],
                    batch_size=1,
                )
            if len(batched_q):
                df_join.append(lazy_backend(nw.from_native(batched_q[0]), nw_type))

        if len(gini_stats):
            batched_gini = _batched_gini(
                df,
                column_stats=gini_stats,
                by_cols=byi,
                weight_list=[weight_for_batched],
                batch_size=1,
            )
            if len(batched_gini):
                df_join.append(lazy_backend(nw.from_native(batched_gini[0]), nw_type))

        if len(df_join):
            if len(byi):
                #   nulls_equal: a null by-group key is a group of its own
                for df_joini in df_join:
                    df_byi = join_wrapper(
                        df_byi, df_joini, on=byi, how="full", nulls_equal=True
                    ).sort(byi)

            else:
                #   No by, just one row
                df_byi = lazy_backend(
                    concat_wrapper(
                        [df_byi.collect()] + [dfi.collect() for dfi in df_join],
                        how="horizontal",
                    ),
                    nw_type,
                )

        df_out[bynamei] = compress_df(
            lazy_backend(nw.from_native(fill_missing(df_byi, value=None)), nw_type)
            .collect()
            .to_native(),
            no_boolean=True,
        )

        if nw_type_original.backend == "pandas" and not allow_slow_pandas:
            # logger.info("  return from polars->pandas")
            df_out[bynamei] = nw_type_original.from_polars(df_out[bynamei])

    if no_suffix:
        #   A column with one statistic gets its own name back. By exact name,
        #       not a "{column}_*" pattern: "age_*" also matches age_sq's, and
        #       the parentheses in "C(sex)1" are special in a pattern
        renames = {}
        for coli, stats_to_calculate in column_stats.items():
            stats_to_calculate = list_input(stats_to_calculate)
            if len(stats_to_calculate) == 1:
                output_name = _summary_by_column_stat(
                    column=coli, statistic=stats_to_calculate[0], weight=weight
                ).output_name
                if output_name.startswith(f"{coli}_"):
                    renames[output_name] = coli

        for bynamei, df_byi in df_out.items():
            names = column_names(df_byi)
            df_out[bynamei] = (
                nw.from_native(df_byi)
                .rename({old: new for old, new in renames.items() if old in names})
                .to_native()
            )
    if len(df_out) == 1 and not always_return_as_collection:
        return next(iter(df_out.values()))
    else:
        if type(by) is list:
            return list(df_out.values())
        else:
            return df_out


def _check_special_modifiers(column: str) -> tuple[str, str]:
    #   Special modifiers - pipe separated
    special_modifiers = ["missing", "notmissing", "not0", "is0", "share"]
    modifier = ""
    for modi in special_modifiers:
        if column.endswith(f"|{modi}"):
            column = column[0 : (len(column) - len(f"|{modi}"))]
            modifier = modi

    #   Aliases
    column_original = column
    if column == "n":
        column = "rawcount"
    elif column == "weight":
        column = "count"

    return (column, modifier, column_original)


class _ColumnStatInformation:
    def __init__(
        self,
        stat_expr: nw.Expr,
        need_sum_cast: bool,
        column_name: str,
        modifier: str,
        output_name: str,
    ):
        self.stat_expr = stat_expr
        self.need_sum_cast = need_sum_cast
        self.column_name = column_name
        self.modifier = modifier
        self.output_name = output_name


def _summary_by_column_stat(
    column: str = "", statistic: str = "", weight: str = "", lib=nw
) -> _ColumnStatInformation:
    """
    One stat's expression for one column (and weight). lib is the
    expression namespace, narwhals by default; the batched replicate
    builders pass polars to build native polars expressions from the same
    definitions (each builder below uses only names the two share).
    """
    #   Aliases
    if statistic == "median":
        statistic = "q50"
    elif statistic == "n":
        statistic = "rawcount"
    elif statistic == "weight":
        statistic = "count"

    (column, modifier, column_original) = _check_special_modifiers(column)

    if (
        statistic.startswith("count_")
        or statistic.startswith("rawcount_")
        or statistic.startswith("share_")
    ):
        [statistic, modifier] = statistic.split("_")

    suffix = stat_suffix(statistic=statistic, modifier=modifier)

    c_filter = _summary_by_modifier_filter(column_original, modifier, weight, lib=lib)

    arguments = {
        "column": column_original,
        "c_filter": c_filter,
        "weight": weight,
        "suffix": suffix,
        "lib": lib,
    }

    statout = None
    b_safe_sum_cast = False
    if statistic == "mean":
        b_safe_sum_cast = True
        statout = _mean(**arguments)
    elif statistic == "sum":
        b_safe_sum_cast = True
        statout = _sum(**arguments)
    elif statistic == "count":
        b_safe_sum_cast = (weight != "") or (c_filter is not None)
        statout = _count(**arguments)
    elif statistic == "rawcount":
        statout = _rawcount(**arguments)
    elif statistic == "share":
        statout = _share(**arguments)
    elif statistic == "rawshare":
        statout = _rawshare(**arguments)
    elif statistic == "var":
        statout = _var(**arguments)
    elif statistic == "std":
        statout = _std(**arguments)
    elif statistic == "max":
        statout = _max(**arguments)
    elif statistic == "min":
        statout = _min(**arguments)
    elif statistic == "first":
        statout = lib.col(column).first()

    #   For anything else, do nothing

    #   Rename
    output_name = f"{column}_{suffix}"
    if statout is not None:
        statout = statout.alias(f"{column}_{suffix}")

    return _ColumnStatInformation(
        stat_expr=statout,
        need_sum_cast=b_safe_sum_cast,
        column_name=column_original,
        modifier=modifier,
        output_name=output_name,
    )


def quantile_fraction(statistic: str) -> float:
    """
    The quantile (0-1) a statistic asks for: "median", "q10", "p97.5" or
    "q97_5". An error if it isn't a quantile.
    """
    if statistic == "median":
        return 0.5
    if statistic[:1] not in ("q", "p"):
        raise ValueError(f"{statistic} is not a quantile")
    return float(statistic[1:].replace("_", ".")) / 100


def quantile_column(statistic: str) -> str:
    """
    The column name for a quantile statistic, with "_" for ".": "q97_5" for
    "q97.5". DuckDB 1.x reads a name with a dot as table.column.
    """
    return statistic.replace(".", "_")


def stat_suffix(statistic: str = "", modifier: str = "") -> str:
    if modifier != "":
        modifier_suffix = f"_{modifier}"
    else:
        modifier_suffix = ""

    if statistic in ["mean", "sum", "var", "std", "max", "min", "first", "gini"]:
        suffix = statistic + modifier_suffix
    elif statistic == "median":
        suffix = "q0_5" + modifier_suffix
    elif statistic.startswith("q") or statistic.startswith("p"):
        quantile = quantile_fraction(statistic)
        suffix = f"q{str(quantile).replace('.', '_')}" + modifier_suffix
    elif (
        statistic.startswith("count")
        or statistic.startswith("rawcount")
        or statistic.startswith("share")
        or statistic.startswith("rawshare")
        or statistic == "n"
        or statistic == "weight"
    ):
        if statistic.startswith("count") or statistic == "weight":
            count_prefix = "n"
        elif statistic.startswith("rawcount") or statistic == "n":
            count_prefix = "rawn"
        elif statistic.startswith("share"):
            count_prefix = "share"
        elif statistic.startswith("rawshare"):
            count_prefix = "rawshare"

        count_suffix = ""
        suffixes = ["_not0", "_is0", "_notmissing", "_missing", "_share"]
        for si in suffixes:
            if statistic.endswith(si):
                count_suffix = si

        suffix = f"{count_prefix}{count_suffix}{modifier_suffix}"

    try:
        return suffix
    except UnboundLocalError:
        message = f"{statistic} is not a valid statistic"
        logger.error(message)
        raise Exception(message)


def _summary_by_modifier_filter(
    column: str, modifier: str, weight: str = "", lib=nw
) -> nw.Expr:
    c_filter = None
    if modifier == "not0":
        c_filter = lib.col(column) != 0
    elif modifier == "notmissing":
        c_filter = ~lib.col(column).is_null()
    elif modifier == "missing":
        c_filter = lib.col(column).is_null()
    elif modifier == "is0":
        c_filter = lib.col(column) == 0

    if weight != "":
        c_weight = (lib.col(weight) != 0) & ~(lib.col(weight).is_null())

        if c_filter is None:
            c_filter = c_weight
        else:
            c_filter = c_filter & c_weight

    if c_filter is not None:
        c_filter = c_filter.cast(lib.Int8)

    return c_filter


def _mean(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = "", lib=nw
) -> nw.Expr:
    c_col = lib.col(column)
    if weight != "":
        c_weight = lib.col(weight)
        #   c_filter can be None (no filter) - the weighted branch used to
        #   multiply by it unconditionally, so unlike the unweighted branch
        #   below it had no None case and produced NaN whenever weight was
        #   set with no filter. lib.lit(1) makes it a no-op multiplier.
        c_filter_w = c_filter if c_filter is not None else lib.lit(1)
        statout = (c_filter_w * c_col * c_weight).sum() / (
            c_filter_w * (~c_col.is_null()).cast(lib.Int8) * c_weight
        ).sum()
    else:
        if c_filter is not None:
            statout = (c_col * c_filter).sum() / c_filter.sum()
        else:
            statout = (c_col).mean()

    return statout


def _sum(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = "", lib=nw
) -> nw.Expr:
    c_col = lib.col(column)
    if weight != "":
        c_weight = lib.col(weight)
        c_filter_w = c_filter if c_filter is not None else lib.lit(1)
        statout = (c_filter_w * c_col * c_weight).sum()
    else:
        if c_filter is not None:
            statout = (c_col * c_filter).sum()
        else:
            statout = (c_col).sum()

    return statout


def _count(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = "", lib=nw
) -> nw.Expr:
    if weight != "":
        c_weight = lib.col(weight)
        c_filter_w = c_filter if c_filter is not None else lib.lit(1)
        statout = (c_filter_w * c_weight).sum()
    else:
        if c_filter is not None:
            statout = c_filter.sum()
        else:
            statout = lib.len()

    return statout


def _rawcount(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = "", lib=nw
) -> nw.Expr:
    return _count(column=column, c_filter=c_filter, suffix=suffix, lib=lib)


def _share(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = "", lib=nw
) -> nw.Expr:
    if weight != "":
        c_weight = lib.col(weight)
        c_filter_w = c_filter if c_filter is not None else lib.lit(1)
        statout = (c_filter_w * c_weight).sum() / c_weight.sum()
    else:
        if c_filter is not None:
            statout = c_filter.sum() / lib.len()
        else:
            statout = lib.len()

    return statout


def _rawshare(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = "", lib=nw
) -> nw.Expr:
    return _share(column=column, c_filter=c_filter, suffix=suffix, lib=lib)


def _var(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = "", lib=nw
) -> nw.Expr:
    c_col = lib.col(column)
    if weight != "":
        c_weight = lib.col(weight)
        c_filter_w = c_filter if c_filter is not None else lib.lit(1)
        c_mean = _mean(column=column, c_filter=c_filter, weight=weight, suffix=suffix, lib=lib)
        c_n = _rawcount(column=column, c_filter=c_filter, weight=weight, suffix=suffix, lib=lib)
        num = (c_weight * c_filter_w * ((c_col - c_mean) ** 2)).sum()
        denom = ((c_n - 1) / c_n) * (c_filter_w * c_weight).sum()

        statout = num / denom
    else:
        if c_filter is not None:
            statout = (
                lib.when(c_filter.cast(lib.Boolean)).then(c_col).otherwise(lib.lit(None))
            ).var()
        else:
            statout = c_col.var()

    return statout


def _std(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = "", lib=nw
) -> nw.Expr:
    statout = (
        _var(column=column, c_filter=c_filter, weight=weight, suffix=suffix, lib=lib)
        ** 0.5
    )

    return statout


def _max(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = "", lib=nw
) -> nw.Expr:
    c_col = lib.col(column)
    if c_filter is not None:
        statout = (
            lib.when(c_filter.cast(lib.Boolean)).then(c_col).otherwise(lib.lit(None))
        ).max()
    else:
        statout = c_col.max()

    return statout


def _min(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = "", lib=nw
) -> nw.Expr:
    c_col = lib.col(column)
    if c_filter is not None:
        statout = (
            lib.when(c_filter.cast(lib.Boolean)).then(c_col).otherwise(lib.lit(None))
        ).min()
    else:
        statout = c_col.min()

    return statout


def _quantile_interpolated_bin_keys(
    df_binned,
    sorted_coli: list,
    by: list,
    coli: str,
    drb_safe_n_bin: int,
):
    """
    Replicate-independent step of interpolated-quantile binning: given one
    row per (by + [coli]) bin with its row count, adds the zero-weight
    lower-boundary anchor row and merges small bins (row count <
    drb_safe_n_bin) forward into the next bin within the same by-group, for
    disclosure safety. Weight never enters this decision (only row counts
    do), and dropping a row from a table that already carries a cumulative
    value doesn't change that value at the surviving rows - so the surviving
    bin keys computed here can be joined against ANY replicate's cumulative
    share afterward instead of being recomputed per replicate.
    """
    var_n_in_bin = "___n_in_bin"
    var_n_cum_sum = "___n_to_bin"

    df_coli = df_binned

    if len(by):
        df_first = df_coli.group_by(by).agg(nw.all().first())
    else:
        df_first = df_coli.head(1)
    df_first = df_first.with_columns(
        [
            nw.col(coli) - 1,
            nw.lit(drb_safe_n_bin).cast(nw.UInt32).alias(var_n_in_bin),
        ]
    )

    if drb_safe_n_bin:
        smallest_bin = df_coli.select(nw.min(var_n_in_bin))[0, 0]

        while smallest_bin is not None and smallest_bin < drb_safe_n_bin:
            c_too_small = nw.col(var_n_in_bin) < drb_safe_n_bin
            if len(by):
                c_prior_too_small = (
                    nw.col(var_n_in_bin)
                    .shift(n=1)
                    .over(by, order_by=sorted_coli)
                    .fill_null(nw.lit(drb_safe_n_bin + 1))
                    < drb_safe_n_bin
                )
                cum_sum_expr = (
                    nw.col(var_n_in_bin).cum_sum().over(by, order_by=sorted_coli)
                )
                prior_cum_sum_expr = (
                    nw.col(var_n_cum_sum)
                    .shift(n=1)
                    .over(by, order_by=sorted_coli)
                    .fill_null(nw.lit(0))
                )
            else:
                c_prior_too_small = (
                    nw.col(var_n_in_bin)
                    .shift(n=1)
                    .fill_null(nw.lit(drb_safe_n_bin + 1))
                    < drb_safe_n_bin
                )
                cum_sum_expr = nw.col(var_n_in_bin).cum_sum().over(order_by=sorted_coli)
                prior_cum_sum_expr = (
                    nw.col(var_n_cum_sum).shift(n=1).fill_null(nw.lit(0))
                )

            df_coli = (
                df_coli.with_columns([cum_sum_expr.alias(var_n_cum_sum)])
                .filter(~(c_too_small & ~c_prior_too_small))
                .with_columns(
                    [(nw.col(var_n_cum_sum) - prior_cum_sum_expr).alias(var_n_in_bin)]
                )
                .drop(var_n_cum_sum)
            )
            smallest_bin = df_coli.select(nw.min(var_n_in_bin))[0, 0]

    df_coli = concat_wrapper([df_first, df_coli], how="diagonal")
    return df_coli.select(sorted_coli)


##########################################################
##########################################################
#   Batched replicate-weight computation - START
##########################################################
##########################################################
#   Fast path for StatCalculator's replicate/bootstrap SE computation:
#   instead of one calculate_by() pass per replicate weight (repeating
#   group-membership computation R+1 times even though it only depends on
#   `by`, never on the weight column), build every replicate's expressions
#   up front and run them in a handful of batched group_by/agg passes.
#   Only covers the stats _is_batchable_stat classifies as batchable -
#   anything else (custom delegates, |share's global denominator, multiple
#   Statistics objects, multi-key by) falls back to the existing
#   per-replicate loop in replicates.py, unchanged.


def _is_batchable_stat(stati: str) -> str | None:
    """
    Classify a raw Statistics.stats-style stat string ("mean", "n|not0",
    "median", "q25", "gini", ...) for the batched replicate-SE path.

    Returns "simple", "quantile", "gini", or None (not batchable). The
    |not0/|is0/|missing/|notmissing filter modifiers are just extra filter
    expressions baked into the same stat_expr _summary_by_column_stat
    already builds, so they're batchable for every stat kind. |share (the
    global, cross-group share-of-total denominator) is only batched for
    "simple" stats - _batched_simple_stats computes the extra ungrouped
    denominator reduction calculate_by's own share_stats/d_shares mechanism
    computes for a single weight. Quantile/gini don't build their
    denominator through _summary_by_column_stat at all, so |share on those
    stays unbatched (falls back) rather than being silently ignored.
    """
    stat_mod = stati.split("|")
    stati_raw = stat_mod[0]
    modifier = stat_mod[1] if len(stat_mod) == 2 else ""

    #   Aliases mirrored from _summary_by_column_stat
    resolved = stati_raw
    if resolved == "median":
        resolved = "q50"
    elif resolved == "n":
        resolved = "rawcount"
    elif resolved == "weight":
        resolved = "count"

    if resolved == "gini":
        return None if modifier == "share" else "gini"

    if resolved.startswith("q") or resolved.startswith("p"):
        try:
            quantile_fraction(resolved)
            return None if modifier == "share" else "quantile"
        except ValueError:
            return None

    if resolved in {
        "mean",
        "sum",
        "count",
        "rawcount",
        "var",
        "std",
        "max",
        "min",
        "first",
        "share",
        "rawshare",
    }:
        return "simple"

    return None


def _split_batchable_column_stats(
    column_stats: dict[str, list[str]],
) -> tuple[dict[str, list[str]], dict[str, list[str]], dict[str, list[str]], bool]:
    """
    Split a calculate_by-style column_stats dict into (simple, quantile,
    gini) sub-dicts by stat classification. The 4th return value is False
    if every stat was classified (fully batchable), True if anything is
    unrecognized - the caller should fall back entirely in that case.
    """
    simple: dict[str, list[str]] = {}
    quantile: dict[str, list[str]] = {}
    gini: dict[str, list[str]] = {}

    for coli, stats_list in column_stats.items():
        for stati in stats_list:
            kind = _is_batchable_stat(stati)
            if kind == "simple":
                simple.setdefault(coli, []).append(stati)
            elif kind == "quantile":
                quantile.setdefault(coli, []).append(stati)
            elif kind == "gini":
                gini.setdefault(coli, []).append(stati)
            else:
                return (simple, quantile, gini, True)

    return (simple, quantile, gini, False)


#   Replicate-weight builders below reshape a batch of weights long - one
#       row per (input row, replicate), the weight in one column - so each
#       statistic is one expression grouped by replicate rather than one
#       expression per replicate weight
_REPLICATE_WEIGHT = "___replicate_weight___"
#   Constant partition for a window over the whole table
_ALL_ROWS = "___all_rows___"
_RUN_ID = "___run_id___"
#   Rows x columns a batch's working table may hold (~200MB of 8-byte
#       values), so batches shrink as the data grows
_BATCH_CELLS = 25_000_000


def _long_batch_size(n_rows: int, n_cols: int, n_weights: int) -> int:
    """Replicate weights per batch, keeping each batch's long table near _BATCH_CELLS."""
    per_weight = max(1, n_rows * (n_cols + 2))
    return max(1, min(n_weights, _BATCH_CELLS // per_weight))


def _column_batch_size(
    n_rows: int, n_weights: int, exprs_per_weight: int, cols_per_weight: int
) -> int:
    """
    Replicate weights per pass for the one-column-at-a-time builders
    (quantiles, gini): about 300 expressions a pass, and the pass's
    working columns (n_rows x cols_per_weight for each weight) within
    _BATCH_CELLS.
    """
    by_exprs = 300 // max(1, exprs_per_weight)
    by_cells = _BATCH_CELLS // max(1, n_rows * cols_per_weight)
    return max(1, min(n_weights, by_exprs, by_cells))


def _sorted_rows(df: pl.DataFrame, columns: list[str], order: pl.Series | None):
    """
    df's columns gathered into a sort order (order, from pl.arg_sort_by;
    None leaves the rows as they are), as a LazyFrame. Copies only the
    columns asked for, so a batch holds its own weights, not all of them.
    """
    out = df.select(columns)
    if order is not None:
        out = out.select(pl.all().gather(order))
    return out.lazy()


def _replicates_long(
    ndf: nw.LazyFrame,
    cols_keep: list[str],
    batch_weights: list[str],
    batch_start: int,
    replicate_name: str,
) -> nw.LazyFrame:
    """
    cols_keep plus one row per (row, weight in batch_weights): the weight
    in _REPLICATE_WEIGHT, its replicate number (batch_start + position) in
    replicate_name.
    """
    return nw.concat(
        [
            ndf.select(
                cols_keep
                + [
                    nw.col(weight).alias(_REPLICATE_WEIGHT),
                    nw.lit(batch_start + i).cast(nw.Int32).alias(replicate_name),
                ]
            )
            for i, weight in enumerate(batch_weights)
        ],
        how="vertical",
    )


def _every_replicate(stacked: nw.DataFrame, n_replicates: int, replicate_name: str):
    """
    With no by-groups, one row per replicate even when there is nothing to
    summarize (no rows, or the column all null) - as an ungrouped
    reduction returns one row of nulls.
    """
    replicates = nw.from_dict(
        {replicate_name: list(range(n_replicates))},
        backend=stacked.implementation,
    ).with_columns(nw.col(replicate_name).cast(nw.Int32))
    return replicates.join(stacked, on=replicate_name, how="left")


def _stack_wide(wide, by_cols: list[str], replicate_name: str) -> pl.DataFrame:
    """
    A wide builder's result (by_cols + "{stat}___rep{r}" columns) stacked:
    by_cols + replicate_name (Int32) + the stats, one block of rows per
    replicate. Assembled from the result's columns, with no query per
    replicate.
    """
    wide = nw.from_native(wide).to_polars()
    by_rep = {}
    for c in wide.columns:
        if c not in by_cols:
            (stat, r) = c.rsplit("___rep", 1)
            by_rep.setdefault(int(r), []).append(wide[c].alias(stat))
    keys = [wide[c] for c in by_cols]
    return pl.concat(
        [
            pl.DataFrame(
                keys
                + [pl.Series(replicate_name, [r] * wide.height, dtype=pl.Int32)]
                + stats
            )
            for r, stats in by_rep.items()
        ],
        how="vertical",
    )


def _split_replicates(stacked, n_replicates: int, replicate_name: str) -> dict:
    """{replicate number: its rows, without replicate_name} from a stacked table."""
    df = nw.from_native(stacked)
    return {
        r: df.filter(nw.col(replicate_name) == r).drop(replicate_name).to_native()
        for r in range(n_replicates)
    }


#   Rows x replicate weights up to which the simple-stat and quantile
#       builders reshape long. Long is fastest when per-query overhead
#       dominates (small data); past this the wide builders are faster and
#       use far less memory - long copies the data once per replicate, and
#       its quantiles sort every replicate separately rather than once
_LONG_MAX_ROWS = 1_000_000


def _default_batch_size(column_stats: dict[str, list[str]], n_weights: int) -> int:
    """
    Auto-size replicate batches to target ~300 total (replicate x column x
    stat) expressions per group_by/agg pass - comfortably inside the
    100-600 range that balances speed against peak memory. Self-adjusting
    to however many variables/statistics a given request actually asks
    for, rather than a fixed replicate count that would need re-tuning per
    call.
    """
    n_exprs_per_replicate = sum(len(v) for v in column_stats.values())
    if n_exprs_per_replicate <= 0:
        return max(1, n_weights)
    return max(1, 300 // n_exprs_per_replicate)


def _use_long_layout(n_rows: int, n_weights: int) -> bool:
    """Whether rows x weights is small enough for the long builders (_LONG_MAX_ROWS)."""
    return n_rows * n_weights <= _LONG_MAX_ROWS


def _collected_polars(df) -> pl.DataFrame:
    """df as a polars DataFrame, collected once for the builders' several queries."""
    df_polars = NarwhalsType(df).to_polars()
    if isinstance(df_polars, pl.LazyFrame):
        df_polars = df_polars.collect()
    return df_polars


def _batched_simple_stats(
    df,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int | None = None,
    stacked: bool = False,
    replicate_name: str = "___replicate___",
):
    """
    Every simple stat in column_stats for every weight in weight_list:
    _batched_simple_stats_long when rows x weights is at most
    _LONG_MAX_ROWS, else _batched_simple_stats_wide. Returns
    {replicate_index: table}, or with stacked=True possibly one stacked
    table (by_cols + replicate_name + stats) - callers take either.
    """
    if not len(column_stats):
        return {}
    df_polars = _collected_polars(df)
    if _use_long_layout(df_polars.height, len(weight_list)):
        return _batched_simple_stats_long(
            df_polars,
            column_stats=column_stats,
            by_cols=by_cols,
            weight_list=weight_list,
            batch_size=batch_size,
            stacked=stacked,
            replicate_name=replicate_name,
        )
    return _batched_simple_stats_wide(
        df_polars,
        column_stats=column_stats,
        by_cols=by_cols,
        weight_list=weight_list,
        batch_size=batch_size or _default_batch_size(column_stats, len(weight_list)),
        stacked=stacked,
        replicate_name=replicate_name,
    )


def _batched_quantiles(
    df,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int | None = None,
    stacked: bool = False,
    replicate_name: str = "___replicate___",
):
    """
    Every quantile in column_stats for every weight in weight_list:
    _batched_quantiles_long when rows x weights is at most
    _LONG_MAX_ROWS, else _batched_quantiles_wide. Returns
    {replicate_index: table}, or with stacked=True possibly one stacked
    table (by_cols + replicate_name + quantiles) - callers take either.
    """
    df_polars = _collected_polars(df)
    if _use_long_layout(df_polars.height, len(weight_list)):
        return _batched_quantiles_long(
            df_polars,
            column_stats=column_stats,
            by_cols=by_cols,
            weight_list=weight_list,
            batch_size=batch_size,
            stacked=stacked,
            replicate_name=replicate_name,
        )
    return _batched_quantiles_wide(
        df_polars,
        column_stats=column_stats,
        by_cols=by_cols,
        weight_list=weight_list,
        batch_size=batch_size,
        stacked=stacked,
        replicate_name=replicate_name,
    )


def _batched_simple_stats_long(
    df,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int | None = None,
    stacked: bool = False,
    replicate_name: str = "___replicate___",
):
    """
    Batched replacement for calculate_by's plain-reduction stats loop.
    column_stats here must only contain stats _is_batchable_stat classifies
    as "simple" - reuses _summary_by_column_stat directly for every
    (column, stat) combination, so naming/aliasing/filter behavior is
    guaranteed identical to the existing single-weight path.

    Each batch of replicate weights is reshaped long (_replicates_long) and
    every stat computed once, grouped by by_cols + replicate. A
    |share-modified stat (e.g. "mean|share") additionally needs the same
    stat_expr over the WHOLE table (not grouped by by_cols) as its
    denominator - mirroring calculate_by's own share_stats/d_shares
    mechanism - computed grouped by replicate alone.

    batch_size: replicate weights per batch, default _long_batch_size.

    Returns {replicate_index: single-replicate output table}, each shaped
    like a single weight's calculate_by output (by_cols + "{col}_{suffix}"
    columns) - or with stacked=True, one table of every replicate's rows
    (by_cols + replicate_name + the same columns).
    """
    if not len(column_stats):
        return {}

    nw_type = NarwhalsType(df)
    df_polars = nw_type.to_polars()

    #   Order-preserving accumulation (dict.fromkeys, not a set) - a
    #   plain set() would return its members in an order that depends
    #   on Python's per-process hash randomization rather than the
    #   deterministic order they were discovered in.
    cast_cols = {}
    stat_cols = {}
    for coli, stats_list in column_stats.items():
        (_, _, coli_original) = _check_special_modifiers(coli)
        stat_cols[coli_original] = None
        for stati in stats_list:
            info = _summary_by_column_stat(column=coli, statistic=stati, weight="")
            if info.need_sum_cast:
                cast_cols[coli_original] = None
    if len(cast_cols):
        df_polars = safe_sum_cast(df=df_polars, columns=list(cast_cols.keys()))

    exprs = []
    share_exprs = []
    share_pairs = []
    for coli, stats_list in column_stats.items():
        for stati in stats_list:
            info = _summary_by_column_stat(
                column=coli, statistic=stati, weight=_REPLICATE_WEIGHT
            )
            if info.stat_expr is not None:
                out_col = info.output_name
                exprs.append(info.stat_expr.alias(out_col))
                if info.modifier == "share":
                    denom_col = f"__share_denom__{out_col}"
                    share_exprs.append(info.stat_expr.alias(denom_col))
                    share_pairs.append((out_col, denom_col))

    cols_keep = list(dict.fromkeys(by_cols + list(stat_cols)))
    if batch_size is None:
        batch_size = _long_batch_size(
            n_rows=df_polars.height, n_cols=len(cols_keep), n_weights=len(weight_list)
        )

    ndf = nw.from_native(df_polars).lazy()
    batches = []
    for batch_start in range(0, len(weight_list), batch_size):
        batch_weights = weight_list[batch_start : batch_start + batch_size]
        long = _replicates_long(
            ndf=ndf,
            cols_keep=cols_keep,
            batch_weights=batch_weights,
            batch_start=batch_start,
            replicate_name=replicate_name,
        )
        batch = long.group_by(by_cols + [replicate_name]).agg(exprs).collect()

        if len(share_exprs):
            denoms = long.group_by(replicate_name).agg(share_exprs).collect()
            batch = batch.join(denoms, on=replicate_name, how="left").with_columns(
                [
                    (nw.col(out_col) / nw.col(denom_col)).alias(out_col)
                    for out_col, denom_col in share_pairs
                ]
            ).drop([denom_col for _, denom_col in share_pairs])

        #   calculate_by's own output goes through fill_missing(..., value=
        #   None), which (since value=None skips fill_null but still runs
        #   fill_nan) turns 0/0-style NaN artifacts (e.g. mean|missing on a
        #   column with no missing values) into proper nulls - _reshape_
        #   summary_tables doesn't repeat that cleanup, so without doing it
        #   here the batched path would leave raw NaN where the sequential
        #   path produces null, which can silently poison the downstream
        #   replicate-variance sum.
        batches.append(batch.with_columns(cs.numeric().fill_nan(None)))

    #   group_by puts the keys first: by_cols + replicate_name, then stats
    out = nw.concat(batches, how="vertical")
    if not len(by_cols):
        out = _every_replicate(out, len(weight_list), replicate_name)
    out = out.to_native()
    if stacked:
        return out
    return _split_replicates(out, len(weight_list), replicate_name)


def _batched_simple_stats_wide(
    df,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int,
    stacked: bool = False,
    replicate_name: str = "___replicate___",
):
    """
    Batched replacement for calculate_by's plain-reduction stats loop.
    column_stats here must only contain stats _is_batchable_stat classifies
    as "simple" - reuses _summary_by_column_stat directly for every
    (column, stat, replicate weight) combination, so naming/aliasing/filter
    behavior is guaranteed identical to the existing single-weight path.

    A |share-modified stat (e.g. "mean|share") additionally needs the same
    stat_expr evaluated once over the WHOLE table (not grouped by by_cols)
    as its denominator - mirroring calculate_by's own
    share_stats/d_shares mechanism, just batched across every replicate in
    the batch as one extra ungrouped reduction pass instead of one pass per
    replicate.

    Returns {replicate_index: single-replicate output table}, each shaped
    like a single weight's calculate_by output (by_cols + "{col}_{suffix}"
    columns) - or with stacked=True, one table of every replicate's rows
    (by_cols + replicate_name + the same columns).
    """
    if not len(column_stats):
        return {}

    nw_type = NarwhalsType(df)
    df_polars = nw_type.to_polars()

    #   Order-preserving accumulation (dict.fromkeys, not a set) - a
    #   plain set() would return its members in an order that depends
    #   on Python's per-process hash randomization rather than the
    #   deterministic order they were discovered in.
    cast_cols = {}
    for coli, stats_list in column_stats.items():
        (_, _, coli_original) = _check_special_modifiers(coli)
        for stati in stats_list:
            info = _summary_by_column_stat(column=coli, statistic=stati, weight="")
            if info.need_sum_cast:
                cast_cols[coli_original] = None
    if len(cast_cols):
        df_polars = safe_sum_cast(df=df_polars, columns=list(cast_cols.keys()))

    #   Native polars expressions (lib=pl): translating the thousands of
    #       per-replicate expressions through narwhals cost more than
    #       polars computing them. With one by-group key, each batch's
    #       columns are gathered sorted by it and flagged sorted: polars
    #       then aggregates ~3x faster (with several keys sorting gains
    #       little). Skipped when a batch's copy would pass _BATCH_CELLS
    ndf = df_polars.lazy()
    stat_cols = list(
        dict.fromkeys(_check_special_modifiers(coli)[2] for coli in column_stats)
    )
    batch_cols = list(dict.fromkeys(by_cols + stat_cols))
    order = None
    if (
        len(by_cols) == 1
        and df_polars.height * (len(batch_cols) + batch_size) <= _BATCH_CELLS
    ):
        order = df_polars.select(
            pl.arg_sort_by(by_cols, maintain_order=True)
        ).to_series()
    batches = []

    for batch_start in range(0, len(weight_list), batch_size):
        batch_weights = weight_list[batch_start : batch_start + batch_size]

        exprs = []
        share_exprs = []
        share_pairs = []
        for offset, weight_col in enumerate(batch_weights):
            r = batch_start + offset
            for coli, stats_list in column_stats.items():
                for stati in stats_list:
                    info = _summary_by_column_stat(
                        column=coli, statistic=stati, weight=weight_col, lib=pl
                    )
                    if info.stat_expr is not None:
                        out_col = f"{info.output_name}___rep{r}"
                        exprs.append(info.stat_expr.alias(out_col))
                        if info.modifier == "share":
                            denom_col = f"__share_denom__{out_col}"
                            share_exprs.append(info.stat_expr.alias(denom_col))
                            share_pairs.append((out_col, denom_col))

        if len(by_cols):
            ndf_batch = ndf
            if order is not None:
                ndf_batch = _sorted_rows(
                    df_polars, list(dict.fromkeys(batch_cols + batch_weights)), order
                ).with_columns(pl.col(by_cols[0]).set_sorted())
            wide = ndf_batch.group_by(by_cols).agg(exprs).collect()
        else:
            wide = ndf.select(exprs).collect()

        if len(share_exprs):
            denoms = ndf.select(share_exprs).collect()
            wide = wide.with_columns(
                [
                    (pl.col(out_col) / pl.lit(denoms[0, denom_col])).alias(out_col)
                    for out_col, denom_col in share_pairs
                ]
            )

        #   calculate_by's own output goes through fill_missing(..., value=
        #   None), which (since value=None skips fill_null but still runs
        #   fill_nan) turns 0/0-style NaN artifacts (e.g. mean|missing on a
        #   column with no missing values) into proper nulls - _reshape_
        #   summary_tables doesn't repeat that cleanup, so without doing it
        #   here the batched path would leave raw NaN where the sequential
        #   path produces null, which can silently poison the downstream
        #   replicate-variance sum.
        wide = wide.with_columns(pl.selectors.numeric().fill_nan(None))
        batches.append(_stack_wide(wide, by_cols, replicate_name))

    out = pl.concat(batches, how="vertical")
    if stacked:
        return out
    return _split_replicates(out, len(weight_list), replicate_name)


def _batched_quantiles_long(
    df,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int | None = None,
    stacked: bool = False,
    replicate_name: str = "___replicate___",
):
    """
    Batched replacement for calculate_by's quantile path (_quantiles /
    _quantiles_actual). The original sorts by cumulative share (which is
    replicate-dependent) to interleave target-quantile "query rows" via a
    shift-based lookup. That second sort/shift/pivot isn't needed: the
    table is already sorted by the value column within each by-group, and
    cumulative share is monotonic non-decreasing in that same order for any
    non-negative weight, so the smallest value at or above a target share q
    is just `value.filter(share_r >= q).first()` (expressed here as a
    min-of-masked-value to satisfy narwhals' order-dependence rules) -
    verified as an exact numeric match against _quantiles_actual.

    Each batch of replicate weights is reshaped long (_replicates_long), so
    the by-groups are by_cols + replicate and every quantile is one
    expression for all of the batch's replicates.

    column_stats here must only contain quantile/median stats. batch_size:
    replicate weights per batch, default _long_batch_size. Returns
    {replicate_index: single-replicate output table} shaped like
    _quantiles_actual's output (by_cols + "{col}_{suffix}" columns) - or
    with stacked=True, one table of every replicate's rows (by_cols +
    replicate_name + the same columns).
    """
    nw_type = NarwhalsType(df)
    df_polars = nw_type.to_polars()
    ndf_base = nw.from_native(df_polars).lazy()

    keys = by_cols + [replicate_name]
    tables = []
    for coli, stats_list in column_stats.items():
        (_, modifier, coli_original) = _check_special_modifiers(coli)

        quantiles = []
        for stati in stats_list:
            quantiles.append((stati, quantile_fraction(stati)))

        c_keep_condition = ~nw.col(coli_original).is_null()
        if modifier == "not0":
            c_keep_condition = c_keep_condition & (nw.col(coli_original) != 0)

        cols_keep = list(dict.fromkeys(by_cols + [coli_original]))
        batch_size_i = batch_size or _long_batch_size(
            n_rows=df_polars.height, n_cols=len(cols_keep), n_weights=len(weight_list)
        )

        batches = []
        for batch_start in range(0, len(weight_list), batch_size_i):
            batch_weights = weight_list[batch_start : batch_start + batch_size_i]

            long = _replicates_long(
                ndf=ndf_base.filter(c_keep_condition),
                cols_keep=cols_keep,
                batch_weights=batch_weights,
                batch_start=batch_start,
                replicate_name=replicate_name,
            )
            grouped = (
                long.group_by(keys + [coli_original])
                .agg(nw.col(_REPLICATE_WEIGHT).sum().alias("__wsum"))
                .sort(keys + [coli_original])
            )
            s_col = nw.col("__wsum")
            grouped = grouped.with_columns(
                (
                    s_col.cum_sum().over(keys, order_by=coli_original)
                    / s_col.sum().over(keys)
                ).alias("__share")
            )

            agg_exprs = []
            for stati, q in quantiles:
                suffix = stat_suffix(
                    statistic=("median" if stati == "median" else stati),
                    modifier=modifier,
                )
                agg_exprs.append(
                    nw.when(nw.col("__share") >= q)
                    .then(nw.col(coli_original))
                    .otherwise(None)
                    .min()
                    .alias(f"{coli_original}_{suffix}")
                )
            batches.append(grouped.group_by(keys).agg(agg_exprs).collect())

        tables.append(nw.concat(batches, how="vertical"))

    if not len(tables):
        return {}

    #   One table per column - every quantile of one column in one pass -
    #       joined on the by-groups and replicate
    out = tables[0].to_native()
    for table in tables[1:]:
        out = join_wrapper(out, table.to_native(), on=keys, how="full", nulls_equal=True)
    out = nw.from_native(out).lazy().collect()
    if not len(by_cols):
        out = _every_replicate(out, len(weight_list), replicate_name)
    out = out.to_native()

    if stacked:
        return out
    return _split_replicates(out, len(weight_list), replicate_name)


def _quantile_targets(stats_list: list[str]) -> list[tuple[str, float]]:
    """(stat, q in [0, 1]) for each quantile stat ("median", "q10", "p97.5", ...)."""
    return [(stati, quantile_fraction(stati)) for stati in stats_list]


class _SortedColumn:
    """
    One column's non-null rows in sorted order (by-groups, then value),
    found once and shared by every stat and filter on that column: the
    order as a row index (not a copy), and the runs of tied (by-groups,
    value) rows numbered in that order. Each batch of weights is gathered
    in this order once (rows); gini works from those rows, quantiles from
    their sums per run (run_sums), whose rows are run_keys.
    """

    def __init__(self, df_polars: pl.DataFrame, by_cols: list[str], column: str):
        self.column = column
        self.by_cols = by_cols
        self.sort_cols = by_cols + [column]
        kept = df_polars.select(pl.arg_where(pl.col(column).is_not_null())).to_series()
        self.order = kept.gather(
            df_polars.select(pl.col(self.sort_cols).gather(kept))
            .select(pl.arg_sort_by(self.sort_cols, maintain_order=True))
            .to_series()
        )
        sorted_keys = df_polars.select(pl.col(self.sort_cols).gather(self.order))
        self.sorted_keys = sorted_keys
        self.run_id = (
            sorted_keys.select(pl.struct(self.sort_cols).rle_id())
            .to_series()
            .alias(_RUN_ID)
            .set_sorted()
        )
        self.run_keys = sorted_keys.filter(self.run_id.is_first_distinct())
        self.n_rows = len(self.order)

    def rows(self, df_polars: pl.DataFrame, weights: list[str]) -> pl.DataFrame:
        """The sort columns plus the batch's weights ("__w{k}"), in sort order."""
        gathered = df_polars.select(
            pl.col(w).gather(self.order).alias(f"__w{k}") for k, w in enumerate(weights)
        )
        return pl.concat([self.sorted_keys, gathered], how="horizontal")

    def run_sums(self, rows: pl.DataFrame, n_weights: int) -> pl.DataFrame:
        """run_keys plus each weight's sum per run ("__w{k}")."""
        weights = [f"__w{k}" for k in range(n_weights)]
        sums = (
            rows.lazy()
            .select(weights)
            .with_columns(self.run_id)
            .group_by(_RUN_ID, maintain_order=True)
            .agg(pl.col(weights).sum())
            .drop(_RUN_ID)
            .collect()
        )
        return pl.concat([self.run_keys, sums], how="horizontal")

    def keep(self, modifier: str, runs: bool = True) -> pl.Series | None:
        """
        Which runs (or with runs=False, rows) a filter modifier keeps
        (None: all); only not0 filters.
        """
        if modifier == "not0":
            keys = self.run_keys if runs else self.sorted_keys
            return keys.select(pl.col(self.column) != 0).to_series()
        return None


def _runs_kept(table: pl.DataFrame, keep: pl.Series | None, first_col: str) -> pl.LazyFrame:
    """
    The run (or row) table restricted to the kept runs, as a LazyFrame
    with its first sort column flagged sorted (so windows and the
    by-group aggregation take polars' sorted-key path).
    """
    if keep is not None:
        table = table.filter(keep)
    return table.lazy().with_columns(pl.col(first_col).set_sorted())


def _over_groups(expr: pl.Expr, by_cols: list[str]) -> pl.Expr:
    """expr within each by-group - or, with no by-groups, over the whole table
    (a constant partition: divided by a scalar, polars multiplies by its
    reciprocal, which puts a share of exactly q just below q)."""
    return expr.over(by_cols if len(by_cols) else _ALL_ROWS)


def _finish(
    lf: pl.LazyFrame, by_cols: list[str], agg_exprs: list[pl.Expr], nan_to_null: bool = False
) -> pl.DataFrame:
    """
    One row per by-group (one row with none) of agg_exprs. nan_to_null
    matches calculate_by's fill_missing(..., value=None) cleanup for gini:
    a degenerate group (no weight, or all income 0 after censoring)
    divides by zero.
    """
    if len(by_cols):
        wide = lf.group_by(by_cols).agg(agg_exprs).collect()
    else:
        wide = lf.select(agg_exprs).collect()
    if nan_to_null:
        wide = wide.with_columns(pl.selectors.numeric().fill_nan(None))
    return wide


def _quantiles_from_runs(
    lf: pl.LazyFrame,
    column: str,
    by_cols: list[str],
    modifier: str,
    quantiles: list[tuple[str, float]],
    n_weights: int,
    batch_start: int,
) -> pl.DataFrame:
    """
    The smallest value whose cumulative weight share within its by-group
    reaches q, for each weight's run sums - cumulative share is
    non-decreasing in the run order for non-negative weights, so that's
    the minimum of the values at or past q.
    """
    if not len(by_cols):
        lf = lf.with_columns(pl.lit(0).alias(_ALL_ROWS))
    lf = lf.with_columns(
        [
            (
                _over_groups(pl.col(f"__w{k}").cum_sum(), by_cols)
                / _over_groups(pl.col(f"__w{k}").sum(), by_cols)
            ).alias(f"__share{k}")
            for k in range(n_weights)
        ]
    )
    agg_exprs = []
    for k in range(n_weights):
        for stati, q in quantiles:
            suffix = stat_suffix(statistic=stati, modifier=modifier)
            agg_exprs.append(
                pl.when(pl.col(f"__share{k}") >= q)
                .then(pl.col(column))
                .otherwise(None)
                .min()
                .alias(f"{column}_{suffix}___rep{batch_start + k}")
            )
    return _finish(lf, by_cols, agg_exprs)


def _gini_from_rows(
    lf: pl.LazyFrame,
    column: str,
    by_cols: list[str],
    modifier: str,
    n_weights: int,
    batch_start: int,
    censor_at_zero: bool,
) -> pl.DataFrame:
    """
    Gini from the rows in value order within by-groups, the income y
    censored at 0: with normalized weights w/T and their running sum,
        gini = (2 sum(swt cw y) - sum(cw^2 y)) / (swt_max sum(cw y)) - 1
             = (2 A - B) / (T C) - 1,
    A = sum y w S (S: the running weight sum, this row included),
    B = sum w^2 y, C = sum w y, T = sum w. Tied rows can come in any
    order: y is the same across them, and so is sum w S over them.
    """
    y = pl.col(column)
    if censor_at_zero:
        y = y * (y > 0).cast(pl.Float64)
    running = [pl.col(f"__w{k}").cum_sum() for k in range(n_weights)]
    if len(by_cols):
        running = [r.over(by_cols) for r in running]
    lf = lf.with_columns(r.alias(f"__s{k}") for k, r in enumerate(running))
    name = f"{column}_{stat_suffix(statistic='gini', modifier=modifier)}"
    agg_exprs = []
    for k in range(n_weights):
        w, cum = pl.col(f"__w{k}"), pl.col(f"__s{k}")
        a = (y * w * cum).sum()
        b = (w * w * y).sum()
        c = (w * y).sum()
        agg_exprs.append(
            ((2 * a - b) / (w.sum() * c) - 1).alias(f"{name}___rep{batch_start + k}")
        )
    return _finish(lf, by_cols, agg_exprs, nan_to_null=True)


class _InterpolatedBins:
    """
    Interpolated-quantile bins (1 + value // interval) for one column and
    filter, from its runs: bins are contiguous in the run order, so they're
    numbered once (bin_id, one per kept run) and each batch's run sums roll
    up to bins by that sorted integer. The disclosure-safe merging of small
    bins (_quantile_interpolated_bin_keys) depends only on row counts, so
    survivor_keys is found once too.
    """

    def __init__(
        self,
        sorted_column: _SortedColumn,
        keep: pl.Series | None,
        interval: int,
        drb_safe_n_bin: int,
        bin_col: str,
    ):
        by_cols = sorted_column.by_cols
        self.bin_col = bin_col
        self.sorted_bin = by_cols + [bin_col]
        run_rows = (
            pl.DataFrame(sorted_column.run_id)
            .group_by(_RUN_ID, maintain_order=True)
            .len()
            .get_column("len")
        )
        keys = sorted_column.run_keys.with_columns(run_rows.alias("___n_in_bin"))
        if keep is not None:
            keys = keys.filter(keep)
        keys = keys.with_columns(
            (1 + (pl.col(sorted_column.column) // interval)).alias(bin_col)
        )
        self.bin_id = (
            keys.select(pl.struct(self.sorted_bin).rle_id())
            .to_series()
            .alias(_RUN_ID)
            .set_sorted()
        )
        df_counts = (
            keys.with_columns(self.bin_id)
            .group_by(_RUN_ID, maintain_order=True)
            .agg(
                [pl.col(c).first() for c in self.sorted_bin]
                + [pl.col("___n_in_bin").sum().cast(pl.UInt32)]
            )
            .drop(_RUN_ID)
        )
        self.bin_keys = df_counts.select(self.sorted_bin)
        self.survivor_keys = nw.to_native(
            _quantile_interpolated_bin_keys(
                df_binned=nw.from_native(df_counts),
                sorted_coli=self.sorted_bin,
                by=by_cols,
                coli=bin_col,
                drb_safe_n_bin=drb_safe_n_bin,
            )
        )

    def quantiles(
        self,
        table: pl.DataFrame,
        keep: pl.Series | None,
        column: str,
        by_cols: list[str],
        modifier: str,
        quantiles: list[tuple[str, float]],
        interval: int,
        n_weights: int,
        batch_start: int,
    ) -> pl.DataFrame:
        """
        Linear interpolation between the two surviving bins bracketing
        each q. Cumulative shares are computed over every bin before the
        roll-up to the surviving bins: a merged-away bin still
        contributed its weight to every share at or after it.
        """
        if keep is not None:
            table = table.filter(keep)
        w_cols = [f"__w{k}" for k in range(n_weights)]
        bins = (
            table.select(w_cols)
            .with_columns(self.bin_id)
            .lazy()
            .group_by(_RUN_ID, maintain_order=True)
            .agg([pl.col(c).sum() for c in w_cols])
            .drop(_RUN_ID)
            .collect()
        )
        bins = pl.concat([self.bin_keys, bins], how="horizontal").lazy()
        if len(by_cols):
            bins = bins.with_columns(pl.col(by_cols[0]).set_sorted())
            shares = [
                (pl.col(c).cum_sum().over(by_cols) / pl.col(c).sum().over(by_cols)).alias(c)
                for c in w_cols
            ]
        else:
            shares = [(pl.col(c).cum_sum() / pl.col(c).sum()).alias(c) for c in w_cols]
        bins = bins.with_columns(shares).collect()

        lf = (
            self.survivor_keys.join(
                bins, on=self.sorted_bin, how="left", nulls_equal=True, maintain_order="left"
            )
            .with_columns([pl.col(c).fill_null(0.0) for c in w_cols])
            .lazy()
        )
        agg_exprs = []
        b = pl.col(self.bin_col)
        for k, c in enumerate(w_cols):
            share = pl.col(c)
            for stati, q in quantiles:
                suffix = stat_suffix(statistic=stati, modifier=modifier)
                w_above = pl.when(share >= q).then(share).otherwise(None).min()
                y_above = pl.when(share >= q).then(b).otherwise(None).min()
                w_below = pl.when(share < q).then(share).otherwise(None).max()
                y_below = pl.when(share < q).then(b).otherwise(None).max()
                val = (
                    y_below
                    + ((pl.lit(q) - w_below) / (w_above - w_below)) * (y_above - y_below)
                ) * interval
                agg_exprs.append(val.alias(f"{column}_{suffix}___rep{batch_start + k}"))
        return _finish(lf, by_cols, agg_exprs)


def _batched_sorted_stats(
    df,
    quantile_stats: dict[str, list[str]] | None,
    gini_stats: dict[str, list[str]] | None,
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int | None = None,
    quantile_interpolated: bool = False,
    interpolated_interval: int = 2500,
    drb_safe_n_bin: int = 10,
    censor_at_zero: bool = True,
    stacked: bool = False,
    replicate_name: str = "___replicate___",
):
    """
    Quantiles (plain or interpolated) and gini for every weight in
    weight_list, column by column: each column is sorted once
    (_SortedColumn) and each batch of weights gathered and summed per run
    once, shared by every stat and filter on that column (a column asked
    for with and without |not0 drops its zero rows for the not0 stats).
    Quantiles use the batch's sums per run of tied values, gini its rows.
    Batches are sized within _BATCH_CELLS unless the caller sets one.

    Returns {replicate_index: table} (by_cols + "{col}_{suffix}" columns) -
    or with stacked=True, one table of every replicate's rows (by_cols +
    replicate_name + the same columns).
    """
    #   {column: {modifier: {"quantiles": [(stat, q)], "gini": bool}}}, in
    #       request order
    plan = {}
    for kind, column_stats in (("quantiles", quantile_stats), ("gini", gini_stats)):
        for coli, stats_list in (column_stats or {}).items():
            (_, modifier, coli_original) = _check_special_modifiers(coli)
            entry = plan.setdefault(coli_original, {}).setdefault(
                modifier, {"quantiles": [], "gini": False}
            )
            if kind == "quantiles":
                entry["quantiles"].extend(_quantile_targets(stats_list))
            else:
                entry["gini"] = True
    if not len(plan):
        return {}

    df_polars = _collected_polars(df)
    n_weights = len(weight_list)
    tables = []
    for column, variants in plan.items():
        sorted_column = _SortedColumn(df_polars, by_cols, column)
        gini = any(v["gini"] for v in variants.values())
        quantiles = any(len(v["quantiles"]) for v in variants.values())
        keeps = {modifier: sorted_column.keep(modifier) for modifier in variants}
        keep_rows = {
            modifier: sorted_column.keep(modifier, runs=False)
            for modifier, v in variants.items()
            if v["gini"]
        }
        bins = {}
        if quantile_interpolated:
            for modifier, v in variants.items():
                if len(v["quantiles"]):
                    bins[modifier] = _InterpolatedBins(
                        sorted_column,
                        keeps[modifier],
                        interval=interpolated_interval,
                        drb_safe_n_bin=drb_safe_n_bin,
                        bin_col=f"__{column}_bin",
                    )
        #   Per weight: the gathered weight, its run sums and share, and
        #       for gini its running sum and a product
        n_exprs = sum(len(v["quantiles"]) + v["gini"] for v in variants.values())
        col_batch_size = batch_size or _column_batch_size(
            n_rows=sorted_column.n_rows,
            n_weights=n_weights,
            exprs_per_weight=n_exprs,
            cols_per_weight=3 + 2 * gini,
        )

        parts = {}
        for batch_start in range(0, n_weights, col_batch_size):
            batch_weights = weight_list[batch_start : batch_start + col_batch_size]
            rows = sorted_column.rows(df_polars, batch_weights)
            if quantiles:
                table = sorted_column.run_sums(rows, len(batch_weights))
            for modifier, v in variants.items():
                keep = keeps[modifier]
                if len(v["quantiles"]) and quantile_interpolated:
                    wide = bins[modifier].quantiles(
                        table,
                        keep,
                        column=column,
                        by_cols=by_cols,
                        modifier=modifier,
                        quantiles=v["quantiles"],
                        interval=interpolated_interval,
                        n_weights=len(batch_weights),
                        batch_start=batch_start,
                    )
                    parts.setdefault((modifier, "q"), []).append(
                        _stack_wide(wide, by_cols, replicate_name)
                    )
                elif len(v["quantiles"]):
                    wide = _quantiles_from_runs(
                        _runs_kept(table, keep, sorted_column.sort_cols[0]),
                        column=column,
                        by_cols=by_cols,
                        modifier=modifier,
                        quantiles=v["quantiles"],
                        n_weights=len(batch_weights),
                        batch_start=batch_start,
                    )
                    parts.setdefault((modifier, "q"), []).append(
                        _stack_wide(wide, by_cols, replicate_name)
                    )
                if v["gini"]:
                    wide = _gini_from_rows(
                        _runs_kept(rows, keep_rows[modifier], sorted_column.sort_cols[0]),
                        column=column,
                        by_cols=by_cols,
                        modifier=modifier,
                        n_weights=len(batch_weights),
                        batch_start=batch_start,
                        censor_at_zero=censor_at_zero,
                    )
                    parts.setdefault((modifier, "g"), []).append(
                        _stack_wide(wide, by_cols, replicate_name)
                    )
        tables.extend(pl.concat(p, how="vertical") for p in parts.values())

    #   Every stat's table for every replicate, joined on the by-groups and
    #       replicate (with no by-groups, one row per replicate in replicate
    #       order in each)
    out = tables[0]
    for table in tables[1:]:
        if len(by_cols):
            out = join_wrapper(
                out, table, on=by_cols + [replicate_name], how="full", nulls_equal=True
            )
        else:
            out = concat_wrapper([out, table.drop(replicate_name)], how="horizontal")

    if stacked:
        return out
    return _split_replicates(out, n_weights, replicate_name)


def _batched_quantiles_wide(
    df,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int | None = None,
    stacked: bool = False,
    replicate_name: str = "___replicate___",
):
    """Quantiles for every weight - see _batched_sorted_stats."""
    return _batched_sorted_stats(
        df,
        quantile_stats=column_stats,
        gini_stats=None,
        by_cols=by_cols,
        weight_list=weight_list,
        batch_size=batch_size,
        stacked=stacked,
        replicate_name=replicate_name,
    )


def _batched_quantiles_interpolated(
    df,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int | None = None,
    interpolated_interval: int = 2500,
    drb_safe_n_bin: int = 10,
    stacked: bool = False,
    replicate_name: str = "___replicate___",
):
    """
    Census-style interpolated quantiles (calculate_by's
    quantile_interpolated=True) for every weight - see
    _batched_sorted_stats and _InterpolatedBins.
    """
    return _batched_sorted_stats(
        df,
        quantile_stats=column_stats,
        gini_stats=None,
        by_cols=by_cols,
        weight_list=weight_list,
        batch_size=batch_size,
        quantile_interpolated=True,
        interpolated_interval=interpolated_interval,
        drb_safe_n_bin=drb_safe_n_bin,
        stacked=stacked,
        replicate_name=replicate_name,
    )


def _batched_gini(
    df,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int | None = None,
    censor_at_zero: bool = True,
    stacked: bool = False,
    replicate_name: str = "___replicate___",
):
    """
    Gini for every weight (calculate_by's gini, _custom_stat_by + _gini) -
    see _batched_sorted_stats and _gini_from_rows.
    """
    return _batched_sorted_stats(
        df,
        quantile_stats=None,
        gini_stats=column_stats,
        by_cols=by_cols,
        weight_list=weight_list,
        batch_size=batch_size,
        censor_at_zero=censor_at_zero,
        stacked=stacked,
        replicate_name=replicate_name,
    )


##########################################################
##########################################################
#   Batched replicate-weight computation - END
##########################################################
##########################################################
