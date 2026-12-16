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
    columns_from_list,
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
                for df_joini in df_join:
                    df_byi = join_wrapper(df_byi, df_joini, on=byi, how="full").sort(
                        byi
                    )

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
        for bynamei, byi in by_for_loop.items():
            for coli in list(column_stats.keys()):
                cols_thesevars = columns_from_list(df_out[bynamei], f"{coli}_*")

                if len(cols_thesevars) == 1:
                    df_out[bynamei] = (
                        nw.from_native(df_out[bynamei])
                        .rename({cols_thesevars[0]: coli})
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
    column: str = "", statistic: str = "", weight: str = ""
) -> _ColumnStatInformation:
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

    c_filter = _summary_by_modifier_filter(column_original, modifier, weight)

    arguments = {
        "column": column_original,
        "c_filter": c_filter,
        "weight": weight,
        "suffix": suffix,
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
        statout = nw.col(column).first()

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
        quantile = float(statistic.replace("q", "").replace("p", "")) / 100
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
    column: str, modifier: str, weight: str = ""
) -> nw.Expr:
    c_filter = None
    if modifier == "not0":
        c_filter = nw.col(column) != 0
    elif modifier == "notmissing":
        c_filter = ~nw.col(column).is_null()
    elif modifier == "missing":
        c_filter = nw.col(column).is_null()
    elif modifier == "is0":
        c_filter = nw.col(column) == 0

    if weight != "":
        c_weight = (nw.col(weight) != 0) & ~(nw.col(weight).is_null())

        if c_filter is None:
            c_filter = c_weight
        else:
            c_filter = c_filter & c_weight

    if c_filter is not None:
        c_filter = c_filter.cast(nw.Int8)

    return c_filter


def _mean(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = ""
) -> nw.Expr:
    c_col = nw.col(column)
    if weight != "":
        c_weight = nw.col(weight)
        #   c_filter can be None (no filter) - the weighted branch used to
        #   multiply by it unconditionally, so unlike the unweighted branch
        #   below it had no None case and produced NaN whenever weight was
        #   set with no filter. nw.lit(1) makes it a no-op multiplier.
        c_filter_w = c_filter if c_filter is not None else nw.lit(1)
        statout = (c_filter_w * c_col * c_weight).sum() / (
            c_filter_w * (~c_col.is_null()).cast(nw.Int8) * c_weight
        ).sum()
    else:
        if c_filter is not None:
            statout = (c_col * c_filter).sum() / c_filter.sum()
        else:
            statout = (c_col).mean()

    return statout


def _sum(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = ""
) -> nw.Expr:
    c_col = nw.col(column)
    if weight != "":
        c_weight = nw.col(weight)
        c_filter_w = c_filter if c_filter is not None else nw.lit(1)
        statout = (c_filter_w * c_col * c_weight).sum()
    else:
        if c_filter is not None:
            statout = (c_col * c_filter).sum()
        else:
            statout = (c_col).sum()

    return statout


def _count(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = ""
) -> nw.Expr:
    if weight != "":
        c_weight = nw.col(weight)
        c_filter_w = c_filter if c_filter is not None else nw.lit(1)
        statout = (c_filter_w * c_weight).sum()
    else:
        if c_filter is not None:
            statout = c_filter.sum()
        else:
            statout = nw.len()

    return statout


def _rawcount(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = ""
) -> nw.Expr:
    return _count(column=column, c_filter=c_filter, suffix=suffix)


def _share(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = ""
) -> nw.Expr:
    if weight != "":
        c_weight = nw.col(weight)
        c_filter_w = c_filter if c_filter is not None else nw.lit(1)
        statout = (c_filter_w * c_weight).sum() / c_weight.sum()
    else:
        if c_filter is not None:
            statout = c_filter.sum() / nw.len()
        else:
            statout = nw.len()

    return statout


def _rawshare(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = ""
) -> nw.Expr:
    return _share(column=column, c_filter=c_filter, suffix=suffix)


def _var(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = ""
) -> nw.Expr:
    c_col = nw.col(column)
    if weight != "":
        c_weight = nw.col(weight)
        c_filter_w = c_filter if c_filter is not None else nw.lit(1)
        c_mean = _mean(column=column, c_filter=c_filter, weight=weight, suffix=suffix)
        c_n = _rawcount(column=column, c_filter=c_filter, weight=weight, suffix=suffix)
        num = (c_weight * c_filter_w * ((c_col - c_mean) ** 2)).sum()
        denom = ((c_n - 1) / c_n) * (c_filter_w * c_weight).sum()

        statout = num / denom
    else:
        if c_filter is not None:
            statout = (
                nw.when(c_filter.cast(nw.Boolean)).then(c_col).otherwise(nw.lit(None))
            ).var()
        else:
            statout = c_col.var()

    return statout


def _std(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = ""
) -> nw.Expr:
    statout = (
        _var(column=column, c_filter=c_filter, weight=weight, suffix=suffix) ** 0.5
    )

    return statout


def _max(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = ""
) -> nw.Expr:
    c_col = nw.col(column)
    if c_filter is not None:
        statout = (
            nw.when(c_filter.cast(nw.Boolean)).then(c_col).otherwise(nw.lit(None))
        ).max()
    else:
        statout = c_col.max()

    return statout


def _min(
    column: str, c_filter: nw.Expr | None, weight: str = "", suffix: str = ""
) -> nw.Expr:
    c_col = nw.col(column)
    if c_filter is not None:
        statout = (
            nw.when(c_filter.cast(nw.Boolean)).then(c_col).otherwise(nw.lit(None))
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

        while smallest_bin < drb_safe_n_bin:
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
            float(resolved.replace("q", "").replace("p", ""))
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
#   Long rows x columns per batch (~200MB of 8-byte values)
_LONG_BATCH_CELLS = 25_000_000


def _long_batch_size(n_rows: int, n_cols: int, n_weights: int) -> int:
    """Replicate weights per batch, keeping each batch's long table near _LONG_BATCH_CELLS."""
    per_weight = max(1, n_rows * (n_cols + 2))
    return max(1, min(n_weights, _LONG_BATCH_CELLS // per_weight))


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
    if df_polars.height * len(weight_list) <= _LONG_MAX_ROWS:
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
    if df_polars.height * len(weight_list) <= _LONG_MAX_ROWS:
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
        batch_size=batch_size or _default_batch_size(column_stats, len(weight_list)),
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
    columns).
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

    ndf = nw.from_native(df_polars).lazy()
    results = {}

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
                        column=coli, statistic=stati, weight=weight_col
                    )
                    if info.stat_expr is not None:
                        out_col = f"{info.output_name}___rep{r}"
                        exprs.append(info.stat_expr.alias(out_col))
                        if info.modifier == "share":
                            denom_col = f"__share_denom__{out_col}"
                            share_exprs.append(info.stat_expr.alias(denom_col))
                            share_pairs.append((out_col, denom_col))

        if len(by_cols):
            wide = ndf.group_by(by_cols).agg(exprs).collect()
        else:
            wide = ndf.select(exprs).collect()

        if len(share_exprs):
            denoms = ndf.select(share_exprs).collect()
            wide = wide.with_columns(
                [
                    (nw.col(out_col) / nw.lit(denoms[0, denom_col])).alias(out_col)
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
        wide = wide.with_columns(cs.numeric().fill_nan(None))

        for offset, weight_col in enumerate(batch_weights):
            r = batch_start + offset
            suffix = f"___rep{r}"
            rep_cols = [c for c in wide.columns if c.endswith(suffix)]
            rename = {c: c[: -len(suffix)] for c in rep_cols}
            results[r] = wide.select(by_cols + rep_cols).rename(rename).to_native()

    return results


def _batched_gini(
    df,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int,
    censor_at_zero: bool = True,
):
    """
    Batched replacement for calculate_by's gini path (_custom_stat_by +
    _gini). Today's per-column/per-by-group/per-replicate implementation
    stacks two Python loops (one over every unique by-group value, one over
    replicates); this vectorizes both away via one shared
    .over(by, order_by=variable) pass per batch, matching the pattern
    _quantiles_actual already uses for its own cumulative-weight step.

    column_stats here must only contain "gini". Returns
    {replicate_index: single-replicate output table} shaped like
    _custom_stat_by's output (by_cols + "{col}_gini" columns).
    """
    gini_columns = list(column_stats.keys())
    if not len(gini_columns):
        return {}

    nw_type = NarwhalsType(df)
    df_polars = nw_type.to_polars()
    ndf_base = nw.from_native(df_polars).lazy()

    results = {}

    for coli in gini_columns:
        (_, modifier, coli_original) = _check_special_modifiers(coli)

        c_keep_condition = ~nw.col(coli_original).is_null()
        if modifier == "not0":
            c_keep_condition = c_keep_condition & (nw.col(coli_original) != 0)

        if censor_at_zero:
            c_income = nw.col(coli_original) * (nw.col(coli_original) > 0).cast(
                nw.Float64
            )
        else:
            c_income = nw.col(coli_original)

        for batch_start in range(0, len(weight_list), batch_size):
            batch_weights = weight_list[batch_start : batch_start + batch_size]

            ndf = ndf_base.filter(c_keep_condition)

            with_cols = []
            for offset, weight_col in enumerate(batch_weights):
                r = batch_start + offset
                c_weight = nw.col(weight_col)
                if len(by_cols):
                    normalized = (c_weight / c_weight.sum().over(by_cols)).alias(
                        f"___cw{r}"
                    )
                else:
                    normalized = (c_weight / c_weight.sum()).alias(f"___cw{r}")
                with_cols.append(normalized)
            ndf = ndf.with_columns(with_cols)

            swt_cols = []
            for offset, weight_col in enumerate(batch_weights):
                r = batch_start + offset
                cw = nw.col(f"___cw{r}")
                if len(by_cols):
                    swt = (
                        cw.cum_sum()
                        .over(by_cols, order_by=coli_original)
                        .alias(f"___swt{r}")
                    )
                else:
                    swt = cw.cum_sum().over(order_by=coli_original).alias(f"___swt{r}")
                swt_cols.append(swt)
            ndf = ndf.with_columns(swt_cols)

            agg_exprs = []
            for offset, weight_col in enumerate(batch_weights):
                r = batch_start + offset
                cw = nw.col(f"___cw{r}")
                swt = nw.col(f"___swt{r}")
                agg_exprs.append((cw * c_income).sum().alias(f"swtey___rep{r}"))
                agg_exprs.append(((cw**2) * c_income).sum().alias(f"swt2ey___rep{r}"))
                agg_exprs.append((swt * cw * c_income).sum().alias(f"swteycw___rep{r}"))
                agg_exprs.append(swt.max().alias(f"swt___rep{r}"))

            if len(by_cols):
                wide = ndf.group_by(by_cols).agg(agg_exprs).collect()
            else:
                wide = ndf.select(agg_exprs).collect()

            for offset, weight_col in enumerate(batch_weights):
                r = batch_start + offset
                gini_expr = (
                    (2 * nw.col(f"swteycw___rep{r}") - nw.col(f"swt2ey___rep{r}"))
                    / (nw.col(f"swt___rep{r}") * nw.col(f"swtey___rep{r}"))
                    - 1
                ).alias(
                    f"{coli_original}_{stat_suffix(statistic='gini', modifier=modifier)}"
                )

                #   Matches calculate_by's fill_missing(..., value=None)
                #   cleanup - a degenerate all-zero (post-censoring) income
                #   by-group divides by zero and would otherwise leave raw
                #   NaN instead of null, which can poison the downstream
                #   replicate-variance sum.
                out = (
                    wide.select(by_cols + [gini_expr])
                    .with_columns(cs.numeric().fill_nan(None))
                    .to_native()
                )
                if r not in results:
                    results[r] = out
                else:
                    results[r] = (
                        join_wrapper(results[r], out, on=by_cols, how="full")
                        if len(by_cols)
                        else concat_wrapper([results[r], out], how="horizontal")
                    )

    return results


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
            resolved = stati
            if resolved == "median":
                resolved = "q50"
            q = float(resolved.replace("q", "").replace("p", "")) / 100
            quantiles.append((stati, q))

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


def _batched_quantiles_wide(
    df,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int,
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

    column_stats here must only contain quantile/median stats. Returns
    {replicate_index: single-replicate output table} shaped like
    _quantiles_actual's output (by_cols + "{col}_{suffix}" columns).
    """
    nw_type = NarwhalsType(df)
    df_polars = nw_type.to_polars()
    ndf_base = nw.from_native(df_polars).lazy()

    results = {}

    for coli, stats_list in column_stats.items():
        (_, modifier, coli_original) = _check_special_modifiers(coli)

        quantiles = []
        for stati in stats_list:
            resolved = stati
            if resolved == "median":
                resolved = "q50"
            q = float(resolved.replace("q", "").replace("p", "")) / 100
            quantiles.append((stati, q))

        c_keep_condition = ~nw.col(coli_original).is_null()
        if modifier == "not0":
            c_keep_condition = c_keep_condition & (nw.col(coli_original) != 0)

        sort_cols = by_cols + [coli_original]

        for batch_start in range(0, len(weight_list), batch_size):
            batch_weights = weight_list[batch_start : batch_start + batch_size]

            sum_exprs = [
                nw.col(weight_col).sum().alias(f"__wsum{offset}")
                for offset, weight_col in enumerate(batch_weights)
            ]
            grouped = (
                ndf_base.filter(c_keep_condition)
                .group_by(sort_cols)
                .agg(sum_exprs)
                .sort(sort_cols)
            )

            share_exprs = []
            for offset in range(len(batch_weights)):
                s = nw.col(f"__wsum{offset}")
                if len(by_cols):
                    share = (
                        s.cum_sum().over(by_cols, order_by=coli_original)
                        / s.sum().over(by_cols)
                    ).alias(f"__share{offset}")
                else:
                    #   Over a constant partition rather than s.sum():
                    #       divided by a scalar, polars multiplies by its
                    #       reciprocal, which puts a share of exactly q
                    #       (unit weights, n*q whole) just below q
                    share = (
                        s.cum_sum().over(_ALL_ROWS, order_by=coli_original)
                        / s.sum().over(_ALL_ROWS)
                    ).alias(f"__share{offset}")
                share_exprs.append(share)
            if not len(by_cols):
                grouped = grouped.with_columns(nw.lit(0).alias(_ALL_ROWS))
            grouped = grouped.with_columns(share_exprs)

            agg_exprs = []
            for offset, weight_col in enumerate(batch_weights):
                r = batch_start + offset
                share_col = nw.col(f"__share{offset}")
                for stati, q in quantiles:
                    suffix = stat_suffix(
                        statistic=("median" if stati == "median" else stati),
                        modifier=modifier,
                    )
                    masked = (
                        nw.when(share_col >= q)
                        .then(nw.col(coli_original))
                        .otherwise(None)
                        .min()
                    )
                    agg_exprs.append(masked.alias(f"{coli_original}_{suffix}___rep{r}"))

            if len(by_cols):
                wide = grouped.group_by(by_cols).agg(agg_exprs).collect()
            else:
                wide = grouped.select(agg_exprs).collect()

            for offset, weight_col in enumerate(batch_weights):
                r = batch_start + offset
                suffix_tag = f"___rep{r}"
                rep_cols = [c for c in wide.columns if c.endswith(suffix_tag)]
                rename = {c: c[: -len(suffix_tag)] for c in rep_cols}
                out = wide.select(by_cols + rep_cols).rename(rename).to_native()

                if r not in results:
                    results[r] = out
                else:
                    results[r] = (
                        join_wrapper(results[r], out, on=by_cols, how="full")
                        if len(by_cols)
                        else concat_wrapper([results[r], out], how="horizontal")
                    )

    return results


def _batched_quantiles_interpolated(
    df,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int,
    interpolated_interval: int = 2500,
    drb_safe_n_bin: int = 10,
):
    """
    Batched replacement for calculate_by's Census-style interpolated
    quantile path (_quantiles / _quantiles_interpolated,
    quantile_interpolated=True).

    The bin-merge decision (which small bins get folded forward for
    disclosure safety) depends only on row counts, never on weight, so it's
    computed once via _quantile_interpolated_bin_keys and shared across
    every replicate in every batch - each batch only needs to (re)compute
    per-bin weight sums for its own replicates, then roll those up to the
    shared surviving bins via a join against the small bin-keys table
    (never against the full microdata a second time). From there the
    cumulative share and interpolation follow the same filter+min/max
    pattern already validated for _batched_quantiles, generalized to the
    two bracketing bins/shares the linear-interpolation formula needs.

    column_stats here must only contain quantile/median stats. Returns
    {replicate_index: single-replicate output table} shaped like
    _quantiles_interpolated's output (by_cols + "{col}_{suffix}" columns).
    """
    if not len(column_stats):
        return {}

    nw_type = NarwhalsType(df)
    df_polars = nw_type.to_polars()
    ndf_base = nw.from_native(df_polars).lazy()

    results = {}

    for coli, stats_list in column_stats.items():
        (_, modifier, coli_original) = _check_special_modifiers(coli)

        quantiles = []
        for stati in stats_list:
            resolved = stati
            if resolved == "median":
                resolved = "q50"
            q = float(resolved.replace("q", "").replace("p", "")) / 100
            quantiles.append((stati, q))

        bin_col = f"__{coli}_bin"
        c_col = nw.col(coli_original)
        with_floor = 1 + (c_col // interpolated_interval)
        if modifier == "not0":
            binned_expr = nw.when(c_col != 0).then(with_floor).otherwise(nw.lit(None))
        else:
            binned_expr = with_floor

        sorted_bin = by_cols + [bin_col]
        df_binned_full = ndf_base.with_columns(binned_expr.alias(bin_col)).filter(
            ~nw.col(bin_col).is_null()
        )

        #   Replicate-independent: row counts per original bin determine
        #   the surviving (merged) bin keys, shared across every batch.
        df_counts = (
            df_binned_full.group_by(sorted_bin)
            .agg(nw.len().alias("___n_in_bin"))
            .sort(sorted_bin)
            .collect()
        )
        survivor_keys = _quantile_interpolated_bin_keys(
            df_binned=df_counts,
            sorted_coli=sorted_bin,
            by=by_cols,
            coli=bin_col,
            drb_safe_n_bin=drb_safe_n_bin,
        )

        for batch_start in range(0, len(weight_list), batch_size):
            batch_weights = weight_list[batch_start : batch_start + batch_size]

            sum_exprs = [
                nw.col(weight_col).sum().alias(f"__wsum{offset}")
                for offset, weight_col in enumerate(batch_weights)
            ]
            df_grouped = (
                df_binned_full.group_by(sorted_bin).agg(sum_exprs).sort(sorted_bin)
            )

            #   Cumulative share must be computed on the FULL per-original-
            #   bin table before rolling up to the merged survivor bins -
            #   a bin that gets merged away still contributed its weight to
            #   every cumulative value at or after it, and (as with the row
            #   counts in _quantile_interpolated_bin_keys) dropping it
            #   afterward doesn't change the cumulative value already
            #   recorded at surviving rows. Summing per bin and joining to
            #   survivor keys FIRST, then cumsum-ing only the survivors,
            #   would silently discard every merged-away bin's weight.
            share_exprs = []
            for offset in range(len(batch_weights)):
                s = nw.col(f"__wsum{offset}")
                if len(by_cols):
                    share = (
                        s.cum_sum().over(by_cols, order_by=bin_col)
                        / s.sum().over(by_cols)
                    ).alias(f"__share{offset}")
                else:
                    share = (s.cum_sum().over(order_by=bin_col) / s.sum()).alias(
                        f"__share{offset}"
                    )
                share_exprs.append(share)
            df_grouped = df_grouped.with_columns(share_exprs).collect()

            #   Roll the already-cumulative shares up to the shared
            #   surviving bins - a join against the small bin-keys table,
            #   never against the full microdata.
            share_cols = [f"__share{offset}" for offset in range(len(batch_weights))]
            df_coli_batch = survivor_keys.join(
                df_grouped.select(sorted_bin + share_cols),
                on=sorted_bin,
                how="left",
            ).with_columns([nw.col(c).fill_null(nw.lit(0.0)) for c in share_cols])
            ndf_batch = nw.from_native(df_coli_batch).lazy()

            agg_exprs = []
            for offset, weight_col in enumerate(batch_weights):
                r = batch_start + offset
                share_col = nw.col(f"__share{offset}")
                bin_col_expr = nw.col(bin_col)
                for stati, q in quantiles:
                    suffix = stat_suffix(
                        statistic=("median" if stati == "median" else stati),
                        modifier=modifier,
                    )
                    w_above = (
                        nw.when(share_col >= q).then(share_col).otherwise(None).min()
                    )
                    y_above = (
                        nw.when(share_col >= q).then(bin_col_expr).otherwise(None).min()
                    )
                    w_below = (
                        nw.when(share_col < q).then(share_col).otherwise(None).max()
                    )
                    y_below = (
                        nw.when(share_col < q).then(bin_col_expr).otherwise(None).max()
                    )

                    w_gap = nw.lit(q) - w_below
                    y_interval = y_above - y_below
                    w_interval = w_above - w_below
                    val = (
                        y_below + (w_gap / w_interval) * y_interval
                    ) * interpolated_interval

                    agg_exprs.append(val.alias(f"{coli_original}_{suffix}___rep{r}"))

            if len(by_cols):
                wide = ndf_batch.group_by(by_cols).agg(agg_exprs).collect()
            else:
                wide = ndf_batch.select(agg_exprs).collect()

            for offset, weight_col in enumerate(batch_weights):
                r = batch_start + offset
                suffix_tag = f"___rep{r}"
                rep_cols = [c for c in wide.columns if c.endswith(suffix_tag)]
                rename = {c: c[: -len(suffix_tag)] for c in rep_cols}
                out = wide.select(by_cols + rep_cols).rename(rename).to_native()

                if r not in results:
                    results[r] = out
                else:
                    results[r] = (
                        join_wrapper(results[r], out, on=by_cols, how="full")
                        if len(by_cols)
                        else concat_wrapper([results[r], out], how="horizontal")
                    )

    return results


##########################################################
##########################################################
#   Batched replicate-weight computation - END
##########################################################
##########################################################
