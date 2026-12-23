from __future__ import annotations
from typing import Callable


import logging
from copy import deepcopy, copy
import math
import scipy
import narwhals as nw
from narwhals.typing import IntoFrameT

import polars as pl

from .rounding import Rounding
from .statistics import Statistics
from ._long_format import estimates_long
from .replicates import (
    Replicates,
    ReplicateStats,
    print_se_table,
    select_columns,
    replicates_ses_from_function,
    ses_from_replicates,
    _replicates_ses_batched,
)
from .basic_calculations import _is_batchable_stat

from .comparisons import (
    ComparisonItem,
    statistical_comparison_item,
    compare,
    process_compare_lists,
)

from ..utilities.dataframe import (
    join_wrapper,
    join_list,
    concat_wrapper,
    NarwhalsType,
    safe_sum_cast,
    safe_columns,
    safe_upcast_list,
    upcast_uint_to_int,
    drop_if_exists,
    columns_from_list,
)
from ..utilities.inputs import list_input
from ..utilities.compress import compress_df
from ..utilities.rounding import drb_round_table
from ..serializable import Serializable
from ..orchestration.utilities import CallInputs
from .. import logger


def _delegate_attribute(delegate: Callable, name: str, default=None):
    """
    A marker attribute on from_function's delegate (tabulate sets
    `missing_cells_are_zero`), looking through
    functools.partial and functools.wraps wrappers.
    """
    seen = set()
    while delegate is not None and id(delegate) not in seen:
        seen.add(id(delegate))
        value = getattr(delegate, name, None)
        if value is not None:
            return value
        delegate = getattr(delegate, "func", None) or getattr(
            delegate, "__wrapped__", None
        )
    return default


def _delegate_ses_missing_label(delegate: Callable) -> str | None:
    """
    tabulate's ses_missing_label, if the delegate is tabulate itself or a
    functools.partial of it that doesn't already bind missing_label. Not
    through a functools.wraps wrapper (wraps copies the attribute, but the
    wrapper may not accept a missing_label argument).
    """
    seen = set()
    while delegate is not None and id(delegate) not in seen:
        seen.add(id(delegate))
        if "missing_label" in (getattr(delegate, "keywords", None) or {}):
            return None
        inner = getattr(delegate, "func", None)
        if inner is None:
            break
        delegate = inner

    if delegate is None or getattr(delegate, "__wrapped__", None) is not None:
        return None
    return getattr(delegate, "ses_missing_label", None)


def _restrict_vcov_to_terms(
    df_vcov: pl.DataFrame, index_cols: list[str], surviving_terms: pl.DataFrame
) -> tuple[pl.DataFrame, str]:
    """
    df_vcov's rows restricted to term-pairs where BOTH sides survive
    (are present in surviving_terms - e.g. after compare()'s own row
    join, in case either object had terms the other didn't) - returns
    (restricted df_vcov, its own value column name, whatever it's
    called).
    """
    id1_cols = [f"{c}_1" for c in index_cols]
    id2_cols = [f"{c}_2" for c in index_cols]
    value_col = next(c for c in df_vcov.columns if c not in id1_cols + id2_cols)

    keep1 = surviving_terms.rename({c: f"{c}_1" for c in index_cols})
    keep2 = surviving_terms.rename({c: f"{c}_2" for c in index_cols})

    restricted = (
        df_vcov.join(keep1, on=id1_cols, how="inner", nulls_equal=True)
        .join(keep2, on=id2_cols, how="inner", nulls_equal=True)
        .select(id1_cols + id2_cols + [value_col])
    )
    return restricted, value_col


def _difference_vcov(
    vcov1: pl.DataFrame,
    vcov2: pl.DataFrame | None,
    index_cols: list[str],
    surviving_terms: pl.DataFrame,
    value_col_name: str,
    same_object: bool,
) -> pl.DataFrame:
    """
    Vcov(b-a) = Vcov(a) + Vcov(b) under independence between the two
    objects being compared (still assumed - there's no cross-object
    covariance available without more information than either side has
    on its own) - this keeps each side's OWN term-by-term covariance
    (e.g. Cov(x1,x2) within one fit) instead of discarding it, so a
    later .compare() on two rows of *this* result still gets a correct
    joint SE. Exact self-comparison (same_object=True) is trivially all
    zero instead - both operands are identical, so every entry of
    Vcov(a-a) is exactly 0, not the (wrongly) nonzero sum this formula
    would otherwise give from adding a vcov to itself.
    """
    id1_cols = [f"{c}_1" for c in index_cols]
    id2_cols = [f"{c}_2" for c in index_cols]

    v1, v1_value_col = _restrict_vcov_to_terms(vcov1, index_cols, surviving_terms)
    v1 = v1.rename({v1_value_col: "___v1___"})

    if same_object:
        return v1.with_columns(
            (pl.col("___v1___") * 0.0).alias(value_col_name)
        ).select(id1_cols + id2_cols + [value_col_name])

    v2, v2_value_col = _restrict_vcov_to_terms(vcov2, index_cols, surviving_terms)
    v2 = v2.rename({v2_value_col: "___v2___"})
    return (
        v1.join(v2, on=id1_cols + id2_cols, how="inner", nulls_equal=True)
        .with_columns((pl.col("___v1___") + pl.col("___v2___")).alias(value_col_name))
        .select(id1_cols + id2_cols + [value_col_name])
    )


def _vcov_diagonal_se(
    df_vcov: pl.DataFrame, index_cols: list[str], value_col_name: str
) -> pl.DataFrame:
    """{index_cols: term, value_col_name: se} from a vcov's own diagonal (term_1 == term_2) - se = sqrt(variance)."""
    diag_expr = pl.all_horizontal(
        [pl.col(f"{c}_1") == pl.col(f"{c}_2") for c in index_cols]
    )
    diag = df_vcov.filter(diag_expr)
    return diag.select(
        [pl.col(f"{c}_1").alias(c) for c in index_cols]
        + [pl.col(value_col_name).sqrt().alias(value_col_name)]
    )


class StatCalculator(Serializable):
    """
    A comprehensive class for calculating statistical estimates with optional replicate weights.

    StatCalculator provides a unified interface for computing various statistics on datasets,
    with support for weighted calculations, replicate weight standard errors, grouping,
    and comparison operations. It handles both simple estimates and complex bootstrap
    or replicate weight variance estimation.

    The class supports:
    - Multiple statistics calculated simultaneously
    - Weighted and unweighted estimates
    - Replicate weight and bootstrap standard errors
    - Grouping/stratification via by
    - Automatic disclosure avoidance rounding (which can be disabled)
    - Comparison operations between sets of estimate

    Parameters
    ----------
    df : IntoFrameT
        A narwhals-compliant dataframe
    statistics : list[Statistics]|Statistics|None, optional
        Statistics object(s) defining what columns and statistics to calculate.
        Each Statistics object specifies variables and statistical measures.
        Default is None.
    weight : str, optional
        Column name for survey weights if weighted estimates are desired.
        Default is "" (unweighted).
    scale_wgts_to : float, optional
        Value to scale weights to sum to (proportional adjustment).
        Default is 0.0 (no scaling).
    replicates : Replicates|None, optional
        Replicates object for calculating replicate weight standard errors.
        Generates weight lists from stub names and counts. Default is None.
    by : dict[str,list[str]]|list|None, optional
        Dictionary defining grouping variables for stratified estimates.
        Keys are group names, values are lists of grouping variables.
        Example: {"state":["st"], "county":["st","cty"]}. Default is None.
    display : bool, optional
        Whether to print results to log automatically. Default is True.
    display_all_vars : bool, optional
        Print all variables or truncate display. Default is True.
    display_max_vars : int, optional
        Maximum variables to display when display_all_vars=False. Default is 20.
    round_output : bool|int, optional
        Apply rounding to output (True for DRB rules, int for sig digits).
        Default is True.
    calculate : bool, optional
        Internal parameter - whether to run calculations immediately.
        Default is True.

    Attributes
    ----------
    df_estimates : IntoFrameT, narwhals compliant dataframe
        Main estimates dataframe with calculated statistics.
    df_ses : IntoFrameT, narwhals compliant dataframe
        Standard errors dataframe (populated when replicates are used).
    df_replicates : IntoFrameT, narwhals compliant dataframe
        Full replicate estimates for additional analysis.
    variable_ids : list[str]
        Column names that identify unique estimates/variables.
    summarize_vars : list[str]
        All grouping variables from by (flattened).
    bootstrap : bool
        Whether bootstrap standard errors are to be
        calculated, as opposed to replicate weights.

    Examples
    --------
    Basic usage with simple statistics:

    >>> from survey_kit.statistics.statistics import Statistics
    >>> stats = Statistics(columns=["income", "age"], statistics=["mean", "median"])
    >>> sc = StatCalculator(df=my_data, statistics=stats, weight="survey_wgt")
    >>> sc.print()

    With replicate weights for standard errors:

    >>> from survey_kit.statistics.replicates import Replicates
    >>> reps = Replicates(weight_stub="rep_wgt_", n_replicates=80)
    >>> sc = StatCalculator(df=my_data, statistics=stats, replicates=reps)
    >>> sc.print()  # Will show standard errors

    Grouped analysis:

    >>> calc = StatCalculator(
    ...     df=my_data,
    ...     statistics=stats,
    ...     by={"state": ["state_code"], "region": ["region_code"]}
    ... )

    Comparison between two sets of estimates:

    >>> sc_1 = StatCalculator(df=data1, statistics=stats)
    >>> sc_2 = StatCalculator(df=data2, statistics=stats)
    >>> comparison = sc_1.compare(sc_2)
    >>> comparison["difference"].print()
    """

    _save_suffix = "stats_calc"

    def __init__(
        self,
        df: IntoFrameT | None = None,
        statistics: list[Statistics] | Statistics | None = None,
        weight: str = "",
        scale_wgts_to: float = 0.0,
        replicates: Replicates | None = None,
        by: dict[str, list[str]] | list | None = None,
        display: bool = True,
        display_all_vars: bool = True,
        display_max_vars: int = 20,
        round_output: bool | int = False,
        allow_slow_pandas: bool = False,
        calculate: bool = True,
    ):
        if statistics is None:
            self.statistics = []
            calculate = False
        elif type(statistics) is Statistics:
            statistics = [statistics]

        self.df = df
        if statistics is not None:
            if type(statistics) is not list:
                statistics = [statistics]
        self.statistics = statistics
        self.weight = weight
        if by is not None:
            if len(by) == 0:
                by = None

        self.by = by
        self.display = display
        self.display_all_vars = display_all_vars
        self.display_max_vars = display_max_vars
        self.round_output = round_output
        self.summarize_vars = self._by_vars()
        self.rounding = Rounding(round_output=round_output, round_all=False)

        #   Default columns for variable name id
        self.variable_ids = ["Variable"]

        self.replicates = replicates
        self.scale_wgts_to = scale_wgts_to

        self.allow_slow_pandas = allow_slow_pandas

        #   See ReplicateStats.missing_cells_are_zero - set by from_function
        #       for count-type delegates like tabulate
        self.missing_cells_are_zero = False

        self.replicate_stats = ReplicateStats()
        if replicates is not None:
            self.replicate_stats.bootstrap = replicates.bootstrap

        #   The input's library, without a reference to the data itself,
        #       so the results can be returned in it
        self.nw_type = None
        if df is not None:
            nw_type = NarwhalsType(df)
            self.nw_type = NarwhalsType(
                is_narwhals=nw_type.is_narwhals,
                is_lazy=nw_type.is_lazy,
                backend=nw_type.backend,
            )

        if calculate:
            self._materialize_if_lazy()
            self._df_to_polars()
        self.scale_weights()

        if calculate:
            if self.replicates is None:
                self._calculate()
            else:
                self._calculate_replicates()

            self._results_to_input_backend()
            self.df = None

    def copy(self):
        #   A dict-copy of an object.__new__ instance, not
        #   StatCalculator(...) reconstructed from scratch - the latter
        #   silently discarded the actual subclass on every chainable
        #   method (filter/select/with_columns/sort/drop/rename/scale_by/
        #   pipe all start from self.copy()), since a subclass like
        #   AdapterStats has its own __init__ signature entirely
        #   (df_estimates/df_ses/... positional, no df=/statistics=/
        #   calculate= at all) that StatCalculator(...) can't be called
        #   with instead. object.__new__(type(self)) + copying __dict__
        #   preserves whatever the real class is without invoking any
        #   constructor at all.
        sc_copy = object.__new__(type(self))
        sc_copy.__dict__.update(self.__dict__)

        #   Independent copies of the mutable pieces, so mutating the
        #   copy (the whole point of calling this) can't reach back into
        #   self - matches what reconstructing via StatCalculator(...)
        #   used to do explicitly.
        sc_copy.statistics = copy(self.statistics)
        sc_copy.replicates = copy(self.replicates)
        sc_copy.by = copy(self.by)
        sc_copy.rounding = copy(self.rounding)
        sc_copy.replicate_stats = self.replicate_stats.copy()
        sc_copy.variable_ids = list(self.variable_ids)
        sc_copy.round_output = False

        return sc_copy

    @property
    def df_estimates(self):
        """
        IntoFrameT : Main estimates dataframe containing calculated statistics.

        This property provides access to the primary results table with all
        calculated statistics. Includes variable identifiers, grouping variables,
        and statistical estimates as columns.
        """
        return self.replicate_stats.df_estimates

    @df_estimates.setter
    def df_estimates(self, value):
        self.replicate_stats.df_estimates = value

    @property
    def df_ses(self):
        """
        IntoFrameT : Standard errors dataframe (when replicate weights are used).

        Contains standard error estimates for all statistics calculated using
        replicate weight methods. Has the same structure as df_estimates but
        with standard errors instead of point estimates. Only populated when
        replicates parameter is provided.
        """
        return self.replicate_stats.df_ses

    @df_ses.setter
    def df_ses(self, value):
        self.replicate_stats.df_ses = value

    @property
    def df_replicates(self):
        """
        IntoFrameT : Full replicate estimates dataframe.

        Contains individual estimates for each replicate weight, allowing for
        custom variance calculations or additional analysis. Includes all
        columns from df_estimates plus a replicate identifier column.
        Only populated when replicates parameter is provided.
        """
        return self.replicate_stats.df_replicates

    @df_replicates.setter
    def df_replicates(self, value):
        self.replicate_stats.df_replicates = value

    @property
    def bootstrap(self):
        return self.replicate_stats.bootstrap

    def _materialize_if_lazy(self) -> None:
        """
        Collect a lazy input once, up front. The calculation passes over
        the data many times (once or more per replicate weight), and a
        lazy plan would be re-run - re-reading files, re-doing joins - on
        every pass. Only the columns the calculation uses are collected,
        when they can be determined (not for a formula, or a Statistics
        with no columns, which use any column). The data stays a lazy
        frame on its original backend, now over in-memory data.
        """
        if self.df is None:
            return
        df_nw = nw.from_native(self.df)
        if not isinstance(df_nw, nw.LazyFrame):
            return

        nw_type = NarwhalsType(self.df)
        needed = self._needed_columns(df_nw)
        if needed is not None:
            df_nw = df_nw.select(needed)
        self.df = NarwhalsType.lazy(df_nw.collect(), nw_type).to_native()

    def _calculates_in_polars(self) -> bool:
        """
        Whether the calculation runs in Polars rather than on the input's
        own library. Every backend but pandas with allow_slow_pandas does:
        not every library can run every aggregation by group (pyarrow and
        DuckDB can't take a weighted mean in a group_by), and Polars is
        the fastest of them.
        """
        if self.nw_type is None or self.nw_type.backend == "polars":
            return False
        return not (self.nw_type.backend == "pandas" and self.allow_slow_pandas)

    def _df_to_polars(self) -> None:
        """Convert the (already materialized) input to Polars."""
        if self._calculates_in_polars():
            self.df = NarwhalsType(self.df).to_polars()

    def _results_to_input_backend(self) -> None:
        """Return the estimates, SEs and replicates in the input's library."""
        if self.nw_type is None or self.nw_type.backend == "polars":
            return

        for name in ["df_estimates", "df_ses", "df_replicates"]:
            dfi = getattr(self, name)
            if dfi is None:
                continue
            nw_typei = NarwhalsType(dfi)
            if nw_typei.backend == self.nw_type.backend:
                continue
            setattr(
                self,
                name,
                nw.from_native(
                    self.nw_type.from_polars(nw_typei.to_polars())
                ).to_native(),
            )

    def _needed_columns(self, df_nw: nw.LazyFrame) -> list[str] | None:
        """The columns the calculation reads, or None if any may be used."""
        cols = []
        for statsi in self.statistics:
            if statsi.formula != "" or not len(statsi.columns):
                return None
            cols.extend(columns_from_list(df=df_nw, columns=statsi.columns))
        cols.extend(self.summarize_vars)
        if self.weight != "":
            cols.append(self.weight)
        if self.replicates is not None:
            cols.extend(self.replicates.rep_list)
        return list(dict.fromkeys(cols))

    def _by_vars(self=None, by: dict | None = None) -> list[str]:
        """
        Just get a list of the variables to be used as indexes for
            summary stats (for a select statement)
        Returns
        -------
        list[str]
            A full list of all the indexes (with no duplicates)

        """

        if by is None:
            by = self.by

        summarize_list = []

        if by is not None:
            if type(by) is dict:
                for listi in by.values():
                    summarize_list.extend(listi)
            elif type(by) is list:
                for itemi in by:
                    if type(itemi) is list:
                        summarize_list.extend(itemi)
                    else:
                        summarize_list.append(itemi)

            summarize_list = list(dict.fromkeys(summarize_list))

        return summarize_list

    def _merge_statistics_tables(self, df_collected, dfi, keys_first: list[str] | None = None):
        """
        Merge one Statistics object's result table (dfi) into the tables
        collected so far: a full join on variable_ids + summarize_vars,
        coalescing statistic columns both have, keeping the original row
        order. Shared by _calculate() and the batched replicate path so
        both produce identical tables.

        keys_first: extra join keys that also lead the sort - the batched
        replicate path's replicate number, so every replicate's rows merge
        in one pass and keep the order each would have on its own.
        """
        keys_first = keys_first or []
        if df_collected is None:
            return dfi

        #   Merge as collected narwhals frames - calculate() returns
        #   native frames, and these result tables are small.
        result_lazy = isinstance(nw.from_native(df_collected), nw.LazyFrame)
        nw_type_out = NarwhalsType(df_collected)
        df_collected = nw.from_native(df_collected).lazy().collect()
        dfi = nw.from_native(dfi).lazy().collect()

        keys = self.variable_ids + self.summarize_vars + keys_first
        cols_prior = df_collected.drop(keys).columns
        cols_now = dfi.drop(keys).columns
        #   Order-preserving intersection - list(set(...)) would
        #   reorder based on Python's per-process string hash
        #   randomization, breaking determinism/replicability
        #   across runs even with a fixed seed.
        cols_match = [c for c in cols_prior if c in cols_now]

        n_rows = len(df_collected)
        df_collected = (
            join_wrapper(
                df=df_collected.with_row_index("__summary_index__"),
                df_to=dfi.with_row_index("__summary_index2__").with_columns(
                    nw.col("__summary_index2__") + n_rows
                ),
                on=keys,
                how="full",
                nulls_equal=True,
            )
            # df_collected = (
            #                     JoinFileList_Simple(
            #                         dflist=[
            #                                     df_collected.with_row_index("__summary_index__"),
            #                                     dfi.with_row_index("__summary_index2__",
            #                                                        offset=dfRowCount(df_collected)),
            #                                 ],
            #                         Join="outer",
            #                         JoinOn=self.variable_ids + self.summarize_vars,
            #                         join_nulls=True,
            #                         quietly=True
            #                     )
            .with_columns(
                nw.coalesce(
                    nw.col(["__summary_index__", "__summary_index2__"]).alias(
                        "__summary_index__"
                    )
                )
            )
            .sort(keys_first + self.summarize_vars + ["__summary_index__"])
            .drop(["__summary_index__", "__summary_index2__"])
        )

        if len(cols_match):
            #   Order-preserving difference - see the cols_match
            #   comment just above.
            cols_new = [c for c in cols_now if c not in cols_prior]
            cols_select = cols_prior + cols_new
            with_coalesce = [
                nw.coalesce(nw.col(coli, f"{coli}_right"))
                for coli in cols_match
            ]

            df_collected = df_collected.with_columns(with_coalesce).select(
                keys + cols_select
            )

        if result_lazy:
            df_collected = NarwhalsType.lazy(df_collected, nw_type_out)
        df_collected = df_collected.to_native()

        return df_collected

    def _calculate(self, weight: str | None = None, display: bool | None = None):
        """
        Parameters
        ----------
        weight : str|None, optional
            Programmer option, do not use. The default is None.
        display : bool|None, optional
            Display the results?. The default is None.

        Returns
        -------
        Calculate the estimates (no SEs).  Mostly should only be called internally
        Populates df_estimates

        """

        df_collected = None

        if weight is None:
            weight = self.weight

        for statsi in self.statistics:
            dfi = statsi.calculate(
                df=self.df,
                weight=weight,
                by=self.by,
                summarize_vars=self.summarize_vars,
                rounding=self.rounding,
                allow_slow_pandas=self.allow_slow_pandas,
            )

            df_collected = self._merge_statistics_tables(df_collected, dfi)

        self.df_estimates = df_collected

        if self.rounding.round_output:
            self.df_estimates = self.round_results()

        if display is None:
            display = self.display

        if display:
            self.print()

        return self.df_estimates

    def _calculate_replicates(self):
        """
        Calculate the estimates for each replicate weight

        Returns
        -------
        Populates df_estimates, df_ses and df_replicates

        """

        batched = self._try_calculate_replicates_batched()

        if batched is not None:
            (self.df_estimates, self.df_ses, self.df_replicates) = batched
            if self.rounding.round_output:
                self.df_estimates = self.round_results()
        else:
            replicate_se_return = replicates_ses_from_function(
                delegate=self._calculate,
                arguments={"display": False},
                join_on=self.variable_ids + self.summarize_vars,
                weights=self.replicates.rep_list,
                bootstrap=self.replicates.bootstrap,
            )

            self.df_estimates = replicate_se_return.df_estimates
            self.df_ses = replicate_se_return.df_ses
            self.df_replicates = replicate_se_return.df_replicates

        if self.rounding.round_output:
            self.df_ses = self.round_results(df=self.df_ses)

        if self.display:
            self.print()

    def _try_calculate_replicates_batched(self):
        """
        Fast path for replicate-weight SE computation: batches every
        replicate's calculate_by-equivalent computation into a handful of
        group_by/agg passes instead of one full pass per replicate weight.

        Applies when every requested stat is one _is_batchable_stat
        recognizes (simple reductions, quantile/median, gini - not the |share
        modifier's global cross-group denominator, and not any other
        unrecognized stat), across any number of Statistics objects and
        by-groupings: each (Statistics, by-grouping) pair is batched
        separately, each Statistics object's groupings are reshaped together
        exactly as Statistics.calculate() does, and the Statistics objects'
        tables are merged with the same _merge_statistics_tables() the
        per-replicate path's _calculate() uses. Returns None when any stat
        isn't batchable (or a batch reports it can't run), so the caller
        falls back to the fully general per-replicate loop unchanged.

        Returns
        -------
        tuple[IntoFrameT, IntoFrameT, IntoFrameT] | None
            (df_estimates, df_ses, df_replicates) if eligible, else None.
        """
        for stats_obj in self.statistics:
            for stati in stats_obj.stats:
                if _is_batchable_stat(stati) is None:
                    return None

        nw_type = NarwhalsType(self.df)

        replicate_name = "___replicate___"
        #   Every replicate's rows, merged across Statistics objects
        df_replicates = None
        for stats_obj in self.statistics:
            normalized_by = stats_obj._normalize_by(self.by)

            #   _resolve_summary_df/_build_column_stats/_reshape_summary_tables
            #   are normally only reached via calculate()'s @nw.narwhalify
            #   decorator, which wraps df into a narwhals-native object before
            #   the method body runs - called directly here, so wrap it first.
            (df_summary, cols_summary) = stats_obj._resolve_summary_df(
                df=nw.from_native(self.df),
                nw_type=nw_type,
                weight="",
                summarize_vars=self.summarize_vars,
            )
            #   weight="" above only affects whether a (single) weight column
            #   gets retained - irrelevant here since every replicate weight is
            #   attached explicitly next, once, shared across all replicates.
            df_summary = drop_if_exists(df_summary, self.replicates.rep_list)
            df_summary = concat_wrapper(
                [df_summary, nw.from_native(self.df).select(self.replicates.rep_list)],
                how="horizontal",
            )

            stats_dict = stats_obj._build_column_stats(
                df_summary=df_summary, cols_summary=cols_summary
            )

            #   {by_name: every replicate's summary table, stacked}
            tables_by_grouping = {}
            for by_name, by_cols in normalized_by.items():
                (stacked_table, ok) = _replicates_ses_batched(
                    df=df_summary,
                    column_stats=stats_dict,
                    by_cols=list_input(by_cols),
                    weight_list=self.replicates.rep_list,
                    batch_size=self.replicates.batch_size,
                    quantile_interpolated=stats_obj.quantile_interpolated,
                    quantile_interpolated_interval=stats_obj.quantile_interpolated_interval,
                    stacked=True,
                    replicate_name=replicate_name,
                )
                if not ok:
                    return None
                tables_by_grouping[by_name] = stacked_table

            #   Reshape every replicate at once: the replicate number is
            #       one more by-group key (the grouping with no by-groups
            #       is then grouped by it alone), and excluded from the
            #       rounding columns as the summarize_vars are
            (stats_headers, suffixes) = stats_obj._stats_headers_and_suffixes()
            reshaped = stats_obj._reshape_summary_tables(
                summary_tables=tables_by_grouping,
                by={
                    by_name: [replicate_name] + (list_input(by_cols) or [])
                    for by_name, by_cols in normalized_by.items()
                },
                cols_summary=cols_summary,
                nw_type=nw_type,
                summarize_vars=self.summarize_vars + [replicate_name],
                #   Records which columns are rounded (as _calculate's
                #       Statistics.calculate call does) - nothing is
                #       rounded here
                rounding=self.rounding,
                stats_headers=stats_headers,
                suffixes=suffixes,
            )
            df_replicates = self._merge_statistics_tables(
                df_replicates, reshaped, keys_first=[replicate_name]
            )

        join_on = self.variable_ids + self.summarize_vars

        #   calculate_by compresses each table it returns (by-group keys
        #       downcast to the smallest type that fits); compress the keys
        #       once across all replicates (the same by-groups in each)
        key_schema = {}
        if len(self.summarize_vars):
            key_schema = (
                nw.from_native(
                    compress_df(
                        nw.from_native(df_replicates)
                        .select(self.summarize_vars)
                        .lazy()
                        .collect()
                        .to_native(),
                        no_boolean=True,
                    )
                )
                .collect_schema()
            )

        #   Same layout as one table per replicate stacked in replicate
        #       order: keys, statistics, then the replicate number
        df_replicates = nw.from_native(df_replicates)
        df_replicates = (
            df_replicates.with_columns(
                [nw.col(c).cast(dtype) for c, dtype in key_schema.items()]
            )
            .select(
                [
                    c
                    for c in df_replicates.collect_schema().names()
                    if c != replicate_name
                ]
                + [replicate_name]
            )
            .to_native()
        )

        (df_estimates, df_ses) = ses_from_replicates(
            df_replicates=df_replicates,
            join_on=join_on,
            n_replicates=len(self.replicates.rep_list) - 1,
            bootstrap=self.replicates.bootstrap,
        )

        return (df_estimates, df_ses, df_replicates)

    def round_results(
        self,
        df: IntoFrameT | None = None,
        rounding: Rounding | None = None,
        display_only: bool = False,
    ) -> IntoFrameT:
        """
        Parameters
        ----------
        df : IntoFrameT, optional
            Table of estimates. The default is the estimates in df_estimates
        rounding : Rounding|None, optional
            Rounding (True for DRB rules) and an integer for specific number of significant digits. The default is self's rounding.
        display_only : bool, optional
            If True, affects the display of numbers (casts to strings). The default is False.

        Returns
        -------
        df : IntoFrameT
            The rounded estimates.

        """

        if df is None:
            df = self.df_estimates

        if rounding is None:
            rounding = self.rounding

        if df is not None:
            df = drb_round_table(
                df=df,
                columns=rounding.cols_round,
                columns_n=rounding.cols_n,
                columns_exclude=rounding.cols_exclude,
                round_all=rounding.round_all,
                digits=rounding.round_digits,
                display_only=display_only,
            )

        return df

    def scale_weights(self=None):
        if self.df is None:
            return None

        if self.scale_wgts_to > 0:
            if self.weight != "":
                self.df = (
                    nw.from_native(self.df)
                    .with_columns(
                        (
                            nw.col(self.weight)
                            / nw.sum(self.weight)
                            * self.scale_wgts_to
                        ).alias(self.weight)
                    )
                    .to_native()
                )

            if self.replicates is not None:
                for weighti in self.replicates.rep_list:
                    self.df = (
                        nw.from_native(self.df)
                        .with_columns(
                            (
                                nw.col(weighti) / nw.sum(weighti) * self.scale_wgts_to
                            ).alias(weighti)
                        )
                        .to_native()
                    )

    def print(
        self,
        df: IntoFrameT | None = None,
        round_output: bool | int | None = None,
        estimates_per_page: int = 0,
        sub_log: logging = None,
    ):
        """
        Print the estimates (with SEs if applicable) to the log.

        Parameters
        ----------
        df : IntoFrameT, optional
            The estimates to display. Default is the estimates in self.
        round_output : bool|int|None, optional
            Rounding rule (True for DRB, integer for number of significant digits).
            Default is self's rounding rule.
        estimates_per_page : int, optional
            Repeat the header every k estimates. Defaults to 0 (don't repeat).
        sub_log : logging, optional
            Override logger. Default is None (no override).

        Returns
        -------
        None
        """
        if self.df_replicates is not None:
            self._print_replicates(
                round_output=round_output,
                estimates_per_page=estimates_per_page,
                sub_log=sub_log,
            )
        else:
            self._print_estimates(
                df=df,
                round_output=round_output,
                estimates_per_page=estimates_per_page,
                sub_log=sub_log,
            )

    def _print_estimates(
        self,
        df: IntoFrameT | None = None,
        round_output: bool | int | None = None,
        estimates_per_page: int = 0,
        sub_log: logging = None,
    ):
        """
        Prints the estimates (when there are no SEs) to the log

        Parameters
        ----------
        df : IntoFrameT, optional
            The estimates to show The default is the estimates in self.
        round_output : bool|int|None, optional
            Rounding rule (True for DRB, integer for number of significant digits). The default is self's rounding rule.
        estimates_per_page : int, optional
            Repeat the header every k estimates.  Defaults to 0 (don't)
        sub_log : logging , optional
            Override logger?  Default is None (no override)
        Returns
        -------
        None.

        """

        if df is None:
            df = self.df_estimates

        nw_type = NarwhalsType(df)
        df = nw_type.to_polars().lazy().collect()
        if sub_log is None:
            sub_log = logger

        #   f_print = print
        f_print = sub_log.info
        #   Round?
        if round_output:
            rounding = deepcopy(self.rounding)
            rounding.set_round_digits(round_output)

            df = self.round_results(df=df, rounding=rounding, display_only=True)

        if self.display_all_vars:
            n_rows = df.height
        else:
            n_rows = min(self.display_max_vars, df.height)

        with pl.Config(fmt_str_lengths=50) as cfg:
            #   Basic formatting
            cfg.set_tbl_cell_alignment("RIGHT")
            cfg.set_tbl_hide_column_data_types(True)
            cfg.set_tbl_hide_dataframe_shape(True)
            cfg.set_thousands_separator(True)
            cfg.set_tbl_width_chars(600)
            cfg.set_tbl_cols(len(df.lazy().collect_schema()))

            cfg.set_tbl_rows(n_rows)

            if estimates_per_page > 0 and n_rows > estimates_per_page:
                slices = math.ceil(n_rows / estimates_per_page)

                for slicei in range(slices):
                    f_print(
                        df.slice(
                            offset=estimates_per_page * slicei,
                            length=estimates_per_page,
                        )
                    )
            else:
                f_print(df)

    def _print_replicates(
        self,
        round_output: bool | int | None = None,
        estimates_per_page: int = 0,
        sub_log: logging = None,
    ):
        """
        Prints the estimates (when there are SEs) to the log

        Parameters
        ----------
        round_output : bool|int|None, optional
            Rounding rule (True for DRB, integer for number of significant digits). The default is self's rounding rule.
        estimates_per_page : int, optional
            Repeat the header every k estimates.  Defaults to 0 (don't)
        sub_log : logging , optional
            Override logger?  Default is None (no override)

        Returns
        -------
        None.

        """
        if sub_log is None:
            sub_log = logger

        #   Round?
        if round_output:
            rounding = deepcopy(self.rounding)
            rounding.set_round_digits(round_output)

            df_estimates = self.round_results(
                df=self.df_estimates, rounding=rounding, display_only=True
            )
            df_ses = self.round_results(
                df=self.df_ses, rounding=rounding, display_only=True
            )
        else:
            df_estimates = self.df_estimates
            df_ses = self.df_ses

        print_se_table(
            df_estimates=df_estimates,
            df_ses=df_ses,
            display_all_vars=self.display_all_vars,
            display_max_vars=self.display_max_vars,
            sort_vars=self.variable_ids + self.summarize_vars,
            round_output=False,
            sub_log=sub_log,
        )

    def table_of_estimates(
        self,
        round_output: bool | int | None = None,
        estimates_to_show: list[str] | None = None,
        variable_prefix: str = "",
        estimate_type_variable_name: str = "Statistic",
        ci_level: float = 0.95,
    ) -> IntoFrameT:
        """
        Create a formatted table of estimates with option of statistics to report.

        Parameters
        ----------
        round_output : bool|int|None, optional
            Rounding rule for display.
        estimates_to_show : list[str] | None, optional
            List of estimate types to include. Options: "estimate", "se", "t", "p", "ci".
            Default is ["estimate", "se"].
        variable_prefix : str, optional
            Prefix to add to variable column names. Default is "".
        estimate_type_variable_name : str, optional
            Name for the column indicating statistic type. Default is "Statistic".
        ci_level : float, optional
            Confidence interval level for "ci" estimates. Default is 0.95.

        Returns
        -------
        IntoFrameT
            Formatted table with estimates arranged by statistic type.
        """
        if estimates_to_show is None:
            estimates_to_show = ["estimate", "se"]

        df_ordered = []
        nw_ordered = []
        col_sort = "__order_output_table__"
        for index, esti in enumerate(estimates_to_show):
            dfi = None
            if esti.lower() == "estimate":
                dfi = self.df_estimates

            elif esti.lower() == "se" and self.df_replicates is not None:
                dfi = self.df_ses
            elif esti.lower() == "t" and self.df_replicates is not None:
                dfi = self._df_t()
            elif esti.lower() == "p" and self.df_replicates is not None:
                dfi = self._df_p()
            elif esti.lower() == "ci" and self.df_replicates is not None:
                dfi = self._df_ci(ci_level=ci_level)
            else:
                message = f"{esti} not allowed for estimates_to_show"
                logger.error(message)
                raise Exception(message)

            if dfi is not None:
                nwi = NarwhalsType(dfi)
                nw_ordered.append(nwi)
                dfi = nwi.to_polars()
                df_ordered.append(
                    dfi.with_columns(
                        [
                            pl.lit(index).alias(col_sort),
                            pl.lit(esti.lower()).alias(estimate_type_variable_name),
                        ]
                    )
                )

        col_row_index = "___estimate_row_count___"
        df_ordered[0] = df_ordered[0].with_row_index(col_row_index)
        df_display = concat_wrapper(df_ordered, how="diagonal").lazy()

        sort_vars = self.variable_ids + self.summarize_vars
        df_display = df_display.sort(sort_vars + [col_sort]).with_columns(
            pl.col(col_row_index).forward_fill()
        )
        df_display = df_display.sort([col_row_index] + [col_sort]).drop(col_row_index)

        #   Clear extraneous information
        with_clear = []
        for coli in sort_vars:
            c_col = pl.col(coli)
            with_clear.append(
                pl.when(pl.col(col_sort) != 0)
                .then(pl.lit(""))
                .otherwise(c_col.cast(pl.String))
                .alias(coli)
            )

        select_order = sort_vars + [estimate_type_variable_name]
        remaining = []
        rename = {}
        for coli in df_display.collect_schema().names():
            if coli not in select_order and coli != col_sort:
                if variable_prefix != "":
                    rename[coli] = f"{variable_prefix}{coli}"

                remaining.append(coli)

        df_display = df_display.with_columns(with_clear).select(
            select_order + remaining
        )
        #   Round?
        if round_output:
            rounding = deepcopy(self.rounding)
            rounding.set_round_digits(round_output)

            if (
                len(rounding.cols_n) == 0
                and len(rounding.cols_round) == 0
                and not rounding.round_all
            ):
                #   Nothing set to round, round all
                rounding.cols_round = remaining

            df_display = self.round_results(
                df=df_display, rounding=rounding, display_only=True
            )

        if len(rename):
            df_display = df_display.rename(rename)
        return nw_ordered[0].from_polars(df_display)

    def join_tables_of_estimates(
        self, df_list: list[IntoFrameT], estimate_type_variable_name: str = "Statistic"
    ) -> IntoFrameT:
        df_list = [nw.from_native(dfi) for dfi in df_list]
        sort_vars = (
            self.variable_ids + self.summarize_vars + [estimate_type_variable_name]
        )

        variable_filled = []
        for coli in self.variable_ids:
            if df_list[0].schema[coli] == nw.String:
                c_missing = nw.col(coli).is_null() | (pl.col(coli) == "")
            else:
                c_missing = nw.col(coli).is_null()

            variable_filled.append(
                (
                    nw.when(c_missing)
                    .then(nw.lit(None))
                    .otherwise(nw.col(coli))
                    .alias(coli)
                    .fill_null(strategy="forward")
                )
            )

        row_indices = []
        for i in range(0, len(df_list)):
            row_indices.append(f"__row_index_{i}")
            df_list[i] = (
                df_list[i]
                .with_row_index(f"__row_index_{i}")
                .with_columns(variable_filled)
            )

        df_out = join_list(
            df_list, on=sort_vars, how="full", nulls_equal=True
        ).sort(row_indices)

        with_clear = []
        c_index = nw.col("__row_index_0")
        for coli in self.variable_ids:
            c_col = nw.col(coli)

            with_clear.append(
                nw.when(c_index == nw.min("__row_index_0").over(self.variable_ids))
                .then(c_col)
                .otherwise(nw.lit(""))
                .alias(coli)
            )

        df_out = drop_if_exists(
            nw.from_native(df_out).with_columns(with_clear).to_native(),
            columns=row_indices,
        )
        return df_out

    def _df_t(self) -> IntoFrameT:
        join_on = self.variable_ids + self.summarize_vars
        nw_type = NarwhalsType(self.df_estimates)
        cols_stats = (
            nw.from_native(self.df_estimates)
            .lazy()
            .drop(join_on)
            .collect_schema()
            .names()
        )

        with_t = []
        for coli in cols_stats:
            c_est = nw.col(coli)
            c_se = nw.col(f"{coli}_se")

            with_t.append((c_est / c_se).abs().alias(coli))

        df_out = join_list(
            [self.df_estimates, self.df_ses],
            how="left",
            on=join_on,
            suffixes=["", "_se"],
            nulls_equal=True,
        ).select(join_on + with_t)
        return NarwhalsType.return_df(df_out, nw_type)

    def _df_p(self) -> pl.DataFrame | pl.LazyFrame:
        nw_p = NarwhalsType(self._df_t())
        df_p = nw_p.to_polars()

        join_on = self.variable_ids + self.summarize_vars
        cols_stats = self.df_estimates.drop(join_on).columns

        def p_value(t):
            #   NaN != NaN (IEEE 754) - `x == float("nan")` never fires, so use
            #   self-inequality (the standard NaN check) instead.
            if t != t:
                #   0/0 (an estimate of 0 with an SE of 0) or a missing SE: undefined
                return float("nan")
            if t == float("inf"):
                #   A nonzero estimate with an SE of 0 (a float: the column is Float64)
                return 0.0
            df = 1_000_000

            return scipy.stats.t.sf(t, df) * 2

        def p_value_lambda(t, col_t):
            try:
                return p_value(t[col_t])
            except Exception:
                return None

        for coli in cols_stats:
            index_t = df_p.columns.index(f"{coli}")

            df_p = (
                df_p.with_columns(df_p.map_rows(lambda t: p_value_lambda(t, index_t)))
                .drop(coli)
                .rename({"map": coli})
            )

        return nw_p.from_polars(df_p.select(join_on + cols_stats))

    def to_long(self) -> pl.DataFrame:
        """
        The estimates as one row per estimand, rather than one column per
        statistic.

        Returns
        -------
        pl.DataFrame
            Key columns (variable_ids and by-group columns, cast to str so
            results with different by-group dtypes stack), "Statistic" (the
            statistic's column name, e.g. "mean" or "q50 (not 0)"),
            "estimate", and "se" (null without replicates or an adapter
            that reports SEs). Statistics not calculated for a row (a
            "|not0" statistic on a column it wasn't requested for) are
            left out.

        Examples
        --------
        Stack estimates from several analyses and compare them by key:

        >>> sc_a = StatCalculator(df_a, statistics=stats, by={"educ": ["educ"]})
        >>> sc_b = StatCalculator(df_b, statistics=stats, by={"educ": ["educ"]})
        >>> long = pl.concat(
        ...     [sc_a.to_long().with_columns(pl.lit("a").alias("source")),
        ...      sc_b.to_long().with_columns(pl.lit("b").alias("source"))],
        ...     how="diagonal",
        ... )
        """
        keys = list(self.variable_ids) + [
            c for c in self.summarize_vars if c not in self.variable_ids
        ]
        return estimates_long(
            keys=keys,
            values={"estimate": self.df_estimates, "se": self.df_ses},
        )

    def _df_ci(self, ci_level: float = 0.95):
        return self.replicate_stats._df_ci(
            ci_level=ci_level, join_on=self.variable_ids + self.summarize_vars
        )

    def compare(
        self,
        compare_to,
        difference: bool = True,
        ratio: bool = True,
        display: bool = True,
        ratio_minus_1: bool = True,
        compare_list_variables: list[ComparisonItem.Variable] | None = None,
        compare_list_columns: list[ComparisonItem.Column] | None = None,
        quietly: bool = False,
    ):
        """
        Compare this set of estimates to another set of estimates,
        including MultipleImputation estimates.

        Parameters
        ----------
        compare_to : StatCalculator | MultipleImputation
            The other object to compare to.
        difference : bool, optional
            Calculate and return the difference (with key "difference"). Default is True.
        ratio : bool, optional
            Calculate and return the ratio (with key "ratio"). Default is True.
        ratio_minus_1 : bool, optional
            Rescale ratio by subtracting 1 from it. Default is True.
        display : bool, optional
            Print the difference/ratio to the log. Default is True.
        compare_list_variables : list[ComparisonItem.Variable] | None, optional
            List of variables to compare (i.e. compare rows from prior calculations)
        compare_list_columns : list[ComparisonItem.Column], optional
            List of columns to compare
            For example if compare_list_variables = [ComparisonItem.Column("mean","median")]
                then compare the mean of 1 to the median of 2
        quietly : bool, optional
            Suppress informational messages. Default is False.

        Returns
        -------
        dict[str, StatCalculator]
            Dictionary with keys ["difference","ratio"] containing
            StatCalculator objects with the comparison estimates
            (with SEs if applicable).
        """

        outputs = {}
        if statistical_comparison_item(self) and statistical_comparison_item(
            compare_to
        ):
            if not quietly:
                if self.bootstrap:
                    logger.info("Comparing estimates using bootstrap weights")
                else:
                    logger.info("Comparing estimates using replicate weights")

            outputs = compare(
                stats1=self,
                stats2=compare_to,
                join_on=self.variable_ids + self.summarize_vars,
                rounding=self.rounding,
                difference=difference,
                ratio=ratio,
                ratio_minus_1=ratio_minus_1,
                compare_list_variables=compare_list_variables,
                compare_list_columns=compare_list_columns,
            )

            if display:
                if difference:
                    logger.info("  Difference")
                    outputs["difference"].print(round_output=self.round_output)
                    logger.info("\n")
                if ratio:
                    logger.info("  Ratio")
                    outputs["ratio"].print(round_output=self.round_output)
                    logger.info("\n")

        else:
            if not quietly:
                logger.info("Comparing estimates")

            nw_type1 = NarwhalsType(self.df_estimates)
            nw_type2 = NarwhalsType(compare_to.df_estimates)
            df1 = nw_type1.to_polars()
            df2 = nw_type2.to_polars()

            (df1, df2) = process_compare_lists(
                df1=df1,
                df2=df2,
                join_on=self._by_vars() + self.variable_ids,
                compare_list_variables=compare_list_variables,
                compare_list_columns=compare_list_columns,
            )

            #   self.copy() (not StatCalculator(...) built from scratch) so
            #   this preserves the actual subclass (e.g. AdapterStats).
            #   df_tidy is cleared below (it's each fit's own native
            #   snapshot - nothing to combine); df_vcov is recomputed
            #   further down when possible instead of being cleared.
            sm_compare = self.copy()
            sm_compare.replicate_stats.df_tidy = None

            cols_index = self.variable_ids + self.summarize_vars
            cols_nonindex = safe_columns(df1.drop(cols_index))

            #   logger.info(df1.schema)
            #   Upcast any columns that need to be
            [df1, df2] = safe_upcast_list(
                [
                    upcast_uint_to_int(df1).with_columns(
                        pl.col(pl.Boolean).cast(pl.Int8)
                    ),
                    upcast_uint_to_int(df2).with_columns(
                        pl.col(pl.Boolean).cast(pl.Int8)
                    ),
                ]
            )

            df1 = df1.lazy().collect()
            df2 = df2.lazy().collect()

            #   Align rows by the by-group/index columns before comparing -
            #   df1 and df2 are not guaranteed to have matching row order
            #   (or even the same set of groups), so a positional subtraction
            #   would silently pair the wrong rows.
            df_joined = df1.join(
                df2.select(cols_index + cols_nonindex),
                on=cols_index,
                how="inner",
                suffix="_2",
                nulls_equal=True,
            )

            df_difference = df_joined.select(
                [
                    (pl.col(f"{coli}_2") - pl.col(coli)).alias(coli)
                    for coli in cols_nonindex
                ]
            )
            df_ratio = (df_difference) / df_joined.select(cols_nonindex)

            #   An SE for the difference/ratio, when both sides actually
            #   have one (e.g. two AdapterStats, or any StatCalculator
            #   with df_ses populated) - assumes self and compare_to are
            #   independent (no cross-object covariance is available to
            #   do otherwise; the special case of comparing two
            #   correlated ROWS of the SAME fit is what compare_list_
            #   variables is for, a different code path entirely).
            #
            #   When both sides also have a df_vcov (only meaningful for
            #   a single value column - see AdapterStats/adapter_stats.py),
            #   the difference's own vcov is Vcov(a)+Vcov(b) (still under
            #   the same independence assumption, but now keeping each
            #   side's own term-by-term covariance instead of losing it)
            #   and its SE comes from that vcov's diagonal, so the two
            #   stay consistent with each other by construction. Ratio
            #   has no equivalent full-vcov treatment here (the
            #   multivariate delta method needed is a lot more involved
            #   for comparatively little payoff) - just its own SE, via
            #   the univariate delta method, same as the no-vcov case.
            same_object = compare_to is self
            single_value_col = cols_nonindex[0] if len(cols_nonindex) == 1 else None
            vcov1 = self.replicate_stats.df_vcov
            vcov2 = compare_to.replicate_stats.df_vcov

            df_vcov_difference = None
            if single_value_col is not None and vcov1 is not None and (
                same_object or vcov2 is not None
            ):
                df_vcov_difference = _difference_vcov(
                    vcov1=NarwhalsType(vcov1).to_polars().lazy().collect(),
                    vcov2=(
                        None
                        if same_object
                        else NarwhalsType(vcov2).to_polars().lazy().collect()
                    ),
                    index_cols=cols_index,
                    surviving_terms=df_joined.select(cols_index),
                    value_col_name=single_value_col,
                    same_object=same_object,
                )
            sm_compare.replicate_stats.df_vcov = (
                nw_type1.from_polars(df_vcov_difference)
                if df_vcov_difference is not None
                else None
            )

            df_ses_difference = None
            df_ses_ratio = None
            if df_vcov_difference is not None:
                #   Joined back onto df_joined's own row order by key,
                #   not relied on to already match it positionally - a
                #   vcov's rows are laid out as term-pairs, in whatever
                #   order the source table used, not necessarily
                #   df_joined's.
                df_ses_difference = (
                    df_joined.select(cols_index)
                    .join(
                        _vcov_diagonal_se(
                            df_vcov_difference, cols_index, single_value_col
                        ),
                        on=cols_index,
                        how="left",
                        nulls_equal=True,
                    )
                    .select(cols_nonindex)
                )

            if self.df_ses is not None and compare_to.df_ses is not None:
                if same_object:
                    #   Exact self-comparison: the difference/ratio are
                    #   both trivially constant (0), so their SE is
                    #   exactly 0 too - not the nonzero value the
                    #   independence formula below would otherwise
                    #   (wrongly) imply for what's mathematically an
                    #   exact match.
                    #   pl.lit(0.0) alone in a select() has no row-count
                    #   to broadcast against and collapses to a single
                    #   row regardless of df_difference's own height -
                    #   multiplying the real column by 0 keeps every row.
                    zeros = df_difference.select(
                        [(pl.col(coli) * 0.0).alias(coli) for coli in cols_nonindex]
                    )
                    if df_ses_difference is None:
                        df_ses_difference = zeros
                    df_ses_ratio = zeros
                else:
                    nw_se1 = NarwhalsType(self.df_ses)
                    nw_se2 = NarwhalsType(compare_to.df_ses)
                    se1 = nw_se1.to_polars().lazy().collect()
                    se2 = nw_se2.to_polars().lazy().collect()
                    se_joined = se1.join(
                        se2.select(cols_index + cols_nonindex),
                        on=cols_index,
                        how="inner",
                        suffix="_2",
                        nulls_equal=True,
                    )
                    se1_only = se_joined.select(cols_nonindex)
                    se2_only = se_joined.select(
                        [pl.col(f"{coli}_2").alias(coli) for coli in cols_nonindex]
                    )

                    #   Var(a-b) = Var(a) + Var(b) under independence -
                    #   only used if the vcov-diagonal version above
                    #   wasn't available.
                    if df_ses_difference is None:
                        df_ses_difference = pl.DataFrame(
                            {
                                coli: (
                                    se1_only[coli] ** 2 + se2_only[coli] ** 2
                                ).sqrt()
                                for coli in cols_nonindex
                            }
                        )

                    #   Delta method for est2/est1 (ratio_minus_1 just
                    #   subtracts a constant afterward - doesn't change
                    #   the variance), independence assumed same as above.
                    est1 = df_joined.select(cols_nonindex)
                    est2 = df_joined.select(
                        [pl.col(f"{coli}_2").alias(coli) for coli in cols_nonindex]
                    )
                    df_ses_ratio = pl.DataFrame(
                        {
                            coli: (
                                (se2_only[coli] ** 2) / (est1[coli] ** 2)
                                + (est2[coli] ** 2)
                                * (se1_only[coli] ** 2)
                                / (est1[coli] ** 4)
                            ).sqrt()
                            for coli in cols_nonindex
                        }
                    )

            if difference:
                sm_diff = sm_compare

                if ratio:
                    sm_compare = deepcopy(sm_diff)

                sm_diff.df_estimates = nw_type1.from_polars(
                    pl.concat(
                        [df_joined.select(cols_index), df_difference], how="horizontal"
                    )
                )
                if df_ses_difference is not None:
                    sm_diff.df_ses = nw_type1.from_polars(
                        pl.concat(
                            [df_joined.select(cols_index), df_ses_difference],
                            how="horizontal",
                        )
                    )

                outputs["difference"] = sm_diff

                if display:
                    logger.info("  Difference")
                    sm_diff.print(round_output=sm_diff.round_output)
                    logger.info("\n")

            if ratio:
                sm_ratio = sm_compare

                sm_ratio.df_estimates = nw_type1.from_polars(
                    pl.concat(
                        [df_joined.select(cols_index), df_ratio], how="horizontal"
                    )
                )
                if df_ses_ratio is not None:
                    sm_ratio.df_ses = nw_type1.from_polars(
                        pl.concat(
                            [df_joined.select(cols_index), df_ses_ratio],
                            how="horizontal",
                        )
                    )

                outputs["ratio"] = sm_ratio

                if display:
                    logger.info("  Ratio")
                    sm_ratio.print(round_output=sm_ratio.round_output)
                    logger.info("\n")

        return outputs

    def from_function(
        delegate: Callable,
        estimate_ids: list | str,
        df: IntoFrameT | None = None,
        df_argument: str = "df",
        arguments: dict | None = None,
        weight: str = "",
        replicates: Replicates | None = None,
        scale_wgts_to: float = 0.0,
        weight_argument_name: str = "weight",
        by: dict[str, list[str]] | None = None,
        display: bool = True,
        display_all_vars: bool = True,
        display_max_vars: int = 20,
        round_output: bool | int = True,
        missing_cells_are_zero: bool | None = None,
        parallel: bool | CallInputs = False,
        replicates_per_job: int = 0,
    ) -> StatCalculator:
        """
        Create a StatCalculator from a custom function that returns estimates.

        This static method allows wrapping any function that returns estimates
        in a StatCalculator object for easy display and comparison.

        Parameters
        ----------
        delegate : callable
            Function that returns a table of estimates. Must accept weight
            parameter if replicates are used.
        estimate_ids : list | str
            Column names that identify each unique estimate.
        df : pl.LazyFrame | pl.DataFrame, optional
            Dataframe passed as "df" argument to delegate. Allows dynamic
            subsetting with by. Default is None.
        df_argument : str, optional
            Name of argument with data. Defaults is "df".
        arguments : dict, optional
            Static arguments (other than weight) passed to delegate. Default is None.
        weight : str, optional
            Weight column name for weighted statistics. Default is "".
        replicates : Replicates|None, optional
            Replicates object for replicate weight standard errors. Default is None.
        scale_wgts_to : float, optional
            Scale weights to sum to this value. Default is 0.0 (no scaling).
        weight_argument_name : str, optional
            Keyword argument name for passing weight to delegate. Default is "weight".
        by : dict[str,list[str]]|None, optional
            Dictionary defining grouping variables for summary statistics.
        display : bool, optional
            Print results to log. Default is True.
        display_all_vars : bool, optional
            Print all variables rather than truncated summary. Default is True.
        display_max_vars : int, optional
            Maximum variables to print if display_all_vars=False. Default is 20.
        round_output : bool|int, optional
            Round the output. Default is True.
        missing_cells_are_zero : bool | None, optional
            Whether an estimate row the delegate doesn't return means 0
            (counts/sums/shares) rather than undefined (means, quantiles,
            coefficients). When True,
            [`mi_ses_from_function`][survey_kit.statistics.multiple_imputation.mi_ses_from_function]
            fills a row missing from some implicates (e.g. an imputed
            category that only some implicates produced) with a 0
            estimate and SE before applying Rubin's rules. None (default)
            detects it from the delegate: True for
            [`tabulate`][survey_kit.statistics.tabulate.tabulate] (or a
            functools.partial of it, or any function with a truthy
            `missing_cells_are_zero` attribute), False otherwise - so pass
            True explicitly when wrapping tabulate in your own function.
            For tabulate (or a partial of it), from_function also passes
            missing_label="(missing)" unless you set missing_label
            yourself, so a null category has a real key across replicates
            and implicates; in your own wrapper, pass missing_label to
            tabulate yourself.
        parallel : bool | CallInputs, optional
            With replicates, run them as orchestrator jobs in chunks: True
            shares the machine (CallInputs.budget()), or pass a CallInputs.
            The delegate must be picklable (dill). Default is False.
        replicates_per_job : int, optional
            Replicates per job with parallel. 0 (default) = one job for
            each that runs at once.

        Returns
        -------
        StatCalculator
            StatCalculator object containing the function results with
            estimates, SEs, and replicates as applicable.
        """
        if missing_cells_are_zero is None:
            missing_cells_are_zero = bool(
                _delegate_attribute(delegate, "missing_cells_are_zero", False)
            )

        #   Input parsing - a copy, since df/weight get set in it below and
        #       the caller may reuse their dict (e.g. across MI implicates)
        arguments = {} if arguments is None else dict(arguments)

        #   tabulate: label null cells so they have a real key in the
        #       replicate/MI joins (see tabulate's missing_label)
        ses_missing_label = _delegate_ses_missing_label(delegate)
        if ses_missing_label is not None and "missing_label" not in arguments:
            arguments["missing_label"] = ses_missing_label

        if type(estimate_ids) is str:
            estimate_ids = [estimate_ids]

        if df is None:
            by = None
        else:
            if scale_wgts_to > 0:
                if weight != "":
                    weights_to_cast = [weight]
                    if replicates is not None:
                        weights_to_cast.extend(replicates.rep_list)
                    df = safe_sum_cast(df, weights_to_cast)

                    with_scale = [
                        (nw.col(weighti) / nw.col(weighti).sum() * scale_wgts_to).alias(
                            weighti
                        )
                        for weighti in weights_to_cast
                    ]
                    df = nw.from_native(df).with_columns(with_scale).to_native()

        if by is None:
            by = {"All": []}

        replicate_name = "___replicate___"

        df_estimates = []
        df_ses = []
        df_replicates = []
        by_vars = StatCalculator._by_vars(by=by)

        nw_type = NarwhalsType(df)
        #   functools.partial (and other callables) have no __name__
        delegate_name = getattr(
            delegate,
            "__name__",
            getattr(getattr(delegate, "func", None), "__name__", repr(delegate)),
        )
        for keyi, valuei in by.items():
            if keyi == "All":
                logger.info(f"Running {delegate_name}")
            else:
                logger.info(f"Running {delegate_name} for {keyi}")

            df_list = []
            if df is not None:
                if len(valuei):
                    df_partitioned = (
                        nw_type.to_polars()
                        .lazy()
                        .collect()
                        .partition_by(by=valuei, maintain_order=True, include_key=True)
                    )

                    df_partitioned = [
                        nw_type.from_polars(dfi) for dfi in df_partitioned
                    ]

                    df_list.extend(df_partitioned)
                else:
                    df_list.append(df)

            if len(df_list) == 0:
                df_list = [None]

            for dfi in df_list:
                append_by = []
                append_values = []

                if dfi is not None:
                    arguments[df_argument] = dfi

                    if len(valuei):
                        append_values = dfi.select(valuei).unique().to_dicts()
                        schema_by = nw.from_native(dfi).collect_schema()
                        append_by = [
                            nw.lit(valuei, dtype=schema_by[keyi]).alias(keyi)
                            for keyi, valuei in append_values[0].items()
                        ]

                if replicates is None:
                    df_esti = delegate(**arguments)
                    if len(append_by):
                        df_esti = (
                            nw.from_native(df_esti).with_columns(append_by).to_native()
                        )

                    df_estimates.append(df_esti)
                else:
                    if len(append_values):
                        logger.info(append_values)

                    rep_return = replicates_ses_from_function(
                        delegate=delegate,
                        arguments=arguments,
                        join_on=estimate_ids,
                        weight_argument_name=weight_argument_name,
                        weights=replicates.rep_list,
                        replicate_name=replicate_name,
                        bootstrap=replicates.bootstrap,
                        missing_cells_are_zero=missing_cells_are_zero,
                        parallel=parallel,
                        replicates_per_job=replicates_per_job,
                    )

                    df_esti = rep_return.df_estimates
                    df_sei = rep_return.df_ses
                    df_repi = rep_return.df_replicates

                    if len(append_by):
                        df_esti = (
                            nw.from_native(df_esti).with_columns(append_by).to_native()
                        )
                        df_sei = (
                            nw.from_native(df_sei).with_columns(append_by).to_native()
                        )

                        df_repi = (
                            nw.from_native(df_repi).with_columns(append_by).to_native()
                        )

                    df_estimates.append(df_esti)
                    df_ses.append(df_sei)
                    df_replicates.append(df_repi)

            del df_list

        #   Set up the output
        ss_out = StatCalculator(
            df=None,
            weight=weight,
            replicates=replicates,
            by=by,
            display=display,
            display_all_vars=display_all_vars,
            display_max_vars=display_max_vars,
            round_output=round_output,
            calculate=False,
        )

        ss_out.variable_ids = estimate_ids
        ss_out.missing_cells_are_zero = missing_cells_are_zero

        if len(df_estimates):
            df_estimates = concat_wrapper(df_estimates, how="diagonal")
            #   Final variable order
            if len(by_vars):
                select_order = estimate_ids + by_vars
                select_order.extend(
                    [
                        coli
                        for coli in safe_columns(df_estimates)
                        if coli not in select_order
                    ]
                )
            else:
                select_order = safe_columns(df_estimates)
            ss_out.df_estimates = df_estimates.select(select_order)
        if len(df_ses):
            ss_out.df_ses = concat_wrapper(df_ses, how="diagonal").select(select_order)

        if len(df_ses):
            ss_out.df_replicates = concat_wrapper(df_replicates, how="diagonal").select(
                select_order + [replicate_name]
            )

        ss_out.df_estimates = ss_out.round_results(df=ss_out.df_estimates)
        ss_out.df_ses = ss_out.round_results(df=ss_out.df_ses)

        if display:
            ss_out.print()

        return ss_out

    def filter(self, filter_expr: nw.Expr) -> StatCalculator:
        self = self.copy()
        self.replicate_stats = self.replicate_stats.filter(filter_expr)

        return self

    def select(
        self, select_expr: nw.Expr | str | list[str] | list[nw.Expr]
    ) -> StatCalculator:
        cols_keep = select_columns(self.df_estimates, select_expr)
        #   Order-preserving difference - list(set(...)) would reorder
        #   based on Python's per-process string hash randomization,
        #   breaking determinism/replicability across runs.
        add_join_on = [v for v in self.variable_ids + self.summarize_vars if v not in cols_keep]
        cols_keep = add_join_on + cols_keep

        self = self.copy()
        self.replicate_stats = self.replicate_stats.select(cols_keep)

        return self

    def with_columns(self, with_expr: nw.Expr | list[nw.Expr]) -> StatCalculator:
        self = self.copy()
        self.replicate_stats = self.replicate_stats.with_columns(with_expr)

        return self

    def sort(
        self,
        sort_expr: nw.Expr | list[nw.Expr] | str | list[str],
        descending: bool | list[bool] = False,
    ) -> StatCalculator:
        self = self.copy()
        self.replicate_stats = self.replicate_stats.sort(
            sort_expr,
            join_on=self.variable_ids + self.summarize_vars,
            descending=descending,
        )

        return self

    def drop(
        self, drop_expr: nw.Expr | list[nw.Expr] | str | list[str]
    ) -> ReplicateStats:
        self = self.copy()
        self.replicate_stats = self.replicate_stats.drop(drop_expr)

        return self

    def rename(self, d_rename: dict[str, str]) -> StatCalculator:
        self = self.copy()
        self.replicate_stats = self.replicate_stats.rename(d_rename)

        return self

    def scale_by(
        self, factor: float, columns: list[str] | str | None = None
    ) -> StatCalculator:
        if columns is None:
            #   Any columns that aren't the index ones
            columns = (
                nw.from_native(self.df_estimates).lazy().collect_schema().names()
            )
            #   Order-preserving difference (matches df_estimates' own
            #   schema order) rather than list(set(...)), which would
            #   reorder based on Python's per-process string hash
            #   randomization, breaking determinism/replicability
            #   across runs.
            exclude = set(self.variable_ids + self.summarize_vars)
            columns = [c for c in columns if c not in exclude]

        return self.with_columns(with_expr=nw.col(columns) * factor)

    def pipe(self, function: Callable, *args, **kwargs) -> StatCalculator:
        """
        Pipe a function to df_estimates, df_ses, and df_replicates (as necessary)

        Parameters
        ----------
        function : Callable
            Function to pipe.
        *args : TYPE
            arguments to function
        **kwargs : TYPE
            keyword arguments to function

        Returns
        -------
        StatCalculator

        """

        self = self.copy()
        self.replicate_stats = self.replicate_stats.pipe(
            function=function, *args, **kwargs
        )

        return self

    # def reshape_groups_wide_long(self,
    #                              copy:bool=False,
    #                              group_first:bool=True,
    #                              group_col:str="Group",
    #                              invert_group:bool=False) -> StatCalculator:
    #     if copy:
    #         self = self.copy()

    #     def _reshape(df:pl.DataFrame | pl.LazyFrame,
    #                  join_on:list[str]) -> pl.DataFrame | pl.LazyFrame:
    #         if "___replicate___" in df.columns :
    #             join_on = join_on + ["___replicate___"]

    #         df_concat = []
    #         for coli in df.columns:
    #             if coli not in join_on:
    #                 coli_group = coli.split(":")[0]
    #                 coli_value = coli.split(":")[1]
    #                 c_name = pl.col(join_on[0])
    #                 rename = {coli:coli_value}

    #                 if group_first:
    #                     with_name = pl.concat_str([pl.lit(coli_group),
    #                                                pl.lit(":"),
    #                                                c_name]).alias(c_name.meta.output_name())
    #                 else:
    #                     with_name = pl.concat_str([c_name,
    #                                                pl.lit(":"),
    #                                                pl.lit(coli_group)]).alias(c_name.meta.output_name())

    #                 with_name = with_name.alias(c_name.meta.output_name())
    #                 if group_col != "":
    #                     if invert_group:
    #                         with_name = [with_name,
    #                                      coli_value.alias(group_col)]
    #                     else:
    #                         with_name = [with_name,
    #                                      pl.lit(coli_group).alias(group_col)]

    #                 df_concat.append((df.select(join_on + [coli])
    #                                     .rename(rename)
    #                                     .with_columns(with_name)))

    #         return pl.concat(df_concat,
    #                          how="vertical_relaxed")

    #     self = self.pipe(_reshape,
    #                      join_on=self.variable_ids)

    #     return self
    def concat_with(
        self, sc_concat: StatCalculator, how: str = "horizontal"
    ) -> StatCalculator:
        """
        Concatenate this with another StatCalculator object

        Parameters
        ----------
        sc_concat : StatCalculator
            Other mi object to concatenate with.
        how : str, optional
            horizontal or vertical?
            Horizontal will actually do a join and vertical will just stack them
            The default is "horizontal".

        Returns
        -------
        StatCalculator

        """

        self = self.copy()

        self.replicate_stats = self.replicate_stats.concat_with(
            rs_concat=sc_concat.replicate_stats,
            join_on_self=self.variable_ids,
            join_on_concat=sc_concat.variable_ids,
            how=how,
        )

        return self

    def filter_values(
        self, values: list[str] | str, column: str | None = None
    ) -> StatCalculator:
        """
        Keep only rows whose id-column value is in `values` (a name or list
        of names) across every table, including df_vcov (rows where both
        {column}_1 and {column}_2 are kept) - unlike filter(), which can't
        keep df_vcov in sync generically.

        Parameters
        ----------
        values : list[str] | str
            Id values to keep.
        column : str | None
            The id column. Default: the first of variable_ids.
        """
        result = self.copy()
        result.replicate_stats = result.replicate_stats.filter_values(
            values=values, column=column or self.variable_ids[0]
        )
        return result

    def rename_values(
        self,
        mapping: dict[str, str] | None = None,
        expr_fn=None,
        column: str | None = None,
    ) -> StatCalculator:
        """
        Rename the *values* of an id column (e.g. Variable == "x1" ->
        "new_name") consistently across df_estimates, df_ses,
        df_replicates, df_tidy (if it has that column) and df_vcov's
        {column}_1/{column}_2 (whichever of these exist).
        (rename() renames column names; this renames the entries.)

        Parameters
        ----------
        mapping : dict[str,str] | None
            old value -> new value; unmatched values are left as-is.
        expr_fn : Callable[[nw.Expr], nw.Expr] | None
            Alternative to mapping, for arbitrary logic: receives
            nw.col(<column>) and returns the new expression, e.g.
            lambda c: nw.when(c == "a").then(nw.lit("b")).otherwise(c)
            Applied to every column it targets (the _1/_2 vcov columns
            included), so write it on the passed-in column, not nw.col("...").
        column : str | None
            The id column. Default: the first of variable_ids.
        """
        result = self.copy()
        result.replicate_stats = result.replicate_stats.rename_values(
            column=column or self.variable_ids[0], mapping=mapping, expr_fn=expr_fn
        )
        return result

    def drb_round_table(
        self,
        columns: list | str | None = None,
        columns_n: list | str | None = None,
        columns_exclude: list | str | None = None,
        round_all: bool = True,
        digits: int = 4,
        compress: bool = False,
    ) -> StatCalculator:
        """
        Apply DRB (Disclosure Review Board) rounding rules to the estimates.

        Parameters
        ----------
        columns : list|str|None, optional
            Specific columns to round. Default is None.
        columns_n : list|str|None, optional
            Columns to treat as counts for rounding. Default is None.
        columns_exclude : list|str|None, optional
            Columns to exclude from rounding. Default is None.
        round_all : bool, optional
            Apply rounding to all numeric columns. Default is True.
        digits : int, optional
            Number of significant digits for rounding. Default is 4.
        compress : bool, optional
            Use compressed rounding format. Default is False.

        Returns
        -------
        StatCalculator
            StatCalculator with DRB rounding applied.
        """
        kwargs = copy(locals())
        del kwargs["self"]
        self.replicate_stats = self.replicate_stats.pipe(
            function=drb_round_table, **kwargs
        )

        return self

    #####################################################
    #   Serializable - BEGIN
    #####################################################
    @classmethod
    def _init_from_dict(cls, data: dict):
        return super()._init_from_dict(data, calculate=False)

    #####################################################
    #   Serializable - END
    #####################################################
