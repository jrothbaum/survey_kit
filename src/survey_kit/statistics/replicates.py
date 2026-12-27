from __future__ import annotations
from typing import Callable

import logging
import math
import narwhals as nw
import narwhals.selectors as cs
import polars as pl

from narwhals.typing import IntoFrameT
from scipy.stats import norm

from ..utilities.inputs import list_input
from ..utilities.dataframe import (
    join_wrapper,
    concat_wrapper,
    NarwhalsType,
    fill_missing,
    columns_from_list,
    safe_columns,
    expression_kind,
    apply_expr,
)
from ..utilities.rounding import drb_round_table
from ..serializable import Serializable
from .basic_calculations import (
    _split_batchable_column_stats,
    _batched_simple_stats,
    _batched_gini,
    _batched_quantiles,
    _batched_sorted_stats,
    _collected_polars,
    _use_long_layout,
)
from ..orchestration.utilities import CallInputs
from ..orchestration.parallel_map import chunk_ranges, parallel_map
from .. import logger


class Replicates(Serializable):
    """
    Configuration for replicate weight variance estimation.

    Replicates defines the structure of replicate weights in survey data for
    calculating proper standard errors that account for complex sample designs.
    Supports two variance estimation methods: Bootstrap and Balanced Repeated
    Replication (BRR).

    Replicate weights are commonly used by statistical agencies (Census Bureau, BLS,
    etc.) to enable users to calculate design-based standard errors without sharing
    the full sample design details (strata, clusters, etc.).

    Parameters
    ----------
    weight_stub : str
        Prefix for weight column names. For example, if weight_stub="weight_",
        the function looks for columns: weight_0, weight_1, ..., weight_n
        where weight_0 is the base weight and weight_1 through weight_n are
        the replicate weights.
    df : IntoFrameT | None, optional
        Dataframe containing the weight columns. Used to automatically detect
        the number of replicates. Default is None.
    n_replicates : int | None, optional
        Number of replicate weights (excluding the base weight). If None,
        will be inferred from df. Default is None.
    bootstrap : bool, optional
        Type of variance estimation:
        - True: Bootstrap variance (standard bootstrap resampling)
        - False: Balanced Repeated Replication (BRR) variance
        If you don't know which to use, use bootstrap=True. Default is False.

    Attributes
    ----------
    weight_stub : str
        The weight column prefix.
    n_replicates : int
        Number of replicate weights.
    bootstrap : bool
        Variance estimation method flag.
    rep_list : list[str]
        List of all weight column names (base + replicates).

    Raises
    ------
    Exception
        If neither df nor n_replicates is provided.

    Examples
    --------
    Infer number of replicates from dataframe:

    >>> from survey_kit.statistics.replicates import Replicates
    >>> replicates = Replicates(
    ...     df=df,
    ...     weight_stub="weight_",
    ...     bootstrap=True
    ... )
    >>> print(replicates.n_replicates)
    >>> print(replicates.rep_list)

    Specify number of replicates directly:

    >>> replicates = Replicates(
    ...     weight_stub="weight_",
    ...     n_replicates=80,
    ...     bootstrap=False  # Use BRR variance
    ... )

    Use with StatCalculator:

    >>> from survey_kit.statistics.calculator import StatCalculator
    >>> from survey_kit.statistics.statistics import Statistics
    >>>
    >>> stats = Statistics(stats=["mean", "median"], columns=["income"])
    >>> replicates = Replicates(weight_stub="weight_", n_replicates=80, bootstrap=True)
    >>>
    >>> sc = StatCalculator(
    ...     df=df,
    ...     statistics=stats,
    ...     weight="weight_0",
    ...     replicates=replicates
    ... )
    >>> sc.print()

    Use with multiple imputation:

    >>> from survey_kit.statistics.multiple_imputation import mi_ses_from_function
    >>>
    >>> arguments = {
    ...     "statistics": stats,
    ...     "replicates": replicates,
    ...     "weight": "weight_0"
    ... }
    >>>
    >>> mi_results = mi_ses_from_function(
    ...     delegate=StatCalculator,
    ...     df_implicates=srmi.df_implicates,
    ...     df_noimputes=weights_df,
    ...     arguments=arguments,
    ...     join_on=["Variable"]
    ... )

    Notes
    -----
    **Bootstrap variance** (bootstrap=True):
    - Standard bootstrap resampling variance estimation
    - SE = sqrt(Σ(θ̂ᵣ - θ̂₀)² / R) where θ̂₀ is the base weight estimate, θ̂ᵣ are replicate estimates, and R is number of replicates
    - Use when you generated your own bootstrap weights

    **BRR variance** (bootstrap=False):
    - Balanced Repeated Replication variance
    - Used by Census Bureau and other statistical agencies
    - SE = sqrt(4 Σ(θ̂ᵣ - θ̂)² / R) where θ̄ᵣ is the mean across all replicate estimates
    - Use when working with official government surveys that provide BRR weights

    The rep_list attribute provides all weight column names in order:
    [weight_0, weight_1, ..., weight_n] where weight_0 is the base weight.

    See Also
    --------
    StatCalculator : Calculate statistics with replicate weight SEs
    mi_ses_from_function : Combine replicate weights with multiple imputation
    """

    _save_suffix = "replicates"

    def __init__(
        self,
        weight_stub: str,
        df: IntoFrameT | None = None,
        n_replicates: int | None = None,
        bootstrap: bool = False,
        batch_size: int | None = None,
    ):
        """
        Parameters
        ----------
        batch_size : int | None, optional
            Number of replicate weights to batch together per group_by/agg
            pass in StatCalculator's fast batched replicate-SE path (only
            used when the request is eligible for that path - see
            StatCalculator._calculate_replicates). None (default) auto-sizes
            batches to target roughly 300 total expressions per pass,
            balancing speed against peak memory. Pass an explicit value to
            override for benchmarking or tuning. Has no effect on the
            fallback sequential path.
        """
        if n_replicates is None and df is None:
            message = "You must pass either df or n_replicates to Replicates"
            logger.error(message)
            raise Exception(message)

        if n_replicates is None:
            cols_replicates = columns_from_list(df=df, columns=f"{weight_stub}*")
            n_replicates = len(set(cols_replicates).difference([f"{weight_stub}0"]))
        elif df is not None:
            logger.info("Passed both df and n_replicates to Replicates, ignoring df")

        self.weight_stub = weight_stub
        self.n_replicates = n_replicates
        self.bootstrap = bootstrap
        self.batch_size = batch_size

        self.rep_list = [f"{weight_stub}{repi}" for repi in range(0, n_replicates + 1)]


class ReplicateStats(Serializable):
    """
    Estimates with replicate-weight standard errors: df_estimates and df_ses
    (one row per estimate), and optionally each replicate's estimates and the
    variance-covariance matrix. StatCalculator keeps one as
    .replicate_stats; MultipleImputation combines a list of them, one per
    implicate.
    """

    _save_suffix = "replicate_stats"

    def __init__(
        self,
        df_estimates: IntoFrameT | None = None,
        df_ses: IntoFrameT | None = None,
        df_replicates: IntoFrameT | None = None,
        bootstrap: bool = False,
        df_vcov: IntoFrameT | None = None,
        df_tidy: IntoFrameT | None = None,
        missing_cells_are_zero: bool = False,
    ):
        """
        Parameters
        ----------
        missing_cells_are_zero : bool, optional
            Whether an estimate row that's absent here means the value is
            0 rather than undefined - true of counts/sums/shares (e.g.
            [`tabulate`][survey_kit.statistics.tabulate.tabulate]: a
            category no row has is a 0 count), not of means/quantiles/
            coefficients. [`MultipleImputation`][survey_kit.statistics.multiple_imputation.MultipleImputation]
            uses it to fill a cell missing from some implicates with 0
            (estimate and SE) before combining, rather than averaging over
            only the implicates that have it. Default is False.
        df_vcov : IntoFrameT | None, optional
            Variance-covariance matrix of df_estimates, in long/pairwise form:
            for each join_on column, two copies suffixed "_1" and "_2" (row
            term, column term) plus one value column matching the single
            non-join_on column in df_estimates. Only meaningful when
            df_estimates has exactly one such column (e.g. a regression
            coefficient table) - this is how estimators like statsmodels/
            linearmodels report their coefficient covariance, and is what
            lets [`MultipleImputation`][survey_kit.statistics.multiple_imputation.MultipleImputation]
            and `.compare()` compute correct joint standard errors for
            contrasts between two rows (e.g. two coefficients) of the same
            fit, instead of assuming independence. Default is None (no
            covariance information - comparisons between correlated rows of
            the same fit will raise rather than guess).
        df_tidy : IntoFrameT | None, optional
            The underlying package's own native coefficient/summary table
            for this single fit (whatever columns it naturally has - term,
            estimate, SE, t/z, p-value, CI, R², ...), held as-is rather than
            normalized. Purely a per-fit diagnostic snapshot - unlike
            df_estimates/df_ses/df_vcov, it isn't combined across implicates
            by [`MultipleImputation`][survey_kit.statistics.multiple_imputation.MultipleImputation]
            (a single implicate's own t-stats/p-values/R² aren't valid MI
            inference to begin with, so there's nothing statistically
            meaningful to combine); each implicate's df_tidy just stays
            accessible via `mi_result.implicate_stats[i].df_tidy`. Default
            is None.
        """
        self.df_estimates = df_estimates
        self.df_ses = df_ses
        self.df_replicates = df_replicates
        self.bootstrap = bootstrap
        self.df_vcov = df_vcov
        self.df_tidy = df_tidy
        self.missing_cells_are_zero = missing_cells_are_zero

    def copy(self) -> ReplicateStats:
        return ReplicateStats(
            df_estimates=self.df_estimates,
            df_ses=self.df_ses,
            df_replicates=self.df_replicates,
            bootstrap=self.bootstrap,
            df_vcov=self.df_vcov,
            df_tidy=self.df_tidy,
            #   getattr: objects saved before this attribute existed
            missing_cells_are_zero=getattr(self, "missing_cells_are_zero", False),
        )

    def _df_ci(self, join_on: list[str], ci_level: float = 0.95):
        ci_multiple = norm.ppf(1 - (1 - ci_level) / 2, loc=0, scale=1)

        cols_stats = (
            nw.from_native(self.df_estimates)
            .lazy()
            .drop(join_on)
            .select(cs.numeric())
            .collect_schema()
            .names()
        )

        with_cis = [nw.col(coli) * ci_multiple for coli in cols_stats]
        return nw.from_native(self.df_ses).with_columns(with_cis).to_native()

    def filter(self, filter_expr: nw.Expr) -> ReplicateStats:
        #   Don't edit the underlying object
        self = self.copy()

        for dfi_name in self._df_attributes:
            apply_as_attribute(
                obj=self, df_name=dfi_name, nw_expr=filter_expr, nw_method="filter"
            )

        _invalidate_extras(self, "filter")
        return self

    def select(
        self, select_expr: nw.Expr | str | list[str] | list[nw.Expr]
    ) -> ReplicateStats:
        #   Don't edit the underlying object
        self = self.copy()

        cols_keep = select_columns(self.df_estimates, select_expr)

        for dfi_name in self._df_attributes:
            if dfi_name == "df_replicates":
                replicate_col = ["___replicate___"]
            else:
                replicate_col = []

            apply_as_attribute(
                obj=self,
                df_name=dfi_name,
                nw_expr=cols_keep + replicate_col,
                nw_method="select",
            )
        _invalidate_extras(self, "select")
        return self

    def with_columns(self, with_expr: nw.Expr | list[nw.Expr]) -> ReplicateStats:
        #   Don't edit the underlying object
        self = self.copy()

        for dfi_name in self._df_attributes:
            apply_as_attribute(
                obj=self, df_name=dfi_name, nw_expr=with_expr, nw_method="with_columns"
            )

        _invalidate_extras(self, "with_columns")
        return self

    def sort(
        self,
        sort_expr: nw.Expr | list[nw.Expr] | str | list[str],
        join_on: list[str] | None = None,
        order: pl.DataFrame | None = None,
        descending: bool | list[bool] = False,
    ) -> ReplicateStats:
        """
        Sort by sort_expr, evaluated on df_estimates only; every other table
        (df_ses, df_replicates, df_tidy if it has the join_on columns,
        df_vcov's {id}_1/{id}_2) is reordered to follow it, so rows stay
        aligned even when sorting by a value column. `descending` is a bool
        (or one per sort key). `order` (from sort_order()) can be passed to
        follow an order computed elsewhere.
        Without join_on (or order) each table is sorted independently by
        the expression, which only keeps them aligned when sorting by id
        columns.
        """
        #   Don't edit the underlying object
        self = self.copy()

        if join_on is None and order is None:
            for dfi_name in self._df_attributes:
                apply_as_attribute(
                    obj=self,
                    df_name=dfi_name,
                    nw_expr=sort_expr,
                    nw_method="sort",
                    descending=descending,
                )
            return self

        if order is None:
            order = sort_order(self.df_estimates, sort_expr, join_on, descending)
        join_on = [c for c in order.columns if c != _SORT_ORDER]

        for dfi_name in ("df_estimates", "df_ses", "df_replicates", "df_tidy", "df_vcov"):
            setattr(
                self,
                dfi_name,
                reorder_by_order(getattr(self, dfi_name), order, join_on),
            )
        return self

    def drop(
        self, drop_expr: nw.Expr | list[nw.Expr] | str | list[str]
    ) -> ReplicateStats:
        #   Don't edit the underlying object
        self = self.copy()

        for dfi_name in self._df_attributes:
            apply_as_attribute(
                obj=self, df_name=dfi_name, nw_expr=drop_expr, nw_method="drop"
            )

        _invalidate_extras(self, "drop")
        return self

    def rename(self, d_rename: dict[str, str]) -> ReplicateStats:
        #   Don't edit the underlying object
        self = self.copy()

        for dfi_name in self._df_attributes:
            apply_as_attribute(
                obj=self, df_name=dfi_name, nw_expr=d_rename, nw_method="rename"
            )

        _invalidate_extras(self, "rename")
        return self

    def filter_values(self, values: list[str] | str, column: str) -> ReplicateStats:
        """
        Keep only rows of id column `column` in `values` - df_estimates,
        df_ses, df_replicates, df_tidy (if it has the column) and df_vcov
        (rows where both {column}_1 and {column}_2 are in `values`).
        """
        self = self.copy()
        values = list_input(values)
        for attr in ("df_estimates", "df_ses", "df_replicates", "df_tidy"):
            setattr(self, attr, filter_values_in_df(getattr(self, attr), values, [column]))
        self.df_vcov = filter_values_in_df(
            self.df_vcov, values, [f"{column}_1", f"{column}_2"]
        )
        return self

    def rename_values(
        self,
        column: str,
        mapping: dict[str, str] | None = None,
        expr_fn: Callable | None = None,
    ) -> ReplicateStats:
        """
        Rename the values of id column `column` in df_estimates, df_ses,
        df_replicates, df_tidy (if it has the column) and df_vcov's
        {column}_1/{column}_2.
        """
        self = self.copy()
        for attr in ("df_estimates", "df_ses", "df_replicates", "df_tidy"):
            setattr(
                self,
                attr,
                rename_values_in_df(getattr(self, attr), mapping, expr_fn, [column]),
            )
        self.df_vcov = rename_values_in_df(
            self.df_vcov, mapping, expr_fn, [f"{column}_1", f"{column}_2"]
        )
        return self

    def pipe(self, function: Callable, *args, **kwargs) -> None:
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
        None.

        """
        #   Don't edit the underlying object
        self = self.copy()

        for dfi_name in self._df_attributes:
            dfi = getattr(self, dfi_name)
            if dfi is not None:
                setattr(
                    self,
                    dfi_name,
                    nw.to_native(function(nw.from_native(dfi), *args, **kwargs)),
                )

        _invalidate_extras(self, "pipe")
        return self

    def concat_with(
        self,
        rs_concat: ReplicateStats,
        join_on_self: list[str] | None = None,
        join_on_concat: list[str] | None = None,
        how: str = "horizontal",
    ) -> ReplicateStats:
        #   Don't edit the underlying object
        self = self.copy()

        def _concat_df(df: IntoFrameT, df_join: IntoFrameT) -> IntoFrameT:
            #   AdapterStats (and any StatCalculator not built from
            #   replicate weights) has df_replicates=None - nothing to
            #   join/stack there, so pass that attribute through as None
            #   rather than crashing on it.
            if df is None or df_join is None:
                return None

            if how == "horizontal":
                columns = safe_columns(df)
                replicate_col_name = "___replicate___"
                if replicate_col_name in columns:
                    replicate_col = [replicate_col_name]
                else:
                    replicate_col = []

                result = join_wrapper(
                    df,
                    df_join,
                    on=None,
                    left_on=join_on_self + replicate_col,
                    right_on=join_on_concat + replicate_col,
                    how="left",
                    nulls_equal=True,
                )
                return match_eagerness(df, result)
            elif how == "vertical":
                result = concat_wrapper([df, df_join], how="diagonal")
                return match_eagerness(df, result)

        for dfi in self._df_attributes:
            setattr(
                self,
                dfi,
                _concat_df(df=getattr(self, dfi), df_join=getattr(rs_concat, dfi)),
            )
        #   A vertical concat of two df_vcov's is well-defined: stack them
        #   block-diagonally (terms in one object are taken as uncorrelated
        #   with terms in the other, the same independence assumption
        #   .compare() makes between separate objects).
        stacked_vcov = None
        if (
            how == "vertical"
            and self.df_vcov is not None
            and rs_concat.df_vcov is not None
        ):
            stacked_vcov = match_eagerness(
                self.df_vcov,
                concat_wrapper([self.df_vcov, rs_concat.df_vcov], how="diagonal"),
            )
            self.df_vcov = None  # already handled; don't warn about dropping it

        _invalidate_extras(self, "concat_with")
        self.df_vcov = stacked_vcov if stacked_vcov is not None else self.df_vcov
        return self

    @property
    def _df_attributes(self) -> list[str]:
        return ["df_estimates", "df_ses", "df_replicates"]


def print_se_table(
    df_estimates: IntoFrameT,
    df_ses: IntoFrameT,
    display_all_vars: bool = True,
    display_max_vars: int = 20,
    round_output: bool | int = True,
    sort_vars: list | None = None,
    cols_round: list | None = None,
    cols_n: list | None = None,
    round_all: bool = True,
    estimates_per_page: int = 0,
    sub_log: logging = None,
):
    if sub_log is None:
        sub_log = logger

    #   f_print = print
    #   f_print_args = dict(flush=True)
    f_print_args = {}
    f_print = sub_log.info

    sort_vars = list_input(sort_vars)
    cols_n = list_input(cols_n)
    cols_round = list_input(cols_round)

    nw_estimates = NarwhalsType(df_estimates)
    nw_ses = NarwhalsType(df_ses)

    df_estimates = nw_estimates.to_polars().lazy().collect()
    df_ses = nw_ses.to_polars().lazy().collect()

    stat_vars = df_estimates.drop(sort_vars).collect_schema().names()
    if round_output:
        if type(round_output) is bool:
            round_digits = 4
        else:
            round_digits = round_output

        if round_all and len(cols_n) == 0 and len(cols_round) == 0:
            cols_round = stat_vars

        df_estimates = drb_round_table(
            df=df_estimates,
            columns=cols_round,
            columns_n=cols_n,
            round_all=False,
            digits=round_digits,
        )
        df_ses = drb_round_table(
            df=df_ses,
            columns=cols_round,
            columns_n=cols_n,
            round_all=False,
            digits=round_digits,
        )

    col_row_index = "___estimate_row_count___"
    col_estimate_type = "___estimate_type___"

    df_display = pl.concat(
        [
            df_estimates.with_columns(
                pl.lit("Estimate").alias(col_estimate_type)
            ).with_row_index(col_row_index),
            df_ses.with_columns(pl.lit("SE").alias(col_estimate_type)),
        ],
        how="diagonal_relaxed",
    ).lazy()

    df_display = df_display.sort(sort_vars + [col_estimate_type]).with_columns(
        pl.col(col_row_index).forward_fill()
    )
    df_display = df_display.sort([col_row_index] + [col_estimate_type])

    #   Clear extraneous information
    with_clear = []
    c_est = pl.col(col_estimate_type)
    for coli in sort_vars:
        c_col = pl.col(coli)
        with_clear.append(
            pl.when(c_est == "SE")
            .then(pl.lit(""))
            .otherwise(c_col.cast(pl.String))
            .alias(coli)
        )

    df_display = (
        df_display.with_columns(with_clear).drop(col_estimate_type).drop(col_row_index)
    )

    with pl.Config(fmt_str_lengths=50) as cfg:
        #   Basic formatting
        cfg.set_tbl_cell_alignment("RIGHT")
        cfg.set_tbl_hide_column_data_types(True)
        cfg.set_tbl_hide_dataframe_shape(True)
        cfg.set_thousands_separator(True)
        cfg.set_tbl_width_chars(600)
        cfg.set_tbl_cols(len(df_display.lazy().collect_schema()))
        cfg.set_fmt_float("mixed")

        df_display = df_display.lazy().collect()
        n_rows = df_display.height
        cfg.set_tbl_rows(n_rows)

        if estimates_per_page > 0 and n_rows > estimates_per_page:
            slices = math.ceil(n_rows / (estimates_per_page * 2))

            for slicei in range(slices):
                f_print(
                    df_display.slice(
                        offset=estimates_per_page * 2 * slicei,
                        length=estimates_per_page * 2,
                    ),
                    **f_print_args,
                )
        else:
            f_print(df_display, **f_print_args)

    return nw_estimates.from_polars(df_display)


class _ReplicateSEReturn:
    def __init__(
        self,
        df_estimates: IntoFrameT,
        df_ses: IntoFrameT,
        df_replicates: IntoFrameT,
        bootstrap: bool,
    ):
        self.df_estimates = df_estimates
        self.df_ses = df_ses
        self.df_replicates = df_replicates
        self.bootstrap = bootstrap


def complete_cells_with_zero(
    df: IntoFrameT,
    join_on: list[str],
    df_keys: pl.DataFrame,
    group: str | None = None,
) -> IntoFrameT:
    """
    For count-type results (missing_cells_are_zero - e.g. tabulate): give
    df a row for every join_on combination in df_keys, with 0 for every
    numeric statistic where it had none. With `group` (e.g. the replicate
    number column), every cell is completed within each value of group.
    Done in polars with nulls_equal=True, since a key may be null.
    """
    nw_type = NarwhalsType(df)
    df_pl = nw_type.to_polars().lazy().collect()

    keys = join_on + ([group] if group else [])
    df_keysi = df_keys.select(join_on).with_columns(
        [pl.col(c).cast(df_pl.schema[c]) for c in join_on]
    )
    if group:
        df_keysi = df_keysi.join(df_pl.select(group).unique(maintain_order=True), how="cross")
    if df_pl.height == df_keysi.height:
        return df

    cols_fill = [
        c for c in df_pl.columns if c not in keys and df_pl.schema[c].is_numeric()
    ]
    df_pl = df_keysi.join(
        df_pl, on=keys, how="left", nulls_equal=True, maintain_order="left"
    ).with_columns([pl.col(c).fill_null(0) for c in cols_fill])
    return nw_type.from_polars(df_pl)


def unique_cells(dfs: list[IntoFrameT], join_on: list[str]) -> pl.DataFrame:
    """The join_on combinations in any of dfs, in order of first appearance"""
    return (
        pl.concat(
            [
                NarwhalsType(dfi).to_polars().lazy().select(join_on).collect()
                for dfi in dfs
            ],
            how="vertical_relaxed",
        )
        .unique(subset=join_on, keep="first", maintain_order=True)
    )


def replicates_ses_from_function(
    delegate: Callable,
    join_on: list[str],
    arguments: dict | None = None,
    weight_argument_name: str = "weight",
    weights: list | None = None,
    weight_stub: str = "",
    weight_count: int = 0,
    replicate_name: str = "___replicate___",
    df: pl.LazyFrame | pl.DataFrame | None = None,
    df_argument_name: str = "df",
    bootstrap: bool = False,
    missing_cells_are_zero: bool = False,
    parallel: bool | CallInputs = False,
    replicates_per_job: int = 0,
) -> _ReplicateSEReturn:
    """
    Take an arbitrary estimation function (delegate)
        with some set of kwargs arguments and repeat the estimation
        for replicate weight or bootstraps

    Parameters
    ----------
    delegate
        A method to call to esimate some statistics
        To be returned as a polars dataframe
    arguments : dict, optional
        kwargs arguments for the delegate method.  Default is none (besides weight)

    join_on : list
        The column names to "join" the estimates together by across replicates
        The identifiers for each estimate.  i.e. if the table is ["Variable","Estimate"]
            then join_on = ["Variable"] because the variable name is
            the identifier for the statistics to be compared across replicates
        If the table is a set of estimates by state, i.e. ["Variable", "st", "Estimate"]
            Then join_on = ["Variable", "st"] as the comparisons across replicates
            should be made by variable-state combination
    weights:list | None, optional
        Pass the replicate/bootstrap weights as a list. The default is None.
    weight_stub:str, optional
        Pass the replicate/bootstrap weights as a stub and a count from 0-weight_count
        As an exmaple if  marsupwt_ is the stub and 2 is the count,
        weights would be set to ["marsupwt_0","marsupwt_1","marsupwt_2"]
    replicate_name:str, optional
        Name of variable that holds the replicate #.  Defaults to "___replicate___"
    bootstrap : bool, optional
        Is this a bootstrap calculation rather than replicate factors. The default is False.
        This affects the SE calculation
    missing_cells_are_zero : bool, optional
        For count-type delegates (e.g. tabulate): a cell (join_on
        combination) that some replicate doesn't return is 0 in that
        replicate - estimate and replicate values - rather than left out
        of its SE. The default is False.
    parallel : bool | CallInputs, optional
        Run the replicates as orchestrator jobs, in chunks: True shares the
        machine (CallInputs.budget()), or pass a CallInputs. The delegate
        and df are saved once for the jobs, so the delegate must be
        picklable (dill) and df is read back as a lazy frame. The default
        is False (in this process).
    replicates_per_job : int, optional
        Replicates per job with parallel. 0 (the default) = one job for
        each that runs at once.
    Returns
    -------
    tuple of 3 polars DataFrames and a boolean
        (df_estimates,
         df_ses,
         df_replicates,
         bootstrap)
    """

    if arguments is None:
        arguments = {}

    if weights is None:
        weights = [f"{weight_stub}{i}" for i in range(0, weight_count + 1)]

    n_replicates = len(weights) - 1

    shared = dict(
        delegate=delegate,
        join_on=join_on,
        arguments=arguments,
        weight_argument_name=weight_argument_name,
        weights=weights,
        replicate_name=replicate_name,
        df=df,
        df_argument_name=df_argument_name,
    )
    if parallel:
        chunks = chunk_ranges(len(weights), parallel, replicates_per_job)
        logger.info(f"Running {len(weights)} replicates in {len(chunks)} job(s)")
        df_replicates = concat_wrapper(
            parallel_map(
                _replicates_ses_from_function_sequential,
                chunks=[dict(replicates=list(chunk)) for chunk in chunks],
                shared=shared,
                parallel=parallel,
            ),
            how="vertical",
        )
        #   eager, unless df was lazy (as the in-process loop returns it)
        if df is None or not isinstance(nw.from_native(df), nw.LazyFrame):
            df_replicates = nw.from_native(df_replicates).lazy().collect().to_native()
    else:
        df_replicates = _replicates_ses_from_function_sequential(**shared)

    if missing_cells_are_zero:
        df_replicates = complete_cells_with_zero(
            df_replicates,
            join_on=join_on,
            df_keys=unique_cells([df_replicates], join_on),
            group=replicate_name,
        )

    (df_estimates, df_ses) = ses_from_replicates(
        df_replicates=df_replicates,
        join_on=join_on,
        n_replicates=n_replicates,
        bootstrap=bootstrap,
        replicate_name=replicate_name,
    )

    return _ReplicateSEReturn(
        df_estimates=df_estimates,
        df_ses=df_ses,
        df_replicates=df_replicates,
        bootstrap=bootstrap,
    )


def _replicates_ses_from_function_sequential(
    delegate: Callable,
    join_on: list[str],
    weights: list,
    arguments: dict | None = None,
    weight_argument_name: str = "weight",
    replicate_name: str = "___replicate___",
    df: IntoFrameT | None = None,
    df_argument_name: str = "df",
    replicates: list[int] | None = None,
) -> IntoFrameT:
    """The delegate for each weight (replicates: their indices; None = all)."""
    if arguments is None:
        arguments = {}

    df_replicates = None

    for replicate_number, weighti in enumerate(weights):
        if replicates is None or replicate_number in replicates:
            df_replicatesi = _replicates_ses_from_function_one_replicate(
                delegate=delegate,
                weight=weighti,
                replicate_number=replicate_number,
                arguments=arguments.copy(),
                weight_argument_name=weight_argument_name,
                replicate_name=replicate_name,
                df=df,
                df_argument_name=df_argument_name,
            )

            if df_replicates is None:
                df_replicates = df_replicatesi
            else:
                df_replicates = concat_wrapper(
                    [df_replicates, df_replicatesi], how="vertical"
                )

            if replicate_number % 5 == 0:
                logger.info(f"{replicate_number}[!n]")
            else:
                logger.info(".[!n]")
            if replicate_number % 50 == 0 and replicate_number > 0:
                logger.info("")

    print("")

    return df_replicates


def _replicates_ses_batched(
    df: IntoFrameT,
    column_stats: dict[str, list[str]],
    by_cols: list[str],
    weight_list: list[str],
    batch_size: int | None = None,
    quantile_interpolated: bool = False,
    quantile_interpolated_interval: int = 2500,
    stacked: bool = False,
    replicate_name: str = "___replicate___",
) -> tuple[dict[int, IntoFrameT] | IntoFrameT | None, bool]:
    """
    Fast batched alternative to _replicates_ses_from_function_sequential,
    specifically for StatCalculator's own calculate_by-driven replicate-SE
    computation (see StatCalculator._calculate_replicates for the
    eligibility check gating when this is used).

    Splits column_stats by stat type (_split_batchable_column_stats) and
    dispatches each to its batched builder (_batched_simple_stats,
    _batched_gini, _batched_quantiles or, when quantile_interpolated=True,
    _batched_quantiles_interpolated), then joins each replicate's slice
    across builders into one combined per-replicate table - the same shape
    calculate_by would produce for that single weight.

    Returns ({replicate_index: combined per-replicate table}, True) when
    every requested stat is batchable - or with stacked=True, (one table
    of every replicate's rows, keyed by by_cols + replicate_name, True),
    so callers reshape and merge once instead of once per replicate
    weight - or (None, False) if column_stats
    contains anything _is_batchable_stat doesn't recognize - callers must
    fall back to the existing sequential path entirely in that case, not
    partially apply this.
    """
    (simple_stats, quantile_stats, gini_stats, has_unbatchable) = (
        _split_batchable_column_stats(column_stats)
    )
    if has_unbatchable:
        return (None, False)

    #   Every builder sizes its own batches (by rows and expressions,
    #       within basic_calculations._BATCH_CELLS) unless the caller set one
    batch_size_long = batch_size

    simple_results = (
        _batched_simple_stats(
            df=df,
            column_stats=simple_stats,
            by_cols=by_cols,
            weight_list=weight_list,
            batch_size=batch_size_long,
            stacked=stacked,
            replicate_name=replicate_name,
        )
        if len(simple_stats)
        else {}
    )
    #   Quantiles and gini: small data, plain quantiles - the long builder
    #       for quantiles; otherwise one sorted pass per column shared by
    #       both (_batched_sorted_stats)
    gini_results = {}
    quantile_results = {}
    if len(quantile_stats) or len(gini_stats):
        n_rows = _collected_polars(df).height
        if not quantile_interpolated and _use_long_layout(n_rows, len(weight_list)):
            if len(gini_stats):
                gini_results = _batched_gini(
                    df=df,
                    column_stats=gini_stats,
                    by_cols=by_cols,
                    weight_list=weight_list,
                    batch_size=batch_size_long,
                    stacked=stacked,
                    replicate_name=replicate_name,
                )
            if len(quantile_stats):
                quantile_results = _batched_quantiles(
                    df=df,
                    column_stats=quantile_stats,
                    by_cols=by_cols,
                    weight_list=weight_list,
                    batch_size=batch_size_long,
                    stacked=stacked,
                    replicate_name=replicate_name,
                )
        else:
            quantile_results = _batched_sorted_stats(
                df=df,
                quantile_stats=quantile_stats,
                gini_stats=gini_stats,
                by_cols=by_cols,
                weight_list=weight_list,
                batch_size=batch_size_long,
                quantile_interpolated=quantile_interpolated,
                interpolated_interval=quantile_interpolated_interval,
                stacked=stacked,
                replicate_name=replicate_name,
            )

    #   calculate_by always has a complete by-group anchor to full-join
    #   everything onto - its own simple-stats group_by runs on the
    #   unfiltered table (per-stat null/filter conditions only affect the
    #   stat VALUE, never which by-groups appear as rows), even when zero
    #   simple stats are requested (group_by(by).agg([]) still returns
    #   every group). _batched_quantiles/_batched_quantiles_interpolated/
    #   _batched_gini all filter out a by-group entirely if the target
    #   column is null/missing for every row in it (e.g. a subgroup with
    #   no valid responses) - without this anchor, a quantile-only or
    #   gini-only request would silently drop that by-group's row instead
    #   of producing it with null values, unlike calculate_by.
    by_anchor = (
        nw.from_native(df).lazy().select(by_cols).unique().collect().sort(by_cols).to_native()
        if len(by_cols)
        else None
    )

    if stacked:
        return (
            _stack_replicate_results(
                builder_results=[simple_results, gini_results, quantile_results],
                by_cols=by_cols,
                by_anchor=by_anchor,
                n_replicates=len(weight_list),
                replicate_name=replicate_name,
            ),
            True,
        )

    per_replicate_tables = {}
    for r in range(len(weight_list)):
        parts = [
            d[r] for d in (simple_results, gini_results, quantile_results) if r in d
        ]
        if len(by_cols):
            combined = by_anchor
            for part in parts:
                combined = join_wrapper(
                    combined, part, on=by_cols, how="full", nulls_equal=True
                )
        else:
            combined = parts[0]
            for part in parts[1:]:
                combined = concat_wrapper([combined, part], how="horizontal")
        per_replicate_tables[r] = combined

    return (per_replicate_tables, True)


def _stack_replicate_results(
    builder_results: list[dict[int, IntoFrameT] | IntoFrameT],
    by_cols: list[str],
    by_anchor: IntoFrameT | None,
    n_replicates: int,
    replicate_name: str,
) -> IntoFrameT:
    """
    Stack each batched builder's per-replicate tables (or take the table
    it already stacked) into one table keyed by by_cols + replicate_name,
    and join the builders together once on
    those keys - the same rows the per-replicate joins in
    _replicates_ses_batched produce, for every replicate at once. Every
    by-group appears in every replicate (by_anchor x replicates), as
    calculate_by's anchor guarantees for a single weight.
    """
    #   The builders compute in polars and return polars tables of one
    #       schema each, so stack them in polars directly
    def stack(tables: dict[int, IntoFrameT] | IntoFrameT) -> pl.DataFrame:
        if not isinstance(tables, dict):
            return nw.from_native(tables).lazy().collect().to_polars()
        return pl.concat(
            [
                nw.from_native(table)
                .lazy()
                .collect()
                .to_polars()
                .with_columns(pl.lit(r, dtype=pl.Int32).alias(replicate_name))
                for r, table in tables.items()
            ],
            how="vertical_relaxed",
        )

    stacks = [
        stack(results)
        for results in builder_results
        if not isinstance(results, dict) or len(results)
    ]

    keys = by_cols + [replicate_name]
    if by_anchor is not None:
        combined = stack({r: by_anchor for r in range(n_replicates)})
    else:
        #   No by-groups: one row per replicate in every builder's table
        (combined, stacks) = (stacks[0], stacks[1:])

    for part in stacks:
        combined = join_wrapper(combined, part, on=keys, how="full", nulls_equal=True)

    return combined


def _replicates_ses_from_function_one_replicate(
    delegate: Callable,
    weight: str,
    replicate_number: int,
    arguments: dict | None = None,
    weight_argument_name: str = "weight",
    replicate_name: str = "___replicate___",
    df: IntoFrameT | None = None,
    df_argument_name: str = "df",
) -> IntoFrameT:
    arguments[weight_argument_name] = weight
    if df is not None:
        arguments[df_argument_name] = df

    df_replicatesi = (
        nw.from_native(delegate(**arguments)).with_columns(
            nw.lit(replicate_number).cast(nw.Int16).alias(replicate_name)
        )
    ).to_native()

    return df_replicatesi


def ses_from_replicates(
    df_replicates: IntoFrameT,
    join_on: list[str],
    n_replicates: int,
    bootstrap: bool = False,
    replicate_name: str = "___replicate___",
) -> tuple[IntoFrameT, IntoFrameT]:
    """
    Take a dataframe of replicate (or bootstrap) weight estimates
        and calculate the SEs
    Parameters
    ----------
    df_replicates : IntoFrameT
        The table f replicate estimates
    join_on : list[str]
        The column names to "join" the estimates together by across replicates
        The identifiers for each estimate.  i.e. if the table is ["Variable","Estimate"]
            then join_on = ["Variable"] because the variable name is
            the identifier for the statistics to be compared across replicates
        If the table is a set of estimates by state, i.e. ["Variable", "st", "Estimate"]
            Then join_on = ["Variable", "st"] as the comparisons across replicates
            should be made by variable-state combination
    n_replicates:int
        The number of replicates (or bootstrap) estimates
    bootstrap : bool, optional
        Is this a bootstrap calculation rather than replicate factors. The default is False.
        This affects the SE calculation
    replicate_name : str
        The name of the column with the replicate number.  The default is "___replicate___"

    Returns
    -------
    tuple of Narwhals DataFrames
        (df_estimates,
         df_ses)
    """

    nw_type = NarwhalsType(df_replicates)
    df_replicates = nw_type.safe_to_narwhals()
    c_replicate = nw.col(replicate_name)
    stat_variables = (
        df_replicates.drop(join_on).drop(replicate_name).collect_schema().names()
    )

    #   Not the keys: a null by column is the total row
    schema = df_replicates.collect_schema()
    cols_numeric = [c for c in stat_variables if schema[c].is_numeric()]
    #   Integer statistics (counts) as floats first: a NaN fill turns them
    #       to floats in polars, and pyarrow can't put a NaN in an integer
    df_replicates = df_replicates.with_columns(
        [
            nw.col(c).cast(nw.Float64)
            for c in cols_numeric
            if not schema[c].is_float()
        ]
    )
    df_replicates = fill_missing(
        df_replicates,
        columns=cols_numeric,
        value=float("nan"),
    )
    df_replicates = nw.from_native(df_replicates)

    #   Each estimate's SE as a window over join_on on the replicate table
    #       itself, then keep the replicate-0 rows: one row per estimate, in
    #       the same order as df_estimates (a group_by wouldn't keep any
    #       order, and re-ordering it afterwards costs a join)
    is_replicate = c_replicate != 0
    df_estimates = df_replicates.filter(c_replicate == 0).drop(replicate_name)
    if bootstrap:
        #   Centered on the mean of the bootstrap estimates (replicates 1..R)
        scale = 1 / n_replicates
        with_mus = [
            nw.when(is_replicate)
            .then(nw.col(coli))
            .mean()
            .over(join_on)
            .alias(f"___mu{coli}")
            for coli in stat_variables
        ]
    else:
        #   Replicate factors: centered on the full-sample estimate (replicate 0)
        scale = 4 / n_replicates
        df_replicates = df_replicates.with_columns(cs.boolean().cast(nw.Int8))
        with_mus = [
            nw.col(coli)
            .first()
            .over(join_on, order_by=[replicate_name])
            .alias(f"___mu{coli}")
            for coli in stat_variables
        ]

    with_ses = [
        (
            scale
            * nw.when(is_replicate)
            .then((nw.col(coli) - nw.col(f"___mu{coli}")) ** 2)
            .sum()
            .over(join_on)
        )
        .sqrt()
        .alias(coli)
        for coli in stat_variables
    ]

    #   An estimate with no replicate estimates at all has no SE (null,
    #       not 0) - counted over every row, before keeping replicate 0
    has_replicates = "___has_replicates___"

    def is_missing(column: str) -> nw.Expr:
        return nw.col(column).is_null() | nw.col(column).is_nan().fill_null(False)

    df_ses = (
        df_replicates.with_columns(with_mus)
        .with_columns(
            with_ses
            + [(is_replicate.cast(nw.Int64).sum().over(join_on) > 0).alias(has_replicates)]
            #   A missing estimate in the rows the SE uses makes the SE
            #       missing. polars' sum gives NaN there, but pandas' skips
            #       NaN and would give 0. Nulls too: DuckDB 1.x reads the NaN
            #       filled in above as null, and its sum also gives 0.
            + [
                (
                    ((is_replicate & is_missing(coli)) if bootstrap else is_missing(coli))
                    .cast(nw.Int64)
                    .sum()
                    .over(join_on)
                ).alias(f"___nan{coli}")
                for coli in stat_variables
            ]
        )
        .filter(c_replicate == 0)
        .with_columns(
            [
                nw.when(nw.col(has_replicates) & (nw.col(f"___nan{coli}") == 0))
                .then(nw.col(coli))
                .alias(coli)
                for coli in stat_variables
            ]
        )
        .select(join_on + stat_variables)
    )

    df_estimates = fill_missing(df_estimates, value=None)
    df_ses = fill_missing(df_ses, value=None)
    return df_estimates, df_ses


def rename_values_in_df(
    df: IntoFrameT | None,
    mapping: dict[str, str] | None,
    expr_fn: Callable | None,
    columns: list[str],
) -> IntoFrameT | None:
    """
    Rename the values of whichever of `columns` df has, via mapping
    (old -> new) or expr_fn (nw.Expr -> nw.Expr); None passes through.
    """
    if df is None:
        return None
    if (mapping is None) == (expr_fn is None):
        raise ValueError("rename_values(): pass exactly one of mapping/expr_fn.")

    if expr_fn is None:

        def expr_fn(c):
            out = c
            for old, new in mapping.items():
                out = nw.when(c == nw.lit(old)).then(nw.lit(new)).otherwise(out)
            return out

    nw_df = nw.from_native(df)
    present = set(nw_df.lazy().collect_schema().names())
    exprs = [expr_fn(nw.col(c)).alias(c) for c in columns if c in present]
    if not exprs:
        return df
    return nw_df.with_columns(exprs).to_native()


def filter_values_in_df(
    df: IntoFrameT | None, values: list[str], columns: list[str]
) -> IntoFrameT | None:
    """
    Keep rows where every one of `columns` that df has is in `values`;
    df without any of them (or None) passes through untouched.
    """
    if df is None:
        return None
    nw_df = nw.from_native(df)
    present = set(nw_df.lazy().collect_schema().names())
    cols = [c for c in columns if c in present]
    if not cols:
        return df
    return nw_df.filter(*[nw.col(c).is_in(values) for c in cols]).to_native()


def match_eagerness(df: IntoFrameT, result: IntoFrameT) -> IntoFrameT:
    """
    join_wrapper()/concat_wrapper() run through a narwhals .lazy() pipeline
    and, for a bare native df, hand back a lazy result - re-collect to
    match df's own eager/lazy-ness (a no-op if df was already lazy).
    """
    if isinstance(nw.from_native(df), nw.LazyFrame):
        return result
    return nw.from_native(result).lazy().collect().to_native()


def _invalidate_extras(obj, method_name: str) -> None:
    """
    df_vcov's rows are pairwise (term_1, term_2), and df_tidy's columns are
    whatever the source package happens to call them - neither has the
    "join_on columns + one value column per join_on group" shape every
    other attribute in _df_attributes has, so neither can be reshaped by
    the same generic filter/select/rename/... expression. Doing so silently
    would leave them referencing dropped/renamed terms or stale columns, so
    drop both instead; callers who need them after a reshape should
    recompute from the original implicate results.
    """
    for attr, reason in (
        ("df_vcov", "its rows are term-pairs, not join_on groups"),
        ("df_tidy", "its columns are the source package's own, not join_on-shaped"),
    ):
        if getattr(obj, attr, None) is not None:
            logger.warning(
                f"{type(obj).__name__}.{method_name}() cannot reshape {attr} "
                f"({reason}) - dropping it."
            )
            setattr(obj, attr, None)


def select_columns(df: IntoFrameT, select_expr) -> list[str]:
    """
    Resolve a select argument to column names: strings (with "*" wildcards)
    as before; polars/narwhals expressions by running them against df's
    schema and keeping the names they produce (so pl.col("^x.*$"),
    pl.exclude(...), nw.col(...) etc. all work). Same pl/nw rules as
    apply_as_attribute.
    """
    items = list_input(select_expr)
    if expression_kind(items) is None:
        return columns_from_list(df, columns=items)

    df_lazy = nw.from_native(df).lazy()
    return apply_expr(df_lazy, "select", items).collect_schema().names()


_SORT_ORDER = "___sort_order___"


def sort_order(
    df_estimates: IntoFrameT,
    sort_expr,
    join_on: list[str],
    descending: bool | list[bool] = False,
) -> pl.DataFrame:
    """
    Sort df_estimates by sort_expr and return its join_on keys in that order
    (plus a row-order column), to reorder every other table to match.
    """
    holder = type("_Holder", (), {})()
    holder.df_estimates = df_estimates
    apply_as_attribute(
        holder, "df_estimates", sort_expr, "sort", descending=descending
    )
    keys = nw.from_native(holder.df_estimates).lazy().select(join_on).collect()
    return keys.to_polars().with_row_index(_SORT_ORDER)


def _attach_order(df, order, left_keys, right_keys, name):
    order_sub = order.select(right_keys + [_SORT_ORDER]).rename({_SORT_ORDER: name})
    return join_wrapper(
        df,
        order_sub,
        on=None,
        left_on=left_keys,
        right_on=right_keys,
        how="left",
        nulls_equal=True,
    )


def reorder_by_order(
    df: IntoFrameT | None, order: pl.DataFrame, join_on: list[str]
) -> IntoFrameT | None:
    """
    Reorder df's rows to follow `order` (from sort_order()). Frames without
    the join_on columns, and None, pass through untouched. For a df_vcov-style
    long matrix (join_on columns suffixed "_1"/"_2") rows are ordered by the
    row term and then the column term. Rows whose keys aren't in `order` go last.
    """
    if df is None:
        return None
    cols = nw.from_native(df).lazy().collect_schema().names()

    if all(k in cols for k in join_on):
        out = _attach_order(df, order, join_on, join_on, "___o1___")
        sort_by = ["___o1___"]
    elif any(f"{k}_1" in cols for k in join_on):
        #   keys without a _1/_2 version (e.g. group columns) are shared
        left_1 = [f"{k}_1" if f"{k}_1" in cols else k for k in join_on]
        left_2 = [f"{k}_2" if f"{k}_2" in cols else k for k in join_on]
        out = _attach_order(df, order, left_1, join_on, "___o1___")
        out = _attach_order(out, order, left_2, join_on, "___o2___")
        sort_by = ["___o1___", "___o2___"]
    else:
        return df

    nw_out = nw.from_native(out).lazy()
    if "___replicate___" in cols:
        sort_by = sort_by + ["___replicate___"]
    nw_out = nw_out.sort(sort_by, nulls_last=True).drop(
        [c for c in ("___o1___", "___o2___") if c in sort_by]
    )
    return match_eagerness(df, nw_out.to_native())


def apply_as_attribute(obj, df_name: str, nw_expr, nw_method: str, **kwargs):
    dfi = getattr(obj, df_name)

    if dfi is not None:
        setattr(
            obj,
            df_name,
            apply_expr(dfi, nw_method, nw_expr, name=df_name, **kwargs),
        )
