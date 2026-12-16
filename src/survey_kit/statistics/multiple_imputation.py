from __future__ import annotations
from typing import Callable

import logging
import narwhals as nw
import narwhals.selectors as cs
from narwhals.typing import IntoFrameT
import numpy as np
import polars as pl
import polars.selectors as pl_cs
from pathlib import Path
import scipy
from copy import deepcopy, copy


import tempfile
from scipy import stats as scipy_stats


from ..utilities.inputs import list_input
from ..utilities.dataframe import (
    concat_wrapper,
    join_list,
    join_wrapper,
    NarwhalsType,
    fill_missing,
    _columns_original_order,
    safe_columns,
    print_longer_table
)

from ..utilities.rounding import drb_round_table
from .rounding import Rounding
from .calculator import StatCalculator, print_se_table
from ._long_format import estimates_long
from .replicates import (
    ReplicateStats,
    complete_cells_with_zero,
    unique_cells,
    apply_as_attribute,
    _invalidate_extras,
    match_eagerness,
    sort_order,
    reorder_by_order,
    select_columns,
    filter_values_in_df,
    rename_values_in_df,
)
from .comparisons import ComparisonItem
import survey_kit.statistics.comparisons as kit_comparisons
from ..imputation.srmi import SRMI
from ..serializable import Serializable, SerializableDictionary
from ..utilities.dataframe_list import DataFrameList

from ..orchestration.utilities import CallInputs, CallTypes
from ..orchestration.from_python import FunctionFromPython
from ..orchestration.callers import run_function_list

from .. import logger, config


def _combine_vcov(
    implicate_stats: list[ReplicateStats],
    join_on: list[str],
    df_estimates: IntoFrameT,
    cols_stats: list[str],
) -> IntoFrameT | None:
    """
    Matrix form of Rubin's rules: combine each implicate's variance-covariance
    matrix (U_i, the within-implicate covariance of the estimate vector) and
    the between-implicate covariance of the estimate vectors (B) into
    T = U + (1 + 1/m)B - the same combining rule as the elementwise diagonal
    case above, generalized to off-diagonal (cross-term) entries so that
    contrasts between two rows of the same result (e.g. two coefficients from
    one regression) get a correct joint standard error instead of one that
    assumes independence.

    Only supported when df_estimates has exactly one non-join_on column (e.g.
    a single regression coefficient per term) - no adapter today produces a
    covariance tensor across both terms and multiple simultaneous statistic
    columns, and combining that generalizes well beyond what's needed for a
    coefficient table.

    Returns None if no implicate supplied a df_vcov (the ordinary case).
    Raises if only some implicates did (an inconsistent delegate).
    """
    has_vcov = [imp.df_vcov is not None for imp in implicate_stats]
    if not any(has_vcov):
        return None
    if not all(has_vcov):
        message = (
            "Some implicates returned a variance-covariance matrix (df_vcov) "
            "and some didn't - either every implicate must supply one, or none of them may."
        )
        logger.error(message)
        raise Exception(message)

    if len(cols_stats) != 1:
        message = (
            "Combining a variance-covariance matrix across implicates is only "
            f"supported when df_estimates has exactly one stat column, got {cols_stats}."
        )
        logger.error(message)
        raise Exception(message)

    value_col = cols_stats[0]
    nw_type = NarwhalsType(df_estimates)

    def _polars(df, cols=None):
        out = NarwhalsType(df).to_polars().lazy()
        return (out.select(cols) if cols else out).collect()

    df_terms_all = _polars(df_estimates, join_on)
    estimate_frames = [
        _polars(imp.df_estimates, join_on + [value_col]) for imp in implicate_stats
    ]
    vcov_frames = [_polars(imp.df_vcov) for imp in implicate_stats]

    #   Terms are the join_on columns that df_vcov carries as {c}_1/{c}_2
    #   pairs; any other join_on column is a group (`by`) column, shared by
    #   both terms. Each group is its own fit, so combine within group only -
    #   covariances across groups aren't represented.
    vcov_columns = set(vcov_frames[0].columns)
    id_cols = [c for c in join_on if f"{c}_1" in vcov_columns]
    group_cols = [c for c in join_on if c not in id_cols]

    if group_cols:
        groups = df_terms_all.select(group_cols).unique(maintain_order=True).rows()
    else:
        groups = [()]

    def _in_group(df, values):
        for col, value in zip(group_cols, values):
            df = df.filter(
                pl.col(col).is_null() if value is None else pl.col(col) == value
            )
        return df

    pieces = []
    for values in groups:
        df_T = _combine_vcov_terms(
            df_terms=_in_group(df_terms_all, values).select(id_cols),
            estimate_frames=[
                _in_group(f, values).select(id_cols + [value_col])
                for f in estimate_frames
            ],
            vcov_frames=[_in_group(f, values).drop(group_cols) for f in vcov_frames],
            id_cols=id_cols,
            value_col=value_col,
        )
        if group_cols:
            df_T = df_T.with_columns(
                [
                    pl.lit(value, dtype=df_terms_all.schema[col]).alias(col)
                    for col, value in zip(group_cols, values)
                ]
            )
        pieces.append(df_T)

    df_T = pl.concat(pieces, how="vertical_relaxed")
    if group_cols:
        df_T = df_T.select(
            [f"{c}_1" for c in id_cols]
            + [f"{c}_2" for c in id_cols]
            + group_cols
            + [value_col]
        )

    return nw_type.from_polars(df_T)


def _fill_missing_cells_with_zero(
    implicate_stats: list[ReplicateStats], join_on: list[str]
) -> list[ReplicateStats]:
    """
    For count-type results (ReplicateStats.missing_cells_are_zero - e.g.
    tabulate), give every implicate every cell (join_on combination) any
    implicate has, with a 0 estimate and SE where it had none. Without
    this, a cell only some implicates produce (an imputed category that's
    rare enough to not be drawn every time) is averaged over just those
    implicates - overstating it - and its between-implicate variance
    ignores the implicates where it was 0.

    Returns implicate_stats unchanged unless every implicate is flagged.
    The keys may be null (tabulate's include_missing), so the join is done
    in polars with nulls_equal=True rather than through join_list.
    """
    if not len(implicate_stats) or not all(
        getattr(impi, "missing_cells_are_zero", False) for impi in implicate_stats
    ):
        return implicate_stats

    #   Union of cells, in order of first appearance (implicate 0's order
    #       first, so the final sort is unchanged when nothing is missing)
    df_keys = unique_cells([impi.df_estimates for impi in implicate_stats], join_on)

    out = []
    for impi in implicate_stats:
        impi = impi.copy()
        impi.df_estimates = complete_cells_with_zero(
            impi.df_estimates, join_on=join_on, df_keys=df_keys
        )
        if impi.df_ses is not None:
            impi.df_ses = complete_cells_with_zero(
                impi.df_ses, join_on=join_on, df_keys=df_keys
            )
        out.append(impi)
    return out


def _combine_vcov_terms(
    df_terms: pl.DataFrame,
    estimate_frames: list[pl.DataFrame],
    vcov_frames: list[pl.DataFrame],
    id_cols: list[str],
    value_col: str,
) -> pl.DataFrame:
    """T = U + (1 + 1/m)B for one block of terms (see _combine_vcov)."""
    col_1 = [f"{c}_1" for c in id_cols]
    col_2 = [f"{c}_2" for c in id_cols]
    n_terms = df_terms.height

    m = len(estimate_frames)
    q_matrix = np.full((m, n_terms), float("nan"))
    for i, dfi in enumerate(estimate_frames):
        dfi = df_terms.join(dfi, on=id_cols, how="left")
        q_matrix[i, :] = dfi[value_col].to_numpy()

    if n_terms == 1:
        b_matrix = np.array([[np.var(q_matrix[:, 0], ddof=1)]])
    else:
        b_matrix = np.cov(q_matrix, rowvar=False, ddof=1)

    term_rows = df_terms.rows()
    b_records = []
    for i in range(n_terms):
        for j in range(n_terms):
            record = {}
            for idx, c in enumerate(id_cols):
                record[f"{c}_1"] = term_rows[i][idx]
                record[f"{c}_2"] = term_rows[j][idx]
            record[f"{value_col}__B"] = float(b_matrix[i, j])
            b_records.append(record)
    df_B = pl.DataFrame(b_records)

    df_vcov_stacked = NarwhalsType(
        concat_wrapper(vcov_frames, how="diagonal")
    ).to_polars()

    df_U = (
        df_vcov_stacked.lazy()
        .group_by(col_1 + col_2)
        .agg(pl.col(value_col).mean())
        .collect()
    )

    return (
        df_U.join(df_B, on=col_1 + col_2, how="left")
        .with_columns(
            (
                pl.col(value_col) + (1 + 1 / m) * pl.col(f"{value_col}__B")
            ).alias(value_col)
        )
        .select(col_1 + col_2 + [value_col])
    )


class MultipleImputation(Serializable):
    """
    A class for managing multiple imputation standard errors.  You should generally estimate
    the statistics with [`mi_ses_from_function`][survey_kit.statistics.multiple_imputation.mi_ses_from_function] and then use this class to
    do comparisons, print, or gather results from the dataframes in it.

    MultipleImputation combines estimates from multiple imputed datasets to produce
    final estimates with proper standard errors that account for both within-imputation
    and between-imputation variance. It implements Rubin's rules for multiple imputation
    inference, including degrees of freedom calculations and missing information rates.

    The class supports:
    - Combining estimates from multiple imputed datasets
    - Calculating proper MI standard errors using Rubin's rules
    - Computing degrees of freedom for t-tests with MI data
    - Calculating rates of missing information
    - Statistical comparisons between MI estimate sets
    - Confidence intervals and p-values adjusted for MI uncertainty
    - Integration with replicate weight variance estimation

    Parameters
    ----------
    implicate_stats : list[ReplicateStats] | None, optional
        List of ReplicateStats objects, one for each imputed dataset.
        Each contains estimates and potentially replicate weight SEs. Default is None.
    join_on : list | None, optional
        Column names that identify unique estimates across implicates.
        Used for combining estimates. Default is None (empty list).
    df_estimates : IntoFrameT | None, optional
        Combined estimates dataframe (calculated automatically). Default is None.
    df_ses : IntoFrameT | None, optional
        MI standard errors dataframe (calculated automatically). Default is None.
    df_df : IntoFrameT | None, optional
        Degrees of freedom for each estimate (calculated automatically). Default is None.
    df_t : IntoFrameT | None, optional
        T-statistics dataframe (calculated automatically). Default is None.
    df_p : IntoFrameT | None, optional
        P-values dataframe (calculated automatically). Default is None.
    df_rate_of_missing_information : IntoFrameT | None, optional
        Rate of missing information for each estimate. Default is None.
    rounding : Rounding | None, optional
        Rounding configuration for display and output. Default is None.

    Attributes
    ----------
    n_implicates : int
        Number of imputed datasets used in the analysis.
    summarize_vars : list
        List of all estimate column names (excluding join variables).

    Examples
    --------
    Creating MI estimates from a function applied to multiple implicates:

    >>> from survey_kit.statistics.multiple_imputation import mi_ses_from_function
    >>> from survey_kit.statistics.calculator import StatCalculator
    >>> from survey_kit.statistics.statistics import Statistics
    >>> from survey_kit.imputation.srmi import SRMI
    >>>
    >>> # Define statistics to calculate
    >>> stats = Statistics(stats=["mean"], columns=["var_*"])
    >>> replicates = Replicates(weight_stub="weight_", n_replicates=20)
    >>>
    >>> # Arguments for the function to run on each implicate
    >>> arguments = {
    ...     "statistics": stats,
    ...     "replicates": replicates,
    ...     "round_output": False,
    ...     "display": False
    ... }
    >>> # Load SRMI data
    >>> srmi = SRMI.load(path_model="/projects/py_srmi_test.srmi/",
    ...                  LazyLoad=False)
    >>>
    >>> # Calculate MI estimates
    >>> mi_results = mi_ses_from_function(
    ...     delegate=StatCalculator,
    ...     df_implicates=srmi.df_implicates,
    ...     df_noimputes=weights_data,
    ...     arguments=arguments,
    ...     join_on=["Variable"]
    ... )
    >>> mi_results.print(round_output=True)

    Comparing two sets of MI estimates:

    >>> mi_means = mi_ses_from_function(...)  # Calculate means
    >>> mi_medians = mi_ses_from_function(...)  # Calculate medians
    >>>
    >>> comparison = mi_means.compare(
    ...     mi_medians,
    ...     compare_list_columns=[("mean", "median")]
    ... )
    >>> comparison["difference"].print()
    >>> comparison["ratio"].print()

    Examining MI-specific diagnostics:

    >>> print("Degrees of freedom:")
    >>> print(mi_results.df_df)
    >>> print("Rate of missing information:")
    >>> print(mi_results.df_rate_of_missing_information)

    Notes
    -----
    The class implements Rubin's (1987) rules for multiple imputation:
    - Combined estimate is the average across implicates
    - Total variance = within-imputation variance + between-imputation variance
    - Degrees of freedom account for finite number of implicates
    - Missing information rate quantifies uncertainty due to imputation

    """

    _save_suffix = "mi"

    def __init__(
        self,
        implicate_stats: list[ReplicateStats] | None = None,
        join_on: list | None = None,
        df_estimates: IntoFrameT | None = None,
        df_ses: IntoFrameT | None = None,
        df_df: IntoFrameT | None = None,
        df_t: IntoFrameT | None = None,
        df_p: IntoFrameT | None = None,
        df_rate_of_missing_information: IntoFrameT | None = None,
        rounding: Rounding | None = None,
        df_vcov: IntoFrameT | None = None,
    ):
        """
        Parameters
        ----------
        df_vcov : IntoFrameT | None, optional
            Combined variance-covariance matrix across implicates (calculated
            automatically when every implicate's
            [`ReplicateStats.df_vcov`][survey_kit.statistics.replicates.ReplicateStats]
            is populated - e.g. from a delegate that returns
            `(df_estimates, df_ses, df_vcov)`). Long/pairwise form: join_on
            columns suffixed "_1"/"_2" plus one value column matching the
            single stat column in df_estimates. Lets `.compare()` compute a
            correct joint standard error for a contrast between two rows of
            this same result instead of assuming independence. Default is
            None.
        """
        self.implicate_stats = implicate_stats

        if join_on is None:
            join_on = []
        self.join_on = join_on
        self.df_estimates = df_estimates
        self.df_ses = df_ses
        self.df_df = df_df
        self.df_t = df_t
        self.df_p = df_p
        self.df_rate_of_missing_information = df_rate_of_missing_information
        self.rounding = rounding
        self.df_vcov = df_vcov

    def copy(self) -> MultipleImputation:
        return MultipleImputation(
            implicate_stats=[impi.copy() for impi in self.implicate_stats],
            join_on=copy(self.join_on),
            df_estimates=self.df_estimates,
            df_ses=self.df_ses,
            df_df=self.df_df,
            df_t=self.df_t,
            df_p=self.df_p,
            df_rate_of_missing_information=self.df_rate_of_missing_information,
            rounding=copy(self.rounding),
            df_vcov=self.df_vcov,
        )

    def calculate(self, implicate_name="___implicate___"):
        """
        Calculate multiple imputation estimates using Rubin's rules.

        Combines estimates from individual implicates to produce final MI estimates,
        standard errors, degrees of freedom, t-statistics, p-values, and rates of
        missing information. Implements the standard MI combining formulas.

        Parameters
        ----------
        implicate_name : str, optional
            Column name identifier for imputation number. Default is "___implicate___".

        Notes
        -----
        Implements Rubin's combining rules:
        - Q̄ = (1/m) Σ Q̂ᵢ  (combined estimate)
        - U = (1/m) Σ Uᵢ    (within-imputation variance)
        - B = (1/(m-1)) Σ (Q̂ᵢ - Q̄)²  (between-imputation variance)
        - T = U + (1 + 1/m)B  (total variance)
        - ν = (m-1)[1 + mU/((m+1)B)]²  (degrees of freedom)

        where m is the number of implicates.
        """

        self.implicate_stats = _fill_missing_cells_with_zero(
            implicate_stats=self.implicate_stats, join_on=self.join_on
        )

        df_estimates_stacked = []
        df_ses_stacked = []

        col_sort = "___mi_sort___"
        for indexi, imp_statsi in enumerate(self.implicate_stats):
            if indexi == 0:
                df_sort = (
                    nw.from_native(imp_statsi.df_estimates)
                    .select(self.join_on)
                    .lazy()
                    .collect()
                    .with_row_index(col_sort)
                    .lazy()
                    .to_native()
                )
            df_estimates_stacked.append(imp_statsi.df_estimates)
            df_ses_stacked.append(imp_statsi.df_ses)

        df_estimates_stacked = concat_wrapper(df_estimates_stacked, how="diagonal")
        df_estimates_stacked = (
            nw.from_native(
                fill_missing(
                    df_estimates_stacked,
                    #   Not the keys: a null by column is the total row
                    columns=[
                        coli
                        for coli in safe_columns(df_estimates_stacked)
                        if coli not in self.join_on
                    ],
                    value=float("nan"),
                )
            )
            .lazy()
            .collect()
            .to_native()
        )
        df_ses_stacked = (
            nw.from_native(concat_wrapper(df_ses_stacked, how="diagonal"))
            .with_columns(cs.boolean().cast(nw.Int8))
            .lazy()
            .collect()
            .to_native()
        )

        cols_non_stats = self.join_on + [implicate_name, col_sort]
        cols_stats = safe_columns(df_estimates_stacked)
        #   Order-preserving difference (not list(set(...)), which
        #   would reorder based on Python's per-process string hash
        #   randomization).
        cols_stats = _columns_original_order(
            columns_unordered=[c for c in cols_stats if c not in cols_non_stats],
            columns_ordered=cols_stats,
        )

        #   Notation from Joe Schaffer MI FAQ page (you can download from the Wayback Machine)
        df_estimates = (
            nw.from_native(df_estimates_stacked)
            .group_by(self.join_on)
            .agg(nw.all().mean())
            .sort(self.join_on)
        )

        c_stats = nw.col(cols_stats)
        with_between = []
        for coli in cols_stats:
            c_col = nw.col(coli)
            c_bar = nw.col(f"{coli}_bar")
            with_between.append(
                (1 / (self.n_implicates - 1) * (c_col - c_bar) ** 2).alias(coli)
            )

        df_B = (
            nw.from_native(
                join_list(
                    [
                        df_estimates_stacked,
                        (
                            nw.from_native(df_estimates)
                            .rename({coli: f"{coli}_bar" for coli in cols_stats})
                            .to_native()
                        ),
                    ],
                    on=self.join_on,
                    nulls_equal=True,
                    how="left",
                )
            )
            .with_columns(with_between)
            .group_by(self.join_on)
            .agg(c_stats.sum())
            .to_native()
        )

        df_U = (
            nw.from_native(df_ses_stacked)
            .with_columns(c_stats**2)
            .group_by(self.join_on)
            .agg(nw.all().mean())
            .to_native()
        )

        df_variance = (
            nw.from_native(
                concat_wrapper(
                    [
                        nw.from_native(df_B)
                        .with_columns(c_stats * (1 + 1 / self.n_implicates))
                        .to_native(),
                        df_U,
                    ],
                    how="diagonal",
                )
            )
            .group_by(self.join_on)
            .agg(nw.all().sum())
            .to_native()
        )

        self.df_ses = nw.from_native(df_variance).with_columns(c_stats**0.5).to_native()

        self.df_estimates = (
            nw.from_native(df_estimates_stacked)
            .group_by(self.join_on)
            .agg(nw.all().mean())
            .sort(self.join_on)
            .to_native()
        )

        df_B_U = join_list(
            [
                (
                    nw.from_native(df_B)
                    .rename({coli: f"{coli}_B" for coli in cols_stats})
                    .to_native()
                ),
                (
                    nw.from_native(df_U)
                    .rename({coli: f"{coli}_U" for coli in cols_stats})
                    .to_native()
                ),
            ],
            on=self.join_on,
            nulls_equal=True,
            how="left",
        )

        m = self.n_implicates
        with_df = []
        for coli in cols_stats:
            c_U = nw.col(f"{coli}_U")
            c_B = nw.col(f"{coli}_B")

            with_df.append(
                ((m - 1) * (1 + (m * c_U) / ((m + 1) * c_B)) ** 2).alias(coli)
            )

        self.df_df = nw.from_native(df_B_U).select(self.join_on + with_df).to_native()

        with_r = []
        with_gamma = []
        for coli in cols_stats:
            c_U = nw.col(f"{coli}_U")
            c_B = nw.col(f"{coli}_B")
            c_r = nw.col(f"{coli}_r")
            c_df = nw.col(f"{coli}_df")
            with_r.append(((1 + 1 / m) * c_B / c_U).alias(f"{coli}_r"))

            with_gamma.append(((c_r + (2 / (c_df + 3))) / (c_r + 1)).alias(coli))

        self.df_rate_of_missing_information = (
            nw.from_native(
                join_list(
                    [
                        df_B_U,
                        (
                            nw.from_native(self.df_df)
                            .rename({coli: f"{coli}_df" for coli in cols_stats})
                            .to_native()
                        ),
                    ],
                    how="left",
                    on=self.join_on,
                    nulls_equal=True,
                )
            )
            .with_columns(with_r)
            .select(self.join_on + with_gamma)
            .to_native()
        )

        with_t = []
        for coli in cols_stats:
            c_est = nw.col(coli)
            c_se = nw.col(f"{coli}_se")

            with_t.append((c_est / c_se).abs().alias(coli))

        self.df_t = (
            nw.from_native(
                join_list(
                    [
                        self.df_estimates,
                        (
                            nw.from_native(self.df_ses)
                            .rename({coli: f"{coli}_se" for coli in cols_stats})
                            .to_native()
                        ),
                    ],
                    on=self.join_on,
                    nulls_equal=True,
                    how="left",
                )
            )
            .select(self.join_on + with_t)
            .to_native()
        )

        df_p = join_list(
            [
                (
                    nw.from_native(self.df_df)
                    .rename({coli: f"{coli}_df" for coli in cols_stats})
                    .to_native()
                ),
                (
                    nw.from_native(self.df_t)
                    .rename({coli: f"{coli}_t" for coli in cols_stats})
                    .to_native()
                ),
            ],
            how="left",
            on=self.join_on,
            nulls_equal=True,
        )

        def p_value(t, df):
            #   NaN != NaN (IEEE 754) - `x == float("nan")` never fires, so use
            #   self-inequality (the standard NaN check) instead.
            if t == float("inf") or t != t:
                return 0
            if df == float("inf") or df != df:
                df = 1_000_000

            return scipy.stats.t.sf(t, df) * 2

        def p_value_lambda(t, col_t, col_df):
            try:
                return p_value(t[col_t], t[col_df])
            except Exception:
                return None

        nw_type = NarwhalsType(df_p)
        df_p = nw_type.to_polars().lazy().collect()
        for coli in cols_stats:
            index_t = df_p.columns.index(f"{coli}_t")
            index_df = df_p.columns.index(f"{coli}_df")

            df_p = df_p.with_columns(
                df_p.map_rows(
                    lambda t: p_value_lambda(t, index_t, index_df),
                    return_dtype=pl.Float64,
                )
            ).rename({"map": coli})

        self.df_p = nw_type.from_polars(df_p.select(self.join_on + cols_stats))

        def _sort_and_fill_null(df: IntoFrameT) -> IntoFrameT:
            nw_type = NarwhalsType(
                join_list(
                    [df, df_sort], how="left", on=self.join_on, nulls_equal=True
                )
            )
            return nw_type.from_polars(
                nw_type.to_polars()
                .sort([col_sort], maintain_order=True)
                .drop(col_sort)
                .fill_nan(None)
            )

        self.df_estimates = _sort_and_fill_null(self.df_estimates)
        self.df_ses = _sort_and_fill_null(self.df_ses)
        self.df_df = _sort_and_fill_null(self.df_df)
        self.df_t = _sort_and_fill_null(self.df_t)
        self.df_p = _sort_and_fill_null(df_p)
        self.df_rate_of_missing_information = _sort_and_fill_null(
            self.df_rate_of_missing_information
        )

        self.df_vcov = _combine_vcov(
            implicate_stats=self.implicate_stats,
            join_on=self.join_on,
            df_estimates=self.df_estimates,
            cols_stats=cols_stats,
        )

    def compare(
        self,
        other: ReplicateStats | MultipleImputation | StatCalculator,
        difference: bool = True,
        ratio: bool = True,
        ratio_minus_1: bool = True,
        replicate_name: str = "___replicate___",
        compare_list_variables: list[ComparisonItem.Variable] | None = None,
        compare_list_columns: list[ComparisonItem.Column] | None = None,
    ) -> dict[str, MultipleImputation]:
        """
        Compare this set of MI estimates to another set of estimates.

        Parameters
        ----------
        other : MultipleImputation | ReplicateStats | StatCalculator
            The other object to compare against.
        difference : bool, optional
            Calculate and return differences. Default is True.
        ratio : bool, optional
            Calculate and return ratios. Default is True.
        ratio_minus_1 : bool, optional
            Subtract 1 from ratios (for percentage change interpretation).
            Default is True.
        replicate_name : str, optional
            Column name for replicate identifier. Default is "___replicate___".
        compare_list_variables : list[ComparisonItem.Variable] | None, optional
            List of variable info to compare.
        compare_list_columns : list[ComparisonItem.Columns] | None, optional
            List of column info to compare.

        Returns
        -------
        dict[str, MultipleImputation]
            Dictionary with keys ["difference", "ratio"] containing
            MultipleImputation objects with comparison results and proper
            MI standard errors for the comparisons.

        Examples
        --------
        Compare mi_stats to sc_survey (StatCalculator)
        >>> comparison = mi_stats.compare(
        ...     sc_survey
        ... )

        Compare means vs medians:
        >>> comparison = mi_means.compare(
        ...     mi_medians,
        ...     compare_list_columns=compare_list_variables=[
        ...     ComparisonItem.Variable(
        ...         "mean",
        ...         "median",
        ...         name="median_mean"
        ...     )]
        ... )
        >>> comparison["difference"].print()

        Compare specific variables:

        >>> comparison = mi_results1.compare(
        ...     mi_results2,
        ...     compare_list_variables=[ComparisonItem.Variable(
        ...         value1="income",
        ...         value2="income_2",
        ...         name="income_comp"
        ...     )]
        ... )
        """

        return kit_comparisons.compare(
            stats1=self,
            stats2=other,
            join_on=self.join_on,
            rounding=self.rounding,
            difference=difference,
            ratio=ratio,
            ratio_minus_1=ratio_minus_1,
            replicate_name=replicate_name,
            compare_list_variables=compare_list_variables,
            compare_list_columns=compare_list_columns,
        )

    def round_results(
        self,
        df: IntoFrameT = None,
        rounding: Rounding | None = None,
        display_only: bool = False,
    ) -> IntoFrameT:
        """
        Apply rounding rules to MI estimates.

        Parameters
        ----------
        df : IntoFrameT, optional
            Table of estimates to round. Default is df_estimates.
        rounding : Rounding|None, optional
            Rounding configuration (True for DRB rules, int for significant digits).
            Default is self.rounding.
        display_only : bool, optional
            If True, converts numbers to strings for display only. Default is False.

        Returns
        -------
        IntoFrameT
            The dataframe with rounding applied.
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

    def print(self, round_output: bool | int | None = None, sub_log: logging = None):
        """
        Print the MI estimates and standard errors to the log.

        Parameters
        ----------
        round_output : bool|int|None, optional
            Rounding rule (True for DRB, int for significant digits).
            Default is self.rounding configuration.
        sub_log : logging, optional
            Alternative logger to use. Default is None (use standard logging).

        Examples
        --------
        >>> mi_results.print(round_output=True)  # Use DRB rounding
        >>> mi_results.print(round_output=3)     # 3 significant digits
        """

        if sub_log is None:
            sub_log = logger

        #   Round?
        if round_output:
            if self.rounding is None:
                rounding = Rounding()
            else:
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
            # display_all_vars=self.display_all_vars,
            # display_max_vars=self.display_max_vars,
            sort_vars=self.join_on,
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
        display:bool=False,
    ) -> IntoFrameT:
        """
        Create a formatted table combining different types of estimates.

        Reshapes estimates into a long format table with different statistic
        types (estimates, SEs, t-stats, p-values, etc.) as separate rows.

        Parameters
        ----------
        round_output : bool|int|None, optional
            Rounding rule for display.
        estimates_to_show : list[str] | None, optional
            List of estimate types to include. Options:
            - "estimate": Point estimates
            - "se": Standard errors
            - "t": T-statistics
            - "p": P-values
            - "ci": Confidence intervals
            - "df": Degrees of freedom
            Default is ["estimate", "se"].
        variable_prefix : str, optional
            Prefix to add to variable column names. Default is "".
        estimate_type_variable_name : str, optional
            Name for column indicating statistic type. Default is "Statistic".
        ci_level : float, optional
            Confidence level for confidence intervals. Default is 0.95.
        display : bool, optional
            Print to console?
            Default is False
        Returns
        -------
        IntoFrameT
            Formatted table with estimates arranged by statistic type.

        Examples
        --------
        >>> table = mi_results.table_of_estimates(
        ...     estimates_to_show=["estimate", "se", "p", "ci"],
        ...     round_output=True
        ... )
        """
        if estimates_to_show is None:
            estimates_to_show = ["estimate", "se"]

        df_ordered = []
        col_sort = "__order_output_table__"
        #   Rows are diagonal-concatenated below, which scrambles physical
        #   row order. col_row_index records the original computation order
        #   (self.join_on's natural sort is alphabetical, not that order) so
        #   it can be restored afterward. It only needs to be attached once,
        #   to whichever estimate type is requested first.
        col_row_index = "___estimate_row_count___"
        for index, esti in enumerate(estimates_to_show):
            if esti.lower() == "estimate":
                native_df = (
                    nw.from_native(self.df_estimates)
                    .with_columns(
                        [
                            nw.lit(index).alias(col_sort),
                            nw.lit(esti.lower()).alias(estimate_type_variable_name),
                        ]
                    )
                    .to_native()
                )
            elif esti.lower() == "se":
                native_df = (
                    nw.from_native(self.df_ses)
                    .with_columns(
                        [
                            nw.lit(index).alias(col_sort),
                            nw.lit(esti.lower()).alias(estimate_type_variable_name),
                        ]
                    )
                    .to_native()
                )
            elif esti.lower() == "t":
                native_df = (
                    nw.from_native(self.df_t)
                    .with_columns(
                        [
                            nw.lit(index).alias(col_sort),
                            nw.lit(esti.lower()).alias(estimate_type_variable_name),
                        ]
                    )
                    .to_native()
                )
            elif esti.lower() == "p":
                cols_to_keep = safe_columns(
                    nw.from_native(self.df_estimates)
                    .lazy()
                    .with_columns(
                        [
                            nw.lit(index).alias(col_sort),
                            nw.lit(esti.lower()).alias(estimate_type_variable_name),
                        ]
                    )
                    .to_native()
                )

                df_p = (
                    nw.from_native(self.df_p)
                    .with_columns(
                        [
                            nw.lit(index).alias(col_sort),
                            nw.lit(esti.lower()).alias(estimate_type_variable_name),
                        ]
                    )
                    .select(cols_to_keep)
                    .to_native()
                )

                when_then_censor_absurd_values = []
                absurd_value_threshold = 1e-10
                #   I don't want to see p-values below a ridiculously low number
                for coli in self.df_estimates.collect_schema().names():
                    if coli not in self.join_on:
                        ci = nw.col(coli)
                        when_then_censor_absurd_values.append(
                            (
                                (
                                    nw.when((ci < absurd_value_threshold))
                                    .then(nw.lit(0.0))
                                    .otherwise(ci)
                                ).alias(coli)
                            )
                        )

                native_df = (
                    nw.from_native(df_p)
                    .with_columns(when_then_censor_absurd_values)
                    .to_native()
                )

            elif esti.lower() == "ci":
                native_df = (
                    nw.from_native(self._df_ci(ci_level=ci_level))
                    .with_columns(
                        [
                            nw.lit(index).alias(col_sort),
                            nw.lit(esti.lower()).alias(estimate_type_variable_name),
                        ]
                    )
                    .to_native()
                )
            elif esti.lower() == "df":
                with_infinites = []
                for coli in self.summarize_vars:
                    c_coli = nw.col(coli)

                    upper_limit = 10**7
                    with_infinites.append(
                        (
                            nw.when((c_coli > upper_limit))
                            .then(nw.lit(upper_limit))
                            .otherwise(c_coli)
                            .alias(coli)
                        )
                    )

                native_df = (
                    nw.from_native(self.df_df)
                    .with_columns(with_infinites)
                    .with_columns(
                        [
                            nw.lit(index).alias(col_sort),
                            nw.lit(esti.lower()).alias(estimate_type_variable_name),
                        ]
                    )
                    .to_native()
                )
            else:
                message = f"{esti} not allowed for estimates_to_show"
                logger.error(message)
                raise Exception(message)

            if index == 0:
                native_df = (
                    nw.from_native(native_df)
                    .with_row_index(col_row_index, order_by=self.join_on)
                    .to_native()
                )

            df_ordered.append(native_df)

        df_display = concat_wrapper(df_ordered, how="diagonal")

        nw_type = NarwhalsType(df_display)
        df_display = nw_type.to_polars()

        sort_vars = self.join_on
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
            if self.rounding is not None:
                rounding = deepcopy(self.rounding)
            else:
                rounding = Rounding()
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
        df_display = nw_type.from_polars(df_display)

        if display:
            print_longer_table(df_display)

        return df_display



    def to_long(self) -> pl.DataFrame:
        """
        The combined (Rubin's rules) estimates as one row per estimand,
        rather than one column per statistic.

        Returns
        -------
        pl.DataFrame
            join_on key columns (cast to str so results with different
            by-group dtypes stack), "Statistic" (the statistic's column
            name, e.g. "mean"), "estimate", "se" (total MI standard
            error), "df" (Rubin's degrees of freedom) and "fmi" (rate of
            missing information). Statistics not calculated for a row are
            left out.

        Examples
        --------
        >>> mi = mi_ses_from_function(delegate=StatCalculator, ...)
        >>> mi.to_long().filter(pl.col("Statistic") == "mean")
        """
        return estimates_long(
            keys=list(self.join_on),
            values={
                "estimate": self.df_estimates,
                "se": self.df_ses,
                "df": self.df_df,
                "fmi": self.df_rate_of_missing_information,
            },
        )

    def _df_ci(self, ci_level: float = 0.95):
        #   Use scipy to get the t-stat ci multiple
        def to_ci_multiple(value) -> float:
            return scipy_stats.t.ppf(1 - (1 - ci_level) / 2, value)

        nw_type = NarwhalsType(self.df_df)
        dof = (
            nw_type.to_polars().lazy()
            .collect()
            .with_columns(
                pl_cs.numeric().map_elements(to_ci_multiple, return_dtype=pl.Float64)
            )
        )

        #   Use numpy to multiply the se by the t-stat ci multiple
        se_np = (
            nw.from_native(self.df_ses).select(cs.numeric()).lazy().collect().to_numpy()
        )
        dof_np = nw.from_native(dof).select(cs.numeric()).lazy().collect().to_numpy()

        #   return the data
        dof = pl.concat(
            [
                dof.select(self.join_on),
                pl.from_numpy(
                    se_np * dof_np,
                    schema={
                        coli: pl.Float64
                        for coli in safe_columns(dof.select(pl_cs.numeric()))
                    },
                ),
            ],
            how="horizontal",
        )

        return nw_type.from_polars(dof)

    def filter(self, filter_expr: nw.Expr) -> MultipleImputation:
        #   Don't edit the underlying object
        self = self.copy()

        for dfi_name in self._df_attributes:
            apply_as_attribute(
                obj=self, df_name=dfi_name, nw_expr=filter_expr, nw_method="filter"
            )

        for repi in range(0, len(self.implicate_stats)):
            self.implicate_stats[repi] = self.implicate_stats[repi].filter(filter_expr)

        _invalidate_extras(self, "filter")
        return self

    def select(
        self, select_expr: nw.Expr | str | list[str] | list[nw.Expr]
    ) -> MultipleImputation:
        self = self.copy()
        cols_keep = select_columns(self.df_estimates, select_expr)

        select_df_p = []
        for coli in cols_keep:
            cols_check = [f"{coli}_df", f"{coli}_t"]

            for checki in cols_check:
                if checki in safe_columns(self.df_p):
                    select_df_p.append(checki)

        #   Order-preserving difference - list(set(...)) would reorder
        #   based on Python's per-process string hash randomization,
        #   breaking determinism/replicability across runs.
        add_join_on = [v for v in self.join_on if v not in cols_keep]
        cols_keep = add_join_on + cols_keep

        for dfi in self._df_attributes:
            if dfi == "df_p":
                apply_as_attribute(
                    obj=self,
                    df_name=dfi,
                    nw_expr=cols_keep + select_df_p,
                    nw_method="select",
                )
            else:
                apply_as_attribute(
                    obj=self, df_name=dfi, nw_expr=cols_keep, nw_method="select"
                )

            for repi in range(0, len(self.implicate_stats)):
                self.implicate_stats[repi] = self.implicate_stats[repi].select(cols_keep)
        _invalidate_extras(self, "select")
        return self

    def with_columns(self, with_expr: nw.Expr | list[nw.Expr]) -> MultipleImputation:
        self = self.copy()

        for dfi in self._df_attributes:
            apply_as_attribute(
                obj=self, df_name=dfi, nw_expr=with_expr, nw_method="with_columns"
            )

        for repi in range(0, len(self.implicate_stats)):
            self.implicate_stats[repi] = self.implicate_stats[repi].with_columns(with_expr)
        _invalidate_extras(self, "with_columns")
        return self

    def rename(self, d_rename: dict[str, str]) -> MultipleImputation:
        self = self.copy()

        for dfi in self._df_attributes:
            apply_as_attribute(
                obj=self, df_name=dfi, nw_expr=d_rename, nw_method="rename"
            )

        for repi in range(0, len(self.implicate_stats)):
            self.implicate_stats[repi] = self.implicate_stats[repi].rename(d_rename)

        _invalidate_extras(self, "rename")
        return self

    def filter_values(
        self, values: list[str] | str, column: str | None = None
    ) -> MultipleImputation:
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
            The id column. Default: the first of join_on.
        """
        column = column or self.join_on[0]
        values = list_input(values)
        result = self.copy()

        for dfi in result._df_attributes:
            setattr(
                result, dfi, filter_values_in_df(getattr(result, dfi), values, [column])
            )
        result.df_vcov = filter_values_in_df(
            result.df_vcov, values, [f"{column}_1", f"{column}_2"]
        )
        for repi in range(0, len(result.implicate_stats)):
            result.implicate_stats[repi] = result.implicate_stats[repi].filter_values(
                values=values, column=column
            )
        return result

    def rename_values(
        self,
        mapping: dict[str, str] | None = None,
        expr_fn=None,
        column: str | None = None,
    ) -> MultipleImputation:
        """
        Rename the *values* of an id column (e.g. Variable == "x1" ->
        "new_name") in the combined results (df_estimates, df_ses, df_df,
        df_t, df_p, df_rate_of_missing_information, df_vcov's
        {column}_1/{column}_2) and in every implicate's own tables.
        (rename() renames column names; this renames the entries.)

        Parameters
        ----------
        mapping : dict[str,str] | None
            old value -> new value; unmatched values are left as-is.
        expr_fn : Callable[[nw.Expr], nw.Expr] | None
            Alternative to mapping: receives nw.col(<column>) and returns
            the new expression, e.g.
            lambda c: nw.when(c == "a").then(nw.lit("b")).otherwise(c)
        column : str | None
            The id column. Default: the first of join_on.
        """
        column = column or self.join_on[0]
        result = self.copy()

        for dfi in result._df_attributes:
            setattr(
                result,
                dfi,
                rename_values_in_df(getattr(result, dfi), mapping, expr_fn, [column]),
            )
        result.df_vcov = rename_values_in_df(
            result.df_vcov, mapping, expr_fn, [f"{column}_1", f"{column}_2"]
        )
        for repi in range(0, len(result.implicate_stats)):
            result.implicate_stats[repi] = result.implicate_stats[repi].rename_values(
                column=column, mapping=mapping, expr_fn=expr_fn
            )
        return result

    def scale_by(
        self, factor: float, columns: list[str] | str | None = None
    ) -> MultipleImputation:
        if columns is None:
            #   Any columns that aren't the join_on ones - order-
            #   preserving (matches df_estimates' own schema order)
            #   rather than list(set(...)), which would reorder based
            #   on Python's per-process string hash randomization.
            join_on = set(self.join_on)
            columns = [c for c in safe_columns(self.df_estimates) if c not in join_on]

        return self.with_columns(with_expr=nw.col(columns) * factor)

    def pipe(self, function: Callable, *args, **kwargs) -> MultipleImputation:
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

        self = self.copy()

        for dfi_name in self._df_attributes:
            dfi = getattr(self, dfi_name)
            if dfi is not None:
                setattr(
                    self,
                    dfi_name,
                    nw.to_native(function(nw.from_native(dfi), *args, **kwargs)),
                )

        for repi in range(0, len(self.implicate_stats)):
            self.implicate_stats[repi] = self.implicate_stats[repi].pipe(function, *args, **kwargs)

        _invalidate_extras(self, "pipe")
        return self

    def concat_with(
        self, mi_concat: MultipleImputation, how: str = "horizontal"
    ) -> MultipleImputation:
        """
        Concatenate this with another mi object

        Parameters
        ----------
        mi_concat : MultipleImputation
            Other mi object to concatenate with.
        how : str, optional
            horizontal or vertical?
            Horizontal will actually do a join and vertical will just stack them
            The default is "horizontal".

        Returns
        -------
        MultipleImputation

        """

        self = self.copy()

        def _concat_df(df: IntoFrameT, df_join: IntoFrameT) -> IntoFrameT:
            if how == "horizontal":
                return join_wrapper(
                    df=df,
                    df_to=df_join,
                    on=None,
                    how="left",
                    left_on=self.join_on,
                    right_on=mi_concat.join_on,
                )
            elif how == "vertical":
                return match_eagerness(
                    df, concat_wrapper([df, df_join], how="diagonal")
                )

        for dfi in self._df_attributes:
            setattr(
                self,
                dfi,
                _concat_df(df=getattr(self, dfi), df_join=getattr(mi_concat, dfi)),
            )

        for repi in range(0, len(self.implicate_stats)):
            self.implicate_stats[repi] = self.implicate_stats[repi].concat_with(
                rs_concat=mi_concat.implicate_stats[repi],
                join_on_self=self.join_on,
                join_on_concat=mi_concat.join_on,
                how=how,
            )

        _invalidate_extras(self, "concat_with")

        if how == "vertical":
            #   Each implicate's df_vcov was stacked block-diagonally by
            #   ReplicateStats.concat_with - re-combine them (Rubin's
            #   rules) into the MI-level df_vcov.
            self.df_vcov = _combine_vcov(
                implicate_stats=self.implicate_stats,
                join_on=self.join_on,
                df_estimates=self.df_estimates,
                cols_stats=[
                    c for c in safe_columns(self.df_estimates) if c not in self.join_on
                ],
            )
        return self

    def sort(
        self,
        sort_expr: nw.Expr | list[nw.Expr] | str | list[str],
        descending: bool | list[bool] = False,
    ) -> MultipleImputation:
        """
        Sort by sort_expr, evaluated on the combined df_estimates; every other
        combined table, df_vcov and each implicate follow that same order.
        """
        self = self.copy()
        order = sort_order(self.df_estimates, sort_expr, self.join_on, descending)

        for dfi in self._df_attributes + ["df_vcov"]:
            setattr(
                self, dfi, reorder_by_order(getattr(self, dfi), order, self.join_on)
            )

        for repi in range(0, len(self.implicate_stats)):
            self.implicate_stats[repi] = self.implicate_stats[repi].sort(
                sort_expr, join_on=self.join_on, order=order
            )

        return self

    def drop(
        self, drop_expr: nw.Expr | list[nw.Expr] | str | list[str]
    ) -> MultipleImputation:
        self = self.copy()
        for dfi in self._df_attributes:
            apply_as_attribute(
                obj=self, df_name=dfi, nw_expr=drop_expr, nw_method="drop"
            )

        for repi in range(0, len(self.implicate_stats)):
            self.implicate_stats[repi] = self.implicate_stats[repi].drop(drop_expr)

        _invalidate_extras(self, "drop")
        return self

    # def reshape_groups_wide_long(self,
    #                              copy:bool=False,
    #                              group_first:bool=True,
    #                              group_col:str="Group",
    #                              invert_group:bool=False) -> MultipleImputation:
    #     if copy:
    #         self = self.copy()

    #     def _reshape(df:IntoFrameT,
    #                  join_on:list[str]) -> IntoFrameT:
    #         if "___replicate___" in df.columns:
    #             join_on = join_on + ["___replicate___"]

    #         df_concat_by_groups = {}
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
    #                                      c_name.alias(group_col)]
    #                     else:
    #                         with_name = [with_name,
    #                                      pl.lit(coli_group).alias(group_col)]

    #                 dfi = (df.select(join_on + [coli])
    #                          .rename(rename)
    #                          .with_columns(with_name))
    #                 if coli_group in df_concat_by_groups.keys():
    #                     df_concat_by_groups[coli_group].append(dfi)
    #                 else:
    #                     df_concat_by_groups[coli_group] = [dfi]
    #                 # df_concat.append((df.select(join_on + [coli])
    #                 #                     .rename(rename)
    #                 #                     .with_columns(with_name)))

    #         df_concat = []
    #         for keyi, itemi in df_concat_by_groups.items():
    #             if len(itemi) == 1:
    #                 df_concat.append(itemi)
    #             else:
    #                 if group_col != "":
    #                     join_on_group = join_on + [group_col]
    #                 else:
    #                     join_on_group = join_on

    #                 df_concat.append(JoinFileList_Simple(itemi,
    #                                                      Join="outer",
    #                                                      JoinOn=join_on_group))

    #         df_concat = pl.concat(df_concat,
    #                               how="diagonal_relaxed")

    #         return df_concat

    #     self = self.pipe(_reshape,
    #                      join_on=self.join_on)

    #     return self

    def drb_round_table(
        self,
        columns: list | str | None = None,
        columns_n: list | str | None = None,
        columns_exclude: list | str | None = None,
        round_all: bool = True,
        digits: int = 4,
        compress: bool = False,
    ) -> MultipleImputation:
        kwargs = copy(locals())
        del kwargs["self"]
        self.pipe(function=drb_round_table, **kwargs)

        return self

    @property
    def _df_attributes(self) -> list[str]:
        return [
            "df_estimates",
            "df_ses",
            "df_df",
            "df_t",
            "df_p",
            "df_rate_of_missing_information",
        ]

    @property
    def n_implicates(self) -> int:
        return len(self.implicate_stats)

    @property
    def summarize_vars(self) -> list:
        return self.implicate_stats[0].df_estimates.drop(self.join_on).columns

    @classmethod
    def concat(cls, mi_list: list[MultipleImputation]) -> MultipleImputation:
        from .comparisons import _append_to_mi

        mi_out = mi_list[0]

        for i in range(1, len(mi_list)):
            mi_out = _append_to_mi(
                name="",
                stat_item=mi_out,
                stats=mi_list[i],
                vertical=True,
                n_implicates=mi_out.n_implicates,
                vertical_drop_var_name=False,
                separator="",
            )

        return mi_out


def _join_on_with_by(join_on: list, arguments: dict | None) -> list:
    """
    join_on plus the delegate's by columns: a result by group is keyed by
    them too (null in the total row), whether or not join_on names them
    """
    by = (arguments or {}).get("by")
    if not by:
        return join_on
    if isinstance(by, str):
        by = [by]
    return list(join_on) + [
        vari for vari in StatCalculator._by_vars(by=by) if vari not in join_on
    ]


def mi_ses_from_function(
    delegate: Callable,
    join_on: list,
    path_srmi: str = "",
    df_implicates: list[IntoFrameT] | DataFrameList | None = None,
    index: list | None = None,
    df_noimputes: IntoFrameT | None = None,
    arguments: dict | None = None,
    df_argument_name: str = "df",
    implicate_name: str = "___implicate___",
    parallel: bool = False,
    parallel_inputs: CallInputs | None = None,
    rounding: Rounding | None = None,
    round_output: bool = True,
) -> MultipleImputation:
    """
    Calculate multiple imputation standard errors by applying a function to each implicate.

    This is the main function for computing MI estimates. It applies a specified function
    (delegate) to each imputed dataset, then combines the results using Rubin's rules
    to produce final estimates with proper MI standard errors.

    Parameters
    ----------
    delegate : callable
        Function to apply to each imputed dataset. Should return estimates,
        standard errors, and optionally replicate estimates. Common choices:
        - StatCalculator class constructor
        - Custom analysis function
    path_srmi : str, optional
        The path to a saved SRMI serialized object
        The default is "".
        Must pass either path_srmi or df_implicates
    df_implicates : list[IntoFrameT] | DataFrameList, optional
        List of imputed datasets to analyze.
        The default is None
        Must pass either path_srmi or df_implicates
    join_on : list
        Column names that identify unique estimates across implicates.
        Used for combining results.
    index : list|None, optional
        Index columns for merging df_noimputes with implicates.
        If None, assumes row-wise concatenation (dangerous...). Default is None.
    df_noimputes : IntoFrameT | None, optional
        Non-imputed data (e.g., weights, design variables) to merge with
        each implicate. Default is None.
    arguments : dict|None, optional
        Additional arguments passed to the delegate function. Default is None.
    df_argument_name : str, optional
        Name of the dataframe argument in the delegate function. Default is "df".
    parallel : bool, optional
        Run analysis on implicates in parallel. Default is False.
    parallel_inputs : CallInputs | None, optional
        Configuration for parallel execution. Default is None.
    rounding : Rounding | None, optional
        Rounding configuration for results. Default is None.
    round_output : bool, optional
        Apply rounding to final output. Default is True.

    Returns
    -------
    MultipleImputation
        MultipleImputation object containing combined estimates, MI standard errors,
        degrees of freedom, and other MI diagnostics.

    Examples
    --------
    Basic usage with StatCalculator:

    >>> from survey_kit.statistics.calculator import StatCalculator
    >>> from survey_kit.statistics.statistics import Statistics
    >>> from survey_kit.statistics.replicates import Replicates
    >>> from survey_kit.imputation.srmi import SRMI
    >>>
    >>> # Load SRMI data
    >>> srmi = SRMI.load(path_model="/data/py_srmi_test.srmi/")
    >>>
    >>>
    >>> # Define what to calculate
    >>> stats = Statistics(stats=["mean", "median"], columns=["income", "age"])
    >>> replicates = Replicates(weight_stub="replicate_", n_replicates=80)
    >>>
    >>> # Arguments for StatCalculator
    >>> arguments = {
    ...     "statistics": stats,
    ...     "replicates": replicates,
    ...     "weight": "survey_weight",
    ...     "display": False
    ... }
    >>>
    >>> # Calculate MI estimates
    >>> mi_results = mi_ses_from_function(
    ...     delegate=StatCalculator,
    ...     df_implicates=srmi.df_implicates,
    ...     df_noimputes=weight_data,
    ...     arguments=arguments,
    ...     join_on=["Variable"]
    ... )
    >>>
    >>> # View results
    >>> mi_results.print(round_output=True)
    >>> print("Degrees of freedom:", mi_results.df_df)
    >>> print("Missing information rate:", mi_results.df_rate_of_missing_information)

    With a custom analysis function - any delegate returning a
    StatCalculator (or subclass - see AdapterStats below) is combined via
    Rubin's rules exactly like the StatCalculator case above:

    >>> import polars as pl
    >>> import statsmodels.formula.api as smf
    >>> from survey_kit.statistics.adapter_stats import AdapterStats
    >>>
    >>> def regression_analysis(df, weight="", formula="income ~ age"):
    ...     '''Fit a (weighted) OLS and return its coefficient table'''
    ...     model = smf.wls(formula, data=df, weights=df[weight]) if weight else smf.ols(formula, data=df)
    ...     results = model.fit(cov_type="HC3")
    ...
    ...     df_estimates = pl.DataFrame({"Variable": results.params.index, "estimate": results.params.values})
    ...     df_ses = pl.DataFrame({"Variable": results.bse.index, "estimate": results.bse.values})
    ...     return AdapterStats(df_estimates, df_ses, variable_ids="Variable", display=False)
    >>>
    >>> mi_custom = mi_ses_from_function(
    ...     delegate=regression_analysis,
    ...     df_implicates=srmi.df_implicates,
    ...     arguments={"weight": "survey_weight", "formula": "income ~ age"},
    ...     join_on=["Variable"]
    ... )

    See [`survey_kit.statistics.adapters.statsmodels_adapter`][survey_kit.statistics.adapters.statsmodels_adapter]
    and its siblings (linearmodels/pyfixest/polars_ds/R/Stata) for
    ready-made versions of this that also populate ``df_vcov``, plus a
    matching ``mi_ses_from_<package>(...)`` shortcut for each that wraps
    this function the same way the example above does by hand.

    Parallel processing for faster computation:

    >>> from survey_kit.orchestration.utilities import CallInputs, CallTypes
    >>>
    >>> parallel_config = CallInputs(CallType=CallTypes.shell)
    >>> mi_results = mi_ses_from_function(
    ...     delegate=StatCalculator,
    ...     df_implicates=srmi.df_implicates,
    ...     arguments=arguments,
    ...     join_on=["Variable"],
    ...     parallel=True,
    ...     parallel_inputs=parallel_config
    ... )

    Notes
    -----
    The function implements the standard MI workflow:
    1. Apply delegate function to each imputed dataset
    2. Collect estimates and SEs from each implicate
    3. Combine using Rubin's rules for MI inference
    4. Calculate degrees of freedom and missing information rates

    delegate must return a StatCalculator (or subclass - see
    [`AdapterStats`][survey_kit.statistics.adapter_stats.AdapterStats] for
    building one directly from df_estimates/df_ses, without needing raw
    microdata/replicate weights at all). If it also populates df_vcov (the
    per-implicate variance-covariance matrix - long/pairwise form: join_on
    columns suffixed "_1"/"_2" plus one value column matching the single
    stat column in df_estimates), that's combined across implicates via
    the matrix form of Rubin's rules and stored as the resulting
    [`MultipleImputation.df_vcov`][survey_kit.statistics.multiple_imputation.MultipleImputation] -
    needed for `.compare()`/contrasts between two rows of the same result
    to get a correct joint standard error instead of assuming
    independence.

    See Also
    --------
    [`StatCalculator`][survey_kit.statistics.calculator.StatCalculator] : Main class for statistical calculations
    [`MultipleImputation`][survey_kit.statistics.multiple_imputation.MultipleImputation] : Class for MI results
    """

    #   Don't edit the arguments dictionary
    arguments = copy(arguments)

    join_on = _join_on_with_by(join_on, arguments)

    if parallel:
        if path_srmi != "":
            n_implicates = SRMI.load(path_srmi).replication.n_implicates
        else:
            n_implicates = len(df_implicates)
        if parallel_inputs is None:
            logger.info("Defaulting to shell for parallel estimation")
            parallel_inputs = CallInputs(
                call_type=CallTypes.shell, n_cpu=int(config.cpus / n_implicates)
            )

        del n_implicates
        arguments = locals().copy()

        implicate_stats = _mi_ses_from_function_parallel(**arguments)

    else:
        arguments = locals().copy()

        del arguments["parallel"]
        del arguments["parallel_inputs"]
        implicate_stats = _mi_ses_from_function_sequential(**arguments)

    if len(implicate_stats):
        mi_stats = MultipleImputation(
            implicate_stats=implicate_stats, join_on=join_on, rounding=rounding
        )
        mi_stats.calculate()

        return mi_stats

    else:
        return None


def _mi_ses_from_function_sequential(
    delegate,
    join_on: list,
    path_srmi: str = "",
    df_implicates: list[IntoFrameT] | DataFrameList | None = None,
    index: list | None = None,
    df_noimputes: IntoFrameT | None = None,
    arguments: dict | None = None,
    df_argument_name: str = "df",
    implicate_name: str = "___implicate___",
    rounding: Rounding | None = None,
    round_output: bool = True,
) -> list[ReplicateStats | StatCalculator]:
    if rounding is None:
        rounding = Rounding(round_output)

    arguments = locals().copy()

    implicate_stats = []

    if path_srmi != "":
        df_implicates = SRMI.load(path_srmi).df_implicates

    for implicate_number in range(0, len(df_implicates)):
        imp_statsi = _mi_ses_from_function_one_implicate(
            implicate_number=implicate_number, **arguments
        )

        if imp_statsi is not None:
            implicate_stats.append(imp_statsi)

    return implicate_stats


def _mi_ses_from_function_parallel(
    delegate,
    join_on: list,
    df_implicates: list[IntoFrameT] | DataFrameList | None = None,
    path_srmi: str = "",
    index: list | None = None,
    df_noimputes: IntoFrameT | None = None,
    arguments: dict | None = None,
    df_argument_name: str = "df",
    implicate_name: str = "___implicate___",
    rounding: Rounding | None = None,
    round_output: bool = True,
    parallel: bool = False,
    parallel_inputs: CallInputs | None = None,
) -> list[ReplicateStats | StatCalculator]:
    if rounding is None:
        rounding = Rounding(round_output)

    if path_srmi != "":
        df_implicates = None

    #   Convert dataframelist to list of dataframes for saving
    if type(df_implicates) is DataFrameList:
        df_implicates = df_implicates._df_list
    arguments = locals().copy()
    del arguments["parallel"]
    del arguments["parallel_inputs"]

    implicate_stats = []
    random_file_save = next(tempfile._get_candidate_names())

    path_temp_dict = Path(f"{config.path_temp_files}/{random_file_save}").as_posix()

    SerializableDictionary(arguments).save(path=path_temp_dict)

    function_list = []
    path_implicates = []

    if path_srmi != "":
        n_implicates = SRMI.load(path_srmi).replication.n_implicates
    else:
        n_implicates = len(df_implicates)

    for implicate_number in range(n_implicates):
        path_temp_implicate = Path(
            f"{config.path_temp_files}/{random_file_save}_implicate_{implicate_number}"
        ).as_posix()

        f = FunctionFromPython(
            function=_mi_ses_from_function_one_implicate,
            parameters=dict(
                implicate_number=implicate_number, path_save=path_temp_implicate
            ),
        )

        f.parameters_positional_post = ["**d_implicate"]
        f.add_pre_function("from survey_kit.serializable import SerializableDictionary")
        f.add_pre_function(
            f"d_implicate = SerializableDictionary.load(path='{path_temp_dict}')"
        )

        path_implicates.append(path_temp_implicate)
        function_list.append(f)

    log = run_function_list(
        function_list, call_input=parallel_inputs, run_all=True, testing=False
    )

    #   Collect the results
    if path_srmi != "":
        n_implicates = SRMI.load(path_srmi).replication.n_implicates
    else:
        n_implicates = len(df_implicates)

    for implicate_number in range(n_implicates):
        path_implicate = path_implicates[implicate_number]

        imp_statsi = Serializable.load(path_implicate, delete=True)

        if imp_statsi is not None:
            implicate_stats.append(imp_statsi)

    #   Clean up
    SerializableDictionary.delete(path=path_temp_dict)

    return implicate_stats


def _mi_ses_from_function_one_implicate(
    implicate_number: int,
    delegate,
    join_on: list,
    df_implicates: list[IntoFrameT] | DataFrameList | None = None,
    path_srmi: str = "",
    index: list | None = None,
    df_noimputes: IntoFrameT | None = None,
    arguments: dict | None = None,
    df_argument_name: str = "df",
    implicate_name: str = "___implicate___",
    rounding: Rounding | None = None,
    round_output: bool = True,
    path_save: str = "",
):
    if path_srmi != "":
        dfi = SRMI.load(path_srmi).df_implicates_by_index(implicate_number)
    else:
        dfi = df_implicates[implicate_number]

    logger.info(f"Implicate #{implicate_number + 1}")
    if df_noimputes is not None:
        if index is None:
            #   No merge index, assume merge by row
            dfi = concat_wrapper([dfi, df_noimputes], how="horizontal")
        else:
            dfi = join_list([dfi, df_noimputes], how="left", on=index)

    arguments[df_argument_name] = dfi
    out = delegate(**arguments)

    if not isinstance(out, StatCalculator):
        message = (
            f"delegate returned a {type(out).__name__}; expected a StatCalculator "
            "(or a subclass, e.g. AdapterStats - see survey_kit.statistics."
            "adapter_stats). Every adapter in survey_kit.statistics.adapters, and "
            "StatCalculator.from_function, already return one of these - if you're "
            "writing your own delegate, build an AdapterStats from your "
            "df_estimates/df_ses (+ optional df_vcov/df_tidy) instead of returning "
            "them directly."
        )
        logger.error(message)
        raise Exception(message)

    if len(rounding.cols_n) == 0 and len(out.rounding.cols_n):
        rounding.cols_n = out.rounding.cols_n

    if len(rounding.cols_round) == 0 and len(out.rounding.cols_round):
        rounding.cols_round = out.rounding.cols_round
    if out.replicates is None:
        bootstrap = out.bootstrap
    else:
        bootstrap = out.replicates.bootstrap
    imp_statsi = ReplicateStats(
        df_estimates=out.df_estimates,
        df_ses=out.df_ses,
        df_replicates=out.df_replicates,
        bootstrap=bootstrap,
        #   AdapterStats (a StatCalculator subclass - see
        #   adapter_stats.py) is the only kind of StatCalculator that
        #   ever populates these; a plain StatCalculator's
        #   replicate_stats never has them set, so this is a no-op
        #   for that case.
        df_vcov=out.replicate_stats.df_vcov,
        df_tidy=out.replicate_stats.df_tidy,
        missing_cells_are_zero=getattr(out, "missing_cells_are_zero", False),
    )

    if path_save != "":
        imp_statsi.save(path_save)
    return imp_statsi
