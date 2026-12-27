"""
Score repeated imputation results against known truth.

The design these functions assume (and the one they're built for):
treat a complete dataset as the population, and in each Monte Carlo
replication draw a sample, impose missingness (missingness.py), impute,
and estimate. Truth is the population value of each estimand. Across
replications:

    bias          mean(estimate) - truth
    emp_sd        Monte Carlo sd of the estimate (the "true" SE)
    se_ratio      sqrt(mean(se^2)) / emp_sd - is the reported SE (Rubin's
                  rules for MI) the right size? <1 = overconfident
    coverage      share of replications whose CI contains truth, using a
                  t quantile with each estimate's own df (Rubin's df for
                  MI) or normal when df is missing

Score more than the imputed results: the same estimator on the
complete sample (before deletion) is the control - if IT misses nominal
coverage, the variance estimator is the problem, not the imputation -
and complete-case analysis is the naive baseline.

Estimates go in "long" form - one row per estimand:
    [group columns...] + key columns (str) + Statistic (str) +
    estimate[, se, df, fmi]
which StatCalculator.to_long() (also AdapterStats, for regressions) and
MultipleImputation.to_long() return.
"""

from __future__ import annotations

import narwhals as nw
import numpy as np
import polars as pl
from narwhals.typing import IntoFrameT
from scipy.stats import norm, t as t_dist

from ... import logger

_STATISTIC = "Statistic"
_VALUE_COLUMNS = ["estimate", "se", "df", "fmi"]


def _to_polars(df: IntoFrameT | None) -> pl.DataFrame | None:
    if df is None:
        return None
    return nw.from_native(df).lazy().collect().to_polars()


def score(
    df_results: IntoFrameT,
    df_truth: IntoFrameT,
    group_by: list[str] | None = None,
    ci_level: float = 0.95,
    missing_truth: str = "raise",
) -> pl.DataFrame:
    """
    Bias, variance and coverage of repeated estimates against truth.

    Parameters
    ----------
    df_results : IntoFrameT
        Long-form estimates (see module docstring) stacked across
        replications, with whatever group columns distinguish the
        configurations being compared (e.g. "method", "mechanism") plus
        any replication id. Rows sharing group_by + keys + Statistic are
        treated as replications of one estimator.
    df_truth : IntoFrameT
        Long-form truth: keys + Statistic + estimate (se/df/fmi ignored),
        e.g. StatCalculator(df_population, ...).to_long().
    group_by : list[str] | None, optional
        Columns of df_results identifying a configuration. By default
        None (every row is one configuration).
    ci_level : float, optional
        Nominal confidence level for coverage, by default 0.95.
    missing_truth : str, optional
        What to do with result rows that have no truth row: "raise"
        (default) or "drop" (logged with a count). A result with no
        truth is usually a mistake in how truth was computed, but can
        be real: an estimand undefined in the population (a mean among
        earners in a group with no earners) that imputation makes
        defined by imputing values the population never has. Measure
        that failure with an estimand that IS defined (e.g. the share
        with earnings in that group), then drop these.

    Returns
    -------
    pl.DataFrame
        One row per group_by + keys + Statistic: n_reps, truth,
        mean_estimate, bias, relative_bias, standardized_bias (bias /
        emp_sd), bias_mc_se, emp_sd, rmse, model_se (sqrt of mean
        squared SE), se_ratio, coverage, coverage_mc_se, mean_ci_width,
        mean_fmi.
    """
    if group_by is None:
        group_by = []

    df_results = _to_polars(df_results)
    #   se/df/fmi are optional: a StatCalculator's to_long() has no df/fmi
    #       (normal critical value), and truth-like inputs have no se
    df_results = df_results.with_columns(
        [
            pl.lit(None, dtype=pl.Float64).alias(c)
            for c in _VALUE_COLUMNS
            if c not in df_results.columns
        ]
    )
    df_truth = _to_polars(df_truth)

    keys = [
        c
        for c in df_truth.columns
        if c not in [_STATISTIC] + _VALUE_COLUMNS
    ]
    missing_keys = [c for c in keys + [_STATISTIC] if c not in df_results.columns]
    if missing_keys:
        raise ValueError(f"df_results is missing key columns {missing_keys}")

    df_truth = df_truth.select(
        pl.col(keys).cast(pl.String),
        pl.col(_STATISTIC),
        pl.col("estimate").cast(pl.Float64).alias("truth"),
    )
    if df_truth.select(keys + [_STATISTIC]).is_duplicated().any():
        raise ValueError("df_truth has more than one row for some estimand")

    df = df_results.with_columns(pl.col(keys).cast(pl.String)).join(
        df_truth, on=keys + [_STATISTIC], how="left", nulls_equal=True, maintain_order="left"
    )
    if missing_truth not in ("raise", "drop"):
        raise ValueError(f'missing_truth must be "raise" or "drop", got {missing_truth!r}')
    n_no_truth = df.filter(pl.col("truth").is_null()).height
    if n_no_truth and missing_truth == "drop":
        logger.warning(
            f"score(): dropped {n_no_truth} result rows with no matching truth "
            f"({df.filter(pl.col('truth').is_null()).select(keys + [_STATISTIC]).unique().height} "
            "distinct estimands)"
        )
        df = df.filter(pl.col("truth").is_not_null())
    elif n_no_truth:
        example = (
            df.filter(pl.col("truth").is_null())
            .select(keys + [_STATISTIC])
            .unique()
            .head(5)
        )
        raise ValueError(
            f"{n_no_truth} result rows have no matching truth, e.g.\n{example}"
        )

    #   Per-row critical value: t with the estimate's own df (Rubin's df
    #       for MI), normal when df is unavailable
    p = (1 + ci_level) / 2
    df_values = df["df"].to_numpy().astype(float)
    finite = np.isfinite(df_values) & (df_values > 0)
    critical = np.full(len(df_values), norm.ppf(p))
    critical[finite] = t_dist.ppf(p, df_values[finite])
    df = df.with_columns(pl.Series("___critical___", critical))

    c_error = pl.col("estimate") - pl.col("truth")
    c_half_width = pl.col("___critical___") * pl.col("se")
    group = group_by + keys + [_STATISTIC]

    return (
        df.filter(pl.col("estimate").is_not_null())
        .group_by(group)
        .agg(
            pl.len().alias("n_reps"),
            pl.col("truth").first(),
            pl.col("estimate").mean().alias("mean_estimate"),
            c_error.mean().alias("bias"),
            pl.col("estimate").std().alias("emp_sd"),
            (c_error**2).mean().sqrt().alias("rmse"),
            (pl.col("se") ** 2).mean().sqrt().alias("model_se"),
            pl.when(pl.col("se").is_not_null())
            .then(c_error.abs() <= c_half_width)
            .otherwise(None)
            .mean()
            .alias("coverage"),
            (2 * c_half_width).mean().alias("mean_ci_width"),
            pl.col("fmi").mean().alias("mean_fmi"),
        )
        .with_columns(
            pl.when(pl.col("truth") != 0)
            .then(pl.col("bias") / pl.col("truth").abs())
            .alias("relative_bias"),
            #   Undefined (null, not NaN/inf - which would poison any
            #       mean across estimands) when the estimate never varied,
            #       e.g. a quantile of heaped values in a small group
            pl.when(pl.col("emp_sd") > 0)
            .then(pl.col("bias") / pl.col("emp_sd"))
            .alias("standardized_bias"),
            (pl.col("emp_sd") / pl.col("n_reps").sqrt()).alias("bias_mc_se"),
            pl.when(pl.col("emp_sd") > 0)
            .then(pl.col("model_se") / pl.col("emp_sd"))
            .alias("se_ratio"),
            (
                pl.col("coverage") * (1 - pl.col("coverage")) / pl.col("n_reps")
            )
            .sqrt()
            .alias("coverage_mc_se"),
        )
        .select(
            group
            + [
                "n_reps",
                "truth",
                "mean_estimate",
                "bias",
                "relative_bias",
                "standardized_bias",
                "bias_mc_se",
                "emp_sd",
                "rmse",
                "model_se",
                "se_ratio",
                "coverage",
                "coverage_mc_se",
                "mean_ci_width",
                "mean_fmi",
            ]
        )
        .sort(group, nulls_last=True)
    )


def summarize_scores(
    df_scores: IntoFrameT,
    group_by: list[str],
    coverage_floor: float = 0.90,
) -> pl.DataFrame:
    """
    Collapse score() output across estimands - e.g. across every
    by-group of a conditional statistic - so configurations compare on
    one row each.

    Parameters
    ----------
    df_scores : IntoFrameT
        score() output.
    group_by : list[str]
        Columns to keep (e.g. ["method", "mechanism", "Statistic"]);
        everything else is pooled.
    coverage_floor : float, optional
        Threshold for share_coverage_below, by default 0.90.

    Returns
    -------
    pl.DataFrame
        One row per group_by: n_estimands, mean/min coverage, share of
        estimands with coverage below coverage_floor, mean/max absolute
        standardized bias, mean absolute relative bias, median se_ratio.
    """
    df_scores = _to_polars(df_scores)
    return (
        df_scores.group_by(group_by)
        .agg(
            pl.len().alias("n_estimands"),
            pl.col("coverage").mean().alias("mean_coverage"),
            pl.col("coverage").min().alias("min_coverage"),
            (pl.col("coverage") < coverage_floor)
            .mean()
            .alias("share_coverage_below"),
            pl.col("standardized_bias").abs().mean().alias("mean_abs_std_bias"),
            pl.col("standardized_bias").abs().max().alias("max_abs_std_bias"),
            pl.col("relative_bias").abs().mean().alias("mean_abs_rel_bias"),
            pl.col("se_ratio").median().alias("median_se_ratio"),
        )
        .sort(group_by, nulls_last=True)
    )
