"""
The evaluation population: CPS ASEC adults whose earnings were reported.

Population = persons 18-64 who completed the ASEC supplement interview
(FL_665 == 1, so not whole-supplement imputed) with every earnings
allocation flag 0 (amount, yes/no, source, and each of wage/salary,
self-employment, farm) and total earnings >= 0. Treated as a fixed
finite population: each Monte Carlo replication samples from it.

Columns (all numeric, no nulls):
    id                row id
    earn              total person earnings (PEARNVAL), >= 0 - the target
    age, female, educ (1 <HS, 2 HS, 3 some college/assoc, 4 BA, 5 grad),
    race (1 white, 2 black, 3 asian, 4 other), hispanic, married,
    region (1-4), lfstat (March: 1 employed, 2 unemployed, 3 not in LF),
    clswkr (A_CLSWKR, 0 NIU), occ (A_MJOCC, 0 NIU), disabled,
    in_school, noncitizen, agegrp (1: 18-24, 2: 25-34, ... 5: 55-64)
                      - imputation-model covariates
    weeks, hours, firm_size
                      - prior-year work: held OUT of the earnings
                        design's imputation model (drive its held-out
                        MNAR mechanism); weeks and hours are imputed
                        targets in the work design
    state, dtocc, log_hh_other_earn, hh_size
                      - extra predictors for the work design: state
                        (51 levels), detailed occupation (A_DTOCC, 0 NIU),
                        log(1 + other household members' earnings),
                        persons in the household
    occupation, occ_group
                      - longest job last year: the detailed code (OCCUP,
                        about 525) and its major group (WEMOCG, 22 and the
                        armed forces), 0 for people who didn't work - for
                        the categories design
    penplan           1 if a pension plan at work (held out everywhere -
                        drives the work design's held-out MNAR mechanism)
    weight            CPS supplement weight (MARSUPWT) - only used to set
                        unequal selection probabilities (run.py
                        --sampling pps); the truth stays unweighted
    work_reported     weeks and hours reported too (not allocated), and
                        earnings > 0 exactly when weeks > 0 - the work
                        design's population
    categories_reported
                      - work_reported, with occupation and education not
                        allocated either - the categories design's population
    empirical_logit   fitted logit of real earnings allocation on the
                      model covariates, from all supplement respondents
                      18-64 (drives the empirical MAR mechanism)

Run directly to (re)build the cached parquet and print a summary:
    uv run python benchmarks/imputation/population.py [--year 2025]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from survey_kit import logger

DIR_OUTPUT = Path(__file__).resolve().parents[2] / ".scratch" / "benchmarks" / "imputation"

ALLOCATION_FLAGS = [
    "I_ERNYN",
    "I_ERNVAL",
    "I_ERNSRC",
    "I_WSVAL",
    "I_SEVAL",
    "I_FRMVAL",
]

#   Imputation-model covariates, and the subset that are unordered codes
COVARIATES = [
    "age",
    "female",
    "educ",
    "race",
    "hispanic",
    "married",
    "region",
    "lfstat",
    "clswkr",
    "occ",
    "disabled",
    "in_school",
    "noncitizen",
]
CATEGORICAL = ["educ", "race", "region", "lfstat", "clswkr", "occ"]
HELD_OUT = ["weeks", "hours", "firm_size"]
WORK_ALLOCATION_FLAGS = ["I_WKSWK", "I_HRSWK"]
CATEGORY_ALLOCATION_FLAGS = ["I_OCCUP", "AXHGA"]


def path_population(year: int) -> Path:
    return DIR_OUTPUT / f"population_{year}.parquet"


def _recode(df: pl.LazyFrame) -> pl.LazyFrame:
    return df.select(
        pl.col("PEARNVAL").cast(pl.Float64).alias("earn"),
        pl.col("A_AGE").cast(pl.Int64).alias("age"),
        (pl.col("A_SEX") == 2).cast(pl.Int8).alias("female"),
        pl.when(pl.col("A_HGA") <= 38)
        .then(1)
        .when(pl.col("A_HGA") == 39)
        .then(2)
        .when(pl.col("A_HGA") <= 42)
        .then(3)
        .when(pl.col("A_HGA") == 43)
        .then(4)
        .otherwise(5)
        .cast(pl.Int8)
        .alias("educ"),
        pl.col("PRDTRACE")
        .replace_strict({1: 1, 2: 2, 4: 3}, default=4)
        .cast(pl.Int8)
        .alias("race"),
        (pl.col("PEHSPNON") == 1).cast(pl.Int8).alias("hispanic"),
        pl.col("A_MARITL").is_in([1, 2, 3]).cast(pl.Int8).alias("married"),
        pl.col("GEREG").cast(pl.Int8).alias("region"),
        pl.when(pl.col("PEMLR").is_in([0, 1, 2]))
        .then(1)
        .when(pl.col("PEMLR").is_in([3, 4]))
        .then(2)
        .otherwise(3)
        .cast(pl.Int8)
        .alias("lfstat"),
        pl.col("A_CLSWKR").cast(pl.Int8).alias("clswkr"),
        pl.col("A_MJOCC").cast(pl.Int8).alias("occ"),
        (pl.col("PRDISFLG") == 1).cast(pl.Int8).alias("disabled"),
        pl.col("A_ENRLW").is_in([1, 2]).cast(pl.Int8).alias("in_school"),
        (pl.col("PRCITSHP") == 5).cast(pl.Int8).alias("noncitizen"),
        pl.col("WKSWORK").cast(pl.Int64).alias("weeks"),
        pl.col("HRSWK").cast(pl.Int64).alias("hours"),
        pl.col("NOEMP").cast(pl.Int8).alias("firm_size"),
        (pl.col("PENPLAN") == 1).cast(pl.Int8).alias("penplan"),
        pl.col("GESTFIPS").cast(pl.Int16).alias("state"),
        pl.col("A_DTOCC").cast(pl.Int8).alias("dtocc"),
        (pl.col("hh_earn") - pl.col("PEARNVAL")).clip(lower_bound=0).log1p().alias("log_hh_other_earn"),
        pl.col("H_NUMPER").cast(pl.Int8).alias("hh_size"),
        pl.col("OCCUP").cast(pl.Int64).alias("occupation"),
        pl.when(pl.col("OCCUP") > 0).then(pl.col("WEMOCG")).otherwise(0).cast(pl.Int8).alias("occ_group"),
        (pl.col("MARSUPWT") / 100).alias("weight"),
        pl.max_horizontal([pl.col(c) for c in ALLOCATION_FLAGS]).alias("allocated"),
        pl.max_horizontal([pl.col(c) for c in WORK_ALLOCATION_FLAGS]).alias("work_allocated"),
        pl.max_horizontal([pl.col(c) for c in CATEGORY_ALLOCATION_FLAGS]).alias("category_allocated"),
        pl.col("FL_665"),
    ).with_columns(
        ((pl.col("age") - 15) // 10).clip(1, 5).cast(pl.Int8).alias("agegrp")
    )


def _design_matrix(df: pl.DataFrame) -> np.ndarray:
    """Main effects (categoricals one-hot, first level dropped), age quadratic, female x educ."""
    age_std = (pl.col("age") - 40) / 12
    return (
        df.select(
            age_std.alias("age"),
            (age_std**2).alias("age2"),
            *[pl.col(c) for c in COVARIATES if c not in CATEGORICAL + ["age"]],
            *[
                (pl.col("female") * (pl.col("educ") == level)).alias(f"female_educ{level}")
                for level in [2, 3, 4, 5]
            ],
            *[pl.col(c).cast(pl.String) for c in CATEGORICAL],
        )
        .to_dummies(columns=CATEGORICAL, drop_first=True)
        .cast(pl.Float64)
        .to_numpy()
    )


def _fit_allocation_logit(df_respondents: pl.DataFrame) -> "LogisticRegression":
    """
    Logit of real earnings allocation (any flag > 0) on the model
    covariates, among supplement respondents - the empirical item
    nonresponse mechanism, as far as these covariates explain it.
    """
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(penalty=None, max_iter=2_000)
    model.fit(_design_matrix(df_respondents), (df_respondents["allocated"] > 0).to_numpy())
    return model


def build_population(year: int = 2025) -> pl.DataFrame:
    from survey_kit_data.census.cps_asec import cps_asec

    d_cps = cps_asec(year)
    #   Household earnings over every member (all ages), before the
    #       age restriction
    df_person = d_cps["person"].with_columns(
        pl.col("PEARNVAL").clip(lower_bound=0).sum().over("PH_SEQ").alias("hh_earn")
    ).filter(pl.col("A_AGE").is_between(18, 64))
    df_hhld = d_cps["hhld"].select(
        pl.col("H_SEQ").alias("PH_SEQ"), "GEREG", "GESTFIPS", "H_NUMPER"
    )

    df_respondents = (
        _recode(df_person.join(df_hhld, on="PH_SEQ", how="left"))
        .filter(pl.col("FL_665") == 1)
        .collect()
    )
    logger.info(
        f"Supplement respondents 18-64: {df_respondents.height:,}, "
        f"earnings allocated: {(df_respondents['allocated'] > 0).mean():.1%}"
    )

    model = _fit_allocation_logit(df_respondents)

    df_pop = df_respondents.filter(
        (pl.col("allocated") == 0) & (pl.col("earn") >= 0)
    )
    logit = model.decision_function(_design_matrix(df_pop))
    df_pop = (
        df_pop.with_columns(
            pl.Series("empirical_logit", logit),
            (
                (pl.col("work_allocated") == 0)
                & ((pl.col("earn") > 0) == (pl.col("weeks") > 0))
                & ((pl.col("weeks") > 0) == (pl.col("hours") > 0))
            ).alias("work_reported"),
        )
        .with_columns(
            (
                pl.col("work_reported")
                & (pl.col("category_allocated") == 0)
                & ((pl.col("occupation") > 0) == (pl.col("weeks") > 0))
            ).alias("categories_reported")
        )
        .drop("allocated", "work_allocated", "category_allocated", "FL_665")
        .with_row_index("id")
        .with_columns(pl.col("id").cast(pl.Int64))
    )

    n_null = df_pop.null_count().sum_horizontal().item()
    if n_null:
        raise ValueError(f"population has {n_null} null values:\n{df_pop.null_count()}")
    return df_pop


def load_population(year: int | str = 2025, rebuild: bool = False) -> pl.DataFrame:
    """One year's population, or several years' together, e.g. "2021-2025" (for large samples)."""
    if isinstance(year, str) and "-" in year:
        first, last = (int(y) for y in year.split("-"))
        years = [load_population(y, rebuild).drop("id") for y in range(first, last + 1)]
        return pl.concat(years).with_row_index("id").with_columns(pl.col("id").cast(pl.Int64))
    path = path_population(year)
    #   (a file from before the categories design doesn't have its columns)
    if rebuild or not path.exists() or "categories_reported" not in pl.read_parquet_schema(path):
        df = build_population(year)
        path.parent.mkdir(parents=True, exist_ok=True)
        df.write_parquet(path)
        logger.info(f"Wrote {path}")
    return pl.read_parquet(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--year", type=int, default=2025)
    args = parser.parse_args()

    df = load_population(args.year, rebuild=True)
    pl.Config.set_tbl_cols(30)
    logger.info(f"Population: {df.height:,} rows")
    logger.info(
        df.select(
            pl.len().alias("n"),
            (pl.col("earn") > 0).mean().alias("share_earn"),
            pl.col("earn").filter(pl.col("earn") > 0).mean().alias("mean_earn_pos"),
            pl.col("earn").filter(pl.col("earn") > 0).median().alias("median_earn_pos"),
            pl.col("empirical_logit").std().alias("sd_empirical_logit"),
        )
    )
    logger.info(
        df.group_by("lfstat")
        .agg(pl.len(), (pl.col("earn") > 0).mean().alias("share_earn"), pl.col("weeks").mean())
        .sort("lfstat")
    )
