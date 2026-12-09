"""
by= with a total (by=dict(all=[], year=["year"])): the total row's by column
is null, and stays null - not 0, not NaN, not a float - through:
  1. StatCalculator with replicates (the by column kept its dtype)
  2. compare() (the total row was dropped: null keys didn't join)
  3. mi_ses_from_function with join_on not naming the by column (it's
     added; before, every row collapsed onto the total)
  4. tabulate through from_function under MI (the total's null by column
     was filled with 0 and averaged into the other years)
"""

import numpy as np
import polars as pl

from survey_kit import logger
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.statistics import Statistics
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.tabulate import tabulate
from survey_kit.statistics.multiple_imputation import mi_ses_from_function

rng = np.random.default_rng(1)
n = 300
n_replicates = 4
df = pl.DataFrame(
    {
        "id": np.arange(n),
        "year": rng.integers(2020, 2023, n).astype(np.int16),
        "region": rng.choice(["N", "S"], n),
        "x": rng.normal(size=n),
        **{f"weight_{i}": rng.uniform(1, 2, n) for i in range(n_replicates + 1)},
    }
)
replicates = Replicates(
    weight_stub="weight_", n_replicates=n_replicates, bootstrap=True
)
by = dict(all=[], year=["year"])
years = [None, 2020, 2021, 2022]


def collect(d) -> pl.DataFrame:
    return d.collect() if isinstance(d, pl.LazyFrame) else d


def check_years(d: pl.DataFrame, label: str, per_year: int = 1):
    assert d.schema["year"] == pl.Int16, (label, d.schema["year"])
    counts = d.group_by("year").len()
    assert sorted(counts["year"].to_list(), key=lambda v: (v is not None, v)) == years, (
        label,
        counts,
    )
    assert (counts["len"] == per_year).all(), (label, counts)


def stat_calculator(d):
    return StatCalculator(
        d,
        statistics=Statistics(stats=["mean"], columns=["x"]),
        weight="weight_0",
        replicates=replicates,
        by=by,
        display=False,
    )


#   1) Replicates
logger.info("=== 1) StatCalculator with replicates ===")
sc = stat_calculator(df)
check_years(collect(sc.df_estimates), "estimates")
check_years(collect(sc.df_ses), "ses")

#   2) compare() keeps the total row
logger.info("=== 2) compare ===")
sc2 = stat_calculator(df.with_columns(pl.col("x") + 0.1))
comparison = sc.compare(sc2, display=False)
df_difference = collect(comparison["difference"].df_estimates)
check_years(df_difference, "difference")
assert np.allclose(df_difference["mean"].to_numpy(), 0.1)

#   3) MI, join_on without the by column
logger.info("=== 3) MI with join_on=['Variable'] ===")
df_base = df.drop("x", "region")
implicates = [df.select("id", (pl.col("x") + 0.1 * k).alias("x")) for k in range(3)]
mi = mi_ses_from_function(
    delegate=StatCalculator,
    df_implicates=implicates,
    df_noimputes=df_base,
    index=["id"],
    arguments=dict(
        statistics=Statistics(stats=["mean"], columns=["x"]),
        weight="weight_0",
        replicates=replicates,
        by=by,
        display=False,
    ),
    join_on=["Variable"],
    parallel=False,
)
df_mi = collect(mi.df_estimates)
check_years(df_mi, "mi estimates")
check_years(collect(mi.df_ses), "mi ses")
#   Each implicate shifts x by 0.1 * k, so the MI estimate is sc's + 0.1
df_expected = collect(sc.df_estimates).rename({"mean": "expected"})
joined = df_mi.join(df_expected, on=["Variable", "year"], nulls_equal=True)
assert joined.height == 4
assert np.allclose(joined["mean"] - joined["expected"], 0.1)

#   4) tabulate through from_function under MI
logger.info("=== 4) tabulate under MI ===")
implicates_tab = [
    df.select("id", "region").with_columns(
        pl.when(pl.col("id") % 7 == k)
        .then(pl.lit("E"))
        .otherwise(pl.col("region"))
        .alias("region")
    )
    for k in range(3)
]
mi_tab = mi_ses_from_function(
    delegate=StatCalculator.from_function,
    df_implicates=implicates_tab,
    df_noimputes=df.drop("region", "x"),
    index=["id"],
    join_on=["region"],
    arguments={
        "delegate": tabulate,
        "estimate_ids": ["region"],
        "arguments": {"columns": "region"},
        "weight": "weight_0",
        "replicates": replicates,
        "by": by,
        "display": False,
        "round_output": False,
    },
    parallel=False,
)
df_tab = collect(mi_tab.df_estimates)
check_years(df_tab, "tabulate mi", per_year=3)
#   Shares sum to 1 within the total and within each year
share_sums = df_tab.group_by("year").agg(pl.col("share").sum())
assert np.allclose(share_sums["share"].to_numpy(), 1.0), share_sums

logger.info("by_totals: all checks passed")
