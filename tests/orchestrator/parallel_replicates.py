"""
Parallel replicate SEs and MI implicates (orchestrator jobs via
parallel_map) match the in-process runs: a custom delegate (weighted
regression slope by group) through StatCalculator.from_function with
replicate weights, and mi_ses_from_function over implicates.
"""

import polars as pl

from survey_kit.utilities.random import RandomData, set_seed, generate_seed
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.bootstrap import bayes_bootstrap
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.orchestration.utilities import CallInputs
from survey_kit.orchestration.parallel_map import chunk_ranges
from survey_kit import logger


def slope(df, weight: str) -> pl.DataFrame:
    """
    Weighted least-squares slope of y on x, by group (df eager or lazy).
    Defined in a script, a delegate for parallel jobs imports what it uses
    (it's pickled without the script's globals).
    """
    import polars as pl

    w, x, y = pl.col(weight), pl.col("x"), pl.col("y")
    x_dev = x - (w * x).sum() / w.sum()
    return (
        df.lazy()
        .group_by("g")
        .agg(((w * x_dev * y).sum() / (w * x_dev**2).sum()).alias("slope"))
        .sort("g")
        .collect()
    )


def assert_same(a: pl.DataFrame, b: pl.DataFrame, label: str):
    a, b = (d.lazy().collect() for d in (a, b))
    a, b = a.sort(a.columns[0]), b.sort(b.columns[0])
    assert a.columns == b.columns and a.height == b.height, (label, a, b)
    for c in a.columns:
        if a[c].dtype.is_float():
            assert ((a[c] - b[c]).abs() <= 1e-12 * (1 + a[c].abs())).all(), (label, c)
        else:
            assert a[c].equals(b[c]), (label, c)


if __name__ == "__main__":
    set_seed(20261221)
    n, n_rep = 2000, 12
    df = (
        RandomData(n_rows=n, seed=generate_seed())
        .integer("g", 1, 3)
        .np_distribution("x", "normal")
        .np_distribution("e", "normal")
        .to_df(compress=False)
        .with_columns(y=2 * pl.col("x") + pl.col("e"))
    )
    df = pl.concat(
        [df, bayes_bootstrap(n_rows=n, n_draws=n_rep + 1, seed=generate_seed(), initial_weight_index=0, prefix="w_")],
        how="horizontal",
    )
    replicates = Replicates(weight_stub="w_", n_replicates=n_rep, bootstrap=True)
    budget = CallInputs.budget(max_cpus=4, max_mem_in_mb=4000, mem_per_job_mb=1000)

    #   Chunking: one job per slot the budget runs at once, or a fixed size
    assert [len(r) for r in chunk_ranges(13, budget)] == [4, 4, 4, 1]
    assert [len(r) for r in chunk_ranges(13, budget, tasks_per_job=5)] == [5, 5, 3]

    #   1) Replicate SEs: parallel == in-process
    def run(parallel):
        sc = StatCalculator.from_function(
            delegate=slope,
            estimate_ids=["g"],
            df=df,
            weight="w_0",
            replicates=replicates,
            display=False,
            round_output=False,
            parallel=parallel,
        )
        return sc

    sequential = run(False)
    for parallel, label in ((budget, "budget"), (True, "True")):
        par = run(parallel)
        for part in ("df_estimates", "df_ses"):
            assert_same(getattr(sequential, part), getattr(par, part), f"replicates {label} {part}")
    logger.info("parallel replicate SEs match the in-process loop")

    #   2) MI implicates: parallel == in-process
    implicates = [df.with_columns(y=pl.col("y") + 0.1 * i * pl.col("e")) for i in range(3)]

    def run_mi(parallel):
        return mi_ses_from_function(
            delegate=StatCalculator.from_function,
            df_implicates=implicates,
            arguments=dict(
                delegate=slope,
                estimate_ids=["g"],
                weight="w_0",
                replicates=replicates,
                display=False,
                round_output=False,
            ),
            join_on=["g"],
            parallel=parallel,
        )

    mi_sequential, mi_parallel = run_mi(False), run_mi(budget)
    for part in ("df_estimates", "df_ses", "df_df"):
        assert_same(getattr(mi_sequential, part), getattr(mi_parallel, part), f"mi {part}")
    logger.info("parallel MI implicates match the in-process run")
    logger.info("parallel_replicates tests passed")
