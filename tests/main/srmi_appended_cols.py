"""
What's worked out from the imputed data, saved with each implicate:
SRMI.save_appended_cols_to_implicates().

As for SPM poverty: each implicate has its own incomes, so its own household
resources and its own poor households. They're saved, come back with each
implicate (also after SRMI.load()), and go in the statistics for all of them.
"""

import polars as pl

from survey_kit import config, logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.bootstrap import bayes_bootstrap
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

N, N_IMPLICATES = 900, 3
path_model = f"{config.path_temp_files}/py_srmi_appended_cols"


def spm(df) -> pl.DataFrame:
    """Each person's household's resources, and whether they're under its threshold."""
    df = pl.DataFrame(df.lazy().collect())
    resources = pl.col("earnings").sum().over("hh")
    threshold = 15 * pl.len().over("hh") ** 0.7
    #   (not in the data's order, so it has to be joined on by the index)
    return df.select("id", resources=resources, poor=resources < threshold).sample(fraction=1, shuffle=True, seed=1)


def same(a: pl.DataFrame, b: pl.DataFrame) -> bool:
    return a.sort("id").equals(b.sort("id"))


if __name__ == "__main__":
    set_seed(2024)
    rng = RandomNumberGenerator()
    df = pl.DataFrame({"id": range(N), "hh": [i // 3 for i in range(N)], "x": rng.normal(size=N)})
    df = df.with_columns(earnings=20 + 8 * pl.col("x") + pl.Series(rng.normal(size=N)) * 6)
    df = df.with_columns(earnings=pl.when(pl.Series(rng.random(N) < 0.3)).then(None).otherwise("earnings"))

    srmi = SRMI(
        df=df,
        index=["id"],
        replication=SRMI.Replication(n_implicates=N_IMPLICATES, n_iterations=1, seed=5),
        parallel=SRMI.Parallel(enabled=False),
        storage=SRMI.Storage(path_model=path_model, force_start=True),
    )
    srmi.add("earnings", model=["x"])
    srmi.run()

    made = [spm(d) for d in srmi.df_implicates]
    assert not same(made[0], made[1]), "each implicate should have its own resources"
    srmi.save_appended_cols_to_implicates(made, columns=["resources", "poor"], name="spm")

    def check(run: SRMI, about: str) -> None:
        both = run.df_implicates_with_appended_cols
        assert len(both) == N_IMPLICATES
        for i, (d, mine) in enumerate(zip(both, made)):
            d = d.lazy().collect()
            assert d.height == N and d["spm_poor"].null_count() == 0
            found = d.select("id", resources="spm_resources", poor="spm_poor")
            assert same(found, mine), f"{about}: implicate {i + 1} has the wrong columns"
            #   They go with this implicate's earnings
            assert same(found, spm(d)), f"{about}: implicate {i + 1}'s don't go with its earnings"
        for d in run.df_implicates:
            assert not any(c.startswith("spm_") for c in d.lazy().collect_schema().names())

    check(srmi, "after the run")
    loaded = SRMI.load(path_model)
    check(loaded, "loaded")
    logger.info("Each implicate's own columns, after the run and loaded: PASSED")

    #   Saved again, they're replaced
    richer = [d.with_columns(pl.col("resources") + 1, poor=pl.lit(False)) for d in made]
    loaded.save_appended_cols_to_implicates(richer, columns=["resources", "poor"], name="spm")
    for d in SRMI.load(path_model).df_implicates_with_appended_cols:
        assert not d.lazy().collect()["spm_poor"].any()
    loaded.save_appended_cols_to_implicates(made, columns=["resources", "poor"], name="spm")
    check(SRMI.load(path_model), "replaced")
    logger.info("Saved again: PASSED")

    #   The poverty rate, from all of the implicates
    weights = bayes_bootstrap(n_rows=N, n_draws=11, seed=3, prefix="weight_", initial_weight_index=0)
    results = mi_ses_from_function(
        delegate=StatCalculator,
        df_implicates=SRMI.load(path_model).df_implicates_with_appended_cols,
        df_noimputes=weights.with_row_index("id"),
        index=["id"],
        arguments=dict(
            statistics=Statistics(stats=["mean"], columns=["spm_poor"]),
            replicates=Replicates(weight_stub="weight_", n_replicates=10),
        ),
        join_on=["Variable"],
    )
    estimate = results.df_estimates.lazy().collect()["mean"].item()
    weighted = [d.join(weights.with_row_index("id").select("id", "weight_0"), on="id") for d in made]
    rates = [d.select((pl.col("poor") * pl.col("weight_0")).sum() / pl.col("weight_0").sum()).item() for d in weighted]
    assert len(set(rates)) > 1 and abs(estimate - sum(rates) / len(rates)) < 1e-9, (estimate, rates)
    assert results.df_ses.lazy().collect()["mean"].item() > 0
    #   SRMI.pipe() changes the data and the implicates
    n = N // 3
    loaded.pipe(lambda d, digits: d.filter(pl.col("id") < n).with_columns(pl.col("earnings").round(digits)), dict(digits=1))
    assert loaded.df.lazy().collect().height == n
    for d, original in zip(loaded.df_implicates, srmi.df_implicates):
        wanted = original.lazy().collect().sort("id").head(n)["earnings"].round(1)
        assert d.lazy().collect().sort("id")["earnings"].equals(wanted)
    logger.info("SRMI.pipe(): PASSED")
    logger.info(f"Poverty rate {estimate:.3f}, from implicates with {[round(r, 3) for r in rates]}: PASSED")
