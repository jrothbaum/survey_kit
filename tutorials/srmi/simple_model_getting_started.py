import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.utilities.dataframe import summary
from survey_kit import logger, config
from survey_kit.utilities.random import RandomData


# %%
# Random data: income and has_disability have missing values
df = (
    RandomData(n_rows=5_000, seed=20260913)
    .index("person_id")
    .integer("age", 18, 89)
    .integer("education_years", 8, 19)
    .normal("x1")
    .normal("x2")
    .normal("income", mean=40_000 + 8_000 * pl.col("x1") - 3_000 * pl.col("x2"), sd=5_000)
    .normal("u", mean=0.5 * pl.col("x1"))
    .with_columns(has_disability=(pl.col("u") > 1.0).cast(pl.Int64))
    .drop("x1", "x2", "u")
    .missing("income", 0.2)
    .missing("has_disability", 0.15)
    .to_df(compress=False)
)
logger.info(df.null_count())


# %%
logger.info("That's it - point SRMI.simple_model() at the dataframe and an id column")
logger.info(
    "It finds every column with missing values, figures out whether each one is "
    "binary or continuous, and picks a sensible model for each - no Variable objects "
    "to build by hand."
)

srmi = SRMI.simple_model(
    df=df,
    index="person_id",
    replication=SRMI.Replication(n_implicates=3, n_iterations=3),
    parallel=SRMI.Parallel(enabled=False),
    bootstrap=SRMI.Bootstrap(enabled=True),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/tutorial_simple_model_getting_started",
        force_start=True,
    ),
)

# %%
logger.info("Inspect what it decided before running anything")
logger.info(
    srmi.simple_model_summary().select(
        "variable", "class", "class_from", "modeltype", "predictors"
    )
)

# %%
logger.info("Now actually run the imputation")
srmi.run()

# %%
logger.info("Look at one completed implicate")
_ = srmi.df_implicates.pipe(summary)
