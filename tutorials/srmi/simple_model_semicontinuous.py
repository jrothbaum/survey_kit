import narwhals as nw
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.utilities.dataframe import summary
from survey_kit import logger, config
from survey_kit.utilities.random import RandomData


# %%
# A semicontinuous ("two-part") variable: most people have $0 of
#   self-employment income, everyone else some positive amount. "Is it
#   zero?" and "how much, if not?" are two different models
df = (
    RandomData(n_rows=4_000, seed=20260913)
    .index("person_id")
    .normal("x1")
    .normal("u", mean=0.4 * pl.col("x1"))
    .normal("amount", mean=15_000 + 6_000 * pl.col("x1"), sd=4_000)
    .with_columns(
        has_self_employment_income=(pl.col("u") > 0.8).cast(pl.Int64),
        self_employment_income=pl.when(pl.col("u") > 0.8).then("amount").otherwise(0.0),
    )
    .drop("u", "amount")
    #   Only the amount is missing: people usually say whether they have an
    #       income source even when they skip how much
    .missing("self_employment_income", 0.2)
    .to_df(compress=False)
)


# %%
logger.info(
    "yn_pairs={value_var: yn_var} routes self_employment_income through a proper "
    "two-part model: has_self_employment_income gates it, and only the "
    "has_self_employment_income==True population gets a real continuous model fit"
)

srmi = SRMI.simple_model(
    df=df,
    index="person_id",
    yn_pairs={"self_employment_income": "has_self_employment_income"},
    replication=SRMI.Replication(n_implicates=2, n_iterations=2),
    parallel=SRMI.Parallel(enabled=False),
    bootstrap=SRMI.Bootstrap(enabled=True),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/tutorial_simple_model_semicontinuous",
        force_start=True,
    ),
)

logger.info(f"Built variables: {[v.impute_var for v in srmi.variables]}")

# %%
logger.info("Run it")
srmi.run()

# %%
logger.info(
    "Every imputed value respects the hurdle: 0 whenever "
    "has_self_employment_income is False, a real positive draw otherwise"
)
#   has_self_employment_income is an int-coded (0/1) column, not a real
#       boolean - use == 0 rather than ~, which does bitwise (not logical)
#       negation on a non-boolean column and would match every row
_ = (
    srmi.df_implicates.filter(nw.col("has_self_employment_income") == 0)
    .select("self_employment_income")
    .pipe(summary)
)
