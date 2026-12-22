import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit import logger, config
from survey_kit.utilities.random import RandomData


# %%
# A common trap: hours worked only exist for the employed, so using hours
#   (or anything built from them) to impute "employed" reads the answer
#   off the column that's supposed to help predict it
df = (
    RandomData(n_rows=4_000, seed=20260913)
    .index("person_id")
    .normal("x1")
    .normal("u", mean=0.5 * pl.col("x1"))
    .normal("hours", mean=35, sd=5)
    .normal("income", mean=40_000 + 8_000 * pl.col("x1"), sd=5_000)
    .with_columns(
        employed=(pl.col("u") > 0.3).cast(pl.Int64),
        hours_worked=pl.when(pl.col("u") > 0.3).then(pl.col("hours")).otherwise(0.0),
        full_time=(pl.col("hours_worked") >= 35).cast(pl.Int64),
    )
    .drop("u", "hours")
    .missing("employed", 0.15)
    .missing("income", 0.2)
    .to_df(compress=False)
)


# %%
logger.info("exclude={var: [...]} keeps a predictor out of just ONE variable's model")
srmi_exclude = SRMI.simple_model(
    df=df,
    index="person_id",
    exclude={"employed": ["hours_worked", "full_time"]},
    replication=SRMI.Replication(n_implicates=1, n_iterations=1),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/tutorial_simple_model_predictors_exclude",
        force_start=True,
    ),
)
for v in srmi_exclude.variables:
    logger.info(f"  {v.impute_var} predictors: {v.model}")

# %%
logger.info(
    "exclude_global=[...] keeps a predictor out of EVERY variable's model - useful "
    "for something like a survey weight or a raw text field that's never a real "
    "predictor for anything"
)
srmi_exclude_global = SRMI.simple_model(
    df=df,
    index="person_id",
    exclude_global=["hours_worked", "full_time"],
    replication=SRMI.Replication(n_implicates=1, n_iterations=1),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/tutorial_simple_model_predictors_exclude_global",
        force_start=True,
    ),
)
for v in srmi_exclude_global.variables:
    logger.info(f"  {v.impute_var} predictors: {v.model}")

# %%
logger.info(
    "variables_to_impute=[...] gives an EXACT list - nothing else gets scanned for "
    "missingness, even if it has some. Handy when you only want to touch one or two "
    "columns in a much wider dataframe"
)
srmi_exact = SRMI.simple_model(
    df=df,
    index="person_id",
    variables_to_impute=["income"],
    replication=SRMI.Replication(n_implicates=1, n_iterations=1),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/tutorial_simple_model_predictors_exact",
        force_start=True,
    ),
)
logger.info(f"Built variables: {[v.impute_var for v in srmi_exact.variables]}")

# %%
logger.info("Run the exclude= version end to end")
srmi_exclude.run()
