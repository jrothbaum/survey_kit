import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit import logger, config
from survey_kit.utilities.random import RandomData


# %%
# A categorical PREDICTOR (industry, not itself imputed) and a grouping
#   variable (state) whose effect we want without a plain dummy for it
industry_effect = {"retail": -2_000, "healthcare": 3_000, "manufacturing": 0, "tech": 6_000}
state_effect = {"ca": 4_000, "tx": -1_000, "ny": 2_000, "fl": -2_000}
df = (
    RandomData(n_rows=4_000, seed=20260913)
    .index("person_id")
    .normal("x1")
    .choice("industry", list(industry_effect))
    .choice("state", list(state_effect))
    .normal(
        "income",
        mean=40_000
        + 8_000 * pl.col("x1")
        + pl.col("industry").replace_strict(industry_effect)
        + pl.col("state").replace_strict(state_effect),
        sd=4_000,
    )
    .missing("income", 0.2)
    .to_df(compress=False)
)


# %%
logger.info(
    "'industry' is a string predictor for income, not something being imputed - "
    "declare it via categorical_predictors so the model treats it as a real "
    "category, not a scrambled numeric column"
)
logger.info(
    "'state' is a grouping variable - group_levels lets the model borrow strength "
    "across observations that share a state, without adding 'state' as an ordinary "
    "dummy-coded predictor"
)

srmi = SRMI.simple_model(
    df=df,
    index="person_id",
    categorical_predictors=["industry"],
    group_levels="state",
    replication=SRMI.Replication(n_implicates=2, n_iterations=1),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/tutorial_simple_model_categorical_group",
        force_start=True,
    ),
)

v_income = srmi.variables[0]
logger.info(f"income predictors: {v_income.model}")
logger.info(f"income categorical_feature: {v_income.parameters.get('categorical_feature')}")
logger.info(f"income group_levels: {v_income.parameters.get('group_levels')}")

# %%
logger.info("Run it")
srmi.run()
