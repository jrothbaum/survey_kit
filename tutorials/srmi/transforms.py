import narwhals as nw
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.tutorials.data import synthetic_survey
from survey_kit import logger, config


# %%
# The earnings block and health insurance, with derived predictors that
#   have to stay current as the variables they come from are imputed
df = synthetic_survey().to_df(compress=False).select(
    "h_seq", "a_lineno", "a_age", "a_sex", "a_hga", "gereg", "ern_yn", "hrswk", "ern_val", "hi_yn"
)
demographics = ["a_age", "a_sex", "a_hga", "gereg"]
v_worked = Variable(
    impute_var="ern_yn",
    model=demographics,
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
)

# %%
logger.info("A derived predictor: log earnings, recomputed every time earnings is imputed")
log_earnings = (nw.col("ern_val") + 1).log().alias("log_ern_val")
df = df.with_columns(pl.col("ern_val").add(1).log().alias("log_ern_val"))

v_earnings = Variable(
    impute_var="ern_val",
    model=demographics + ["hrswk"],
    parent="ern_yn",
    modeltype=Variable.ModelType.LightGBM,
    parameters=Parameters.LightGBM(),
    #   post: after each imputation of earnings (any expression or function)
    transforms=Variable.Transforms(post=log_earnings),
)

logger.info("hours is imputed before earnings, so in iteration 1 log_ern_val is still missing")
logger.info("for the people whose earnings are missing. Imputed variables that haven't been")
logger.info("imputed yet are left out of iteration 1 automatically; a derived column isn't, so say so")
v_hours = Variable(
    impute_var="hrswk",
    model=demographics + ["log_ern_val"],
    parent="ern_yn",
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(),
    predictors=Variable.Predictors(exclude_first_iteration=["log_ern_val"]),
)

# %%
logger.info("pre: before each imputation of the variable - e.g. a custom function")


def flag_high_earners(df, threshold: float):
    return nw.from_native(df).with_columns((nw.col("ern_val") > threshold).alias("high_earner")).to_native()


df = df.with_columns(high_earner=pl.col("ern_val") > 40_000)
v_insured = Variable(
    impute_var="hi_yn",
    model=demographics + ["hrswk", "log_ern_val", "high_earner"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
    transforms=Variable.Transforms(
        pre=Variable.PrePost.Function(flag_high_earners, parameters={"threshold": 40_000}),
        #   post_finalize: once, after the last iteration - drop the scratch columns
        post_finalize=Variable.PrePost.Function(
            lambda df: nw.from_native(df).drop("high_earner", "log_ern_val").to_native()
        ),
    ),
    #   Keep a column out of this one model
    predictors=Variable.Predictors(exclude=["a_age"]),
)

srmi = SRMI(
    df=df,
    variables=[v_worked, v_hours, v_earnings, v_insured],
    index=["h_seq", "a_lineno"],
    replication=SRMI.Replication(n_implicates=2, n_iterations=3),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(path_model=f"{config.path_temp_files}/tutorial_transforms", force_start=True),
)
srmi.run()

# %%
logger.info("Models after setup (a_age is out of hi_yn's)")
for variable in srmi.variables:
    logger.info(f"  {variable.impute_var:>7}: {variable.model}")

completed = srmi.df_implicates[0].collect()
logger.info(f"Columns at the end (scratch columns dropped): {completed.columns}")
logger.info(completed.select(pl.col("ern_yn", "hrswk", "ern_val", "hi_yn").mean()))

logger.info("For a derived column that must update between spouses' draws within a household,")
logger.info("see Transforms(post_between_draws=True) on the households page")
