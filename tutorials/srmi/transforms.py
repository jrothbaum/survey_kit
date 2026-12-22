import narwhals as nw
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import logger, config


# %%
# Earnings, hours and a health insurance flag, all with missing values
set_seed(20261221)
rng = RandomNumberGenerator()
n = 3_000

age = rng.integers(18, 65, size=n)
x = rng.normal(size=n)
hours = (38 + 6 * x + rng.normal(scale=6, size=n)).clip(5, 70).round()
earnings = (900 * hours * rng.lognormal(mean=0.2 * x, sigma=0.5, size=n)).round()
insured = 0.6 * x + 0.4 * (earnings > 40_000) + rng.normal(size=n) > 0

df = pl.DataFrame({"id": range(n), "age": age, "x": x, "hours": hours, "earnings": earnings, "insured": insured})
df = df.with_columns(
    pl.when(pl.Series(rng.random(n) < 0.2)).then(None).otherwise(pl.col(c)).alias(c)
    for c in ["hours", "earnings", "insured"]
)

# %%
logger.info("A derived predictor: log earnings, recomputed every time earnings is imputed")
log_earnings = (nw.col("earnings") + 1).log().alias("log_earnings")
df = df.with_columns(pl.col("earnings").add(1).log().alias("log_earnings"))

v_earnings = Variable(
    impute_var="earnings",
    model=["age", "x", "hours"],
    modeltype=Variable.ModelType.LightGBM,
    parameters=Parameters.LightGBM(),
    #   post: after each imputation of earnings (any expression or function)
    transforms=Variable.Transforms(post=log_earnings),
)

logger.info("hours is imputed before earnings, so in iteration 1 log_earnings is still missing")
logger.info("for the people whose earnings are missing. Imputed variables that haven't been")
logger.info("imputed yet are left out of iteration 1 automatically; a derived column isn't, so say so")
v_hours = Variable(
    impute_var="hours",
    model=["age", "x", "log_earnings"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(),
    predictors=Variable.Predictors(exclude_first_iteration=["log_earnings"]),
)

# %%
logger.info("pre: before each imputation of the variable - e.g. a custom function")


def flag_high_earners(df, threshold: float):
    return nw.from_native(df).with_columns((nw.col("earnings") > threshold).alias("high_earner")).to_native()


df = df.with_columns(high_earner=pl.col("earnings") > 40_000)
v_insured = Variable(
    impute_var="insured",
    model=["age", "x", "hours", "log_earnings", "high_earner"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
    transforms=Variable.Transforms(
        pre=Variable.PrePost.Function(flag_high_earners, parameters={"threshold": 40_000}),
        #   post_finalize: once, after the last iteration - drop the scratch columns
        post_finalize=Variable.PrePost.Function(
            lambda df: nw.from_native(df).drop("high_earner", "log_earnings").to_native()
        ),
    ),
    #   Keep a column out of this one model
    predictors=Variable.Predictors(exclude=["age"]),
)

srmi = SRMI(
    df=df,
    variables=[v_hours, v_earnings, v_insured],
    index="id",
    replication=SRMI.Replication(n_implicates=2, n_iterations=3),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(path_model=f"{config.path_temp_files}/tutorial_transforms", force_start=True),
)
srmi.run()

# %%
logger.info("Models after setup (age is out of insured's)")
for variable in srmi.variables:
    logger.info(f"  {variable.impute_var:>9}: {variable.model}")

completed = srmi.df_implicates[0].collect()
logger.info(f"Columns at the end (scratch columns dropped): {completed.columns}")
logger.info(completed.select(pl.col("hours", "earnings", "insured").mean()))

logger.info("For a derived column that must update between spouses' draws within a household,")
logger.info("see Transforms(post_between_draws=True) on the households page")
