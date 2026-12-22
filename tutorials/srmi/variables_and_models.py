import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.utilities.dataframe import summary
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import logger, config


# %%
# Some data: four variables with missing values
set_seed(20261221)
rng = RandomNumberGenerator()
n = 3_000

age = rng.integers(18, 80, size=n)
x = rng.normal(size=n)
region = rng.integers(1, 5, size=n)
employed = x + rng.normal(size=n) > -0.3
hours = (40 + 5 * x + rng.normal(scale=6, size=n)).clip(1, 80).round()
earnings = (2_000 * hours * (1 + 0.1 * x) * rng.lognormal(sigma=0.4, size=n)).round()
education = (rng.integers(1, 5, size=n) + (x > 0.5)).clip(1, 4)

df = pl.DataFrame(
    {
        "id": range(n),
        "age": age,
        "x": x,
        "region": region,
        "employed": employed,
        "hours": hours,
        "earnings": earnings,
        "education": education,
    }
).with_columns(
    #   Hours and earnings exist only for the employed
    hours=pl.when("employed").then("hours").otherwise(0.0),
    earnings=pl.when("employed").then("earnings").otherwise(0.0),
)


def punch_holes(df: pl.DataFrame, column: str, share: float) -> pl.DataFrame:
    missing = pl.Series(rng.random(df.height) < share)
    return df.with_columns(pl.when(missing).then(None).otherwise(pl.col(column)).alias(column))


for column in ["employed", "hours", "earnings", "education"]:
    df = punch_holes(df, column, 0.2)

#   A missing "employed" means hours and earnings are unknown too
df = df.with_columns(
    pl.when(pl.col("employed").is_null()).then(None).otherwise(pl.col(c)).alias(c)
    for c in ["hours", "earnings"]
)
_ = summary(df)

# %%
logger.info("One Variable per column to impute: its model, and how to draw values")
logger.info("Each variable can use a different method - all in one SRMI run")

predictors = ["age", "x", "region"]

v_employed = Variable(
    impute_var="employed",
    model=predictors,
    modeltype=Variable.ModelType.Regression,
    #   Logit, then a predicted-mean-matching draw from similar donors
    parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
)

v_hours = Variable(
    impute_var="hours",
    model=predictors + ["education"],
    #   Only the employed: imputed where employed, 0 where not (see the
    #       universes tutorial)
    parent="employed",
    modeltype=Variable.ModelType.pmm,
    parameters=Parameters.pmm(knearest=10),
)

v_earnings = Variable(
    impute_var="earnings",
    #   An R-style formula works too
    model="~age + x + C(region) + hours + education",
    parent="employed",
    modeltype=Variable.ModelType.LightGBM,
    parameters=Parameters.LightGBM(error=Parameters.ErrorDraw.pmm),
)

v_education = Variable(
    impute_var="education",
    modeltype=Variable.ModelType.HotDeck,
    #   Donors match on these cells; with sequential_drop (the default) a
    #       recipient with no donor in its cell tries coarser cells
    parameters=Parameters.HotDeck(model_list=["region", "employed"]),
)

# %%
logger.info("SRMI runs them in order, iterating so each sees the others' imputes")
srmi = SRMI(
    df=df,
    variables=[v_employed, v_hours, v_earnings, v_education],
    index="id",
    replication=SRMI.Replication(n_implicates=2, n_iterations=3),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/tutorial_variables_and_models",
        force_start=True,
    ),
)
srmi.run()

# %%
logger.info("srmi.df_implicates: one completed dataframe per implicate")
completed = srmi.df_implicates[0].collect()
_ = summary(completed)

logger.info("Anything that needed attention during the run")
logger.info(srmi.warnings())

# %%
logger.info("Other model families plug in the same way:")
logger.info("  Variable.ModelType.RandomForest / XGBoost / CatBoost with Parameters.RandomForest() etc.")
logger.info("  Variable.ModelType.SklearnModel with any scikit-learn-style estimator")
logger.info("  Variable.ModelType.Multinomial / OrderedCategorical for categories")
