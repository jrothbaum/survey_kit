import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.utilities.dataframe import summary
from survey_kit.utilities.random import RandomData
from survey_kit import logger, config


# %%
# Some data: four variables with missing values. Hours and earnings exist
#   only for the employed, and are unknown when "employed" is missing
df = (
    RandomData(n_rows=3_000, seed=20261221)
    .index("id")
    .integer("age", 18, 79)
    .normal("x")
    .integer("region", 1, 4)
    .integer("education", 1, 4)
    .normal("u", mean=pl.col("x"))
    .normal("hours", mean=40 + 5 * pl.col("x"), sd=6)
    .np_distribution("pay", "lognormal", sigma=0.4)
    .with_columns(
        employed=pl.col("u") > -0.3,
        hours=pl.when(pl.col("u") > -0.3).then(pl.col("hours").clip(1, 80).round()).otherwise(0.0),
        earnings=(2_000 * pl.col("hours") * (1 + 0.1 * pl.col("x")) * pl.col("pay")).round(),
        education=(pl.col("education") + (pl.col("x") > 0.5).cast(pl.Int64)).clip(1, 4),
    )
    .drop("u", "pay")
    .missing(["employed", "education"], 0.2)
    .missing(["hours", "earnings"], 0.2, follow="employed")
    .to_df(compress=False)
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
