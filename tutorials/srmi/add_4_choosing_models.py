"""
Choosing models: a method for each kind of variable, in one run.
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.tutorials.data import synthetic_survey

c = pl.col
pl.Config.set_tbl_cols(-1)

# %%
df = synthetic_survey(n_households=2_000).to_df(compress=False)
df = df.select(
    household_id="h_seq", person_number="a_lineno",
    age="a_age", sex="a_sex", education="a_hga", region="gereg",
    worked="ern_yn", earnings="ern_val", hours="hrswk", insured="hi_yn",
    #   A category, stored as text. Missing for one person in ten
    marital=pl.when(pl.int_range(pl.len()) % 10 == 0).then(None)
    .when(c("a_spouse") > 0).then(pl.lit("married"))
    .when(c("a_age") >= 70).then(pl.lit("widowed"))
    .otherwise(pl.lit("never married")),
)  # fmt: skip

srmi = SRMI(
    df,
    index=["household_id", "person_number"],
    predictors=["age", "sex", "education", "region"],
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)

# %%
logger.info("Marital status: a category, so predict the chance of each answer")
srmi.add(
    "marital",
    no_value="",
    modeltype=Variable.ModelType.Multinomial,
    parameters=Parameters.Multinomial(),
)

logger.info("Earnings: estimate a distribution for each person to draw from, not only the average")
srmi.add_two_part(
    "earnings",
    yn_var="worked",
    parameters=Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9]),
)

logger.info("Hours: the default method, with a shorter list of predictors")
srmi.add("hours", universe="worked", model=["age", "sex", "earnings"])

logger.info("Insurance: a logit")
srmi.add(
    "insured",
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
    predictors=Variable.Predictors(exclude=["marital"]),
)

# %%
srmi.run()

# %%
logger.info("What each variable was imputed with")
for variable in srmi.variables:
    logger.info(f"{variable.impute_var}: {variable.modeltype.name}, from {variable.model}")

imputed = ["marital", "worked", "earnings", "hours", "insured"]
first = srmi.df_implicates[0].lazy().collect()
logger.info("Nothing is missing:")
logger.info(first.select(c(imputed).null_count()))
logger.info("Marital status, reported and imputed:")
logger.info(
    first.with_columns(imputed=df["marital"].is_null())
    .group_by("imputed", "marital").len()
    .with_columns(share=(c("len") / c("len").sum().over("imputed")).round(3))
    .sort("imputed", "marital")
)  # fmt: skip
