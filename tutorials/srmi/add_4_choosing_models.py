"""
Choosing models: change how one question is imputed and leave the others alone.
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.tutorials.data import synthetic_survey

c = pl.col

# %%
df = synthetic_survey(n_households=2_000).to_df(compress=False)
df = df.select("h_seq", "a_lineno", "a_age", "a_sex", "a_hga", "gereg", "ern_yn", "ern_val", "hrswk", "hi_yn")

srmi = SRMI(
    df,
    index=["h_seq", "a_lineno"],
    predictors=["a_age", "a_sex", "a_hga", "gereg"],
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)

# %%
logger.info("By default, every question uses LightGBM, with settings that suit the size of")
logger.info("the data. To change one, add the settings to its line")

logger.info("Earnings: model the whole distribution (the 10th percentile, the median, ...),")
logger.info("not just the average. Good for amounts that a few people have a lot of")
srmi.add_two_part(
    "ern_val", yn_var="ern_yn",
    parameters=Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9]),
)  # fmt: skip

logger.info("Hours: choose what predicts it, instead of using everything")
srmi.add("hrswk", parent="ern_yn", model=["a_age", "a_sex", "ern_val"])

logger.info("Health insurance: an ordinary logit")
srmi.add(
    "hi_yn",
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
)

# %%
logger.info("srmi.variables is the list of models. You can look at or change any of them")
for variable in srmi.variables:
    logger.info(f"{variable.impute_var}: {variable.modeltype}")

# %%
srmi.run()
logger.info("Anything that needs attention:")
logger.info(srmi.warnings())
logger.info("What each question was predicted from:")
for variable in srmi.variables:
    logger.info(f"{variable.impute_var}: {variable.model}")
