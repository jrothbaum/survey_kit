"""
Choosing models: a different method for each variable, in one run.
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
logger.info("Earnings: LightGBM quantile regressions, so donors match on the predicted")
logger.info("distribution and not only the mean. For skewed amounts")
srmi.add_two_part(
    "ern_val", yn_var="ern_yn",
    parameters=Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9]),
)  # fmt: skip

logger.info("Hours: LightGBM, with a different prediction model (model=)")
srmi.add("hrswk", universe="ern_yn", model=["a_age", "a_sex", "ern_val"])

logger.info("Health insurance: a logit, with predictive mean matching")
srmi.add(
    "hi_yn",
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
)

# %%
logger.info("srmi.variables is the list of models, which can be changed until run()")
for variable in srmi.variables:
    logger.info(f"{variable.impute_var}: {variable.modeltype}")

# %%
srmi.run()
logger.info("Warnings from the run:")
logger.info(srmi.warnings())
logger.info("Each variable's predictors. Variables are left out of the model for a yes/no that")
logger.info("decides their universe, and it's left out of theirs:")
for variable in srmi.variables:
    logger.info(f"{variable.impute_var}: {variable.model}")
