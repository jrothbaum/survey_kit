"""
A chained imputation of earnings, hours and health insurance with srmi.add():
receipt and amount, a variable with a skip pattern, and one with no universe.
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.tutorials.data import synthetic_survey

c = pl.col

# %%
# Synthetic data shaped like the CPS ASEC, one record per adult. Item
#   nonresponse is null
#
#   h_seq, a_lineno               household and line number
#   a_age, a_sex, a_hga, gereg    age, sex, education, region
#   ern_yn, ern_val               worked last year, and earnings
#   hrswk                         usual weekly hours (universe: ern_yn)
#   hi_yn                         health insurance coverage
df = synthetic_survey(n_households=2_000).to_df(compress=False)
df = df.select("h_seq", "a_lineno", "a_age", "a_sex", "a_hga", "gereg", "ern_yn", "ern_val", "hrswk", "hi_yn")
logger.info(df.head(10))
logger.info("Item nonresponse:")
logger.info(df.null_count())

# %%
logger.info("Step 1 - the file, its predictors, and the number of implicates and iterations")
srmi = SRMI(
    df,
    index=["h_seq", "a_lineno"],
    predictors=["a_age", "a_sex", "a_hga", "gereg"],
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)

# %%
logger.info("Step 2 - the variables, in imputation order")
#   Receipt, then the amount among recipients
srmi.add_two_part("ern_val", yn_var="ern_yn")
#   In universe if they worked, reported or imputed
srmi.add("hrswk", universe="ern_yn")
#   Everyone is in universe
srmi.add("hi_yn")

# %%
logger.info("Step 3 - run it")
srmi.run()

# %%
logger.info("srmi.df_implicates has one completed file per implicate. The first records in")
logger.info("each: reported values are the same, and imputed values vary between implicates")
for completed in srmi.df_implicates:
    logger.info(completed.lazy().collect().head(10))

# %%
logger.info("No missing values, and no earnings or hours for people out of universe")
first = srmi.df_implicates[0].lazy().collect()
logger.info(first.null_count())
logger.info(first.filter(~c("ern_yn")).select(c("ern_val", "hrswk").max()))
