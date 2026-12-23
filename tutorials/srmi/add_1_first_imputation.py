"""
Your first imputation: a yes/no, an amount and a follow-up question, each with
one line.
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.tutorials.data import synthetic_survey

c = pl.col

# %%
# A made-up survey: one row per adult. A missing answer is null (blank)
#
#   h_seq, a_lineno               which person this is
#   a_age, a_sex, a_hga, gereg    age, sex, education, region: never missing
#   ern_yn, ern_val               worked last year? how much did they earn?
#   hrswk                         weekly hours (asked only of people who worked)
#   hi_yn                         health insurance?
df = synthetic_survey(n_households=2_000).to_df(compress=False)
df = df.select("h_seq", "a_lineno", "a_age", "a_sex", "a_hga", "gereg", "ern_yn", "ern_val", "hrswk", "hi_yn")
logger.info(df.head(10))
logger.info("How many answers are missing:")
logger.info(df.null_count())

# %%
logger.info("Step 1 - the data, and what predicts the answers")
srmi = SRMI(
    df,
    index=["h_seq", "a_lineno"],
    predictors=["a_age", "a_sex", "a_hga", "gereg"],
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)

# %%
logger.info("Step 2 - the questions")
#   Did you work? How much did you earn?
srmi.add_two_part("ern_val", yn_var="ern_yn")
#   Asked only of people who worked
srmi.add("hrswk", parent="ern_yn")
#   Asked of everyone
srmi.add("hi_yn")

# %%
logger.info("Step 3 - run it")
srmi.run()

# %%
logger.info("The result is a list with one completed copy of the data per implicate.")
logger.info("The people from the top of the page, in the first and second copies. Reported")
logger.info("answers are the same in both; imputed ones differ, because we aren't sure of them")
for completed in srmi.df_implicates:
    logger.info(completed.lazy().collect().head(10))

# %%
logger.info("Nothing is missing, and nobody who didn't work has earnings or hours")
first = srmi.df_implicates[0].lazy().collect()
logger.info(first.null_count())
logger.info(first.filter(~c("ern_yn")).select(c("ern_val", "hrswk").max()))
