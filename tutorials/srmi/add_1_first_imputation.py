"""
A first imputation of an income survey: insurance, earnings, hours, retirement
income, interest and SNAP, each added the way its question was asked.
"""

import narwhals as nw
import polars as pl

from survey_kit import logger
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.tutorials.data import synthetic_survey

c = pl.col

# %%
logger.info("The survey: one row per adult, null where they skipped the question (synthetic data)")
df = synthetic_survey(n_households=2_000).to_df(compress=False)
df = df.select(
    household_id="h_seq",
    person_number="a_lineno",
    spouse_number="a_spouse",
    weight="repwt_0",
    age="a_age",
    sex="a_sex",
    education="a_hga",
    region="gereg",
    insured="hi_yn",
    worked="ern_yn",
    earnings="ern_val",
    hours="hrswk",
    has_retirement="ret_yn",
    retirement="ret_val",
    has_interest="int_yn",
    interest="int_val",
    snap="hfoodsp",
)
imputed = [
    "insured", "worked", "earnings", "hours", "has_retirement", "retirement", "has_interest", "interest", "snap"
]
pl.Config.set_tbl_cols(-1)
logger.info(df.select("age", *imputed).head(10))
logger.info(df.select(c(imputed).null_count()))

# %%
logger.info("Describe the file: who is who, what predicts the answers, and who lives together")
srmi = SRMI(
    df,
    index=["household_id", "person_number"],
    weight="weight",
    predictors=["age", "sex", "education", "region"],
    groups={
        "hh": SRMI.Group(
            index="household_id",
            sources=["earnings"],
            representative=nw.col("person_number") == 1,
        ),
        "couple": SRMI.Group.pairs(
            unit="household_id",
            line="person_number",
            pointer="spouse_number",
            sources=["earnings", "interest"],
        ),
    },
    #   Look for joint accounts
    shared="couple",
    #   Small, for a test: start with 5 and 10 for real results
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)

# %%
logger.info("Add each variable the way its question was asked")
#   Everyone was asked
srmi.add("insured")
#   Did you work? How much did you earn? Drawn from an estimated distribution for each person
srmi.add_two_part(
    "earnings",
    yn_var="worked",
    parameters=Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9]),
)
#   Only some people were asked
srmi.add("hours", universe="worked")
srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62)
#   Couples may have joint accounts
srmi.add_two_part("interest", yn_var="has_interest")
#   One answer per household
srmi.add("snap", unit="hh")

# %%
logger.info("Run it")
srmi.run()

# %%
logger.info("Check the results. Nothing is missing:")
first = srmi.df_implicates[0].lazy().collect()
logger.info(first.select(c(imputed).null_count()))

logger.info("The answers agree (all should be 0):")
logger.info(
    first.select(
        earnings_but_no_work=(~c("worked") & (c("earnings") != 0)).sum(),
        hours_but_no_work=(~c("worked") & (c("hours") != 0)).sum(),
        retirement_under_62=(c("has_retirement") & (c("age") < 62)).sum(),
        households_that_disagree_on_snap=(c("snap").n_unique().over("household_id") > 1).sum(),
    )
)

logger.info("The same people in each completed file: reported values match, imputed values can differ")
for completed in srmi.df_implicates:
    logger.info(completed.lazy().collect().select("age", *imputed).head(10))
