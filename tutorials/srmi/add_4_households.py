"""
Households and couples: predicting with the spouse's and other household
members' answers, joint accounts, and one SNAP answer per household.
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.tutorials.data import synthetic_survey

c = pl.col
pl.Config.set_tbl_cols(-1)

# %%
logger.info("One row per adult. spouse_number is the spouse's person_number, or 0 for none")
df = synthetic_survey(n_households=3_000).to_df(compress=False)
df = df.select(
    household_id="h_seq", person_number="a_lineno", spouse_number="a_spouse",
    age="a_age", sex="a_sex", education="a_hga", region="gereg",
    worked="ern_yn", earnings="ern_val", hours="hrswk", has_interest="int_yn", interest="int_val", snap="hfoodsp",
)  # fmt: skip
logger.info(df.select("household_id", "person_number", "spouse_number", "age", "earnings", "interest", "snap").head(8))

# %%
logger.info("Who lives together. Their answers help to predict each other's")
Summary = SRMI.Household.Summary
people = SRMI.Household(
    unit="household_id",
    line="person_number",
    partner="spouse_number",
    #   Answers for the household are imputed on this person's row
    head=c("person_number") == 1,
    #   Others' answers to the same question are used without asking. These are for every question
    partner_in_every_model=["age", "education", "earnings"],
    household_in_every_model=["earnings"],
    #   About the whole household: a value for each person, and how to combine them
    summaries={
        "over_65": Summary(c("age") >= 65, "count", uses=["age"], in_every_model=True),
        "full_time": Summary(c("hours") >= 35, "count", uses=["hours"]),
    },
)

ids = ["household_id", "person_number"]
srmi = SRMI(
    df,
    index=ids,
    predictors=["age", "sex", "education", "region"],
    household=people,
    #   Look for joint accounts
    shared="couple",
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)

# %%
srmi.add_two_part("earnings", yn_var="worked", partner_variables=["hours"])
srmi.add("hours", universe="worked")
srmi.add_two_part("interest", yn_var="has_interest")
#   One answer per household
srmi.add("snap", unit="hh", household_variables=["full_time"])
srmi.run()

# %%
logger.info("What predicts SNAP: sp_earnings is the spouse's earnings, unit_earnings is the total for everyone")
logger.info("else in the household, and unit_full_time is how many people in it work full time")
snap = next(variable for variable in srmi.variables if variable.impute_var == "snap")
logger.info(snap.model)

# %%
first = srmi.df_implicates[0].lazy().collect()
logger.info("Households whose members have different SNAP answers (should be 0):")
logger.info(first.group_by("household_id").agg(c("snap").n_unique()).filter(c("snap") > 1).height)

logger.info("Couples who both have interest: the share with the same amount, when both reported")
logger.info("it and when at least one was imputed. The shares should be similar")
reported = df.select(*ids, reported=c("interest").is_not_null())
couples = (
    first.join(reported, on=ids)
    .filter((c("spouse_number") > 0) & c("has_interest"))
    .group_by("household_id")
    .agg(people=pl.len(), same=c("interest").n_unique() == 1, both_reported=c("reported").all())
    .filter(c("people") == 2)
)
logger.info(couples.group_by("both_reported").agg(couples=pl.len(), share_same=c("same").mean()))
