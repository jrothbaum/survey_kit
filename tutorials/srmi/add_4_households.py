"""
Households and couples: predicting with the spouse's and other household
members' answers, joint accounts, and one SNAP answer per household.
"""

import narwhals as nw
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
    worked="ern_yn", earnings="ern_val", has_interest="int_yn", interest="int_val", snap="hfoodsp",
)  # fmt: skip
logger.info(df.select("household_id", "person_number", "spouse_number", "age", "earnings", "interest", "snap").head(8))

# %%
logger.info("Who lives together, and which of their answers help to predict each other's")
ids = ["household_id", "person_number"]
srmi = SRMI(
    df,
    index=ids,
    predictors=["age", "sex", "education", "region"],
    groups={
        "hh": SRMI.Group(
            index="household_id",
            sources=["earnings"],
            #   Answers for the household are imputed on this person's row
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
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)

# %%
srmi.add_two_part("earnings", yn_var="worked")
srmi.add_two_part("interest", yn_var="has_interest")
#   One answer per household
srmi.add("snap", unit="hh")
srmi.run()

# %%
logger.info("What predicts SNAP: couple_oth_earnings is the spouse's earnings, and")
logger.info("hh_oth_earnings is the total for everyone else in the household")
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
