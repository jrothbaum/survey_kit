"""
Households and couples: using the spouse's and other household members' values
as predictors, keeping joint accounts the same, and imputing SNAP once per
household.
"""

import narwhals as nw
import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.tutorials.data import synthetic_survey

c = pl.col

# %%
# The household roster:
#   h_seq       household
#   a_lineno    line number (1 is the householder)
#   a_spouse    spouse's line number (0 if none)
df = synthetic_survey(n_households=3_000).to_df(compress=False)
df = df.select(
    "h_seq", "a_lineno", "a_spouse", "a_age", "a_sex", "a_hga", "gereg",
    "ern_yn", "ern_val", "int_yn", "int_val", "hfoodsp",
)  # fmt: skip
logger.info(df.head(10))

# %%
logger.info("Step 1 - the groups, and the variables (sources=) that are correlated within them")
groups = {
    #   The household. Household-level variables are imputed on the householder's record
    "hh": SRMI.Group(index="h_seq", sources=["ern_val"], representative=nw.col("a_lineno") == 1),
    #   Spouses, matched by a_spouse = the other person's a_lineno
    "couple": SRMI.Group.pairs(
        unit="h_seq", line="a_lineno", pointer="a_spouse",
        sources=["ern_yn", "ern_val", "int_yn", "int_val"],
    ),
}  # fmt: skip

srmi = SRMI(
    df,
    index=["h_seq", "a_lineno"],
    predictors=["a_age", "a_sex", "a_hga", "gereg"],
    groups=groups,
    #   Check for joint accounts: amounts spouses report identically
    shared="couple",
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)

# %%
logger.info("Step 2 - the variables. unit='hh' makes SNAP a household-level variable")
srmi.add_two_part("ern_val", yn_var="ern_yn")
srmi.add_two_part("int_val", yn_var="int_yn")
srmi.add("hfoodsp", unit="hh")
srmi.run()

# %%
logger.info("The SNAP model's predictors: couple_oth_ern_val is the spouse's earnings, and")
logger.info("hh_oth_ern_val is the sum over the other household members")
snap = next(variable for variable in srmi.variables if variable.impute_var == "hfoodsp")
logger.info(snap.model)

# %%
first = srmi.df_implicates[0].lazy().collect()
logger.info("Households whose members differ on SNAP (should be 0):")
logger.info(first.group_by("h_seq").agg(c("hfoodsp").n_unique()).filter(c("hfoodsp") > 1).height)

logger.info("Couples who both have interest: the share with identical amounts, where both")
logger.info("amounts were reported and where at least one was imputed")
reported = df.select("h_seq", "a_lineno", reported=c("int_val").is_not_null())
couples = (
    first.join(reported, on=["h_seq", "a_lineno"])
    .filter((c("a_spouse") > 0) & c("int_yn"))
    .group_by("h_seq")
    .agg(people=pl.len(), same=c("int_val").n_unique() == 1, both_reported=c("reported").all())
    .filter(c("people") == 2)
)
logger.info(couples.group_by("both_reported").agg(couples=pl.len(), same=c("same").mean()))
