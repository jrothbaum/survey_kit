"""
Households and couples: use other people's answers, keep joint accounts the
same, and impute one answer for the whole household.
"""

import narwhals as nw
import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.tutorials.data import synthetic_survey

c = pl.col

# %%
# The same survey, now with who lives together:
#   h_seq       the household
#   a_lineno    each person's line number in it (1 is the householder)
#   a_spouse    the spouse's line number (0 if none)
df = synthetic_survey(n_households=3_000).to_df(compress=False)
df = df.select(
    "h_seq", "a_lineno", "a_spouse", "a_age", "a_sex", "a_hga", "gereg",
    "ern_yn", "ern_val", "int_yn", "int_val", "hfoodsp",
)  # fmt: skip
logger.info(df.head(10))

# %%
logger.info("Step 1 - say who goes together, and whose answers matter to the others")
groups = {
    #   Everyone in the household. The householder answers for all of them
    "hh": SRMI.Group(index="h_seq", sources=["ern_val"], representative=nw.col("a_lineno") == 1),
    #   Spouses: a_spouse is the a_lineno of the person each one is married to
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
    #   Spouses often report the same amount, from a joint account
    shared="couple",
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)

# %%
logger.info("Step 2 - the questions. Only the household one says anything new: unit='hh'")
srmi.add_two_part("ern_val", yn_var="ern_yn")
srmi.add_two_part("int_val", yn_var="int_yn")
srmi.add("hfoodsp", unit="hh")
srmi.run()

# %%
logger.info("What predicts SNAP now includes other people's answers. couple_oth_ern_val is the")
logger.info("spouse's earnings, and hh_oth_ern_val is everyone else's in the household")
snap = next(variable for variable in srmi.variables if variable.impute_var == "hfoodsp")
logger.info(snap.model)

# %%
first = srmi.df_implicates[0].lazy().collect()
logger.info("Everyone in a household has the same SNAP answer. Households that don't:")
logger.info(first.group_by("h_seq").agg(c("hfoodsp").n_unique()).filter(c("hfoodsp") > 1).height)

logger.info("Of couples who both have interest, the share with the same amount: where both")
logger.info("reported it, and where at least one was imputed")
reported = df.select("h_seq", "a_lineno", reported=c("int_val").is_not_null())
couples = (
    first.join(reported, on=["h_seq", "a_lineno"])
    .filter((c("a_spouse") > 0) & c("int_yn"))
    .group_by("h_seq")
    .agg(people=pl.len(), same=c("int_val").n_unique() == 1, both_reported=c("reported").all())
    .filter(c("people") == 2)
)
logger.info(couples.group_by("both_reported").agg(couples=pl.len(), same=c("same").mean()))
