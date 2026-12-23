"""
Who was asked, and which answers are missing: questions for some people only,
and files that use codes and have already filled in the missing answers.
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.tutorials.data import synthetic_survey

c = pl.col

# %%
# Make the example look like a public file (yours already does, so skip this):
#   - yes/no answers are codes: 1 = yes, 2 = no
#   - missing answers were filled in, with a flag that says so: I_... = 1
survey = synthetic_survey(n_households=2_000).to_df(compress=False).sample(fraction=1, shuffle=True, seed=1)
df = survey.select(
    "h_seq", "a_lineno", "a_age", "a_sex", "a_hga", "gereg",
    ERN_YN=pl.when("ern_yn").then(1).when(~c("ern_yn")).then(2),
    ERN_VAL="ern_val",
    RET_YN=pl.when("ret_yn").then(1).when(~c("ret_yn")).then(2),
    RET_VAL="ret_val",
    I_ERNYN=c("ern_yn").is_null().cast(pl.Int8),
    I_ERNVAL=c("ern_val").is_null().cast(pl.Int8),
    I_RET=c("ret_yn").is_null().cast(pl.Int8),
).with_columns(c("ERN_YN", "ERN_VAL", "RET_YN", "RET_VAL").fill_null(strategy="forward").fill_null(strategy="backward"))  # fmt: skip

logger.info("Nothing looks missing, but the flags say which answers aren't real:")
logger.info(df.head(10))

# %%
srmi = SRMI(
    df,
    index=["h_seq", "a_lineno"],
    predictors=["a_age", "a_sex", "a_hga", "gereg"],
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)

logger.info("Step 1 - codes and flags. value= and yn= say how to read the answers,")
logger.info("missing= and yn_missing= say which ones to impute")
srmi.add_two_part(
    "earnings", yn_var="worked",
    yn=c("ERN_YN") == 1, yn_missing=c("I_ERNYN") == 1,
    value=c("ERN_VAL"), missing=c("I_ERNVAL") == 1,
)  # fmt: skip

logger.info("Step 2 - a question for some people only. Everyone else gets no and 0")
srmi.add_two_part(
    "retirement", yn_var="has_retirement",
    yn=c("RET_YN") == 1, yn_missing=c("I_RET") == 1,
    value=c("RET_VAL"), missing=c("I_RET") == 1,
    universe=c("a_age") >= 62,
)  # fmt: skip

# %%
logger.info("Each add() makes its columns right away, so check them before running.")
logger.info("The flagged answers are missing now, and nobody under 62 has retirement income")
new = ["worked", "earnings", "has_retirement", "retirement"]
logger.info(srmi.df.select("ERN_YN", "I_ERNYN", "worked", "ERN_VAL", "I_ERNVAL", "earnings").head(10))
logger.info(srmi.df.select("a_age", "RET_YN", "I_RET", "has_retirement", "retirement").head(10))
logger.info("How many are missing now:")
logger.info(srmi.df.select(c(new).null_count()))

# %%
#   The original columns aren't needed any more
srmi.df = srmi.df.drop("ERN_YN", "ERN_VAL", "RET_YN", "RET_VAL", "I_ERNYN", "I_ERNVAL", "I_RET")
srmi.run()

first = srmi.df_implicates[0].lazy().collect()
logger.info(first.select(c(new).null_count()))
logger.info("Average retirement income, under 62 and over:")
logger.info(first.group_by(age_62_or_over=c("a_age") >= 62).agg(c("retirement").mean()))
