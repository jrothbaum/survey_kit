"""
Universes and allocation flags: imputing again what a public-use file has
already allocated, and variables with a restricted universe.
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.tutorials.data import synthetic_survey

c = pl.col

# %%
# Make the synthetic data look like a public-use file: 1/2 codes for yes/no,
#   and item nonresponse allocated, with a flag (I_...) for each allocated value
survey = synthetic_survey(n_households=2_000).to_df(compress=False).sample(fraction=1, shuffle=True, seed=1)
puf = survey.select(
    "h_seq", "a_lineno", "a_age", "a_sex", "a_hga", "gereg",
    ERN_YN=pl.when("ern_yn").then(1).when(~c("ern_yn")).then(2),
    ERN_VAL="ern_val",
    RET_YN=pl.when("ret_yn").then(1).when(~c("ret_yn")).then(2),
    RET_VAL="ret_val",
    I_ERNYN=c("ern_yn").is_null().cast(pl.Int8),
    I_ERNVAL=c("ern_val").is_null().cast(pl.Int8),
    I_RET=c("ret_yn").is_null().cast(pl.Int8),
).with_columns(c("ERN_YN", "ERN_VAL", "RET_YN", "RET_VAL").fill_null(strategy="forward").fill_null(strategy="backward"))  # fmt: skip
logger.info(puf.head(10))

# %%
logger.info("Step 1 - recodes")
df = puf.with_columns(
    worked=c("ERN_YN") == 1,
    earnings=c("ERN_VAL"),
    has_retirement=c("RET_YN") == 1,
    retirement=c("RET_VAL"),
)

srmi = SRMI(
    df,
    index=["h_seq", "a_lineno"],
    predictors=["a_age", "a_sex", "a_hga", "gereg"],
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)

# %%
logger.info("Step 2 - the variables. missing= and yn_missing= clear the allocated values, and")
logger.info("universe= limits retirement income to people 62 and over")
srmi.add_two_part("earnings", yn_var="worked", missing=c("I_ERNVAL") == 1, yn_missing=c("I_ERNYN") == 1)
srmi.add_two_part(
    "retirement", yn_var="has_retirement",
    missing=c("I_RET") == 1, yn_missing=c("I_RET") == 1,
    universe=c("a_age") >= 62,
)  # fmt: skip

# %%
logger.info("Step 3 - check srmi.df before running: allocated values are now missing, and people")
logger.info("under 62 are out of universe for retirement income")
new = ["worked", "earnings", "has_retirement", "retirement"]
logger.info(srmi.df.select("ERN_YN", "I_ERNYN", "worked", "ERN_VAL", "I_ERNVAL", "earnings").head(10))
logger.info(srmi.df.select("a_age", "RET_YN", "I_RET", "has_retirement", "retirement").head(10))
logger.info("Values to impute:")
logger.info(srmi.df.select(c(new).null_count()))

# %%
srmi.run()

first = srmi.df_implicates[0].lazy().collect()
logger.info("Missing after imputation:")
logger.info(first.select(c(new).null_count()))
logger.info("Mean retirement income, in and out of universe:")
logger.info(first.group_by(in_universe=c("a_age") >= 62).agg(c("retirement").mean()))
