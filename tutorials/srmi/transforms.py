"""
Your own steps in the imputation: a predictor calculated from imputed values,
an edit rule, and a total at the end.
"""

import narwhals as nw
import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.tutorials.data import synthetic_survey

c = pl.col
pl.Config.set_tbl_cols(-1)

# %%
df = synthetic_survey(n_households=2_000).to_df(compress=False)
df = df.select(
    household_id="h_seq", person_number="a_lineno",
    age="a_age", sex="a_sex", education="a_hga", region="gereg",
    worked="ern_yn", earnings="ern_val", has_retirement="ret_yn", retirement="ret_val",
    insured="hi_yn", snap="hfoodsp",
    #   Who skipped the insurance question, for the edit rule below
    insured_missing=c("hi_yn").is_null(),
)  # fmt: skip

# %%
#   Mean earnings of the adults in the household. It's missing for now if anyone's are
earnings_per_adult = (
    pl.when(c("earnings").is_null().any().over("household_id").not_())
    .then(c("earnings").mean().over("household_id"))
    .alias("earnings_per_adult")
)
df = df.with_columns(earnings_per_adult)

srmi = SRMI(
    df,
    index=["household_id", "person_number"],
    predictors=["age", "sex", "education", "region"],
    groups={"hh": SRMI.Group(index="household_id", representative=nw.col("person_number") == 1)},
    n_implicates=2,
    n_iterations=3,
    seed=1234,
)
srmi.add_two_part("earnings", yn_var="worked")
srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62)

# %%
logger.info("An edit rule: anyone 65 or over who skipped the insurance question has Medicare")
srmi.add(
    "insured",
    transforms=Variable.Transforms(
        post=pl.when(c("insured_missing") & (c("age") >= 65)).then(True).otherwise("insured").alias("insured"),
    ),
)

logger.info("A predictor that's recalculated from the latest earnings just before SNAP is imputed")
srmi.add(
    "snap",
    unit="hh",
    model=["earnings_per_adult", "age", "region"],
    transforms=Variable.Transforms(pre=earnings_per_adult),
)
srmi.run()

# %%
first = srmi.df_implicates[0].lazy().collect()
logger.info("The edit: 65 and over who skipped the question are all insured")
logger.info(first.filter(c("insured_missing")).group_by(over_65=c("age") >= 65).agg(c("insured").mean()))

logger.info("earnings_per_adult matches the imputed earnings (differences should be 0)")
check = c("earnings").mean().over("household_id") - c("earnings_per_adult")
logger.info(first.select(biggest_difference=check.abs().max(), missing=c("earnings_per_adult").null_count()))

# %%
logger.info("A total, once everything is imputed. It doesn't need to be part of the imputation")
completed = [d.lazy().collect().with_columns(income=c("earnings") + c("retirement")) for d in srmi.df_implicates]
for d in completed:
    logger.info(d.select(c("income").mean()))
