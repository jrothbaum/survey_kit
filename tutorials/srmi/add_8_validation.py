"""
Validation: hide some of the answers in the whole survey that people did give,
impute them with the same models, and compare the two.
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.statistics import Statistics
from survey_kit.tutorials.data import synthetic_survey

c = pl.col
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(-1)

# %%
names = {
    "h_seq": "household_id",
    "a_lineno": "person_number",
    "a_spouse": "spouse_number",
    "a_age": "age",
    "a_sex": "sex",
    "a_hga": "education",
    "gereg": "region",
    "ern_yn": "worked",
    "ern_val": "earnings",
    "ern_se": "self_employed",
    "hrswk": "hours",
    "int_yn": "has_interest",
    "int_val": "interest",
    "ret_yn": "has_retirement",
    "ret_val": "retirement",
    "hi_yn": "insured",
    "hfoodsp": "snap",
}
df = synthetic_survey().to_df(compress=False).with_columns(weight="repwt_0").rename(names)

# %%
logger.info("The same imputation as in A Whole Survey")
srmi = SRMI(
    df,
    index=["household_id", "person_number"],
    weight="weight",
    predictors=["age", "sex", "education", "region"],
    household=SRMI.Household(
        unit="household_id",
        line="person_number",
        partner="spouse_number",
        head=c("person_number") == 1,
        #   Others' answers to the same question are used without asking. These are for every question
        partner_in_every_model=["earnings"],
        household_in_every_model=["earnings"],
    ),
    shared="couple",
    bootstrap=SRMI.Bootstrap(index=["household_id"]),
    n_implicates=5,
    n_iterations=5,
    seed=20261223,
)
srmi.add_two_part("earnings", yn_var="worked")
srmi.add("self_employed", universe="worked")
srmi.add("hours", universe="worked")
srmi.add_two_part("interest", yn_var="has_interest")
srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62)
srmi.add("insured")
srmi.add("snap", unit="hh")

# %%
logger.info("Hide the answers of 20% of the households, impute them, and compare")
check = srmi.validate(hide_share=0.2)
logger.info(check)

# %%
logger.info("The estimates of earnings behind that")
columns = ["statistic", "by", "reported", "imputed", "error", "covered"]
logger.info(check.estimates.filter(c("variable") == "earnings").select(columns))

# %%
logger.info("A statistic of your own: average earnings in each region")


def by_region(df):
    statistics = Statistics(stats=["mean|not0"], columns="earnings")
    return StatCalculator(df, statistics=statistics, weight="weight", by={"region": ["region"]}, display=False)


logger.info(check.compare(by_region).select("region", "reported", "imputed", "low", "high", "covered"))

# %%
logger.info("What if nobody in region 4 had answered?")
check = srmi.validate(hide_where=c("region") == 4)
logger.info(check)
