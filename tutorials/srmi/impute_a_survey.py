"""
A synthetic CPS ASEC-like file, imputed end to end with srmi.add(): skip
patterns, households, couples, joint accounts and a household-level variable,
then estimates with replicate-weight and multiple-imputation variance.
"""

import narwhals as nw
import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.tutorials.data import synthetic_survey

c = pl.col
pl.Config.set_tbl_cols(-1)

# %%
# One row per adult, null where they skipped the question
#
#   household_id, person_number, spouse_number      who is who (spouse_number: 0 for none)
#   age, sex, education, region                     used to model the missing variables
#   worked, earnings, self_employed, hours          last year's work
#   has_interest, interest                          interest income
#   has_retirement, retirement                      retirement income, asked at 62 and over
#   insured                                         health insurance
#   snap                                            SNAP, one answer per household
#   weight, repwt_1-repwt_40                        survey weight and replicate weights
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
survey = synthetic_survey()
#   (weight is also kept as repwt_0, for the standard errors)
df = survey.to_df(compress=False).with_columns(weight="repwt_0").rename(names)
items = [
    "worked", "earnings", "self_employed", "hours", "has_interest", "interest",
    "has_retirement", "retirement", "insured", "snap",
]  # fmt: skip

logger.info(f"{df.height:,} adults. Item nonresponse:")
logger.info(df.select(c(items).null_count()))

# %%
logger.info("Step 1 - settings for the whole imputation")
srmi = SRMI(
    df,
    index=["household_id", "person_number"],
    weight="weight",
    #   In every model, along with all of the imputed variables
    predictors=["age", "sex", "education", "region"],
    #   Other members' values of the sources= variables go in every model
    groups={
        #   Household-level variables are imputed on the householder's record
        "hh": SRMI.Group(index="household_id", sources=["earnings", "interest"], representative=nw.col("person_number") == 1),
        #   Spouses, matched by line number
        "couple": SRMI.Group.pairs(
            unit="household_id", line="person_number", pointer="spouse_number", sources=["worked", "earnings", "has_interest", "interest"]
        ),
    },
    #   Check for joint accounts: amounts spouses report identically
    shared="couple",
    #   Resample households, not people, in the bootstrap
    bootstrap=SRMI.Bootstrap(index=["household_id"]),
    #   Kept small for the example: use at least 5 implicates and 10 iterations
    n_implicates=3,
    n_iterations=3,
    seed=20261223,
)

# %%
logger.info("Step 2 - the variables, in imputation order")

#   Did you work? How much did you earn?
srmi.add_two_part("earnings", yn_var="worked")
#   Only asked of people who worked
srmi.add("self_employed", universe="worked")
srmi.add("hours", universe="worked")
#   Interest, with joint accounts
srmi.add_two_part("interest", yn_var="has_interest")
#   Only asked at 62 and over
srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62)
#   Everyone was asked
srmi.add("insured")
#   One answer per household
srmi.add("snap", unit="hh")

# %%
logger.info("Step 3 - run it")
srmi.run()

# %%
logger.info("Step 4 - review the run. Warnings:")
logger.info(srmi.warnings())

# %%
logger.info("Step 5 - the completed file for the first implicate")
first = srmi.df_implicates[0].lazy().collect()
logger.info(first.select(["household_id", "person_number", *items]).head(10))
logger.info("Edit checks (all should be 0):")
logger.info(
    first.select(
        missing=pl.sum_horizontal(c(items).null_count()),
        earnings_without_work=(~c("worked") & (c("earnings") != 0)).sum(),
        retirement_under_62=(c("has_retirement") & (c("age") < 62)).sum(),
        households_that_disagree_on_snap=(c("snap").n_unique().over("household_id") > 1).sum(),
    )
)

# %%
logger.info("Step 6 - means, with replicate-weight standard errors combined across implicates")
estimates = mi_ses_from_function(
    delegate=StatCalculator,
    df_implicates=srmi.df_implicates,
    arguments=dict(
        statistics=Statistics(stats=["mean"], columns=items),
        replicates=Replicates(weight_stub="repwt_", n_replicates=40, bootstrap=True),
        display=False,
    ),
    join_on=["Variable"],
)
estimates.print()

logger.info("The true values, known because the data are synthetic:")
truth = survey.to_df(compress=False, missing=False).with_columns(weight="repwt_0").rename(names)
weighted_mean = [(c(v).cast(pl.Float64) * c("weight")).sum() / c("weight").sum() for v in items]
logger.info(truth.select(weighted_mean).unpivot(variable_name="Variable", value_name="truth"))
