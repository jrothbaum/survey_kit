"""
A whole survey, from missing answers to estimates: follow-up questions,
households, couples, joint accounts and a household question, each with one
srmi.add(), then standard errors that include the imputation.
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

# %%
# The survey: one row per adult. A missing answer is null (blank)
#
#   h_seq, a_lineno    household, and the person's line number in it
#   a_spouse           the spouse's line number (0 if none)
#   a_age, a_sex, a_hga, gereg    age, sex, education, region: never missing
#   ern_yn, ern_val    worked last year? how much did they earn?
#   ern_se, hrswk      self-employed? weekly hours? (asked of workers)
#   int_yn, int_val    any interest income? how much?
#   ret_yn, ret_val    any retirement income? how much? (asked at 62 and over)
#   hi_yn              health insurance?
#   hfoodsp            SNAP? (asked once per household)
#   repwt_0, ...       the weight, and 40 replicate weights
survey = synthetic_survey()
df = survey.to_df(compress=False)
questions = ["ern_yn", "ern_val", "ern_se", "hrswk", "int_yn", "int_val", "ret_yn", "ret_val", "hi_yn", "hfoodsp"]

logger.info(f"{df.height:,} adults. How many didn't answer each question:")
logger.info(df.select(c(questions).null_count()))

# %%
logger.info("Step 1 - the settings every question shares")
srmi = SRMI(
    df,
    #   What identifies a row
    index=["h_seq", "a_lineno"],
    weight="repwt_0",
    #   Columns that are never missing, and help predict every question
    predictors=["a_age", "a_sex", "a_hga", "gereg"],
    #   Who affects whom: other people's answers to the sources= questions
    #       help predict yours
    groups={
        #   The householder (line 1) answers for the household
        "hh": SRMI.Group(index="h_seq", sources=["ern_val", "int_val"], representative=nw.col("a_lineno") == 1),
        #   Spouses, found from the line number each one points to
        "couple": SRMI.Group.pairs(
            unit="h_seq", line="a_lineno", pointer="a_spouse", sources=["ern_yn", "ern_val", "int_yn", "int_val"]
        ),
    },
    #   Spouses with a joint account report the same amount
    shared="couple",
    #   Five or more implicates and ten or so iterations for real work
    n_implicates=3,
    n_iterations=3,
    seed=20261223,
)

# %%
logger.info("Step 2 - the questions, in the order to impute them")

#   "Did you work?" and "how much did you earn?"
srmi.add_two_part("ern_val", yn_var="ern_yn")
#   Asked only of people who worked
srmi.add("ern_se", parent="ern_yn")
srmi.add("hrswk", parent="ern_yn")
#   Interest: a yes/no and an amount again
srmi.add_two_part("int_val", yn_var="int_yn")
#   Asked only of people 62 and over
srmi.add_two_part("ret_val", yn_var="ret_yn", universe=c("a_age") >= 62)
#   Asked of everyone
srmi.add("hi_yn")
#   Asked once per household
srmi.add("hfoodsp", unit="hh")

# %%
logger.info("Step 3 - run it")
srmi.run()

# %%
logger.info("Step 4 - look at what it did. Anything that needs attention:")
logger.info(srmi.warnings())
logger.info("What predicted hours. ern_yn isn't there: everyone asked their hours worked")
hours = next(variable for variable in srmi.variables if variable.impute_var == "hrswk")
logger.info(hours.model)

# %%
logger.info("Step 5 - the result: the survey with every answer filled in, once per implicate")
first = srmi.df_implicates[0].lazy().collect()
logger.info(first.select(["h_seq", "a_lineno", *questions]).head(10))
logger.info("Nothing is missing, and the answers fit together:")
logger.info(
    first.select(
        missing=pl.sum_horizontal(c(questions).null_count()),
        earnings_without_work=(~c("ern_yn") & (c("ern_val") != 0)).sum(),
        retirement_under_62=(c("ret_yn") & (c("a_age") < 62)).sum(),
        households_that_disagree_on_snap=(c("hfoodsp").n_unique().over("h_seq") > 1).sum(),
    )
)

# %%
logger.info("Step 6 - estimates. The standard errors include the uncertainty from imputing")
estimates = mi_ses_from_function(
    delegate=StatCalculator,
    df_implicates=srmi.df_implicates,
    arguments=dict(
        statistics=Statistics(stats=["mean"], columns=questions),
        replicates=Replicates(weight_stub="repwt_", n_replicates=40, bootstrap=True),
        display=False,
    ),
    join_on=["Variable"],
)
estimates.print()

logger.info("The survey is made up, so we know the right answers:")
truth = survey.to_df(compress=False, missing=False)
weighted_mean = [(c(q).cast(pl.Float64) * c("repwt_0")).sum() / c("repwt_0").sum() for q in questions]
logger.info(truth.select(weighted_mean).unpivot(variable_name="Variable", value_name="truth"))
