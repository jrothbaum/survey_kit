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

# %%
# One record per adult, item nonresponse is null
#
#   h_seq, a_lineno, a_spouse     household, line number, spouse's line number
#   a_age, a_sex, a_hga, gereg    age, sex, education, region
#   ern_yn, ern_val               worked last year, and earnings
#   ern_se, hrswk                 self-employed, weekly hours (universe: ern_yn)
#   int_yn, int_val               interest receipt and amount
#   ret_yn, ret_val               retirement income (universe: 62 and over)
#   hi_yn                         health insurance coverage
#   hfoodsp                       SNAP receipt (household level)
#   repwt_0, repwt_1-repwt_40     base weight and replicate weights
survey = synthetic_survey()
df = survey.to_df(compress=False)
items = ["ern_yn", "ern_val", "ern_se", "hrswk", "int_yn", "int_val", "ret_yn", "ret_val", "hi_yn", "hfoodsp"]

logger.info(f"{df.height:,} adults. Item nonresponse:")
logger.info(df.select(c(items).null_count()))

# %%
logger.info("Step 1 - settings for the whole imputation")
srmi = SRMI(
    df,
    index=["h_seq", "a_lineno"],
    weight="repwt_0",
    #   In every model, along with all of the imputed variables
    predictors=["a_age", "a_sex", "a_hga", "gereg"],
    #   Other members' values of the sources= variables go in every model
    groups={
        #   Household-level variables are imputed on the householder's record
        "hh": SRMI.Group(index="h_seq", sources=["ern_val", "int_val"], representative=nw.col("a_lineno") == 1),
        #   Spouses, matched by line number
        "couple": SRMI.Group.pairs(
            unit="h_seq", line="a_lineno", pointer="a_spouse", sources=["ern_yn", "ern_val", "int_yn", "int_val"]
        ),
    },
    #   Check for joint accounts: amounts spouses report identically
    shared="couple",
    #   Resample households, not people, in the bootstrap
    bootstrap=SRMI.Bootstrap(index=["h_seq"]),
    #   Kept small for the example: use at least 5 implicates and 10 iterations
    n_implicates=3,
    n_iterations=3,
    seed=20261223,
)

# %%
logger.info("Step 2 - the variables, in imputation order")

#   Receipt, then the amount among recipients
srmi.add_two_part("ern_val", yn_var="ern_yn")
#   Universe: workers, reported or imputed
srmi.add("ern_se", universe="ern_yn")
srmi.add("hrswk", universe="ern_yn")
#   Interest, with joint accounts
srmi.add_two_part("int_val", yn_var="int_yn")
#   Universe: 62 and over
srmi.add_two_part("ret_val", yn_var="ret_yn", universe=c("a_age") >= 62)
#   Everyone is in universe
srmi.add("hi_yn")
#   One value per household
srmi.add("hfoodsp", unit="hh")

# %%
logger.info("Step 3 - run it")
srmi.run()

# %%
logger.info("Step 4 - review the run. Warnings:")
logger.info(srmi.warnings())
logger.info("The hours model's predictors. ern_yn is left out: it's constant within the universe")
hours = next(variable for variable in srmi.variables if variable.impute_var == "hrswk")
logger.info(hours.model)

# %%
logger.info("Step 5 - the completed file for the first implicate")
first = srmi.df_implicates[0].lazy().collect()
logger.info(first.select(["h_seq", "a_lineno", *items]).head(10))
logger.info("Edit checks (all should be 0):")
logger.info(
    first.select(
        missing=pl.sum_horizontal(c(items).null_count()),
        earnings_without_work=(~c("ern_yn") & (c("ern_val") != 0)).sum(),
        retirement_under_62=(c("ret_yn") & (c("a_age") < 62)).sum(),
        households_that_disagree_on_snap=(c("hfoodsp").n_unique().over("h_seq") > 1).sum(),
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
truth = survey.to_df(compress=False, missing=False)
weighted_mean = [(c(v).cast(pl.Float64) * c("repwt_0")).sum() / c("repwt_0").sum() for v in items]
logger.info(truth.select(weighted_mean).unpivot(variable_name="Variable", value_name="truth"))
