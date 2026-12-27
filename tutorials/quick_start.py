"""
The three examples on the home page: impute missing answers, estimate with
standard errors, and calibrate weights. The data are made up.
"""

import polars as pl

from survey_kit import logger
from survey_kit.tutorials.data import synthetic_survey

c = pl.col
pl.Config.set_tbl_cols(-1)

# %%
logger.info("A survey: one row per adult, null where they skipped the question")
names = dict(age="a_age", sex="a_sex", education="a_hga", worked="ern_yn", earnings="ern_val", hours="hrswk")
weights = {f"weight_{i}": f"repwt_{i}" for i in range(41)}
df = synthetic_survey().to_df(compress=False).select(**names, **weights).with_row_index("person_id")
logger.info(df.select("person_id", *names).head())

# %%
logger.info("1. Impute")
# --8<-- [start:impute]
from survey_kit.imputation.srmi import SRMI

srmi = SRMI(
    df,
    index="person_id",
    weight="weight_0",
    predictors=["age", "sex", "education"],
    n_implicates=5,
    n_iterations=10,
)
srmi.add_two_part("earnings", yn_var="worked")  # did you work? how much did you earn?
srmi.add("hours", universe="worked")            # only asked of people who worked
srmi.run()

completed = srmi.df_implicates                  # 5 completed files
# --8<-- [end:impute]

# %%
logger.info("2. Estimate")
# --8<-- [start:estimate]
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics

estimates = mi_ses_from_function(
    delegate=StatCalculator,
    df_implicates=completed,
    arguments=dict(
        statistics=Statistics(stats=["mean"], columns=["worked", "earnings", "hours"]),
        replicates=Replicates(weight_stub="weight_", n_replicates=40, bootstrap=True),
    ),
    join_on=["Variable"],
)
estimates.print()
# --8<-- [end:estimate]

# %%
logger.info("3. Weight: a population file, and a sample that's missing many young people")
groups = c("age").cut([34, 49, 64], labels=["18-34", "35-49", "50-64", "65+"]).cast(pl.String).alias("age_group")
population = df.select("person_id", "sex", groups, weight="weight_0")
sample = population.filter((c("age_group") != "18-34") | (c("person_id") % 3 == 0))

# --8<-- [start:weight]
from survey_kit.calibration.calibration import Calibration
from survey_kit.calibration.moment import Moment

targets = Moment(df=population, formula="~C(age_group):C(sex)", weight="weight")

calibration = Calibration(df=sample, moments=targets, weight="weight", final_weight="weight_new")
calibration.run()

sample = calibration.get_final_weights(sample)
# --8<-- [end:weight]

# %%
logger.info("The share in each age group: population, sample, and sample with the new weights")


def shares(data, weight):
    return data.lazy().group_by("age_group").agg(c(weight).sum()).with_columns(c(weight) / c(weight).sum()).collect()


logger.info(
    shares(population, "weight").rename({"weight": "population"})
    .join(shares(sample, "weight").rename({"weight": "sample"}), on="age_group")
    .join(shares(sample, "weight_new").rename({"weight_new": "calibrated"}), on="age_group")
    .sort("age_group")
)
