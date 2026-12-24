"""
The small survey from "Coming from mice", imputed with survey_kit. The same
imputation in R is in coming_from_mice.R, which reads this data from a csv (see the end).
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.statistics.adapters import mi_ses_from_statsmodels
from survey_kit.tutorials.data import synthetic_survey

c = pl.col
pl.Config.set_tbl_cols(-1)

# %%
logger.info("One row per adult, null where they skipped the question (synthetic data)")
survey = synthetic_survey()
columns = dict(
    age="a_age",
    sex="a_sex",
    education="a_hga",
    region="gereg",
    insured="hi_yn",
    worked="ern_yn",
    hours="hrswk",
    earnings="ern_val",
)
imputed = ["worked", "hours", "earnings", "insured"]
df = survey.to_df(compress=False).select(**columns).with_row_index("id")
logger.info(df.select(c(imputed).null_count()))

# %%
srmi = SRMI(
    df,
    index="id",
    predictors=["age", "sex", "education", "region"],
    n_implicates=5,
    n_iterations=10,
    seed=1234,
)
srmi.add("worked")
srmi.add("hours", universe="worked")
srmi.add("earnings", universe="worked")
srmi.add("insured")
srmi.run()

completed = [d.lazy().collect() for d in srmi.df_implicates]

# %%
logger.info("Problems found (none, if this is empty)")
logger.info(srmi.warnings())

logger.info("The answers agree in every completed file (all should be 0):")
logger.info(
    pl.concat(completed).select(
        missing=pl.sum_horizontal(c(imputed).null_count()),
        hours_but_no_work=(~c("worked") & (c("hours") != 0)).sum(),
        earnings_but_no_work=(~c("worked") & (c("earnings") != 0)).sum(),
        work_but_no_earnings=(c("worked") & (c("earnings") == 0)).sum(),
    )
)

# %%
logger.info("A regression in each completed file, combined: with() and pool() in mice")
workers = [d.filter("worked").with_columns(log_earnings=c("earnings").log()) for d in completed]
mi_ses_from_statsmodels(df_implicates=workers, y="log_earnings", x=["age", "sex", "education"]).print()

# %%
#   To run coming_from_mice.R on the same data, first save it with:
#       df.with_columns(c("worked", "insured").cast(pl.Int8)).write_csv("survey.csv", null_value="NA")
