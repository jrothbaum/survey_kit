"""
Running and checking: save the run, check it for warnings and missing values,
see if it has settled, add iterations, and compare imputed to reported values.
"""

import os

import polars as pl

from survey_kit import config, logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.tutorials.data import synthetic_survey

c = pl.col
pl.Config.set_tbl_cols(-1)

# %%
df = synthetic_survey(n_households=2_000).to_df(compress=False)
df = df.select(
    household_id="h_seq", person_number="a_lineno", weight="repwt_0",
    age="a_age", sex="a_sex", education="a_hga", region="gereg",
    insured="hi_yn", worked="ern_yn", earnings="ern_val", hours="hrswk",
)  # fmt: skip

# %%
logger.info("A run that's saved in a folder. force_start=True deletes what's in it and starts over")
path = f"{config.path_temp_files}/tutorial_running_and_checking"
srmi = SRMI(
    df,
    index=["household_id", "person_number"],
    weight="weight",
    predictors=["age", "sex", "education", "region"],
    n_implicates=4,
    n_iterations=6,
    seed=1234,
    storage=SRMI.Storage(path_model=path, force_start=True),
)
srmi.add("insured")
srmi.add_two_part("earnings", yn_var="worked")
srmi.add("hours", universe="worked")

# %%
logger.info("Before running it: does any predictor give a variable away? (none, if this is empty)")
logger.info(srmi.pre_check())

# %%
srmi.run()

# %%
logger.info("Check 1 - warnings, and anything still missing")
logger.info(srmi.warnings())
imputed = ["insured", "worked", "earnings", "hours"]
logger.info(srmi.df_implicates[0].lazy().collect().select(c(imputed).null_count()))

# %%
logger.info("Check 2 - has it settled? psrf near 1, and drift between -2 and 2")


def last_iteration(table: pl.DataFrame) -> pl.DataFrame:
    return table.filter(c(".it") == c(".it").max())


logger.info(last_iteration(srmi.convergence()))

#   The plots on this tutorial's page
plots = os.path.join(config.code_root, "..", "..", "docs", "tutorials", "srmi", "diagnostics")
os.makedirs(plots, exist_ok=True)
fig = srmi.plot_convergence(path=os.path.join(plots, "convergence_trace.html"))

# %%
logger.info("Not sure? Continue the saved run, up to 10 iterations")
srmi = SRMI.load(path)
srmi.extend(10)
logger.info(last_iteration(srmi.convergence()))

# %%
logger.info("Check 3 - do the imputed values look reasonable next to the reported ones?")
fig = srmi.plot_imputation_quality("hours", path=os.path.join(plots, "quality_density.html"))
fig = srmi.plot_propensity("hours", path=os.path.join(plots, "propensity_density.html"))
