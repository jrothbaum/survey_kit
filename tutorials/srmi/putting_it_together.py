"""
The whole survey again, with more control: different models for different
questions, a step of your own, a model built by hand, and a long run that's
saved, limited to part of the machine, and stops when it has settled.
"""

import narwhals as nw
import polars as pl

from survey_kit import config, logger
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.orchestration.utilities import CallInputs
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.tutorials.data import synthetic_survey

c = pl.col

# %%
# The same survey as "A Whole Survey"
survey = synthetic_survey()
df = survey.to_df(compress=False)
questions = ["ern_yn", "ern_val", "ern_se", "hrswk", "int_yn", "int_val", "ret_yn", "ret_val", "hi_yn", "hfoodsp"]

# %%
logger.info("Step 1 - the settings, now with how to run it:")
logger.info("  n_iterations: at least 8, then until the implicates agree (or 12)")
logger.info("  parallel: how much of the machine to use")
logger.info("  storage: where to save it. SRMI.load(path_model) picks up a run that stopped")
path_model = f"{config.path_temp_files}/tutorial_putting_it_together"
srmi = SRMI(
    df,
    index=["h_seq", "a_lineno"],
    weight="repwt_0",
    predictors=["a_age", "a_sex", "a_hga", "gereg"],
    groups={
        "hh": SRMI.Group(index="h_seq", sources=["ern_val", "int_val"], representative=nw.col("a_lineno") == 1),
        "couple": SRMI.Group.pairs(
            unit="h_seq", line="a_lineno", pointer="a_spouse", sources=["ern_yn", "ern_val", "int_yn", "int_val"]
        ),
    },
    shared="couple",
    n_implicates=3,
    n_iterations=SRMI.Convergence(min_iterations=8, max_iterations=12, check_every=4),
    seed=20261223,
    parallel=CallInputs.budget(max_cpus=3, max_mem_in_mb=3_000, mem_per_job_mb=1_000),
    storage=SRMI.Storage(path_model=path_model, force_start=True),
)

# %%
logger.info("Step 2 - a model for each question. Amounts a few people have a lot of: model the")
logger.info("whole distribution. (tune=True would also search for the best settings)")
quantiles = Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
logit = Parameters.Regression(model=Parameters.RegressionModel.Logit)

srmi.add_two_part("ern_val", yn_var="ern_yn", parameters=quantiles)
srmi.add("ern_se", parent="ern_yn")
srmi.add("hrswk", parent="ern_yn")
srmi.add_two_part("int_val", yn_var="int_yn", parameters=quantiles)
srmi.add_two_part("ret_val", yn_var="ret_yn", universe=c("a_age") >= 62)

# %%
logger.info("Step 3 - a step of your own. SNAP depends on earnings per adult in the household,")
logger.info("so work that out just before each time SNAP is imputed (pre=)")
earnings_per_adult = c("ern_val").mean().over("h_seq").alias("earnings_per_adult")
srmi.df = srmi.df.with_columns(earnings_per_adult)
srmi.add(
    "hfoodsp", unit="hh",
    model=["earnings_per_adult", "hh_n_oth", "gereg"],
    modeltype=Variable.ModelType.Regression, parameters=logit,
    transforms=Variable.Transforms(pre=earnings_per_adult),
)  # fmt: skip

# %%
logger.info("Step 4 - a model built by hand. Each add() makes one or more Variables. You can")
logger.info("make one yourself and add it to the rest: here, a hot deck for health insurance")
srmi.AddVariable(
    Variable(
        "hi_yn",
        modeltype=Variable.ModelType.HotDeck,
        parameters=Parameters.HotDeck(model_list=["ern_yn", "a_hga", "gereg"]),
    )
)
for variable in srmi.variables:
    logger.info(f"  {variable.impute_var}: {variable.modeltype}")

# %%
logger.info("Step 5 - run it")
srmi.run()

# %%
logger.info("Step 6 - did it work? How many iterations it took, anything that needs attention,")
logger.info("and whether the implicates agree (psrf near 1)")
logger.info(srmi.replication.n_iterations)
logger.info(srmi.warnings())
convergence = srmi.convergence()
logger.info(convergence.filter(c(".it") == c(".it").max()))
logger.info("If it hasn't settled, srmi.extend(20) carries on to 20 iterations")

# %%
logger.info("Step 7 - estimates, from the saved run")
estimates = mi_ses_from_function(
    delegate=StatCalculator,
    path_srmi=path_model,
    arguments=dict(
        statistics=Statistics(stats=["mean"], columns=questions),
        replicates=Replicates(weight_stub="repwt_", n_replicates=40, bootstrap=True),
        display=False,
    ),
    join_on=["Variable"],
)
estimates.print()

logger.info("The right answers, which a real survey wouldn't have:")
truth = survey.to_df(compress=False, missing=False)
weighted_mean = [(c(q).cast(pl.Float64) * c("repwt_0")).sum() / c("repwt_0").sum() for q in questions]
logger.info(truth.select(weighted_mean).unpivot(variable_name="Variable", value_name="truth"))
