"""
The whole survey again, with more control: a model for each variable, a derived
predictor, a hand-built Variable, and a production-style run that's saved, has
CPU and memory limits, and iterates until it converges.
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
items = ["ern_yn", "ern_val", "ern_se", "hrswk", "int_yn", "int_val", "ret_yn", "ret_val", "hi_yn", "hfoodsp"]

# %%
logger.info("Step 1 - the settings, now with how to run it:")
logger.info("  n_iterations: at least 8, then until R-hat says the chains have mixed (at most 12)")
logger.info("  parallel: CPU and memory limits")
logger.info("  storage: where it's saved. SRMI.load(path_model).run() resumes an interrupted run")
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
    bootstrap=SRMI.Bootstrap(index=["h_seq"]),
    n_implicates=3,
    n_iterations=SRMI.Convergence(min_iterations=8, max_iterations=12, check_every=4),
    seed=20261223,
    parallel=CallInputs.budget(max_cpus=3, max_mem_in_mb=3_000, mem_per_job_mb=1_000),
    storage=SRMI.Storage(path_model=path_model, force_start=True),
)

# %%
logger.info("Step 2 - a model for each variable. Skewed amounts use quantile regressions")
logger.info("(tune=True would also tune the hyperparameters)")
quantiles = Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
logit = Parameters.Regression(model=Parameters.RegressionModel.Logit)

srmi.add_two_part("ern_val", yn_var="ern_yn", parameters=quantiles)
srmi.add("ern_se", universe="ern_yn")
srmi.add("hrswk", universe="ern_yn")
srmi.add_two_part("int_val", yn_var="int_yn", parameters=quantiles)
srmi.add_two_part("ret_val", yn_var="ret_yn", universe=c("a_age") >= 62)

# %%
logger.info("Step 3 - a derived predictor. The SNAP model uses household earnings per adult,")
logger.info("recomputed from the current imputes before each SNAP imputation (pre=)")
earnings_per_adult = c("ern_val").mean().over("h_seq").alias("earnings_per_adult")
srmi.df = srmi.df.with_columns(earnings_per_adult)
srmi.add(
    "hfoodsp", unit="hh",
    model=["earnings_per_adult", "hh_n_oth", "gereg"],
    modeltype=Variable.ModelType.Regression, parameters=logit,
    transforms=Variable.Transforms(pre=earnings_per_adult),
)  # fmt: skip

# %%
logger.info("Step 4 - a hand-built Variable. add() makes these for you, and AddVariable() takes")
logger.info("your own: here, a hot deck for health insurance")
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
logger.info("Step 6 - review the run: iterations, warnings, and convergence (psrf is R-hat, near")
logger.info("1 when the implicates' chains have mixed)")
logger.info(srmi.replication.n_iterations)
logger.info(srmi.warnings())
convergence = srmi.convergence()
logger.info(convergence.filter(c(".it") == c(".it").max()))
logger.info("If they haven't, srmi.extend(20) continues the run to 20 iterations")

# %%
logger.info("Step 7 - estimates, from the saved run")
estimates = mi_ses_from_function(
    delegate=StatCalculator,
    path_srmi=path_model,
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
