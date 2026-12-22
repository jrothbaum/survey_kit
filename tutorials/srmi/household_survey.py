"""
A household survey, end to end: a synthetic file shaped like the CPS ASEC
(households of adults, spouse pointers, an earnings block, interest,
retirement income, health insurance, SNAP, replicate weights), imputed with
SRMI, then estimates with standard errors
that include both sampling and imputation uncertainty.
"""

import narwhals as nw
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.orchestration.utilities import CallInputs
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.tutorials.data import synthetic_survey
from survey_kit import logger, config

c = pl.col

# %%
# The tutorials' survey, shaped like the CPS ASEC: adults in households
#   (h_seq household, a_lineno line, a_spouse the spouse's line), an
#   earnings block, interest, retirement income (62+), health insurance,
#   household SNAP receipt, and replicate weights. Because it's synthetic,
#   the true values are known too
rd = synthetic_survey()
df = rd.to_df(compress=False)
truth = rd.to_df(compress=False, missing=False)
n_reps = 40
logger.info(f"{df.height:,} adults in {df['h_seq'].n_unique():,} households")


# %%
logger.info("Groups: the household (its householder holds household items) and couples")
groups = {
    "hh": SRMI.Group(index="h_seq", sources=["ern_val", "int_val"], representative=nw.col("a_lineno") == 1, total=True),
    "couple": SRMI.Group.pairs(unit="h_seq", line="a_lineno", pointer="a_spouse", sources=["ern_val", "int_val"]),
}

demographics = ["a_age", "a_sex", "a_hga", "gereg", "hh_n_oth", "couple_n_oth"]
logit = Parameters.Regression(model=Parameters.RegressionModel.Logit)
quantile_lgbm = Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])

variables = [
    #   Worked? Then self-employed? (only for workers), then earnings (only for
    #       workers, drawn spouse by spouse since it uses the spouse's earnings)
    Variable(impute_var="ern_yn", model=demographics + ["hh_oth_ern_val"],
             modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(impute_var="ern_se", model=demographics, parent="ern_yn",
             modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(impute_var="hrswk", model=demographics + ["ern_se"], parent="ern_yn",
             modeltype=Variable.ModelType.Regression, parameters=Parameters.Regression()),
    Variable(impute_var="ern_val", model=demographics + ["ern_se", "hrswk", "couple_oth_ern_val", "hh_oth_ern_val"],
             parent="ern_yn", modeltype=Variable.ModelType.LightGBM, parameters=quantile_lgbm),
]

#   Retirement income: only asked at 62+, then how much
variables += [
    Variable(impute_var="ret_yn", model=demographics + ["ern_yn"], sample=Variable.Sample(Where=nw.col("a_age") >= 62),
             modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(impute_var="ret_val", model=demographics + ["ern_val"], parent="ret_yn",
             modeltype=Variable.ModelType.LightGBM, parameters=Parameters.LightGBM()),
]

#   Interest: any? (int_yn) and how much, with joint accounts shared by couples
df, (v_int_yn, v_int_val) = Variable.two_part(
    df, "int_val", yn_var="int_yn", model=demographics + ["ern_val", "hh_oth_int_val"],
    modeltype=Variable.ModelType.LightGBM, parameters=quantile_lgbm,
)
df, int_draws = Variable.shared_value(df, v_int_val, groups, "couple")
variables += [v_int_yn, *int_draws]

#   Health insurance, then SNAP: a household item, on the householder's row
#       with household totals
variables += [
    Variable(impute_var="hi_yn", model=demographics + ["ern_yn", "ern_val", "hh_oth_ern_val"],
             modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(impute_var="hfoodsp", model=["hh_tot_ern_val", "hh_tot_int_val", "hh_n_oth", "gereg"],
             unit="hh", modeltype=Variable.ModelType.Regression, parameters=logit),
]

# %%
logger.info("Run 3 implicates in parallel, within a machine budget")
path_model = f"{config.path_temp_files}/tutorial_household_survey"
srmi = SRMI(
    df=df,
    variables=variables,
    index=["h_seq", "a_lineno"],
    groups=groups,
    defaults=SRMI.Defaults(weight="repwt_0"),
    replication=SRMI.Replication(n_implicates=3, n_iterations=5),
    parallel=CallInputs.budget(max_cpus=3, max_mem_in_mb=3_000, mem_per_job_mb=1_000),
    storage=SRMI.Storage(path_model=path_model, force_start=True),
)
srmi.run()
logger.info(srmi.warnings())

# %%
logger.info("Did the chains settle? Last iteration's diagnostics. Five iterations keeps this")
logger.info("tutorial quick; a real run would use more, or n_iterations='auto'")
convergence = srmi.convergence()
logger.info(convergence.filter(c(".it") == c(".it").max()))

# %%
logger.info("Estimates: weighted means, with replicate-weight SEs within each implicate,")
logger.info("combined across implicates by Rubin's rules")
estimates = ["ern_yn", "ern_se", "hrswk", "ern_val", "int_yn", "int_val", "ret_yn", "ret_val", "hi_yn", "hfoodsp"]
mi_results = mi_ses_from_function(
    delegate=StatCalculator,
    path_srmi=path_model,
    arguments=dict(
        statistics=Statistics(stats=["mean"], columns=estimates),
        replicates=Replicates(weight_stub="repwt_", n_replicates=n_reps, bootstrap=True),
        display=False,
    ),
    join_on=["Variable"],
)
mi_results.print()

# %%
logger.info("The truth, which a real survey wouldn't have")
logger.info(truth.select(*[(c(v).cast(pl.Float64) * c("repwt_0")).sum() / c("repwt_0").sum() for v in estimates]))
