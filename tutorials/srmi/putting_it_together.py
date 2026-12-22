"""
Putting it all together: a synthetic CPS ASEC-like survey imputed end to end.
Each step is labeled with the rule it shows for combining SRMI's pieces -
groups, parents and universes, two-part and shared amounts, household items,
derived predictors - then the run, its checks, and estimates whose standard
errors include both sampling and imputation uncertainty.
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
# The survey, with ASEC names: adults in households (h_seq household,
#   a_lineno line, a_spouse the spouse's line), an earnings block, interest,
#   retirement income (asked at 62+), health insurance, household SNAP
#   receipt, a base weight and 40 replicate weights. Because it's synthetic,
#   the true values are known too
rd = synthetic_survey()
df = rd.to_df(compress=False)
truth = rd.to_df(compress=False, missing=False)
n_reps = 40
items = ["ern_yn", "ern_se", "hrswk", "ern_val", "int_yn", "int_val", "ret_yn", "ret_val", "hi_yn", "hfoodsp"]
logger.info(f"{df.height:,} adults in {df['h_seq'].n_unique():,} households. Missing answers:")
logger.info(df.select(c(items).null_count()))

# %%
logger.info("Step 1 - groups. Each source variable gets features from the other members:")
logger.info("  {group}_oth_{v} (their sum), {group}_tot_{v} (everyone's), {group}_n_oth (how many).")
logger.info("They're kept current as v is imputed, and left out of iteration 1 until v has been")
groups = {
    #   The householder's row holds household items (Step 6)
    "hh": SRMI.Group(index="h_seq", sources=["ern_val", "int_val"], representative=nw.col("a_lineno") == 1, total=True),
    "couple": SRMI.Group.pairs(unit="h_seq", line="a_lineno", pointer="a_spouse", sources=["ern_val", "int_val"]),
}

demographics = ["a_age", "a_sex", "a_hga", "gereg", "hh_n_oth", "couple_n_oth"]
logit = Parameters.Regression(model=Parameters.RegressionModel.Logit)
ols = Parameters.Regression()
#   Untuned LightGBM scales its settings to the sample; quantile models help
#       skewed amounts like earnings
quantile_lgbm = Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])

# %%
logger.info("Step 2 - order and parents. Variables are imputed in list order, and a parent must")
logger.info("come before its children (SRMI raises otherwise). parent='ern_yn' restricts a child")
logger.info("to workers and sets it to False/0 for non-workers, including newly imputed ones")
logger.info("Step 3 - a derived predictor: log earnings, recomputed by a post transform each time")
logger.info("earnings is imputed. Hours come before earnings, so in iteration 1 it's still")
logger.info("missing - exclude_first_iteration leaves it out of that pass only")
df = df.with_columns((c("ern_val") + 1).log().alias("log_ern_val"))
variables = [
    Variable(impute_var="ern_yn", model=demographics + ["hh_oth_ern_val"],
             modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(impute_var="ern_se", model=demographics, parent="ern_yn",
             modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(impute_var="hrswk", model=demographics + ["ern_se", "log_ern_val"], parent="ern_yn",
             modeltype=Variable.ModelType.Regression, parameters=ols,
             predictors=Variable.Predictors(exclude_first_iteration=["log_ern_val"])),
    #   Step 4 - its own spouse feature (couple_oth_ern_val) is in its model, so
    #       a couple with both missing is drawn one spouse at a time
    Variable(impute_var="ern_val", model=demographics + ["ern_se", "hrswk", "couple_oth_ern_val", "hh_oth_ern_val"],
             parent="ern_yn", modeltype=Variable.ModelType.LightGBM, parameters=quantile_lgbm,
             transforms=Variable.Transforms(post=(nw.col("ern_val") + 1).log().alias("log_ern_val"))),
]  # fmt: skip

# %%
logger.info("Step 5 - a fixed universe with a parent chain: retirement income is asked only at")
logger.info("62+ (Sample(Where=...)), and the amount only of those with any (parent='ret_yn')")
variables += [
    Variable(impute_var="ret_yn", model=demographics + ["ern_yn", "log_ern_val"],
             sample=Variable.Sample(Where=nw.col("a_age") >= 62),
             modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(impute_var="ret_val", model=demographics + ["log_ern_val"], parent="ret_yn",
             modeltype=Variable.ModelType.LightGBM, parameters=Parameters.LightGBM()),
]  # fmt: skip

# %%
logger.info("Step 6 - helpers that build several variables return (df, variables): keep the df")
logger.info("they return. two_part gives interest's y/n and amount; shared_value takes that")
logger.info("amount and splits it into draws for the first spouse, whether the second's is the")
logger.info("same (a joint account), and the second's otherwise - use the draws in its place")
df, (v_int_yn, v_int_val) = Variable.two_part(
    df, "int_val", yn_var="int_yn", model=demographics + ["log_ern_val", "hh_oth_int_val"],
    modeltype=Variable.ModelType.LightGBM, parameters=quantile_lgbm,
)  # fmt: skip
df, interest_draws = Variable.shared_value(df, v_int_val, groups, "couple")
variables += [v_int_yn, *interest_draws]

# %%
logger.info("Step 7 - a household item: unit='hh' fits and draws SNAP on householders and copies")
logger.info("it to every member, so its model uses household-level predictors (hh_tot_*)")
variables += [
    Variable(impute_var="hi_yn", model=demographics + ["ern_yn", "log_ern_val", "hh_oth_ern_val"],
             modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(impute_var="hfoodsp", model=["hh_tot_ern_val", "hh_tot_int_val", "hh_n_oth", "gereg"],
             unit="hh", modeltype=Variable.ModelType.Regression, parameters=logit),
]  # fmt: skip

# %%
logger.info("Step 8 - run: weighted, 3 implicates in parallel within a machine budget. Five")
logger.info("iterations keeps the tutorial quick; n_iterations=SRMI.Convergence() iterates until")
logger.info("the chains agree, and srmi.extend(n) adds more later")
path_model = f"{config.path_temp_files}/tutorial_putting_it_together"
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

# %%
logger.info("Step 9 - check the setup: each model after SRMI's own exclusions (a variable's")
logger.info("parents and children drop out of each other's models)")
for variable in srmi.variables:
    logger.info(f"  {variable.impute_var:>28}: {variable.model}")
logger.info("Anything that needed attention")
logger.info(srmi.warnings())
logger.info("Did the chains settle? The last iteration's diagnostics")
convergence = srmi.convergence()
logger.info(convergence.filter(c(".it") == c(".it").max()))

# %%
logger.info("Step 10 - estimates: weighted means, with replicate-weight SEs within each")
logger.info("implicate, combined across implicates by Rubin's rules")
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
logger.info(
    truth.select(*[(c(v).cast(pl.Float64) * c("repwt_0")).sum() / c("repwt_0").sum() for v in estimates])
    .unpivot(variable_name="Variable", value_name="truth")
)
logger.info("Means are the easy part: a masked test of a real survey should also check")
logger.info("relationships - spouses' earnings, earnings by education - which depend on the")
logger.info("models. Here earnings use quantile LightGBM, while hours and the y/n items use")
logger.info("simple regressions; tune=True or richer predictors would do better where it matters")
