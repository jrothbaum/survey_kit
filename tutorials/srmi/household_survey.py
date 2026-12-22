"""
A household survey, end to end: a synthetic file shaped like the CPS ASEC
(households of adults, spouse pointers, an earnings block, interest, SNAP,
replicate weights), imputed with SRMI, then estimates with standard errors
that include both sampling and imputation uncertainty.
"""

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.orchestration.utilities import CallInputs
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import logger, config

c = pl.col

# %%
# The "true" survey: one row per adult (ASEC-style names: h_seq household,
#   a_lineno line, a_spouse the spouse's line, a_age, a_sex, a_hga education)
set_seed(20261221)
rng = RandomNumberGenerator()
n_hh = 4_000

married = rng.random(n_hh) < 0.55
size = 1 + married + rng.integers(0, 3, size=n_hh) * (rng.random(n_hh) < 0.3)
h_seq = np.repeat(np.arange(1, n_hh + 1), size)
a_lineno = np.concatenate([np.arange(1, s + 1) for s in size])
a_spouse = np.where(married[h_seq - 1] & (a_lineno <= 2), 3 - a_lineno, 0)
n = len(h_seq)

a_age = np.where(a_lineno <= 2, rng.integers(25, 85, size=n), rng.integers(18, 30, size=n))
a_sex = np.where(a_lineno == 1, rng.integers(1, 3, size=n), np.where(a_spouse > 0, 3 - (a_lineno == 2) - 1, rng.integers(1, 3, size=n)))
a_hga = rng.integers(1, 5, size=n)
gereg = rng.integers(1, 5, size=n_hh)[h_seq - 1]
skill = 0.4 * a_hga + rng.normal(size=n) + 0.4 * rng.normal(size=n_hh)[h_seq - 1]

ern_yn = skill - 0.05 * np.maximum(a_age - 60, 0) + rng.normal(size=n) > 0.3
ern_se = ern_yn & (rng.random(n) < 0.1 + 0.05 * (a_age > 50))
ern_val = np.where(ern_yn, np.exp(10.2 + 0.35 * skill + 0.5 * ern_se * rng.normal(size=n) + 0.5 * rng.normal(size=n)), 0).round()
int_yn = 0.5 * skill + 0.02 * (a_age - 50) + rng.normal(size=n) > 0.4
int_own = np.exp(5.5 + 0.5 * skill + rng.normal(size=n)).round()

truth = pl.DataFrame(
    dict(h_seq=h_seq, a_lineno=a_lineno, a_spouse=a_spouse, a_age=a_age, a_sex=a_sex, a_hga=a_hga,
         gereg=gereg, ern_yn=ern_yn, ern_se=ern_se, ern_val=ern_val, int_yn=int_yn, int_own=int_own,
         joint=rng.random(n_hh)[h_seq - 1] < 0.6)
)
#   Couples who both have interest often hold one joint account
couple_both = (c("a_spouse") > 0) & (c("int_yn").cast(pl.Int8).sum().over("h_seq") >= 2)
truth = truth.with_columns(
    int_val=pl.when(~c("int_yn")).then(0.0)
    .when(couple_both & c("joint")).then(c("int_own").filter(c("a_lineno") == 1).first().over("h_seq"))
    .otherwise(c("int_own"))
).with_columns(
    #   SNAP: one answer per household
    hfoodsp=(c("ern_val").sum().over("h_seq") / c("h_seq").count().over("h_seq") < 15_000)
    | pl.Series(rng.random(n_hh)[h_seq - 1] < 0.04)
).drop("int_own", "joint")

#   Weights: a base weight and 40 household-level bootstrap replicates
#       (the ASEC has marsupwt and 160 replicate weights)
n_reps = 40
base = rng.uniform(800, 3_000, size=n_hh)
factors = rng.exponential(size=(n_hh, n_reps))
weights = pl.DataFrame(
    {"h_seq": np.arange(1, n_hh + 1), "repwt_0": base}
    | {f"repwt_{r + 1}": base * factors[:, r] for r in range(n_reps)}
)
truth = truth.join(weights, on="h_seq")

# %%
# Nonresponse: a quarter of people skip the earnings block, a fifth skip
#   interest, a fifth of households skip SNAP. A skipped "worked?" leaves
#   the follow-ups unknown too
skip_ern = pl.Series(rng.random(n) < 0.25)
skip_int = pl.Series(rng.random(n) < 0.2)
skip_snap = pl.Series(rng.random(n_hh)[h_seq - 1] < 0.2)
df = truth.with_columns(
    *[pl.when(skip_ern).then(None).otherwise(c(v)).alias(v) for v in ["ern_yn", "ern_se", "ern_val"]],
    *[pl.when(skip_int).then(None).otherwise(c(v)).alias(v) for v in ["int_yn", "int_val"]],
    pl.when(skip_snap).then(None).otherwise(c("hfoodsp")).alias("hfoodsp"),
)
logger.info(f"{n:,} adults in {n_hh:,} households")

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
    Variable(impute_var="ern_val", model=demographics + ["ern_se", "couple_oth_ern_val", "hh_oth_ern_val"],
             parent="ern_yn", modeltype=Variable.ModelType.LightGBM, parameters=quantile_lgbm),
]

#   Interest: any? (int_yn) and how much, with joint accounts shared by couples
df, (v_int_yn, v_int_val) = Variable.two_part(
    df, "int_val", yn_var="int_yn", model=demographics + ["ern_val", "hh_oth_int_val"],
    modeltype=Variable.ModelType.LightGBM, parameters=quantile_lgbm,
)
df, int_draws = Variable.shared_value(df, v_int_val, groups, "couple")
variables += [v_int_yn, *int_draws]

#   SNAP: a household item, on the householder's row with household totals
variables.append(
    Variable(impute_var="hfoodsp", model=["hh_tot_ern_val", "hh_tot_int_val", "hh_n_oth", "gereg"],
             unit="hh", modeltype=Variable.ModelType.Regression, parameters=logit)
)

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
estimates = ["ern_yn", "ern_se", "ern_val", "int_yn", "int_val", "hfoodsp"]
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
