"""
A household survey, end to end: a synthetic file shaped like the CPS ASEC
(households of adults, spouse pointers, an earnings block, interest, SNAP,
replicate weights), imputed with SRMI, then estimates with standard errors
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
from survey_kit.utilities.random import RandomData
from survey_kit import logger, config

c = pl.col

# %%
# The "true" survey: one row per adult (ASEC-style names: h_seq household,
#   a_lineno line, a_spouse the spouse's line, a_age, a_sex, a_hga education)
couple_both = (c("a_spouse") > 0) & (c("int_yn").cast(pl.Int8).sum().over("h_seq") >= 2)
rd = (
    RandomData.households(
        n_households=4_000, seed=20261221, spouse_share=0.55, others=(0, 2), others_share=0.3,
        hh_id="h_seq", line="a_lineno", spouse="a_spouse",
    )
    .integer("a_age", 25, 84)
    .integer("age_young", 18, 29)
    .integer("a_sex", 1, 2)
    .integer("a_hga", 1, 4)
    .integer("gereg", 1, 4, by="h_seq")
    .normal("hh_skill", sd=0.4, by="h_seq")
    .bernoulli("joint", 0.6, by="h_seq")
    .bernoulli("snap_anyway", 0.04, by="h_seq")
    .with_columns(
        #   Householder and spouse are adults; other members are young adults
        a_age=pl.when(c("a_lineno") <= 2).then("a_age").otherwise("age_young"),
        #   Spouses have the opposite sex of the householder
        a_sex=pl.when((c("a_lineno") == 2) & (c("a_spouse") > 0))
        .then(3 - c("a_sex").first().over("h_seq"))
        .otherwise("a_sex"),
    )
    .normal("skill", mean=0.4 * c("a_hga") + c("hh_skill"))
    #   The earnings block: worked? self-employed? earnings
    .normal("ern_yn", mean=c("skill") - 0.05 * (c("a_age") - 60).clip(0))
    .bernoulli("ern_se", p=0.1 + 0.05 * (c("a_age") > 50).cast(pl.Float64))
    .normal("ern_val", mean=10.2 + 0.35 * c("skill"), sd=(0.25 + 0.25 * c("ern_se").cast(pl.Float64)).sqrt())
    #   Interest: any? how much? Couples who both have it often share one account
    .normal("int_yn", mean=0.5 * c("skill") + 0.02 * (c("a_age") - 50))
    .np_distribution("int_val", "lognormal", mean=5.5 + 0.5 * c("skill"), sigma=1.0)
    .with_columns(
        ern_yn=c("ern_yn") > 0.3,
        ern_se=(c("ern_yn") > 0.3) & c("ern_se"),
        ern_val=pl.when(c("ern_yn") > 0.3).then(c("ern_val").exp().round()).otherwise(0.0),
        int_yn=c("int_yn") > 0.4,
        int_val=c("int_val").round(),
    )
    .with_columns(
        int_val=pl.when(~c("int_yn")).then(0.0)
        .when(couple_both & c("joint"))
        .then(c("int_val").filter(c("a_lineno") == 1).first().over("h_seq"))
        .otherwise(c("int_val")),
        #   SNAP: one answer per household
        hfoodsp=(c("ern_val").sum().over("h_seq") / c("h_seq").count().over("h_seq") < 15_000)
        | c("snap_anyway"),
    )
    .drop("age_young", "hh_skill", "skill", "joint", "snap_anyway")
)

#   Weights: a base weight and 40 household-level bootstrap replicates
#       (the ASEC has marsupwt and 160 replicate weights)
n_reps = 40
rd.float("repwt_0", 800, 3_000, by="h_seq")
for r in range(1, n_reps + 1):
    rd.np_distribution(f"repwt_{r}", "exponential", by="h_seq")
rd.with_columns(*[c(f"repwt_{r}") * c("repwt_0") for r in range(1, n_reps + 1)])

# %%
# Nonresponse: a quarter of people skip the earnings block, a fifth skip
#   interest, a fifth of households skip SNAP
rd.missing(["ern_yn", "ern_se", "ern_val"], 0.25, together=True)
rd.missing(["int_yn", "int_val"], 0.2, together=True)
rd.missing("hfoodsp", 0.2, by="h_seq")
df = rd.to_df(compress=False)
truth = rd.to_df(compress=False, missing=False)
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
