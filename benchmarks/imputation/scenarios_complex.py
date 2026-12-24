"""
The COMPLEX designs: the work design (scenarios_work.py) with nobody writing
interactions into a model - what you get from listing the predictors.

    complex_real  the population's real earnings
    complex       the same earnings, with strong interactions added (INTERACTIONS)

Both are scored on what interactions change: earnings by pairs of covariates,
and a regression with interaction terms. The comparison between the two says
whether a difference between methods needs more complexity than the CPS has.

mice_main and pmm_main handle the skip pattern (work status first, then the
amounts for workers only) and have every predictor as a main effect, with
codes as categories. mice_rf is mice's own random forests, on the data as is.
"""

from __future__ import annotations

import polars as pl

import scenarios_work as work
from mice_models import mice_model
from population import CATEGORICAL
from scenarios import make_analyses
from scenarios_work import (  # noqa: F401 (part of the design)
    COVARIATES_WORK,
    MECHANISMS,
    N_ITERATIONS,
    TARGETS,
    apply_missingness,
)
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.variable import Variable

c = pl.col
DEGREE = c("educ") >= 4
PROFESSIONAL = c("occ").is_in([1, 2])
SELF_EMPLOYED = c("clswkr").is_in([5, 6])

#   Added to log earnings
INTERACTIONS = (
    #   A degree pays off with age, in professional and management jobs only
    0.9 * (DEGREE & PROFESSIONAL) * ((c("age") - 25) / 30).clip(0, 1)
    - 0.6 * ((c("female") == 1) & (c("married") == 1) & c("age").is_between(30, 49))
    + pl.when(SELF_EMPLOYED).then(pl.when(DEGREE).then(0.6).otherwise(-0.6)).otherwise(0.0)
    + 0.5 * ((c("noncitizen") == 1) & DEGREE)
)


def population_real(df_pop: pl.DataFrame) -> pl.DataFrame:
    return work.population(df_pop)


def population(df_pop: pl.DataFrame) -> pl.DataFrame:
    #   (at least $1, so a worker still has earnings)
    earn = (c("earn") * INTERACTIONS.exp()).round(0).clip(lower_bound=1)
    return population_real(df_pop).with_columns(pl.when(c("earn") > 0).then(earn).otherwise(0.0).alias("earn"))


FACTORS = [v for v in CATEGORICAL if v in COVARIATES_WORK] + ["state", "dtocc"]
_FORMULA = "~1+" + "+".join(f"C({v})" if v in FACTORS else v for v in COVARIATES_WORK)

MODELS = {
    "lightgbm": work.MODELS["lightgbm"],
    "pmm_main": work._block(
        Variable.ModelType.Regression,
        parameters_for=lambda target: Parameters.Regression(),
        model_for=lambda target: _FORMULA + "".join(f"+{t}" for t in work._others(target)),
        yn_model=_FORMULA,
    ),
}
MODELS_EXTRA = {
    #   Settings searched for each variable (20 trials), rather than set by the number of donors
    "lightgbm_tuned": work._ml(Variable.ModelType.LightGBM, Parameters.LightGBM(tune=True)),
}
_mice = dict(targets=TARGETS, covariates=COVARIATES_WORK, factors=FACTORS, formula=" + ".join(COVARIATES_WORK))
MODELS_EXTERNAL = {"mice_main": mice_model("expert", **_mice), "mice_rf": mice_model("rf", **_mice)}

PAIRS = ["educ_age", "educ_female", "educ_professional", "married_female"]
BY = {**work.BY, **{pair: [pair] for pair in PAIRS}}
REGRESSIONS = {
    **work.REGRESSIONS,
    "reg_interactions": dict(
        y="log_earn",
        x=["age_c", "age_c2", "female", "married", "female_married", "degree", "professional", "degree_professional"],
        earners_only=True,
    ),
}


def analysis_columns(df) -> pl.DataFrame:
    def pair(name: str, first: pl.Expr, second: pl.Expr) -> pl.Expr:
        return pl.format("{}_{}", first.cast(pl.Int64), second.cast(pl.Int64)).alias(name)

    return work.analysis_columns(df).with_columns(
        DEGREE.cast(pl.Float64).alias("degree"),
        PROFESSIONAL.cast(pl.Float64).alias("professional"),
        (DEGREE & PROFESSIONAL).cast(pl.Float64).alias("degree_professional"),
        pair("educ_age", c("educ"), c("agegrp")),
        pair("educ_female", c("educ"), c("female")),
        pair("educ_professional", c("educ"), PROFESSIONAL),
        pair("married_female", c("married"), c("female")),
    )


analyze_truth, analyze_complete, analyze_implicates = make_analyses(work.STATISTICS, BY, REGRESSIONS, analysis_columns)

REPORT = {**work.REPORT, "by_covariates": work.REPORT["by_covariates"] + PAIRS}
