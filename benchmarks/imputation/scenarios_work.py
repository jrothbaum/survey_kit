"""
The WORK design: earnings, weeks worked and usual weekly hours missing
together, imputed as a chained SRMI block.

What it adds to the earnings design (scenarios.py):
    - several variables missing at once, so SRMI's chaining matters: a
      variable imputed early in an iteration is a predictor of the ones
      after it, and the first iteration starts with the later ones still
      missing (N_ITERATIONS iterations)
    - a bounded count (weeks, 1-52, heaped at 52) and a bounded, heaped
      continuous variable (hours, heaped at 40) besides earnings
    - richer predictors: state (51 levels), detailed occupation (24
      codes), log other-household earnings (continuous), household size
    - estimands on the relationships BETWEEN imputed variables (earnings
      by weeks group, hourly wage, log earnings on log weeks and hours) -
      congenial here, since each target is a predictor of the others

Population: population.py's work_reported rows (weeks and hours reported
too, and earnings > 0 exactly when weeks > 0 and hours > 0).

Missingness: the mechanism (shared with the earnings design, except
mnar_heldout) picks the rows missing earnings. Half of those also miss
weeks and hours (whole-block nonresponse); separately, weeks and hours
are each missing completely at random on 5% of all rows (item
nonresponse). A row missing all three has unknown work status.

Imputation: "worked" (earnings, weeks, hours > 0) is one shared y/n,
imputed once from the covariates alone - never from the targets, which
determine it - then each target is imputed among workers, in the order
weeks, hours, earnings, each with the other two as predictors.
"""

from __future__ import annotations

from typing import Callable

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation.evaluation import Missingness
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.variable import Variable
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

from mice_models import mice_model
from population import CATEGORICAL, COVARIATES
from scenarios import HOTDECK_CELLS
from scenarios import MECHANISMS as _EARNINGS_MECHANISMS
from scenarios import X_EARN, make_analyses
from scenarios import analysis_columns as _earnings_columns

TARGETS = ["weeks", "hours", "earn"]
WORKED = "worked"
#   Several variables missing together: chained, so iterate
N_ITERATIONS = 5

#   Shares of the missing-earnings rows that also miss weeks and hours
#       (block), and of all rows missing weeks / hours alone (item)
BLOCK_SHARE = 0.5
ITEM_RATE = 0.05
#   Mechanisms whose name ends with this hide earnings alone
EARN_ONLY = "_earn_only"

#   region is a function of state, occ of dtocc
COVARIATES_WORK = [c for c in COVARIATES if c not in ("region", "occ")] + [
    "state",
    "dtocc",
    "log_hh_other_earn",
    "hh_size",
]
FORMULA_WORK = (
    "~1+poly(age,degree=2)+female*C(educ)+C(race)+hispanic+married+C(state)"
    "+C(lfstat)+C(clswkr)+C(dtocc)+disabled+in_school+noncitizen"
    "+log_hh_other_earn+hh_size"
)

#   Census-style cells for the hot deck: weeks from the earnings design's
#       cells; hours and earnings also by the current work pattern
WEEKS_CELL = "weeks_cell"
HOURS_CELL = "hours_cell"
HOTDECK_WORK_CELLS = {
    "weeks": HOTDECK_CELLS,
    "hours": [WEEKS_CELL, "clswkr", "female", "occ", "educ", "agegrp", "lfstat"],
    "earn": [WEEKS_CELL, HOURS_CELL, "educ", "female", "occ", "agegrp", "clswkr", "lfstat"],
}


def population(df_pop: pl.DataFrame) -> pl.DataFrame:
    return df_pop.filter(pl.col("work_reported"))


# ---------------------------------------------------------------------------
#   Missingness
# ---------------------------------------------------------------------------
MECHANISMS: dict[str, Callable[[float, pl.DataFrame], Missingness]] = {
    **{k: v for k, v in _EARNINGS_MECHANISMS.items() if k != "mnar_heldout"},
    #   weeks and hours are predictors here, so the earnings design's
    #       held-out score would be MAR wherever they're observed - use
    #       variables no model sees instead
    "mnar_heldout": lambda rate, pop: Missingness.MNAR(
        rate=rate,
        score=(pl.col("firm_size") == 6).cast(pl.Float64) + pl.col("penplan"),
        strength=1.0,
        name="mnar_heldout",
    ),
}


def _cells(weeks: pl.Expr, hours: pl.Expr) -> list[pl.Expr]:
    return [
        weeks.cut([0, 26, 49], labels=["0", "1-26", "27-49", "50-52"])
        .cast(pl.String)
        .alias(WEEKS_CELL),
        hours.cut([0, 34, 40], labels=["0", "1-34", "35-40", "41+"])
        .cast(pl.String)
        .alias(HOURS_CELL),
    ]


def apply_missingness(mechanism: Missingness, df: pl.DataFrame, seed: int):
    """
    (df with the targets nulled per the module docstring, plus the
    worked y/n and hot deck cells; boolean mask of rows with any target
    missing).
    """
    miss_earn = mechanism.draw(df, seed=seed)
    set_seed(seed)
    u = RandomNumberGenerator().uniform(size=(df.height, 3))
    #   (weeks and hours stay observed under an EARN_ONLY mechanism)
    earn_only = mechanism.name.endswith(EARN_ONLY)
    block = miss_earn & (u[:, 0] < BLOCK_SHARE) & (not earn_only)
    miss_weeks = block | ((u[:, 1] < ITEM_RATE) & (not earn_only))
    miss_hours = block | ((u[:, 2] < ITEM_RATE) & (not earn_only))

    def null_where(column: str, mask: np.ndarray) -> pl.Expr:
        return (
            pl.when(pl.Series(mask, dtype=pl.Boolean))
            .then(None)
            .otherwise(pl.col(column))
            .alias(column)
        )

    df_missing = (
        df.with_columns(
            null_where("earn", miss_earn),
            null_where("weeks", miss_weeks).cast(pl.Float64),
            null_where("hours", miss_hours).cast(pl.Float64),
        )
        .with_columns(
            #   Known from any observed target (they agree in the
            #       population), unknown only if all three are missing
            pl.coalesce(
                pl.col("earn") > 0, pl.col("weeks") > 0, pl.col("hours") > 0
            ).alias(WORKED),
            *_cells(pl.col("weeks"), pl.col("hours")),
        )
    )
    return df_missing, miss_earn | miss_weeks | miss_hours


# ---------------------------------------------------------------------------
#   Imputation models
# ---------------------------------------------------------------------------
def _block(
    modeltype,
    parameters_for: Callable[[str], dict],
    model_for: Callable[[str], object],
    yn_model,
    yn_parameters: dict | None = None,
):
    """
    [worked y/n, weeks, hours, earn] - every target through
    Variable.two_part with the shared WORKED y/n.
    """

    def build(df: pl.DataFrame):
        #   The first call resolves WORKED's own missing rows (a y/n
        #       variable, fit on yn_model only; none if it's all observed) ...
        df, (*yn_variable, earn_variable) = Variable.two_part(
            df=df,
            impute_var="earn",
            model=model_for("earn"),
            modeltype=modeltype,
            parameters=parameters_for("earn"),
            yn_var=WORKED,
            yn_model=yn_model,
            yn_modeltype=None if yn_parameters is None else modeltype,
            yn_parameters=yn_parameters,
        )
        #   ... the others only need their value variable: two_part
        #       returns just that when the y/n is fully observed, so pass
        #       it a copy where WORKED is (the copy isn't used further)
        df_resolved = df.with_columns(pl.col(WORKED).fill_null(False))
        variables = {"earn": earn_variable}
        for target in ["weeks", "hours"]:
            _, (variables[target],) = Variable.two_part(
                df=df_resolved,
                impute_var=target,
                model=model_for(target),
                modeltype=modeltype,
                parameters=parameters_for(target),
                yn_var=WORKED,
            )
        return df, yn_variable + [variables[t] for t in TARGETS]

    return build


def _others(target: str) -> list[str]:
    return [t for t in TARGETS if t != target]


def _ml(modeltype, parameters):
    return _block(
        modeltype,
        parameters_for=lambda target: parameters,
        model_for=lambda target: COVARIATES_WORK + _others(target),
        yn_model=COVARIATES_WORK,
    )


def _hotdeck(df: pl.DataFrame):
    build = _block(
        Variable.ModelType.HotDeck,
        parameters_for=lambda target: Parameters.HotDeck(
            model_list=HOTDECK_WORK_CELLS[target], sequential_drop=True
        ),
        model_for=lambda target: [],
        yn_model=[],
        #   y/n cells: the work pattern is unknown wherever y/n is missing
        yn_parameters=Parameters.HotDeck(model_list=HOTDECK_CELLS, sequential_drop=True),
    )
    df, variables = build(df)
    #   Refresh a target's cell right after it's imputed, so the targets
    #       after it are matched on this iteration's values
    refresh = {
        "weeks": _nw_cut(nw.col("weeks"), [0, 26, 49], ["0", "1-26", "27-49", "50-52"], WEEKS_CELL),
        "hours": _nw_cut(nw.col("hours"), [0, 34, 40], ["0", "1-34", "35-40", "41+"], HOURS_CELL),
    }
    for variable in variables:
        if variable.impute_var in refresh:
            variable.transforms.post.append(
                Variable.PrePost.NarwhalsExpression(refresh[variable.impute_var])
            )
    return df, variables


def _nw_cut(x: nw.Expr, breaks: list[float], labels: list[str], name: str) -> nw.Expr:
    """Right-closed cut, matching _cells() - in narwhals for the transform hooks."""
    expr = nw.when(x.is_null()).then(nw.lit(None, dtype=nw.String))
    for upper, label in zip(breaks, labels):
        expr = expr.when(x <= upper).then(nw.lit(label))
    return expr.otherwise(nw.lit(labels[-1])).alias(name)


MODELS: dict[str, Callable[[pl.DataFrame], tuple]] = {
    "pmm": _block(
        Variable.ModelType.Regression,
        parameters_for=lambda target: Parameters.Regression(),
        model_for=lambda target: FORMULA_WORK + "".join(f"+{t}" for t in _others(target)),
        yn_model=FORMULA_WORK,
    ),
    "lightgbm": _ml(Variable.ModelType.LightGBM, Parameters.LightGBM()),
    "randomforest": _ml(Variable.ModelType.RandomForest, Parameters.RandomForest()),
    "xgboost": _ml(Variable.ModelType.XGBoost, Parameters.XGBoost()),
    "catboost": _ml(Variable.ModelType.CatBoost, Parameters.CatBoost()),
    "hotdeck": _hotdeck,
}



def _logged(build: Callable[[pl.DataFrame], tuple]) -> Callable[[pl.DataFrame], tuple]:
    """
    build, on the log scale: every target is replaced by log(1 + x)
    (non-workers' 0 stays 0), so the models fit and match on log
    earnings, weeks and hours, and each is a log predictor of the others.
    log(1 + x), not log(x): a worker's 1 week or $1 would be log 0, which
    two_part reads as a stale "no" value and nulls. Donors still give
    observed values. At the end of each implicate, workers' values go
    back to levels (rounded, so 52 weeks is exactly 52 again for the
    full-year cutoffs).
    """

    def logged(df: pl.DataFrame):
        df = df.with_columns(
            pl.col(t).log1p().alias(t) for t in TARGETS
        )
        df, variables = build(df)
        decimals = {"weeks": 0, "hours": 0, "earn": 2}
        variables[-1].transforms.post_finalize.append(
            Variable.PrePost.NarwhalsExpression(
                [
                    nw.when(nw.col(WORKED))
                    .then((nw.col(t).exp() - 1).round(decimals[t]))
                    .otherwise(nw.col(t))
                    .alias(t)
                    for t in TARGETS
                ]
            )
        )
        return df, variables

    return logged


QUANTILES = [0.1, 0.25, 0.5, 0.75, 0.9]

#   Extra variants (not in the default model list: --models to add)
MODELS_EXTRA = {
    "pmm_log": _logged(MODELS["pmm"]),
    "lightgbm_log": _logged(MODELS["lightgbm"]),
    #   One LightGBM quantile regression per quantile; a recipient's rank is
    #       a draw interpolated between its predicted quantiles, and it gets
    #       an observed donor's value at that rank. (error=Random, keeping
    #       the draw itself, isn't usable here: the tails beyond 0.1/0.9 are
    #       unbounded Gaussian, so it draws negative weeks and earnings.)
    "lightgbm_q": _ml(Variable.ModelType.LightGBM, Parameters.LightGBM(quantiles=QUANTILES)),
    #   Donors' predictions out-of-fold, like recipients' - in-sample donor
    #       predictions are overfit relative to recipients'
    "lightgbm_cv": _ml(Variable.ModelType.LightGBM, Parameters.LightGBM(cv_folds=5)),
    #   Gamma objective (log link): multiplicative effects like a log model,
    #       but fit to the mean in levels. Every target is positive among
    #       workers, and two_part's y/n still gets the binary objective
    "lightgbm_gamma": _ml(
        Variable.ModelType.LightGBM, Parameters.LightGBM(parameters={"objective": "gamma"})
    ),
    #   Faster random forest candidates: a third of the predictors per
    #       split (Breiman's regression default; scikit-learn's is all of
    #       them), and also half the rows per tree with 5+ rows per leaf
    "rf_mf": _ml(
        Variable.ModelType.RandomForest,
        Parameters.RandomForest(parameters={"max_features": 1 / 3}),
    ),
    "rf_fast": _ml(
        Variable.ModelType.RandomForest,
        Parameters.RandomForest(
            parameters={"max_features": 1 / 3, "max_samples": 0.5, "min_samples_leaf": 5}
        ),
    ),
}
#   The same random forests under other names, to keep results from runs
#       where survey-kit[sklearnex] was installed (Intel's forests are used
#       automatically then) apart from scikit-learn's
MODELS_EXTRA["randomforest_x"] = MODELS["randomforest"]
MODELS_EXTRA["rf_fast_x"] = MODELS_EXTRA["rf_fast"]

#   R's mice (--models to add): run outside SRMI, on the same data
MODELS_EXTERNAL = {
    f"mice_{variant}": mice_model(
        variant,
        targets=TARGETS,
        covariates=COVARIATES_WORK,
        factors=[c for c in CATEGORICAL if c in COVARIATES_WORK] + ["state", "dtocc"],
        formula=(
            #   Not poly(age, 2): its columns shrink with the sample, and mice drops predictors with
            #       a variance under 1e-4 (both of them, with 50,000 people)
            "age + I((age - 45)^2) + female * educ + race + hispanic + married + state + lfstat + clswkr + dtocc"
            " + disabled + in_school + noncitizen + log_hh_other_earn + hh_size"
        ),
    )
    for variant in ["default", "rf", "expert"]
}

# ---------------------------------------------------------------------------
#   Analyses
# ---------------------------------------------------------------------------
STATISTICS = [
    Statistics(stats=["mean"], columns=["any_earn", "earn", "weeks", "hours", "fyft"]),
    Statistics(
        stats=["mean|not0", "q50|not0", "q90|not0"], columns=["earn", "weeks", "hours", "wage"]
    ),
]

#   Every by-variable is in the imputation model (weeks_grp: an imputed
#       target, so these test relationships between imputed variables)
BY = {
    "all": [],
    "educ": ["educ"],
    "female": ["female"],
    "agegrp": ["agegrp"],
    "lfstat": ["lfstat"],
    "weeks_grp": ["weeks_grp"],
}

REGRESSIONS = {
    #   log earnings on covariates and the other two imputed targets
    "reg_log_earn": dict(
        y="log_earn", x=X_EARN + ["log_weeks", "log_hours"], earners_only=True
    ),
    "reg_log_hours": dict(y="log_hours", x=X_EARN + ["log_weeks"], earners_only=True),
    #   full-year full-time, with an interaction no model is given
    "lpm_fyft": dict(
        y="fyft",
        x=["age_c", "age_c2", "female", "married", "female_married", "educ4", "educ5"],
        earners_only=False,
    ),
}


def analysis_columns(df) -> pl.DataFrame:
    worked = pl.col("weeks") > 0
    #   Widen first: SRMI's implicates come back with compact integer
    #       dtypes (weeks and hours Int8), and weeks * hours would wrap
    return _earnings_columns(df).with_columns(
        pl.col("earn", "weeks", "hours").cast(pl.Int64)
    ).with_columns(
        pl.when(worked).then(pl.col("weeks").log()).alias("log_weeks"),
        pl.when(pl.col("hours") > 0).then(pl.col("hours").log()).alias("log_hours"),
        #   (a model without the skip pattern can impute weeks and no hours)
        pl.when(worked & (pl.col("hours") > 0))
        .then(pl.col("earn") / (pl.col("weeks") * pl.col("hours")))
        .otherwise(0.0)
        .alias("wage"),
        ((pl.col("weeks") >= 50) & (pl.col("hours") >= 35)).cast(pl.Float64).alias("fyft"),
    )


analyze_truth, analyze_complete, analyze_implicates = make_analyses(
    STATISTICS, BY, REGRESSIONS, analysis_columns
)

REPORT = dict(
    by_covariates=["educ", "female", "agegrp", "lfstat"],
    #   by an imputed target - its own family
    by_targets=["weeks_grp"],
    held_out_by=[],
    held_out_analyses=[],
    headlines=[
        ("stats", "earn", "mean", "mean earnings"),
        ("stats", "weeks", "mean (not 0)", "weeks | worker"),
        ("stats", "hours", "mean (not 0)", "hours | worker"),
        ("stats", "wage", "q50 (not 0)", "median wage"),
        ("reg_log_earn", "log_weeks", "estimate", "log earn ~ log weeks"),
        ("reg_log_earn", "log_hours", "estimate", "log earn ~ log hours"),
    ],
)
