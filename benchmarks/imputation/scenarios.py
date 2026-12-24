"""
The EARNINGS design: what the imputation evaluation runs when only
earnings is missing - missingness mechanisms, imputation models, and the
analyses scored against the population truth.

All three are plain dicts of name -> factory, so adding one is adding an
entry. The imputation model's covariates are population.COVARIATES -
the held-out variables (weeks, hours, firm_size) are never predictors.

A design module (this one, scenarios_work.py) exposes the same names for
run.py/report.py: TARGETS, N_ITERATIONS, MECHANISMS, MODELS, population(),
apply_missingness(), analyze_truth(), analyze_complete(),
analyze_implicates() and REPORT.
"""

from __future__ import annotations

from typing import Callable

import narwhals as nw
import polars as pl

from survey_kit.imputation.evaluation import Missingness
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.variable import Variable
from survey_kit.statistics.adapters import mi_ses_from_statsmodels, statsmodels_adapter
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics

from population import COVARIATES

TARGET = "earn"
TARGETS = [TARGET]
#   One missing variable: nothing to chain, one SRMI iteration is exact
N_ITERATIONS = 1

#   Regression weight column when the sample is weighted (run.py
#       --sampling pps): the base weight of the replicate set
WEIGHT = "w_0"


def population(df_pop: pl.DataFrame) -> pl.DataFrame:
    """The design's population (all reporters, for earnings)."""
    return df_pop


def apply_missingness(mechanism: Missingness, df: pl.DataFrame, seed: int):
    """(df with targets nulled, boolean mask of rows with any target missing)."""
    return mechanism.apply(df, columns=TARGET, seed=seed)

# ---------------------------------------------------------------------------
#   Missingness mechanisms - each a function of (rate, population) so a
#   mechanism can calibrate to population features (empirical strength)
# ---------------------------------------------------------------------------

#   Earnings percentile among earners - U-shaped self-masking puts both
#       tails at higher risk (Bollinger, Hirsch, Hokayem & Ziliak 2019);
#       non-earners get the earners' average score (1/3 for a uniform u)
_earner_percentile = (
    pl.col("earn").rank() - (pl.col("earn") == 0).sum()
) / (pl.col("earn") > 0).sum()

MECHANISMS: dict[str, Callable[[float, pl.DataFrame], Missingness]] = {
    "mcar": lambda rate, pop: Missingness.MCAR(rate=rate, name="mcar"),
    #   Linear in model covariates - every model can represent it
    "mar_linear": lambda rate, pop: Missingness.MAR(
        rate=rate,
        score=(
            0.03 * pl.col("age")
            + 0.3 * pl.col("educ")
            - 0.4 * pl.col("female")
            + 0.6 * (pl.col("lfstat") == 3)
            - 0.3 * pl.col("married")
        ),
        strength=1.0,
        name="mar_linear",
    ),
    #   Model covariates only, but through interactions and a U-shape the
    #       main-effects formula doesn't include - MAR in principle,
    #       misspecified for the parametric models
    "mar_complex": lambda rate, pop: Missingness.MAR(
        rate=rate,
        score=(
            ((pl.col("age") - 40) / 10) ** 2 * (pl.col("educ") >= 4)
            + 2.0 * (pl.col("female") * pl.col("married") * (pl.col("lfstat") == 3))
            + 1.5 * (pl.col("occ").is_in([1, 2]) & (pl.col("age") >= 50))
        ),
        strength=1.5,
        name="mar_complex",
    ),
    #   The real ASEC earnings allocation propensity (logit on the model
    #       covariates), at its own estimated strength
    "mar_empirical": lambda rate, pop: Missingness.MAR(
        rate=rate,
        score=pl.col("empirical_logit"),
        strength=float(pop["empirical_logit"].std()),
        name="mar_empirical",
    ),
    #   Driven by prior-year work, which the imputation model never sees
    "mnar_heldout": lambda rate, pop: Missingness.MNAR(
        rate=rate,
        score=(
            (pl.col("weeks") * pl.col("hours")).log1p()
            + 0.5 * (pl.col("firm_size") == 6)
        ),
        strength=1.0,
        name="mnar_heldout",
    ),
    "mnar_self": lambda rate, pop: Missingness.MNAR(
        rate=rate,
        score=pl.when(pl.col("earn") > 0)
        .then(4 * (_earner_percentile - 0.5) ** 2)
        .otherwise(1 / 3),
        strength=1.0,
        name="mnar_self",
    ),
}

# ---------------------------------------------------------------------------
#   Imputation models: df with TARGET missing -> (df, variables)
# ---------------------------------------------------------------------------
FORMULA = (
    "~1+poly(age,degree=2)+female*C(educ)+C(race)+hispanic+married+C(region)"
    "+C(lfstat)+C(clswkr)+C(occ)+disabled+in_school+noncitizen"
)

#   Census-style hot deck cells, dropped from the right until matched
HOTDECK_CELLS = ["lfstat", "educ", "female", "agegrp", "clswkr", "occ"]


def _two_part(modeltype, parameters, model=None):
    def build(df: pl.DataFrame):
        return Variable.two_part(
            df=df,
            impute_var=TARGET,
            model=COVARIATES if model is None else model,
            modeltype=modeltype,
            parameters=parameters,
        )

    return build


def _hotdeck(df: pl.DataFrame):
    #   One donation gives both zero/nonzero and the amount - two_part
    #       collapses to this for HotDeck anyway
    return df, [
        Variable(
            impute_var=TARGET,
            modeltype=Variable.ModelType.HotDeck,
            parameters=Parameters.HotDeck(model_list=HOTDECK_CELLS, sequential_drop=True),
        )
    ]


MODELS: dict[str, Callable[[pl.DataFrame], tuple]] = {
    "pmm": _two_part(Variable.ModelType.Regression, Parameters.Regression(), model=FORMULA),
    "lightgbm": _two_part(Variable.ModelType.LightGBM, Parameters.LightGBM()),
    "randomforest": _two_part(Variable.ModelType.RandomForest, Parameters.RandomForest()),
    "xgboost": _two_part(Variable.ModelType.XGBoost, Parameters.XGBoost()),
    "catboost": _two_part(Variable.ModelType.CatBoost, Parameters.CatBoost()),
    "hotdeck": _hotdeck,
}

# ---------------------------------------------------------------------------
#   Analyses - estimands scored against the population
# ---------------------------------------------------------------------------
STATISTICS = [
    Statistics(stats=["mean"], columns=["any_earn", "earn"]),
    Statistics(stats=["mean|not0", "q25|not0", "q50|not0", "q90|not0"], columns=["earn"]),
]

#   weeks_grp is held out of the imputation model - estimates by it test
#       whether imputations preserve a relationship the model never saw
BY = {
    "all": [],
    "educ": ["educ"],
    "female": ["female"],
    "agegrp": ["agegrp"],
    "lfstat": ["lfstat"],
    "weeks_grp": ["weeks_grp"],
}

X_EARN = ["age_c", "age_c2", "female", "educ2", "educ3", "educ4", "educ5"]
REGRESSIONS = {
    #   log earnings among earners on model covariates
    "reg_log_earn": dict(y="log_earn", x=X_EARN, earners_only=True),
    #   ... adding a held-out variable (uncongenial for every model)
    "reg_log_earn_weeks": dict(y="log_earn", x=X_EARN + ["weeks_frac"], earners_only=True),
    #   any earnings, with an interaction the pmm formula doesn't have
    "lpm_any_earn": dict(
        y="any_earn",
        x=["age_c", "age_c2", "female", "married", "female_married", "educ4", "educ5"],
        earners_only=False,
    ),
}


def analysis_columns(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """Derived analysis variables, computed after imputation."""
    return (
        nw.from_native(df)
        .lazy()
        .collect()
        .to_polars()
        .with_columns(
            (pl.col("earn") > 0).cast(pl.Float64).alias("any_earn"),
            pl.when(pl.col("earn") > 0).then(pl.col("earn").log()).alias("log_earn"),
            ((pl.col("age") - 40) / 10).alias("age_c"),
            (((pl.col("age") - 40) / 10) ** 2).alias("age_c2"),
            *[(pl.col("educ") == k).cast(pl.Float64).alias(f"educ{k}") for k in [2, 3, 4, 5]],
            (pl.col("female") * pl.col("married")).cast(pl.Float64).alias("female_married"),
            (pl.col("weeks") / 52).alias("weeks_frac"),
            pl.col("weeks")
            .cut([0, 26, 49], labels=["0", "1-26", "27-49", "50-52"])
            .cast(pl.String)
            .alias("weeks_grp"),
        )
    )


def _tag(df_long: pl.DataFrame, analysis: str) -> pl.DataFrame:
    return df_long.with_columns(pl.lit(analysis).alias("analysis"))


def make_analyses(statistics, by, regressions, analysis_columns):
    """
    analyze_truth / analyze_complete / analyze_implicates for one set of
    estimands - each design module builds its own from this.
    """

    def frame(df, spec, weighted):
        if spec["earners_only"]:
            df = df.filter(pl.col("earn") > 0)
        #   (nulls: earnings with 0 weeks or hours, from a model without the skip pattern)
        return df.select([spec["y"]] + spec["x"] + ([WEIGHT] if weighted else [])).drop_nulls()

    def analyze_truth(df_pop: pl.DataFrame) -> pl.DataFrame:
        """Population values of every estimand (no SEs, unweighted)."""
        df = analysis_columns(df_pop)
        parts = [
            _tag(StatCalculator(df, statistics=statistics, by=by, display=False).to_long(), "stats")
        ]
        for name, spec in regressions.items():
            fit = statsmodels_adapter(frame(df, spec, False), y=spec["y"], x=spec["x"])
            parts.append(_tag(fit.to_long(), name))
        return pl.concat(parts, how="diagonal")

    def analyze_complete(
        df: pl.DataFrame, replicates: Replicates, weighted: bool = False
    ) -> pl.DataFrame:
        """
        One dataset with no missing values (the full sample, or the
        complete cases): bootstrap SEs for the statistics, HC3 for the
        regressions (WLS on the base weight when weighted). df must
        already carry the replicate weight columns.
        """
        df = analysis_columns(df)
        parts = [
            _tag(
                StatCalculator(
                    df, statistics=statistics, by=by, replicates=replicates, display=False
                ).to_long(),
                "stats",
            )
        ]
        for name, spec in regressions.items():
            fit = statsmodels_adapter(
                frame(df, spec, weighted),
                y=spec["y"],
                x=spec["x"],
                weight=WEIGHT if weighted else None,
            )
            parts.append(_tag(fit.to_long(), name))
        return pl.concat(parts, how="diagonal")

    def analyze_implicates(
        implicates: list,
        df_weights: pl.DataFrame,
        replicates: Replicates,
        weighted: bool = False,
    ) -> pl.DataFrame:
        """Rubin's-rules estimates from the imputed datasets."""
        frames = [analysis_columns(imp) for imp in implicates]
        mi = mi_ses_from_function(
            delegate=StatCalculator,
            df_implicates=frames,
            df_noimputes=df_weights,
            index=["id"],
            arguments=dict(statistics=statistics, by=by, replicates=replicates, display=False),
            join_on=["Variable"],
            round_output=False,
        )
        parts = [_tag(mi.to_long(), "stats")]
        if weighted:
            frames = [
                f.drop(WEIGHT, strict=False).join(
                    df_weights.select("id", WEIGHT), on="id", how="left"
                )
                for f in frames
            ]
        for name, spec in regressions.items():
            mi = mi_ses_from_statsmodels(
                df_implicates=[frame(f, spec, weighted) for f in frames],
                y=spec["y"],
                x=spec["x"],
                weight=WEIGHT if weighted else None,
                round_output=False,
            )
            parts.append(_tag(mi.to_long(), name))
        return pl.concat(parts, how="diagonal")

    return analyze_truth, analyze_complete, analyze_implicates


analyze_truth, analyze_complete, analyze_implicates = make_analyses(
    STATISTICS, BY, REGRESSIONS, analysis_columns
)

#   What report.py scores and headlines for this design. Estimands
#       involving weeks worked aren't scored: weeks is held out of the
#       imputation models (it drives mnar_heldout), so they'd measure
#       that omission for every model alike, not differences between
#       models.
REPORT = dict(
    by_covariates=["educ", "female", "agegrp", "lfstat"],
    held_out_by=["weeks_grp"],
    held_out_analyses=["reg_log_earn_weeks"],
    headlines=[
        ("stats", "any_earn", "mean", "share with earnings"),
        ("stats", "earn", "mean", "mean earnings"),
        ("stats", "earn", "mean (not 0)", "mean | earner"),
        ("stats", "earn", "q90 (not 0)", "p90 | earner"),
        ("lpm_any_earn", "female_married", "estimate", "any earn ~ female x married"),
    ],
)

