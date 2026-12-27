"""
The CATEGORIES design: the work design (scenarios_work.py) with education
(5 levels, in order) and occupation (about 525 codes, without one) missing
as well, all imputed together.

Occupation is the longest job last year, so everyone who worked has one and
nobody else does. The current job's occupation isn't a predictor here: it
usually is the same one.

Missingness: education is missing completely at random for EDUC_RATE of
people. The mechanism picks the rows missing earnings, except among people
missing education, where it's completely at random too - it can depend on
education, and then wouldn't be missing at random. The block is skipped as
in the work design, now with occupation, which is also missing on its own
for OCC_RATE of people.

Imputation is through srmi.add(), as a user would. The models differ in how
they treat the two categories, and all use LightGBM for the rest:

    lightgbm      the defaults: OrderedCategorical and Multinomial
    groups        the defaults, with group_levels= for occupation and its
                  major group in the models for education and earnings
    steps         in steps: one for each level of education, and the major
                  group of occupation
    steps_within  the same, and then another model within each group
    as_numbers    both as if they were amounts, to see what that costs

Scored on the shares of people in each category, earnings by category,
who's in each occupation group, and regressions with both.
"""

from __future__ import annotations

import numpy as np
import polars as pl

import scenarios_work as work
from mice_models import mice_model
from population import CATEGORICAL
from scenarios import X_EARN, make_analyses
from scenarios_work import MECHANISMS as _WORK_MECHANISMS
from scenarios_work import N_ITERATIONS, WORKED  # noqa: F401 (part of the design)
from survey_kit.imputation.evaluation import Missingness
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

c = pl.col
TARGETS = ["educ", "weeks", "hours", "occupation", "earn"]
EDUC_RATE = 0.15
OCC_RATE = 0.10

COVARIATES_CATEGORIES = [v for v in work.COVARIATES_WORK if v not in ("educ", "dtocc")]
UNORDERED = [v for v in CATEGORICAL if v in COVARIATES_CATEGORIES] + ["state"]

#   The largest occupations are scored on their own, the rest in their group
N_LARGEST = 20
_codes: dict[str, dict | list] = {}


def population(df_pop: pl.DataFrame) -> pl.DataFrame:
    df = df_pop.filter("categories_reported")
    workers = df.filter(c("occupation") > 0)
    _codes["group"] = dict(df.select("occupation", "occ_group").unique().sort("occupation").iter_rows())
    _codes["groups"] = sorted(set(_codes["group"].values()) - {0})
    largest = workers.group_by("occupation").len().sort("len", "occupation", descending=[True, False])
    _codes["largest"] = largest["occupation"].head(N_LARGEST).to_list()
    return df


def _group(occupation: pl.Expr) -> pl.Expr:
    return occupation.replace_strict(_codes["group"], return_dtype=pl.Int64)


MECHANISMS = {
    **{name: _WORK_MECHANISMS[name] for name in ["mcar", "mar_linear", "mnar_self"]},
    #   Without the current job's occupation, which isn't in the models
    "mar_complex": lambda rate, pop: Missingness.MAR(
        rate=rate,
        score=((c("age") - 40) / 10) ** 2 * (c("educ") >= 4)
        + 2.0 * (c("female") * c("married") * (c("lfstat") == 3)),
        strength=1.5,
        name="mar_complex",
    ),
}


def apply_missingness(mechanism: Missingness, df: pl.DataFrame, seed: int):
    """(df with the targets nulled per the module docstring, mask of rows with any missing)."""
    miss_earn = mechanism.draw(df, seed=seed)
    set_seed(seed)
    u = RandomNumberGenerator().uniform(size=(df.height, 6))
    miss_educ = u[:, 0] < EDUC_RATE
    miss_earn = np.where(miss_educ, u[:, 1] < mechanism.rate, miss_earn)
    block = miss_earn & (u[:, 2] < work.BLOCK_SHARE)
    masks = dict(
        educ=miss_educ,
        weeks=block | (u[:, 3] < work.ITEM_RATE),
        hours=block | (u[:, 4] < work.ITEM_RATE),
        occupation=block | (u[:, 5] < OCC_RATE),
        earn=miss_earn,
    )
    df_missing = df.with_columns(
        pl.when(pl.Series(mask)).then(None).otherwise(c(name)).alias(name) for name, mask in masks.items()
    ).with_columns(
        #   Known from any of the answers
        pl.coalesce(c(name) > 0 for name in ["earn", "weeks", "hours", "occupation"]).alias(WORKED)
    )
    keep = ["id", *COVARIATES_CATEGORIES, *TARGETS, WORKED]
    weight = [name for name in ["design_weight"] if name in df.columns]
    return df_missing.select(*keep, "agegrp", *weight), np.logical_or.reduce(list(masks.values()))


def _model(categories: bool = True, steps: bool = False, split_within: bool = False, groups: bool = False):
    levels = ["occ_group", "occupation"] if groups else None

    def build(df: pl.DataFrame):
        if groups:
            df = df.with_columns(_group(c("occupation")).alias("occ_group"))

        def add(srmi):
            if steps:
                in_steps = [c("educ") >= level for level in [2, 3, 4, 5]]
                srmi.add_category("educ", steps=in_steps)
            else:
                srmi.add("educ", group_levels=levels)
            srmi.add(WORKED)
            for name in ["weeks", "hours"]:
                srmi.add(name, universe=WORKED)
            if steps:
                srmi.add_category(
                    "occupation",
                    universe=WORKED,
                    no_value=0,
                    steps=[_group(c("occupation"))],
                    split_within=split_within,
                )
            else:
                srmi.add("occupation", universe=WORKED, no_value=0)
            srmi.add("earn", universe=WORKED, group_levels=levels)

        settings = dict(
            index=["id"],
            predictors=COVARIATES_CATEGORIES,
            categorical=UNORDERED + (["occupation"] if categories else []),
            ordered=["educ"] if categories else None,
        )
        return df, add, settings

    return build


MODELS = {
    "lightgbm": _model(),
    "groups": _model(groups=True),
    "steps": _model(steps=True),
    "as_numbers": _model(categories=False),
}
MODELS_EXTRA = {"steps_within": _model(steps=True, split_within=True)}

_CATEGORIES = ["educ", "occupation"]
_mice_rf = mice_model(
    "rf", targets=TARGETS, covariates=COVARIATES_CATEGORIES, factors=UNORDERED + _CATEGORIES, formula=""
)


def _mice(df: pl.DataFrame, m: int, maxit: int, seed: int) -> list[pl.DataFrame]:
    #   (R's factors come back as text)
    return [d.with_columns(c(_CATEGORIES).cast(pl.String).cast(pl.Int64)) for d in _mice_rf(df, m, maxit, seed)]


#   mice's own multinomial logit (polyreg) can't be fit to this many occupations
MODELS_EXTERNAL = {"mice_rf": _mice}

# ---------------------------------------------------------------------------
#   Analyses
# ---------------------------------------------------------------------------
EDUC_SHARES = [f"educ{level}" for level in [1, 2, 3, 4, 5]]


def analysis_columns(df) -> pl.DataFrame:
    df = work.analysis_columns(df).with_columns(c("educ", "occupation").cast(pl.Int64))
    return df.with_columns(_group(c("occupation")).alias("occ_group")).with_columns(
        (c("educ") == 1).cast(pl.Float64).alias("educ1"),
        (c("educ") >= 4).cast(pl.Float64).alias("degree"),
        c("occ_group").is_between(1, 10).cast(pl.Float64).alias("professional"),
        *[(c("occ_group") == g).cast(pl.Float64).alias(f"group{g}") for g in _codes["groups"]],
        *[(c("occupation") == o).cast(pl.Float64).alias(f"occ{o}") for o in _codes["largest"]],
    )


def _analyses():
    """Each with its own statistics: the shares overall, and the rest by category as well."""
    groups = [f"group{g}" for g in _codes["groups"]]
    shares = EDUC_SHARES + groups + [f"occ{o}" for o in _codes["largest"]]
    #   (the largest group is the one the others are compared with)
    x_groups = [g for g in groups if g != "group1"]
    amounts = Statistics(stats=["mean|not0", "q50|not0"], columns=["earn", "weeks", "hours"])
    who = Statistics(stats=["mean"], columns=["degree", "female", "age_c"])
    regressions = {
        "reg_log_earn": dict(y="log_earn", x=X_EARN + ["log_weeks", "log_hours"], earners_only=True),
        "reg_log_earn_occ": dict(
            y="log_earn", x=X_EARN + ["log_weeks", "log_hours", *x_groups], earners_only=True
        ),
        "lpm_professional": dict(
            y="professional", x=["age_c", "age_c2", "female", "married", "educ4", "educ5"], earners_only=True
        ),
    }
    by = {"all": [], "educ": ["educ"], "female": ["female"], "agegrp": ["agegrp"]}
    earnings = Statistics(stats=["mean|not0"], columns=["earn"])
    return [
        make_analyses([Statistics(stats=["mean"], columns=shares)], {"all": []}, {}, analysis_columns),
        make_analyses([amounts], by, regressions, analysis_columns),
        make_analyses([who, earnings], {"occ_group": ["occ_group"]}, {}, analysis_columns),
    ]


def _together(which: int):
    def analyze(*args, **kwargs) -> pl.DataFrame:
        parts = [functions[which](*args, **kwargs) for functions in _analyses()]
        return pl.concat(parts, how="diagonal_relaxed")

    return analyze


analyze_truth, analyze_complete, analyze_implicates = (_together(i) for i in range(3))


REPORT = dict(
    #   (the variables that are shares: education, major groups and the largest occupations)
    shares=r"^(educ|group|occ)\d+$",
    by_covariates=["female", "agegrp"],
    by_targets=["educ", "occ_group"],
    held_out_by=[],
    held_out_analyses=[],
    headlines=[
        ("stats", "educ5", "mean", "graduate degree"),
        ("stats", "earn", "mean (not 0)", "earnings | worker"),
        ("reg_log_earn", "educ5", "estimate", "log earn ~ graduate"),
        ("reg_log_earn_occ", "female", "estimate", "gender gap in occupation"),
        ("lpm_professional", "educ4", "estimate", "professional ~ BA"),
    ],
)
