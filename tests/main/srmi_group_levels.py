"""
group_levels= in SRMI.add(), add_two_part() and add_category(): an effect for
each group, such as an occupation, pulled toward its major group's.

    - the relationship between education and an occupation with 200 values is
      kept, and it's much too weak without group_levels=
    - group and code numbers, and their order, don't matter
    - donors' own answers aren't in their own group's effect
    - matching on the average rank, or on leaves, uses the groups too
    - an imputed occupation brings its major group with it
    - it's for the amount, not the y/n, of add_two_part()
    - a y/n gets the logit version without asking for it, also in add_two_part()
    - in_every_model=False: it's in group_levels=, and nobody's predictors
    - auto_group_categoricals=: small categories are groups in every model that
      can have them, on top of its own group_levels=. Without polyagamma, a y/n's
      is linear, and a logit is left as it was
    - the survey weight is a predictor with group_levels=, as the group effects are unweighted
    - mistakes are errors, and leave the SRMI as it was
"""

from __future__ import annotations

import importlib.util
import logging
import sys

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingRegressor

from survey_kit import logger
from survey_kit.imputation.add_variables import larger_groups
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities.group_effects import group_effects
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomData, RandomNumberGenerator, set_seed

logger.setLevel(logging.ERROR)
c = pl.col
MT = Variable.ModelType
OCCUPATION = ["major", "occupation"]

# %%
#   200 occupations in 10 major groups. Education (1-4) and earnings depend on both
rd = RandomData(4_000, seed=11).index("id").integer("occupation", 0, 199).integer("age", 25, 64)
rd.normal("x1").normal("x2").normal("x3").normal("x4")
rd.with_columns(major=c("occupation") // 20)
rd.normal("major_effect", sd=0.8, by="major").normal("occupation_effect", sd=0.6, by="occupation")
rd.normal("education", mean=c("major_effect") + c("occupation_effect"), sd=0.7)
rd.with_columns(education=c("education").cut([-0.8, 0, 0.8], labels=["1", "2", "3", "4"]).cast(pl.String).cast(pl.Int64))
rd.normal("earnings", mean=10 + 0.2 * c("education") + 0.3 * c("major_effect") + 0.3 * c("occupation_effect"), sd=0.4)
rd.with_columns(earnings=c("earnings").exp())
rd.missing("education", 0.35).missing("earnings", 0.2)
rd.drop("major_effect", "occupation_effect")
df, truth = rd.to_df(compress=False), rd.to_df(compress=False, missing=False)


def new(data=df, **settings) -> SRMI:
    given = dict(
        index=["id"], predictors=["age", "x1", "x2", "x3", "x4", "occupation"], categorical=["occupation"], ordered=["education"],
        n_implicates=2, n_iterations=2, seed=5, auto_group_categoricals=False,
    )  # fmt: skip
    return SRMI(data, **{**given, **settings})


def completed(srmi) -> list[pl.DataFrame]:
    srmi.run()
    return [d.lazy().collect().sort("id") for d in srmi.df_implicates]


def between(data: pl.DataFrame, group: str) -> float:
    """The share of the variation in education that's between groups."""
    average = data.select(c("education").cast(pl.Float64).mean().over(group)).to_series()
    return average.var() / data["education"].cast(pl.Float64).var()


# %%
files = {}
for levels in [None, OCCUPATION]:
    srmi = new()
    srmi.add("education", group_levels=levels)
    files[str(levels)] = completed(srmi)
model = srmi.variables[0].model
assert "occupation" not in model and "age" in model, model
error = {
    levels: {g: np.mean([between(d, g) for d in found]) / between(truth, g) - 1 for g in OCCUPATION}
    for levels, found in files.items()
}
print("Education by occupation, compared with the truth:", error)
without, grouped = error["None"], error[str(OCCUPATION)]
assert without["major"] < -0.15 and without["occupation"] < -0.10, without
assert abs(grouped["major"]) < 0.08 and abs(grouped["occupation"]) < 0.08, grouped
for d in files[str(OCCUPATION)]:
    known = df["education"].is_not_null()
    assert d["education"].null_count() == 0
    assert d["education"].filter(known).to_list() == df["education"].drop_nulls().to_list()

#   Matching on the average rank, or on the leaves of its forest
Error = Parameters.ErrorDraw
for how, settings in {"pmm": dict(error=Error.pmm), "folds": dict(error=Error.pmm, cv_folds=5), "leaf": dict(error=Error.leaf)}.items():
    found = {}
    for levels in [None, OCCUPATION, [["major"], ["occupation"]]]:
        srmi = new(n_implicates=1, categorical=None)
        srmi.add("education", group_levels=levels, parameters=Parameters.OrderedCategorical(**settings))
        (d,) = completed(srmi)
        known = df["education"].is_not_null()
        assert d["education"].null_count() == 0
        assert d["education"].filter(known).to_list() == df["education"].drop_nulls().to_list()
        found[str(levels)] = [round(between(d, g) / between(truth, g) - 1, 3) for g in OCCUPATION]
    print("Education by major group and occupation,", how, found)
    without, *grouped = found.values()
    for one in grouped:
        assert max(map(abs, one)) < 0.12 and without[0] < one[0] - 0.05, found

# %%
#   Other names and numbers for the same groups: the same effects
y = truth["education"].to_numpy()
shuffled = truth.with_columns(
    occupation=pl.format("{}!", (c("occupation") * 73) % 200), major=(c("major") * 7 + 3) % 10
)
effects = [
    group_effects(d[:3_000], d[3_000:], OCCUPATION, y[:3_000], np.random.default_rng(1)) for d in [truth, shuffled]
]
for a, b in zip(*effects):
    assert a.shape[1] == 4 and np.allclose(a, b, atol=1e-6)

#   An answer that has nothing to do with the group: a donor's own isn't in its effect
set_seed(3)
rng = RandomNumberGenerator()
noise = rng.integers(0, 2, truth.height)
donors, recipients = group_effects(truth, truth, OCCUPATION, noise, np.random.default_rng(1))
assert np.corrcoef(donors[:, 0], noise)[0, 1] < 0.03 if donors.std() > 1e-9 else True
#   ... and it's pulled (nearly) all the way to the average
assert recipients.std() < 0.03, recipients.std()

#   Many answers: only the combinations that differ the most between groups
many = rng.integers(0, 60, truth.height)
assert group_effects(truth, truth, OCCUPATION, many, np.random.default_rng(1))[0].shape == (truth.height, 10)

# %%
#   Occupation is imputed as well, and its major group goes with it
hidden = pl.Series(rng.random(df.height) < 0.2)
both = df.with_columns(pl.when(hidden).then(None).otherwise(c(name)).alias(name) for name in OCCUPATION)
srmi = new(both)
srmi.add("education", group_levels=OCCUPATION)
srmi.add("occupation")
srmi.add("earnings", group_levels=OCCUPATION)
for d in completed(srmi):
    assert d.select("education", "occupation", "earnings").null_count().sum_horizontal().item() == 0
    ratio = between(d.with_columns(major=c("occupation") // 20), "major") / between(truth, "major")
    print("Education by major group, both imputed:", round(ratio, 3))
    assert ratio > 0.75, ratio
    assert d.select((c("major") == c("occupation") // 20).all()).item()
known, majors = srmi.variables[1].group_lookup["major"]
assert dict(zip(known, majors)) == {o: o // 20 for o in known} and len(known) == 200

filled = both.with_columns(c("occupation").fill_null(45)).with_columns(larger_groups(srmi, "occupation", srmi.variables[1].group_lookup))
assert filled.filter(hidden)["major"].unique().to_list() == [2]

# %%
#   People who don't work have no occupation or major group, before or after
workers = both.with_columns(works=c("id") % 4 > 0).with_columns(
    pl.when("works").then(c(name)).alias(name) for name in OCCUPATION
)
srmi = new(workers, predictors=["age", "works"])
srmi.add("education", group_levels=OCCUPATION)
srmi.add("occupation", universe="works", no_value=-1)
for d in completed(srmi):
    assert d.filter("works").select((c("major") == c("occupation") // 20).all()).item()
    assert d.filter(~c("works")).select("major", "occupation").unique().rows() == [(None, -1)]

# %%
#   Whether they work is imputed first, and its donor's occupation comes with the major group. The one in
#       the data for a missing occupation (here, a wrong one) is never used
seen = []


def majors_match(df):
    rows = df.lazy().select("works", *OCCUPATION).collect()
    expected = pl.when(c("occupation") >= 0).then(c("occupation") // 20)
    seen.append(rows.filter(c("works") == (c("occupation") >= 0)).height / rows.height)
    wrong = rows.filter(~c("major").eq_missing(expected))
    assert wrong.height == 0, wrong
    return df


works = c("id") % 4 > 0
unknown = pl.Series(rng.random(df.height) < 0.2)
workers = df.with_columns(
    works=pl.when(~unknown).then(works),
    occupation=pl.when(~unknown & works).then("occupation").when(~unknown).then(-1),
    major=pl.when(unknown).then(9 - c("major")).when(works).then("major"),
)
check_it = Variable.Transforms(pre=Variable.PrePost.Function(majors_match))
srmi = new(workers, n_iterations=3)
srmi.add("works")
srmi.add("education", group_levels=OCCUPATION, transforms=check_it)
srmi.add("occupation", universe="works", no_value=-1)
srmi.add("earnings", group_levels=OCCUPATION, transforms=check_it)
for d in completed(srmi):
    majors_match(d)
assert min(seen) == 1, seen

# %%
#   In steps, for a category without an order, and for amounts only
srmi = new(df.with_columns(worked=pl.lit(True), pension=c("earnings") * (c("age") > 40)), n_iterations=1)
srmi.add_category("education", steps=[c("education") >= 3], split_within=True, group_levels=OCCUPATION)
srmi.add_two_part("pension", yn_var="has_pension", group_levels=OCCUPATION)
yn, amount = [v for v in srmi.variables if v.impute_var in ("has_pension", "pension")]
assert not yn.parameters.get("group_levels") and amount.parameters["group_levels"] == OCCUPATION
completed(srmi)
srmi = new(ordered=None, categorical=["occupation", "education"], n_iterations=1)
srmi.add("education", group_levels="occupation")
assert srmi.variables[0].modeltype == MT.Multinomial
completed(srmi)


# %%
#   A y/n, with the default model (needs the optional polyagamma)
if importlib.util.find_spec("polyagamma"):
    rd_yn = RandomData(6_000, seed=21).index("id").integer("occupation", 0, 199).normal("x1").normal("x2")
    rd_yn.with_columns(major=c("occupation") // 20)
    rd_yn.normal("major_effect", sd=0.8, by="major").normal("occupation_effect", sd=0.6, by="occupation").float("u", 0, 1)
    chance = 1 / (1 + (-(0.8 * c("x1") + c("major_effect") + c("occupation_effect"))).exp())
    yn_truth = rd_yn.to_df(compress=False).with_columns(yes=c("u") < chance)
    yn_truth = yn_truth.with_columns(amount=pl.when("yes").then(10 + c("x2")).otherwise(0.0))
    hidden = c("id") % 10 < 3
    yn_data = yn_truth.with_columns(pl.when(~hidden).then(c(name)).alias(name) for name in ("yes", "amount"))
    yn_data = yn_data.drop("u", "major_effect", "occupation_effect")

    def yn_srmi(**settings) -> SRMI:
        return SRMI(yn_data, **{**dict(
            index=["id"], predictors=["x1", "x2"], categorical=["occupation"], n_implicates=1, n_iterations=3,
            seed=5, bootstrap=SRMI.Bootstrap(enabled=False), parallel=False,
        ), **settings})  # fmt: skip

    def by_group(data: pl.DataFrame, group: str) -> float:
        return data.filter(hidden).group_by(group).agg(c("yes").mean()).join(
            yn_truth.group_by(group).agg(p=chance.mean()), on=group
        ).select(pl.corr("yes", "p", method="pearson")).item()  # fmt: skip

    srmi = yn_srmi().add("yes", group_levels=OCCUPATION)
    assert srmi.variables[0].parameters["parameters"]["objective"] == "binary"
    (d,) = completed(srmi)
    share = d.filter(hidden)["yes"].mean() / yn_truth.filter(hidden)["yes"].mean()
    assert not {"occupation", "major"} & set(srmi.variables[0].model)
    print(f"y/n by major group: r {by_group(d, 'major'):.2f}, share {share:.2f}")
    assert by_group(d, "major") > 0.9 and 0.85 < share < 1.15

    #   An objective of your own is kept, and quantiles aren't for a y/n
    linear = yn_srmi().add("yes", group_levels=OCCUPATION, parameters=Parameters.LightGBM(parameters={"objective": "regression"}))
    assert linear.variables[0].parameters["parameters"]["objective"] == "regression"

    #   The y/n and the amount of add_two_part()
    two_part = yn_srmi().add_two_part(
        "amount", yn_var="yes", group_levels=OCCUPATION, yn_parameters=Parameters.LightGBM(group_levels=OCCUPATION)
    )
    yn, amount = two_part.variables
    assert yn.parameters["group_levels"] == amount.parameters["group_levels"] == OCCUPATION
    assert yn.parameters["parameters"]["objective"] == "binary" and not (amount.parameters["parameters"] or {}).get("objective")
    (d,) = completed(two_part)
    assert d.filter(c("yes") != (c("amount") > 0)).height == 0 and by_group(d, "major") > 0.9

# %%
#   Imputed, and only a group
some = df.with_columns(occupation=pl.when(c("id") % 7 > 0).then("occupation"))
for in_every_model in (True, False):
    srmi = new(some, predictors=["age", "x1", "occupation"], n_implicates=1)
    srmi.add("education", group_levels=OCCUPATION).add("earnings")
    srmi.add("occupation", in_every_model=in_every_model)
    completed(srmi)
    models = {v.impute_var: v.model for v in srmi.variables}
    assert ("occupation" in models["earnings"]) == in_every_model, models
    assert "occupation" not in models["education"] and "education" in models["occupation"], models

# %%
#   Occupations are small (20 people each). x5 has 5 categories
some = some.with_columns(x5=c("id") % 5, w=1.0 + c("id") % 3)
srmi = new(
    some, predictors=["age", "x1", "x5", "occupation"], categorical=["occupation", "x5"], weight="w",
    auto_group_categoricals=True, n_implicates=1,
)  # fmt: skip
srmi.add("education", group_levels=["major"]).add("earnings").add("occupation")
#   It's the models that change, not what was added
assert srmi.pre_check().filter(c("message").str.contains("small categories")).height == 0
assert srmi.variables[1].parameters.get("group_levels") in (None, [])
completed(srmi)
found = {v.impute_var: (v.model, v.parameters.get("group_levels") or []) for v in srmi.variables}
print("auto_group_categoricals:", {name: levels for name, (_, levels) in found.items()})
assert found["education"][1] == [["major"], ["occupation"]] and found["earnings"][1] == ["occupation"]
assert not found["occupation"][1] and "w" not in found["occupation"][0]
for name in ("education", "earnings"):
    assert "occupation" not in found[name][0] and {"w", "x5"} <= set(found[name][0]), found

#   Every model that can have groups, if it's installed
every = {
    "LightGBM": Parameters.LightGBM(), "Regression": Parameters.Regression(), "RandomForest": Parameters.RandomForest(),
    "XGBoost": Parameters.XGBoost(), "CatBoost": Parameters.CatBoost(categorical_feature=["x5", "occupation"]),
    "SklearnModel": Parameters.SklearnModel(HistGradientBoostingRegressor),
}  # fmt: skip
for kind, parameters in every.items():
    if kind in ("XGBoost", "CatBoost") and not importlib.util.find_spec(kind.lower()):
        continue
    srmi = new(
        some.drop("education"), predictors=["age", "x1", "x5", "occupation"], categorical=["occupation", "x5"],
        ordered=None, auto_group_categoricals=True, n_implicates=1, n_iterations=1, parallel=False,
    )  # fmt: skip
    srmi.add("occupation").add("earnings", modeltype=MT[kind], parameters=parameters)
    (d,) = completed(srmi)
    earnings = srmi.variables[1]
    assert earnings.parameters["group_levels"] == ["occupation"] and "occupation" not in earnings.model, kind
    assert d["earnings"].null_count() == 0, kind

#   Without polyagamma
installed = sys.modules.get("polyagamma")
sys.modules["polyagamma"] = None
yn = some.with_columns(high=c("earnings") > 25_000, rich=c("earnings") > 35_000)
srmi = new(yn, auto_group_categoricals=True, n_implicates=1, n_iterations=1, parallel=False)
srmi.add("high").add(
    "rich", modeltype=MT.Regression, model=["age", "x1", "occupation"],
    parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
)  # fmt: skip
completed(srmi)
high, rich = srmi.variables
assert high.parameters["parameters"]["objective"] == "regression" and high.parameters["group_levels"] == ["occupation"]
assert "occupation" in rich.model and "polyagamma" in " ".join(srmi.warnings()["message"])
if installed is None:
    del sys.modules["polyagamma"]
else:
    sys.modules["polyagamma"] = installed

# %%
def fails(message: str, data=df, settings: dict | None = None, **arguments):
    srmi = new(data, **(settings or {}))
    try:
        srmi.add(**{"name": "education", "group_levels": OCCUPATION, **arguments})
        srmi.add("occupation") if data is not df else None
        srmi.run()
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"No error: {message}")


fails("which isn't in the data", group_levels=["majr", "occupation"])
fails("can't include it", group_levels=["education"])
fails("isn't available for", name="earnings", modeltype=MT.HotDeck, parameters=Parameters.HotDeck(model_list=["age"]))
fails("Use only one of them", parameters=Parameters.OrderedCategorical(group_levels=OCCUPATION))
fails("is in more than one major", data=both.with_columns(major=c("id") % 7))

#   No major group for some of them: a group of its own
some_missing = df.with_columns(pl.when(c("id") > 100).then(c("major")).alias("major"))
srmi = new(some_missing, n_iterations=1)
srmi.add("education", group_levels=OCCUPATION)
for d in completed(srmi):
    assert d["education"].null_count() == 0
    assert abs(between(d, "occupation") / between(truth, "occupation") - 1) < 0.1

print("PASSED")
