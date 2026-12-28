"""
Settings that work together, and ones that don't. All of the combinations are in
benchmarks/imputation/model-options.md; these are the ones that had bugs.

    - y/n with error=Random is a yes or a no, for every model
    - LightGBM uses pmm's winsor=, and donors keep their own values
    - group_levels= with couples drawn one at a time, and with LightGBM's quantiles
    - a text predictor in a SklearnModel, and in XGBoost and CatBoost without naming it
    - tuning without a folder, and with CatBoost
    - a y/n that's nearly the same as a group
    - ones that can't work are errors before the run starts
"""

import logging

import numpy as np
import polars as pl
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from survey_kit import logger
from survey_kit.imputation.impute import Impute
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities.tuning import HyperparameterSpace, IntRange, Tuner
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomData, set_seed

logger.setLevel(logging.ERROR)
c = pl.col
MT = Variable.ModelType
Error = Parameters.ErrorDraw
SMALL = {"num_leaves": 6, "min_data_in_leaf": 10, "num_iterations": 30, "verbose": -1}
TREES = {"n_estimators": 20}

rd = RandomData(2_000, seed=4).index("id").integer("state", 0, 19).integer("region", 0, 3).normal("x").float("hide", 0, 1)
rd.with_columns(hh=c("id") // 2, text=pl.format("r{}", (c("region") * 3 + 1) % 4))
rd.normal("u", sd=0.6, by="state").normal("latent", mean=c("x") + c("u") + (c("region") == 2) * 1.5, sd=0.6)
rd.with_columns(y=100 + 10 * c("latent"), yn=c("latent") > 0, level=(c("latent") > 0).cast(pl.Int64) + (c("latent") > 1))
truth = rd.to_df(compress=False).sort("id")
missing = truth["hide"] < 0.3


def make(name, modeltype, parameters, predictors=("x", "region"), change=None, **settings) -> SRMI:
    data = truth.with_columns(pl.when(~missing).then(c(name)).alias(name))
    keep = ["id", "hh", "state", "region", "x", "text", name]
    data = (data if change is None else data.with_columns(change)).select(keep)
    set_seed(3)
    srmi = SRMI(
        data, index=["id"], predictors=list(predictors), n_implicates=1, n_iterations=2, seed=6,
        parallel=SRMI.Parallel(enabled=False), **settings,
    )  # fmt: skip
    srmi.add(name, modeltype=modeltype, parameters=parameters)
    return srmi


def impute(name, *args, **settings) -> pl.Series:
    """The imputed values, which are related to the true ones."""
    srmi = make(name, *args, **settings)
    srmi.run()
    values = srmi.df_implicates[0].lazy().collect().sort("id")[name].filter(missing)
    assert values.null_count() == 0
    both = pl.DataFrame({"a": values, "b": truth[name].filter(missing)})
    assert both.select(pl.corr(c("a").rank(), c("b").rank())).item() > 0.2, (name, args)
    return values


def fails(function, *words) -> None:
    """An error, before anything is imputed."""
    imputing, started = Impute.run, []
    Impute.run = lambda self: (started.append(1), imputing(self))[1]
    logger.setLevel(logging.CRITICAL)
    try:
        function()
    except Exception as e:
        assert all(word in str(e) for word in words), str(e)
        assert not started, "The run had started"
    else:
        raise AssertionError(f"No error: {words}")
    finally:
        Impute.run = imputing
        logger.setLevel(logging.ERROR)


# %%
#   A y/n with error=Random is a draw, about as often a yes as it should be
for modeltype, parameters in {
    MT.Regression: Parameters.Regression(error=Error.Random),
    MT.LightGBM: Parameters.LightGBM(error=Error.Random, parameters={**SMALL, "objective": "regression"}),
    MT.RandomForest: Parameters.RandomForest(error=Error.Random, parameters=TREES),
    MT.SklearnModel: Parameters.SklearnModel(factory=Ridge, error=Error.Random),
}.items():
    values = impute("yn", modeltype, parameters)
    assert set(values.cast(pl.Float64).unique()) == {0, 1}, (modeltype, values.unique())
    assert abs(values.cast(pl.Float64).mean() - truth["yn"].filter(missing).mean()) < 0.1, modeltype

# %%
#   LightGBM's quantiles can have a random draw
impute(
    "y", MT.LightGBM,
    Parameters.LightGBM(error=Error.Random, quantiles=[0.25, 0.5, 0.75], parameters={**SMALL, "objective": "quantile"}),
)  # fmt: skip


#   With groups, which can have a different effect on each quantile. y is exp() here, so states differ
#       more at the top than at the bottom
amounts = truth.with_columns(y=((c("y") - 100) / 10).exp())


def by_state(df) -> pl.DataFrame:
    return df.group_by("state").agg(low=c("y").quantile(0.2), high=c("y").quantile(0.8)).sort("state")


def slopes(error, group_levels) -> dict:
    """The states' low and high quantiles in the completed data, on the true ones."""
    set_seed(3)
    srmi = SRMI(
        amounts.select("id", "state", "region", "x", pl.when(~missing).then("y").alias("y")), index=["id"],
        predictors=["x", "region"], n_implicates=2, n_iterations=2, seed=6, parallel=SRMI.Parallel(enabled=False),
    )  # fmt: skip
    parameters = Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9], error=error)
    srmi.add("y", group_levels=group_levels, parameters=parameters)
    srmi.run()
    actual, completed = by_state(amounts), [by_state(df.lazy().collect()) for df in srmi.df_implicates]
    return {q: np.mean([np.polyfit(actual[q], df[q], 1)[0] for df in completed]) for q in ("low", "high")}


for error in (Error.pmm, Error.Random):
    without, grouped = slopes(error, None), slopes(error, ["state"])
    for q in ("low", "high"):
        assert without[q] + 0.03 < grouped[q] < 1.2 and grouped[q] > 0.7, (error, q, without, grouped)

# %%
#   winsor= changes LightGBM's model. Donors keep their own values, also the extreme ones
def lightgbm(**pmm):
    return Parameters.LightGBM(parameters={**SMALL, "objective": "regression"}, parameters_pmm=Parameters.pmm(**pmm))


plain, limited = impute("y", MT.LightGBM, lightgbm()), impute("y", MT.LightGBM, lightgbm(winsor=(0.2, 0.8)))
reported = truth["y"].filter(~missing)
assert (plain != limited).any() and limited.is_in(reported.to_list()).all()
assert limited.max() > reported.quantile(0.8) and limited.min() < reported.quantile(0.2)

# %%
#   group_levels= and couples drawn one at a time
couples = {"hh": SRMI.Group(index="hh", sources=["y"])}
for modeltype, parameters in {
    MT.Regression: Parameters.Regression(group_levels=["state"]),
    MT.LightGBM: Parameters.LightGBM(group_levels=["state"], parameters={**SMALL, "objective": "regression"}),
    MT.RandomForest: Parameters.RandomForest(group_levels=["state"], error=Error.leaf, parameters=TREES),
}.items():
    impute("y", modeltype, parameters, groups=couples)

# %%
#   Text in a SklearnModel
for factory in (Ridge, HistGradientBoostingRegressor):
    impute("y", MT.SklearnModel, Parameters.SklearnModel(factory=factory), predictors=("x", "text"), categorical=["text"])

#   Not named as a category anywhere: the same as if it had been
for modeltype, parameters in {
    MT.XGBoost: Parameters.XGBoost(parameters=TREES),
    MT.CatBoost: Parameters.CatBoost(parameters={"iterations": 20}),
}.items():
    unnamed, named = (impute("y", modeltype, parameters, predictors=("x", "text"), categorical=c_) for c_ in (None, ["text"]))
    assert unnamed.equals(named), modeltype

# %%
#   Tuning without a folder to save in
for modeltype, parameters, name in (
    (MT.CatBoost, {"iterations": 20}, "depth"),
    (MT.RandomForest, TREES, "max_depth"),
):
    tuner = Tuner(space=HyperparameterSpace(**{name: IntRange(3, 4)}), n_trials=2, seed=3)
    impute("y", modeltype, getattr(Parameters, modeltype.name)(parameters=parameters, tune=True, tuner=tuner))

# %%
#   A predictor that says who's a yes
logit = Parameters.Regression(model=Parameters.RegressionModel.Logit, group_levels=["state"])
assert (impute("yn", MT.Regression, logit, change=(truth["latent"] * 5).alias("x")) == truth["yn"].filter(missing)).mean() > 0.9

# %%
#   These can't work
binary = Parameters.LightGBM(parameters={**SMALL, "objective": "binary"})
gap = pl.when(c("id") % 5 > 0).then(c("x")).alias("x")
for boosted in (
    lambda: Parameters.LightGBM(error=Error.leaf),
    lambda: Parameters.XGBoost(error=Error.leaf),
    lambda: Parameters.CatBoost(error=Error.leaf),
    lambda: Parameters.SklearnModel(factory=GradientBoostingRegressor, error=Error.leaf),
    lambda: Parameters.OrderedCategorical(categories=[0, 1, 2], estimator=GradientBoostingRegressor, error=Error.leaf),
):
    fails(boosted, "boosted trees", "ErrorDraw.pmm")
Parameters.SklearnModel(factory=ExtraTreesRegressor, error=Error.leaf)
fails(lambda: Parameters.Regression(error=Error.leaf), "same leaves")
fails(lambda: Parameters.SklearnModel(factory=Ridge, error=Error.leaf), "same leaves")
fails(lambda: Parameters.OrderedCategorical(categories=[0, 1, 2], error=Error.Random), "isn't a category")
fails(lambda: Parameters.SklearnModel(factory=Ridge, categorical_feature=["region"]), "Ridge doesn't use categories")
Parameters.SklearnModel(factory=HistGradientBoostingRegressor, categorical_feature=["region"])
fails(lambda: make("y", MT.LightGBM, binary).run(), "is for a yes/no")
fails(
    lambda: make("y", MT.Regression, Parameters.Regression(model=Parameters.RegressionModel.Logit)).run(), "is for a yes/no"
)
fails(lambda: make("y", MT.Multinomial, Parameters.Multinomial()).run(), "Multinomial is for categories")
fails(
    lambda: make("level", MT.Regression, Parameters.Regression(error=Error.Random), ordered=["level"]).run(),
    "it's a category",
)
fails(lambda: make("y", MT.Regression, Parameters.Regression(), change=gap).run(), "['x'] is missing", "LightGBM")
fails(lambda: make("y", MT.SklearnModel, Parameters.SklearnModel(factory=Ridge), change=gap).run(), "['x'] is missing")
fails(
    lambda: make("y", MT.Regression, Parameters.Regression(), groups={"hh": SRMI.Group(index="hh", sources=["text"])}).run(),
    "is text",
)

print("PASSED")
