"""
LightGBM defaults: untuned, settings not given are scaled to the informative
donors (size_defaults). With tune=True and no tuner, Tuner.default() searches
the settings the user didn't set, and saves in the run's folder, where the
imputation fits read them. Each trial is scored on the loss of the models that
will be fit: log loss for a y/n, squared error for each of pmm's match_on, and
the quantile loss for each quantile.
"""

import os
import pickle

import lightgbm as lgb
import numpy as np
import polars as pl

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.utilities.tuning import FloatRange, HyperparameterSpace, IntRange, Objective, Tuner
from survey_kit.imputation.utilities.lightgbm_wrapper import size_defaults
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import logger, config

from _imputation_test_utils import capture_global_log

#   Untuned by default; size_defaults shrink models for small samples only
assert not Parameters.LightGBM()["tune"] and Parameters.LightGBM()["tuner"] is None
small, large = size_defaults(1_000), size_defaults(100_000)
assert small["num_leaves"] < large["num_leaves"] == 31
assert small["num_iterations"] < large["num_iterations"] == 100

#   The default tuner searches only what isn't set
assert set(Parameters.LightGBM(tune=True)["tuner"].space.fields) == {
    "num_leaves", "min_data_in_leaf", "learning_rate", "num_iterations"
}  # fmt: skip
partly_set = Parameters.LightGBM(tune=True, parameters={"num_leaves": 4, "learning_rate": 0.05})
assert set(partly_set["tuner"].space.fields) == {"min_data_in_leaf", "num_iterations"}
all_set = Parameters.LightGBM(
    tune=True,
    parameters={"num_leaves": 4, "min_data_in_leaf": 50, "learning_rate": 0.05, "num_iterations": 100}
)
assert all_set["tuner"] is None and not all_set["tune"]
assert Parameters.LightGBM(tune=True)["tuner"].objective is None
logger.info("default tuner settings: PASSED")

#   A run with tune=True tunes each variable once, saves in the run's folder,
#       and the fits use the tuned values
set_seed(20261221)
rng = RandomNumberGenerator()
n = 800
x = rng.normal(size=n)
df = pl.DataFrame(
    {"idx": range(n), "x": x, "y": 2 * x + rng.normal(size=n), "yb": x + rng.normal(size=n) > 0}
).with_columns(
    pl.when(pl.Series(rng.random(n) < 0.2)).then(None).otherwise(pl.col(v)).alias(v) for v in ["y", "yb"]
)
variables = [
    Variable(impute_var=v, model=["x"], modeltype=Variable.ModelType.LightGBM, parameters=Parameters.LightGBM(tune=True))
    for v in ["y", "yb"]
]
srmi = SRMI(
    df=df,
    variables=variables,
    index="idx",
    replication=SRMI.Replication(n_implicates=1, n_iterations=1),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(path_model=f"{config.path_temp_files}/py_lgbm_default_tuning", force_start=True),
)
with capture_global_log() as get_log:
    srmi.run()
    log = get_log()
assert log.count("TUNING COMPLETE") == 2, log.count("TUNING COMPLETE")
for v in ["y", "yb"]:
    path = os.path.join(srmi.storage.path_model, "tuning", f"{v}.pickle")
    assert os.path.exists(path), path
with open(os.path.join(srmi.storage.path_model, "tuning", "y.pickle"), "rb") as f:
    tuned = pickle.load(f)
assert f"'num_leaves': {tuned['num_leaves']}" in log, tuned
assert srmi.df_implicates[0].collect()["y"].null_count() == 0
logger.info("default tuning in a run: PASSED")

#   Untuned, the fit uses the size-scaled settings
v_untuned = Variable(impute_var="y", model=["x"], modeltype=Variable.ModelType.LightGBM, parameters=Parameters.LightGBM())
with capture_global_log() as get_log:
    SRMI(
        df=df,
        variables=[v_untuned],
        index="idx",
        replication=SRMI.Replication(n_implicates=1, n_iterations=1),
        parallel=SRMI.Parallel(enabled=False),
        storage=SRMI.Storage(path_model=f"{config.path_temp_files}/py_lgbm_size_defaults", force_start=True),
    ).run()
    log = get_log()
expected = size_defaults(df["y"].drop_nulls().ne(0).sum())
assert "TUNING COMPLETE" not in log
assert f"'num_leaves': {expected['num_leaves']}" in log, expected
assert f"'min_data_in_leaf': {expected['min_data_in_leaf']}" in log, expected
logger.info("size defaults in an untuned run: PASSED")

#   What a trial is scored on, from the calls to LightGBM: the model's own loss, for every model that's fit
scored = []
cv = lgb.cv


def spy(params, data, num_boost_round, **kwargs):
    out = cv(params, data, num_boost_round=num_boost_round, **kwargs)
    (metric,) = {name.split(" ")[-1].rsplit("-", 1)[0] for name in out}
    label = data.get_label()
    scored.append((metric, params.get("alpha"), round(float(np.mean(label)), 3), len(kwargs["folds"]), params["learning_rate"] > 1e-9))
    return out


def settings_for(target: str, **parameters) -> tuple[dict, list]:
    scored.clear()
    tuner = Tuner(
        HyperparameterSpace(num_leaves=IntRange(2, 8), learning_rate=FloatRange(0.05, 0.2), num_iterations=IntRange(5, 300)),
        n_trials=3, seed=1, objective=parameters.pop("objective", None),
    )  # fmt: skip
    run = SRMI(
        df=skewed, index="idx", parallel=False, n_implicates=1, n_iterations=1, seed=3, predictors=["x"],
        storage=SRMI.Storage(path_model=f"{config.path_temp_files}/py_lgbm_tuned_{target}", force_start=True),
    )  # fmt: skip
    run.add(target, parameters=Parameters.LightGBM(tune=True, tuner=tuner, **parameters)).run()
    with open(os.path.join(run.storage.path_model, "tuning", f"{target}.pickle"), "rb") as f:
        return pickle.load(f), list(dict.fromkeys(s[:4] for s in scored if s[4]))


lgb.cv = spy
skewed = df.select("idx", "x", "yb", y=(1 + pl.col("y")).exp())
known = skewed["y"].drop_nulls()
mean, mean_log = round(known.mean(), 3), round(known.log1p().mean(), 3)
found, losses = settings_for("yb")
assert [s[0] for s in losses] == ["binary_logloss"] and losses[0][3] == 5, losses
assert 5 <= found["num_iterations"] < 300, found
found, losses = settings_for("y")
assert [s[0] for s in losses] == ["l2"] and abs(losses[0][2] - mean) < 0.01, losses
found, losses = settings_for("y", parameters_pmm=Parameters.pmm(match_on=[None, "log1p(y)"]))
assert [s[0] for s in losses] == ["l2", "l2"], losses
assert abs(losses[0][2] - mean) < 0.01 and abs(losses[1][2] - mean_log) < 0.01, losses
found, losses = settings_for("y", quantiles=[0.1, 0.5, 0.9])
assert [s[:2] for s in losses] == [("quantile", 0.1), ("quantile", 0.5), ("quantile", 0.9)], losses
#   Or another score
found, losses = settings_for("y", objective=Objective.mae)
assert [s[0] for s in losses] == ["l1"], losses
lgb.cv = cv
logger.info("scored on the models that are fit: PASSED")

logger.info("lgbm_default_tuning.py: all checks passed")
