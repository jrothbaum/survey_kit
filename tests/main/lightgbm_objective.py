"""
Settings LightGBM variables shouldn't need spelled out:
    - a True/False column gets a binary model (also from SRMI.Defaults, whose
      parameters stay as they were), a number a regression, and an objective
      that's set is kept
    - the tuner gets the models that are then run: with quantiles, all of them
    - with group_levels=, LightGBM starts from the average and the group effects,
      also when it's tuned
    - two_part(sample=...): donors and recipients of the y/n come from the
      sample, and nobody outside it changes
"""

from __future__ import annotations

import tempfile

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation.impute import Impute
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities.tuning import HyperparameterSpace, IntRange, Tuner
from survey_kit.imputation.variable import Variable

LightGBM = Variable.ModelType.LightGBM
rng = np.random.default_rng(5)
n = 1_500
x = rng.normal(size=n)
age = rng.integers(20, 80, n)
pension = np.where((age >= 60) & (x + rng.normal(size=n) > 0), np.exp(9 + x), 0.0)
df = pl.DataFrame(
    {
        "index": np.arange(n),
        "x": x,
        "age": age,
        "worked": x + rng.normal(size=n) > 0,
        "hours": 40 + 5 * x + rng.normal(size=n),
        "pension": pension,
    }
).with_columns(
    pl.when(pl.Series(rng.uniform(size=n) > 0.25)).then(c).alias(c) for c in ["worked", "hours"]
).with_columns(
    pl.when((pl.col("age") < 60) | pl.Series(rng.uniform(size=n) > 0.3)).then("pension").alias("pension")
)


def build(variables, data, path, **defaults) -> SRMI:
    return SRMI(
        df=data,
        variables=variables,
        index=["index"],
        replication=SRMI.Replication(n_implicates=1, n_iterations=1, seed=1),
        defaults=SRMI.Defaults(**defaults),
        parallel=False,
        storage=SRMI.Storage(path_model=f"{path}/m", force_start=True),
    )


def objective(variable: Variable) -> str | None:
    return (variable.parameters["parameters"] or {}).get("objective")


with tempfile.TemporaryDirectory() as path:
    settings = Parameters.LightGBM(parameters={"num_iterations": 20})
    worked, hours = [Variable(impute_var=v, model=["x", "age"]) for v in ["worked", "hours"]]
    chosen = Variable(
        impute_var="worked", model=["x"], modeltype=LightGBM,
        parameters=Parameters.LightGBM(parameters={"objective": "cross_entropy"}),
    )
    build([chosen], df, path)
    srmi = build([worked, hours], df, path, modeltype=LightGBM, parameters=settings)
    assert [objective(v) for v in [worked, hours, chosen]] == ["binary", None, "cross_entropy"]
    assert worked.parameters["parameters"]["num_iterations"] == 20
    assert "objective" not in settings["parameters"]
    srmi.run()
    out = nw.from_native(srmi.df_implicates[0]).lazy().collect().to_native()
    assert out["worked"].dtype == pl.Boolean and out["worked"].null_count() == 0

    #   Tuning: each variable's models, for the tuner and then for the imputation
    seen = {}
    make_models = Impute._lightgbm_models

    def spy(self, df_model):
        models, df_fit = make_models(self, df_model)
        seen.setdefault(self.variable.impute_var, []).append(
            [(m.parameters.get("objective"), m.parameters.get("alpha")) for m in models]
        )
        return models, df_fit

    Impute._lightgbm_models = spy
    tuner = Tuner(space=HyperparameterSpace(num_leaves=IntRange(4, 8)), n_trials=2, seed=1)
    tuned = dict(modeltype=LightGBM, model=["x", "age"])
    build(
        [
            Variable("worked", parameters=Parameters.LightGBM(tune=True, tuner=tuner), **tuned),
            Variable("hours", parameters=Parameters.LightGBM(tune=True, tuner=tuner, quantiles=[0.25, 0.5, 0.75]), **tuned),
        ],
        df, path,
    ).run()
    Impute._lightgbm_models = make_models
    expected = {"worked": [("binary", None)], "hours": [("quantile", q) for q in (0.25, 0.5, 0.75)]}
    assert seen == {name: [models, models] for name, models in expected.items()}, seen

    #   A rare yes, more common in some groups
    groups = np.arange(n) % 5
    start = np.log(0.04 / 0.96) + 1.5 * (groups == 0)
    rare = df.with_columns(
        pl.col("hours") + pl.Series(4.0 * (groups == 0)), group=pl.Series(groups), rare=pl.Series(rng.uniform(size=n) < 1 / (1 + np.exp(-start)))
    ).with_columns(pl.when(pl.col("index") % 7 > 0).then("rare").alias("rare"))
    starts = []
    train_from = Impute._lightgbm_start_from

    def spy_start(self, model, group_effects):
        train_from(self, model, group_effects)
        starts.append(model.init_score)

    Impute._lightgbm_start_from = spy_start
    for quantiles, name in [([], "rare"), ([], "hours"), ([0.25, 0.75], "hours")]:
        starts.clear()
        parameters = Parameters.LightGBM(tune=True, tuner=tuner, group_levels=["group"], quantiles=quantiles)
        srmi = build([Variable(name, model=["x", "age"], modeltype=LightGBM, parameters=parameters)], rare, path)
        srmi.run()
        average = rare[name].cast(pl.Float64).mean()
        average = np.log(average / (1 - average)) if name == "rare" else average
        assert starts and all(abs(s.mean() - average) < 0.35 for s in starts), (name, average, [s.mean() for s in starts])
        if not quantiles:
            #   The tuner: from the average, and then with the group effects. The run's first iteration has none yet
            assert [s.std() > 1e-6 for s in starts] == [False, True, False], [s.std() for s in starts]
        assert srmi.df_implicates[0].lazy().collect()[name].null_count() == 0
    Impute._lightgbm_start_from = train_from

    #   A question for people 60 and over
    data, variables = Variable.two_part(
        df, "pension", model=["x", "age"], modeltype=LightGBM,
        sample=Variable.Sample(Where=nw.col("age") >= 60),
    )
    srmi = build(variables, data, path)
    srmi.run()
    out = nw.from_native(srmi.df_implicates[0]).lazy().collect().to_native().sort("index")
    old = data["age"] < 60
    assert out["pension"].null_count() == 0
    assert out.filter(old)["pension"].equals(data.filter(old)["pension"])
    rate = out.filter(data["pension"].is_null())["pension"].gt(0).mean()
    assert 0.3 < rate < 0.7, rate

print("PASSED")
