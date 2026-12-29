"""
Settings LightGBM variables shouldn't need spelled out:
    - a True/False column gets a binary model (also from SRMI.Defaults, whose
      parameters stay as they were), a number a regression, and an objective
      that's set is kept
    - quantile models are tuned on the median
    - two_part(sample=...): donors and recipients of the y/n come from the
      sample, and nobody outside it changes
"""

from __future__ import annotations

import tempfile

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation import srmi as srmi_module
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

    #   Tuning: what each variable's trials fit
    seen = {}
    lightgbm = srmi_module.kit_lightgbm

    def spy(**kwargs):
        seen.setdefault(kwargs["y"], []).append((kwargs["parameters"].get("objective"), kwargs["parameters"].get("alpha")))
        return lightgbm(**kwargs)

    srmi_module.kit_lightgbm = spy
    tuner = Tuner(space=HyperparameterSpace(num_leaves=IntRange(4, 8)), n_trials=2, seed=1)
    tuned = dict(modeltype=LightGBM, model=["x", "age"])
    build(
        [
            Variable("worked", parameters=Parameters.LightGBM(tune=True, tuner=tuner), **tuned),
            Variable("hours", parameters=Parameters.LightGBM(tune=True, tuner=tuner, quantiles=[0.25, 0.5, 0.75]), **tuned),
        ],
        df, path,
    ).run()
    assert seen == {"worked": [("binary", None)], "hours": [("quantile", q) for q in (0.25, 0.5, 0.75)]}, seen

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
