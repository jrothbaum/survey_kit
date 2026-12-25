"""
Functions from the user's own script work in parallel runs: a worker process
doesn't have the script's imports, constants and other functions, so they have
to be saved along with the function (NameError: name 'nw' is not defined).
"""

import narwhals as nw
import numpy as np
import polars as pl
from sklearn.linear_model import Ridge
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters

SCALE = 2.0


def helper():
    return Ridge(alpha=SCALE)


def step(df):
    return nw.from_native(df).with_columns(z=nw.lit(float(np.sqrt(SCALE)))).to_native()


rng = np.random.default_rng(1)
x = rng.normal(size=800)
df = pl.DataFrame(
    dict(id=np.arange(800), x=x, y=x + rng.normal(size=800))
).with_columns(pl.when(pl.col("id") % 4 > 0).then("y").alias("y"))
for label, settings in {
    "factory": dict(
        modeltype=Variable.ModelType.SklearnModel,
        parameters=Parameters.SklearnModel(factory=lambda: helper()),
    ),
    "transform": dict(
        modeltype=Variable.ModelType.Regression,
        transforms=Variable.Transforms(pre=[Variable.PrePost.Function(step)]),
    ),
}.items():
    srmi = SRMI(
        df,
        index="id",
        predictors=["x"],
        n_implicates=2,
        n_iterations=1,
        seed=1,
        parallel=True,
    )
    srmi.add("y", **settings)
    srmi.run()
    assert all(d.lazy().collect()["y"].null_count() == 0 for d in srmi.df_implicates)
    print(f"{label}: ok")
