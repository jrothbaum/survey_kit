"""
Predictors(exclude_first_iteration=[...]) adds to the automatic first-iteration
exclusions (variables not imputed yet) rather than replacing them.
"""

import os
import re

import narwhals as nw
import polars as pl

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import logger, config

set_seed(20261221)
rng = RandomNumberGenerator()
n = 500
x = rng.normal(size=n)
df = pl.DataFrame({"idx": range(n), "x": x, "a": x + rng.normal(size=n), "b": x + rng.normal(size=n)})
df = df.with_columns(
    pl.when(pl.Series(rng.random(n) < 0.2)).then(None).otherwise(pl.col(v)).alias(v) for v in ["a", "b"]
).with_columns(derived=pl.col("b") * 2)

variables = [
    Variable(
        impute_var="a",
        model=["x", "b", "derived"],
        modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(),
        predictors=Variable.Predictors(exclude_first_iteration=["derived"]),
    ),
    Variable(
        impute_var="b",
        model=["x", "a"],
        modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(),
        transforms=Variable.Transforms(post=(nw.col("b") * 2).alias("derived")),
    ),
]
srmi = SRMI(
    df=df,
    variables=variables,
    index="idx",
    replication=SRMI.Replication(n_implicates=1, n_iterations=2),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(path_model=f"{config.path_temp_files}/py_exclude_first_iteration", force_start=True),
)
srmi.run()
with open(os.path.join(srmi.storage.path_model, "logs", "1", "000.parent.log"), encoding="utf-8") as f:
    log = f.read()

exclusions = re.findall(r"Excluding from the first pass: \[(.*)\]", log)
assert len(exclusions) == 2, exclusions
#   a: b is pending (automatic) and derived is named; b: nothing pending
assert set(re.findall(r"'(\w+)'", exclusions[0])) == {"b", "derived"}, exclusions[0]
assert exclusions[1] == "", exclusions[1]
logger.info("exclude_first_iteration.py: all checks passed")
