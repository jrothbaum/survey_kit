"""
Variable(parent=...): a chain a -> b -> c plus a two_part amount whose y/n
needs a. Each variable is imputed only where its parent is "yes", is forced
to its no-value where the parent is "no", and has its ancestors and
descendants dropped from its predictors.
"""

import numpy as np
import polars as pl

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import config

path_scratch = config.path_temp_files
set_seed(20261221)
rng = RandomNumberGenerator()

n = 600
x = rng.normal(size=n)
a = x + rng.normal(size=n) > 0
b = a & (x + rng.normal(size=n) > 0.3)
c = np.where(b, np.exp(x + rng.normal(size=n)), 0.0)
amt = np.where(a & (rng.uniform(size=n) < 0.6), np.exp(rng.normal(size=n)), 0.0)

#   A missing parent leaves its children unknown; children are also missing
#       on some rows with an observed "yes" parent
miss_a = rng.uniform(size=n) < 0.3
miss_b = miss_a | (a & (rng.uniform(size=n) < 0.2))
miss_c = miss_b | (b & (rng.uniform(size=n) < 0.2))
miss_amt = miss_a | (a & (rng.uniform(size=n) < 0.2))
df = pl.DataFrame(
    {
        "id": np.arange(n),
        "x": x,
        "a": pl.Series(a).set(pl.Series(miss_a), None),
        "b": pl.Series(b).set(pl.Series(miss_b), None),
        "c": pl.Series(c).set(pl.Series(miss_c), None),
        "amt": pl.Series(amt).set(pl.Series(miss_amt), None),
    }
)

everything = ["x", "a", "b", "c", "amt"]
logit = Parameters.Regression(model=Parameters.RegressionModel.Logit)
ols = Parameters.Regression()
REG = Variable.ModelType.Regression
df, amt_variables = Variable.two_part(
    df, "amt", model=everything, parameters=ols, parent="a"
)


def variables():
    return [
        Variable(impute_var="a", model=everything, parameters=logit, modeltype=REG),
        Variable(impute_var="b", model=everything, parameters=logit, modeltype=REG, parent="a"),
        Variable(impute_var="c", model=everything, parameters=ols, modeltype=REG, parent="b"),
    ] + amt_variables


def srmi_for(variable_list, name):
    return SRMI(
        df=df,
        variables=variable_list,
        index=["id"],
        replication=SRMI.Replication(n_implicates=1, n_iterations=2, seed=5),
        parallel=SRMI.Parallel(enabled=False),
        bootstrap=SRMI.Bootstrap(enabled=False),
        storage=SRMI.Storage(path_model=f"{path_scratch}/py_universe_{name}", force_start=True),
    )


srmi = srmi_for(variables(), "chain")
srmi.run()
out = srmi.df_implicates[0].lazy().collect().sort("id")

#   Predictors: ancestors (constant in the universe) and descendants dropped
models = {v.impute_var: v.model for v in srmi.variables}
assert models["a"] == ["x"], models["a"]
assert models["b"] == ["x", "amt"], models["b"]
assert models["c"] == ["x", "amt"], models["c"]
assert models["___amt_yn___"] == ["x", "b", "c"], models["___amt_yn___"]
assert models["amt"] == ["x", "b", "c"], models["amt"]

#   Consistent with the parents' final values
assert out.select(pl.col("a").is_null().any() | pl.col("b").is_null().any()).item() is False
assert out.filter(~pl.col("a"), pl.col("b")).height == 0
assert out.filter(~pl.col("b"), pl.col("c") != 0).height == 0
assert out.filter(~pl.col("a"), pl.col("amt") != 0).height == 0
assert "___amt_yn___" not in out.columns

#   Children of an imputed "yes" were imputed, not left at the no-value
new_yes = out.filter(pl.Series(miss_a), pl.col("a"))
assert new_yes.height > 20
assert 0 < new_yes["b"].mean() < 1
assert (new_yes.filter(pl.col("b"))["c"] > 0).all()

#   Observed values are untouched
observed = ~pl.Series(miss_c)
assert (out.filter(observed)["c"] == df.filter(observed)["c"]).all()

#   A child before its parent is an error
try:
    srmi_for(variables()[::-1][2:], "order")
    raise AssertionError("expected a ValueError")
except ValueError as error:
    assert "before its parent" in str(error), error

print("universe_parents.py: all checks passed")
