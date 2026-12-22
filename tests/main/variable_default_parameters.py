"""
Variable(modeltype=...) without parameters= uses that model's defaults.

It used to reach the fit with no settings and fail there (KeyError:
'donate_list'), and SRMI.Defaults(parameters=...) went to variables with
another modeltype than the one they were for. Checks that:
    - every model type runs without parameters, the same as with its
      Parameters function's defaults - or, if it can't work without a choice
      from the user, says at once what to pass
    - SRMI.Defaults(parameters=...) is used for its own modeltype only
    - TwoSampleRegression with too few rows per bin is an error that says so
      (it retried until Python's recursion limit)
    - two_part and shared_value, which build further models from the same
      settings, work without them too (shared_value also without a Where)
"""

import tempfile

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation.groups import Group
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable

ModelType = Variable.ModelType

rng = np.random.default_rng(1)
n = 3_000
x = rng.normal(size=n)
y = x + rng.normal(size=n)
amount = np.where(x + rng.normal(size=n) > 0, np.exp(x), 0.0)
#   Couples: the first half of the pairs report the same amount
amount[: n // 2 : 2] = amount[1 : n // 2 : 2]
df = pl.DataFrame(
    {
        "index": np.arange(n),
        "couple": np.arange(n) // 2,
        "x": x,
        "g": rng.integers(0, 3, n),
        "y": y,
        "label": np.where(y > 0.5, "high", np.where(y > -0.5, "middle", "low")),
        "amount": amount,
    }
).with_columns(
    pl.when(pl.Series(rng.uniform(size=n) > 0.25)).then(c).alias(c) for c in ["y", "label", "amount"]
)


def impute(variables, df=df, groups=None, **defaults) -> pl.DataFrame:
    with tempfile.TemporaryDirectory() as path:
        srmi = SRMI(
            df=df,
            variables=variables,
            index=["index"],
            groups=groups,
            replication=SRMI.Replication(n_implicates=1, n_iterations=1, seed=1),
            defaults=SRMI.Defaults(**defaults),
            parallel=False,
            storage=SRMI.Storage(path_model=f"{path}/m", force_start=True),
        )
        srmi.run()
        return nw.from_native(srmi.df_implicates[0]).lazy().collect().to_native().sort("index")


def raises(f, text: str):
    try:
        f()
    except ValueError as e:
        assert text in str(e), e
    else:
        raise AssertionError(f"no error with: {text}")


needs = {
    ModelType.HotDeck: "Parameters.HotDeck(model_list=",
    ModelType.StatMatch: "Parameters.StatMatch(model_list=",
    ModelType.SklearnModel: "Parameters.SklearnModel(factory=",
    ModelType.OrderedCategorical: "Parameters.OrderedCategorical(categories=",
}
for modeltype in ModelType:
    v = "label" if modeltype == ModelType.Multinomial else "y"
    variable = dict(impute_var=v, modeltype=modeltype, model=["x", "g"])
    if modeltype in needs:
        raises(lambda: impute([Variable(**variable)]), needs[modeltype])
        continue
    without = impute([Variable(**variable)])
    given = getattr(Parameters, modeltype.name)()
    assert without.equals(impute([Variable(**variable, parameters=given)])), modeltype
    assert without[v].null_count() == 0, modeltype

two_sample = Variable(impute_var="y", modeltype=ModelType.TwoSampleRegression, model=["x"])
raises(lambda: impute([two_sample], df=df.head(300)), "too few observations per bin")

#   SRMI.Defaults: for its own modeltype, not for another one
settings = Parameters.Regression(error=Parameters.ErrorDraw.Random)
defaults = dict(modeltype=ModelType.Regression, parameters=settings)
regression = Variable(impute_var="y", model=["x"])
lightgbm = Variable(impute_var="amount", model=["x"], modeltype=ModelType.LightGBM)
impute([regression, lightgbm], **defaults)
assert regression.parameters["error"] == Parameters.ErrorDraw.Random
assert lightgbm.parameters.keys() == Parameters.LightGBM().keys()

#   The helpers that build more models
for modeltype in [ModelType.Regression, ModelType.LightGBM]:
    df_two, variables = Variable.two_part(df=df, impute_var="amount", model=["x"], modeltype=modeltype)
    assert impute(variables, df=df_two)["amount"].null_count() == 0

    groups = {"couple": Group(index="couple", sources=["amount"])}
    variable = Variable(impute_var="amount", model=["x", "couple_oth_amount"], modeltype=modeltype)
    df_shared, variables = Variable.shared_value(df, variable, groups, "couple")
    imputed = impute(variables, df=df_shared, groups=groups)
    assert imputed["amount"].null_count() == 0
    #   Half the couples report the same amount, so about half of the imputed
    #       ones should (independent draws would nearly never)
    was_missing = df.group_by("couple", maintain_order=True).agg(pl.col("amount").is_null().sum() == 1)
    same = imputed.group_by("couple", maintain_order=True).agg(pl.col("amount").n_unique() == 1)
    share = same.filter(was_missing["amount"])["amount"].mean()
    print(modeltype.name, "imputed couples with the same amount:", share)
    assert 0.4 < share < 0.85, share
    assert variable.parameters == {}, "the caller's variable was changed"

print("PASSED")
