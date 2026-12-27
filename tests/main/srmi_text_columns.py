"""
Text columns are categories, imputed or as predictors.

    - simple_model(): text with missing values is an unordered category, and
      text predictors are categories in every model, without declaring either
    - add(): a predictor list with text gives the same values as a formula with
      C(), for each model that only takes numbers
    - a text variable with a model that only imputes numbers: an error when
      it's added, unless the user's own step makes it a number first
    - what's imputed is one of the categories, and related to the predictors
"""

import narwhals as nw
import polars as pl

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomData

from _backends import backends, to_backend

c = pl.col
MT = Variable.ModelType
marital = ["div", "mar", "sin"]

truth = (
    RandomData(n_rows=1_500, seed=20261227)
    .index("id")
    .integer("age", 18, 80)
    .integer("sex", 0, 1)
    .integer("u", 0, 2)
    .normal("e", mean=0, sd=1)
    .to_df(compress=False)
    .select(
        "id",
        "age",
        sex=pl.when(c("sex") == 1).then(pl.lit("f")).otherwise(pl.lit("m")),
        #   Everyone over 50 is married
        marital=pl.when(c("age") > 50)
        .then(pl.lit("mar"))
        .otherwise(c("u").replace_strict(dict(enumerate(marital)), return_dtype=pl.String)),
        income=c("sex") * 20.0 + c("e"),
    )
)
df = truth.with_columns(
    marital=pl.when(c("id") % 5 > 0).then("marital"),
    income=pl.when(c("id") % 7 > 0).then("income"),
)
replication = SRMI.Replication(n_implicates=1, n_iterations=2, seed=1)


def run(srmi: SRMI) -> pl.DataFrame:
    srmi.run()
    out = nw.from_native(srmi.df_implicates[0]).lazy().collect().to_polars()
    return out.with_columns(c(pl.Categorical, pl.Enum).cast(pl.String)).sort("id")


def check(out: pl.DataFrame):
    assert out.select("marital", "income").null_count().row(0) == (0, 0)
    assert set(out["marital"]) == set(marital), set(out["marital"])
    imputed = out.filter(c("id") % 5 == 0)
    share = (imputed.filter(c("age") > 50)["marital"] == "mar").mean()
    assert share > 0.9, share
    means = dict(
        out.filter(c("id") % 7 == 0).group_by("sex").agg(c("income").mean()).iter_rows()
    )
    assert means["f"] - means["m"] > 15, means


if __name__ == "__main__":
    for backend in backends("polars,pandas"):
        for dtype in [pl.String, pl.Categorical]:
            data = to_backend(df.with_columns(c("sex", "marital").cast(dtype)), backend)
            srmi = SRMI.simple_model(data, index="id", replication=replication, parallel=False)
            chosen = {row["variable"]: row for row in srmi.simple_model_summary().to_dicts()}
            row = chosen["marital"]
            assert (row["class"], row["class_from"]) == ("unordered_categorical", "detected"), row
            assert row["modeltype"] == "Multinomial" and row["categorical_predictors"] == ["sex"], row
            assert set(chosen["income"]["categorical_predictors"]) == {"sex", "marital"}, chosen
            check(run(srmi))
            print(f"ok - simple_model, {backend}, {dtype}")

    #   Text is still a category without auto_binary, and classes= still wins
    srmi = SRMI.simple_model(
        df, index="id", auto_binary=False, parallel=False,
        classes={"marital": Variable.Class.ordered_categorical},
        ordered_categories={"marital": marital},
    )  # fmt: skip
    assert srmi.simple_model_summary()["class"].to_list() == ["ordered_categorical", "continuous"]
    srmi = SRMI.simple_model(df, index="id", auto_binary=False, parallel=False)
    assert srmi.simple_model_summary()["class"].to_list() == ["unordered_categorical", "continuous"]
    print("ok - classes= and auto_binary=False")

    #   Text with a model for numbers, with and without a universe
    adult = pl.when(c("age") >= 30).then("marital").otherwise(pl.lit(""))
    for options in [{}, {"value": adult, "universe": c("age") >= 30}]:
        for modeltype in [MT.LightGBM, MT.Regression]:
            parameters = getattr(Parameters, modeltype.name)()
            srmi = SRMI(df, index="id", predictors=["age", "sex"], parallel=False)
            try:
                srmi.add("marital", no_value="", modeltype=modeltype, parameters=parameters, **options)
            except ValueError as e:
                assert "marital is text" in str(e) and "Multinomial" in str(e), e
            else:
                raise AssertionError(f"no error: {modeltype}, {options}")
            #   It can be added again, the way the error says
            srmi.add("marital", no_value="", modeltype=MT.Multinomial, parameters=Parameters.Multinomial(), **options)
            assert srmi.added == ["marital"] and len(srmi.variables) == 1

    #   A hot deck is fine, and so is a step that makes it a number
    is_married = Variable.PrePost.NarwhalsExpression(
        (nw.col("marital") == "mar").cast(nw.Int64).alias("marital")
    )
    hot_deck = Parameters.HotDeck(model_list=[["sex"]])
    SRMI(
        df, index="id", parallel=False,
        variables=[
            Variable("marital", model=["sex"], modeltype=MT.HotDeck, parameters=hot_deck),
            Variable(
                "marital", model=["age"], modeltype=MT.LightGBM, parameters=Parameters.LightGBM(),
                transforms=Variable.Transforms(pre=[is_married]),
            ),
        ],
    )  # fmt: skip
    print("ok - text needs a model for categories")

    small = {"n_estimators": 20, "n_jobs": 2}
    models = {
        "income": [
            (MT.Regression, Parameters.Regression()),
            (MT.RandomForest, Parameters.RandomForest(parameters=small)),
        ],
        "marital": [
            (MT.Multinomial, Parameters.Multinomial(parameters=small)),
            (MT.OrderedCategorical, Parameters.OrderedCategorical(marital, parameters=small)),
        ],
    }
    for name, choices in models.items():
        other = "marital" if name == "income" else "income"
        complete = df.with_columns(truth[other])
        text = ["sex", "marital"] if name == "income" else ["sex"]
        model = ["age", "sex", other]
        formula = "~1+" + "+".join(f"C({x})" if x in text else x for x in model)
        for modeltype, parameters in choices:
            as_list, as_formula = [
                run(
                    SRMI(complete, index="id", replication=replication, parallel=False).add(
                        name, model=m, modeltype=modeltype, parameters=parameters,
                        **({"no_value": ""} if name == "marital" else {}),
                    )  # fmt: skip
                )
                for m in [model, formula]
            ]
            check(as_list)
            assert as_list[name].equals(as_formula[name]), modeltype
            print(f"ok - {modeltype.name}: a list with text is the same as C()")

    print("PASSED")
