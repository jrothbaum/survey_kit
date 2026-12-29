"""
SRMI(categorical=, ordered=) and SRMI.add_category(): impute a category, and
use it as one everywhere else.

    - the type is from SRMI(), and add_category() overrides it
    - the model: Multinomial, or OrderedCategorical if it's ordered
    - no_value= is needed with a universe, and only then
    - number codes and text are categories in the other variables' models, and
      ordered ones are ranks for trees and categories for regressions
    - a partner's column and the other one's in a pair are too
    - what's imputed is one of the categories, and related to the predictors
    - steps=: each one is a model for the people it can make a difference for, with
      LightGBM if there's an order, for couples too
    - mistakes are caught as they're made, and leave the SRMI as it was
"""

import json
import tempfile
from pathlib import Path

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.selection import Selection
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.utilities.tuning import HyperparameterSpace, IntRange, Tuner
from survey_kit.utilities.random import RandomData, RandomNumberGenerator, set_seed

from _backends import backends, to_backend

c = pl.col
MT = Variable.ModelType
#   Not in alphabetical order
levels = ["none", "some", "degree"]
#   Not amounts: the middle code has the highest income
codes = [4720, 10, 2300]

truth = (
    RandomData(n_rows=1_500, seed=20261227)
    .index("id")
    .integer("age", 18, 80)
    .integer("u", 0, 2)
    .integer("v", 0, 2)
    .normal("e", mean=0, sd=1)
    .to_df(compress=False)
    .with_columns(
        worked=c("age") < 65,
        #   Everyone under 30 has the same occupation, and over 50 the same education
        occ=pl.when(c("age") < 30).then(0).otherwise(c("u")),
        edu=pl.when(c("age") > 50).then(2).otherwise(c("v")),
    )
    .select(
        "id",
        "age",
        "worked",
        occupation=pl.when("worked").then(
            c("occ").replace_strict(dict(enumerate(codes)), return_dtype=pl.Int64)
        ).otherwise(-1),
        education=c("edu").replace_strict(dict(enumerate(levels)), return_dtype=pl.String),
        income=pl.when((c("occ") == 2) & c("worked")).then(30.0).otherwise(0.0) + 10 * c("edu") + c("e"),
    )
)  # fmt: skip
df = truth.with_columns(
    occupation=pl.when(c("id") % 5 > 0).then("occupation"),
    education=pl.when(c("id") % 6 > 0).then("education"),
    income=pl.when(c("id") % 7 > 0).then("income"),
)
settings = dict(index="id", predictors=["age"], n_implicates=1, n_iterations=2, seed=1, parallel=False)
small = {"n_estimators": 20, "n_jobs": 2}


def set_up(data=df, modeltype=MT.LightGBM, parameters=None, **income) -> SRMI:
    srmi = SRMI(data, categorical=["occupation"], ordered={"education": levels}, **settings)
    srmi.add("occupation", universe="worked", no_value=-1, parameters=Parameters.Multinomial(parameters=small))
    srmi.add("education", parameters=Parameters.OrderedCategorical(parameters=small))
    srmi.add("income", modeltype=modeltype, parameters=parameters, **income)
    return srmi


def run(srmi: SRMI) -> pl.DataFrame:
    srmi.run()
    out = nw.from_native(srmi.df_implicates[0]).lazy().collect().to_polars()
    return out.with_columns(c(pl.Categorical, pl.Enum).cast(pl.String)).sort("id")


def check(out: pl.DataFrame):
    assert out.select("occupation", "education", "income").null_count().row(0) == (0, 0, 0)
    assert set(out.filter("worked")["occupation"]) == set(codes)
    assert set(out.filter(~c("worked"))["occupation"]) == {-1}
    assert set(out["education"]) == set(levels)
    share = (out.filter(c("id") % 5 == 0, c("age") < 30)["occupation"] == codes[0]).mean()
    assert share > 0.9, share
    share = (out.filter(c("id") % 6 == 0, c("age") > 50)["education"] == "degree").mean()
    assert share > 0.9, share
    #   Income follows both, where neither they nor it were imputed
    error = out.join(truth, on="id").filter(c("id") % 7 == 0, c("id") % 5 > 0, c("id") % 6 > 0)
    error = (error["income"] - error["income_right"]).abs().median()
    assert error < 3, error


def fails(says: str, name: str = "education", data=df, **options):
    srmi = SRMI(data, **settings)
    before = srmi.df
    try:
        srmi.add_category(name, **options)
    except ValueError as e:
        assert says in str(e), e
    else:
        raise AssertionError(f"no error: {name}, {options}")
    assert srmi.df is before and (srmi.added, srmi.variables, srmi.categories) == ([], [], {})


def steps_with_lightgbm() -> None:
    """Weeks worked: most people say 52, more so with a partner who does, and the rest depends on x and the job."""
    set_seed(4)
    rng = RandomNumberGenerator()
    n = 4000
    x, job, pair = rng.normal(size=n), rng.integers(0, 12, n), np.repeat(rng.normal(size=n // 2), 2)
    full_year = x + (job % 3 == 0) + 1.5 * pair + 0.5 * rng.normal(size=n) > -1
    weeks = np.where(full_year, 52, np.clip(np.round(26 + 12 * x + 6 * (job % 3 == 0) + 5 * rng.normal(size=n)), 1, 51))
    people = pl.DataFrame({"hh": np.repeat(np.arange(n // 2), 2), "line": np.tile([1, 2], n // 2), "x": x, "job": job})
    people = people.with_columns(
        partner=3 - c("line"), weeks=pl.Series(weeks).cast(pl.Int64), hidden=pl.Series(np.repeat(rng.random(n // 2) < 0.25, 2))
    ).with_columns(
        level=pl.when(c("weeks") == 52).then(pl.lit("all")).when(c("weeks") >= 26).then(pl.lit("some")).otherwise(pl.lit("few"))
    )
    y = c("weeks")

    def imputed(name="weeks", path=None, **options):
        srmi = SRMI(
            people, index=["hh", "line"], predictors=["x"], categorical=["job"], n_implicates=2, n_iterations=3, seed=2,
            parallel=False, household=SRMI.Household("hh", line="line", partner="partner", others_answers=[]), path_model=path,
            parameters=Parameters.LightGBM(parameters={"num_iterations": 40, "num_leaves": 8, "num_threads": 2}),
        )  # fmt: skip
        srmi.add_category(name, ordered=True, missing=c("hidden"), **options)
        srmi.run()
        out = srmi.df_implicates[0].lazy().collect().sort("hh", "line")
        assert set(out[name]) <= set(people[name]) and not {"___in_step___", "___cell___", "___weeks_step_1___"} & set(out.columns)
        assert out.filter(~c("hidden"))[name].to_list() == people.filter(~c("hidden"))[name].to_list()
        return srmi, out.filter("hidden")

    def described(df) -> list[float]:
        both = (y == 52) & (y.reverse().over("hh") == 52)
        return list(df.select(a=(y == 52).mean(), b=both.mean(), c=(y < 26).mean(), d=pl.corr("weeks", "x"), e=y.filter(y < 52).std()).row(0))

    steps = [y == 52, y >= 26]
    truth = described(people.filter("hidden"))
    for split_within in [True, False]:
        srmi, out = imputed(steps=steps, split_within=split_within)
        assert srmi.variables[0].modeltype == MT.LightGBM and len(srmi.variables) == 1
        assert srmi.variables[0].impute_var == "weeks" and srmi.convergence()["vrb"].unique().to_list() == ["weeks"]
        found = described(out)
        print("weeks in steps:", np.round(truth, 2), np.round(found, 2))
        assert np.abs(np.subtract(truth, found))[:4].max() < 0.06 and abs(found[4] / truth[4] - 1) < 0.2
    #   Groups, and another model if it's asked for
    found = described(imputed(steps=steps, split_within=True, group_levels="job")[1])
    assert np.abs(np.subtract(truth, found))[:4].max() < 0.07, found
    for other in [dict(modeltype=MT.OrderedCategorical), dict(parameters=Parameters.OrderedCategorical(categories=sorted(set(weeks.astype(int).tolist()))))]:
        assert imputed(steps=steps, **other)[0].variables[0].modeltype == MT.OrderedCategorical
    #   Text, with settings that are tuned, saved and loaded
    level = c("level")
    tuner = Tuner(HyperparameterSpace(num_leaves=IntRange(2, 8)), n_trials=2)
    with tempfile.TemporaryDirectory() as folder:
        srmi, out = imputed(
            "level", path=f"{folder}/a", categories=["few", "some", "all"], steps=[level == "all", level != "few"],
            parameters=Parameters.LightGBM(tune=True, tuner=tuner, parameters={"num_iterations": 20, "num_threads": 2}),
        )  # fmt: skip
        assert srmi.variables[0].modeltype == MT.LightGBM
        #   Each step has its own settings, tuned as it's imputed: a yes/no, for the people it's asked of
        saved = {p.stem: json.loads(p.read_text()) for p in Path(folder).glob("**/tuning/level/*.json")}
        donors = people.filter(~c("hidden"))["level"]
        assert set(saved) == {"step_1", "step_2"} and saved["step_2"]["asked_of"] == ["few", "some"], saved
        assert [saved[s]["loss"] for s in sorted(saved)] == [["binary"]] * 2 and saved["step_2"]["yes"] == ["some"], saved
        assert [saved[s]["rows"] for s in sorted(saved)] == [donors.len(), (donors != "all").sum()], saved
        shares = [df["level"].value_counts(normalize=True).sort("level")["proportion"].to_numpy() for df in (out, people)]
        assert np.abs(shares[0] - shares[1]).max() < 0.08, shares
        loaded = SRMI.load(f"{folder}/a")
        loaded.extend(4)
        assert not loaded.df_implicates[0].lazy().collect()["level"].null_count()
    print("ok - steps with LightGBM")


if __name__ == "__main__":
    #   The models, and who has a value
    srmi = set_up()
    assert [v.modeltype for v in srmi.variables] == [MT.Multinomial, MT.OrderedCategorical, MT.LightGBM]
    assert srmi.variables[1].parameters["categories"] == levels
    by_hand = SRMI(df, **settings).add_category("education", ordered=True, categories=levels)
    assert by_hand.variables[0].parameters["categories"] == levels and by_hand.categories == {"education": levels}
    #   add_category() wins, and modeltype= is only for imputing it
    over = SRMI(df, ordered={"education": levels}, **settings).add_category("education", ordered=False)
    assert over.variables[0].modeltype == MT.Multinomial and over.categories == {"education": None}
    over = SRMI(df, ordered={"education": levels}, **settings).add("education", modeltype=MT.Multinomial)
    assert over.variables[0].modeltype == MT.Multinomial and over.categories == {"education": levels}
    #   Orders that the data has
    numbered = df.with_columns(education=c("education").replace_strict(levels, [3, 9, 20], return_dtype=pl.Int64))
    for ordered in [["education"], {"education": None}]:
        natural = SRMI(numbered, ordered=ordered, **settings).add("education")
        assert natural.variables[0].parameters["categories"] == [3, 9, 20] and natural.categories == {"education": []}
    enum = df.with_columns(c("education").cast(pl.Enum(levels)))
    assert SRMI(enum, **settings).add_category("education", ordered=True).categories == {"education": levels}
    assert SRMI(df, **settings).add_category("education").variables[0].modeltype == MT.Multinomial
    #   add() doesn't need no_value= for text without a universe either
    text = SRMI(df, **settings).add("education", modeltype=MT.Multinomial, parameters=Parameters.Multinomial())
    assert text.df["education"].equals(df["education"])
    flagged = SRMI(truth, **settings).add_category("education", missing=c("id") % 6 == 0)
    assert flagged.df["education"].equals(df["education"])
    print("ok - the models, and what's missing")

    fails("no_value=", universe="worked")
    fails("no_value=", "occupation", universe="worked")
    fails("can't be text", "occupation", universe="worked", no_value="")
    fails("'degree'", ordered=True, categories=levels[:2])
    fails("two different", ordered=True, categories=["none", "none"])
    fails("order isn't known", ordered=True)
    fails("add ordered=True", categories=levels)
    fails("ordered=False", ordered=False, categories=levels)
    fails("LightGBM imputes numbers", modeltype=MT.LightGBM)
    fails("different categories", ordered=True, categories=levels, parameters=Parameters.OrderedCategorical(levels[::-1]))
    fails("Parameters.OrderedCategorical()", ordered=True, categories=levels, parameters=Parameters.Multinomial())
    fails("needs ordered=True", parameters=Parameters.OrderedCategorical(levels))
    fails("order isn't known", modeltype=MT.OrderedCategorical)
    fails("True/False", "worked")
    fails("category alone", steps=[c("age") > 30])
    fails("the same for all", steps=[c("education") == "no such level"])
    fails("needs steps=", split_within=True)
    fails(
        "have to be yes/nos", ordered=True, categories=levels,
        steps=[c("education").replace_strict(dict(zip(levels, range(3))))], modeltype=MT.LightGBM,
    )  # fmt: skip
    for says, options in {
        "both": dict(categorical=["education"], ordered=["education"]),
        "order isn't known": dict(ordered=["education"]),
    }.items():
        try:
            SRMI(df, **options, **settings)
        except ValueError as e:
            assert says in str(e), e
        else:
            raise AssertionError(f"no error: {options}")
    try:
        SRMI(df, categorical=["regoin"], **settings).add("income").run()
    except ValueError as e:
        assert "regoin" in str(e), e
    else:
        raise AssertionError("no error for a column that isn't there")
    print("ok - mistakes")

    #   How each model gets them. With a formula, or in the user's own
    #       categorical_feature, they're as they were given.
    declared = {"categorical_feature": ["education"]}
    small_boost = {"n_estimators": 100, "n_jobs": 2}
    cases = {
        "LightGBM": (MT.LightGBM, Parameters.LightGBM(), ["occupation"], ["education"]),
        "LightGBM, declared": (MT.LightGBM, Parameters.LightGBM(parameters=declared), ["education", "occupation"], []),
        "Regression": (MT.Regression, Parameters.Regression(), ["education", "occupation"], []),
        "RandomForest": (MT.RandomForest, Parameters.RandomForest(parameters=small), ["occupation"], ["education"]),
    }
    try:
        import xgboost  # noqa: F401

        cases["XGBoost"] = (MT.XGBoost, Parameters.XGBoost(parameters=small_boost), ["occupation"], ["education"])
    except ImportError:
        pass
    try:
        import catboost  # noqa: F401

        boost = Parameters.CatBoost(parameters={"iterations": 100, "thread_count": 2})
        cases["CatBoost"] = (MT.CatBoost, boost, ["occupation"], ["education"])
    except ImportError:
        pass
    for label, (modeltype, parameters, categories, ranks) in cases.items():
        srmi = set_up(modeltype=modeltype, parameters=parameters)
        out = run(srmi)
        check(out)
        income = srmi.variables[-1]
        found = sorted(income.declared_categories() + income.categories_as_indicators())
        assert (found, income.categories_as_ranks()) == (categories, ranks), (label, found)
        if ranks:
            ranked = income.with_categories(srmi.df)["education"]
            assert ranked.equals(df["education"].replace_strict(levels, [0.0, 1.0, 2.0], return_dtype=pl.Float64))
        #   The other categories' models are trees too
        assert srmi.variables[0].categories_as_ranks() == ["education"]
        assert srmi.variables[1].categories_as_indicators() == ["occupation"]
        #   Codes are counted, not averaged
        stats = srmi.implicates[0].df_category_stats[2]
        assert set(stats["Variable"]) == {"occupation"}, stats
        print(f"ok - {label}")

    formula = "~1+age+C(occupation)+C(education)"
    as_formula = run(set_up(modeltype=MT.Regression, parameters=Parameters.Regression(), model=formula))
    as_list = run(
        set_up(
            modeltype=MT.Regression, parameters=Parameters.Regression(), model=["age", "occupation", "education"]
        )
    )
    assert as_list.equals(as_formula)
    print("ok - a regression's list is the same as C()")

    #   Numbers in order are left alone, and out of order are ranks
    numbers = pl.DataFrame({"y": [1.0], "a": [3], "b": [3]})
    y = Variable("y", model=["a", "b"], modeltype=MT.LightGBM, parameters=Parameters.LightGBM())
    y.categories = {"a": [1, 2, 3], "b": [3, 9, 1]}
    assert y.with_categories(numbers).row(0) == (1.0, 3, 0.0)
    assert y.with_categories(numbers.with_columns(b=pl.lit(None, pl.Int64)))["b"][0] is None
    assert y.with_categories(numbers.with_columns(b=5))["b"][0] == -1

    #   Only a predictor
    complete = df.with_columns(truth["occupation"], truth["education"])
    srmi = SRMI(
        complete, categorical=["occupation"], ordered={"education": levels},
        **{**settings, "predictors": ["age", "occupation", "education"]},
    ).add("income")  # fmt: skip
    check(run(srmi))
    income = srmi.variables[-1]
    assert (income.declared_categories(), income.categories_as_ranks()) == (["occupation"], ["education"])
    print("ok - categories that aren't imputed")

    #   In steps
    y = c("education")
    for split_within in [False, True]:
        srmi = SRMI(df, categorical=["occupation"], ordered={"education": levels}, **settings)
        srmi.add_category(
            "occupation", universe="worked", no_value=-1, steps=[c("occupation") > 1000], split_within=split_within
        )
        #   (polars or narwhals, one that splits nothing more, and a category)
        steps = [y != "none", nw.col("education").is_in(["degree"]), y == "degree"]
        srmi.add_category("education", steps=steps if split_within else [y.str.slice(0, 1)]).add("income")
        #   (with an order, yes/nos are LightGBM's)
        ordered_model = MT.LightGBM if split_within else MT.OrderedCategorical
        assert [v.modeltype for v in srmi.variables[:2]] == [MT.Multinomial, ordered_model]
        check(run(srmi))
    print("ok - steps")
    steps_with_lightgbm()

    #   Variable selection gets them as categories
    y = Variable("y", model=["a", "b"], modeltype=MT.Regression, parameters=Parameters.Regression())
    y.categories = {"a": None}
    assert y.process_model(numbers, NoConstant=True)[0].formula == "y~0+C(a)+b"
    selected = set_up(
        modeltype=MT.Regression, parameters=Parameters.Regression(),
        preselection=Selection(method=Selection.Method.Stepwise),
    )  # fmt: skip
    check(run(selected))
    print("ok - selection")

    #   A pair's other value is a category. More than one can't be added up
    pairs = df.with_columns(pair=c("id") // 2, family=c("id") // 4)
    srmi = SRMI(pairs, groups={"pair": SRMI.Group(index="pair", sources=["occupation"], prefix="sp_")}, **settings)
    srmi.add_category("occupation", universe="worked", no_value=-1).add("income")
    out = run(srmi)
    assert sorted(srmi.variables[-1].declared_categories()) == ["occupation", "sp_occupation"]
    assert out["occupation"].null_count() == 0
    srmi = SRMI(pairs, groups={"family": SRMI.Group(index="family", sources=["occupation"])}, **settings)
    srmi.add_category("occupation", universe="worked", no_value=-1).add("income")
    try:
        srmi.run()
    except ValueError as e:
        assert "adds up" in str(e), e
    else:
        raise AssertionError("no error for a sum of codes")
    print("ok - pairs and families")

    #   Other backends and text dtypes, and in parallel from saved files
    for backend in backends("polars,pandas"):
        for dtype in [pl.String, pl.Categorical, pl.Enum(levels)]:
            check(run(set_up(to_backend(df.with_columns(c("education").cast(dtype)), backend))))
            print(f"ok - {backend}, {dtype}")
    with tempfile.TemporaryDirectory() as folder:
        srmi = SRMI(df, **{**settings, "parallel": True, "n_implicates": 2}, path_model=folder)
        srmi.add_category("occupation", universe="worked", no_value=-1)
        srmi.add_category("education", ordered=True, categories=levels).add("income")
        check(run(srmi))
        loaded = SRMI.load(f"{folder}.srmi")
        assert loaded.variables[-1].categories == {"occupation": None, "education": levels}
    print("ok - parallel, and loaded")

    print("PASSED")
