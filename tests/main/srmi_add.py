"""
SRMI.add() and add_two_part(): set up an imputation one variable at a time.

    - what's missing and who a question applies to: flags, rows where
      everything is missing, universes (a missing y/n it depends on makes it
      missing, a "no" makes it a "no"), household questions (the
      householder's flag counts), y/n's read from amounts
    - the same SRMI as from Variables built by hand
    - it's the SRMI at every step: df and variables can be changed in between
    - mistakes are caught as they're made
"""

import tempfile

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable

from _backends import backend_of, backends, to_backend

c = pl.col


#   The rules, on a few rows
tiny = pl.DataFrame(
    {
        "hh": [1, 1, 2, 2, 3, 3],
        "head": [True, False] * 3,
        "age": [30, 40, 50, 60, 70, 80],
        "WORK": [1, 2, 1, 1, 2, 1],
        "I_WORK": [0, 0, 3, 0, 0, 0],
        "PAY": [100.0, 0, 300, 400, 0, 600],
        "I_PAY": [0, 0, 0, 1, 0, 0],
        "HOURS": [40, 0, 40, 40, 0, 20],
        "GIFT": [0.0, 5, 0, 6, 7, 8],
        "I_GIFT": [1, 1, 0, 0, 0, 0],
        "PENSION": [9.0, 9, 9, 9, 9, 0],
        "FOOD": [1, 1, 2, 2, 1, 1],
        "whole": [False, False, False, False, True, True],
        "x": np.arange(6.0),
    }
)
for expr in [pl, nw]:
    col = expr.col
    srmi = SRMI(
        tiny,
        index=["hh", "age"],
        groups={"hh": SRMI.Group(index="hh", representative=nw.col("head"))},
        predictors=["x", "age"],
        missing=col("whole"),
        parallel=False,
    )
    returned = srmi.add_two_part(
        "pay", yn_var="worked", value=col("PAY"), yn=col("WORK") == 1,
        missing=col("I_PAY") > 0, yn_missing=col("I_WORK") > 0,
    )
    assert returned is srmi
    srmi.add("hours", value=col("HOURS"), universe="worked" if expr is pl else col("worked"), before="pay")
    srmi.add_two_part("gift", yn_var="any_gift", value=col("GIFT"), missing=col("I_GIFT") > 0)
    srmi.add_two_part("pension", yn_var="has_pension", value=col("PENSION"), universe=col("age") >= 60)
    srmi.add("food", value=col("FOOD") == 1, unit="hh")
    want = {
        #   3: flagged; 5, 6: everything is
        "worked": [True, False, None, True, None, None],
        #   4: flagged; 3: whether they worked isn't known
        "pay": [100, 0, None, None, None, None],
        "hours": [40, 0, None, 40, None, None],
        #   1: a flagged 0 doesn't say if there was one; 2: a flagged 5 does
        "any_gift": [None, True, False, True, None, None],
        "gift": [None, None, 0, 6, None, None],
        "has_pension": [False, False, False, True, None, None],
        "pension": [0, 0, 0, 9, None, None],
        "food": [True, True, False, False, None, None],
    }
    for name, values in want.items():
        assert srmi.df[name].to_list() == values, (name, srmi.df[name].to_list())
    assert srmi.added == ["worked", "hours", "pay", "any_gift", "gift", "has_pension", "pension", "food"]
    assert [v.impute_var for v in srmi.variables] == srmi.added
    left = [name for name in srmi.df.columns if name.startswith("___")]
    assert left == ["___rownumber", "___asked_pension___"], left

#   A household question: the householder's answer counts, not the others'
other = tiny.with_columns(whole=pl.Series([False, True, True, False, False, False]))
srmi = SRMI(
    other, index="age", groups={"hh": SRMI.Group(index="hh", representative=nw.col("head"))},
    defaults=SRMI.Defaults(predictors=["x"], missing=c("whole")), parallel=False,
)
srmi.add("food", value=c("FOOD") == 1, unit="hh")
assert srmi.df["food"].to_list() == [True, True, None, None, True, True]


def fails(text: str, **kwargs):
    srmi = SRMI(tiny, index="age", defaults=SRMI.Defaults(predictors=["x"]), parallel=False)
    srmi.add("hours", value=c("HOURS"))
    before = (srmi.df.clone(), list(srmi.variables))
    try:
        srmi.add_two_part(**kwargs) if "yn_var" in kwargs else srmi.add(**kwargs)
    except ValueError as e:
        assert text in str(e), e
    else:
        raise AssertionError(f"no error: {text}")
    assert srmi.df.equals(before[0]) and srmi.variables == before[1]


fails("hours was already added", name="hours")
fails("universe='worked' has to be added first", name="pay", value=c("PAY"), universe="worked")
fails("universe='WORK' has to be True/False", name="pay", value=c("PAY"), universe="WORK")
fails("has to be True/False", name="pay", value=c("PAY"), universe=c("hours") + 35)
fails("before='pay' hasn't been added", name="food", value=c("FOOD"), before="pay")
fails("unit='hh' isn't in", name="food", value=c("FOOD"), unit="hh")
fails("yn=pl.col('WORK') == 1", name="pay", value=c("PAY"), yn_var="WORK")
fails("pass no_value=", name="letter", value=c("x").cast(pl.String), universe=c("x") > 1)
fails("letter is text (String), and LightGBM only", name="letter", value=c("x").cast(pl.String))
fails("letter is text (String), and LightGBM only", name="letter", value=c("x").cast(pl.String), no_value="")

srmi = SRMI(tiny, index="age", predictors=["x"], parallel=False)
srmi.add("food", value=c("FOOD") == 1).add("worked", value=c("WORK") == 1)
try:
    srmi.add("hours", value=c("HOURS"), universe="worked", before="food")
except ValueError as e:
    assert "ahead of 'worked', which its universe uses" in str(e), e
else:
    raise AssertionError("before= put a variable ahead of its universe's y/n")

#   A universe as the y/n it depends on and the rest, as polars or narwhals
chain = pl.DataFrame(
    {
        "id": range(8),
        "age": [30, 40, 50, 60, 70, 80, 65, 66],
        "worked": [True, True, True, None, True, False, True, None],
        "self": [True, False, None, None, True, False, True, None],
        "alone": [True, False, True, False, None, True, False, True],
    }
)
for col in [pl.col, nw.col]:

    def universe_of(universe):
        srmi = SRMI(chain, index="id", predictors=["age"], parallel=False)
        srmi.add("worked").add("self", universe="worked").add("alone")
        srmi.add("y", value=c("age") * 1.0, universe=universe)
        return srmi.variables[-1].parent, srmi.df["y"].to_list()

    after_worked = [30, 40, 50, None, 70, 0, 65, None]
    assert universe_of("worked") == ("worked", after_worked)
    assert universe_of(col("worked")) == ("worked", after_worked)
    assert universe_of(col("age") >= 60) == (None, [0, 0, 0, 60, 70, 80, 65, 66])
    both = ("worked", [0, 0, 0, None, 70, 0, 65, None])
    assert universe_of(col("worked") & (col("age") >= 60)) == both
    assert universe_of((col("age") >= 60) & (col("worked") == True)) == both  # noqa: E712
    #   A chain: the lowest one is enough
    lowest = ("self", [30, 0, None, None, 70, 0, 65, None])
    assert universe_of(col("self")) == universe_of(col("worked") & col("self")) == lowest
    #   Any other condition: a column with who's in it, missing where it isn't known yet
    asked = "___asked_y___"
    for universe, expected in [
        (~col("worked"), [0, 0, 0, None, 0, 80, 0, None]),
        (col("worked") | (col("age") > 60), [30, 40, 50, None, 70, 80, 65, 66]),
        (col("worked") & col("alone"), [30, 0, 50, 0, None, 0, 0, None]),
    ]:
        assert universe_of(universe) == (asked, expected), universe_of(universe)

#   A universe that uses something added after it
for universe in ["worked", c("worked"), c("worked") & (c("age") > 40)]:
    srmi = SRMI(chain, index="id", predictors=["age"], parallel=False)
    srmi.add("alone", universe=universe)
    try:
        srmi.add("worked")
    except ValueError as e:
        assert "alone's universe uses worked" in str(e), e
    else:
        raise AssertionError("no error for a universe added too early")

#   A real run, against the same thing built by hand
rng = np.random.default_rng(8)
n = 1_600
shared = np.repeat(rng.normal(size=n // 2), 2)
x = rng.normal(size=n)
worked = x + shared + rng.normal(size=n) > 0
#   Most couples have the same interest (joint accounts), some don't
own = np.where(np.repeat(rng.uniform(size=n // 2) < 0.3, 2), rng.normal(size=n), 0)
interest = np.where(shared > 0, np.round(np.exp(5 + shared + own)), 0.0)
data = pl.DataFrame(
    {
        "id": np.arange(n),
        "couple": np.arange(n) // 2,
        "x": x,
        "worked": worked,
        "pay": np.where(worked, np.exp(3 + x), 0.0),
        "interest": interest,
        "flag": rng.uniform(size=n) < 0.2,
        "flag_worked": rng.uniform(size=n) < 0.2,
        "whole": rng.uniform(size=n) < 0.05,
    }
)
settings = dict(index="id", replication=SRMI.Replication(n_implicates=1, n_iterations=2, seed=3), parallel=False)
LightGBM = Variable.ModelType.LightGBM


def couples() -> dict:
    return {"couple": SRMI.Group(index="couple", sources=["pay", "interest"])}


def result(srmi: SRMI) -> pl.DataFrame:
    srmi.run()
    return nw.from_native(srmi.df_implicates[0]).lazy().collect().to_polars().sort("id")


for backend in backends(default="all"):
    with tempfile.TemporaryDirectory() as path:
        srmi = SRMI(
            to_backend(data, backend),
            groups=couples(),
            defaults=SRMI.Defaults(predictors=["x"], missing=nw.col("whole"), shared="couple"),
            storage=SRMI.Storage(path_model=f"{path}/a", force_start=True),
            **settings,
        )
        srmi.add_two_part("pay", yn_var="worked", missing=nw.col("flag"), yn_missing=nw.col("flag_worked"))
        srmi.add_two_part("interest", yn_var="any_interest", missing=nw.col("flag"))
        added = result(srmi)
        assert backend_of(srmi.df_implicates[0]) == backend
        assert len(srmi.variables) == 6, "interest is shared: a y/n and three steps"
        assert set(srmi.variables[0].model) == {
            "x", "any_interest", "interest", "couple_n_oth", "couple_oth_pay", "couple_oth_interest"
        }, srmi.variables[0].model

        missing = c("whole") | c("flag")
        yn = pl.when(~c("whole") & ~c("flag_worked")).then("worked")
        df = data.with_columns(worked=yn).with_columns(
            pay=pl.when(~c("worked")).then(0.0).when(c("worked") & ~missing).then("pay"),
            any_interest=pl.when(~c("whole") & ~(c("flag") & (c("interest") == 0))).then(c("interest") != 0),
        ).with_columns(
            interest=pl.when(~c("any_interest")).then(0.0).when(c("any_interest") & ~missing).then("interest")
        )
        model = ["x", "worked", "pay", "any_interest", "interest", "couple_n_oth", "couple_oth_pay", "couple_oth_interest"]
        by_hand = dict(model=model, modeltype=LightGBM)
        df, pay = Variable.two_part(df, "pay", yn_var="worked", **by_hand)
        df, (any_interest, amount) = Variable.two_part(df, "interest", yn_var="any_interest", **by_hand)
        df, amounts = Variable.shared_value(df, amount, couples(), "couple")
        srmi = SRMI(
            to_backend(df, backend), variables=[*pay, any_interest, *amounts], groups=couples(),
            storage=SRMI.Storage(path_model=f"{path}/b", force_start=True), **settings,
        )
        manual = result(srmi)
        for name in ["worked", "pay", "any_interest", "interest"]:
            assert added[name].null_count() == 0
            assert added[name].is_null().sum() == 0 and added[name].dtype == manual[name].dtype
            same = (added[name] == manual[name]).mean()
            #   (LightGBM's threads can change the odd draw)
            assert same > 0.97, (backend, name, same)
        print(backend, "matches Variables built by hand")

#   Anything can be changed in between: it's the SRMI
with tempfile.TemporaryDirectory() as path:
    srmi = SRMI(
        data, defaults=SRMI.Defaults(predictors=["x"]),
        storage=SRMI.Storage(path_model=f"{path}/c", force_start=True), **settings,
    )
    srmi.add("worked", missing=c("flag_worked"))
    srmi.df = srmi.df.with_columns(x_squared=c("x") ** 2)
    srmi.defaults.predictors.append("x_squared")
    srmi.add("pay", universe="worked", missing=c("flag"), model=["x"])
    srmi.variables[-1].transforms.post.append(
        Variable.PrePost.NarwhalsExpression(nw.col("pay").clip(upper_bound=50).alias("pay"))
    )
    srmi.AddVariable(Variable("interest", model=["x", "pay"], modeltype=LightGBM))
    out = result(srmi)
    assert set(srmi.variables[0].model) == {"x", "x_squared", "interest"}, srmi.variables[0].model
    assert srmi.variables[1].model == ["x"]
    assert out["pay"].max() == 50 and (out.filter(~c("worked"))["pay"] == 0).all()
    assert out.select("worked", "pay").null_count().sum_horizontal().item() == 0

#   add_two_part(transforms=): pre once before the y/n and post once after the amount, however many
#       variables it takes, and the steps two_part() has of its own still run
steps = []


def step(df, name: str):
    d = nw.from_native(df).lazy().collect().to_polars()
    steps.append((name, d.filter(c("worked").is_null() | c("pay").is_null()).height))
    return df


cap = nw.when(nw.col("pay") > 50).then(50.0).otherwise(nw.col("pay")).alias("pay")
for label, n_variables, extra in [
    ("y/n and amount", 2, {}),
    ("no y/n missing", 1, dict(yn_missing=None)),
    ("first_alone", 3, dict(first_alone=True)),
]:
    steps.clear()
    with tempfile.TemporaryDirectory() as path:
        srmi = SRMI(
            data, predictors=["x"], path_model=f"{path}/t", index="id", n_implicates=1, n_iterations=2, parallel=False,
            groups={"couple": SRMI.Group(index="couple", sources=["pay"])},
        )
        transforms = Variable.Transforms(
            pre=Variable.PrePost.Function(step, parameters={"name": "pre"}),
            post=[cap, Variable.PrePost.Function(step, parameters={"name": "post"})],
            post_finalize=Variable.PrePost.Function(step, parameters={"name": "end"}),
        )
        srmi.add_two_part(
            "pay", yn_var="worked", missing=c("flag"),
            **{"yn_missing": c("flag_worked"), "transforms": transforms, **extra},
        )
        assert len(srmi.variables) == n_variables, (label, [v.impute_var for v in srmi.variables])
        assert len(transforms.pre) == 1 and len(transforms.post) == 2, "the caller's is unchanged"
        out = result(srmi)
    assert [name for name, _ in steps] == ["pre", "post", "pre", "post", "end"], (label, steps)
    assert steps[0][1] > 0 and all(missing == 0 for _, missing in steps[1:]), (label, steps)
    assert out["pay"].max() == 50 and (out.filter(~c("worked"))["pay"] == 0).all(), label

#   A universe with an imputed y/n, and for a household variable, as polars or narwhals
people = data.with_columns(head=c("id") % 2 == 0, age=pl.Series(rng.integers(20, 80, n)), rent=c("x") * 10)
for expr in [pl, nw]:
    col = expr.col
    with tempfile.TemporaryDirectory() as path:
        srmi = SRMI(
            people, predictors=["x", "age"], path_model=f"{path}/d", index="id", n_implicates=2, n_iterations=2,
            groups={"couple": SRMI.Group(index="couple", representative=nw.col("head"))},
            parallel=False, missing=col("whole"),
        )
        srmi.add("worked", missing=col("flag_worked"))
        srmi.add_two_part("pay", yn_var="paid", universe=col("worked") & (col("age") < 60), missing=col("flag"))
        srmi.add("rent", unit="couple", universe=col("couple") % 3 == 0, missing=col("flag"))
        srmi.run()
        for out in srmi.df_implicates:
            out = nw.from_native(out).lazy().collect().to_native()
            assert not [name for name in out.columns if name.startswith("___")], out.columns
            assert out.select("worked", "paid", "pay", "rent").null_count().sum_horizontal().item() == 0
            assert (out.filter((c("age") >= 60) | ~c("worked"))["pay"] == 0).all()
            assert (out.filter(c("couple") % 3 != 0)["rent"] == 0).all()
            assert out.group_by("couple").agg(c("rent").n_unique())["rent"].max() == 1

#   Group(count_missing=True): how many others' values aren't known, and the
#       models get it
family = pl.DataFrame({"hh": [1, 1, 1, 2, 2, 3], "age": range(6), "x": [0.0] * 6, "pay": [5.0, None, None, None, 7, None]})
srmi = SRMI(
    family, index="age", predictors=["x"], parallel=False,
    groups={"hh": SRMI.Group(index="hh", sources=["pay"], count_missing=True)},
)
assert srmi.df["hh_oth_pay"].to_list() == [0, 5, 5, 7, 0, 0]
assert srmi.df["hh_miss_pay"].to_list() == [2, 1, 1, 0, 1, 0]
with tempfile.TemporaryDirectory() as path:
    srmi = SRMI(
        data, predictors=["x"], path_model=f"{path}/e", index="id", n_implicates=1, n_iterations=2, parallel=False,
        groups={"couple": SRMI.Group(index="couple", sources=["pay"], count_missing=True)},
    )
    srmi.add_two_part("pay", yn_var="worked", missing=c("flag"), yn_missing=c("flag_worked"))
    assert srmi.df["couple_miss_pay"].sum() == 0, "refreshed in run(), from the cleared data"
    srmi.run()
    assert all("couple_miss_pay" in v.model for v in srmi.variables)
    assert nw.from_native(srmi.df_implicates[0]).lazy().collect()["pay"].null_count() == 0

#   first_alone=True: the first of two missing partners has a model without
#       the other's answer; off by default
for on in [False, True]:
    with tempfile.TemporaryDirectory() as path:
        srmi = SRMI(
            data, predictors=["x"], path_model=f"{path}/f", index="id", n_implicates=1, n_iterations=2, seed=1, parallel=False,
            groups={
                "household": SRMI.Group(index=nw.col("couple") // 2, sources=["pay"]),
                "couple": SRMI.Group(index="couple", sources=["pay"]),
            },
        )
        srmi.add_two_part("pay", yn_var="worked", missing=c("flag"), yn_missing=c("flag_worked"), **({"first_alone": True} if on else {}))
        pay = [v for v in srmi.variables if v.impute_var == "pay"]
        assert len(pay) == (2 if on else 1)
        if on:
            #   One of each couple with both missing, and nobody else
            gone = srmi.df.with_columns(m=c("pay").is_null()).with_columns(both=c("m").sum().over("couple") == 2)
            assert gone["___alone_pay___"].sum() == gone["both"].sum() // 2 > 0
            assert gone.filter("___alone_pay___").select((c("m") & c("both")).all()).item()
        srmi.run()
        if on:
            assert not [name for name in pay[0].model if "_oth_pay" in name], pay[0].model
            assert {"couple_oth_pay", "household_oth_pay"} <= set(pay[1].model)
        out = nw.from_native(srmi.df_implicates[0]).lazy().collect().to_native()
        assert out["pay"].null_count() == 0 and "___alone_pay___" not in out.columns, out.columns

#   Common settings straight to SRMI() are the option groups' - not both
srmi = SRMI(tiny, weight="x", predictors=["age"], n_implicates=3, n_iterations=7, seed=4, path_model="somewhere")
assert (srmi.defaults.weight, srmi.defaults.predictors) == ("x", ["age"])
assert (srmi.replication.n_implicates, srmi.replication.n_iterations, srmi.replication.seed) == (3, 7, 4)
assert srmi.storage.path_model == "somewhere.srmi"
try:
    SRMI(tiny, weight="x", defaults=SRMI.Defaults(predictors=["age"]))
except ValueError as e:
    assert "weight= in defaults=SRMI.Defaults(...) or directly" in str(e), e
else:
    raise AssertionError("both ways was accepted")

print("PASSED")
