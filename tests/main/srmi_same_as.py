"""
SRMI.add(same_as=): an answer that's often the same as another one, such as an
occupation in two surveys.

    - how often they're the same, overall and by age, and how often it is for
      people missing both
    - the other answer predicts whether it's the same, but isn't in the forest
    - nobody whose answer isn't the same is given the answer they changed from
    - people without another answer get one as well
    - with both imputed (same_as= on each), text, number and ordered
      categories, amounts, steps= and group_levels=
    - reported answers and the columns are left as they were
    - mistakes are errors, and leave the SRMI as it was
"""

import subprocess
import sys
import tempfile

import logging

import numpy as np
import polars as pl

from survey_kit import logger
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities.leaf_donor_matching import draw_from_cells
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomData, RandomNumberGenerator, set_seed

logger.setLevel(logging.ERROR)
c = pl.col

# %%
#   A draw from a cell without one of its values: in proportion to the weights of the others
set_seed(1)
rng = RandomNumberGenerator()
cells, values = np.repeat([0, 1, 2], 4), np.array([0, 1, 1, 2, 0, 0, 0, 0, 2, 1, 0, 2])
weight = np.array([1, 2, 3, 4, 1, 1, 1, 1, 1, 1, 0, 1.0])
for cell, avoid, expected in [
    (0, 1, [0.2, 0, 0, 0.8]), (0, 0, [0, 2 / 9, 3 / 9, 4 / 9]), (0, 2, [1 / 6, 2 / 6, 3 / 6, 0]),
    (0, -1, [0.1, 0.2, 0.3, 0.4]), (2, 0, [1 / 3, 1 / 3, 0, 1 / 3]), (2, 9, [1 / 3, 1 / 3, 0, 1 / 3]),
]:  # fmt: skip
    drawn = draw_from_cells(cells, np.full(40_000, cell), weight, rng, values, np.full(40_000, avoid))
    assert np.allclose(np.bincount(drawn, minlength=12)[cell * 4 :][:4] / 40_000, expected, atol=0.012), (cell, avoid)
assert (draw_from_cells(cells, np.full(9, 1), weight, rng, values, np.zeros(9, int)) == -1).all()

# %%
#   Occupation (40, in 5 groups) and pay now and last year. Younger people change more
N = 6_000
rd = RandomData(N, seed=8).index("id").integer("last_year", 0, 39).integer("new", 0, 39).integer("age", 20, 59)
rd.normal("wage", mean=c("last_year") / 20 + c("age") / 40, sd=0.5).normal("raise", mean=0.5, sd=0.2)
truth = rd.to_df(compress=False)
u, hide, hide_last, no_last = (pl.Series(rng.random(N)) for _ in range(4))
changed = u < pl.when(c("age") < 35).then(0.25).otherwise(0.05)
truth = truth.with_columns(
    now=pl.when(changed).then("new").otherwise("last_year"),
    wage_now=pl.when(changed).then(c("wage") + c("raise")).otherwise("wage"),
).select("id", "age", "last_year", "now", "wage", "wage_now")
df = truth.with_columns(
    now=pl.when(hide >= 0.3).then("now"),
    wage_now=pl.when(hide >= 0.3).then("wage_now"),
    last_year=pl.when(hide_last >= 0.2).then("last_year"),
)
was_missing = pl.Series(hide < 0.3)
SAME = (c("now") == c("last_year")).alias("same")
YOUNG = c("age") < 35


def new(data, **settings) -> SRMI:
    given = dict(index=["id"], predictors=["age"], categorical=["now"], n_implicates=2, n_iterations=2, seed=5)
    return SRMI(data, **{**given, **settings})


def completed(srmi) -> list[pl.DataFrame]:
    columns = set(srmi.df.columns)
    srmi.run()
    out = [d.lazy().collect().sort("id") for d in srmi.df_implicates]
    for d in out:
        assert not [name for name in d.columns if name.startswith("___") and name in columns], d.columns
    return out


def share_same(data: list[pl.DataFrame], who=None, same=SAME) -> float:
    return np.mean([(d if who is None else d.filter(who)).select(same.mean()).item() for d in data])


# %%
#   Last year's is known for everyone but the 10% who weren't in the survey
known = df.with_columns(last_year=pl.when(no_last >= 0.1).then(truth["last_year"]))
srmi = new(known)
srmi.add("now", same_as="last_year")
assert len(srmi.variables) == 3 and srmi.categories == {"now": None, "last_year": None}
data = completed(srmi)
had_other = c("last_year").is_not_null()
gave = [d.filter(was_missing) for d in data]
for who in [had_other, had_other & YOUNG, had_other & ~YOUNG]:
    expected = share_same([truth.with_columns(known["last_year"])], who)
    print("the same:", round(share_same(data, who), 3), "truth:", round(expected, 3))
    assert abs(share_same(data, who) - expected) < 0.015
    assert abs(share_same(gave, who) - expected) < 0.035
for d in data:
    assert d["now"].null_count() == 0
    assert d.filter(~was_missing)["now"].equals(truth.filter(~was_missing)["now"])
    assert d["last_year"].equals(known["last_year"])

#   In the forest, the trees would only sort people by the other answer. Not even if it's a predictor
for predictors in (["age"], ["age", "last_year"]):
    srmi = new(known, predictors=predictors, n_implicates=1, n_iterations=1)
    srmi.add("now", same_as="last_year")
    completed(srmi)
    _, same, forest = [str(v.model) for v in srmi.variables]
    assert "last_year" in same and "last_year" not in forest, (same, forest)
    assert "age" in forest and "_same_" in forest, forest

# %%
#   Both imputed, each from the other: also for the people missing both
srmi = new(df, categorical=["now", "last_year"], n_iterations=3)
srmi.add("last_year", same_as="now")
srmi.add("now", same_as="last_year")
data = completed(srmi)
both = was_missing & df["last_year"].is_null()
for name, who in {"everyone": None, "young": YOUNG, "missing both": both}.items():
    print(f"both imputed, {name}:", round(share_same(data, who), 3), "truth:", round(share_same([truth], who), 3))
    assert abs(share_same(data, who) - share_same([truth], who)) < (0.06 if name == "missing both" else 0.025)
#   ... whose answers aren't stuck where they started
one = new(df, categorical=["now", "last_year"], n_iterations=1)
one.add("last_year", same_as="now").add("now", same_as="last_year")
first = completed(one)[0]
moved = (first.filter(both)["last_year"] != data[0].filter(both)["last_year"]).mean()
assert moved > 0.8, moved

# %%
#   As text with a universe, in steps, with group_levels=, saved and loaded
group = (c("last_year") // 8).alias("group")
text = known.with_columns(group, works=c("id") % 5 > 0).with_columns(
    pl.when("works").then(pl.format("job {}", name)).alias(name) for name in ["now", "last_year"]
)
order = {"now": [f"job {i}" for i in range(40)]}
for how in [
    dict(steps=[c("now").is_in([f"job {i}" for i in range(20)])], split_within=True),
    dict(group_levels=["group", "last_year"]),
    dict(ordered=order["now"]),
]:
    ordered = how.pop("ordered", None)
    srmi = new(text, categorical=None if ordered else ["now"], ordered=order if ordered else None, n_iterations=1)
    srmi.add_category("now", same_as="last_year", universe="works", no_value="none", **how)
    data = completed(srmi)
    working = c("works") & had_other
    expected = share_same([truth.with_columns(last_year=known["last_year"], works=text["works"])], working)
    print(list(how) or "ordered", round(share_same(data, working), 3), "truth:", round(expected, 3))
    assert abs(share_same(data, working) - expected) < 0.02
    for d in data:
        assert d.filter(~c("works"))["now"].unique().to_list() == ["none"]
        assert d.filter("works").select(c("now").is_not_null().all() & (c("now") != "none").all()).item()
        assert d["last_year"].equals(text["last_year"])

# %%
#   Nobody who changed gets the old answer: with hardly any the same, chance would show it
few = truth.with_columns(last_year=c("last_year") % 3, now=c("now") % 3)
few = few.with_columns(now=pl.when((c("now") == c("last_year")) & (c("id") % 40 > 0)).then((c("now") + 1) % 3).otherwise("now"))
srmi = new(few.with_columns(now=pl.when(hide >= 0.3).then("now")), n_iterations=1)
srmi.add("now", same_as="last_year")
found, expected = share_same(completed(srmi), was_missing), share_same([few], was_missing)
print("hardly any the same:", round(found, 3), "truth:", round(expected, 3))
assert found < 0.06

# %%
#   An amount
same = (c("wage_now") == c("wage")).alias("same")
change = (c("wage_now") - c("wage")).filter(was_missing, c("wage_now") != c("wage")).mean()
amounts = df.drop("now", "last_year").with_columns(wage=pl.when(no_last >= 0.1).then("wage"))
ols = dict(modeltype=Variable.ModelType.Regression, parameters=Parameters.Regression())
for model, settings in {"LightGBM": {}, "regression": ols}.items():
    srmi = new(amounts, categorical=None, n_iterations=1)
    srmi.add("wage_now", same_as="wage", **settings)
    data = completed(srmi)
    found = np.mean([d.select(change).item() for d in data])
    print(f"wage, {model}:", round(share_same(data, None, same), 3), "truth:", round(share_same([truth], None, same), 3),
          "raise:", round(found, 2), "truth:", round(truth.select(change).item(), 2))  # fmt: skip
    assert abs(share_same(data, None, same) - share_same([truth], None, same)) < 0.02
    assert abs(found - truth.select(change).item()) < 0.12
    assert all(d["wage_now"].null_count() == 0 for d in data)


# %%
#   The same seed gives the same answers, in another process too: polars' order of unique text changes from one to the next
again = """
import sys
import polars as pl
from survey_kit.imputation.srmi import SRMI
from survey_kit.utilities.random import RandomData
if __name__ == "__main__":
    df = RandomData(600, seed=8).index("id").integer("now", 0, 5).integer("before", 0, 5).integer("hide", 0, 2).integer("age", 20, 59).to_df()
    before = pl.when(pl.col("id") % 2 == 0).then("now").otherwise("before")
    df = df.with_columns(before=before).with_columns(pl.format("job {}", c).alias(c) for c in ["now", "before"])
    df = df.with_columns(now=pl.when(pl.col("hide") > 0).then("now"))
    srmi = SRMI(df, index=["id"], predictors=["age"], categorical=["now"], n_implicates=1, n_iterations=1, seed=5)
    srmi.add("now", same_as="before").run()
    print("ANSWERS", ",".join(srmi.df_implicates[0].lazy().collect().sort("id")["now"]))
"""
with tempfile.TemporaryDirectory() as folder:
    script = f"{folder}/again.py"
    with open(script, "w") as f:
        f.write(again)
    runs = [subprocess.run([sys.executable, script], capture_output=True, text=True) for _ in range(3)]
answers = {line for run in runs for line in run.stdout.splitlines() if line.startswith("ANSWERS")}
assert all(run.returncode == 0 for run in runs) and len(answers) == 1, (len(answers), runs[0].stderr[-1000:])


# %%
def fails(message: str, data=known, **arguments):
    srmi = new(data)
    before = (srmi.df.columns, dict(srmi.categories))
    try:
        srmi.add(**{"name": "now", "same_as": "last_year", **arguments})
        before = None
        srmi.run()
    except ValueError as error:
        assert message in str(error), error
        assert before is None or (srmi.variables == [] and (srmi.df.columns, srmi.categories) == before)
    else:
        raise AssertionError(f"No error: {message}")


fails("isn't in the data", same_as="last_yeer")
fails("has to be another column", same_as="now")
fails("can't be the same", data=known.with_columns(c("last_year").cast(pl.String)))
fails("can't be used together", first_alone=True)
fails("nobody reported both", data=known.with_columns(last_year=pl.when(c("now").is_null()).then("last_year")))
fails("everyone's are the same", data=known.with_columns(last_year="now"))

print("PASSED")
