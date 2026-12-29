"""
SRMI.Household: the partner's and other members' columns, for the models you want.

    - the partner's value of a characteristic, of any type, with a no_partner,
      whatever order the rows are in; only for partners who name each other
    - missing without a partner, or missing_value
    - summaries of everyone else, including for people who live alone
    - their names, for all of them or by original variable, with any prefix
    - in every model, or only in the ones they're listed for, with a warning if
      that's none, and a category if the original is one
    - of variables that are imputed or not, made again only when they change
    - the groups it makes: answers, one per household, and joint amounts
    - someone's characteristics aren't mixed up with their partner's answers
    - a category that partners share, when neither answered
    - saving, and errors that say what to do
"""

import tempfile

import narwhals as nw
import numpy as np
import polars as pl
import polars.selectors as cs
from polars.testing import assert_frame_equal

from survey_kit.imputation import add_variables
from survey_kit.imputation import groups as unit_groups
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities.propensity_diagnostics import fit_propensity
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

c = pl.col
Household = SRMI.Household
Summary = Household.Summary

#   Household 1: a couple and a child. 2: alone. 3: not each other's partner
small = pl.DataFrame(
    {
        "hh": [1, 1, 1, 2, 3, 3],
        "line": [1, 2, 3, 1, 1, 2],
        "spouse": [2, 1, 0, None, 2, 0],
        "age": [40, 38, 9, 70, 50, 51],
        "job": ["cook", "nurse", None, "clerk", "cook", "cook"],
        "region": ["north"] * 3 + ["south"] * 3,
        "y": [1.0, None, 3.0, 4.0, 5.0, 6.0],
    }
)
who = dict(unit="hh", line="line", partner="spouse")


def fails(function, *words) -> None:
    try:
        function()
    except ValueError as e:
        assert all(word in str(e) for word in words), e
        return
    raise AssertionError(f"no error with {words}")


# ----- The columns ---------------------------------------------------------
others = {
    "children": Summary(c("age") < 18, "count", uses=["age"]),
    "oldest": Summary(c("age"), "max", uses="age", include_me=False),
    "cooks": Summary(c("job") == "cook", "count", uses=["job"], include_me=False),
}
traits = ["age", "job"]
unit = ["unit_children", "unit_oldest", "unit_cooks"]
people = Household(**who, partner_in_every_model=traits, summaries=others)
assert people.partner_columns() == ["sp_age", "sp_job", "no_partner"] and people.unit_columns() == unit
assert people.columns() == ["sp_age", "sp_job", "no_partner", *unit]
assert people.columns("age") == ["sp_age", "no_partner", "unit_children", "unit_oldest"]
assert people.columns("job") == ["sp_job", "no_partner", "unit_cooks"]
assert Household(unit="hh", summaries=others).columns() == unit
for order, none in [(range(6), None), ([4, 2, 0, 5, 1, 3], None), (range(6), 0)]:
    people = Household(**who, partner_in_every_model=traits, summaries=others, missing_value=none)
    srmi = SRMI(small[list(order)], index=["hh", "line"], predictors=["age"], household=people)
    assert srmi.defaults.predictors == ["age"], "only what's asked for"
    assert srmi.df.select("hh", "line").equals(small[list(order)].select("hh", "line")), "the rows stay in order"
    df = srmi.df.sort("hh", "line")
    assert df["sp_age"].to_list() == [38, 40] + [none] * 4
    assert df["no_partner"].to_list() == [False, False, True, True, True, True]
    assert df["sp_job"].to_list() == ["nurse", "cook", None, None, None, None]
    assert df["unit_children"].to_list() == [1, 1, 1, 0, 0, 0], "with their own"
    assert df["unit_oldest"].to_list() == [38, 40, 40, none, 51, 50]
    assert df["unit_cooks"].to_list() == [0, 1, 1, 0, 1, 1]

#   The same with narwhals expressions, for data in polars or not
others_nw = {
    "children": Summary(nw.col("age") < 18, "count", uses=["age"]),
    "oldest": Summary(nw.col("age"), "max", uses="age", include_me=False),
    "cooks": Summary(nw.col("job") == "cook", "count", uses=["job"], include_me=False),
}
for none in [None, 0]:
    made = []
    for expressions, data in [(others, small), (others_nw, small), (others_nw, small.to_arrow()), (others, small.to_arrow())]:
        people = Household(**who, summaries=expressions, missing_value=none)
        srmi = SRMI(data, index=["hh", "line"], predictors=["age"], household=people)
        made.append(srmi.df.select("hh", "line", *unit))
        assert people.columns("job") == ["unit_cooks"] and people.columns("age") == unit[:2]
        assert [summary.uses for summary in srmi.groups["hh"].summaries.values()] == [["age"], ["age"], ["job"]]
    for other in made[1:]:
        assert_frame_equal(made[0], other)
assert Household(unit="hh", summaries=others_nw).columns() == unit
assert Household(unit="hh", summaries=others_nw).columns("age") == unit[:2]
#   What it uses has to be said
fails(lambda: Household(unit="hh", summaries={"n": c("age").sum()}), "'n'", "Summary(", "uses=")
fails(lambda: Household(unit="hh", summaries={"n": Summary("age", "sum", uses=["age"])}), "expression, not a str")
fails(lambda: Summary(c("age"), "median", uses=["age"]), "'median'", "count, sum, mean, max, min")
both = {"n": Summary(c("age"), "sum", uses=["age"])}
fails(lambda: Household(unit="hh", household_in_every_model=["n"], summaries=both), "both")
for age in [c("age"), nw.col("age")]:
    for asked, problem in [
        (Summary(age, "sum", uses=["y"]), "uses=['y']"), (Summary(age, "count", uses=["age"]), '"sum" for a total'),
        (Summary(age.sum(), "sum", uses=["age"]), "for each person"),
    ]:  # fmt: skip
        fails(lambda: SRMI(small, household=Household(unit="hh", summaries={"n": asked})), "unit_n", problem)
fails(lambda: SRMI(small, household=Household(unit="hh", summaries={"n": Summary(c("job"), "max", uses=["job"])})), "for each person")

#   Each way to combine them, against one person at a time: with ties, missing values and people who live alone
combine = {
    "count": lambda v: sum(x > 2 for x in v), "sum": sum, "mean": lambda v: sum(v) / len(v) if v else None,
    "max": lambda v: max(v, default=None), "min": lambda v: min(v, default=None),
}  # fmt: skip
draws = np.random.default_rng(2)
many = pl.DataFrame({"hh": draws.integers(0, 150, 400), "v": draws.integers(0, 5, 400)}).sort("hh", maintain_order=True)
many = many.with_columns(line=pl.int_range(pl.len()).over("hh") + 1, v=pl.when(pl.Series(draws.random(400) < 0.8)).then("v"))
assert many.group_by("hh").len()["len"].min() == 1 and many.group_by("hh").len()["len"].max() > 4
values = many.group_by("hh", maintain_order=True).agg("v")["v"].to_list()
for none in [None, 0]:
    asked = {
        f"{how}_{me}": Summary(c("v") > 2 if how == "count" else c("v"), how, uses=["v"], include_me=me)
        for how in combine for me in (True, False)
    }  # fmt: skip
    made = SRMI(many.sample(fraction=1, shuffle=True, seed=1), household=Household(unit="hh", summaries=asked, missing_value=none))
    made = made.df.sort("hh", "line")
    for how, function in combine.items():
        for me in (True, False):
            should = [
                function([x for j, x in enumerate(v) if x is not None and (me or j != i)]) for v in values for i in range(len(v))
            ]
            found = made[f"unit_{how}_{me}"].to_list()
            assert found == [none if x is None else x for x in should] or np.allclose(
                *[np.array(x, dtype=float) for x in (found, [none if x is None else x for x in should])], equal_nan=True
            ), (how, me, none)

#   Imputed answers, and other prefixes
for none in [None, 0]:
    people = Household(
        **who, partner_in_every_model=["y"], household_in_every_model=["y"], partner_prefix="p_", unit_prefix="h_", missing_value=none
    )
    assert people.columns() == ["p_y", "no_partner", "h_y"]
    srmi = SRMI(small, predictors=["age"], household=people)
    srmi.add("y")
    add_variables.finish(srmi)
    assert srmi.df.sort("hh", "line")["p_y"].to_list() == [0, 1] + [none] * 4
    assert srmi.df.sort("hh", "line")["h_y"].to_list() == [3, 4, 1, 0, 6, 5]
    assert {"p_y", "h_y"} <= set(srmi.variables[0].model)
print("columns: ok")

# ----- In a run ------------------------------------------------------------
set_seed(3)
rng = RandomNumberGenerator()
n = 12_000
half = n // 2
x, code = rng.normal(size=n), rng.integers(1, 5, n)
theirs = np.arange(n) ^ 1
shared = np.repeat(rng.normal(size=half), 2)
#   The partner's x matters, and not only through their wage
wage = 10 + 0.5 * x + 0.8 * x[theirs] + 0.7 * shared + 0.5 * rng.normal(size=n)
interest = np.where(shared > 0, np.exp(shared).round(1) * 100, 0.0)
interest *= np.where(np.repeat(rng.uniform(size=half) < 0.2, 2), rng.integers(1, 5, n), 1)
truth = pl.DataFrame(
    {
        "hh": np.arange(n) // 2, "line": np.arange(n) % 2 + 1, "spouse": 2 - np.arange(n) % 2, "x": x, "code": code,
        "wage": wage, "interest": interest, "food": np.repeat(shared[::2] < -0.5, 2),
    }
)  # fmt: skip
hidden = pl.Series(np.repeat(rng.uniform(size=half) < 0.3, 2))
imputed = ["wage", "interest", "food"]
df = truth.with_columns(pl.when(~hidden).then(v).alias(v) for v in imputed)
LOGIT = Parameters.Regression(model=Parameters.RegressionModel.Logit)


def make(household, path=None, **settings) -> SRMI:
    srmi = SRMI(
        df, index=["hh", "line"], predictors=["x", "code"], household=household, seed=5, n_implicates=1,
        n_iterations=4, parallel=False, path_model=path, modeltype=Variable.ModelType.Regression, **settings,
    )  # fmt: skip
    srmi.add("wage")
    return srmi


def partners_x(out: pl.DataFrame) -> float:
    """How strongly wages go with the partner's x, among the imputed."""
    out = out.sort("hh", "line").filter(hidden)
    both = out.select("wage", x=c("x").reverse().over("hh"))
    return both.select(pl.cov("wage", "x") / pl.var("x")).item()


real = partners_x(truth)
with tempfile.TemporaryDirectory() as path:
    people = Household(
        **who, head=c("line") == 1, partner_in_every_model=["x", "code", "wage", "interest"],
        summaries={"others_x": Summary(c("x"), "sum", uses=["x"], include_me=False, in_every_model=True)},
    )
    srmi = make(people, f"{path}/m", shared="couple")
    #   (a plain list of predictors in a regression: it can't have missing values)
    srmi.add_two_part("interest", yn_var="has_interest")
    srmi.add("food", unit="hh", parameters=LOGIT)
    srmi.run()
    out = srmi.df_implicates[0].lazy().collect()
    loaded = SRMI.load(f"{path}/m")
    assert loaded.df_implicates[0].lazy().collect().equals(out)
    assert loaded.partner_columns == {f"sp_{v}": v for v in ["x", "code", "wage", "interest"]}
for v in srmi.variables:
    if v.impute_var in imputed:
        assert {"sp_x", "sp_code", "sp_n_oth", "unit_others_x"} <= set(v.model), v.impute_var
assert out.select(c(imputed).null_count()).sum_horizontal().item() == 0
assert out.group_by("hh").agg(c("food").n_unique())["food"].max() == 1, "one answer per household"
both = out.sort("hh", "line").filter(hidden & (c("interest") > 0).all().over("hh"))
same = both.select((c("interest").n_unique().over("hh") == 1).mean()).item()
print(f"with the partner's: {partners_x(out):.2f} ({real:.2f}), the same interest: {same:.2f}")
assert abs(partners_x(out) - real) < 0.12 and abs(same - 0.85) < 0.1

without = make(Household(**who))
without.run()
print(f"without: {partners_x(without.df_implicates[0].lazy().collect()):.2f}")
assert partners_x(without.df_implicates[0].lazy().collect()) < 0.3
print("run: ok")

# ----- Everyone's answers, without a list ----------------------------------
SMALL_TREES = Parameters.LightGBM(parameters={"num_iterations": 40, "num_leaves": 8})
everyone = df.head(6000).with_columns(
    job=c("code").cast(pl.String), health=pl.when(pl.Series(rng.random(6000) > 0.1)).then("code"), larger=c("code") // 3, kind=pl.when(pl.Series(rng.random(6000) > 0.1)).then("code"), spouse=pl.when(c("hh") % 5 == 0).then(0).otherwise("spouse"),
    insured=pl.when(~hidden.head(6000)).then(pl.Series(shared[:6000] + 0.3 * rng.normal(size=6000) > 0.3)),
)  # fmt: skip


def automatic(household, path=None, same_question=True, **settings) -> SRMI:
    settings = {"parameters": SMALL_TREES, **settings}
    srmi = SRMI(
        everyone, index=["hh", "line"], predictors=["x"], household=household, categorical=["kind", "job"], seed=5,
        n_implicates=1, path_model=path, **{"parallel": False, "n_iterations": 4, **settings},
    )  # fmt: skip
    srmi.add("insured", same_question=same_question).add("wage")
    return srmi


everything = automatic(Household(**who, head=c("line") == 1)).add_two_part("interest", yn_var="has_interest").add("food", unit="hh")
everything.add("kind").add("job")
add_variables.finish(everything)
models = {v.impute_var: set(v.model) for v in everything.variables}


def others_in(model) -> set[str]:
    return {m for m in model if m[:3] == "sp_" or m[:5] == "unit_"} - {"sp_n_oth", "unit_n_oth"}


#   Only the answers to the same question. Not text, a household's answer, or a sum of categories
same = {v: {f"sp_{v}", f"unit_{v}"} for v in ["insured", "wage", "has_interest", "interest"]}
assert {v: others_in(m) for v, m in models.items()} == {**same, "kind": {"sp_kind"}, "food": set(), "job": set()}, models
#   Whether there's a partner, and how many others, are only with a column of theirs
counts = {v: m & {"sp_n_oth", "unit_n_oth"} for v, m in models.items()}
assert counts == {v: {"sp_n_oth", "unit_n_oth"} for v in same} | {"kind": {"sp_n_oth"}, "food": set(), "job": set()}, counts
#   ... except for ones without it
srmi = automatic(Household(**who), same_question=False)
add_variables.finish(srmi)
assert [others_in(v.model) for v in srmi.variables] == [set(), same["wage"]]
#   ... ones that are listed, for every model or for one, before or after it's added
srmi = automatic(Household(**who, head=c("line") == 1, partner_in_every_model=["wage"], household_in_every_model=["wage"]))
srmi.add_two_part("interest", yn_var="has_interest", partner_variables=["insured"], household_variables=["insured"])
srmi.add("food", unit="hh")
srmi.add_category("health", ordered=True, steps=[c("health") >= 2, c("health") >= 3], partner_variables=["insured"])
add_variables.finish(srmi)
listed = {v: s | same["wage"] for v, s in {**same, "food": set(), "health": {"sp_health", "unit_health"}}.items()}
for v in ["has_interest", "interest"]:
    listed[v] = listed[v] | same["insured"]
listed["health"].add("sp_insured")
assert {v.impute_var: others_in(v.model) for v in srmi.variables} == listed
srmi = automatic(Household(**who, partner_in_every_model=["wage"], same_question=False))
add_variables.finish(srmi)
assert [others_in(v.model) for v in srmi.variables] == [{"sp_wage"}, {"sp_wage"}]
#   What's listed is in every model, and an expression of imputed answers is kept up to date
summaries = {
    "high": Summary(c("wage") > 10, "count", uses=["wage"], include_me=False, in_every_model=True),
    "highest": Summary(c("wage"), "max", uses=["wage"], include_me=False, in_every_model=True),
    "others_x": Summary(c("x"), "sum", uses=["x"], include_me=False, in_every_model=True),
    "average": Summary(c("wage"), "mean", uses=["wage"], in_every_model=True),
}
srmi = automatic(Household(**who, partner_in_every_model=["x"], summaries=summaries), n_iterations=2)
srmi.run()
made = {"sp_x", "unit_high", "unit_highest", "unit_others_x"}
assert all(made <= set(v.model) for v in srmi.variables), [v.model for v in srmi.variables]
#   (one with their own wage in it is, too: see srmi_household_updates.py)
assert all("unit_average" in v.model for v in srmi.variables)
assert unit_groups.own_features(srmi.groups, "wage", ["unit_high"]) == ["hh"], "so the members are drawn one at a time"
done = srmi.df_implicates[0].lazy().collect().sort("hh", "line").with_columns(other=c("wage").reverse().over("hh"))
assert done["unit_high"].equals((done["other"] > 10).cast(done["unit_high"].dtype), check_names=False)
assert (done["unit_highest"] - done["other"]).abs().max() < 1e-6
summaries = {
    "high": Summary(nw.col("wage") > 10, "count", uses=["wage"], include_me=False, in_every_model=True),
    "highest": Summary(nw.col("wage"), "max", uses=["wage"], include_me=False, in_every_model=True),
    "others_x": Summary(nw.col("x"), "sum", uses=["x"], include_me=False, in_every_model=True),
    "average": Summary(nw.col("wage"), "mean", uses=["wage"], in_every_model=True),
}
with tempfile.TemporaryDirectory() as path:
    srmi = automatic(Household(**who, partner_in_every_model=["x"], summaries=summaries), f"{path}/m", n_iterations=2)
    srmi.run()
    loaded = SRMI.load(f"{path}/m").groups["hh"].summaries
    assert [vars(s)["uses"] for s in loaded.values()] == [["wage"], ["wage"], ["x"], ["wage"]]
again = srmi.df_implicates[0].lazy().collect().sort("hh", "line")
assert_frame_equal(again, done.drop("other"))
for nothing in [c("nothing"), nw.col("nothing")]:
    asked = Household(**who, summaries={"n": Summary(nothing, "sum", uses=["nothing"])})
    fails(lambda: add_variables.finish(automatic(asked)), "nothing", "unit_n")
#   ... and only then: not after a variable it doesn't use
hh = {"hh": srmi.groups["hh"]}
stale = done.drop("other").with_columns(unit_high=pl.lit(-1), unit_others_x=pl.lit(-1.0))
after = pl.DataFrame(unit_groups.with_features(stale, hh, variables=["wage"]))
assert after["unit_high"].equals(done["unit_high"]) and (after["unit_others_x"] == -1).all()
#   ... in only the models that ask for it, by its name
some = {"high": Summary(nw.col("wage") > 10, "count", uses=["wage"]), "never": Summary(c("x"), "min", uses=["x"])}
some["others_x"] = Summary(c("x"), "sum", uses=["x"], in_every_model=True)
srmi = automatic(Household(**who, summaries=some))
#   (and variables that aren't imputed, of any type for the partner)
srmi.add("kind", household_variables=["high", "larger"], partner_variables=["job", "x"])
add_variables.finish(srmi)
extra = {"unit_high", "unit_larger", "sp_job", "sp_x"}
assert [others_in(v.model) for v in srmi.variables] == [
    {"unit_others_x", "sp_insured", "unit_insured"}, {"unit_others_x", "sp_wage", "unit_wage"},
    {"unit_others_x", "sp_kind", *extra},
]  # fmt: skip
assert any("unit_never" in w["message"] and "any model" in w["message"] for w in srmi.warning_records)
theirs = srmi.df.sort("hh", "line").with_columns(c("job", "larger").reverse().over("hh")).filter(c("spouse") > 0)
found = srmi.df.sort("hh", "line").filter(c("spouse") > 0)
assert found["sp_job"].equals(theirs["job"], check_names=False)
assert found["unit_larger"].equals(theirs["larger"].cast(pl.Float64), check_names=False)
people = Household(**who, summaries=some)
fails(lambda: automatic(people).add("kind", model=["x"], household_variables=["high"]), "unit_high")
#   ... which are made again when a variable they use comes with another one from its donor
donor = Parameters.LightGBM(parameters={"num_iterations": 10, "num_leaves": 4}, parameters_pmm=Parameters.pmm(donate_list=["other_wage"]))
with_donated = everyone.with_columns(other_wage=c("wage") * 2)
people = Household(
    **who, partner_in_every_model=["other_wage"], household_in_every_model=["other_wage"],
    summaries={"total": Summary(c("other_wage"), "sum", uses=["other_wage"], include_me=False, in_every_model=True)},
)  # fmt: skip
srmi = SRMI(
    with_donated, index=["hh", "line"], predictors=["x"], household=people, seed=5, n_implicates=1, n_iterations=2,
    parallel=False,
)  # fmt: skip
srmi.add("wage", parameters=donor).add("insured", parameters=SMALL_TREES).run()
assert all({"sp_other_wage", "unit_other_wage", "unit_total"} <= set(v.model) for v in srmi.variables)
done = srmi.df_implicates[0].lazy().collect().sort("hh", "line")
assert not done["other_wage"].null_count() and (done["other_wage"] - 2 * done["wage"]).abs().max() < 1e-6
theirs = done.select(c("other_wage").reverse().over("hh"))["other_wage"]
assert (done["unit_total"] - theirs).abs().max() < 1e-6
assert {"sp_other_wage", "unit_other_wage"}.isdisjoint(done.columns), "made for each model, as they change"
#   Ones that can't be used
fails(lambda: automatic(Household(**who)).add("interest", model=["x"], partner_variables=["wage"]), "sp_wage", "model=")
fails(lambda: automatic(Household(unit="hh")).add("interest", partner_variables=["wage"]), "partner=")
fails(lambda: add_variables.finish(automatic(Household(**who, partner_in_every_model=["job"])).add("job")), "job", "partner_in_every_model=")
fails(lambda: add_variables.finish(automatic(Household(**who)).add("job", partner_variables=["job"])), "job", "partner_variables=")
fails(lambda: add_variables.finish(automatic(Household(**who, partner_in_every_model=["nothing"]))), "nothing", "isn't in the data")
fails(lambda: add_variables.finish(automatic(Household(**who, household_in_every_model=["job"]))), "job", "not a category")
people = Household(**who, summaries={"wage": Summary(c("wage"), "max", uses=["wage"], in_every_model=True)})
fails(lambda: add_variables.finish(automatic(people)), "wage", "summaries=")
fails(lambda: add_variables.finish(automatic(Household(**who, household_in_every_model=["kind"])).add("kind")), "not a category")
#   A regression only has these too, without missing values
srmi = automatic(Household(**who), modeltype=Variable.ModelType.Regression, parameters=None)
add_variables.finish(srmi)
assert {m for m in srmi.variables[1].model if m[:3] == "sp_"} == {"sp_n_oth", "sp_wage"} and not srmi.df["sp_wage"].null_count()
#   A mistake doesn't leave it half added
fails(lambda: srmi.add("interest", same_as="nothing"), "nothing")
assert "interest" not in srmi.groups["couple"].sources

#   A partner's value is the partner's, and missing without one
found = everything.df.sort("hh", "line").select("hh", "spouse", "wage", "sp_wage", "insured", "sp_insured")
theirs = found.with_columns(c("wage", "insured").reverse().over("hh")).filter(c("spouse") > 0)
assert found.filter(c("spouse") > 0)["sp_wage"].equals(theirs["wage"].fill_null(0), check_names=False)
assert found.filter(c("spouse") > 0)["sp_insured"].equals(theirs["insured"].cast(pl.Float64).fill_null(0), check_names=False)
assert found.filter(c("spouse") == 0)["sp_wage"].null_count() == found.filter(c("spouse") == 0).height > 0


def insured_too(srmi) -> float:
    """How often someone's insured if their partner is, among the imputed."""
    out = srmi.df_implicates[0].lazy().collect()
    assert not [name for name in out.columns if name in ("sp_wage", "sp_insured", "unit_wage")], "not in the data"
    out = out.sort("hh", "line").filter(hidden.head(6000) & (c("spouse") > 0))
    return out.filter(c("insured").reverse().over("hh"))["insured"].mean()


#   A category that partners often share (health, from 1 to 4), when neither answered. One's drawn and then the
#       other, who sees the first one's: drawn together, they'd each see the other's last answer, and not match
pairs = 1500
health = pl.Series(rng.integers(1, 5, pairs)).repeat_by(2).explode()
couples = pl.DataFrame({"hh": [i // 2 for i in range(2 * pairs)], "line": [1 + i % 2 for i in range(2 * pairs)]}).with_columns(
    spouse=3 - c("line"), x=pl.Series(rng.normal(size=2 * pairs)), neither=c("hh") % 4 == 0,
    health=pl.when(pl.Series(rng.random(2 * pairs) < 0.85)).then(health).otherwise(pl.Series(rng.integers(1, 5, 2 * pairs))),
)  # fmt: skip


def matching(**settings) -> float:
    """The share of couples with the same answer, among those where neither answered."""
    srmi = SRMI(
        couples, index=["hh", "line"], predictors=["x"], household=Household(**who), n_implicates=1, n_iterations=4,
        seed=5, parallel=False,
    ).add_category("health", missing=c("neither"), **settings)  # fmt: skip
    srmi.run()
    out = srmi.df_implicates[0].lazy().collect().filter("neither").sort("hh", "line")
    assert not out["health"].null_count()
    return out.group_by("hh").agg(c("health").n_unique() == 1)["health"].mean()


same = couples.filter(~c("neither")).group_by("hh").agg(c("health").n_unique() == 1)["health"].mean()
pmm = Parameters.OrderedCategorical(categories=[1, 2, 3, 4], error=Parameters.ErrorDraw.pmm)
drawn = {
    "ordered": matching(ordered=True), "unordered": matching(), "pmm": matching(ordered=True, parameters=pmm),
    "steps": matching(ordered=True, steps=[c("health") > 2], split_within=True),
}  # fmt: skip
assert min(drawn.values()) > same - 0.12, (same, drawn)
assert (together := matching(ordered=True, within_unit=False)) < 0.45, (same, together)
print("couples with the same answer:", same, drawn, "drawn together:", together)


with tempfile.TemporaryDirectory() as path:
    srmi = automatic(Household(**who), f"{path}/a")
    #   (a step that's also run between one partner and the next, who still needs the first one's)
    srmi.variables[1].transforms.post_between_draws = True
    srmi.run()
    jobs = automatic(Household(**who), f"{path}/b", parallel=True)
    jobs.variables[1].transforms.post_between_draws = True
    jobs.run()
    assert jobs.df_implicates[0].lazy().collect().equals(srmi.df_implicates[0].lazy().collect()), "the same in a job"
    #   Saved, loaded and extended: the same as if it had run that long from the start. With a household's
    #       answer, and an occupation that brings its donor's major group
    ends = []
    for name, iterations in [("c", 2), ("d", 4)]:
        longer = automatic(Household(**who, head=c("line") == 1), f"{path}/{name}", n_iterations=iterations)
        longer.add("food", unit="hh").add("kind", in_every_model=False)
        longer.add("interest", group_levels=["larger", "kind"]).run()
        loaded = SRMI.load(f"{path}/{name}")
        if iterations == 2:
            loaded.extend(4)
        ends.append(loaded.df_implicates[0].lazy().collect())
        assert ends[-1].select((c("larger") == c("kind") // 3).all(), c("food").n_unique().over("hh").max() == 1).row(0) == (True, True)
    assert_frame_equal(*ends)
none = automatic(Household(**who, same_question=False))
none.run()
print(f"insured, if the partner is: {insured_too(srmi):.2f}, and without their answers: {insured_too(none):.2f}")
assert insured_too(srmi) > 0.7 and insured_too(none) < 0.55
print("everyone's answers: ok")

# ----- With people who have no partner --------------------------------------
#   Everyone in the last quarter lives alone, and earns more
alone = np.arange(n) >= n * 3 // 4
single = truth.with_columns(
    hh=pl.when(pl.Series(alone)).then(c("hh") * 2 + c("line") + n).otherwise("hh"),
    line=pl.when(pl.Series(alone)).then(1).otherwise("line"),
    spouse=pl.when(pl.Series(alone)).then(0).otherwise("spouse"),
    wage=c("wage") + pl.Series(alone * 8.0),
)
some = single.with_columns(pl.when(~hidden).then(v).alias(v) for v in ["wage", "interest"])
for modeltype, value in [(Variable.ModelType.LightGBM, None), (Variable.ModelType.Regression, 0)]:
    people = Household(
        **who, partner_in_every_model=["x", "code", "wage", "interest"], missing_value=value
    )
    srmi = SRMI(
        some, index=["hh", "line"], predictors=["x", "code"], household=people, shared="couple", seed=5,
        n_implicates=1, n_iterations=2, parallel=False, modeltype=modeltype,
    )  # fmt: skip
    srmi.add("wage")
    srmi.add_two_part("interest", yn_var="has_interest")
    srmi.run()
    out = srmi.df_implicates[0].lazy().collect().sort("hh", "line")
    assert out.select(c("wage", "interest").null_count()).sum_horizontal().item() == 0
    a, b = (
        d.sort("hh", "line").filter(some.sort("hh", "line")["wage"].is_null()).group_by("spouse").agg(c("wage").mean())
        for d in (single, out)
    )
    both = a.join(b, on="spouse")
    assert both.select((c("wage") - c("wage_right")).abs().max()).item() < 0.25, both
    joint = out.filter((c("spouse") > 0) & some.sort("hh", "line")["interest"].is_null() & (c("interest") > 0).all().over("hh"))
    same = joint.select((c("interest").n_unique().over("hh") == 1).mean()).item()
    print(f"{modeltype.name}: the same interest {same:.2f}")
    assert abs(same - 0.85) < 0.15
print("without a partner: ok")

people = Household(**who, partner_in_every_model=["x"])
for model in [None, ["x", "sp_x"], "~x + sp_x"]:
    srmi = SRMI(
        some, index=["hh", "line"], predictors=["x"], household=people,
        modeltype=Variable.ModelType.Regression, parallel=False,
    )  # fmt: skip
    srmi.add("wage", **({} if model is None else {"model": model}))
    fails(lambda: add_variables.finish(srmi), "sp_x", "missing_value=0")
print("regression without missing_value: ok")

# ----- Categories ----------------------------------------------------------
settings = Parameters.LightGBM(parameters=dict(categorical_feature=["code"]))
people = Household(**who, partner_in_every_model=["code"])
srmi = SRMI(df, predictors=["x", "code"], household=people, parameters=settings)
srmi.add("wage")
add_variables.finish(srmi)
assert srmi.variables[0].parameters["parameters"]["categorical_feature"] == ["code", "sp_code"]
assert settings["parameters"]["categorical_feature"] == ["code"], "the caller's settings aren't changed"
#   Codes that are decimal numbers, as some partners' are, in plot_propensity()'s model
codes = truth.head(1000).select("x", code=c("code").cast(pl.Float64), flag=pl.Series(rng.random(1000) < 0.3))
assert len(fit_propensity(codes, predictors=["x", "code"], flag_col="flag", categorical_feature=["code"])) == 1000
print("categories: ok")

# ----- Errors --------------------------------------------------------------
people = Household(**who, partner_in_every_model=["age", "y"])
taken = small.with_columns(unit_age=1, sp_age=1)
fails(lambda: Household(unit="hh", partner="spouse"), "line=")
fails(lambda: Household(unit="hh", partner_in_every_model=["y"]), "partner=")
fails(lambda: Household(**who, partner_prefix="unit_"), "different")
fails(lambda: people.columns("agee"), "agee")
fails(lambda: SRMI(small, household=Household(unit="house")), "house", "not in the data")
fails(lambda: SRMI(small.with_columns(line=1), household=people), "same hh and line")
fails(lambda: SRMI(small.with_columns(spouse=0), household=people), "no partners")
fails(lambda: SRMI(taken, household=Household(unit="hh", summaries={"age": Summary(c("age"), "max", uses=["age"])})), "unit_age", "unit_prefix=")
fails(lambda: SRMI(taken, household=people), "sp_age", "partner_prefix=")
fails(lambda: SRMI(small, household=people, groups={"hh": SRMI.Group("hh")}), "groups=")
print("errors: ok")
