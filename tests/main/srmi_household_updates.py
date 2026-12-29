"""
SRMI.Household: what's asked for is in the models, and up to date when they use it.

A real run, with a look at what each model is given, compared to the same thing worked
out one person at a time from the data as it is at that moment:

    - when a model is fit, for everyone, and when each member of a household is drawn,
      after the ones before them were
    - the features LightGBM was really fit with: what's in every model, what one variable
      asks for, and in the first iteration nothing that hasn't been imputed yet
    - a summary of the whole household is without the person's own value while that's being
      imputed, so it isn't given away, and with it everywhere else
    - the tuner has the same columns as the models that it chooses settings for
    - from imputed variables: age, with summaries of it in polars and narwhals, a y/n and
      its amount, a category in steps, and one that comes from the donor of another
"""

import lightgbm
import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation.impute import Impute
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities import tuning_jobs
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

c = pl.col
Summary = SRMI.Household.Summary
N_ITERATIONS = 3

# ----- Households of 1 to 5, with a couple in most of them -----------------
set_seed(4)
rng = RandomNumberGenerator()
sizes = rng.integers(1, 6, 500)
hh = np.repeat(np.arange(500), sizes)
line = np.concatenate([np.arange(1, size + 1) for size in sizes])
n = len(hh)
couple = np.repeat((sizes > 1) & (rng.random(500) < 0.8), sizes) & (line <= 2)
theirs = np.repeat(rng.normal(size=500), sizes)
age = np.where(line <= 2, rng.integers(25, 80, n), rng.integers(0, 30, n))
worked = (age >= 18) & (rng.random(n) < 0.7)
earnings = np.where(worked, np.exp(10 + 0.5 * theirs + 0.5 * rng.normal(size=n)).round(), 0)
insured = theirs + rng.normal(size=n) > 0
df = pl.DataFrame(
    {
        "hh": hh, "line": line, "spouse": np.where(couple, 3 - line, 0), "x": rng.normal(size=n) + theirs,
        "educ": rng.integers(1, 5, n), "age": age, "health": np.clip(3 + theirs + rng.normal(size=n), 1, 5).round().astype(int),
        "insured": insured, "premium": np.where(insured, rng.integers(100, 900, n), 0), "earnings": earnings,
        "hours": np.where(worked, rng.integers(10, 60, n), 0), "snap": np.repeat(rng.random(500) < 0.2, sizes),
    }
)  # fmt: skip
#   Whole households' answers, and some more people's
everyone = np.repeat(rng.random(500) < 0.25, sizes)
for names in [["age"], ["health"], ["insured", "premium"], ["earnings"], ["hours"]]:
    hidden = pl.Series(everyone | (rng.random(n) < 0.15))
    df = df.with_columns(pl.when(~hidden).then(name).alias(name) for name in names)
df = df.with_columns(pl.when(~pl.Series(everyone)).then("snap").alias("snap"))

people = SRMI.Household(
    unit="hh", line="line", partner="spouse", head=c("line") == 1,
    partner_in_every_model=["educ", "age", "earnings"], household_in_every_model=["earnings", "premium"],
    summaries={
        #   For everyone in it, but only the others when it's their own age or hours that are imputed
        "children": Summary(c("age") < 18, "count", uses=["age"], in_every_model=True),
        "full_time": Summary(nw.col("hours") >= 35, "count", uses=["hours"], in_every_model=True),
        "total": Summary(c("earnings"), "sum", uses=["earnings"], in_every_model=True),
        #   For the others
        "oldest": Summary(nw.col("age"), "max", uses=["age"], include_me=False, in_every_model=True),
        "unwell": Summary(nw.col("health") <= 2, "count", uses=["health"], include_me=False, in_every_model=True),
        "premiums": Summary(c("premium"), "max", uses=["premium"], include_me=False, in_every_model=True),
        "average": Summary(c("earnings"), "mean", uses=["earnings"], include_me=False, in_every_model=True),
        "working_adults": Summary((nw.col("age") >= 18) & nw.col("worked"), "count", uses=["age", "worked"], include_me=False),
    },
)  # fmt: skip
small = {"num_iterations": 15, "num_leaves": 6}
srmi = SRMI(
    df, index=["hh", "line"], predictors=["x", "educ"], household=people, n_implicates=1, n_iterations=N_ITERATIONS,
    seed=2, parallel=False, parameters=Parameters.LightGBM(parameters=small),
)  # fmt: skip
srmi.add("age")
srmi.add_category("health", ordered=True, steps=[c("health") >= 3, c("health") >= 4], split_within=True)
#   The premium comes with whether they're insured, from the same donor
with_premium = Parameters.LightGBM(parameters=small, parameters_pmm=Parameters.pmm(donate_list=["premium"]))
srmi.add("insured", parameters=with_premium)
srmi.add_two_part("earnings", yn_var="worked", partner_variables=["hours"])
srmi.add("hours", universe="worked", household_variables=["working_adults"])
srmi.add("snap", unit="hh")

# ----- What they should be, one person at a time ----------------------------


def number(value) -> float:
    return 0.0 if value is None else float(value)


def highest(values) -> float | None:
    return max((float(v) for v in values if v is not None), default=None)


def average(values) -> float | None:
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


#   {column: (the variables it's from, its value from the other members' rows, or everyone's)}
ANSWERS = ["age", "health", "insured", "worked", "earnings", "hours"]
SHOULD_BE = {f"unit_{v}": ([v], lambda rows, v=v: sum(number(r[v]) for r in rows)) for v in [*ANSWERS, "premium"]}
SHOULD_BE |= {
    "unit_children": (["age"], lambda rows: sum(r["age"] is not None and r["age"] < 18 for r in rows)),
    "unit_oldest": (["age"], lambda rows: highest(r["age"] for r in rows)),
    "unit_full_time": (["hours"], lambda rows: sum(r["hours"] is not None and r["hours"] >= 35 for r in rows)),
    "unit_total": (["earnings"], lambda rows: sum(number(r["earnings"]) for r in rows)),
    "unit_unwell": (["health"], lambda rows: sum(r["health"] is not None and r["health"] <= 2 for r in rows)),
    "unit_premiums": (["premium"], lambda rows: highest(r["premium"] for r in rows)),
    "unit_average": (["earnings"], lambda rows: average(r["earnings"] for r in rows)),
    "unit_working_adults": (
        ["age", "worked"], lambda rows: sum(bool(r["worked"]) and r["age"] is not None and r["age"] >= 18 for r in rows),
    ),
}  # fmt: skip
EVERY = ["sp_educ", "sp_age", "sp_earnings", "unit_earnings", "unit_premium", "unit_children", "unit_oldest"]
EVERY += ["unit_total", "unit_full_time", "unit_unwell", "unit_premiums", "unit_average"]
#   The ones for everyone in the household, and the models that they're only about the others in: those of
#       what they use, and of whether they worked, which says whether there are any hours or earnings
WITH_ME = {"unit_children": ["age"], "unit_full_time": ["hours", "worked"], "unit_total": ["earnings", "worked"]}
ALSO = {"hours": ["unit_working_adults"], "worked": ["sp_hours"], "earnings": ["sp_hours"]}
ORDER = ["age", "health", "insured", "premium", "worked", "earnings", "hours", "snap"]


def columns_for(name: str) -> set[str]:
    same = [f"sp_{name}", f"unit_{name}"] if name in ANSWERS else []
    return {*EVERY, *same, *ALSO.get(name, [])}


def uses(column: str) -> list[str]:
    return SHOULD_BE[column][0] if column in SHOULD_BE else [column.removeprefix("sp_")]


def check(rows: pl.DataFrame, now: pl.DataFrame, where: str, used: set[str] | None = None, imputing: str = "") -> int:
    """These rows' columns (that are used) are what they should be from everyone's values now. Returns how many were checked."""
    values = now.select("hh", "line", "spouse", *[v for v in [*ANSWERS, "premium", "educ"]]).to_dicts()
    members = {}
    for r in values:
        members.setdefault(r["hh"], {})[r["line"]] = r
    columns = [name for name in rows.columns if name in SHOULD_BE or (name[:3] == "sp_" and name != "sp_n_oth")]
    if used is not None:
        assert not (gone := {name for name in used if name[:3] == "sp_" or name[:5] == "unit_"} - set(rows.columns)), gone
        columns = [name for name in columns if name in used]
    for row in rows.select("hh", "line", *columns).iter_rows(named=True):
        mine = members[row["hh"]]
        partner = mine.get(mine[row["line"]]["spouse"])
        others = [r for other, r in mine.items() if other != row["line"]]
        for name in columns:
            if name in SHOULD_BE:
                should = SHOULD_BE[name][1](list(mine.values()) if name in WITH_ME and imputing not in WITH_ME[name] else others)
            else:
                should = None if partner is None else number(partner[name.removeprefix("sp_")])
            given = row[name]
            same = given is None if should is None else given is not None and abs(given - should) < 1e-6
            assert same, f"{where}: {name} is {given}, not {should}, for {row['hh'], row['line']}"
    return len(columns) * rows.height


# ----- Look at what each model is given --------------------------------------
def collected(data) -> pl.DataFrame:
    return nw.from_native(data).lazy().collect().to_polars()


original = dict(tune=tuning_jobs.tune, train=lightgbm.train, rounds=Impute._draw_rounds, merge=Impute._merge_imputes_to_df)
fit_with, steps, now, checked = [], [], {}, {"fit": 0, "drawn": 0, "tuned": 0}


def tune(srmi, console):
    """What the tuner would fit, before the first iteration (without fitting it)."""
    for variable in srmi.variables:
        name = variable.impute_var
        start = collected(srmi._before_model(variable))
        for _, models, _, about in srmi._impute_for_tuning(variable).models_to_tune():
            given = collected(models[0].df)
            assert given.height, f"{name}: nothing to tune on"
            checked["tuned"] += check(given, start, f"{name}, {about['model']}, when it's tuned", columns_for(name), name)


def train(*args, **kwargs):
    model = original["train"](*args, **kwargs)
    fit_with.append(set(model.feature_name()))
    return model


def merge(self, *args, **kwargs):
    now["data"] = collected(original["merge"](self, *args, **kwargs))
    return now["data"]


def draw_rounds(self, df, df_impute, draw, predict, **options):
    name = srmi.implicates[0].parent.variables[self.variable_number - 1].impute_var
    now["data"] = collected(df)
    step = dict(name=name, iteration=1 + sum(s["last"] for s in steps), models=list(fit_with), draws=0, last=name == "snap")
    where = f"{name}, iteration {step['iteration']}"
    fit_with.clear()
    used = set().union(*step["models"])
    checked["fit"] += check(now["data"], now["data"], f"{where}, when it's fit", used, name)

    def look(rows):
        step["draws"] += 1
        given = collected(rows)
        checked["drawn"] += check(given, now["data"], f"{where}, draw {step['draws']}", used, name)
        return draw(rows)

    out = original["rounds"](self, df, df_impute, look, predict, **options)
    steps.append(step)
    return out


tuning_jobs.tune, lightgbm.train, Impute._draw_rounds, Impute._merge_imputes_to_df = tune, train, draw_rounds, merge
try:
    srmi.run()
finally:
    tuning_jobs.tune, lightgbm.train, Impute._draw_rounds, Impute._merge_imputes_to_df = original.values()

# ----- The models have them ---------------------------------------------------
for step in steps:
    expected = columns_for(step["name"])
    if step["iteration"] == 1:
        #   Only from what's been imputed by then
        done = {"educ", *ORDER[: ORDER.index("worked" if step["name"] == "worked" else step["name"])]}
        expected = {column for column in expected if set(uses(column)) <= done}
    assert step["models"], f"{step['name']}: no model was fit"
    for features in step["models"]:
        given = {f for f in features if f in SHOULD_BE or (f[:3] == "sp_" and f != "sp_n_oth")}
        assert given == expected, (step["name"], step["iteration"], "missing", expected - given, "extra", given - expected)
    if step["iteration"] > 1 and step["name"] in ("age", "insured"):
        assert step["draws"] > 1, "the members are drawn one at a time"
assert {s["name"] for s in steps} == set(ORDER) - {"premium"} and steps[-1]["iteration"] == N_ITERATIONS

# ----- They really changed, and are right at the end ---------------------------
done = collected(srmi.df_implicates[0])
first = df.select("hh", "line", before="age").join(done, on=["hh", "line"])
assert not done.select("age", "health", "insured", "premium", "earnings", "hours", "snap").null_count().sum_horizontal().item()
assert first.filter(c("before").is_null() & c("age").is_not_null()).height > 200, "ages were imputed"
check(done, done, "in the completed data")
started = collected(srmi.df).select("hh", "line", at_first="unit_children")
changed = started.join(done, on=["hh", "line"]).filter(c("at_first") != c("unit_children")).height
assert changed > 100, "children changed as ages were imputed"
print(f"{len(steps)} models: {checked['fit']:,} values when fit and {checked['drawn']:,} when drawn, all up to date")
print(f"tuning: {checked['tuned']:,} values, all as they are in the models")
assert checked["tuned"] > 10_000
print(f"unit_children changed for {changed} of {n} people as ages were imputed")
print("household updates: ok")
