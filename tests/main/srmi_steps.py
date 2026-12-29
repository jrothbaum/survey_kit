"""
Pre and post steps: each one runs, at the right time and only then, and what it does is kept.

    - every step in a real run, in order, with each model and draw, next to the order written
      out here: the user's own, and the ones that SRMI adds for a universe, an amount, a
      household's answers and summaries, and one answer per household
    - each of the user's steps also signs a column in the data. The signatures that a model
      sees, and that are in the completed data, are of all of the steps so far: nothing is
      lost, or run twice, or in another process
    - however they're set: a function, polars or narwhals expressions, or a Variable(), and
      when one add() makes several variables
    - before variable selection and tuning, too, without changing the data that the run starts with
    - with several implicates in parallel, and after loading and extending a run
"""

import tempfile

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation import groups as unit_groups
from survey_kit.imputation.impute import Impute
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.selection import Selection
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

c = pl.col
PrePost = Variable.PrePost
Summary = SRMI.Household.Summary

# ----- Couples, and some with a child ----------------------------------------
set_seed(11)
rng = RandomNumberGenerator()
sizes = rng.integers(2, 4, 200)
hh = np.repeat(np.arange(200), sizes)
line = np.concatenate([np.arange(1, size + 1) for size in sizes])
n = len(hh)
worked = (line <= 2) & (rng.random(n) < 0.7)
occupation = np.where(worked, rng.integers(0, 40, n), -1)
truth = pl.DataFrame(
    {
        "hh": hh, "line": line, "spouse": np.where(line <= 2, 3 - line, 0), "x": rng.normal(size=n),
        "age": np.where(line <= 2, rng.integers(25, 80, n), rng.integers(0, 25, n)), "worked": worked,
        "earnings": np.where(worked, rng.integers(100, 9000, n), 0), "hours": np.where(worked, rng.integers(5, 60, n), 0),
        "occupation": occupation, "major": np.where(worked, occupation // 10, -1), "snap": np.repeat(rng.random(200) < 0.3, sizes),
    }
)  # fmt: skip
whole = np.repeat(rng.random(200) < 0.2, sizes)
df = truth
for names in [["age"], ["worked", "earnings", "hours", "occupation", "major"]]:
    hidden = pl.Series(whole | (rng.random(n) < 0.1))
    df = df.with_columns(pl.when(~hidden).then(name).alias(name) for name in names)
df = df.with_columns(pl.when(~pl.Series(whole)).then("snap").alias("snap"), signed=pl.lit(""), started=pl.lit(0))


# ----- The user's steps ------------------------------------------------------
def sign(df, name: str):
    return nw.from_native(df).with_columns(signed=nw.concat_str(nw.col("signed"), nw.lit(name + " "))).to_native()


def start(implicate):
    """(pre_initialize has the implicate, not the data)"""
    implicate.df = nw.from_native(implicate.df).with_columns(started=nw.col("started") + 1).to_native()


def user(name: str):
    return PrePost.Function(sign, parameters={"name": name})


def steps_for(name: str, **others) -> Variable.Transforms:
    return Variable.Transforms(pre=user(f"pre_{name}"), post=user(f"post_{name}"), **others)


selected = []


def select(df, y: str, formula: str, **others) -> str:
    """A selection method of the user's own, that keeps them all."""
    selected.append((y, signatures(df)))
    return ""


def new(path: str, n_implicates: int = 1, parallel: bool = False, choose: bool = False) -> SRMI:
    """choose: select the predictors of education, and tune everyone else's settings, before the run."""
    people = SRMI.Household(
        unit="hh", line="line", partner="spouse", head=c("line") == 1,
        partner_in_every_model=["earnings"],
        summaries={
            "adults": Summary(c("age") >= 18, "count", uses=["age"], in_every_model=True),
            "total": Summary(c("earnings"), "sum", uses=["earnings"], in_every_model=True),
        },
    )  # fmt: skip
    small = {"num_iterations": 5, "num_leaves": 4, "min_data_in_leaf": 20, "learning_rate": 0.1}
    if choose:
        del small["learning_rate"]
    srmi = SRMI(
        df, index=["hh", "line"], predictors=["x"], household=people, n_implicates=n_implicates, n_iterations=2, seed=5,
        parallel=parallel, parameters=Parameters.LightGBM(parameters=small, tune=choose), path_model=path,
    )  # fmt: skip
    #   A function, with expressions of both kinds: a list, wrapped or not
    age = c("age").clip(upper_bound=70).alias("age")
    srmi.add(
        "age",
        transforms=Variable.Transforms(
            pre=user("pre_age"),
            post=[age, nw.col("age").clip(lower_bound=1).alias("age"), PrePost.PolarsExpression(c("x").alias("x")), user("post_age")],
            pre_initialize=PrePost.Function(start, initialize=True),
            post_finalize=user("end_age"),
        ),
    )
    srmi.add_two_part("earnings", yn_var="worked", transforms=steps_for("earnings", post_finalize=user("end_earnings")))
    #   Also between one member's draw and the next
    srmi.add("hours", universe="worked", transforms=steps_for("hours", post_between_draws=True))
    #   A variable of the user's own, that isn't in a model but for these
    srmi.AddVariable(
        Variable(
            "education", model=["x", "age"], modeltype=Variable.ModelType.Regression,
            parameters=Parameters.Regression(), transforms=steps_for("education"),
            preselection=Selection(method=Selection.Method.Custom, function=select) if choose else None,
        )
    )
    srmi.add("snap", unit="hh", transforms=steps_for("snap"))
    return srmi


df = df.with_columns(education=pl.when(pl.Series(rng.random(n) > 0.1)).then(c("x") + pl.Series(rng.normal(size=n))))

# ----- What happens, in order --------------------------------------------------
happened: list[str] = []


def label(step) -> str:
    if isinstance(step, PrePost.Function):
        name, given = step.delegate.__name__, step.parameters or {}
        if name == "sign":
            return given["name"]
        if name == "with_summaries":
            return f"without me: {' '.join(given['columns'])}"
        if name == "with_others":
            return f"make: {' '.join(given['group'].others_name(given['name'], v) for v in given['variables'])}"
        return f"drop: {' '.join(given['columns'])}" if name == "_drop_columns" else name
    expressions = step.expression if isinstance(step.expression, list) else [step.expression]
    kind = "polars" if isinstance(step, PrePost.PolarsExpression) else "narwhals"
    return f"{kind}: {' '.join(e.meta.output_name() for e in expressions)}" if kind == "polars" else kind


def signatures(data) -> str:
    found = nw.from_native(data).lazy().collect()["signed"].unique().to_list()
    assert len(found) == 1, found
    return found[0]


def signed_so_far() -> str:
    return "".join(f"{name} " for name in happened if name.split("_")[0] in ("pre", "post", "end"))


classes = [PrePost.Function, PrePost.NarwhalsExpression, PrePost.PolarsExpression]
original = [k.call for k in classes]
original_draws, original_merge = Impute._draw_rounds, Impute._merge_imputes_to_df
original_models = Impute.models_to_tune
original_update = unit_groups.with_features


def recorded(call):
    def wrapped(self, data):
        happened.append(label(self))
        return call(self, data)

    return wrapped


def draw_rounds(self, df, *args, **kwargs):
    happened.append(f"MODEL {self.variable.impute_var}")
    assert signatures(df) == signed_so_far(), f"{happened[-1]} has {signatures(df)}, not {signed_so_far()}"
    return original_draws(self, df, *args, **kwargs)


tuned = []


def models_to_tune(self):
    if not self.variable.parameters.get("steps"):
        tuned.append((self.variable.impute_var, signatures(self.df)))
    return original_models(self)


def merge(self, *args, **kwargs):
    happened.append("draw")
    return original_merge(self, *args, **kwargs)


def update(df, groups, variables=None, without_me=False):
    """(Not a step: the summaries that use what changed)"""
    columns = [column for g in groups.values() for v in variables or [] for column in g.summaries_of(v)]
    if columns:
        happened.append(f"update{' without me' if without_me else ''}: {' '.join(columns)}")
    return original_update(df, groups, variables=variables, without_me=without_me)


def record(on: bool) -> None:
    unit_groups.with_features = update if on else original_update
    for k, call in zip(classes, original):
        k.call = recorded(call) if on else call
    Impute._draw_rounds, Impute._merge_imputes_to_df = (draw_rounds, merge) if on else (original_draws, original_merge)


#   In each iteration. "between" is once for every draw after the first, in an iteration where
#       members of a household are drawn one at a time (not the first one)
EVERY_ITERATION = """
pre_age
without me: unit_adults
make: unit_age
make: sp_age sp_earnings
MODEL age
draw
    between: update without me: unit_adults
drop: sp_age sp_earnings
drop: unit_age
polars: age
narwhals
polars: x
post_age
update: unit_adults

pre_earnings
without me: unit_total
make: unit_worked
make: sp_worked sp_earnings
MODEL worked
draw
    between: update without me: unit_total
drop: sp_worked sp_earnings
drop: unit_worked
update: unit_total

_two_part_value_consistency
without me: unit_total
make: unit_earnings
make: sp_earnings
MODEL earnings
draw
    between: update without me: unit_total
drop: sp_earnings
drop: unit_earnings
post_earnings
update: unit_total

narwhals
pre_hours
make: unit_hours
make: sp_earnings sp_hours
MODEL hours
draw
    between: post_hours
post_hours

pre_education
MODEL education
draw
post_education

pre_snap
make: sp_earnings
MODEL snap
draw
drop: sp_earnings
narwhals
post_snap
"""
AT_THE_END = ["end_age", "end_earnings", "drop: sp_earnings sp_hours", "drop: unit_hours"]


def expected(first: bool, draws: dict[str, int]) -> list[str]:
    """An iteration, with as many draws for each variable as there were."""
    out, name = [], ""
    for row in EVERY_ITERATION.split("\n"):
        if row.startswith("MODEL"):
            name = row.split()[1]
        if row.startswith("    between: "):
            assert not first or draws[name] == 1, f"{name} was drawn one member at a time before the others had values"
            out += [row.removeprefix("    between: "), "draw"] * (draws[name] - 1)
        elif row:
            out.append(row)
    return out


def count_draws(rows: list[str]) -> dict[str, int]:
    draws = {}
    for row in rows:
        if row.startswith("MODEL"):
            name = row.split()[1]
            draws[name] = 0
        elif row == "draw":
            draws[name] += 1
    return draws


def split(rows: list[str], at: str) -> list[list[str]]:
    starts = [i for i, row in enumerate(rows) if row == at]
    return [rows[i:j] for i, j in zip(starts, [*starts[1:], len(rows)])]


def compare(given: list[str], should: list[str], where: str) -> None:
    for i, (a, b) in enumerate(zip([*given, "(nothing)"], [*should, "(nothing)"])):
        assert a == b, f"{where}: {a!r} instead of {b!r}, after {given[max(0, i - 4) : i]}"
    assert len(given) == len(should), where


def signed(iterations: int) -> str:
    """The signatures of the user's steps, without those between draws."""
    names = ["age", "earnings", "hours", "education", "snap"]
    return " ".join([*[f"{when}_{v}" for _ in range(iterations) for v in names for when in ("pre", "post")], "end_age", "end_earnings"])


def without_repeats(text: str) -> str:
    rows = text.split()
    return " ".join(row for i, row in enumerate(rows) if row != "post_hours" or rows[i - 1] != "post_hours")


def check_run(srmi: SRMI, iterations: int, where: str) -> None:
    for i in range(len(srmi.implicates)):
        done = nw.from_native(srmi.df_implicates[i]).lazy().collect().to_native()
        given = signatures(done)
        assert without_repeats(given) == signed(iterations), f"{where}, implicate {i + 1}: {given}"
        assert done["started"].unique().to_list() == [1], f"{where}: pre_initialize runs once"
        #   What the expressions did was kept, and the temporary columns weren't
        assert done["age"].max() == 70 and done["age"].min() >= 1
        left = [name for name in done.columns if name[:3] == "sp_" or name in ("unit_age", "unit_worked", "unit_hours")]
        assert left == ["sp_n_oth"], f"{where}: only whether there's a partner stays, not {left}"
        assert done.group_by("hh").agg(c("snap").n_unique()).select(c("snap").max()).item() == 1
        assert (done.filter(~c("worked")).select("earnings", "hours").sum_horizontal() == 0).all()


folder = tempfile.TemporaryDirectory()
if __name__ == "__main__":
    # ----- Every step, in order --------------------------------------------------
    record(True)
    try:
        srmi = new(f"{folder.name}/one")
        srmi.run()
    finally:
        record(False)
    assert happened[0] == "start"
    iterations = split(happened, "pre_age")
    assert len(iterations) == 2 and sum(map(len, iterations)) == len(happened) - 1, happened[:6]
    n_steps = len(AT_THE_END)
    compare(iterations[-1][-n_steps:], AT_THE_END, "at the end")
    iterations[-1] = iterations[-1][:-n_steps]
    for i, rows in enumerate(iterations):
        draws = count_draws(rows)
        compare(rows, expected(i == 0, draws), f"iteration {i + 1}")
    assert draws["age"] > 1 and draws["hours"] > 1, "members were drawn one at a time"
    check_run(srmi, 2, "one implicate")
    assert signatures(srmi.df) == "", "the data that the run started with is as it was"

    # ----- Before the run: selection and tuning ------------------------------------
    happened.clear()
    record(True)
    Impute.models_to_tune = models_to_tune
    try:
        srmi = new(f"{folder.name}/choose", choose=True)
        original_signed = signed_so_far
        #   (the models in the run have only what's happened since it started)
        signed_so_far = lambda: "".join(  # noqa: E731
            f"{name} " for name in happened[happened.index("start") :] if name.split("_")[0] in ("pre", "post", "end")
        )
        srmi.run()
    finally:
        record(False)
        Impute.models_to_tune, signed_so_far = original_models, original_signed
    before, run = happened[: happened.index("start")], happened[happened.index("start") :]
    assert selected == [("education", "pre_education ")], f"selection has the data after its own pre step: {selected}"
    #   (the user's step for the y/n and the amount comes before the first of them)
    own = {"age": "pre_age ", "worked": "pre_earnings ", "earnings": "", "hours": "pre_hours ", "snap": "pre_snap "}
    assert dict(tuned) == own and len(tuned) == len(own), f"tuning has the data after each one's own pre steps: {tuned}"
    after_a_model = [row for row in before if row.startswith(("post", "end", "drop", "MODEL", "draw", "update"))]
    assert not after_a_model, f"only pre steps before the run: {after_a_model}"
    assert signatures(srmi.df) == "", "selection and tuning don't change the data that the run starts with"
    compare(run[-n_steps:], AT_THE_END, "at the end, tuned")
    for i, rows in enumerate(split(run[:-n_steps], "pre_age")):
        compare(rows, expected(i == 0, count_draws(rows)), f"tuned, iteration {i + 1}")
    check_run(srmi, 2, "tuned")

    # ----- In other processes, and after loading and extending it -------------------
    path = f"{folder.name}/parallel"
    new(path, n_implicates=2, parallel=True).run()
    srmi = SRMI.load(path)
    check_run(srmi, 2, "in parallel, loaded")
    srmi.extend(3)
    check_run(srmi, 3, "extended")

    # ----- An add() that makes several variables: once before the first, once after the last --
    data = truth.with_columns(
        hours_before=pl.when(pl.Series(rng.random(n) < 0.8)).then("hours").otherwise(c("hours") + 1),
        #   Most couples have the same interest
        interest=pl.Series(
            np.where(rng.random(n) < 0.7, np.repeat(rng.integers(0, 2, 200) * rng.integers(50, 60, 200), sizes), rng.integers(0, 2, n) * 45)
        ),
        health=pl.Series(rng.integers(1, 6, n)), signed=pl.lit(""), started=pl.lit(0),
    )  # fmt: skip
    answers = ["hours", "earnings", "interest", "health", "occupation", "major"]
    data = data.with_columns(
        [pl.when(~pl.Series(whole | (rng.random(n) < 0.1))).then(name).alias(name) for name in answers if name != "major"]
    ).with_columns(major=pl.when(c("occupation").is_not_null()).then("major"))
    people = SRMI.Household(unit="hh", line="line", partner="spouse", head=c("line") == 1)
    srmi = SRMI(
        data.drop("worked"), index=["hh", "line"], predictors=["x", "age"], household=people, n_implicates=1, n_iterations=2,
        seed=5, parallel=False, parameters=Parameters.LightGBM(parameters={"num_iterations": 5, "num_leaves": 4}),
    )  # fmt: skip

    given_to = []

    def once(name: str) -> Variable.Transforms:
        start_it = PrePost.Function(start, initialize=True)
        given_to.append(steps_for(name, pre_initialize=start_it, post_finalize=user(f"end_{name}")))
        return given_to[-1]

    srmi.add("hours", same_as="hours_before", transforms=once("hours"))
    srmi.add_two_part("earnings", yn_var="worked", first_alone=True, transforms=once("earnings"))
    srmi.add_two_part("interest", yn_var="has_interest", shared="couple", transforms=once("interest"))
    srmi.add_category(
        "health", ordered=True, steps=[c("health") >= 3], split_within=True, first_alone=True, transforms=once("health")
    )
    srmi.add_category("occupation", transforms=once("occupation"))
    srmi.add("snap", unit="hh", group_levels=["major", "occupation"], transforms=once("snap"))
    names = ["hours", "earnings", "interest", "health", "occupation", "snap"]
    how_many = len(srmi.variables)
    assert how_many > len(names) + 4, f"these are {how_many} variables"
    srmi.run()
    should = [f"{when}_{v}" for _ in range(2) for v in names for when in ("pre", "post")] + [f"end_{v}" for v in names]
    done = nw.from_native(srmi.df_implicates[0]).lazy().collect().to_native()
    given = signatures(done).split()
    assert done["started"].unique().to_list() == [len(names)], "pre_initialize runs once for each"
    assert all(len(steps) == 1 for t in given_to for steps in (t.pre, t.post, t.post_finalize, t.pre_initialize)), (
        "the caller's are unchanged, so they can be used again"
    )
    compare(sorted(given, key=lambda row: row[:3] == "end"), should, f"{how_many} variables from {len(names)} add()s")

    folder.cleanup()
    print(f"{len(happened)} steps, models and draws in order; {how_many} variables from {len(names)} add()s")
    print("steps: ok")
