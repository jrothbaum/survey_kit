"""
Which settings work together, for each imputation model: runs every combination
on a tiny file and writes model-options.md.

    .venv/bin/python benchmarks/imputation/model_options.py            all of it (1-2 minutes)
    .venv/bin/python benchmarks/imputation/model_options.py --only LightGBM   print one model's, don't write

Each setting is run with and without, from the same seed, so one that does
nothing gives the same answers. The answers are checked as well: possible
values, none left missing, and donors from the right group.
"""

from __future__ import annotations

import argparse
import inspect
import json
import linecache
import logging
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
PAGE = HERE / "model-options.md"
WORKERS, THREADS = 7, 2

#   What a run was like
WORKS, NOTHING, WRONG, LATER = "works", "does nothing", "wrong", "not built"
REFUSED, LATE, CRASHED, NONE = "refused", "refused late", "crashed", "no setting"
MARKS = {
    WORKS: "✅", LATER: "🔧", REFUSED: "❌", NOTHING: "⚪", NONE: "–", LATE: "🕐", WRONG: "⚠️", CRASHED: "💥"
}  # fmt: skip
#   Shouldn't be on the page
BUGS = (LATE, WRONG, CRASHED)
MEANING = {
    WORKS: "Runs, and the answers are possible ones that are related to the truth",
    NOTHING: "Runs, but the setting doesn't change anything",
    WRONG: "**Bug:** runs, but the answers are wrong",
    REFUSED: "Doesn't make sense, so it's an error before the run starts",
    LATER: "Could make sense, but isn't built. An error before the run starts",
    LATE: "**Bug:** an error with an explanation, but only once the run gets to that variable",
    CRASHED: "**Bug:** an error that doesn't say what to change",
    NONE: "The model doesn't have this setting",
}
FAILED = (NONE, REFUSED, LATER, LATE, CRASHED)
#   What the messages of the ones that aren't built have in them
NOT_BUILT = (
    "is for the default hot deck, without error=",
)  # fmt: skip
#   Why a setting does nothing, if that's how it should be. Anything else that does nothing is a bug
NOTHING_TO_DO = {
    "knearest=": "Everyone's donor is from their own leaf, so there's no number to choose. A warning says so",
    "winsor=": "A y/n has no extreme values",
    "match_on=": "A y/n is the same after any transformation",
    "cv_folds=": "It's for matching on predictions, and leaf and the hot deck match on leaves",
    "categorical_feature=": "It's for an estimator= that uses categories itself. The default forest splits the codes",
}

ERRORS = ["default", "pmm", "Random", "leaf"]
#   A category that's matched on groups of people, not on the predictors that matter in this file
CELLS = ("HotDeck", "StatMatch")
TARGETS = {"y": "Amount", "yn": "y/n", "level": "Ordered category", "kind": "Text category"}
GROUPS = {"none": None, "nested": ["state", "county"], "separate": [["state", "county"], ["job"]]}


# ----------------------------------------------------------------- the tiny file
def make_data():
    import polars as pl

    from survey_kit.utilities.random import RandomData

    c = pl.col
    rd = RandomData(1_500, seed=7).index("id").integer("county", 0, 39).integer("job", 0, 14).integer("sex", 0, 1)
    rd.normal("x1").normal("x2").float("weight", 1, 4).integer("region", 0, 3)
    rd.with_columns(state=c("county") // 5, hh=c("id") // 2, half=c("id") % 2)
    rd.normal("u_state", sd=0.6, by="state").normal("u_county", sd=0.4, by="county").normal("u_job", sd=0.5, by="job")
    rd.normal("latent", mean=c("x1") + 0.5 * c("x2") + c("u_state") + c("u_county") + c("u_job"), sd=0.7)
    rd.with_columns(
        y=100 + 10 * c("latent"),
        yn=c("latent") > 0,
        level=c("latent").cut([-1, 0, 1], labels=["1", "2", "3", "4"]).cast(pl.String).cast(pl.Int64),
        kind=c("latent").cut([-0.7, 0.7], labels=["a", "b", "c"]).cast(pl.String),
    )
    rd.normal("other", mean=c("latent") * 3, sd=1)
    rd.normal("noise").float("hide", 0, 1).float("hide_x", 0, 1)
    rd.drop("u_state", "u_county", "u_job", "latent")
    return rd.to_df(compress=False)


# ----------------------------------------------------------------- the models
def models() -> dict:
    """name: (ModelType, Parameters function, its settings, the variables it's meant for)"""
    import numpy as np
    import polars as pl
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.linear_model import Ridge

    from survey_kit.imputation.parameters import Parameters as P
    from survey_kit.imputation.srmi import SRMI
    from survey_kit.imputation.variable import Variable

    MT = Variable.ModelType

    class Own(SRMI.Imputer):
        returns = SRMI.Imputer.Predictions

        def fit(self, X, y, weight, seed):
            x, w = self._x(X), weight.to_numpy()
            self.beta = np.linalg.lstsq(x * w[:, None] ** 0.5, y.cast(pl.Float64).to_numpy() * w**0.5)[0]

        def predict(self, X, seed):
            return SRMI.Imputer.Predictions(self._x(X) @ self.beta)

        def _x(self, X):
            #   (text and missing values come as they are, and are up to the model)
            codes = pl.selectors.categorical() | pl.selectors.enum()
            return X.with_columns(codes.to_physical()).fill_null(0).with_columns(one=1.0).to_numpy().astype(float)

    small = {"num_leaves": 6, "min_data_in_leaf": 10, "num_iterations": 30, "verbose": -1}
    trees = {"n_estimators": 20}
    return {
        "Regression, OLS": (MT.Regression, P.Regression, {}, "y"),
        "Regression, Logit": (MT.Regression, P.Regression, {"model": P.RegressionModel.Logit}, "yn"),
        "LightGBM": (MT.LightGBM, P.LightGBM, {"parameters": {**small, "objective": "regression"}}, "y"),
        "LightGBM, binary": (MT.LightGBM, P.LightGBM, {"parameters": {**small, "objective": "binary"}}, "yn"),
        "LightGBM, quantiles": (
            MT.LightGBM, P.LightGBM, {"quantiles": [0.25, 0.5, 0.75], "parameters": {**small, "objective": "quantile"}}, "y",
        ),
        "RandomForest": (MT.RandomForest, P.RandomForest, {"parameters": trees}, "y"),
        "XGBoost": (MT.XGBoost, P.XGBoost, {"parameters": trees}, "y"),
        "CatBoost": (MT.CatBoost, P.CatBoost, {"parameters": {"iterations": 20}}, "y"),
        "SklearnModel, trees": (MT.SklearnModel, P.SklearnModel, {"factory": lambda: ExtraTreesRegressor(**trees)}, "y"),
        "SklearnModel, ridge": (MT.SklearnModel, P.SklearnModel, {"factory": Ridge}, "y"),
        "Multinomial": (MT.Multinomial, P.Multinomial, {"parameters": trees}, "kind"),
        "OrderedCategorical": (MT.OrderedCategorical, P.OrderedCategorical, {"parameters": trees}, "level"),
        "HotDeck": (MT.HotDeck, P.HotDeck, {"model_list": [["region", "sex"], ["sex"]]}, "y"),
        "StatMatch": (MT.StatMatch, P.StatMatch, {"model_list": [["region", "sex"], ["sex"]]}, "y"),
        "TwoSampleRegression": (MT.TwoSampleRegression, P.TwoSampleRegression, {"bins": 2}, "y"),
        "Your own (SRMI.Imputer)": (Own(), P.Imputer, {}, "y"),
    }  # fmt: skip


# ----------------------------------------------------------------- the other settings
#   What each one changes: a setting of the model, pmm(), add(), SRMI() or the data
OPTIONS = {
    "knearest=": "Fewer donors to choose from",
    "winsor=": "Limits on extreme values",
    "donate_by=": "Donors from the same group",
    "donate_list=": "Another variable from the same donor",
    "match_on=": "Matching on more than one form of the variable",
    "cv_folds=": "Donors predicted by models fit to others",
    "random_share=": "Fit to a part of the donors",
    "group_shrinkage_k=": "Fixed shrinkage, with groups",
    "categorical_feature=": "A predictor as a category",
    "steps=": "A category in steps. LightGBM does it too, from add_category(), for an ordered one",
    "tune=": "Tuning, with a folder in Tuner(path_save_dir=)",
    "tune=, no folder": "Tuning, without one",
    "weight=": "A survey weight",
    "bootstrap off": "No bootstrap",
    "missing predictor": "A predictor with missing values",
    "text predictor": "A text predictor, in categorical=",
    "text, not declared": "A text predictor, without categorical=",
    "By=": "A model for each group",
    "universe=": "Only some people are asked",
    "same_as=": "Often the same as another answer",
    "groups=": "The other one in a couple as a predictor. Couples are drawn one at a time, if the model can",
    "two_part": "add_two_part()",
}


class NoSetting(Exception):
    """This model doesn't have it."""


def run(model: str, target: str, error: str, groups: str, option: str | None = None):
    """The completed file, and the messages that were warnings."""
    import polars as pl

    from survey_kit import logger
    from survey_kit.imputation.parameters import Parameters
    from survey_kit.imputation.impute import Impute
    from survey_kit.imputation.srmi import SRMI
    from survey_kit.utilities.random import set_seed

    c = pl.col
    modeltype, function, settings, _ = models()[model]
    settings = dict(settings)
    available = inspect.signature(function).parameters
    df = make_data()
    keep = ["id", "x1", "x2", "sex", "region", "state", "county", "job"]
    hidden = c("hide") < 0.3
    predictors, add, given, pmm = ["x1", "x2", "sex", "region"], {}, {}, {}
    phase = "setup"
    warned: list[str] = []

    class Listen(logging.Handler):
        def emit(self, record):
            if record.levelno == logging.WARNING:
                warned.append(record.getMessage())

    def use(name, value):
        if name not in available:
            raise NoSetting
        settings[name] = value

    def use_pmm(name, value):
        #   (some models have it as their own setting)
        if name in available:
            settings[name] = value
        elif "parameters_pmm" in available and settings.get("error", Parameters.ErrorDraw.pmm) != Parameters.ErrorDraw.Random:
            pmm[name] = value
        else:
            raise NoSetting

    if error != "default":
        use("error", Parameters.ErrorDraw[error])
    if groups != "none":
        use("group_levels", GROUPS[groups])
    if model == "OrderedCategorical":
        settings["categories"] = sorted(df[target].unique().to_list())
    if model == "TwoSampleRegression" and target == "yn":
        settings["is_boolean"] = True

    if option == "knearest=":
        use_pmm("knearest", 2)
    elif option == "winsor=":
        use_pmm("winsor", (0.1, 0.9))
    elif option == "donate_by=":
        use_pmm("donate_by", ["sex"])
    elif option == "donate_list=":
        use_pmm("donate_list", ["other"])
        keep.append("other")
        df = df.with_columns(pl.when(~hidden).then(c("other")).alias("other"))
    elif option == "match_on=":
        use_pmm("match_on", [c(target), c(target).cast(pl.Float64) ** 2])
    elif option == "cv_folds=":
        use("cv_folds", 3)
    elif option == "random_share=":
        use("random_share", 0.6)
    elif option == "group_shrinkage_k=":
        if groups == "none":
            raise NoSetting
        use("group_shrinkage_k", 200.0)
    elif option == "categorical_feature=":
        use("categorical_feature", ["region"])
    elif option == "steps=":
        first = c(target) == "a" if target == "kind" else c(target) >= 3 if target == "level" else c(target) == 1
        use("steps", [first])
    elif option in ("tune=", "tune=, no folder"):
        from survey_kit.imputation.utilities.tuning import FloatRange, HyperparameterSpace, IntRange, Tuner

        use("tune", True)
        space = {"alpha": FloatRange(50, 500)} if model.endswith("ridge") else {"max_depth": IntRange(3, 4)}
        if model == "CatBoost":
            space = {"depth": IntRange(3, 4)}
        settings["tuner"] = Tuner(
            space=HyperparameterSpace(**space), n_trials=2, seed=3,
            path_save_dir=tempfile.mkdtemp(dir=os.environ["_survey_kit_data_root_"]) if option == "tune=" else "",
        )  # fmt: skip
    elif option == "weight=":
        given["weight"] = "weight"
        keep.append("weight")
    elif option == "bootstrap off":
        given["bootstrap"] = SRMI.Bootstrap(enabled=False)
    elif option == "missing predictor":
        name = "region" if model in CELLS else "x2"
        df = df.with_columns(pl.when(c("hide_x") > 0.15).then(c(name)).alias(name))
    elif option in ("text predictor", "text, not declared"):
        df = df.with_columns(text=pl.format("r{}", (c("region") * 3 + 1) % 4))
        keep.append("text")
        predictors = ["x1", "x2", "sex", "text"]
        if option == "text predictor":
            given["categorical"] = ["text"]
        if model in CELLS:
            settings["model_list"] = [["text", "sex"], ["sex"]]
    elif option == "By=":
        add["By"] = ["half"]
        keep.append("half")
    elif option == "universe=":
        add["universe"] = c("sex") == 1
        add["no_value"] = {"y": 0.0, "yn": False, "level": 0, "kind": ""}[target]
    elif option == "same_as=":
        changed = c("hide_x") < 0.2
        df = df.with_columns(before=pl.when(changed).then(c(target).shift(3).fill_null(strategy="backward")).otherwise(target))
        keep.append("before")
        add["same_as"] = "before"
    elif option == "groups=":
        given["groups"] = {"hh": SRMI.Group(index="hh", sources=["x1" if target == "kind" else target])}
        keep.append("hh")

    if pmm:
        settings["parameters_pmm"] = Parameters.pmm(**pmm)
    if option == "two_part":
        if target != "y":
            raise NoSetting
        df = df.with_columns(y=pl.when(c("x1") > -0.5).then(c("y")).otherwise(0.0))
    if target == "level":
        given["ordered"] = ["level"]
    if target == "kind":
        given["categorical"] = [*given.get("categorical", []), "kind"]
    data = df.select(*keep, pl.when(~hidden).then(c(target)).alias(target))
    truth = df.sort("id")[target]

    listen = Listen()
    logger.addHandler(listen)
    try:
        set_seed(5)
        parameters = function(**settings)
        path = tempfile.mkdtemp(dir=os.environ["_survey_kit_data_root_"])
        srmi = SRMI(
            data, index=["id"], predictors=predictors, n_implicates=1, n_iterations=2, seed=11,
            storage=SRMI.Storage(path_model=f"{path}/m"), parallel=SRMI.Parallel(enabled=False), **given,
        )  # fmt: skip
        if option == "two_part":
            srmi.add_two_part("y", yn_var="has_y", modeltype=modeltype, parameters=parameters, **add)
        else:
            srmi.add(target, modeltype=modeltype, parameters=parameters, **add)
        #   (run() checks everything first, and then says it's running)
        imputing = Impute.run

        def started(self):
            nonlocal phase
            phase = "run"
            return imputing(self)

        Impute.run = started
        try:
            srmi.run()
        finally:
            Impute.run = imputing
        out = srmi.df_implicates[0].lazy().collect().sort("id")
        warned += srmi.warnings()["message"].to_list()
    except NoSetting:
        raise
    except BaseException as e:
        e.phase = phase
        raise
    finally:
        logger.removeHandler(listen)
    problem = check(out, data.sort("id"), truth, model, target, option)
    return out[target].to_list(), problem, warned


def check(out, data, truth, model, target, option) -> str | None:
    """What's wrong with the answers, if anything."""
    import polars as pl

    c = pl.col
    missing = data[target].is_null()
    if (left := out[target].null_count()) > 0:
        return f"{left} are still missing"
    reported = data[target].drop_nulls().unique()
    if target != "y":
        extra = [""] if target == "kind" else [0]
        values = out[target]
        possible = {*reported.to_list(), *extra}
        bad = [value for value in values.to_list() if value not in possible]
        if bad:
            return f"imputes values that aren't answers, such as {f'{bad[0]:.2f}' if isinstance(bad[0], float) else repr(bad[0])}"
    if option == "donate_by=" and target == "y":
        donors = data.filter(~missing).select("y", donor_sex="sex")
        pairs = out.filter(missing).join(donors, on="y", how="inner")
        if pairs.height and (share := (pairs["sex"] != pairs["donor_sex"]).mean()) > 0:
            return f"{share:.0%} of donors are from another group"
        if not pairs.height:
            return "the values aren't from donors"
    if option == "donate_list=":
        if out["other"].null_count():
            return "the other variable is still missing"
        donors = data.filter(~missing).select("other", donor=target)
        pairs = out.filter(missing).join(donors, on="other", how="left")
        if pairs["donor"].null_count() or (pairs["donor"] != pairs[target]).any():
            return "the other variable isn't from the same donor"
    if model not in CELLS and option not in ("two_part", "universe="):
        #   (about 0.4 for a good model of this file)
        both = pl.DataFrame({"imputed": out[target], "truth": truth}).filter(missing)
        related = both.select(pl.corr(c("imputed").rank(), c("truth").rank())).item()
        if related is None or not related > 0.12:
            return f"the imputed values have almost nothing to do with the truth (a correlation of {related or 0:.2f})"
    return None


def same(a: list, b: list) -> bool:
    """Except for rounding: a forest adds up its trees in whatever order they finish."""
    return all(x == y or (isinstance(x, float) and isinstance(y, float) and abs(x - y) < 1e-6) for x, y in zip(a, b))


def explained(e: BaseException) -> bool:
    """survey_kit raised it itself, rather than an error in it or in another package."""
    frame = e.__traceback__
    while frame.tb_next is not None:
        frame = frame.tb_next
    file = frame.tb_frame.f_code.co_filename
    code = linecache.getlines(file)[frame.tb_frame.f_lineno - 1 : frame.tb_lineno]
    return "survey_kit/" in file and "/site-packages/" not in file and any("raise " in line for line in code[-1:])


def attempt(*key, baseline=None) -> dict:
    """The status, and the message if there is one."""
    try:
        values, problem, warned = run(*key)
    except NoSetting:
        return {"status": NONE}
    except BaseException as e:
        while e.__cause__ is not None and not getattr(e, "phase", None):
            e = e.__cause__
        text = " ".join(str(e).split()) or type(e).__name__
        if not explained(e):
            return {"status": CRASHED, "message": f"{type(e).__name__}: {text}"}
        if getattr(e, "phase", "run") != "setup":
            return {"status": LATE, "message": text}
        return {"status": LATER if any(words in text for words in NOT_BUILT) else REFUSED, "message": text}
    if problem:
        return {"status": WRONG, "message": problem, "values": values}
    #   (its own check says if donate_list= worked: the variable itself doesn't change)
    if baseline is not None and key[-1] != "donate_list=" and same(values, baseline):
        option = key[-1] if len(key) > 4 else None
        if option == "groups=" and key[0] in CELLS:
            return {"status": NOTHING, "message": "These only use their cells", "values": values}
        if option not in NOTHING_TO_DO:
            return {"status": WRONG, "message": "the setting doesn't change anything", "values": values}
        return {"status": NOTHING, "message": NOTHING_TO_DO[option], "values": values}
    return {"status": WORKS, "message": "", "values": values}


# ----------------------------------------------------------------- running them
def errors_of(model: str) -> list[str]:
    """default is pmm, except where the default is a hot deck."""
    if "error" not in inspect.signature(models()[model][1]).parameters:
        return ["default"]
    return ERRORS if model == "OrderedCategorical" else ERRORS[1:]


def jobs() -> list[tuple]:
    """(model, target, error): every kind of groups, and for the model's own kind of variable, every other setting."""
    return [(m, t, e) for m in models() for t in TARGETS for e in errors_of(m)]


def work(job: tuple) -> list[dict]:
    model, target, error = job
    main = models()[model][3] == target
    results = []

    def record(groups, option, result):
        results.append(
            dict(model=model, target=target, error=error, groups=groups, option=option, **{k: v for k, v in result.items() if k != "values"})
        )

    base = attempt(model, target, error, "none")
    if error in ("Random", "leaf") and base["status"] == WORKS:
        pmm = attempt(model, target, "pmm", "none")
        if "values" in pmm and same(base["values"], pmm["values"]):
            base = {**base, "status": WRONG, "message": f"error={error} gives the same answers as error=pmm"}
    record("none", None, base)
    for groups in GROUPS:
        here = base
        if groups != "none":
            if base["status"] in FAILED:
                continue
            here = attempt(model, target, error, groups, baseline=base["values"])
            record(groups, None, here)
        if groups == "separate" or not main or here["status"] in FAILED:
            continue
        #   (the same seed gives the same answers, or "does nothing" can't be seen)
        assert same(run(model, target, error, groups)[0], here["values"]), f"{job} {groups}: not reproducible"
        for option in OPTIONS:
            record(groups, option, attempt(model, target, error, groups, option, baseline=here["values"]))
    return results


def part(i: int, n: int, only: str | None, path: str) -> None:
    logging.getLogger("survey_kit").setLevel(logging.CRITICAL)
    import warnings

    from survey_kit import logger

    warnings.filterwarnings("ignore")
    logger.setLevel(logging.WARNING)
    for handler in list(logger.handlers):
        handler.setLevel(logging.CRITICAL + 1)
    #   (the ones with every setting take the longest, so they're spread out)
    todo = [job for job in jobs() if only is None or job[0].startswith(only)]
    todo.sort(key=lambda job: models()[job[0]][3] != job[1])
    mine = todo[i::n]
    Path(path).write_text(json.dumps([row for job in mine for row in work(job)]))


def run_all(only: str | None) -> list[dict]:
    rows, processes = [], []
    with tempfile.TemporaryDirectory() as folder:
        for i in range(WORKERS):
            root = Path(folder) / str(i)
            root.mkdir()
            env = {
                **os.environ, "_survey_kit_data_root_": str(root), "OMP_NUM_THREADS": str(THREADS),
                "POLARS_MAX_THREADS": str(THREADS),
            }  # fmt: skip
            command = [sys.executable, __file__, "--part", str(i), "--out", str(root / "out.json")] + (["--only", only] if only else [])
            log = open(root / "log.txt", "w")
            processes.append((subprocess.Popen(command, env=env, stdout=log, stderr=log), root))
        for process, root in processes:
            if process.wait() != 0:
                raise RuntimeError((root / "log.txt").read_text()[-3000:])
            rows += json.loads((root / "out.json").read_text())
    return rows


# ----------------------------------------------------------------- the page
def table(header: list[str], lines: list[list[str]]) -> str:
    out = [header, ["---"] * len(header), *lines]
    return "\n".join("| " + " | ".join(line) + " |" for line in out) + "\n"


def summary(found: dict) -> str:
    """{(error, groups): status} as one mark, and the ones that are different."""
    counts = defaultdict(int)
    for status in found.values():
        counts[status] += 1
    most = max(counts, key=counts.get)
    parts = [MARKS[most]]
    errors, groups = list(dict.fromkeys(e for e, _ in found)), list(dict.fromkeys(g for _, g in found))
    left = {k: v for k, v in found.items() if v != most}
    #   The same for all of an error= or for all with groups, then one by one
    for kind, names in ((1, groups), (0, errors)):
        for name in names if len(names) > 1 else []:
            rows = {k: v for k, v in found.items() if k[kind] == name}
            if set(rows) <= set(left) and len(set(rows.values())) == 1:
                label = {"none": "without groups", "nested": "with groups"}.get(name, name)
                parts.append(f"{label} {MARKS[next(iter(rows.values()))]}")
                left = {k: v for k, v in left.items() if k not in rows}
    parts += [f"{e}{' with groups' if g == 'nested' else ' without groups'} {MARKS[v]}" for (e, g), v in left.items()]
    return "<br>".join(parts)


def page(rows: list[dict]) -> str:
    status = {(r["model"], r["target"], r["error"], r["groups"], r["option"]): r["status"] for r in rows}
    order = list(models())
    pairs = [(m, e) for m in order for e in errors_of(m)]
    label = {"default": "–"}

    def name(model, error):
        return [model, label.get(error, error) if model != "OrderedCategorical" or error != "default" else "none (hot deck)"]

    def with_groups(m, t, e):
        if (m, t, e, "nested", None) not in status:
            return ""
        nested, separate = (status[m, t, e, g, None] for g in ("nested", "separate"))
        return MARKS[nested] if nested == separate else f"one list {MARKS[nested]}<br>separate {MARKS[separate]}"

    out = [
        "# Which Settings Work Together\n",
        "For people working on survey_kit. `model_options.py` writes this page, so run it again instead of editing it:\n",
        "```\n.venv/bin/python benchmarks/imputation/model_options.py\n```\n",
        "It imputes a file of 1,500 people, with 30% of one variable missing, once for each combination. That shows what runs, not "
        "how accurate it is. Each setting is compared to the same run without it, from the same seed. The script fails if there's "
        "a bug.\n",
        table(["", ""], [[MARKS[s], MEANING[s]] for s in MARKS]),
        "The reasons are in [the last section](#why).\n",
        "## Model, `error=` and kind of variable\n",
        table(["Model", "`error=`", *TARGETS.values()], [
            [*name(m, e), *(MARKS[status[m, t, e, "none", None]] for t in TARGETS)] for m, e in pairs
        ]),
        "## The same, with `group_levels=`\n",
        "One list (`[\"state\", \"county\"]`) and separate lists (`[[\"state\", \"county\"], [\"job\"]]`). Blank means it doesn't work "
        "without groups either.\n",
        table(["Model", "`error=`", *TARGETS.values()], [[*name(m, e), *(with_groups(m, t, e) for t in TARGETS)] for m, e in pairs]),
        "## Other settings\n",
        "One at a time, for the kind of variable each model is meant for, with every `error=` that works, and with and without "
        "`group_levels=`. A cell has the usual result first, then the exceptions.\n",
    ]  # fmt: skip
    for title, columns in {
        "Regressions and LightGBM": order[:5], "Trees and scikit-learn": order[5:10], "Categories, hot decks and others": order[10:],
    }.items():  # fmt: skip
        lines = []
        for option, meaning in OPTIONS.items():
            cells = []
            for m in columns:
                found = {(e, g): s for (mm, _, e, g, o), s in status.items() if mm == m and o == option}
                if option == "group_shrinkage_k=":
                    found = {k: v for k, v in found.items() if k[1] != "none"}
                cells.append(summary(found) if found else MARKS[NONE])
            lines.append([f"**{option if not option.endswith('=') else f'`{option}`'}**<br>{meaning}", *cells])
        out += [f"### {title}\n", table(["", *columns], lines)]

    out += ["## Why\n"]
    reasons = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["status"] in (WORKS, NONE):
            continue
        message = re.sub(r"such as [\d.]+$|of -?[\d.]+\)$", "", row["message"])
        message = re.sub(r"^(y|yn|level|kind|has_y)(:| is) ", r"(the variable)\2 ", message)
        message = message.replace("add_category('kind'", "add_category('...'").strip(" ,(")
        what = f"{row['option']}" if row["option"] else ("group_levels=" if row["groups"] != "none" else f"{TARGETS[row['target']]}")
        reasons[row["status"]][what, message[:260]].append((row["model"], row["error"], row["groups"]))
    for s in (CRASHED, WRONG, LATE, LATER, NOTHING, REFUSED):
        lines, merged = [], defaultdict(list)
        for (what, message), where in sorted(reasons[s].items()):
            merged[message, tuple(sorted(set(where)))].append(what)
        for (message, where), whats in merged.items():
            who = []
            what = "Any" if set(whats) == set(TARGETS.values()) else ", ".join(whats)
            for m in order:
                errors = list(dict.fromkeys(e for mm, e, _ in where if mm == m))
                if errors:
                    every = set(errors) == set(errors_of(m))
                    who.append(m if every else f"{m} ({', '.join(errors)})")
            lines.append([what, "; ".join(who), message.replace("|", "\\|") or "No message"])
        if lines:
            out += [f"### {MARKS[s]} {MEANING[s]}\n", table(["", "Model", "Message"], lines)]
    return "\n".join(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only")
    parser.add_argument("--part", type=int)
    parser.add_argument("--out")
    parser.add_argument("--json", help="save the results here too")
    args = parser.parse_args()
    if args.part is not None:
        part(args.part, WORKERS, args.only, args.out)
    else:
        rows = run_all(args.only)
        if args.json:
            Path(args.json).write_text(json.dumps(rows))
        if args.only:
            for row in rows:
                if row["status"] != NONE:
                    print(*(str(row[k]) for k in ("status", "model", "target", "error", "groups", "option", "message") if k in row), sep=" | ")
        else:
            PAGE.write_text(page(rows))
            print(f"{len(rows)} combinations: {PAGE}")
        bugs = [row for row in rows if row["status"] in BUGS]
        for row in bugs:
            print("BUG", *(row[k] for k in ("status", "model", "target", "error", "groups", "option", "message")), sep=" | ")
        sys.exit(bool(bugs))
