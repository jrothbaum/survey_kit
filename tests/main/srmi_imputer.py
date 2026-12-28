"""
SRMI.Imputer: a model of your own, with fit(), predict() and what it returns.

    - what fit() and predict() are given, for numbers, y/n's and text
    - imputed values like those of SRMI's own regression, for both kinds, and draws
      used as they are
    - the weights: bootstrapped, or the survey's with draws_parameters, or as
      repeated rows without uses_weight
    - universes, two_part, couples drawn in turn, joint amounts
    - group effects, also with a model that fits its own data exactly
    - the same seed gives the same answers; saving, and running in parallel
    - errors for an incomplete class, settings that don't apply and bad returns
    - a warning that names the follow-ups when a y/n is drawn without a donor
"""

from __future__ import annotations

import tempfile

import numpy as np
import polars as pl
from sklearn.ensemble import ExtraTreesRegressor

from sklearn.linear_model import LinearRegression
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

c = pl.col
Predictions, Draws = SRMI.Imputer.Predictions, SRMI.Imputer.Draws


class BayesRegression(SRMI.Imputer):
    returns = Draws
    draws_parameters = True

    def __init__(self, ridge=0.0):
        self.ridge = ridge

    def fit(self, X, y, weight, seed):
        rng = np.random.default_rng(seed)
        x, y, w = self._matrix(X), y.to_numpy(), (weight / weight.mean()).to_numpy()
        inverse = np.linalg.pinv(x.T @ (x * w[:, None]) + self.ridge * np.eye(x.shape[1]))
        beta = inverse @ (x.T @ (w * y))
        self.sigma = np.sqrt((w * (y - x @ beta) ** 2).sum() / rng.chisquare(len(y) - x.shape[1]))
        self.beta = rng.multivariate_normal(beta, self.sigma**2 * inverse)

    def predict(self, X, seed):
        x = self._matrix(X)
        return Draws(x @ self.beta + np.random.default_rng(seed).normal(0, self.sigma, len(x)))

    def _matrix(self, X):
        return X.with_columns(intercept=1.0).to_numpy().astype(float)


class Linear(SRMI.Imputer):
    returns = Predictions

    def fit(self, X, y, weight, seed):
        x, w = self._matrix(X), weight.to_numpy()
        self.beta = np.linalg.lstsq(x * w[:, None] ** 0.5, y.cast(pl.Float64).to_numpy() * w**0.5)[0]

    def predict(self, X, seed):
        return Predictions(self._matrix(X) @ self.beta)

    def _matrix(self, X):
        return X.with_columns(intercept=1.0).to_numpy().astype(float)


class DrawAnswer(SRMI.Imputer):
    """A reported answer at random: any type."""

    returns = Draws

    def fit(self, X, y, weight, seed):
        self.y, self.p = y, (weight / weight.sum()).to_numpy()

    def predict(self, X, seed):
        return Draws(self.y[np.random.default_rng(seed).choice(len(self.y), X.height, p=self.p)])


SEEN = []


class Spy(DrawAnswer):
    def __init__(self, uses_weight=True, draws_parameters=False):
        self.uses_weight, self.draws_parameters = uses_weight, draws_parameters

    def fit(self, X, y, weight, seed):
        assert not hasattr(self, "y"), "every fit is on a new copy"
        SEEN.append(dict(X=X, y=y, weight=weight, seed=seed))
        super().fit(X, y, weight, seed)

    def predict(self, X, seed):
        SEEN.append(dict(X=X, seed=seed))
        return super().predict(X, seed)


set_seed(11)
rng = RandomNumberGenerator()
n = 6_000
x1, x2 = rng.normal(size=n), rng.normal(size=n)
shared = np.repeat(rng.normal(size=n // 2), 2)
worked = x1 + rng.normal(size=n) > -0.5
wage = np.where(worked, 3 + 0.5 * x1 + 0.7 * shared + 0.3 * rng.normal(size=n), 0.0)
interest = np.where(shared > 0, np.exp(shared).round(1) * 100, 0.0)   # joint accounts, for most
interest *= np.where(np.repeat(rng.uniform(size=n // 2) < 0.2, 2), rng.integers(1, 5, n), 1)
truth = pl.DataFrame(
    {
        "id": np.arange(n), "unit": np.arange(n) // 2, "line": np.arange(n) % 2 + 1, "spouse": 2 - np.arange(n) % 2,
        "x1": x1, "x2": x2, "weight": rng.uniform(1, 3, n),
        "worked": worked, "wage": wage, "interest": interest,
        "region": np.where(x2 > 0.4, "south", np.where(x2 > -0.4, "north", "west")),
    }
)  # fmt: skip
hidden = pl.Series(np.repeat(rng.uniform(size=n // 2) < 0.3, 2))   # both or neither of a couple
df = truth.with_columns(pl.when(~hidden).then(v).alias(v) for v in ["worked", "wage", "interest"])
BASE = dict(index="id", weight="weight", n_implicates=1, n_iterations=2, seed=5, parallel=False)


def couples(*sources):
    return {"couple": SRMI.Group.pairs(unit="unit", line="line", pointer="spouse", sources=list(sources))}


def run(srmi) -> pl.DataFrame:
    srmi.run()
    return srmi.df_implicates[0].lazy().collect().sort("id")


def fails(function, *words) -> None:
    try:
        function()
    except Exception as e:
        for word in words:
            assert word in str(e), f"{word!r} isn't in: {e}"
        return
    raise AssertionError(f"no error with {words}")


# ----- What the methods are given ------------------------------------------
data = df.with_columns(c("region").alias("place")).with_columns(pl.when(c("id") % 7 > 0).then("region").alias("region"))
srmi = SRMI(data, predictors=["x1", "place"], **{**BASE, "n_iterations": 1})
srmi.add("region", no_value="", modeltype=Spy())
out = run(srmi)
fit, draw = SEEN
assert isinstance(fit["X"], pl.DataFrame) and isinstance(fit["y"], pl.Series) and isinstance(fit["weight"], pl.Series)
assert fit["X"].columns == draw["X"].columns and fit["X"].schema == draw["X"].schema
assert fit["X"].schema["place"] == pl.Enum(["north", "south", "west"])
assert fit["X"].height == len(fit["y"]) == len(fit["weight"]) == data["region"].count()
assert draw["X"].height == data["region"].null_count()
assert all(isinstance(s["seed"], int) and 0 < s["seed"] < 2**31 for s in SEEN) and fit["seed"] != draw["seed"]
assert out["region"].null_count() == 0 and out["region"].dtype == pl.String
kept = data["region"].is_not_null()
assert (out["region"].filter(kept) == data["region"].filter(kept)).all()
print("inputs: ok")

# ----- Weights -------------------------------------------------------------
donors = data.filter(kept)
for spy in [Spy(), Spy(draws_parameters=True), Spy(uses_weight=False)]:
    SEEN.clear()
    srmi = SRMI(data, predictors=["x1"], **{**BASE, "n_iterations": 1})
    srmi.add("region", no_value="", modeltype=spy)
    run(srmi)
    weight = SEEN[0]["weight"].to_numpy()
    if spy.draws_parameters:
        assert np.allclose(weight, donors["weight"].to_numpy())
    elif spy.uses_weight:
        assert not np.allclose(weight, donors["weight"].to_numpy())
        assert np.corrcoef(weight, donors["weight"].to_numpy())[0, 1] > 0.2
    else:
        rows = SEEN[0]["X"]["x1"]
        assert (weight == 1).all() and len(rows) == donors.height
        #   Repeated rows, more of them with a high weight
        assert rows.n_unique() < 0.8 * len(rows)
        average = donors.filter(c("x1").is_in(rows.implode()))["weight"].mean()
        assert average > donors["weight"].mean() + 0.05
print("weights: ok")

# ----- Accuracy, universes and couples -------------------------------------
target = truth.filter(hidden)


def check(out: pl.DataFrame, label: str, like: tuple | None = None) -> tuple:
    assert out.select(pl.col("worked", "wage").null_count()).sum_horizontal().item() == 0
    assert out.filter(~c("worked"))["wage"].abs().max() == 0, "nobody without work has a wage"
    got = out.filter(hidden)
    workers, real = got.filter("worked"), target.filter("worked")
    rate = got["worked"].mean() - target["worked"].mean()
    mean = workers["wage"].mean() - real["wage"].mean()
    slope = [d.select(pl.cov("wage", "x1") / pl.var("x1")).item() for d in (workers, real)]

    def alike(d):
        one, two = (d.filter(c("line") == i).sort("unit") for i in (1, 2))
        both = one["worked"] & two["worked"]
        return np.corrcoef(one["wage"].filter(both), two["wage"].filter(both))[0, 1]

    print(f"{label}: rate {rate:+.3f}, mean {mean:+.3f}, slope {slope[0]:.2f}, couples {alike(got):.2f} "
          f"({alike(target):.2f})")
    assert abs(rate) < 0.05 and abs(mean) < 0.1
    assert abs(alike(got) - alike(target)) < 0.2, "partners are drawn from each other's values"
    #   (these linear models are only roughly right for couples, SRMI's too)
    assert like is None or abs(slope[0] - like[0]) < 0.12
    return slope


LOGIT = dict(
    modeltype=Variable.ModelType.Regression, parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit)
)


def model(wage_model, worked_model=None, **settings) -> SRMI:
    srmi = SRMI(df, predictors=["x1", "x2"], groups=couples("wage", "worked", "x1"), **{**BASE, "n_iterations": 5})
    srmi.add("worked", **(LOGIT if worked_model is None else dict(modeltype=worked_model)))
    srmi.add("wage", universe="worked", modeltype=wage_model, **settings)
    return srmi


random = Parameters.Regression(error=Parameters.ErrorDraw.Random)
regression = check(run(model(Variable.ModelType.Regression, parameters=random)), "SRMI's own regression")
first = run(model(BayesRegression(), Linear()))
check(first, "draws", regression)
assert first.equals(run(model(BayesRegression(), Linear()))), "the same seed gives the same values"
reported = set(df["wage"].drop_nulls().to_list())
assert not set(first.filter(hidden & c("worked"))["wage"].to_list()) & reported, "draws aren't matched"

out = run(model(Linear()))
check(out, "predictions", regression)
assert set(out["wage"].to_list()) <= reported, "predictions are matched to reported answers"
out = run(model(Linear(), parameters=Parameters.Imputer(error=Parameters.ErrorDraw.Random, cv_folds=0)))
check(out, "predictions, error=Random", regression)

#   A y/n is a yes with the predicted probability
chance = Parameters.Imputer(error=Parameters.ErrorDraw.Random)
yes = {}
for name, own in [("Linear", Linear()), ("sklearn", None)]:
    settings = dict(modeltype=own, parameters=chance) if own else dict(
        modeltype=Variable.ModelType.SklearnModel,
        parameters=Parameters.SklearnModel(factory=LinearRegression, error=Parameters.ErrorDraw.Random),
    )  # fmt: skip
    srmi = SRMI(df, predictors=["x1", "x2"], **BASE)
    srmi.add("worked", **settings)
    out = run(srmi)
    assert out["worked"].dtype == pl.Boolean and out["worked"].null_count() == 0
    shares = out.filter(hidden).group_by(c("x1") > 0).agg(c("worked").mean())
    yes[name] = dict(shares.iter_rows())
    assert "between 0 and 1" not in str(srmi.warnings().rows()), srmi.warnings()
print(f"y/n, error=Random: {yes}")
assert all(abs(yes["Linear"][k] - yes["sklearn"][k]) < 0.08 for k in (True, False))


class Score(Linear):
    """Not a probability."""

    def predict(self, X, seed):
        return SRMI.Imputer.Predictions(super().predict(X, seed).values * 10 - 5)


srmi = SRMI(df, predictors=["x1", "x2"], **BASE)
srmi.add("worked", modeltype=Score(), parameters=chance)
run(srmi)
assert "between 0 and 1" in str(srmi.warnings().rows()), srmi.warnings()

# ----- two_part and joint amounts ------------------------------------------
for own in [Linear(), DrawAnswer()]:
    srmi = SRMI(df, predictors=["x1", "x2"], groups=couples("interest"), shared="couple", **BASE)
    srmi.add_two_part("interest", yn_var="has_interest", modeltype=own)
    assert any("same" in v.impute_var for v in srmi.variables), "joint amounts were found"
    out = run(srmi)
    assert ((out["interest"] != 0) == out["has_interest"]).all() and out["interest"].null_count() == 0
    both = out.filter(hidden & c("has_interest").all().over("unit"))
    same = both.select((c("interest").n_unique().over("unit") == 1).mean()).item()
    print(f"joint amounts, {own.name}: {same:.2f} the same")
    assert abs(same - 0.85) < 0.1

# ----- group_levels= --------------------------------------------------------


class Trees(SRMI.Imputer):
    returns = Predictions

    def fit(self, X, y, weight, seed):
        self.model = trees(seed).fit(X.to_numpy(), y.to_numpy(), weight.to_numpy())

    def predict(self, X, seed):
        return Predictions(self.model.predict(X.to_numpy()))


def trees(seed=0):
    #   Each tree fits its own data exactly: nothing's left for the groups in-sample
    return ExtraTreesRegressor(50, random_state=seed)


n_groups, size = 50, 60
group = np.repeat(np.arange(n_groups), size)
effect = rng.normal(size=n_groups)[group]
x = rng.normal(size=n_groups * size) + 0.5 * effect
amount = x + effect + rng.normal(size=len(x))
grouped = pl.DataFrame(
    {"id": np.arange(len(x)), "group": [f"g{g}" for g in group], "x": x, "amount": amount, "yes": amount > 0}
)
asked = ~pl.Series(rng.uniform(size=len(x)) < 1 / (1 + np.exp(-x)))
grouped_missing = grouped.with_columns(pl.when(asked).then(v).alias(v) for v in ["amount", "yes"])


def group_effect(name, modeltype, **settings) -> float:
    """The groups' effect among the people imputed, given x: 1 is the same as in the truth."""
    srmi = SRMI(grouped_missing, index="id", predictors=["x"], n_implicates=1, n_iterations=5, seed=3, parallel=False)
    srmi.add(name, modeltype=modeltype, **settings)
    out = run(srmi)
    X = np.column_stack([np.ones(len(x)), x, effect])[~asked.to_numpy()]
    imputed, real = (np.linalg.lstsq(X, d.filter(~asked)[name].cast(pl.Float64).to_numpy())[0][2] for d in (out, grouped))
    print(f"group effect, {name}, {getattr(modeltype, 'name', modeltype)}, {list(settings)}: {imputed / real:.2f}")
    return imputed / real


levels = dict(group_levels=["group"])
sklearn = dict(modeltype=Variable.ModelType.SklearnModel, parameters=Parameters.SklearnModel(factory=trees))
assert abs(group_effect("amount", Linear())) < 0.3
assert abs(group_effect("amount", Linear(), **levels) - 1) < 0.2
assert abs(group_effect("yes", Linear(), **levels) - 1) < 0.35
assert group_effect("amount", Trees(), **levels) > 0.6
assert group_effect("amount", **sklearn, **levels) > 0.6
print("group_levels: ok")

# ----- Saving, resuming and parallel ---------------------------------------
with tempfile.TemporaryDirectory() as path:
    srmi = SRMI(df, predictors=["x1", "x2"], path_model=f"{path}/m", **{**BASE, "n_implicates": 2, "parallel": True})
    srmi.add("worked", modeltype=Linear())
    srmi.add("wage", universe="worked", modeltype=BayesRegression(ridge=2.0))
    srmi.run()
    loaded = SRMI.load(f"{path}/m")
    assert loaded.variables[-1].modeltype.ridge == 2.0
    loaded.extend(3)
    assert all(d.lazy().collect()["wage"].null_count() == 0 for d in loaded.df_implicates)
print("saving: ok")

# ----- The warning ---------------------------------------------------------
more = df.with_columns(hours=pl.when(c("worked")).then(40 + 2 * c("x1")).otherwise(c("worked").cast(pl.Float64)))
srmi = SRMI(more, predictors=["x1", "x2"], **{**BASE, "n_iterations": 1})
srmi.add("worked", modeltype=DrawAnswer())
srmi.add("hours", universe="worked", modeltype=Linear())
srmi.add("wage", universe="worked", modeltype=Linear())
srmi.run()
messages = " ".join(srmi.warnings()["message"].to_list())
assert "DrawAnswer makes its own draws" in messages and "hours, wage" in messages, messages
print("warning: ok")


# ----- Errors --------------------------------------------------------------
class NoFit(SRMI.Imputer):
    returns = Draws

    def predict(self, X, seed): ...


class NoPredict(SRMI.Imputer):
    returns = Draws

    def fit(self, X, y, weight, seed): ...


class NoReturns(NoFit):
    returns = "draws"  # not the class

    def fit(self, X, y, weight, seed): ...


class Gives(SRMI.Imputer):
    returns = Draws

    def __init__(self, function):
        self.function = function

    def fit(self, X, y, weight, seed): ...

    def predict(self, X, seed):
        return self.function(X.height)


def add(modeltype, name="worked", **settings):
    srmi = SRMI(df, predictors=["x1", "x2"], **{**BASE, "n_iterations": 1})
    srmi.add(name, modeltype=modeltype, **settings)
    return srmi


fails(lambda: add(Linear), "worked", "Linear()", "parentheses")
fails(lambda: add(NoFit()), "worked", "NoFit", "fit()")
fails(lambda: add(NoPredict()), "worked", "NoPredict", "predict()")
fails(lambda: add(NoReturns()), "worked", "NoReturns", "Predictions")
fails(lambda: add(DrawAnswer(), parameters=Parameters.Imputer()), "worked", "makes its own draws", "parameters=")
fails(lambda: add(DrawAnswer(), group_levels=["region"]), "worked", "makes its own draws", "group_levels=")
fails(lambda: add(Linear(), parameters=Parameters.LightGBM()), "worked", "Parameters.Imputer")
missing_region = df.with_columns(pl.when(c("id") > 50).then("region").alias("region"))
fails(
    lambda: SRMI(missing_region, predictors=["x1"], **BASE).add("region", no_value="", modeltype=Linear()),
    "region", "returns Draws",
)  # fmt: skip
for function, name, words in [
    (lambda n: np.zeros(n), "wage", "Draws(values), not ndarray"),
    (lambda n: Draws(np.zeros(n - 1)), "wage", "values for"),
    (lambda n: Draws(np.full(n, np.nan)), "wage", "missing or infinite"),
    (lambda n: Draws(np.zeros((n, 1))), "wage", "one-dimensional"),
    (lambda n: Draws([0.0] * n), "wage", "not list"),
    (lambda n: Draws(np.full(n, 0.5)), "worked", "True or False"),
    (lambda n: Draws(np.full(n, "a")), "wage", "numbers"),
]:
    fails(lambda: add(Gives(function), name).run(), name, "Gives.predict()", words)
print("errors: ok")
