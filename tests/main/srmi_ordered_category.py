"""
Imputing an ordered category: the completed data look like the data without
anything missing, for the default hot deck and for matching on the average rank.

    - each category's share, and its relationship with a predictor. (Donors
      used to be predicted by the model that was fit on them, for matching on
      the average rank: too few in the lowest and highest categories, and a
      relationship that was too strong. The y/n of two_part() with a
      RandomForest used it too.)
    - people who could be at either end are, and not in the middle
    - donate_by, a category that nobody has, and only one that somebody has
"""

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomData, RandomNumberGenerator, set_seed

c = pl.col
MT = Variable.ModelType
levels = ["poor", "fair", "good", "excellent"]
n = 4_000

draws = RandomData(n_rows=n, seed=20261228).index("id")
for name in ["x1", "x2", "x3", "x4", "e"]:
    draws = draws.normal(name, mean=0, sd=1)
truth = draws.integer("ends", 0, 1).integer("u", 0, 1).to_df(compress=False)
#   x1 matters a little, and the rest not at all: easy to overfit
rank = (0.5 * c("x1") + c("e")).cut([-1.2, 0, 1.2], labels=["0", "1", "2", "3"]).cast(pl.String).cast(pl.Int64)
truth = truth.with_columns(rank=rank).with_columns(
    health=c("rank").replace_strict(dict(enumerate(levels)), return_dtype=pl.String),
    #   Half are at one of the ends, and the others in between
    split=pl.when(c("ends") == 1).then(3 * c("u")).otherwise(1 + c("u")),
    amount=pl.when(c("rank") >= 2).then(100.0 + 10 * c("x1")).otherwise(0.0),
)
set_seed(20261228)
#   More likely to be missing with a higher x1
missing = pl.Series(RandomNumberGenerator().random(n)) < 0.35 * (1 + truth["x1"].tanh())
xs = ["x1", "x2", "x3", "x4"]


def run(name: str, modeltype, parameters: dict, model=xs, data: pl.DataFrame = truth) -> list[pl.DataFrame]:
    df = data.select("id", *xs, "ends", pl.when(~missing).then(name).alias(name))
    srmi = SRMI(df, index="id", n_implicates=3, n_iterations=1, seed=1, parallel=False)
    if name == "amount":
        srmi.add_two_part(name, yn_var="any", model=model, modeltype=modeltype, parameters=parameters)
    else:
        srmi.add(name, model=model, modeltype=modeltype, parameters=parameters, no_value="" if name == "health" else 0)
    srmi.run()
    out = [nw.from_native(f).lazy().collect().to_polars().sort("id") for f in srmi.df_implicates]
    assert all(f[name].null_count() == 0 for f in out)
    return out


def slope(y: pl.Series) -> float:
    return float(np.polyfit(truth["x1"].to_numpy(), y.cast(pl.Float64).to_numpy(), 1)[0])


def ordered(**options) -> dict:
    return Parameters.OrderedCategorical(levels, **options)


if __name__ == "__main__":
    pmm = Parameters.ErrorDraw.pmm
    assert ordered()["error"] is None
    assert ordered(knearest=5)["error"] == pmm and ordered(estimator=object)["error"] == pmm

    def boosted():
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(max_iter=50)

    want = truth["health"].value_counts(normalize=True)
    want_slope = slope(truth["rank"])
    methods = {
        "hot deck": ordered(),
        "average rank": ordered(error=pmm),
        "average rank, no out-of-bag predictions": ordered(estimator=boosted),
        "leaf": ordered(error=Parameters.ErrorDraw.leaf),
    }
    for label, parameters in methods.items():
        completed = run("health", MT.OrderedCategorical, parameters)
        shares = pl.concat(completed)["health"].value_counts(normalize=True).join(want, on="health")
        off = (shares["proportion"] - shares["proportion_right"]).abs().max()
        ranks = [f["health"].replace_strict(levels, range(4), return_dtype=pl.Int64) for f in completed]
        ratio = np.mean([slope(r) for r in ranks]) / want_slope
        print(f"{label}: shares off by up to {off:.3f}, slope {ratio:.2f} of the truth")
        assert off < 0.02, (label, off)
        assert 0.8 < ratio < 1.1, (label, ratio)

    #   A y/n in two parts
    completed = run("amount", MT.RandomForest, Parameters.RandomForest())
    want_yes = truth["rank"] >= 2
    yes = np.mean([f["any"].mean() for f in completed])
    ratio = np.mean([slope(f["any"]) for f in completed]) / slope(want_yes)
    print(f"two parts: {yes:.3f} yes (truth {want_yes.mean():.3f}), slope {ratio:.2f} of the truth")
    assert abs(yes - want_yes.mean()) < 0.025 and 0.8 < ratio < 1.1, (yes, ratio)

    #   Either end: the average is in the middle for everyone
    completed = run("split", MT.OrderedCategorical, Parameters.OrderedCategorical([0, 1, 2, 3]), model=["ends", "x1"])
    for f in completed:
        at_ends = f.filter(missing, c("ends") == 1)["split"].is_in([0, 3]).mean()
        assert at_ends > 0.97, at_ends
    print("ok - either end")

    #   Donors from the same group; categories without anyone
    completed = run("health", MT.OrderedCategorical, ordered(donate_by="ends"))
    assert set(completed[0]["health"]) == set(levels)
    more = Parameters.OrderedCategorical(["none", *levels])
    assert set(run("health", MT.OrderedCategorical, more)[0]["health"]) == set(levels)
    same = truth.with_columns(health=pl.lit("good"))
    assert set(run("health", MT.OrderedCategorical, ordered(), data=same)[0]["health"]) == {"good"}
    try:
        run("health", MT.OrderedCategorical, Parameters.OrderedCategorical(levels[1:]))
    except Exception as e:
        assert "poor" in str(e), e
    else:
        raise AssertionError("no error for a category that isn't in the list")
    print("ok - groups and categories")

    print("PASSED")
