"""
Multinomial's donors: a random tree's leaf is the hot deck cell, and the
donor is drawn from it in proportion to the weight.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from survey_kit import logger
from survey_kit.imputation import impute
from survey_kit.imputation.parameters import (
    Parameters,
    multinomial_forest_parameters,
    random_forest_classifier,
)
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities.leaf_donor_matching import (
    RandomTreeHotDeck,
    draw_from_cells,
)
from survey_kit.imputation.variable import Variable
from survey_kit.orchestration.config import Config
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

set_seed(20261227)
rng = RandomNumberGenerator()

logger.info("=== Draws from a cell are in proportion to the weight ===")
donor_cells = np.array([7, 3, 7, 3, 7, 9])
weight = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])
n = 40_000
drawn = draw_from_cells(donor_cells, np.repeat([7, 3, 9, 5], n), weight, rng).reshape(4, n)
#   Cell 7: donors 0, 2 and 4, with weights 1, 3 and 0
assert set(np.unique(drawn[0])) == {0, 2}
assert abs((drawn[0] == 2).mean() - 0.75) < 0.015
#   Cell 3: donor 3 has no weight. Cell 9's only donor has none, cell 5 has no donors
assert (drawn[1] == 1).all() and (drawn[2:] == -1).all()

logger.info("=== Every tree with a donor is equally likely, whatever the size of its leaf ===")
#   Tree 0: a leaf with only donor 0. Tree 1: one with donors 1 to 9. Tree 2: no donors
hot_deck = RandomTreeHotDeck(np.ones(10), n, rng)
alone = np.array([1] + [0] * 9)
for donor_leaves, leaf in ((alone, 1), (alone, 0), (alone, 5)):
    hot_deck.add_tree(donor_leaves, np.full(n, leaf))
assert abs((hot_deck.donors == 0).mean() - 0.5) < 0.015
assert (np.abs(np.bincount(hot_deck.donors, minlength=10)[1:] / n - 0.5 / 9) < 0.01).all()

logger.info("=== Donors are from the recipient's group ===")
groups = np.arange(10) % 2
hot_deck = RandomTreeHotDeck(np.ones(10), 1_000, rng, groups, np.arange(1_000) % 2)
hot_deck.add_tree(np.zeros(10, dtype=int), np.zeros(1_000, dtype=int))
assert (groups[hot_deck.donors] == np.arange(1_000) % 2).all()

logger.info("=== The imputed shares match the forest's probabilities ===")
#   x says a lot about the category; the weight does too, so leaving the
#       weight out of the draw would show
n = 6_000
df = pl.DataFrame({"id": np.arange(n), "x": rng.integers(0, 4, n), "z": rng.normal(size=n)})
u = rng.random(n)
df = df.with_columns(
    pl.Series("job", np.array(["cook", "nurse", "welder"])[(u > 0.2 + 0.2 * df["x"].to_numpy()).astype(int) + (u > 0.9)])
).with_columns(
    w=pl.when(pl.col("job") == "nurse").then(5.0).otherwise(1.0),
    job=pl.when(pl.Series(rng.random(n) < 0.4)).then(None).otherwise(pl.col("job")),
)


def run(name: str, n_trees: int | None = 30, cpus: int | None = None, weight: str = "w", **options) -> pl.DataFrame:
    parameters = {"min_samples_leaf": 50, **options}
    if n_trees is not None:
        parameters["n_estimators"] = n_trees
    if cpus is not None:
        parameters["n_jobs"] = cpus
    srmi = SRMI(
        df,
        index="id",
        variables=[
            Variable(
                impute_var="job", model=["x", "z"], modeltype=Variable.ModelType.Multinomial,
                parameters=Parameters.Multinomial(parameters=parameters),
            )
        ],
        replication=SRMI.Replication(n_implicates=1, n_iterations=1, seed=7),
        parallel=SRMI.Parallel(enabled=False),
        bootstrap=SRMI.Bootstrap(enabled=False),
        defaults=SRMI.Defaults(weight=weight),
        storage=SRMI.Storage(path_model=f"{Config().path_temp_files}/py_multinomial_{name}", force_start=True),
    )  # fmt: skip
    srmi.run()
    return srmi.df_implicates[0].lazy().collect().sort("id").select("id", "x", "job")


missing = df["job"].is_null()
weighted = run("weighted").filter(missing)
assert weighted["job"].null_count() == 0


def shares(data: pl.DataFrame, weight: pl.Expr) -> pl.DataFrame:
    return (
        data.group_by("x", "job").agg(weight.alias("n")).sort("x", "job")
        .with_columns(share=pl.col("n") / pl.col("n").sum().over("x"))
    )  # fmt: skip


both = shares(weighted, pl.len()).join(shares(df.filter(~missing), pl.col("w").sum()), on=["x", "job"], how="right")
worst = (both["share"].fill_null(0) - both["share_right"]).abs().max()
logger.info(both)
assert worst < 0.07, worst
#   Without the weight, there are far fewer nurses
unweighted = run("unweighted", weight="").filter(missing)
assert (weighted["job"] == "nurse").mean() > (unweighted["job"] == "nurse").mean() + 0.15

logger.info("=== The same seed gives the same values with any number of CPUs ===")
assert run("cpus_1", cpus=1).equals(run("cpus_4", cpus=4))
assert run("cpus_7", cpus=7).equals(run("cpus_1", cpus=1))
#   ... and with a seed for the forest: if each batch started from it, their
#       trees would repeat, more often the smaller the batches
assert run("seed_1", cpus=1, random_state=3).equals(run("seed_4", cpus=4, random_state=3))

#   ... or with little memory for the trees, which makes the batches smaller
at_once = impute._trees_at_once
assert at_once(16, 1e6) == 16 and at_once(16, 140 * 2**20) == 3 and at_once(16, 1e12) == 1
in_memory, asked = impute._TREES_IN_MEMORY, []
impute._TREES_IN_MEMORY = 1
impute._trees_at_once = lambda *a: asked.append(at_once(*a)) or asked[-1]
one_by_one = run("little_memory", cpus=4)
impute._TREES_IN_MEMORY, impute._trees_at_once = in_memory, at_once
assert asked and set(asked) == {1}, asked
assert one_by_one.equals(run("cpus_1_again", cpus=1))

#   (Multinomial fits the forest in batches, which needs scikit-learn's own)
assert type(random_forest_classifier({})).__module__.startswith("sklearn.")

logger.info("=== Defaults, which parameters= overrides ===")
assert multinomial_forest_parameters({}, 50_000) == {"n_estimators": 25, "max_features": 1.0}
assert multinomial_forest_parameters({}, 50_001) == {
    "n_estimators": 25, "max_features": 1.0, "max_samples": 50_000
}  # fmt: skip
theirs = {"n_estimators": 100, "max_features": "sqrt", "max_samples": None}
assert multinomial_forest_parameters(theirs, 60_000) == theirs
assert "max_samples" not in multinomial_forest_parameters({"bootstrap": False}, 60_000)
#   What's used in a run
default = run("default", n_trees=None)
assert default.equals(run("trees_25", n_trees=25))
assert not default.equals(run("trees_100", n_trees=100))
assert not default.equals(run("fewer_people", n_trees=25, max_samples=500))

logger.info("ALL PASSED")
