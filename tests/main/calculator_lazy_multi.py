#   StatCalculator:
#       - several Statistics objects give the same estimates/SEs as one
#           Statistics covering the same columns
#       - a lazy input (including a pending join) gives the same results
#           as the collected input, through both the batched replicate
#           path and the per-replicate fallback
import narwhals as nw
import polars as pl
from polars.testing import assert_frame_equal

from survey_kit.statistics.bootstrap import bayes_bootstrap
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.random import RandomData, generate_seed, set_seed

set_seed(9182)
n_rows = 2_000
n_replicates = 8
base = (
    RandomData(n_rows=n_rows, seed=generate_seed())
    .index("index")
    .integer("year", 2016, 2019)
    .float("x", 0, 1)
    .integer("inc", 0, 100_000)
    .float("unused", 0, 1)
    .to_df()
)
weights = pl.concat(
    [
        base.select("index"),
        bayes_bootstrap(
            n_rows=n_rows,
            n_draws=n_replicates + 1,
            seed=generate_seed(),
            initial_weight_index=0,
            prefix="weight_",
        ),
    ],
    how="horizontal",
)
df_lazy = base.lazy().join(weights.lazy(), on="index")
df_eager = df_lazy.collect()
replicates = Replicates(weight_stub="weight_", n_replicates=n_replicates, bootstrap=True)


def run(df, statistics, by) -> tuple[pl.DataFrame, pl.DataFrame]:
    sc = StatCalculator(
        df,
        statistics=statistics,
        weight="weight_0",
        replicates=replicates,
        by=by,
        display=False,
    )
    keys = sc.variable_ids + sc.summarize_vars

    def tidy(d):
        d = nw.from_native(d).lazy().collect().to_polars()
        return d.select(sorted(d.columns)).sort(keys, nulls_last=True)

    return tidy(sc.df_estimates), tidy(sc.df_ses)


def assert_same(a, b, label):
    for part, x, y in zip(["estimates", "ses"], a, b):
        assert x.columns == y.columns, f"{label} {part}: {x.columns} vs {y.columns}"
        #   (sums can differ in the last digit from one time to the next)
        assert_frame_equal(x, y, rel_tol=1e-9, abs_tol=1e-9)
    print(f"{label}: same, estimates {a[0].shape}")


for by_label, by in [
    ("one by (batched)", dict(year=["year"])),
    ("two bys (fallback)", dict(year=["year"], all=[])),
]:
    one = Statistics(stats=["mean", "median"], columns=["x", "inc"])
    #   Lazy input == collected input
    assert_same(run(df_lazy, one, by), run(df_eager, one, by), f"lazy vs eager, {by_label}")

    #   Several Statistics == one Statistics with the same columns
    split = [
        Statistics(stats=["mean", "median"], columns=["x"]),
        Statistics(stats=["mean", "median"], columns=["inc"]),
    ]
    assert_same(run(df_eager, split, by), run(df_eager, one, by), f"split columns, {by_label}")
    assert_same(run(df_lazy, split, by), run(df_eager, one, by), f"split columns lazy, {by_label}")

    #   Overlapping stats across Statistics objects (a shared "mean"
    #   column that has to be coalesced)
    overlap = [
        Statistics(stats=["mean"], columns=["x"]),
        Statistics(stats=["mean", "median"], columns=["inc"]),
    ]
    est, _ = run(df_eager, overlap, by)
    est_one, _ = run(df_eager, one, by)
    assert_frame_equal(est.select("mean"), est_one.select("mean"), rel_tol=1e-9, abs_tol=1e-9)
    assert est.filter(pl.col("Variable") == "x")["median"].is_null().all()
    assert est.filter(pl.col("Variable") == "inc")["median"].equals(
        est_one.filter(pl.col("Variable") == "inc")["median"]
    )
    print(f"overlapping stats, {by_label}: ok")

print("ALL OK")
