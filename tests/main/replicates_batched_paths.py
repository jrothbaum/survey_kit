"""
StatCalculator's batched replicate SEs (StatCalculator._try_calculate_replicates_batched)
against the general per-replicate loop, on both batched layouts: the long
builders (small data, the default here) and the wide ones (large data -
forced here by setting basic_calculations._LONG_MAX_ROWS to 0). Covers
simple stats with filters and shares, plain and interpolated quantiles,
gini, quantiles and gini on one column (one shared sorted pass), nulls, a
by-group where a column is all null, a by-group key with nulls, two-key
and no by-groups, and lazy input.
"""

import polars as pl

import survey_kit.statistics.basic_calculations as basic_calculations
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.statistics import Statistics
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.bootstrap import bayes_bootstrap
from survey_kit.utilities.random import RandomData, set_seed, generate_seed
from survey_kit import logger

set_seed(20261220)
n_rows, n_replicates = 3000, 12
df = (
    RandomData(n_rows=n_rows, seed=generate_seed())
    .integer("state", 1, 6)
    .integer("sex", 1, 2)
    .np_distribution("x_ln", "normal")
    .float("u", 0, 1)
    .to_df(compress=False)
    .with_columns(
        income=pl.when(pl.col("u") < 0.3).then(0.0).otherwise((pl.col("x_ln") + 10).exp()),
        n_kids=(pl.col("u") * 4).floor().cast(pl.Int64),
        #   A by-group key with nulls
        region=pl.when(pl.col("state") == 6).then(None).otherwise(pl.col("state") % 3),
    )
    .with_columns(
        #   Nulls, and a state where it's null throughout
        income_nulls=pl.when((pl.col("u") > 0.8) | (pl.col("state") == 3))
        .then(None)
        .otherwise(pl.col("income")),
    )
    .drop("x_ln", "u")
)
df = pl.concat(
    [
        df,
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
replicates = Replicates(weight_stub="weight_", n_replicates=n_replicates, bootstrap=True)

columns = ["income", "income_nulls", "n_kids"]
requests = {
    "simple": Statistics(
        stats=["mean", "sum", "n|not0", "mean|share", "count", "std", "max"],
        columns=columns,
    ),
    "quantiles": Statistics(stats=["median|not0", "q10", "q90|not0"], columns=columns),
    "interpolated": Statistics(
        stats=["median|not0", "q10", "q90|not0"],
        columns=columns,
        quantile_interpolated=True,
    ),
    "gini": Statistics(stats=["gini", "gini|not0"], columns=["income", "income_nulls"]),
    #   Quantiles and gini on the same columns share one sorted pass
    "quantiles_and_gini": Statistics(
        stats=["median|not0", "q10", "gini", "gini|not0"],
        columns=["income", "income_nulls"],
    ),
}
bys = {
    "no_by": None,
    "by": {"state": ["state"], "state_sex": ["state", "sex"]},
    "null_key": {"region": ["region"]},
}


def _replicates(stats, by, data=None):
    sc = StatCalculator(
        df if data is None else data,
        statistics=stats,
        weight="weight_0",
        replicates=replicates,
        by=by,
        display=False,
    )
    return sc.df_replicates.lazy().collect()


def _assert_close(a: pl.DataFrame, b: pl.DataFrame, label: str):
    assert a.columns == b.columns, (label, a.columns, b.columns)
    #   (a float in either: a share of exactly 1 is stored as an integer)
    keys = [c for c in a.columns if not a.schema[c].is_float() and not b.schema[c].is_float()]
    a, b = [x.with_columns(pl.exclude(keys).cast(pl.Float64)).sort(keys, nulls_last=True) for x in (a, b)]
    assert a.select(keys).equals(b.select(keys)), label
    for c in a.columns:
        if c in keys:
            continue
        assert (a[c].is_null() == b[c].is_null()).all(), (label, c, "nulls")
        rel = ((a[c] - b[c]).abs() / a[c].abs().clip(lower_bound=1e-12)).max()
        assert rel is None or rel < 1e-9, (label, c, rel)


original_batched = StatCalculator._try_calculate_replicates_batched
original_long_max = basic_calculations._LONG_MAX_ROWS
for name, stats in requests.items():
    for by_name, by in bys.items():
        label = f"{name}, {by_name}"
        #   The reference: one full calculation per replicate weight
        StatCalculator._try_calculate_replicates_batched = lambda self: None
        reference = _replicates(stats, by)
        StatCalculator._try_calculate_replicates_batched = original_batched

        long = _replicates(stats, by)
        basic_calculations._LONG_MAX_ROWS = 0
        wide = _replicates(stats, by)
        basic_calculations._LONG_MAX_ROWS = original_long_max

        _assert_close(reference, long, f"{label}: long")
        _assert_close(reference, wide, f"{label}: wide")
        logger.info(f"{label}: long and wide batched match the per-replicate loop")

#   Lazy input (calculate_by passes the sorted-stat builders a LazyFrame)
stats, by = requests["quantiles_and_gini"], bys["by"]
StatCalculator._try_calculate_replicates_batched = lambda self: None
reference = _replicates(stats, by, df.lazy())
StatCalculator._try_calculate_replicates_batched = original_batched
basic_calculations._LONG_MAX_ROWS = 0
_assert_close(reference, _replicates(stats, by, df.lazy()), "lazy input: wide")
basic_calculations._LONG_MAX_ROWS = original_long_max
_assert_close(reference, _replicates(stats, by), "lazy reference vs eager")
logger.info("lazy input: matches")

logger.info("replicates_batched_paths tests passed")
