import polars as pl
from survey_kit.utilities.random import RandomData
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.statistics import Statistics
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.bootstrap import bayes_bootstrap
from survey_kit.utilities.random import set_seed, generate_seed

n_rows = 1_000
n_replicates = 10


def gen_random_table(n_rows: int, n_replicates: int, seed: int):
    set_seed(seed)

    df = (
        RandomData(n_rows=n_rows, seed=generate_seed())
        .index("index")
        .integer("v_1", 0, 10)
        .boolean("v_bool")
        .float("v_f_continuous", -1, 1)
        .float("v_f_scale", -1, 1)
        .float("v_f_center", -1, 1)
        .float("v_extra", -1, 1)
        .integer("year", 2016, 2021)
        .integer("month", 1, 12)
        .integer("income", 0, 100_000)
    ).to_df()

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
    ).lazy()

    df = df.with_columns(
        pl.when(pl.col("year").ne(2016)).then(pl.col("income")).otherwise(pl.lit(0))
    )

    df = df.with_columns(pl.lit("a").alias("v_string"))
    return df


df = gen_random_table(n_rows, n_replicates, seed=1230)
df_compare = gen_random_table(n_rows, n_replicates, seed=9324)
# print(df.schema)
# print(df.describe())

replicates = Replicates(
    weight_stub="weight_", n_replicates=n_replicates, bootstrap=True
)


#   The same estimates whatever library the data come in: polars and pandas
#       by default, or the backends SURVEY_KIT_TEST_BACKEND names (see
#       _backends.py), each checked against polars.
import narwhals as nw  # noqa: E402

from _backends import assert_backend, backends, to_backend  # noqa: E402


def as_polars(df) -> pl.DataFrame:
    return nw.from_native(df).lazy().collect().to_polars()


def assert_same(expected, found, what: str) -> None:
    expected, found = as_polars(expected), as_polars(found)
    assert expected.columns == found.columns, (what, expected.columns, found.columns)
    numeric = [c for c, t in expected.schema.items() if t.is_numeric()]
    other = [c for c in expected.columns if c not in numeric]
    assert expected.select(other).equals(found.select(other)), what
    for c in numeric:
        diff = (expected[c].cast(pl.Float64) - found[c].cast(pl.Float64)).abs().max()
        assert diff is None or diff < 1e-9, (what, c, diff)


statistics = Statistics(stats=["mean", "median|not0"], columns=["v_1", "income"])
statistics_compare = Statistics(stats=["mean"], columns=["v_1", "income"])
by = dict(year=["year"])
baseline = None
for backend in backends(default="polars,pandas"):
    print(backend)
    sc = StatCalculator(
        to_backend(df, backend),
        statistics=statistics,
        weight="weight_0",
        replicates=replicates,
        by=by,
    )
    sc_1 = StatCalculator(
        to_backend(df, backend),
        statistics=statistics_compare,
        weight="weight_0",
        replicates=replicates,
        by=by,
    )
    sc_2 = StatCalculator(
        to_backend(df_compare, backend),
        statistics=statistics_compare,
        weight="weight_0",
        replicates=replicates,
        by=by,
    )
    d_compare = sc_1.compare(sc_2)
    d_compare["difference"].print()

    #   By group without replicates (pyarrow and DuckDB can't take a
    #       weighted mean in their own group_by, so this runs in polars)
    sc_no_reps = StatCalculator(
        to_backend(df, backend),
        statistics=statistics,
        weight="weight_0",
        by=by,
        display=False,
    )

    #   Results come back in the input's library
    for what, result in [
        ("estimates", sc.df_estimates),
        ("SEs", sc.df_ses),
        ("replicates", sc.df_replicates),
        ("estimates without replicates", sc_no_reps.df_estimates),
        ("difference", d_compare["difference"].df_estimates),
        ("difference SEs", d_compare["difference"].df_ses),
    ]:
        assert_backend(result, backend, f"{backend} {what}")
    assert_same(sc.df_estimates, sc_no_reps.df_estimates, f"{backend} estimates without replicates")

    if baseline is None:
        baseline = (backend, sc, d_compare)
    else:
        name, sc_base, compare_base = baseline
        assert_same(sc_base.df_estimates, sc.df_estimates, f"{backend} vs {name} estimates")
        assert_same(sc_base.df_ses, sc.df_ses, f"{backend} vs {name} SEs")
        assert_same(
            compare_base["difference"].df_estimates,
            d_compare["difference"].df_estimates,
            f"{backend} vs {name} differences",
        )

#   A string column alongside numeric ones (its stats are skipped)
StatCalculator(
    df,
    statistics=Statistics(stats=["mean", "median|not0"], columns=["v_1", "income", "v_string"]),
    weight="weight_0",
    replicates=replicates,
    by=by,
)

print("StatCalculator gives the same estimates on every backend run.")
