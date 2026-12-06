#   Public expression arguments accept a polars OR a narwhals expression:
#       - on polars data, pl.Expr and nw.Expr give the same result
#       - on non-polars data (pyarrow here), a pl.Expr raises TypeError
#           instead of converting the data to polars
#
#   The SRMI section loads srmi.py's saved output (like mi.py) - run
#   srmi.py first, and not concurrently.
import narwhals as nw
import polars as pl

from survey_kit import config
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.plot import core as plot
from survey_kit.statistics.bootstrap import bayes_bootstrap
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.random import RandomData, generate_seed, set_seed


def collect(df) -> pl.DataFrame:
    return nw.from_native(df).lazy().collect().to_polars()


def assert_raises_type_error(fn, label: str):
    try:
        fn()
    except TypeError as e:
        print(f"{label}: raised as expected - {e}")
        return
    raise AssertionError(f"{label}: expected a TypeError")


set_seed(4721)
n_rows = 500
n_replicates = 5
df = pl.concat(
    [
        RandomData(n_rows=n_rows, seed=generate_seed())
        .index("index")
        .integer("year", 2016, 2021)
        .float("x", -1, 1)
        .integer("income", 0, 100_000)
        .to_df(),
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


#   Variable.PrePost.PolarsExpression - the imputation pre/post hooks
pre = Variable.PrePost.PolarsExpression(pl.col("x").abs().alias("x_abs"))
assert collect(pre.call(df))["x_abs"].min() >= 0
assert collect(pre.call(df.lazy()))["x_abs"].min() >= 0
assert_raises_type_error(
    lambda: pre.call(df.to_arrow()), "PrePost.PolarsExpression on pyarrow"
)
#   ... and a plain pl.Expr passed as a hook is wrapped the same way
parsed = Variable._parse_pre_post_function_inputs(pl.col("x").alias("x2"))
assert isinstance(parsed[0], Variable.PrePost.PolarsExpression)


#   StatCalculator filter/select/with_columns/sort/drop
sc = StatCalculator(
    df,
    statistics=Statistics(stats=["mean"], columns=["x", "income"]),
    weight="weight_0",
    replicates=Replicates(
        weight_stub="weight_", n_replicates=n_replicates, bootstrap=True
    ),
    by=dict(year=["year"]),
)

pairs = [
    ("filter", pl.col("year") > 2018, nw.col("year") > 2018),
    ("select", pl.col("mean"), nw.col("mean")),
    ("with_columns", (pl.col("mean") * 2).alias("mean2"), (nw.col("mean") * 2).alias("mean2")),
    ("sort", pl.col("mean"), nw.col("mean")),
    ("drop", pl.col("mean"), nw.col("mean")),
]
for method, e_pl, e_nw in pairs:
    out_pl = collect(getattr(sc, method)(e_pl).df_estimates)
    out_nw = collect(getattr(sc, method)(e_nw).df_estimates)
    assert out_pl.equals(out_nw), f"StatCalculator.{method}: pl and nw differ"
    print(f"StatCalculator.{method}: pl == nw, shape {out_pl.shape}")
assert collect(sc.filter(pl.col("year") > 2018).df_estimates)["year"].min() > 2018

#   A pl.Expr on non-polars results raises
sc_arrow = sc.copy()
sc_arrow.replicate_stats.df_estimates = collect(sc.df_estimates).to_arrow()
assert_raises_type_error(
    lambda: sc_arrow.filter(pl.col("year") > 2018), "StatCalculator.filter on pyarrow"
)
#   ... while a nw.Expr still works
assert collect(sc_arrow.filter(nw.col("year") > 2018).df_estimates).height > 0


#   plot filter_expr
def plotted_years(fig) -> set:
    return {x for trace in fig.data for x in (trace.x or [])}


fig_pl = plot.line(sc, x_columns=["mean"], filter_expr=pl.col("year") > 2018)
fig_nw = plot.line(sc, x_columns=["mean"], filter_expr=nw.col("year") > 2018)
assert len(fig_pl.data) == len(fig_nw.data)
assert [list(t.y) for t in fig_pl.data] == [list(t.y) for t in fig_nw.data]
print(f"plot.line filter_expr: pl == nw, {len(fig_pl.data)} traces")


#   SRMI loaders - need srmi.py's saved output
path_model = f"{config.path_temp_files}/py_srmi_test"
srmi_base = SRMI.load(path_model)
index = srmi_base.index[0]
n_base = collect(srmi_base.df_containers[1].df).height
n_keep = collect(srmi_base.df_containers[1].df).filter(pl.col(index) < 100).height
assert 0 < n_keep < n_base

#   load_with_continued(filter_cond=): continued values only where the
#   filter kept rows, null elsewhere
results = {}
for kind, cond in [("pl", pl.col(index) < 100), ("nw", nw.col(index) < 100)]:
    srmi = SRMI.load_with_continued(
        path=path_model,
        srmi_continue=[SRMI.SRMIContinueLoad(path=path_model, varlist=["var_reg1"])],
        filter_cond=cond,
    )
    results[kind] = collect(srmi.implicates[0].df).sort(index)
assert results["pl"].equals(results["nw"])
assert results["pl"]["var_reg1"].is_not_null().sum() == n_keep
print(f"SRMI.load_with_continued filter_cond: pl == nw, {n_keep} rows continued")

#   load_to_continue_prior(append_condition=): a true condition appends
#   the other run's rows, a false one doesn't
for kind, e_true, e_false in [
    ("pl", pl.col(index).max() >= 0, pl.col(index).max() < 0),
    ("nw", nw.col(index).max() >= 0, nw.col(index).max() < 0),
]:
    for cond, n_expected in [(e_true, 2 * n_base), (e_false, n_base)]:
        srmi = SRMI.load_to_continue_prior(
            path=path_model,
            path_model_new=f"{config.path_temp_files}/py_srmi_test_expressions",
            path_append=[path_model],
            append_condition=cond,
            append_to_index=None,
        )
        n = collect(srmi.df_containers[1].df).height
        assert n == n_expected, f"{kind}: {n} rows, expected {n_expected}"
    print(f"SRMI.load_to_continue_prior append_condition ({kind}): ok")

print("ALL OK")
