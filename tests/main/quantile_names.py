"""
Quantiles with a decimal, all the way through: "q97.5" is column q97_5.

A dot in a column name fails on DuckDB 1.x (it reads "q97.5" as column 5 of
table q97), so the results never have one. On every backend in
SURVEY_KIT_TEST_BACKEND (all four by default), checks that:
    - "q97.5", "q97_5" and "p97.5" are the same quantile ("q97_5" used to
      give an empty column), and equal numpy's
    - impute (SRMI) -> estimates and SEs across implicates -> t, p, CIs and
      tables -> compare() -> save and load -> plots all work with them, and
      give polars' numbers
    - TwoSampleRegression's bins and quantiles can have decimals, and a model
      saved with the old names still loads
"""

import tempfile
from pathlib import Path

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit import plot
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import MultipleImputation, mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.dataframe import winsorize_by_percentiles

from _backends import assert_backend, backends, to_backend

n = 1_200
rng = np.random.default_rng(975)
x = rng.normal(size=n)
data = pl.DataFrame(
    {
        "index": np.arange(n),
        "g": rng.integers(0, 2, n),
        "x": x,
        "y": 10 + 2 * x + rng.normal(size=n),
    }
    | {f"w_{i}": rng.uniform(0.5, 2, n) for i in range(5)}
)
data_missing = data.with_columns(
    y=pl.when(pl.Series(rng.uniform(size=n) < 0.25)).then(None).otherwise("y")
)
replicates = Replicates(weight_stub="w_", n_replicates=4, bootstrap=True)
quantiles = ["q0.1", "q2.5", "q50", "q97.5"]
names = ["q0_1", "q2_5", "q50", "q97_5"]


def as_polars(df) -> pl.DataFrame:
    df = nw.from_native(df).lazy().collect().to_polars()
    keys = [c for c in ["Variable", "g", "index"] if c in df.columns]
    return df.sort(keys)


def no_dots(df, what: str):
    columns = as_polars(df).columns
    assert not [c for c in columns if "." in c], (what, columns)


def same(expected: pl.DataFrame, found: pl.DataFrame, what: str):
    assert expected.columns == found.columns, (what, expected.columns, found.columns)
    for c in expected.columns:
        a, b = expected[c], found[c]
        if a.dtype.is_numeric():
            a, b = a.cast(pl.Float64).to_numpy(), b.cast(pl.Float64).to_numpy()
            np.testing.assert_allclose(a, b, rtol=1e-8, atol=1e-8, equal_nan=True, err_msg=f"{what} {c}")
        else:
            assert a.to_list() == b.to_list(), (what, c)


def two_sample(df, path: str, **settings) -> pl.DataFrame:
    variable = Variable(
        impute_var="y",
        model=["x"],
        modeltype=Variable.ModelType.TwoSampleRegression,
        parameters=Parameters.TwoSampleRegression(
            bins=3, continuous_qtiles_y_cuts=[0.025, 0.25, 0.5, 0.75, 0.975], **settings
        ),
    )
    srmi = SRMI(
        df=df,
        variables=[variable],
        index=["index"],
        replication=SRMI.Replication(n_implicates=1, n_iterations=1, seed=1),
        parallel=False,
        storage=SRMI.Storage(path_model=f"{path}/two_sample", force_start=True),
    )
    srmi.run()
    return as_polars(srmi.df_implicates[0])


def pipeline(backend: str, path: str) -> dict[str, pl.DataFrame]:
    out = {}
    df = to_backend(data, backend)

    #   The spellings, and the values
    stats = ["q97.5", "q97_5", "p97.5", "q97.5|not0"]
    for stat in stats:
        sc = StatCalculator(
            df, statistics=Statistics(stats=[stat], columns=["y"]), round_output=False, display=False
        )
        assert_backend(sc.df_estimates, backend, stat)
        found = as_polars(sc.df_estimates)
        name = {"p97.5": "p97_5", "q97.5|not0": "q97_5 (not 0)"}.get(stat, "q97_5")
        assert found.columns == ["Variable", name], found.columns
        truth = np.quantile(data["y"], 0.975, method="inverted_cdf")
        assert abs(found[name].item() - truth) < 0.02, (stat, found, truth)
        out[f"spelling {stat}"] = found

    #   Impute -> MI statistics
    srmi = SRMI(
        df=to_backend(data_missing, backend),
        variables=[
            Variable(
                impute_var="y",
                model=["x"],
                modeltype=Variable.ModelType.Regression,
                parameters=Parameters.Regression(),
            )
        ],
        index=["index"],
        replication=SRMI.Replication(n_implicates=3, n_iterations=2, seed=5),
        parallel=False,
        storage=SRMI.Storage(path_model=f"{path}/srmi", force_start=True),
    )
    srmi.run()
    arguments = dict(
        statistics=Statistics(stats=quantiles, columns=["y", "x"]),
        replicates=replicates,
        weight="w_0",
        by=dict(g=["g"]),
        round_output=False,
        display=False,
    )
    mi = mi_ses_from_function(
        delegate=StatCalculator,
        df_implicates=srmi.df_implicates,
        arguments=arguments,
        join_on=["Variable", "g"],
        parallel=False,
    )
    single = StatCalculator(df, **arguments)

    for label, item in [("mi", mi), ("single", single)]:
        columns = ["Variable", "g"] + names
        assert as_polars(item.df_estimates).columns == columns
        for table in ["df_estimates", "df_ses"]:
            assert_backend(getattr(item, table), backend, f"{label} {table}")
            out[f"{label} {table}"] = as_polars(getattr(item, table))
        table = item.table_of_estimates(
            estimates_to_show=["estimate", "se", "t", "p", "ci"], round_output=False
        )
        no_dots(table, f"{label} table_of_estimates")

        compared = item.compare(item)
        for name, comparison in compared.items():
            no_dots(comparison.df_estimates, f"{label} {name}")
            zero = as_polars(comparison.df_estimates).select(names)
            assert zero.null_count().sum_horizontal().item() == 0, (label, name)
            out[f"{label} {name}"] = as_polars(comparison.df_estimates)

        item.save(f"{path}/{label}")
        loaded = type(item).load(f"{path}/{label}")
        same(out[f"{label} df_estimates"], as_polars(loaded.df_estimates), f"{label} loaded")

        #   Plots put them at the right percentile
        figure = plot.quantiles(item, ci_level=0.95, round_output=False)
        assert len(figure.data) == 4
        for trace in figure.data:
            np.testing.assert_allclose(trace.x, [0.1, 2.5, 50, 97.5])
            assert list(trace.y) == sorted(trace.y)
        figure = plot.line(item, x_columns=["q2_5", "q97_5"])
        np.testing.assert_allclose(figure.data[0].x, [2.5, 97.5])
    out["mi t"], out["mi p"] = as_polars(mi.df_t), as_polars(mi.df_p)

    #   Winsorizing at decimal percentiles
    clipped = as_polars(winsorize_by_percentiles(df, percentiles=(2.5, 97.5), columns="y"))["y"]
    assert clipped.max() < data["y"].max() and clipped.min() > data["y"].min()
    out["winsorized"] = clipped.to_frame()

    #   TwoSampleRegression: saved, loaded, and loaded with the old names
    df = to_backend(data_missing, backend)
    saved = f"{path}/model"
    imputed = two_sample(df, path, path_save=saved)
    assert imputed["y"].null_count() == 0
    file = next(Path(saved).rglob("distribution.csv"))
    distribution = pl.read_csv(file)
    assert {"q2_5", "q25", "q97_5"} <= set(distribution.columns), distribution.columns
    loaded = two_sample(df, path, load_from_save=True, path_load=saved)
    distribution.rename({"q2_5": "q2.5", "q97_5": "q97.5"}).write_csv(file)
    old = two_sample(df, path, load_from_save=True, path_load=saved)
    same(loaded, old, "model saved with the old names")
    assert old["y"].null_count() == 0
    return out


expected = None
for backend in backends(default="all"):
    with tempfile.TemporaryDirectory() as path:
        found = pipeline(backend, path)
    if expected is None:
        expected = found
    else:
        assert expected.keys() == found.keys(), backend
        for what in expected:
            same(expected[what], found[what], f"{backend} {what}")
    print(f"{backend}: {len(found)} results")

print("PASSED")
