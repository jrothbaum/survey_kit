"""
StatCalculator results used downstream, on each backend: comparisons,
combining implicates (mi_ses_from_function) and save/load. Every backend
in SURVEY_KIT_TEST_BACKEND (see _backends.py; all four by default) must
give polars' numbers, in its own library.
"""

import os
import shutil
import tempfile

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import (
    MultipleImputation,
    mi_ses_from_function,
)
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics

from _backends import assert_backend, backend_of, backends, to_backend

n_rows = 600
n_replicates = 6
n_implicates = 3
rng = np.random.default_rng(4410)

df_base = pl.DataFrame(
    {
        "index": np.arange(n_rows),
        "g": rng.integers(0, 3, n_rows),
        "x": rng.normal(size=n_rows),
    }
    | {f"weight_{i}": rng.uniform(0.5, 2, n_rows) for i in range(n_replicates + 1)}
)
#   Implicates: y differs across them, as an imputed variable would
df_implicates = [
    df_base.with_columns(
        y=pl.col("x") * 2 + pl.Series(rng.normal(size=n_rows))
    )
    for _ in range(n_implicates)
]
df_other = df_base.with_columns(
    y=pl.col("x") + pl.Series(rng.normal(size=n_rows)), x=pl.col("x") + 0.5
)

statistics = Statistics(stats=["mean", "median"], columns=["x", "y"])
replicates = Replicates(weight_stub="weight_", n_replicates=n_replicates, bootstrap=True)
arguments = dict(
    statistics=statistics,
    replicates=replicates,
    weight="weight_0",
    by=dict(g=["g"]),
    display=False,
)


def as_polars(df) -> pl.DataFrame:
    return nw.from_native(df).lazy().collect().to_polars()


def assert_same(expected, found, what: str) -> None:
    expected, found = as_polars(expected), as_polars(found)
    #   Row order isn't kept by every backend (DuckDB), so sort on the keys
    keys = [c for c, t in expected.schema.items() if not t.is_float()]
    if keys and set(keys) <= set(found.columns):
        expected, found = expected.sort(keys, nulls_last=True), found.sort(keys, nulls_last=True)
    assert expected.columns == found.columns, (what, expected.columns, found.columns)
    numeric = [c for c, t in expected.schema.items() if t.is_numeric()]
    other = [c for c in expected.columns if c not in numeric]
    assert expected.select(other).equals(found.select(other)), what
    for c in numeric:
        diff = (expected[c].cast(pl.Float64) - found[c].cast(pl.Float64)).abs().max()
        assert diff is None or diff < 1e-9, (what, c, diff)


def tables(stats) -> dict:
    return {
        "estimates": stats.df_estimates,
        "SEs": stats.df_ses,
    }


def results(backend: str, folder: str) -> dict:
    sc = StatCalculator(to_backend(df_implicates[0], backend), **arguments)
    sc_other = StatCalculator(to_backend(df_other, backend), **arguments)
    d_compare = sc.compare(sc_other)

    mi = mi_ses_from_function(
        delegate=StatCalculator,
        df_implicates=[to_backend(dfi, backend) for dfi in df_implicates],
        arguments=arguments,
        join_on=["Variable", "g"],
        parallel=False,
    )
    mi_other = mi_ses_from_function(
        delegate=StatCalculator,
        df_implicates=[to_backend(df_other, backend) for _ in range(n_implicates)],
        arguments=arguments,
        join_on=["Variable", "g"],
        parallel=False,
    )
    d_mi_compare = mi.compare(mi_other)

    #   Save and load, then compare the loaded objects
    path_sc = os.path.join(folder, f"sc_{backend}")
    path_mi = os.path.join(folder, f"mi_{backend}")
    sc.save(path_sc)
    mi.save(path_mi)
    sc_loaded = StatCalculator.load(path_sc)
    mi_loaded = MultipleImputation.load(path_mi)
    d_loaded_compare = sc_loaded.compare(sc_other)
    d_mi_loaded_compare = mi_loaded.compare(mi_other)

    out = {}
    for name, stats in [
        ("calculator", sc),
        ("difference", d_compare["difference"]),
        ("ratio", d_compare["ratio"]),
        ("MI", mi),
        ("MI difference", d_mi_compare["difference"]),
        ("loaded calculator", sc_loaded),
        ("loaded difference", d_loaded_compare["difference"]),
        ("loaded MI", mi_loaded),
        ("loaded MI difference", d_mi_loaded_compare["difference"]),
    ]:
        for table, df in tables(stats).items():
            out[f"{name} {table}"] = df
    return out


baseline = None
with tempfile.TemporaryDirectory() as folder:
    for backend in backends(default="all"):
        print(backend)
        found = results(backend, folder)
        #   Results in the input's library, and saved results load back in
        #       the library they were saved from
        for what, df in found.items():
            assert backend_of(df) == backend, f"{backend} {what}: got {backend_of(df)}"
            saved = what.removeprefix("loaded ")
            if what.startswith("loaded") and saved in found:
                assert backend_of(df) == backend_of(found[saved]), (
                    f"{backend} {what}: saved {backend_of(found[saved])}, loaded {backend_of(df)}"
                )
        assert backend_of(found["loaded calculator estimates"]) == backend
        assert_same(found["calculator estimates"], found["loaded calculator estimates"], f"{backend} loaded")
        assert_same(found["MI estimates"], found["loaded MI estimates"], f"{backend} loaded MI")
        assert_same(found["difference estimates"], found["loaded difference estimates"], f"{backend} loaded difference")

        if baseline is None:
            baseline = (backend, found)
        else:
            name, expected = baseline
            for what in expected:
                assert_same(expected[what], found[what], f"{backend} vs {name} {what}")

print("Comparisons, combined implicates and save/load agree on every backend run.")
