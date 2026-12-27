"""
Save and load keep each table's library: for every class that saves
tables (StatCalculator, MultipleImputation, Moment, Calibration, SRMI,
DataFrameList), on each backend in SURVEY_KIT_TEST_BACKEND (see
_backends.py; all four by default), every table in the loaded object is in
the library it was in when saved.
"""

from __future__ import annotations

import os
import tempfile

import narwhals as nw
import polars as pl

from survey_kit import config
from survey_kit.calibration.calibration import Calibration
from survey_kit.calibration.moment import Moment
from survey_kit.imputation.srmi import SRMI
from survey_kit.serializable import Serializable
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import (
    MultipleImputation,
    mi_ses_from_function,
)
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.dataframe_list import DataFrameList
from survey_kit.utilities.formula_builder import FormulaBuilder
from survey_kit.utilities.random import RandomData

from _backends import backend_of, backends, to_backend


def make(seed: int, loc: float) -> pl.DataFrame:
    df = (
        RandomData(n_rows=500, seed=seed)
        .index("index")
        .integer("g", 1, 4)
        .np_distribution("x0", "normal", loc=loc, scale=2)
        .np_distribution("x1", "normal", loc=loc, scale=2)
        .np_distribution("w", "normal", loc=10, scale=1)
        .to_df(compress=False)
    )
    return df.with_columns(
        [
            (1 + (pl.col("index").hash(seed=seed + i) % 1000) / 1000).alias(f"rep_{i}")
            for i in range(1, 5)
        ]
    ).with_columns(rep_0=pl.col("w"))


df_target = make(1, 10)
df_sample = make(2, 11)
df_missing = df_sample.with_columns(
    x1=pl.when(pl.col("index") % 5 == 0).then(None).otherwise(pl.col("x1"))
)
replicates = Replicates(weight_stub="rep_", n_replicates=4, bootstrap=True)
calc_arguments = dict(
    statistics=Statistics(stats=["mean"], columns=["x0", "x1"]),
    weight="w",
    replicates=replicates,
    by=dict(g=["g"]),
    display=False,
)


def frames(obj, path: str = "", seen: set | None = None) -> dict[str, str]:
    """Every table in obj (by attribute path) and its library."""
    if seen is None:
        seen = set()
    out = {}
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return out
    try:
        nw.from_native(obj)
        return {path: backend_of(obj)}
    except TypeError:
        pass
    if id(obj) in seen:
        return out
    seen.add(id(obj))
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (list, tuple)):
        items = enumerate(obj)
    elif isinstance(obj, DataFrameList):
        items = enumerate(obj._df_list)
    elif isinstance(obj, Serializable):
        items = vars(obj).items()
    else:
        return out
    exclude = set(getattr(obj, "_save_exclude_items", [])) if isinstance(obj, Serializable) else set()
    for key, value in items:
        if key in exclude:
            #   Not saved by design (e.g. NarwhalsType's reference to the data)
            continue
        out |= frames(value, f"{path}.{key}", seen)
    return out


def check(name: str, obj, cls, folder: str, backend: str) -> None:
    before = frames(obj)
    assert before, f"{name}: no tables found"
    path = os.path.join(folder, f"{name}_{backend}")
    obj.save(path)
    loaded = cls.load(path)
    after = frames(loaded)
    wrong = {
        key: (before[key], after.get(key))
        for key in before
        if key in after and after[key] != before[key]
    }
    assert not wrong, f"{backend} {name}: saved -> loaded library {wrong}"
    missing = [key for key in before if key not in after]
    assert not missing, f"{backend} {name}: tables not loaded {missing}"
    print(f"  {name}: {len(before)} tables keep their library")
    return loaded


with tempfile.TemporaryDirectory() as folder:
    for backend in backends(default="all"):
        print(backend)
        #   StatCalculator and MultipleImputation
        sc = StatCalculator(to_backend(df_sample, backend), **calc_arguments)
        assert backend_of(sc.df_estimates) == backend
        check("stat_calculator", sc, StatCalculator, folder, backend)

        mi = mi_ses_from_function(
            delegate=StatCalculator,
            df_implicates=[to_backend(df_sample, backend), to_backend(df_target, backend)],
            arguments=calc_arguments,
            join_on=["Variable", "g"],
            parallel=False,
        )
        assert backend_of(mi.df_estimates) == backend
        check("multiple_imputation", mi, MultipleImputation, folder, backend)

        #   DataFrameList
        dfl = DataFrameList([to_backend(df_sample, backend), to_backend(df_target, backend)])
        check("dataframe_list", dfl, DataFrameList, folder, backend)

        #   Moment and Calibration, before and after running
        f = FormulaBuilder(df=df_target, constant=False)
        f.continuous(columns=["x0", "x1"])
        m = Moment(
            df=to_backend(df_target, backend),
            formula=f.formula,
            weight="w",
            index="index",
            rescale=True,
        )
        check("moment", m, Moment, folder, backend)
        c = Calibration(
            df=to_backend(df_sample, backend), moments=m, weight="w", index="index"
        )
        check("calibration", c, Calibration, folder, backend)
        c.run(print_diagnostics=False)
        assert backend_of(c.df) == backend, f"{backend} calibrated data: got {backend_of(c.df)}"
        check("calibration_run", c, Calibration, folder, backend)

        #   SRMI: the saved model, loaded, hands the implicates back in the
        #       input's library
        path_model = f"{config.path_temp_files}/test_save_load_srmi_{backend}"
        srmi = SRMI.simple_model(
            df=to_backend(df_missing, backend),
            index="index",
            exclude_global=["w"] + [f"rep_{i}" for i in range(5)],
            replication=SRMI.Replication(n_implicates=2, n_iterations=1),
            parallel=SRMI.Parallel(enabled=False),
            storage=SRMI.Storage(path_model=path_model, force_start=True),
        )
        srmi.run()
        srmi_loaded = SRMI.load(path_model)
        for i, dfi in enumerate(srmi_loaded.df_implicates):
            assert backend_of(dfi) == backend, (
                f"{backend} loaded SRMI implicate {i}: got {backend_of(dfi)}"
            )
        print("  srmi: loaded implicates keep their library")

print("Saved objects load back in the library they were saved from, on every backend run.")
