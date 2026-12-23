"""
SRMI on each backend in SURVEY_KIT_TEST_BACKEND (see _backends.py; all
four by default), with fixed seeds, gives the same imputations as polars and
hands them back in the input's library:
- a first run, and a reload of it
- load_to_continue_prior: a second variable imputed on top of the first run
- load_to_continue_prior with path_append: another year's run stacked on
- load_with_continued: the prior run read back with the continued variable,
  with and without filter_cond and fill_null
- columns saved alongside each implicate (save_appended_cols_to_implicate),
  read back with df_implicates_with_appended_cols, df_implicates_by_index
  and after a reload
"""

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit import config
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable

from _backends import backend_of, backends, to_backend

path_scratch = config.path_temp_files
N_IMPLICATES = 2


def make_data(n: int, year: int, seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y1 = 0.5 * x + rng.normal(scale=1.0, size=n)
    y2 = 3.0 * y1 + rng.normal(scale=0.3, size=n)
    return pl.DataFrame(
        {
            "id": np.arange(n),
            "year": year,
            "region": np.array(["north", "south"])[rng.integers(0, 2, n)],
            "x": x,
            "y1": np.where(rng.random(n) < 0.3, np.nan, y1),
            "y2": np.where(rng.random(n) < 0.3, np.nan, y2),
        }
    ).with_columns(pl.col("y1", "y2").fill_nan(None))


def pmm(var: str, model: list[str]) -> Variable:
    return Variable(
        impute_var=var,
        model=model,
        modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(),
    )


df_2023 = make_data(n=1500, year=2023, seed=1)
df_2024 = make_data(n=400, year=2024, seed=2)


def as_polars(df) -> pl.DataFrame:
    return nw.from_native(df).lazy().collect().to_polars()


def implicates(name: str, dfs, backend: str, keys: list[str], out: dict) -> None:
    for i, dfi in enumerate(dfs):
        assert backend_of(dfi) == backend, f"{backend} {name} implicate {i + 1}: got {backend_of(dfi)}"
        out[f"{name}, implicate {i + 1}"] = as_polars(dfi).sort(keys)


def run_backend(backend: str) -> dict:
    out = {}
    path = f"{path_scratch}/py_srmi_backends_{backend}"

    def run_first(df: pl.DataFrame, suffix: str) -> SRMI:
        srmi = SRMI(
            df=to_backend(df, backend),
            variables=[pmm("y1", ["x"])],
            index=["id"],
            replication=SRMI.Replication(n_implicates=N_IMPLICATES, n_iterations=1, seed=11),
            parallel=SRMI.Parallel(enabled=False),
            storage=SRMI.Storage(path_model=f"{path}_{suffix}", force_start=True),
        )
        srmi.run()
        return srmi

    prior = run_first(df_2023, "prior")
    implicates("first run", prior.df_implicates, backend, ["id"], out)
    implicates("first run, reloaded", SRMI.load(f"{path}_prior").df_implicates, backend, ["id"], out)

    #   Continue: y2 on top of the y1 run
    cont = SRMI.load_to_continue_prior(
        path=f"{path}_prior",
        path_model_new=f"{path}_next",
        path_append=None,
        append_condition=None,
        append_to_index=None,
        seed=5,
    )
    cont.AddVariable(pmm("y2", ["x", "y1"]))
    cont.run()
    implicates("continued", cont.df_implicates, backend, ["id"], out)

    #   The prior run read back with the continued run's y2
    combined = SRMI.load_with_continued(
        path=f"{path}_prior",
        srmi_continue=[SRMI.SRMIContinueLoad(path=f"{path}_next.srmi", varlist=["y2"])],
        filter_cond=None,
    )
    implicates("load_with_continued", combined.df_implicates, backend, ["id"], out)
    combined_f = SRMI.load_with_continued(
        path=f"{path}_prior",
        srmi_continue=[
            SRMI.SRMIContinueLoad(path=f"{path}_next.srmi", varlist=["y2"], fill_null=-1.0)
        ],
        filter_cond=pl.col("id") < 100,
    )
    implicates("load_with_continued, filtered", combined_f.df_implicates, backend, ["id"], out)

    #   Another year's run stacked on, then y2
    run_first(df_2024, "2024")
    cont_both = SRMI.load_to_continue_prior(
        path=f"{path}_prior",
        path_model_new=f"{path}_both",
        path_append=[f"{path}_2024"],
        append_condition=pl.col("year").max() == 2024,
        append_to_index="year",
    )
    cont_both.AddVariable(pmm("y2", ["x", "y1"]))
    cont_both.run()
    implicates("continued with 2024 appended", cont_both.df_implicates, backend, ["year", "id"], out)

    #   Columns saved alongside each implicate, from each implicate's own data
    for impi, df_i in zip(prior.implicates, prior.df_implicates):
        df_i = nw.from_native(df_i).with_columns(
            (nw.col("y1") > 0).alias("y1_positive"),
            (nw.col("y1") * 10).alias("stat_y1_x10"),
        ).to_native()
        impi.save_appended_cols_to_implicate(
            df=df_i, columns=["y1_positive", "stat_y1_x10"], name="stat"
        )
    implicates("with appended columns", prior.df_implicates_with_appended_cols, backend, ["id"], out)
    implicates(
        "by index with appended columns",
        [prior.df_implicates_by_index(1, with_appended_cols=True)],
        backend,
        ["id"],
        out,
    )
    implicates(
        "with appended columns, reloaded",
        SRMI.load(f"{path}_prior").df_implicates_with_appended_cols,
        backend,
        ["id"],
        out,
    )
    combined_app = SRMI.load_with_continued(
        path=f"{path}_prior",
        srmi_continue=[SRMI.SRMIContinueLoad(path=f"{path}_next.srmi", varlist=["y2"])],
        filter_cond=None,
    )
    implicates(
        "load_with_continued with appended columns",
        combined_app.df_implicates_with_appended_cols,
        backend,
        ["id"],
        out,
    )
    return out


def assert_same(expected: pl.DataFrame, found: pl.DataFrame, what: str) -> None:
    assert sorted(expected.columns) == sorted(found.columns), (what, expected.columns, found.columns)
    found = found.select(expected.columns)
    assert expected.height == found.height, (what, expected.height, found.height)
    for c, t in expected.schema.items():
        if t.is_float():
            a, b = expected[c].to_numpy(), found[c].cast(pl.Float64).to_numpy()
            ok = np.isclose(a, b, rtol=1e-9, atol=1e-12, equal_nan=True)
            assert ok.all(), (what, c, a[~ok][:3], b[~ok][:3])
        else:
            assert expected[c].cast(pl.String).equals(found[c].cast(pl.String)), (what, c)


baseline = None
for backend in backends(default="all"):
    print(backend)
    found = run_backend(backend)
    #   The imputations filled everything they should have
    for what, d in found.items():
        assert d["y1"].null_count() == 0, f"{backend} {what}: y1 has nulls"
        if what.startswith(("continued", "load_with_continued")) and "filtered" not in what:
            assert d["y2"].null_count() == 0, f"{backend} {what}: y2 has nulls"
    if baseline is None:
        baseline = (backend, found)
    else:
        name, expected = baseline
        assert expected.keys() == found.keys()
        for what in expected:
            assert_same(expected[what], found[what], f"{backend} vs {name}, {what}")
    print(f"  {len(found)} implicate tables" + ("" if baseline[0] == backend else f", all match {baseline[0]}"))

print("SRMI runs, continued runs and appended columns match on every backend run.")
