"""
tabulate() on each backend in SURVEY_KIT_TEST_BACKEND (see _backends.py;
all four by default): results in the input's library and equal to polars',
- tabulate itself: one- and two-way, weighted and unweighted, counts and
  sums, by groups, include_missing=False, missing_label
- with replicate SEs, through StatCalculator.from_function
- with MI SEs, through mi_ses_from_function over implicates that don't all
  have the same cells (estimates, SEs, df, t, p, CIs and the table)
"""

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.tabulate import tabulate

from _backends import backend_of, backends, to_backend

rng = np.random.default_rng(20261223)
n = 600
n_reps = 8
reps = Replicates(weight_stub="w", n_replicates=n_reps)

df_base = pl.DataFrame(
    {
        "id": range(n),
        "sex": rng.choice(["m", "f"], n).tolist(),
        "age_group": rng.integers(1, 4, n),
        "inc": rng.lognormal(10, 1, n),
    }
).with_columns([pl.Series(f"w{r}", rng.uniform(0.5, 2.0, n)) for r in range(n_reps + 1)])
sex = df_base["sex"].to_numpy()
df_implicates = []
for i in range(3):
    cat = rng.choice(["a", "b", "c"], n).astype(object)
    if i == 1:
        cat[:30] = None
    if i == 2:
        cat[(sex == "m") & (cat == "c")] = "a"
    df_implicates.append(
        pl.DataFrame({"id": range(n), "cat": pl.Series(cat.tolist(), dtype=pl.String)})
    )
df_one = df_implicates[1].join(df_base, on="id")

tab_cases = {
    "one-way": dict(columns="cat"),
    "weighted, by sex": dict(columns="cat", by="sex", weight="w0"),
    "two-way, weighted sum": dict(columns=["sex", "cat"], weight="w0", sum="inc"),
    "numeric by, unweighted sum": dict(columns="cat", by="age_group", sum="inc"),
    "no missing cells": dict(columns="cat", by="sex", include_missing=False),
    "missing label": dict(columns="cat", by="sex", missing_label="(missing)"),
}


def as_polars(df) -> pl.DataFrame:
    return nw.from_native(df).lazy().collect().to_polars()


def assert_same(expected, found, what: str) -> None:
    expected, found = as_polars(expected), as_polars(found)
    assert expected.columns == found.columns, (what, expected.columns, found.columns)
    assert expected.height == found.height, (what, expected.height, found.height)
    keys = [c for c, t in expected.schema.items() if not t.is_numeric()]
    #   A numeric by can come back float on pandas (no missing integers)
    keys += [c for c in ("age_group",) if c in expected.columns]
    expected = expected.sort(keys, nulls_last=True)
    found = found.sort(keys, nulls_last=True)
    for c in expected.columns:
        if c in keys:
            assert expected[c].cast(pl.String).str.replace(r"\.0$", "").equals(
                found[c].cast(pl.String).str.replace(r"\.0$", "")
            ), (what, c)
        else:
            a = expected[c].cast(pl.Float64).to_numpy()
            b = found[c].cast(pl.Float64).to_numpy()
            ok = np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
            assert ok.all(), (what, c, a[~ok][:3], b[~ok][:3])


def results(backend: str) -> dict:
    out = {}
    data = to_backend(df_one, backend)
    for name, args in tab_cases.items():
        out[f"tabulate {name}"] = tabulate(data, **args)

    #   Replicate SEs
    for name, args in [("by sex", dict(columns="cat", by="sex")), ("two-way", dict(columns=["sex", "cat"]))]:
        keys = ([args["by"]] if "by" in args else []) + (
            args["columns"] if isinstance(args["columns"], list) else [args["columns"]]
        )
        sc = StatCalculator.from_function(
            tabulate,
            estimate_ids=keys,
            df=data,
            arguments=args,
            weight="w0",
            replicates=reps,
            display=False,
            round_output=False,
        )
        out[f"replicates {name}: estimates"] = sc.df_estimates
        out[f"replicates {name}: SEs"] = sc.df_ses
        out[f"replicates {name}: replicates"] = sc.df_replicates

    #   MI over implicates that don't all have the same cells
    join_on = ["sex", "cat"]
    mi = mi_ses_from_function(
        delegate=StatCalculator.from_function,
        df_implicates=[to_backend(dfi, backend) for dfi in df_implicates],
        df_noimputes=to_backend(df_base, backend),
        index=["id"],
        join_on=join_on,
        arguments={
            "delegate": tabulate,
            "estimate_ids": join_on,
            "arguments": {"columns": "cat", "by": "sex"},
            "weight": "w0",
            "replicates": reps,
            "display": False,
            "round_output": False,
        },
        round_output=False,
    )
    for attr in ["df_estimates", "df_ses", "df_df", "df_t", "df_p", "df_rate_of_missing_information"]:
        out[f"MI: {attr}"] = getattr(mi, attr)
    out["MI: ci"] = mi._df_ci()
    return out


baseline = None
for backend in backends(default="all"):
    print(backend)
    found = results(backend)
    for what, value in found.items():
        assert backend_of(value) == backend, f"{backend} {what}: got {backend_of(value)}"
    #   Shares within each sex sum to 1 in the MI estimates
    est = as_polars(found["MI: df_estimates"])
    for s, total in est.group_by("sex").agg(pl.col("share").sum()).iter_rows():
        assert abs(total - 1) < 1e-9, (backend, s, total)
    if baseline is None:
        baseline = (backend, found)
    else:
        name, expected = baseline
        for what in expected:
            assert_same(expected[what], found[what], f"{backend} vs {name}, {what}")
    print(f"  {len(found)} tables" + ("" if baseline[0] == backend else f", all match {baseline[0]}"))

print("tabulate, with replicate and MI SEs, matches on every backend run.")
