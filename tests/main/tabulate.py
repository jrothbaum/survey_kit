"""
statistics.tabulate.tabulate() - n-way (weighted) long-form tabulation.
Every expected value below is hand-computed from the 6-row frame.
"""

import math

import polars as pl

from survey_kit.statistics.tabulate import tabulate
from survey_kit import logger

df = pl.DataFrame(
    {
        "g": ["a", "a", "a", "b", "b", None],
        "x": ["u", "v", "u", "u", None, "v"],
        "w": pl.Series([1, 2, 3, 4, 5, 6], dtype=pl.Int32),
        "inc": [10.0, 20.0, None, 40.0, 50.0, 60.0],
    }
)


def _rows(df_out, value_col):
    return {
        tuple(r[:-3]): (r[-3], r[-2], r[-1])
        for r in df_out.select(
            [c for c in df_out.columns if c not in ("n", value_col, "share")]
            + ["n", value_col, "share"]
        ).iter_rows()
    }


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-12)


#   1) One-way, unweighted: null is its own cell, shares over the grand total
logger.info("=== one-way, unweighted ===")
t = tabulate(df, "x")
assert t.columns == ["x", "n", "count", "share"], t.columns
r = _rows(t, "count")
assert r[("u",)][:2] == (3, 3) and _close(r[("u",)][2], 3 / 6)
assert r[("v",)][:2] == (2, 2) and _close(r[("v",)][2], 2 / 6)
assert r[(None,)][:2] == (1, 1) and _close(r[(None,)][2], 1 / 6)
assert t["x"].to_list() == ["u", "v", None], "sorted, nulls last"

#   2) Weighted, shares within by (by listed first, not repeated in columns)
logger.info("=== weighted, by ===")
t = tabulate(df, "x", weight="w", by="g")
assert t.columns == ["g", "x", "n", "count (weighted)", "share"], t.columns
r = _rows(t, "count (weighted)")
assert r[("a", "u")][:2] == (2, 4) and _close(r[("a", "u")][2], 4 / 6)
assert r[("a", "v")][:2] == (1, 2) and _close(r[("a", "v")][2], 2 / 6)
assert r[("b", "u")][:2] == (1, 4) and _close(r[("b", "u")][2], 4 / 9)
assert r[("b", None)][:2] == (1, 5) and _close(r[("b", None)][2], 5 / 9)
assert r[(None, "v")][:2] == (1, 6) and _close(r[(None, "v")][2], 1.0)
#   Int32 weight is summed as Int64 (safe_sum_cast)
assert t["count (weighted)"].dtype == pl.Int64
for gi, sharei in t.group_by("g").agg(pl.col("share").sum()).iter_rows():
    assert _close(sharei, 1.0), (gi, sharei)

#   3) Two-way weighted sum: null inc contributes 0 but still counts in n
logger.info("=== two-way, weighted sum ===")
t = tabulate(df, ["g", "x"], weight="w", sum="inc")
assert t.columns == ["g", "x", "n", "sum (inc, weighted)", "share"], t.columns
r = _rows(t, "sum (inc, weighted)")
total = 10 * 1 + 20 * 2 + 40 * 4 + 50 * 5 + 60 * 6
assert r[("a", "u")][:2] == (2, 10.0) and _close(r[("a", "u")][2], 10 / total)
assert r[("b", None)][:2] == (1, 250.0) and _close(r[("b", None)][2], 250 / total)
assert _close(t["share"].sum(), 1.0)

#   4) Unweighted sum naming
t = tabulate(df, "g", sum="inc")
assert t.columns == ["g", "n", "sum (inc)", "share"], t.columns
r = _rows(t, "sum (inc)")
assert r[("a",)][:2] == (3, 30.0)

#   5) include_missing=False drops null cells from the cells AND denominators
logger.info("=== include_missing=False ===")
t = tabulate(df, "x", by="g", include_missing=False)
r = _rows(t, "count")
assert set(r) == {("a", "u"), ("a", "v"), ("b", "u")}, set(r)
assert _close(r[("b", "u")][2], 1.0)

#   6) Backend round trip: pandas in -> pandas out, same numbers
logger.info("=== pandas backend ===")
t_pd = tabulate(df.to_pandas(), "x", weight="w", by="g")
assert type(t_pd).__name__ == "DataFrame" and type(t_pd).__module__.startswith(
    "pandas"
), type(t_pd)
t_pl = pl.from_pandas(t_pd)
assert t_pl["count (weighted)"].to_list() == [4, 2, 4, 5, 6]

#   7) Lazy polars in -> eager polars out
t = tabulate(df.lazy(), "x")
assert isinstance(t, pl.DataFrame)

#   8) Errors: missing column, and a grouping column clashing with an output name
for kwargs, fragment in [
    (dict(columns="nope"), "not in df"),
    (dict(columns="x", weight="nope"), "not in df"),
    (dict(columns=[]), "at least one"),
]:
    try:
        tabulate(df, **kwargs)
    except ValueError as e:
        assert fragment in str(e), str(e)
    else:
        raise AssertionError(f"expected ValueError for {kwargs}")

try:
    tabulate(df.rename({"g": "share"}), "share")
except ValueError as e:
    assert "collide" in str(e)
else:
    raise AssertionError("expected ValueError for output-name clash")

#   missing_label: every key cast to String, nulls labeled, still sorted last;
#       values identical to the unlabeled table
logger.info("=== missing_label ===")
df_int = df.with_columns(gi=pl.Series([1, 1, 1, 2, 2, None], dtype=pl.Int64))
t_plain = tabulate(df_int, "x", weight="w", by="gi")
t_lab = tabulate(df_int, "x", weight="w", by="gi", missing_label="(missing)")
assert t_lab.schema["gi"] == pl.String and t_lab.schema["x"] == pl.String
assert t_lab["gi"].null_count() == 0 and t_lab["x"].null_count() == 0
assert t_lab["gi"].to_list() == [
    "(missing)" if v is None else str(v) for v in t_plain["gi"].to_list()
]
assert t_lab["x"].to_list() == [
    "(missing)" if v is None else v for v in t_plain["x"].to_list()
]
for col in ["n", "count (weighted)", "share"]:
    assert t_lab[col].to_list() == t_plain[col].to_list(), col

#   include_missing=False: nothing to label, keys keep their dtypes
t_drop = tabulate(df_int, "x", by="gi", include_missing=False, missing_label="(missing)")
assert t_drop.schema["gi"] == pl.Int64

logger.info("tabulate tests passed")
