"""
tabulate() through StatCalculator.from_function and mi_ses_from_function:
a cell (here a category, including a null one) that only some implicates
produce is a 0 in the others - the MI estimate averages over every
implicate and the within-group shares still sum to 1.
"""

import math
from functools import partial

import numpy as np
import polars as pl

from survey_kit.statistics.tabulate import tabulate
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit import logger

rng = np.random.default_rng(20261206)
n = 600
n_reps = 8
reps = Replicates(weight_stub="w", n_replicates=n_reps)

df_base = pl.DataFrame({"id": range(n), "sex": rng.choice(["m", "f"], n).tolist()})
df_base = df_base.with_columns(
    [pl.Series(f"w{r}", rng.uniform(0.5, 2.0, n)) for r in range(n_reps + 1)]
)

#   Implicate 0: a/b/c everywhere
#   Implicate 1: also a null category for the first 30 rows
#   Implicate 2: no "c" at all for sex == m (recoded to "a")
sex = df_base["sex"].to_numpy()
df_implicates = []
for i in range(3):
    cat = rng.choice(["a", "b", "c"], n).astype(object)
    if i == 1:
        cat[:30] = None
    if i == 2:
        cat[(sex == "m") & (cat == "c")] = "a"
    df_implicates.append(
        pl.DataFrame(
            {"id": range(n), "cat": pl.Series(cat.tolist(), dtype=pl.String)}
        )
    )

join_on = ["sex", "cat"]
tab_args = {"columns": "cat", "by": "sex"}


def _close(a, b, tol=1e-9):
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


#   1) Detection: tabulate itself / a partial of it -> True,
#       an unmarked wrapper -> False unless passed explicitly
logger.info("=== missing_cells_are_zero detection ===")
df0 = df_implicates[0].join(df_base, on="id")
for delegate, arguments, explicit, expected in [
    (tabulate, tab_args, None, True),
    (partial(tabulate, **tab_args), {}, None, True),
    (lambda df, weight="": tabulate(df, weight=weight, **tab_args), {}, None, False),
    (lambda df, weight="": tabulate(df, weight=weight, **tab_args), {}, True, True),
]:
    sc = StatCalculator.from_function(
        delegate,
        estimate_ids=join_on,
        df=df0,
        arguments=dict(arguments),
        weight="w0",
        display=False,
        round_output=False,
        missing_cells_are_zero=explicit,
    )
    assert sc.missing_cells_are_zero is expected, (delegate, explicit)


#   2) MI: every cell, each averaged over all 3 implicates (0 where absent)
logger.info("=== MI with cells missing from some implicates ===")
mi = mi_ses_from_function(
    delegate=StatCalculator.from_function,
    df_implicates=df_implicates,
    df_noimputes=df_base,
    index=["id"],
    join_on=join_on,
    arguments={
        "delegate": tabulate,
        "estimate_ids": join_on,
        "arguments": tab_args,
        "weight": "w0",
        "replicates": reps,
        "display": False,
        "round_output": False,
    },
    round_output=False,
)

df_est = mi.df_estimates.lazy().collect()
df_se = mi.df_ses.lazy().collect()

#   Expected, straight from tabulate on each implicate (null category ->
#       "(missing)", the label from_function passes for tabulate)
per_imp = [
    tabulate(
        dfi.join(df_base, on="id"), weight="w0", missing_label="(missing)", **tab_args
    )
    for dfi in df_implicates
]
cells = sorted(
    {(s, c) for t in per_imp for s, c in t.select(join_on).iter_rows()}
)
assert df_est.height == len(cells), (df_est.height, cells)
assert ("m", "c") in cells and ("m", "(missing)") in cells
assert df_se.height == len(cells), (df_se.height, len(cells))

value_col = "count (weighted)"
for s, c in cells:
    vals = {}
    for col in ["n", value_col, "share"]:
        per = []
        for t in per_imp:
            hit = t.filter((pl.col("sex") == s) & (pl.col("cat") == c))
            per.append(float(hit[col][0]) if hit.height else 0.0)
        vals[col] = per
    row = df_est.filter((pl.col("sex") == s) & (pl.col("cat") == c))
    for col, per in vals.items():
        expected = sum(per) / len(per)
        assert _close(row[col][0], expected), (s, c, col, row[col][0], expected)

    #   Between-implicate variance includes the zeros: SE^2 >= (1+1/m) B
    per = vals["share"]
    mean = sum(per) / 3
    B = sum((p - mean) ** 2 for p in per) / 2
    se = df_se.filter((pl.col("sex") == s) & (pl.col("cat") == c))["share"][0]
    assert se**2 >= (1 + 1 / 3) * B - 1e-12, (s, c, se, B)

#   Shares within each sex still sum to 1
for s, total in df_est.group_by("sex").agg(pl.col("share").sum()).iter_rows():
    assert _close(total, 1.0, 1e-9), (s, total)

#   The cells missing from an implicate came out at 1/3 and 2/3 weight
m_null = df_est.filter((pl.col("sex") == "m") & (pl.col("cat") == "(missing)"))
assert m_null["n"][0] == sum(
    t.filter((pl.col("sex") == "m") & (pl.col("cat") == "(missing)"))["n"].sum()
    for t in per_imp
) / 3

#   3) Unflagged results (e.g. means) are combined exactly as before -
#       implicate_stats untouched
logger.info("=== unflagged results unchanged ===")
mi_raw = mi_ses_from_function(
    delegate=StatCalculator.from_function,
    df_implicates=df_implicates,
    df_noimputes=df_base,
    index=["id"],
    join_on=join_on,
    arguments={
        "delegate": tabulate,
        "estimate_ids": join_on,
        "arguments": tab_args,
        "weight": "w0",
        "replicates": reps,
        "display": False,
        "round_output": False,
        "missing_cells_are_zero": False,
    },
    round_output=False,
)
assert not any(impi.missing_cells_are_zero for impi in mi_raw.implicate_stats)
assert [
    impi.df_estimates.lazy().collect().height for impi in mi_raw.implicate_stats
] != [len(cells)] * 3, "some implicate should still be missing a cell"

#   4) A nullable Int64 `by` key: labeled (so cast to String) and lines up
#       across replicates and implicates - one SE row per cell, real MI
#       degrees of freedom (before the label, the null Int64 key came back
#       as Float64 and its rows didn't join: duplicate SE rows, null df)
logger.info("=== nullable integer by key ===")
df_base_grp = df_base.with_columns(
    grp=pl.Series(rng.choice([1, 2, 0], n).tolist(), dtype=pl.Int64)
).with_columns(pl.when(pl.col("grp") == 0).then(None).otherwise(pl.col("grp")).alias("grp"))
join_on_grp = ["grp", "cat"]
mi_grp = mi_ses_from_function(
    delegate=StatCalculator.from_function,
    df_implicates=df_implicates,
    df_noimputes=df_base_grp,
    index=["id"],
    join_on=join_on_grp,
    arguments={
        "delegate": partial(tabulate, columns="cat", by="grp"),
        "estimate_ids": join_on_grp,
        "weight": "w0",
        "replicates": reps,
        "display": False,
        "round_output": False,
    },
    round_output=False,
)
df_est_grp = mi_grp.df_estimates.lazy().collect()
df_se_grp = mi_grp.df_ses.lazy().collect()
df_df_grp = mi_grp.df_df.lazy().collect()
assert df_est_grp.schema["grp"] == pl.String, df_est_grp.schema
assert set(df_est_grp["grp"]) == {"1", "2", "(missing)"}, set(df_est_grp["grp"])
assert df_est_grp.height == df_se_grp.height == df_df_grp.height, (
    df_est_grp.height,
    df_se_grp.height,
    df_df_grp.height,
)
assert df_df_grp["share"].null_count() == 0, df_df_grp
assert df_se_grp["share"].null_count() == 0, df_se_grp
for g, total in df_est_grp.group_by("grp").agg(pl.col("share").sum()).iter_rows():
    assert _close(total, 1.0, 1e-9), (g, total)

#   5) Replicate level: a delegate that drops zero-weight rows loses the
#       cell "c" entirely in replicate 3 - that replicate's weighted count
#       is 0, so the SE must use 0 for it (replicate-factor formula,
#       4/R * sum (x_r - x_0)^2)
logger.info("=== cell missing from one replicate ===")
df_rep = df_implicates[0].join(df_base, on="id").with_columns(
    pl.when(pl.col("cat") == "c").then(0.0).otherwise(pl.col("w3")).alias("w3")
)


def tab_positive(df, weight=""):
    return tabulate(df.filter(pl.col(weight) > 0), columns="cat", weight=weight)


sc_rep = StatCalculator.from_function(
    tab_positive,
    estimate_ids=["cat"],
    df=df_rep,
    weight="w0",
    replicates=reps,
    display=False,
    round_output=False,
    missing_cells_are_zero=True,
)
df_rep_est = sc_rep.df_estimates.lazy().collect()
df_rep_se = sc_rep.df_ses.lazy().collect()
assert df_rep_est["cat"].null_count() == 0 and df_rep_se.height == df_rep_est.height

x = [
    tab_positive(df_rep, weight=f"w{r}")
    .filter(pl.col("cat") == "c")["count (weighted)"]
    .sum()
    for r in range(n_reps + 1)
]
assert x[3] == 0
se_expected = math.sqrt(4 / n_reps * sum((x[r] - x[0]) ** 2 for r in range(1, n_reps + 1)))
se_c = df_rep_se.filter(pl.col("cat") == "c")["count (weighted)"][0]
assert _close(se_c, se_expected, 1e-9), (se_c, se_expected)
assert df_rep_se["count (weighted)"].null_count() == 0

#   6) Bootstrap replicates through from_function use the bootstrap SE
#       (1/B * sum (x_b - mean_b)^2), not the replicate-factor formula
logger.info("=== bootstrap SEs through from_function ===")
reps_boot = Replicates(weight_stub="w", n_replicates=n_reps, bootstrap=True)
sc_boot = StatCalculator.from_function(
    tabulate,
    estimate_ids=["cat"],
    df=df_rep,
    arguments={"columns": "cat"},
    weight="w0",
    replicates=reps_boot,
    display=False,
    round_output=False,
)
x = [
    tabulate(df_rep, columns="cat", weight=f"w{r}", missing_label="(missing)")
    .filter(pl.col("cat") == "a")["count (weighted)"]
    .sum()
    for r in range(n_reps + 1)
]
xb = x[1:]
mean_b = sum(xb) / n_reps
se_expected = math.sqrt(sum((v - mean_b) ** 2 for v in xb) / n_reps)
se_a = (
    sc_boot.df_ses.lazy().collect().filter(pl.col("cat") == "a")["count (weighted)"][0]
)
assert _close(se_a, se_expected, 1e-9), (se_a, se_expected)

#   7) Direct calls are unchanged: no label, nulls stay null, dtypes kept
t = tabulate(df_base_grp, columns="grp")
assert t.schema["grp"] == pl.Int64 and t["grp"].null_count() == 1

logger.info("tabulate_mi: all checks passed")
