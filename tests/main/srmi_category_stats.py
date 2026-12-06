"""
SRMI with non-numeric (string/categorical) imputed variables:
  - an all-categorical SRMI runs to completion (it used to crash at the end
    of iteration 1 - Implicate._run_one_iteration read df_summary_stats[it],
    which stays None when no variable produces a numeric stats table)
  - a variable with nothing to impute doesn't crash either
  - the tabulate-style donors-vs-imputed stats (Implicate.df_category_stats/
    df_full_category_stats) are correct: shares, weighting, HotDeck donors
    counted once across matching passes, string donate_list columns, and a
    save()/load() round trip
"""

import os

import narwhals as nw
import polars as pl

from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.utilities.random import RandomData
from survey_kit import config, logger

path_scratch = config.path_temp_files


def _run(df, variables, name, n_iterations=3, n_implicates=1):
    srmi = SRMI(
        df=df,
        variables=variables,
        replication=SRMI.Replication(
            n_implicates=n_implicates, n_iterations=n_iterations, seed=11
        ),
        parallel=SRMI.Parallel(enabled=False),
        storage=SRMI.Storage(
            path_model=f"{path_scratch}/py_srmi_category_stats_{name}", force_start=True
        ),
        bootstrap=SRMI.Bootstrap(enabled=False),
    )
    srmi.run()
    return srmi


n = 1500
df_base = (
    RandomData(n_rows=n, seed=20261205)
    .np_distribution("x", "normal")
    .np_distribution("e_cat", "normal")
    .np_distribution("e_y", "normal")
    .float("w", 0.5, 4.0)
    .float("u_miss", 0, 1)
    .to_df(compress=False)
)
#   Noisy in x (not an exact function of it), so the imputed category
#       genuinely varies from draw to draw
x_noisy = pl.col("x") + pl.col("e_cat")
miss = df_base["u_miss"] < 0.2
df_cat = df_base.select(
    "x",
    "w",
    pl.when(pl.col("u_miss") < 0.2)
    .then(pl.lit(None, dtype=pl.String))
    .when(x_noisy > 0.5)
    .then(pl.lit("a"))
    .when(x_noisy < -0.5)
    .then(pl.lit("b"))
    .otherwise(pl.lit("c"))
    .alias("cat"),
)
n_missing = int(miss.sum())

#   1) All-categorical SRMI (Multinomial only), weighted - runs, fills
#       every missing value, and the stored stats are right
logger.info("=== Multinomial only, weighted ===")
srmi = _run(
    df_cat,
    [
        Variable(
            impute_var="cat",
            model=["x"],
            modeltype=Variable.ModelType.Multinomial,
            parameters=Parameters.Multinomial(),
            weight="w",
        )
    ],
    "multinomial",
)
assert srmi.complete
df_out = srmi.df_implicates[0].lazy().collect()
assert df_out["cat"].null_count() == 0

impi = srmi.implicates[0]
#   cat isn't numeric, so it's not in the numeric summary (and getting the
#       summary doesn't crash).
#   TODO(bug #5): should be `is None` - today Impute._post_impute_statistics
#       aliases donate_vars and appends the Variable's weight to it, so "w"
#       gets a numeric stats table of its own. Tighten once that's fixed.
df_numeric = impi.df_full_summary_stats()
assert df_numeric is None or "cat" not in (
    nw.from_native(df_numeric).lazy().collect()["Variable"].to_list()
)

df_cs = impi.df_full_category_stats()
assert df_cs is not None
assert sorted(df_cs["Iteration"].unique().to_list()) == [1, 2, 3]
assert df_cs["weighted"].all()
#   Shares sum to 1 within each (Iteration, Imputed)
for it, imp, sharei in (
    df_cs.group_by("Iteration", "Imputed").agg(pl.col("share").sum()).iter_rows()
):
    assert abs(sharei - 1) < 1e-9, (it, imp, sharei)
#   Every iteration imputes exactly the originally-missing rows
for it in (1, 2, 3):
    n_imp = df_cs.filter((pl.col("Iteration") == it) & (pl.col("Imputed") == 1))[
        "n"
    ].sum()
    assert n_imp == n_missing, (it, n_imp, n_missing)
#   Iteration 1's donors are exactly the observed rows
n_don_1 = df_cs.filter((pl.col("Iteration") == 1) & (pl.col("Imputed") == 0))[
    "n"
].sum()
assert n_don_1 == n - n_missing, n_don_1

#   The last iteration's stored imputed shares match a hand-computed
#       weighted share of the final imputed values
df_final_imp = df_out.filter(miss)
expected = (
    df_final_imp.group_by("cat")
    .agg(pl.col("w").sum())
    .with_columns(pl.col("w") / pl.col("w").sum())
)
stored = df_cs.filter((pl.col("Iteration") == 3) & (pl.col("Imputed") == 1))
for value, share_expected in expected.iter_rows():
    share_stored = stored.filter(pl.col("Value") == value)["share"].item()
    assert abs(share_stored - share_expected) < 1e-9, (
        value,
        share_stored,
        share_expected,
    )

#   CSV written next to the numeric one
assert os.path.isfile(f"{srmi.storage.path_model}/1.category_stats.csv")

#   save()/load() round trip - iteration keys come back as strings
srmi_loaded = SRMI.load(f"{path_scratch}/py_srmi_category_stats_multinomial")
df_cs_loaded = srmi_loaded.implicates[0].df_full_category_stats()
assert df_cs_loaded.sort(df_cs_loaded.columns).equals(df_cs.sort(df_cs.columns))

#   2) Nothing to impute - runs, both summaries are None
logger.info("=== nothing to impute ===")
df_full = df_base.select("x", (2 * pl.col("x") + pl.col("e_y")).alias("y"))
srmi_none = _run(
    df_full,
    [
        Variable(
            impute_var="y",
            model=["x"],
            modeltype=Variable.ModelType.pmm,
            parameters=Parameters.pmm(),
        )
    ],
    "nothing_to_impute",
    n_iterations=2,
)
assert srmi_none.complete
assert srmi_none.implicates[0].df_full_summary_stats() is None
assert srmi_none.implicates[0].df_full_category_stats() is None

#   3) HotDeck with sequential matching levels (several matching passes
#       against the same donor pool) and a string column in donate_list
#       alongside a numeric impute_var: the string column is tabulated, and
#       its donors are counted once per iteration, not once per pass
logger.info("=== HotDeck, string donate_list, multiple passes ===")
df_hd_base = (
    RandomData(n_rows=n, seed=20261206)
    .integer("a", 0, 3)
    #   sparse (a, b) cells -> many recipients fall back to matching on a
    .integer("b", 0, 599)
    .np_distribution("num", "normal")
    .integer("lab_i", 0, 2)
    .float("u_miss", 0, 1)
    .to_df(compress=False)
)
miss_hd = df_hd_base["u_miss"] < 0.25
is_miss_hd = pl.col("u_miss") < 0.25
df_hd = df_hd_base.select(
    pl.col("a").cast(pl.Int64),
    pl.col("b").cast(pl.Int64),
    pl.when(is_miss_hd).then(None).otherwise(pl.col("num")).alias("num"),
    pl.when(is_miss_hd)
    .then(pl.lit(None, dtype=pl.String))
    .otherwise(pl.col("lab_i").cast(pl.Int64).replace_strict({0: "p", 1: "q", 2: "r"}))
    .alias("lab"),
)
srmi_hd = _run(
    df_hd,
    [
        Variable(
            impute_var="num",
            modeltype=Variable.ModelType.HotDeck,
            parameters=Parameters.HotDeck(
                model_list=["a", "b"], donate_list=["lab"], sequential_drop=True
            ),
        )
    ],
    "hotdeck",
    n_iterations=2,
)
df_hd_out = srmi_hd.df_implicates[0].lazy().collect()
assert df_hd_out["lab"].null_count() == 0
assert df_hd_out["num"].null_count() == 0

#   num is numeric - still in the numeric table; lab gets the tabulation
assert srmi_hd.implicates[0].df_full_summary_stats() is not None
df_cs_hd = srmi_hd.implicates[0].df_full_category_stats()
assert df_cs_hd["Variable"].unique().to_list() == ["lab"]

#   Make sure this really exercised more than one matching pass
raw_passes = srmi_hd.implicates[0].df_category_stats[1]["pass"].n_unique()
assert raw_passes > 1, f"expected several HotDeck passes, got {raw_passes}"

n_observed = int((~miss_hd).sum())
for it in (1, 2):
    n_don = df_cs_hd.filter((pl.col("Iteration") == it) & (pl.col("Imputed") == 0))[
        "n"
    ].sum()
    n_imp = df_cs_hd.filter((pl.col("Iteration") == it) & (pl.col("Imputed") == 1))[
        "n"
    ].sum()
    assert n_don == n_observed, (it, n_don, n_observed)
    assert n_imp == int(miss_hd.sum()), (it, n_imp)
    assert not df_cs_hd.filter(pl.col("Iteration") == it)["weighted"].any()

logger.info("srmi_category_stats tests passed")
