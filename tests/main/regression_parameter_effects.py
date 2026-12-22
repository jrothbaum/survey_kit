"""
Same convention as lgbm_parameter_effects.py, for Parameters.Regression()/
pmm() (plain OLS/Logit) - see that file's own module docstring for the
overall rationale. Not part of the fast day-to-day regression loop - run
when imputation code changes.
"""

from copy import deepcopy

import numpy as np
import narwhals as nw
import polars as pl

from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.impute import Impute
from survey_kit.imputation.utilities.pmm_matching import match_nearest, match_nearest_brute
from survey_kit.utilities.random import RandomNumberGenerator, generate_seed, set_seed
from survey_kit import logger, config

from _imputation_test_utils import read_variable_log

path_scratch = config.path_temp_files


def _build_and_run(df, variable, path_suffix, index="idx", n_iterations=1, weight=""):
    srmi = SRMI(
        df=df,
        variables=[variable],
        defaults=SRMI.Defaults(weight=weight),
        index=[index],
        replication=SRMI.Replication(n_implicates=1, n_iterations=n_iterations),
        parallel=SRMI.Parallel(enabled=False),
        bootstrap=SRMI.Bootstrap(enabled=False),
        storage=SRMI.Storage(
            path_model=f"{path_scratch}/py_regression_param_effects_{path_suffix}",
            force_start=True,
        ),
    )
    srmi.run()
    return srmi


def _collect(srmi):
    import narwhals as nw

    return nw.from_native(srmi.implicates[0].df).lazy().collect().to_native()


#   ============================================================
#   1) error: Random vs. pmm (OLS)
#   ============================================================
logger.info("=== error=Random vs error=pmm (OLS) ===")

set_seed(20260910)
rng1 = RandomNumberGenerator()
n1 = 1500
x1_e = rng1.normal(size=n1)
y_e = 2.0 * x1_e + rng1.normal(scale=1.0, size=n1)
df_e = pl.DataFrame(dict(idx=range(n1), x1=x1_e, y=y_e))
miss_e = rng1.random(n1) < 0.2
observed_e_values = set(df_e.filter(~pl.Series(miss_e))["y"].to_list())
df_e = df_e.with_columns(
    pl.when(pl.Series(miss_e)).then(None).otherwise(pl.col("y")).alias("y")
)

v_pmm = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(error=Parameters.ErrorDraw.pmm),
)
srmi_pmm = _build_and_run(df_e, v_pmm, "error_pmm")
assert "error=pmm:" in read_variable_log(srmi_pmm, "y")
imputed_pmm = _collect(srmi_pmm).filter(pl.Series(miss_e))["y"].to_list()
assert all(v in observed_e_values for v in imputed_pmm), (
    "error=pmm should only ever donate real observed values"
)

v_random = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(error=Parameters.ErrorDraw.Random),
)
srmi_random = _build_and_run(df_e, v_random, "error_random")
assert "error=Random:" in read_variable_log(srmi_random, "y")
imputed_random = _collect(srmi_random).filter(pl.Series(miss_e))["y"].to_list()
n_exact = sum(1 for v in imputed_random if v in observed_e_values)
assert n_exact < len(imputed_random) * 0.2, (
    f"error=Random should draw novel values, got {n_exact}/{len(imputed_random)} exact matches"
)
logger.info("error=Random vs error=pmm (OLS): PASSED")


#   ============================================================
#   2) model=Logit - imputes only True/False, and Random draws a
#      plausible mix (not degenerate) tracking the predicted probability
#   ============================================================
logger.info("=== model=Logit ===")

set_seed(20260910)
rng2 = RandomNumberGenerator()
n2 = 3000
x1_l = rng2.normal(size=n2)
p_true = 1 / (1 + np.exp(-2.0 * x1_l))
y_l = (rng2.random(n2) < p_true).astype(bool)
df_l = pl.DataFrame(dict(idx=range(n2), x1=x1_l, y=y_l))
miss_l = rng2.random(n2) < 0.2
df_l = df_l.with_columns(
    pl.when(pl.Series(miss_l)).then(None).otherwise(pl.col("y")).alias("y")
)

v_logit_random = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(
        model=Parameters.RegressionModel.Logit, error=Parameters.ErrorDraw.Random
    ),
)
srmi_logit = _build_and_run(df_l, v_logit_random, "logit_random")
result_logit = _collect(srmi_logit).filter(pl.Series(miss_l))
share_true = result_logit["y"].cast(pl.Int8).mean()
assert 0.05 < share_true < 0.95, (
    f"error=Random on a Logit model should give a plausible mix of True/False, "
    f"not a degenerate always-True/always-False result - got share_true={share_true}"
)
logger.info("model=Logit: PASSED")


#   ============================================================
#   3) group_levels/group_shrinkage_k
#   ============================================================
logger.info("=== group_levels ===")

set_seed(20260910)
rng3 = RandomNumberGenerator()
n3 = 2000
group = rng3.choice(["a", "b"], size=n3)
group_offset = np.where(group == "a", 50.0, -50.0)
x1_g = rng3.normal(size=n3)  # no real group signal in the predictor
y_g = group_offset + rng3.normal(scale=2.0, size=n3)
df_g = pl.DataFrame(dict(idx=range(n3), x1=x1_g, group=group, y=y_g))
miss_g = rng3.random(n3) < 0.2
df_g = df_g.with_columns(
    pl.when(pl.Series(miss_g)).then(None).otherwise(pl.col("y")).alias("y")
)


def _mae_vs_group_truth(srmi):
    result = _collect(srmi).filter(pl.Series(miss_g))
    truth = result["group"].replace_strict({"a": 50.0, "b": -50.0}, return_dtype=pl.Float64)
    return (result["y"] - truth).abs().mean()


v_no_group = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(error=Parameters.ErrorDraw.Random),
)
srmi_no_group = _build_and_run(df_g, v_no_group, "no_group_levels")
mae_no_group = _mae_vs_group_truth(srmi_no_group)

v_group = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(
        error=Parameters.ErrorDraw.Random, group_levels=["group"], group_shrinkage_k=1.0
    ),
)
srmi_group = _build_and_run(df_g, v_group, "group_levels")
mae_group = _mae_vs_group_truth(srmi_group)

assert mae_group < mae_no_group * 0.5, (
    f"group_levels should pull predictions much closer to each group's own mean - "
    f"MAE with group_levels ({mae_group:.2f}) wasn't meaningfully better than without "
    f"({mae_no_group:.2f})"
)
logger.info(f"group_levels: MAE {mae_no_group:.2f} -> {mae_group:.2f} - PASSED")


#   3b) group_levels over several iterations must not duplicate rows.
#       From iteration 2 on (with Where_predict_only_when_not_imputed=False,
#       the default until 2026-12), previously imputed
#       recipients are in both df_model and df_impute; the group intercept
#       used to be handed back as a per-row table stacked from both, so the
#       join duplicated them and the duplication compounded each iteration
#       (2,000 rows -> 4.6 million by iteration 4). The section above only
#       ever ran 1 iteration, which is why it never showed up.
logger.info("=== group_levels, 4 iterations ===")
v_group_4 = deepcopy(v_group)
v_group_4.sample.Where_predict_only_when_not_imputed = False
srmi_group_4 = _build_and_run(df_g, v_group_4, "group_levels_4it", n_iterations=4)
result_group_4 = _collect(srmi_group_4)
assert result_group_4.height == n3, (
    f"group_levels duplicated rows over 4 iterations: {result_group_4.height} != {n3}"
)
assert result_group_4["idx"].n_unique() == n3
assert result_group_4["y"].null_count() == 0
logger.info("group_levels, 4 iterations: row count stable - PASSED")


#   3c) Implicate's row-count guard: an imputation step that changes the
#       number of rows fails immediately, naming the variable, instead of
#       compounding silently until memory runs out.
logger.info("=== row-count guard ===")
import survey_kit.imputation.implicate as _implicate_module  # noqa: E402

_original_impute_run = _implicate_module.Impute.run


def _run_adding_a_row(self):
    df_out = _original_impute_run(self)
    return pl.concat([df_out, df_out.head(1)], how="vertical")


_implicate_module.Impute.run = _run_adding_a_row
try:
    _build_and_run(df_g, v_no_group, "row_guard")
except RuntimeError as e:
    assert "changed the number of rows" in str(e) and "Imputing y" in str(e), str(e)
else:
    raise AssertionError("row-count guard didn't fire on a row-adding imputation step")
finally:
    _implicate_module.Impute.run = _original_impute_run
logger.info("row-count guard: PASSED")


#   ============================================================
#   4) donate_list (via parameters_pmm)
#   ============================================================
logger.info("=== donate_list ===")

set_seed(20260910)
rng4 = RandomNumberGenerator()
n4 = 1500
x1_d = rng4.normal(size=n4)
primary = 2.0 * x1_d + rng4.normal(scale=1.0, size=n4)
companion = primary * 10.0
df_d = pl.DataFrame(dict(idx=range(n4), x1=x1_d, primary=primary, companion=companion))
miss_d = rng4.random(n4) < 0.2
df_d = df_d.with_columns(
    pl.when(pl.Series(miss_d)).then(None).otherwise(pl.col("primary")).alias("primary")
)

v_donate_list = Variable(
    impute_var="primary",
    model=["x1"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(
        error=Parameters.ErrorDraw.pmm, parameters_pmm=Parameters.pmm(donate_list=["companion"])
    ),
)
srmi_dl = _build_and_run(df_d, v_donate_list, "donate_list")
assert "['primary', 'companion']" in read_variable_log(srmi_dl, "primary")
result_dl = _collect(srmi_dl).filter(pl.Series(miss_d))
n_consistent = result_dl.filter(
    (pl.col("companion") - pl.col("primary") * 10.0).abs() < 1e-6
).height
assert n_consistent == result_dl.height, (
    f"with donate_list, every imputed row's companion should equal the same "
    f"donor's primary * 10 - only {n_consistent}/{result_dl.height} did"
)
logger.info("donate_list: PASSED")


#   ============================================================
#   5) donate_by (via parameters_pmm)
#   ============================================================
logger.info("=== donate_by ===")

set_seed(20260910)
rng5 = RandomNumberGenerator()
n5 = 2000
group_b = rng5.choice(["a", "b"], size=n5)
group_offset_b = np.where(group_b == "a", 1000.0, -1000.0)
x1_b = rng5.normal(size=n5)
y_b = group_offset_b + rng5.normal(scale=1.0, size=n5)
df_b = pl.DataFrame(dict(idx=range(n5), x1=x1_b, group=group_b, y=y_b))
miss_b = rng5.random(n5) < 0.2
df_b = df_b.with_columns(
    pl.when(pl.Series(miss_b)).then(None).otherwise(pl.col("y")).alias("y")
)

v_donate_by = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(
        error=Parameters.ErrorDraw.pmm, parameters_pmm=Parameters.pmm(donate_by="group")
    ),
)
srmi_db = _build_and_run(df_b, v_donate_by, "donate_by")
assert "donate_by=['group']" in read_variable_log(srmi_db, "y")
result_db = _collect(srmi_db).filter(pl.Series(miss_b))
n_wrong_side = result_db.filter(
    ((pl.col("group") == "a") & (pl.col("y") < 0))
    | ((pl.col("group") == "b") & (pl.col("y") > 0))
).height
assert n_wrong_side == 0, (
    f"with donate_by='group', every imputed value should stay on its own group's "
    f"side - {n_wrong_side}/{result_db.height} didn't"
)
logger.info("donate_by: PASSED")


#   5b) donate_by groups too small for knearest, and with no donors at all.
#       A group with fewer donors than knearest matches among all of them
#       (k capped for that group only, with a warning); a group with
#       recipients but no donors is an error naming the group.
logger.info("=== donate_by: small and empty groups ===")
set_seed(20261205)
rng5b = RandomNumberGenerator()
n5b = 2000
df_small = pl.DataFrame(
    dict(
        idx=range(n5b),
        x1=rng5b.normal(size=n5b),
        group=rng5b.choice(["a", "b"], size=n5b),
        e=rng5b.normal(size=n5b),
    )
).with_columns(
    #   group c: 6 rows, 3 observed (donors) and 3 missing (recipients)
    group=pl.when(pl.col("idx") < 6).then(pl.lit("c")).otherwise(pl.col("group"))
)
df_small = df_small.with_columns(
    y=pl.when(pl.col("group") == "a")
    .then(1000.0)
    .when(pl.col("group") == "b")
    .then(-1000.0)
    .otherwise(0.0)
    + pl.col("e")
)
miss_small = (pl.col("idx") < 3) | ((pl.col("idx") >= 6) & (pl.col("e") > 1.0))
df_small_in = df_small.with_columns(
    pl.when(miss_small).then(None).otherwise(pl.col("y")).alias("y")
).drop("e")
srmi_small = _build_and_run(df_small_in, v_donate_by, "donate_by_small")
log_small = read_variable_log(srmi_small, "y")
assert "fewer than knearest=10 donors" in log_small, "expected a capped-group warning"
out_small = _collect(srmi_small)
assert out_small["y"].null_count() == 0
c_donors = set(df_small.filter(pl.col("idx").is_between(3, 5))["y"].to_list())
c_imputed = out_small.filter(pl.col("idx") < 3)["y"].to_list()
assert set(c_imputed) <= c_donors, (c_imputed, c_donors)

#   The warning is also recorded, with where it happened, for
#       SRMI.warnings() and the end-of-run replay - and survives a save/load
for srmi_w in (srmi_small, SRMI.load(f"{path_scratch}/py_regression_param_effects_donate_by_small")):
    df_w = srmi_w.warnings().filter(pl.col("message").str.contains("fewer than knearest"))
    assert df_w.height == 1, srmi_w.warnings()
    assert df_w.row(0, named=True) | {"message": None} == dict(
        implicate=1, iteration=1, variable_number=1, variable="y", message=None
    ), df_w

#   Group d: recipients only
df_empty_d = df_small_in.with_columns(
    group=pl.when(pl.col("idx") < 3).then(pl.lit("d")).otherwise(pl.col("group"))
)
try:
    _build_and_run(df_empty_d, v_donate_by, "donate_by_empty")
    raise AssertionError("a donate_by group with no donors should raise")
except ValueError as e:
    assert "no donors" in str(e) and "│ d " in str(e), str(e)
logger.info("donate_by small/empty groups: PASSED")


#   5c) match_nearest directly: every pick is one of the k nearest donors in
#       the recipient's group (brute force), picks are uniform over them,
#       and chunking doesn't change the result
logger.info("=== match_nearest vs brute force ===")
rng5c = RandomNumberGenerator()
n_d, n_r, k5c = 3000, 2000, 10
d_vals = rng5c.normal(size=n_d)
r_vals = rng5c.normal(size=n_r)
#   group sizes from 1 to hundreds, incl. groups smaller than k
d_grp = np.minimum(rng5c.geometric(0.05, size=n_d) - 1, 40)
r_grp = rng5c.choice(np.unique(d_grp), size=n_r)
seed5c = generate_seed()
set_seed(seed5c)
idx_5c, k_used = match_nearest(d_vals, r_vals, k5c, RandomNumberGenerator(), d_grp, r_grp)
for i in range(n_r):
    in_group = np.flatnonzero(d_grp == r_grp[i])
    k_i = min(k5c, len(in_group))
    assert k_used[i] == k_i
    nearest = in_group[np.argsort(np.abs(d_vals[in_group] - r_vals[i]))[:k_i]]
    assert idx_5c[i] in nearest, i
for chunk in (1, 7, 500):
    set_seed(seed5c)
    again, _ = match_nearest(
        d_vals, r_vals, k5c, RandomNumberGenerator(), d_grp, r_grp, chunk_size=chunk
    )
    assert np.array_equal(again, idx_5c), chunk
#   uniform: one recipient matched many times picks each of its 10 nearest
#       about 10% of the time
reps = 20000
idx_rep, _ = match_nearest(d_vals, np.full(reps, 0.1), k5c, RandomNumberGenerator())
share = np.unique(idx_rep, return_counts=True)[1] / reps
assert len(share) == k5c and np.all(np.abs(share - 0.1) < 0.015), share
#   exact ties: 3 donors strictly closer, then 100 tied at the k-th
#       distance (off the recipient's value, so a shared jitter or the 2k
#       window would always pick the same few). Each closer donor is
#       picked 1/k of the time, the tied block (k - 3)/k, spread over
#       all 100.
d_tie = np.concatenate([[0.0, 0.01, -0.01], np.full(100, 0.5), rng5c.normal(5, 1, 200)])
idx_tie, _ = match_nearest(d_tie, np.full(reps, 0.0), k5c, RandomNumberGenerator())
counts_tie = np.bincount(idx_tie, minlength=len(d_tie))
assert np.all(np.abs(counts_tie[:3] / reps - 1 / k5c) < 0.015), counts_tie[:3]
assert counts_tie[103:].sum() == 0
assert abs(counts_tie[3:103].sum() / reps - (k5c - 3) / k5c) < 0.015
assert np.all(counts_tie[3:103] > 0), "every tied donor should be reachable"
#   near-ties (floating-point noise around 0.5) count as tied too
d_near = d_tie.copy()
d_near[3:103] += rng5c.uniform(-1e-13, 1e-13, size=100)
idx_near, _ = match_nearest(d_near, np.full(reps, 0.0), k5c, RandomNumberGenerator())
counts_near = np.bincount(idx_near, minlength=len(d_near))
assert np.all(counts_near[3:103] > 0), "every near-tied donor should be reachable"
assert abs(counts_near[3:103].sum() / reps - (k5c - 3) / k5c) < 0.015
#   ... but real differences don't: 0.5 vs 0.5 + 1e-6 are distinct
d_far = np.concatenate([[0.5], np.full(50, 0.5 + 1e-6)])
idx_far, _ = match_nearest(d_far, np.zeros(2000), 1, RandomNumberGenerator())
assert np.all(idx_far == 0)
#   ties on both sides (r - d_k and r + d_k), in groups
d_two = np.concatenate([np.full(50, -1.0), np.full(50, 1.0), np.full(30, 1.0)])
g_two = np.concatenate([np.zeros(100, dtype=np.int64), np.ones(30, dtype=np.int64)])
idx_two, _ = match_nearest(
    d_two, np.zeros(reps), k5c, RandomNumberGenerator(), g_two, np.zeros(reps, dtype=np.int64)
)
assert idx_two.max() < 100 and abs((idx_two < 50).mean() - 0.5) < 0.02
assert len(np.unique(idx_two)) == 100
try:
    match_nearest(d_vals, r_vals, k5c, rng5c, d_grp, r_grp + 1000)
    raise AssertionError("recipients in a donor-less group should raise")
except ValueError:
    pass
#   match_nearest_brute (leaf matching's fallback; any dimension): same
#       k-nearest-in-group guarantee, on 1-D and 3-D match values
for dim in (1, 3):
    d_v = rng5c.normal(size=(n_d, dim))
    r_v = rng5c.normal(size=(300, dim))
    r_g = r_grp[:300]
    idx_b = match_nearest_brute(d_v, r_v, k5c, RandomNumberGenerator(), d_grp, r_g, max_cells=5000)
    for i in range(300):
        in_group = np.flatnonzero(d_grp == r_g[i])
        k_i = min(k5c, len(in_group))
        dist = ((d_v[in_group] - r_v[i]) ** 2).sum(axis=1)
        assert idx_b[i] in in_group[np.argsort(dist)[:k_i]], (dim, i)
idx_b_rep = match_nearest_brute(
    d_vals, np.full(reps, 0.1), k5c, RandomNumberGenerator()
)
share_b = np.unique(idx_b_rep, return_counts=True)[1] / reps
assert len(share_b) == k5c and np.all(np.abs(share_b - 0.1) < 0.015), share_b
logger.info("match_nearest: PASSED")


#   ============================================================
#   6) random_share
#   ============================================================
logger.info("=== random_share ===")

set_seed(20260910)
rng6 = RandomNumberGenerator()
n6 = 1500
x1_r = rng6.normal(size=n6)
y_r = 2.0 * x1_r + rng6.normal(scale=1.0, size=n6)
df_r = pl.DataFrame(dict(idx=range(n6), x1=x1_r, y=y_r))
miss_r = rng6.random(n6) < 0.2
df_r = df_r.with_columns(
    pl.when(pl.Series(miss_r)).then(None).otherwise(pl.col("y")).alias("y")
)

v_full_share = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(error=Parameters.ErrorDraw.Random, random_share=1.0),
)
srmi_full = _build_and_run(df_r, v_full_share, "random_share_full")
assert "Using a" not in read_variable_log(srmi_full, "y"), (
    "random_share=1.0 shouldn't trigger the subsample log line"
)

v_partial_share = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(error=Parameters.ErrorDraw.Random, random_share=0.3),
)
srmi_partial = _build_and_run(df_r, v_partial_share, "random_share_partial")
assert "Using a 0.3 subsample" in read_variable_log(srmi_partial, "y"), (
    "random_share=0.3 should log that a subsample was used"
)
logger.info("random_share: PASSED")


#   ============================================================
#   7) cv_folds is genuinely not a Regression() option (documented
#      limitation - plain OLS/Logit isn't a flexible-enough model for
#      "refit on folds to correct in-sample bias" to be meaningful) -
#      confirm it's a hard TypeError, not silently accepted and ignored
#   ============================================================
logger.info("=== cv_folds is rejected outright for Regression() ===")
try:
    Parameters.Regression(cv_folds=5)
    raise AssertionError("expected Parameters.Regression(cv_folds=5) to raise a TypeError")
except AssertionError:
    raise
except TypeError as e:
    logger.info(f"Correctly rejected: {e}")

#   ============================================================
#   8) The survey weight: Regression() fits with it, so the donors-vs-
#      imputed stats are weighted by it too (and the weight itself isn't
#      summarized as if it were imputed)
#   ============================================================
logger.info("=== weighted post-imputation stats ===")

def _donor_mean(srmi):
    """Mean of y among donors in the post-imputation stats table."""
    import narwhals as nw

    df_stats = nw.from_native(srmi.implicates[0].df_full_summary_stats()).lazy().collect().to_native()
    assert "w" not in df_stats["Variable"].to_list(), "the weight isn't an imputed variable"
    return df_stats.filter(pl.col("Imputed") == 0)["mean"][0]


set_seed(20261205)
rng_w = RandomNumberGenerator()
n_w = 600
df_w_full = pl.DataFrame(
    dict(
        idx=range(n_w),
        x1=rng_w.normal(size=n_w),
        cell=rng_w.integers(0, 4, size=n_w),
        w=rng_w.uniform(1, 100, size=n_w),
        u=rng_w.uniform(size=n_w),
    )
).with_columns(y=pl.col("x1") + pl.col("cell"))
df_w = df_w_full.with_columns(
    pl.when(pl.col("u") < 0.3).then(None).otherwise(pl.col("y")).alias("y")
).drop("u")
donors_w = df_w.drop_nulls("y")
weighted_mean = float((donors_w["y"] * donors_w["w"]).sum() / donors_w["w"].sum())
unweighted_mean = float(donors_w["y"].mean())

v_w = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(error=Parameters.ErrorDraw.pmm),
)
srmi_w = _build_and_run(df_w, v_w, "weighted_stats", weight="w")
assert abs(_donor_mean(srmi_w) - weighted_mean) < 1e-9
assert abs(weighted_mean - unweighted_mean) > 1e-3
logger.info("weighted post-imputation stats - PASSED")

#   ============================================================
#   9) Fitting/donor sample: by default (as in mice's ry), only rows whose
#      value was observed - never this variable's own earlier imputations,
#      from iteration 2 on too. Where_predict_only_when_not_imputed=False
#      adds them back.
#   ============================================================
logger.info("=== model sample excludes earlier imputations ===")

model_sizes = []
_df_model = Impute.df_model


def _recording_df_model(self, df, keep_vars=None, drop_imputed=False):
    out = _df_model(self, df, keep_vars=keep_vars, drop_imputed=drop_imputed)
    model_sizes.append(nw.from_native(out).lazy().collect().shape[0])
    return out


Impute.df_model = _recording_df_model
n_observed = df_w.drop_nulls("y").height
for only_observed in (True, False):
    model_sizes.clear()
    v_sample = Variable(
        impute_var="y",
        model=["x1"],
        modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(error=Parameters.ErrorDraw.pmm),
    )
    if not only_observed:
        v_sample.sample.Where_predict_only_when_not_imputed = False
    _build_and_run(df_w, v_sample, f"model_sample_{only_observed}", n_iterations=2)
    expected_2 = n_observed if only_observed else n_w
    assert model_sizes[0] == n_observed and model_sizes[-1] == expected_2, (
        only_observed, model_sizes, n_observed
    )
Impute.df_model = _df_model
logger.info("model sample - PASSED")

#   ============================================================
#   10) The index: the caller's columns plus a row number, so merges are
#       1:1 even when the caller's columns don't identify rows (here two
#       rows per household) - and the caller's list isn't changed
#   ============================================================
logger.info("=== index: caller's columns + row number ===")
df_hh = df_w.with_columns(hhid=pl.col("idx") // 2)
index_hh = ["hhid"]
srmi_hh = SRMI(
    df=df_hh,
    variables=[
        Variable(
            impute_var="y",
            model=["x1"],
            modeltype=Variable.ModelType.Regression,
            parameters=Parameters.Regression(),
        )
    ],
    index=index_hh,
    replication=SRMI.Replication(n_implicates=1, n_iterations=2),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(
        path_model=f"{path_scratch}/py_regression_param_effects_index", force_start=True
    ),
)
srmi_hh.run()
assert index_hh == ["hhid"], index_hh
assert srmi_hh.index == ["hhid", "___rownumber"], srmi_hh.index
out_hh = srmi_hh.df_implicates[0].lazy().collect()
assert out_hh.height == df_hh.height and out_hh["y"].null_count() == 0
assert out_hh.select("idx", "y").join(
    df_hh.drop_nulls("y").select("idx", pl.col("y").alias("y0")), on="idx"
).filter(pl.col("y") != pl.col("y0")).height == 0, "observed values unchanged"
logger.info("index - PASSED")

logger.info("regression_parameter_effects.py: all checks passed")
