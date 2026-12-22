"""
Same convention as lgbm_parameter_effects.py, for Parameters.RandomForest()
- see that file's own module docstring for the overall rationale. Not part
of the fast day-to-day regression loop - run when imputation code changes.
"""

import numpy as np
import polars as pl

from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import logger, config

from _imputation_test_utils import read_variable_log

path_scratch = config.path_temp_files


def _build_and_run(df, variable, path_suffix, index="idx"):
    srmi = SRMI(
        df=df,
        variables=[variable],
        index=[index],
        replication=SRMI.Replication(n_implicates=1, n_iterations=1),
        parallel=SRMI.Parallel(enabled=False),
        bootstrap=SRMI.Bootstrap(enabled=False),
        storage=SRMI.Storage(
            path_model=f"{path_scratch}/py_rf_param_effects_{path_suffix}", force_start=True
        ),
    )
    srmi.run()
    return srmi


def _collect(srmi):
    import narwhals as nw

    return nw.from_native(srmi.implicates[0].df).lazy().collect().to_native()


#   ============================================================
#   1) cv_folds
#   ============================================================
logger.info("=== cv_folds ===")

set_seed(20260910)
rng1 = RandomNumberGenerator()
n1 = 1500
x1_c = rng1.normal(size=n1)
y_c = 2.0 * x1_c + rng1.normal(scale=3.0, size=n1)
df_c = pl.DataFrame(dict(idx=range(n1), x1=x1_c, y=y_c))
miss_c = rng1.random(n1) < 0.2
df_c = df_c.with_columns(
    pl.when(pl.Series(miss_c)).then(None).otherwise(pl.col("y")).alias("y")
)
#   Deliberately overfittable (deep, unregularized trees) so in-sample vs.
#       out-of-fold predictions are guaranteed to diverge
overfit_rf_params = dict(n_estimators=50, max_depth=None, min_samples_leaf=1)

v_cv_off = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.RandomForest,
    parameters=Parameters.RandomForest(
        parameters=overfit_rf_params, error=Parameters.ErrorDraw.pmm, cv_folds=0
    ),
)
srmi_cv_off = _build_and_run(df_c, v_cv_off, "cv_off")
assert "cv_folds=" not in read_variable_log(srmi_cv_off, "y")

v_cv_on = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.RandomForest,
    parameters=Parameters.RandomForest(
        parameters=overfit_rf_params, error=Parameters.ErrorDraw.pmm, cv_folds=5
    ),
)
srmi_cv_on = _build_and_run(df_c, v_cv_on, "cv_on")
assert "cv_folds=5: predictions from 5 fold models" in read_variable_log(
    srmi_cv_on, "y"
)

y_off = _collect(srmi_cv_off).filter(pl.Series(miss_c))["y"]
y_on = _collect(srmi_cv_on).filter(pl.Series(miss_c))["y"]
n_diff = (y_off != y_on).sum()
assert n_diff > 0, "cv_folds=5 should change the donor pool prediction vs. cv_folds=0"
logger.info("cv_folds: PASSED")


#   ============================================================
#   1b) oob_score (default on): donors match on out-of-bag predictions
#   ============================================================
#   Fully grown trees reproduce each donor's own y in-sample, while
#       recipients get out-of-sample (shrunken) predictions - matching the
#       two pulls donors from the middle of the conditional distribution,
#       so in-sample imputations are too narrow. Out-of-bag matching
#       should restore the spread of the masked truth.
logger.info("=== oob_score ===")
OOB_LOG = "Donor pool prediction from out-of-bag predictions"

assert Parameters.RandomForest()["estimator"]().oob_score is True
assert Parameters.RandomForest(parameters={"bootstrap": False})["estimator"]().oob_score is False

v_oob_off = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.RandomForest,
    parameters=Parameters.RandomForest(parameters={**overfit_rf_params, "oob_score": False}),
)
srmi_oob_off = _build_and_run(df_c, v_oob_off, "oob_off")
assert OOB_LOG not in read_variable_log(srmi_oob_off, "y")
assert OOB_LOG in read_variable_log(srmi_cv_off, "y"), "oob_score should be on by default"
assert OOB_LOG not in read_variable_log(srmi_cv_on, "y"), "cv_folds should take precedence"

#   Behavior: skewed y on many covariate cells with few donors each (like
#       earnings on demographics) - in-sample matching imputes from the
#       middle of each conditional distribution, which for a right-skewed
#       y shifts imputations up. Out-of-bag stays within +-0.08 on the log
#       scale and in-sample above it - since the Dec 2026 forest defaults
#       by only ~0.03 (in-sample +0.004, out-of-bag -0.029 at this seed).
set_seed(20261215)
rng1b = RandomNumberGenerator()
n1b = 5000
x_1b = rng1b.integers(0, 20, size=(n1b, 3)).astype(float)
y_1b = np.exp(0.08 * x_1b.sum(axis=1) + rng1b.normal(size=n1b))
miss_1b = rng1b.random(n1b) < 0.3
df_1b = pl.DataFrame(
    dict(idx=range(n1b), x1=x_1b[:, 0], x2=x_1b[:, 1], x3=x_1b[:, 2], y=y_1b)
).with_columns(pl.when(pl.Series(miss_1b)).then(None).otherwise(pl.col("y")).alias("y"))


def _log_shift(oob_score):
    v = Variable(
        impute_var="y",
        model=["x1", "x2", "x3"],
        modeltype=Variable.ModelType.RandomForest,
        parameters=Parameters.RandomForest(parameters={"oob_score": oob_score}),
    )
    imputed = _collect(_build_and_run(df_1b, v, f"oob_{oob_score}")).filter(
        pl.Series(miss_1b)
    )["y"]
    return float(np.log(imputed.to_numpy()).mean() - np.log(y_1b[miss_1b]).mean())


shift_oob, shift_insample = _log_shift(True), _log_shift(False)
logger.info(f"mean log imputed - truth: oob {shift_oob:.3f}, in-sample {shift_insample:.3f}")
assert abs(shift_oob) < 0.08, shift_oob
assert shift_insample > shift_oob + 0.01, (shift_oob, shift_insample)
logger.info("oob_score: PASSED")


#   ============================================================
#   2) error: Random / pmm / leaf
#   ============================================================
logger.info("=== error: Random / pmm / leaf ===")

set_seed(20260910)
rng2 = RandomNumberGenerator()
n2 = 1500
x1_e = rng2.normal(size=n2)
y_e = 2.0 * x1_e + rng2.normal(scale=1.0, size=n2)
df_e = pl.DataFrame(dict(idx=range(n2), x1=x1_e, y=y_e))
miss_e = rng2.random(n2) < 0.2
observed_e_values = set(df_e.filter(~pl.Series(miss_e))["y"].to_list())
df_e = df_e.with_columns(
    pl.when(pl.Series(miss_e)).then(None).otherwise(pl.col("y")).alias("y")
)

v_pmm = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.RandomForest,
    parameters=Parameters.RandomForest(error=Parameters.ErrorDraw.pmm),
)
srmi_pmm = _build_and_run(df_e, v_pmm, "error_pmm")
assert "error=pmm:" in read_variable_log(srmi_pmm, "y")
imputed_pmm = _collect(srmi_pmm).filter(pl.Series(miss_e))["y"].to_list()
assert all(v in observed_e_values for v in imputed_pmm)

v_random = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.RandomForest,
    parameters=Parameters.RandomForest(error=Parameters.ErrorDraw.Random),
)
srmi_random = _build_and_run(df_e, v_random, "error_random")
assert "error=Random:" in read_variable_log(srmi_random, "y")
imputed_random = _collect(srmi_random).filter(pl.Series(miss_e))["y"].to_list()
n_exact = sum(1 for v in imputed_random if v in observed_e_values)
assert n_exact < len(imputed_random) * 0.2

v_leaf = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.RandomForest,
    parameters=Parameters.RandomForest(error=Parameters.ErrorDraw.leaf),
)
srmi_leaf = _build_and_run(df_e, v_leaf, "error_leaf")
log_leaf = read_variable_log(srmi_leaf, "y")
assert "Extracting leaf indices" in log_leaf, (
    "error=leaf should log that it's extracting tree leaf indices for donor matching"
)
imputed_leaf = _collect(srmi_leaf).filter(pl.Series(miss_e))["y"].to_list()
assert all(v in observed_e_values for v in imputed_leaf), (
    "error=leaf should also only ever donate real observed values (leaf co-occurrence "
    "matching, not a predicted value)"
)
logger.info("error: Random / pmm / leaf - PASSED")


#   2b) leaf + donate_by, recipients that share no leaf with any donor in
#       their group: group c's 6 donors sit at x1 ~ 2.75 and its 3
#       recipients at x1 ~ -3, with group a's donors in between, so no tree
#       puts them in a leaf together. They fall back to pmm within c (all 6
#       of its donors, fewer than knearest) instead of staying null.
logger.info("=== leaf + donate_by: no shared leaf falls back to pmm ===")
set_seed(20261205)
rng2b = RandomNumberGenerator()
n2b = 1500
x1_2b = rng2b.normal(size=n2b)
x1_2b[:6] = rng2b.uniform(2.5, 3.0, size=6)
x1_2b[6:9] = rng2b.uniform(-3.2, -2.8, size=3)
df_2b = pl.DataFrame(
    dict(
        idx=range(n2b),
        x1=x1_2b,
        group=np.where(np.arange(n2b) < 9, "c", "a"),
        y=2.0 * x1_2b + rng2b.normal(size=n2b),
    )
)
c_donor_values = set(df_2b["y"][:6].to_list())
miss_2b = (pl.col("idx").is_between(6, 8)) | (
    (pl.col("idx") >= 9) & (pl.col("x1") > 1.0)
)
df_2b = df_2b.with_columns(pl.when(miss_2b).then(None).otherwise(pl.col("y")).alias("y"))
v_leaf_by = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.RandomForest,
    parameters=Parameters.RandomForest(
        parameters={"n_estimators": 50},
        error=Parameters.ErrorDraw.leaf,
        parameters_pmm=Parameters.pmm(donate_by="group"),
    ),
)
srmi_leaf_by = _build_and_run(df_2b, v_leaf_by, "leaf_no_shared_leaf")
log_leaf_by = read_variable_log(srmi_leaf_by, "y")
assert "3 recipient(s) shared no leaf with any donor" in log_leaf_by, log_leaf_by[-2000:]
out_2b = _collect(srmi_leaf_by)
assert out_2b["y"].null_count() == 0
c_imputed = out_2b.filter(pl.col("idx").is_between(6, 8))["y"].to_list()
assert set(c_imputed) <= c_donor_values, (c_imputed, c_donor_values)
logger.info("leaf + donate_by fallback - PASSED")


#   ============================================================
#   3) group_levels/group_shrinkage_k
#   ============================================================
logger.info("=== group_levels ===")

set_seed(20260910)
rng3 = RandomNumberGenerator()
n3 = 2000
group = rng3.choice(["a", "b"], size=n3)
group_offset = np.where(group == "a", 50.0, -50.0)
x1_g = rng3.normal(size=n3)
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
    modeltype=Variable.ModelType.RandomForest,
    parameters=Parameters.RandomForest(error=Parameters.ErrorDraw.Random),
)
srmi_no_group = _build_and_run(df_g, v_no_group, "no_group_levels")
mae_no_group = _mae_vs_group_truth(srmi_no_group)

v_group = Variable(
    impute_var="y",
    model=["x1"],
    modeltype=Variable.ModelType.RandomForest,
    parameters=Parameters.RandomForest(
        error=Parameters.ErrorDraw.Random, group_levels=["group"], group_shrinkage_k=1.0
    ),
)
srmi_group = _build_and_run(df_g, v_group, "group_levels")
mae_group = _mae_vs_group_truth(srmi_group)
#   RandomForest's own prediction noise (unlike OLS's smooth fit) dilutes
#       the shrinkage effect somewhat - 0.85 is still a clearly-meaningful
#       improvement, just not as tight a bound as the OLS/Regression version
assert mae_group < mae_no_group * 0.85, (
    f"group_levels should pull predictions much closer to each group's own mean - "
    f"MAE with ({mae_group:.2f}) wasn't meaningfully better than without ({mae_no_group:.2f})"
)
logger.info(f"group_levels: MAE {mae_no_group:.2f} -> {mae_group:.2f} - PASSED")


#   ============================================================
#   4) No native categorical handling - documented limitation. A raw
#      string predictor via list-form should fail; the documented
#      workaround (a formula with C(...)) should work.
#   ============================================================
logger.info("=== RandomForest has no native categorical handling (documented limitation) ===")

set_seed(20260910)
rng4 = RandomNumberGenerator()
n4 = 1000
cat_levels = {"a": 0.0, "b": 5.0, "c": -5.0}
cat = rng4.choice(list(cat_levels.keys()), size=n4)
x1_cat = rng4.normal(size=n4)
y_cat = x1_cat + np.array([cat_levels[c] for c in cat]) + rng4.normal(scale=1.0, size=n4)
df_cat = pl.DataFrame(dict(idx=range(n4), x1=x1_cat, cat=cat, y=y_cat))
miss_cat = rng4.random(n4) < 0.2
df_cat = df_cat.with_columns(
    pl.when(pl.Series(miss_cat)).then(None).otherwise(pl.col("y")).alias("y")
)

v_cat_list_form = Variable(
    impute_var="y",
    model=["x1", "cat"],
    modeltype=Variable.ModelType.RandomForest,
    parameters=Parameters.RandomForest(error=Parameters.ErrorDraw.pmm),
)
try:
    _build_and_run(df_cat, v_cat_list_form, "cat_list_form_crash")
    raise AssertionError(
        "expected a raw string predictor via list-form to fail for RandomForest "
        "(no native categorical handling) - if this now works, the documented "
        "limitation may have changed and this test should be updated"
    )
except AssertionError:
    raise
except Exception as e:
    logger.info(f"Correctly rejected (no native categorical handling): {type(e).__name__}: {e}")

v_cat_formula_form = Variable(
    impute_var="y",
    model="~1+x1+C(cat)",
    modeltype=Variable.ModelType.RandomForest,
    parameters=Parameters.RandomForest(error=Parameters.ErrorDraw.pmm),
)
srmi_cat_formula = _build_and_run(df_cat, v_cat_formula_form, "cat_formula_form")
logger.info("RandomForest categorical limitation: PASSED (crashes raw, works via C(...))")

logger.info("randomforest_parameter_effects.py: all checks passed")
