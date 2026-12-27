"""
survey_kit.imputation.evaluation - missingness generators and scoring.

Checks:
  Missingness
    - expected rate is exact; realized rate within Monte Carlo error
    - MCAR / strength=0 give constant probabilities
    - score direction, sign flip, and scale invariance (standardized)
    - polars and narwhals score expressions agree
    - null score values raise
    - apply() nulls exactly the masked rows, only in the named columns,
      and keeps the input backend (eager/lazy, native/narwhals)
    - seeds reproduce
  score()
    - exact arithmetic on a hand-computed case
    - nominal coverage / se_ratio ~1 with correct SEs; ~68% coverage with
      SEs half as large; t critical values used when df is given
    - group_by keeps configurations separate; missing truth raises
  end to end
    - SRMI -> mi_ses_from_function -> MultipleImputation.to_long(), and
      StatCalculator.to_long(), line up with truth by key and score
"""

import narwhals as nw
import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
from scipy.stats import norm, t as t_dist

from survey_kit import config, logger
from survey_kit.imputation.evaluation import Missingness, score, summarize_scores
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.statistics.bootstrap import bayes_bootstrap
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.random import RandomNumberGenerator, generate_seed, set_seed

failures: list[str] = []


def check(case: str, cond: bool, message: str):
    if not cond:
        failures.append(f"[{case}] {message}")
        logger.error(f"[{case}] FAIL: {message}")
    else:
        logger.info(f"[{case}] ok: {message}")


set_seed(20261214)
rng = RandomNumberGenerator()

n = 20_000
x = rng.normal(size=n)
df = pl.DataFrame(
    dict(id=np.arange(n), x=x, y=2 * x + rng.normal(size=n), other=rng.normal(size=n))
)

# ---------------------------------------------------------------------------
#   Missingness
# ---------------------------------------------------------------------------
rate = 0.3

mcar = Missingness.MCAR(rate=rate)
p = mcar.probabilities(df)
check("mcar", np.allclose(p, rate), "probabilities all equal rate")
check("mcar", mcar.kind is Missingness.Kind.MCAR, "kind is MCAR")

mar = Missingness.MAR(rate=rate, score=nw.col("x") ** 2, strength=1.5)
p = mar.probabilities(df)
check("mar", abs(p.mean() - rate) < 1e-10, f"mean probability {p.mean():.12f} == rate")
check("mar", np.corrcoef(p, x**2)[0, 1] > 0.5, "probability increases with score")

mask = mar.draw(df, seed=11)
mc_se = np.sqrt(rate * (1 - rate) / n)
check(
    "mar",
    abs(mask.mean() - rate) < 4 * mc_se,
    f"realized rate {mask.mean():.4f} within 4 MC SE of {rate}",
)
check("mar", np.array_equal(mask, mar.draw(df, seed=11)), "same seed, same draw")
check("mar", not np.array_equal(mask, mar.draw(df, seed=12)), "different seed, different draw")

p_neg = Missingness.MAR(rate=rate, score=nw.col("x") ** 2, strength=-1.5).probabilities(df)
check("mar", np.corrcoef(p_neg, x**2)[0, 1] < -0.5, "negative strength reverses direction")

p_scaled = Missingness.MAR(
    rate=rate, score=1000 * nw.col("x") ** 2 + 7, strength=1.5
).probabilities(df)
check("mar", np.allclose(p, p_scaled), "score scale/shift invariant")

p_polars = Missingness.MAR(rate=rate, score=pl.col("x") ** 2, strength=1.5).probabilities(df)
check("mar", np.allclose(p, p_polars), "polars and narwhals expressions agree")

zero = Missingness(rate=rate, score=nw.col("x"), strength=0)
check("strength0", zero.kind is Missingness.Kind.MCAR, "strength=0 is labeled MCAR")
check("strength0", np.allclose(zero.probabilities(df), rate), "strength=0 is constant")

mnar = Missingness.MNAR(rate=0.1, score=nw.col("y").rank(), name="self_mask")
check("mnar", mnar.kind is Missingness.Kind.MNAR and mnar.name == "self_mask", "label kept")
p = mnar.probabilities(df)
check("mnar", abs(p.mean() - 0.1) < 1e-10, "extreme rate still solved exactly")

try:
    Missingness.MAR(rate=rate, score=nw.col("x")).probabilities(
        df.with_columns(pl.when(pl.col("id") == 5).then(None).otherwise(pl.col("x")).alias("x"))
    )
    check("nulls", False, "null score raised")
except ValueError:
    check("nulls", True, "null score raised")

for bad_rate in [0, 1, 1.2]:
    try:
        Missingness.MCAR(rate=bad_rate)
        check("rate", False, f"rate={bad_rate} raised")
    except ValueError:
        check("rate", True, f"rate={bad_rate} raised")

#   apply(): which rows, which columns, which backend
df_out, mask = mar.apply(df, columns=["y", "other"], seed=21)
check("apply", isinstance(df_out, pl.DataFrame), "eager polars in, eager polars out")
check(
    "apply",
    np.array_equal(df_out["y"].is_null().to_numpy(), mask)
    and np.array_equal(df_out["other"].is_null().to_numpy(), mask),
    "named columns null exactly on mask",
)
check("apply", df_out["x"].null_count() == 0 and df_out["id"].null_count() == 0, "other columns untouched")
kept = ~mask
check("apply", np.array_equal(df_out["y"].to_numpy()[kept], df["y"].to_numpy()[kept]), "unmasked values unchanged")

df_lazy_out, mask_lazy = mar.apply(df.lazy(), columns="y", seed=21)
check("apply", isinstance(df_lazy_out, pl.LazyFrame), "lazy polars in, lazy polars out")
check("apply", np.array_equal(mask, mask_lazy), "lazy input gives same draw for same seed")

df_nw_out, _ = mar.apply(nw.from_native(df), columns="y", mask=mask)
check("apply", isinstance(df_nw_out, (nw.DataFrame, nw.LazyFrame)), "narwhals in, narwhals out")
check(
    "apply",
    np.array_equal(df_nw_out.lazy().collect()["y"].is_null().to_numpy(), mask),
    "precomputed mask applied",
)

# ---------------------------------------------------------------------------
#   score(): exact arithmetic
# ---------------------------------------------------------------------------
df_truth = pl.DataFrame(dict(Variable=["a"], Statistic=["mean"], estimate=[2.0]))
df_res = pl.DataFrame(
    dict(
        Variable=["a"] * 3,
        Statistic=["mean"] * 3,
        estimate=[1.0, 2.0, 3.0],
        se=[1.0, 1.0, 1.0],
        df=[None, None, None],
        fmi=[0.1, 0.2, 0.3],
    ),
    schema_overrides=dict(df=pl.Float64),
)
s = score(df_res, df_truth).row(0, named=True)
z = norm.ppf(0.975)
check("exact", s["n_reps"] == 3 and s["truth"] == 2.0, "n_reps and truth")
check("exact", abs(s["bias"]) < 1e-12 and abs(s["emp_sd"] - 1) < 1e-12, "bias 0, emp_sd 1")
check("exact", abs(s["rmse"] - np.sqrt(2 / 3)) < 1e-12, "rmse sqrt(2/3)")
check("exact", abs(s["se_ratio"] - 1) < 1e-12, "se_ratio 1")
check("exact", abs(s["coverage"] - 1) < 1e-12, "|error|<=1 < 1.96 -> all covered")
check("exact", abs(s["mean_ci_width"] - 2 * z) < 1e-12, "normal critical value without df")
check("exact", abs(s["mean_fmi"] - 0.2) < 1e-12, "mean fmi")
check("exact", abs(s["relative_bias"]) < 1e-12, "relative bias")

s_t = score(df_res.with_columns(pl.lit(4.0).alias("df")), df_truth).row(0, named=True)
check(
    "exact",
    abs(s_t["mean_ci_width"] - 2 * t_dist.ppf(0.975, 4)) < 1e-12,
    "t critical value with df=4",
)

s_const = score(
    df_res.with_columns(pl.lit(2.5).alias("estimate")), df_truth
).row(0, named=True)
check(
    "exact",
    s_const["emp_sd"] == 0
    and s_const["standardized_bias"] is None
    and s_const["se_ratio"] is None,
    "estimate that never varies: standardized_bias/se_ratio null, not NaN",
)

# ---------------------------------------------------------------------------
#   score(): coverage calibration on simulated estimators
# ---------------------------------------------------------------------------
n_reps = 4_000
truth_value = 10.0
sd = 2.0
draws = truth_value + sd * rng.normal(size=n_reps)
df_res = pl.concat(
    [
        pl.DataFrame(
            dict(
                method=name,
                Variable="a",
                Statistic="mean",
                estimate=draws,
                se=se,
                df=None,
                fmi=None,
            ),
            schema_overrides=dict(df=pl.Float64, fmi=pl.Float64),
        )
        for name, se in [("right", sd), ("overconfident", sd / 2)]
    ]
)
df_truth = pl.DataFrame(dict(Variable=["a"], Statistic=["mean"], estimate=[truth_value]))
scores = score(df_res, df_truth, group_by=["method"])
right = scores.filter(pl.col("method") == "right").row(0, named=True)
over = scores.filter(pl.col("method") == "overconfident").row(0, named=True)
mc = np.sqrt(0.95 * 0.05 / n_reps)
check("coverage", abs(right["coverage"] - 0.95) < 4 * mc, f"correct SE coverage {right['coverage']:.3f} ~ 0.95")
check("coverage", abs(right["se_ratio"] - 1) < 0.05, f"correct SE se_ratio {right['se_ratio']:.3f} ~ 1")
expected_over = 2 * norm.cdf(z / 2) - 1
check(
    "coverage",
    abs(over["coverage"] - expected_over) < 4 * np.sqrt(expected_over * (1 - expected_over) / n_reps),
    f"half SE coverage {over['coverage']:.3f} ~ {expected_over:.3f}",
)
check("coverage", abs(right["standardized_bias"]) < 4 / np.sqrt(n_reps), "unbiased")

summary = summarize_scores(scores, group_by=["method"])
check("summary", summary.height == 2 and summary["n_estimands"].to_list() == [1, 1], "one row per method")

try:
    score(df_res, df_truth.with_columns(pl.lit("b").alias("Variable")), group_by=["method"])
    check("truth", False, "missing truth raised")
except ValueError:
    check("truth", True, "missing truth raised")


def same_to_rounding(a, b):
    try:
        assert_frame_equal(a, b, rel_tol=1e-9, abs_tol=1e-9)
    except AssertionError:
        return False
    return True


df_extra = df_res.head(5).with_columns(pl.lit("undefined_in_population").alias("Variable"))
dropped = score(pl.concat([df_res, df_extra]), df_truth, group_by=["method"], missing_truth="drop")
check(
    "truth",
    same_to_rounding(dropped, scores),
    "missing_truth='drop' drops unmatched rows and leaves the rest unchanged",
)

# ---------------------------------------------------------------------------
#   End to end: SRMI + MI statistics line up with truth by key
# ---------------------------------------------------------------------------
n_pop = 600
g = rng.integers(0, 3, n_pop)
xe = rng.normal(size=n_pop)
has = rng.normal(size=n_pop) + 0.8 * xe > 0
amount = np.where(has, np.exp(9 + 0.5 * xe + 0.5 * rng.normal(size=n_pop)), 0.0)
df_pop = pl.DataFrame(dict(id=np.arange(n_pop), x=xe, g=g, amount=amount))

stats = Statistics(stats=["mean", "mean|not0", "q50|not0"], columns=["amount"])
by = {"g": ["g"]}
truth = StatCalculator(df_pop, statistics=stats, by=by, display=False).to_long()
check("e2e", truth.height == 9 and truth["se"].null_count() == 9, "truth: 3 groups x 3 stats, no se")

n_boot = 20
#   Unweighted design: base weight w_0 is 1, only w_1..w_R are Bayesian
#       bootstrap draws (initial_weight_index=0 would make w_0 a random
#       draw too, and the point estimate would be weighted by noise)
df_weights = bayes_bootstrap(
    n_rows=n_pop,
    n_draws=n_boot,
    seed=generate_seed(),
    prefix="w_",
    initial_weight_index=1,
).with_columns(pl.lit(1.0).alias("w_0"), pl.Series("id", np.arange(n_pop)))
replicates = Replicates(weight_stub="w_", n_replicates=n_boot, bootstrap=True)

df_missing, _ = Missingness.MAR(rate=0.3, score=nw.col("x"), strength=1).apply(
    df_pop, columns="amount", seed=31
)
df_missing, variables = Variable.two_part(
    df=df_missing,
    impute_var="amount",
    model=["x", "g"],
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(),
)
srmi = SRMI(
    df=df_missing,
    variables=variables,
    replication=SRMI.Replication(n_implicates=2, n_iterations=1),
    parallel=SRMI.Parallel(enabled=False),
    bootstrap=SRMI.Bootstrap(enabled=True),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/py_imputation_evaluation",
        force_start=True,
    ),
)
srmi.run()

mi = mi_ses_from_function(
    delegate=StatCalculator,
    df_implicates=srmi.df_implicates,
    df_noimputes=df_weights,
    index=["id"],
    arguments=dict(statistics=stats, replicates=replicates, by=by, display=False),
    join_on=["Variable"],
    round_output=False,
)
mi_results = mi.to_long().with_columns(pl.lit("pmm").alias("method"))
check(
    "e2e",
    mi_results.height == 9
    and mi_results.select(["estimate", "se", "df", "fmi"]).null_count().sum_horizontal().item() == 0,
    "MultipleImputation.to_long(): 9 estimands with estimate, se, df, fmi",
)

complete = StatCalculator(
    df_pop.join(df_weights, on="id"),
    statistics=stats,
    replicates=replicates,
    by=by,
    display=False,
).to_long().with_columns(pl.lit("complete_data").alias("method"))
check(
    "e2e",
    complete["se"].null_count() == 0 and "df" not in complete.columns,
    "StatCalculator.to_long(): se present, no df/fmi",
)
check("e2e", truth["se"].null_count() == truth.height, "no replicates: se all null")

scores = score(pl.concat([mi_results, complete], how="diagonal"), truth, group_by=["method"])
check("e2e", scores.height == 18 and (scores["n_reps"] == 1).all(), "every result matched truth")
check(
    "e2e",
    scores.filter(pl.col("method") == "complete_data")["bias"].abs().max() < 1e-6,
    "complete data on the population reproduces truth",
)

# ---------------------------------------------------------------------------
logger.info("========== SUMMARY ==========")
if failures:
    for f in failures:
        logger.error(f)
    raise AssertionError(f"{len(failures)} imputation_evaluation check(s) failed")
logger.info("all imputation_evaluation checks passed")
