"""
n_iterations: the default of 10, and "auto"/SRMI.Convergence (run until the
implicates' chains have mixed, by R-hat):
  1. the calibrated R-hat limit: the vectorized R-hat matches rhat(), and
     perfectly mixed chains pass the calibrated check at about 1 - alpha
  2. an easy model stops early, at a check point, with every implicate
     complete and its finalize hooks run exactly once
  3. a model whose chains don't mix (two near-duplicate variables missing
     together, each imputed from the other) runs to max_iterations
  4. a fixed rhat_limit, 1 implicate, save/load, and input validation
  5. seeds saved with each step's progress: a run extended in blocks, or
     loaded and extended, imputes exactly what a straight run does
  6. drift: the chains' shared trend
  7. SRMI.extend() on a finished run with a finalize hook
"""

import numpy as np
import polars as pl

from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities import convergence_diagnostics as cd
from survey_kit.utilities.random import RandomData, RandomNumberGenerator, set_seed
from survey_kit import config, logger

path_scratch = config.path_temp_files
set_seed(20261206)

#   1) Calibration
logger.info("=== 1) calibrated limit ===")
rng = RandomNumberGenerator()
for n in (5, 6, 11):
    x = rng.standard_normal((40, n, 5))
    folded = np.abs(x - np.median(x.reshape(40, -1), axis=1)[:, None, None])
    v = np.maximum(
        cd._rhat_basic_vectorized(cd._z_scale_vectorized(cd._split_chains_vectorized(x))),
        cd._rhat_basic_vectorized(
            cd._z_scale_vectorized(cd._split_chains_vectorized(folded))
        ),
    )
    scalar = np.array([cd.rhat(x[i]) for i in range(40)])
    assert np.allclose(v, scalar), (n, np.abs(v - scalar).max())

#   Perfectly mixed chains, 8 statistics at once: all under the calibrated
#       limit about 95% of the time
limit = cd.calibrated_rhat_limit(n_draws=10, n_chains=5, n_tests=8, alpha=0.05, rng=rng)
fresh = cd.rhat_null_draws(10, 5, 8 * 4000, rng).reshape(4000, 8)
coverage = float((fresh.max(axis=1) < limit).mean())
logger.info(f"limit {limit:.3f}, coverage {coverage:.3f} (0.95 targeted)")
assert 0.93 < coverage < 0.97, coverage
#   ...and a fixed 1.1 fails perfectly mixed chains most of the time here
assert float((fresh.max(axis=1) < 1.1).mean()) < 0.5


def _data(noise, joint, seed):
    """x1, x2 = z + noise; missing more often when y is high (MAR)."""
    d = (
        RandomData(n_rows=1500, seed=seed)
        .np_distribution("z", "normal")
        .np_distribution("e1", "normal")
        .np_distribution("e2", "normal")
        .np_distribution("ey", "normal")
        .float("u1", 0, 1)
        .float("u2", 0, 1)
        .to_df(compress=False)
        .with_columns(
            x1=pl.col("z") + noise * pl.col("e1"),
            x2=pl.col("z") + noise * pl.col("e2"),
        )
        .with_columns(y=pl.col("x1") + pl.col("x2") + pl.col("ey"))
    )
    m1 = (pl.col("u1") < 0.4) & (pl.col("y") > -1)
    m2 = (pl.col("u1") if joint else pl.col("u2")) < 0.4
    m2 = m2 & (pl.col("y") > -1)
    return d.select(
        "y",
        pl.when(m1).then(None).otherwise(pl.col("x1")).alias("x1"),
        pl.when(m2).then(None).otherwise(pl.col("x2")).alias("x2"),
    )


def _variables(finalize=None):
    return [
        Variable(
            impute_var=v,
            model=[other, "y"],
            modeltype=Variable.ModelType.Regression,
            parameters=Parameters.Regression(),
            transforms=(
                Variable.Transforms(post_finalize=finalize)
                if finalize is not None and v == "x2"
                else None
            ),
        )
        for v, other in (("x1", "x2"), ("x2", "x1"))
    ]


def _run(df, n_iterations, name, n_implicates=5, finalize=None):
    srmi = SRMI(
        df=df,
        variables=_variables(finalize),
        replication=SRMI.Replication(
            n_implicates=n_implicates, n_iterations=n_iterations, seed=4
        ),
        parallel=SRMI.Parallel(enabled=False),
        bootstrap=SRMI.Bootstrap(enabled=True),
        storage=SRMI.Storage(
            path_model=f"{path_scratch}/py_srmi_convergence_{name}", force_start=True
        ),
    )
    srmi.run()
    return srmi


def _chain_lengths(srmi):
    return {len(impi.chain_mean["x1"]) for impi in srmi.implicates}


#   Default
assert SRMI.Replication().n_iterations == 10
assert SRMI.Replication().convergence is None

#   2) Easy model, "auto": stops at a check point before the maximum;
#       finalize hook (y + 1000) runs exactly once
logger.info("=== 2) auto, easy model ===")
df_easy = _data(noise=1.0, joint=False, seed=1)
srmi = _run(df_easy, "auto", "easy", finalize=(pl.col("y") + 1000).alias("y"))
n_it = srmi.replication.n_iterations
logger.info(f"easy model stopped at iteration {n_it}")
assert srmi.complete
assert srmi.replication.iterations_final
assert 10 <= n_it < 50 and (n_it - 10) % 5 == 0, n_it
assert _chain_lengths(srmi) == {n_it}
assert bool(srmi.df_convergence_checks.filter(pl.col("iteration") == n_it)["passed"].all())
out = srmi.df_implicates[0].lazy().collect()
assert out["x1"].null_count() == 0 and out["x2"].null_count() == 0
assert np.allclose(out["y"].to_numpy(), df_easy["y"].to_numpy() + 1000), (
    "post_finalize should run exactly once"
)
#   SRMI.convergence() still works on the result
assert srmi.convergence().height > 0

#   save()/load(): the Convergence settings and final count survive
srmi_loaded = SRMI.load(f"{path_scratch}/py_srmi_convergence_easy")
assert isinstance(srmi_loaded.replication.convergence, SRMI.Convergence)
assert srmi_loaded.replication.n_iterations == n_it
assert srmi_loaded.replication.iterations_final
assert srmi_loaded.complete

#   3) Chains that don't mix: runs to max_iterations, then completes
logger.info("=== 3) non-mixing model ===")
df_slow = _data(noise=0.1, joint=True, seed=2)
srmi = _run(
    df_slow,
    SRMI.Convergence(min_iterations=10, max_iterations=20),
    "slow",
    finalize=(pl.col("y") + 1000).alias("y"),
)
assert srmi.replication.n_iterations == 20, srmi.replication.n_iterations
assert srmi.complete
assert _chain_lengths(srmi) == {20}
checks = srmi.df_convergence_checks
assert sorted(checks["iteration"].unique().to_list()) == [10, 15, 20]
assert not checks.filter(pl.col("iteration") == 20)["passed"].all()
out = srmi.df_implicates[0].lazy().collect()
assert np.allclose(out["y"].to_numpy(), df_slow["y"].to_numpy() + 1000)

#   4) A fixed limit no real run can meet runs to the maximum; 1 implicate
#       runs min_iterations; fixed n_iterations unchanged
logger.info("=== 4) fixed limit, one implicate, validation ===")
srmi = _run(
    df_easy,
    SRMI.Convergence(min_iterations=8, max_iterations=12, rhat_limit=1.000001, check_every=2),
    "strict",
)
assert srmi.replication.n_iterations == 12 and srmi.complete
assert sorted(srmi.df_convergence_checks["iteration"].unique().to_list()) == [8, 10, 12]

srmi = _run(df_easy, "auto", "one_implicate", n_implicates=1)
assert srmi.replication.n_iterations == 10 and srmi.complete
#   ...with a run-level warning in SRMI.warnings(), also after a load
for srmi_w in (srmi, SRMI.load(f"{path_scratch}/py_srmi_convergence_one_implicate")):
    df_w = srmi_w.warnings()
    assert df_w.filter(pl.col("message").str.contains("needs at least 2 implicates")).height == 1
    assert df_w["implicate"].null_count() == df_w.height, df_w
assert _chain_lengths(srmi) == {10}

srmi = _run(df_easy, 3, "fixed")
assert srmi.replication.n_iterations == 3 and srmi.complete
assert srmi.df_convergence_checks is None

for bad in (
    dict(min_iterations=5),
    dict(min_iterations=20, max_iterations=10),
    dict(rhat_limit=0.9),
    dict(rhat_limit="loose"),
    dict(check_every=0),
):
    try:
        SRMI.Convergence(**bad)
        raise AssertionError(f"SRMI.Convergence({bad}) should raise")
    except ValueError:
        pass
try:
    SRMI.Replication(n_iterations="forever")
    raise AssertionError('n_iterations="forever" should raise')
except ValueError:
    pass
assert SRMI.Replication().with_n_iterations("auto").convergence is not None

#   5) Seeds: each step's seed is set and saved with its progress, so a run
#       that stops and resumes continues the same random stream - an "auto"
#       run extended in blocks to 12, and a fixed run of 8 loaded and extended
#       to 12, both impute exactly what a straight fixed run of 12 does
logger.info("=== 5) resumed runs reproduce straight runs ===")


def _imputed(srmi):
    return [
        impi.df.lazy().collect().select("x1", "x2") if hasattr(impi.df, "lazy") else impi.df
        for impi in srmi.implicates
    ]


set_seed(77)
straight = _imputed(_run(df_easy, 12, "seed_straight", n_implicates=3))
set_seed(77)
in_blocks = _imputed(
    _run(
        df_easy,
        SRMI.Convergence(
            min_iterations=8, max_iterations=12, rhat_limit=1.000001, check_every=2
        ),
        "seed_blocks",
        n_implicates=3,
    )
)
set_seed(77)
_run(df_easy, 8, "seed_resumed", n_implicates=3)
srmi_resumed = SRMI.load(f"{path_scratch}/py_srmi_convergence_seed_resumed")
srmi_resumed.extend(12)
resumed = _imputed(srmi_resumed)
for a, b, c in zip(straight, in_blocks, resumed):
    assert a.equals(b), "auto run in blocks should match a straight run"
    assert a.equals(c), "a loaded-and-extended run should match a straight run"

#   6) drift: the chains' shared trend, in between-chain sds
logger.info("=== 6) drift ===")
n, m = 5, 5
t = np.arange(n, dtype=float)[:, None]
noise = 0.5 * rng.standard_normal((n, m))
#   Parallel trend of 1 per iteration: a change of 4 over between-chain sd ~0.5
assert 5 < cd.drift(t + noise) < 15, cd.drift(t + noise)
assert cd.drift(-t + noise) < -5
#   Opposite trends cancel; too few iterations or chains, or a NaN, give NaN
assert abs(cd.drift(t * np.array([1, -1, 1, -1, 0]) + noise)) < 2
assert np.isnan(cd.drift(noise[:2])) and np.isnan(cd.drift(noise[:, :1]))
assert np.isnan(cd.drift(np.where(t == 2, np.nan, noise)))
#   Pure noise: centered on 0, sd about (n - 1) / sqrt(m * n (n^2 - 1) / 12)
null = np.array([cd.drift(rng.standard_normal((n, m))) for _ in range(4000)])
expected_sd = (n - 1) / np.sqrt(m * n * (n**2 - 1) / 12)
logger.info(f"null drift: mean {null.mean():.3f}, sd {null.std():.3f} (~{expected_sd:.3f})")
assert abs(null.mean()) < 0.05 and 0.8 * expected_sd < null.std() < 1.4 * expected_sd

#   In SRMI.convergence() and the convergence check: NaN until the
#       second-half window has 3 iterations (iteration 5)
srmi = _run(df_easy, 10, "drift", n_implicates=3)
table = srmi.convergence()
assert "drift" in table.columns
assert table.filter(pl.col(".it") <= 4)["drift"].is_nan().all()
last = table.filter(pl.col(".it") == 10)
logger.info(f"easy model, drift at iteration 10:\n{last}")
assert last["drift"].is_finite().all() and (last["drift"].abs() < 4).all()
assert srmi.convergence(diagnostic="drift").columns == [".it", "vrb", "drift"]

#   7) SRMI.extend() on a finished run, in memory, with a finalize hook
#       (y + 1000): the same imputations as a straight run, and the hook's
#       effect applied once
logger.info("=== 7) extend ===")
finalize = (pl.col("y") + 1000).alias("y")
set_seed(78)
straight = _run(df_easy, 9, "extend_straight", n_implicates=3, finalize=finalize)
set_seed(78)
extended = _run(df_easy, 6, "extend", n_implicates=3, finalize=finalize)
extended.extend(9)
assert extended.complete and extended.replication.n_iterations == 9
assert _chain_lengths(extended) == {9}
for a, b in zip(_imputed(straight), _imputed(extended)):
    assert a.equals(b), "an extended run should match a straight run"
out = extended.df_implicates[0].lazy().collect()
assert np.allclose(out["y"].to_numpy(), df_easy["y"].to_numpy() + 1000)
for bad in (9, 5):
    try:
        extended.extend(bad)
        raise AssertionError(f"extend({bad}) should have been refused")
    except ValueError as e:
        assert "already has 9" in str(e), e

#   ...and a two-part variable, whose finalize hook drops the scratch y/n
#       the chain still needs
df_tp = df_easy.with_row_index("id").with_columns(
    amount=pl.when(pl.col("id") % 3 == 0)
    .then(None)
    .when(pl.col("y") < 0)
    .then(0.0)
    .otherwise(pl.col("y").exp())
)


def _run_two_part(n_iterations, name):
    df, variables = Variable.two_part(
        df=df_tp, impute_var="amount", model=["y"], parameters=Parameters.Regression()
    )
    srmi = SRMI(
        df=df,
        variables=variables,
        index=["id"],
        replication=SRMI.Replication(n_implicates=2, n_iterations=n_iterations, seed=5),
        parallel=SRMI.Parallel(enabled=False),
        bootstrap=SRMI.Bootstrap(enabled=True),
        storage=SRMI.Storage(path_model=f"{path_scratch}/py_srmi_convergence_{name}", force_start=True),
    )
    srmi.run()
    return srmi


set_seed(79)
straight = _run_two_part(5, "extend_tp_straight")
set_seed(79)
_run_two_part(3, "extend_tp")
extended = SRMI.load(f"{path_scratch}/py_srmi_convergence_extend_tp")
extended.extend(5)
for a, b in zip(straight.df_implicates, extended.df_implicates):
    a, b = a.lazy().collect(), b.lazy().collect()
    assert a.columns == b.columns, (a.columns, b.columns)
    assert a.select("id", "amount").equals(b.select("id", "amount"))
    assert b["amount"].null_count() == 0

logger.info("srmi_convergence tests passed")
