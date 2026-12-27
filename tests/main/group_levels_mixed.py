"""
group_levels as nested random intercepts (Impute._fit_group_intercepts,
imputation/utilities/random_intercepts.py):
  1. the estimator itself, on data with known variance components:
     maximum likelihood recovered (and identical to statsmodels' MixedLM,
     when statsmodels is installed), posterior draws with the posterior's
     spread, a fixed group_shrinkage_k honoured, and drawn variances that
     don't stick near an estimate on the boundary (a level with no effect)
  2. in SRMI, OLS: the intercepts track the true group effects in every
     iteration (they used to swing between ~0.15 and ~0.75 of it), and the
     imputed values carry the full group effect
  3. in SRMI, Logit: runs past iteration 1 (it used to crash) and the
     imputations reproduce the group pattern; and the Logit estimator
     (Polya-Gamma Gibbs) recovers a household-sized random intercept and
     slope, where PQL lost ~40% of the sd and a quarter of the slope
  4. two nested levels whose finer ids repeat across the coarser groups,
     and recipients in groups with no donors (drawn from the prior)
  5. leaf matching with group_levels: the matching forest sees the group
     intercept, so donations carry the recipient's group effect (plain
     leaf matching doesn't)
  6. missing group values, which are a group of their own, and an input
     error: Logit with group_levels and no polyagamma installed
  7. LightGBM with group_levels, against LightGBM without: continuous and
     binary-objective targets pick up the group effects (without them the
     imputations miss them); quantiles + group_levels is an error, a binary
     objective needs polyagamma, and simple_model() passes group_levels on
  8. small groups (households of 1-3) with a survey weight and the
     bootstrap on: the group effects are fit unweighted, so the household
     sd isn't overstated (with the row weights inside them, a Logit
     household sd of 0.7 came out ~2.1); the survey weight becomes a
     predictor
"""

import numpy as np
import polars as pl

from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.impute import Impute
from survey_kit.imputation.utilities.random_intercepts import (
    encode_nested_groups,
    fit_random_intercepts,
    fit_linear_mixed,
    logit_mixed_gibbs,
    RandomInterceptFit,
    draw_random_intercepts,
    _draw_v,
)
from survey_kit.utilities.random import RandomData, RandomNumberGenerator, set_seed
from survey_kit import config, logger

path_scratch = config.path_temp_files
set_seed(20261205)


def _nested_data(n_rows, n_states, n_counties, sd_state, sd_county, seed):
    """state -> county (county ids 0..n_counties-1 repeat in every state)."""
    df_state = (
        RandomData(n_rows=n_states, seed=seed)
        .np_distribution("u_state", "normal")
        .to_df(compress=False)
        .with_row_index("state")
        .with_columns(pl.col("state").cast(pl.Int64), pl.col("u_state") * sd_state)
    )
    df_county = (
        RandomData(n_rows=n_states * n_counties, seed=seed + 1)
        .np_distribution("u_county", "normal")
        .to_df(compress=False)
        .with_row_index("node")
        .with_columns(
            (pl.col("node") // n_counties).cast(pl.Int64).alias("state"),
            (pl.col("node") % n_counties).cast(pl.Int64).alias("county"),
            pl.col("node").cast(pl.Int64),
            pl.col("u_county") * sd_county,
        )
    )
    return (
        RandomData(n_rows=n_rows, seed=seed + 2)
        .integer("node", 0, n_states * n_counties - 1)
        .np_distribution("x", "normal")
        .np_distribution("e", "normal")
        .float("u_miss", 0, 1)
        .float("u_logistic", 0.0001, 0.9999)
        .to_df(compress=False)
        .with_columns(pl.col("node").cast(pl.Int64))
        .join(df_county, on="node", how="left")
        .join(df_state, on="state", how="left")
        .drop("node")
    )


#   1) The estimator on known variance components
logger.info("=== 1) estimator ===")
df = _nested_data(6000, 60, 8, sd_state=1.5, sd_county=0.7, seed=11)
#   x correlated with the state effect, so the fixed part and the
#       intercepts genuinely compete
x = df["x"].to_numpy() + 0.5 * df["u_state"].to_numpy()
y = 1.0 + 2.0 * x + (df["u_state"] + df["u_county"] + df["e"]).to_numpy()
groups = encode_nested_groups(
    df.select("state", "county"),
    df.head(0).select("state", "county"),
    ["state", "county"],
)
assert groups.n_nodes == [60, 480], groups.n_nodes
w = np.ones(df.height)
X = np.column_stack([np.ones(df.height), x])
beta, fit = fit_linear_mixed(groups, X, y, w)
assert fit.converged
logger.info(f"beta {beta}, sigma2 {fit.sigma2}, sigma2_e {fit.sigma2_e}")
assert np.allclose(beta, [1.0, 2.0], atol=0.25), beta
assert abs(fit.sigma2[0] - 1.5**2) < 0.8 and abs(fit.sigma2[1] - 0.49) < 0.12, (
    fit.sigma2
)
assert abs(fit.sigma2_e - 1.0) < 0.06, fit.sigma2_e

try:
    import statsmodels.formula.api as smf
except ImportError:
    smf = None
if smf is not None:
    pdf = (
        df.select("state", "county")
        .with_columns(sc=pl.format("{}_{}", "state", "county"))
        .with_columns(pl.Series("x", x), pl.Series("y", y))
        .to_pandas()
    )
    ref = smf.mixedlm(
        "y ~ x", pdf, groups="state", re_formula="1", vc_formula={"sc": "0 + C(sc)"}
    ).fit(reml=False)
    assert np.allclose(beta, np.asarray(ref.fe_params), atol=1e-3), (
        beta,
        ref.fe_params,
    )
    assert abs(fit.sigma2[0] - float(ref.cov_re.iloc[0, 0])) < 1e-2
    assert abs(fit.sigma2[1] - float(ref.vcomp[0])) < 1e-2
    assert abs(fit.sigma2_e - ref.scale) < 1e-3
    logger.info("matches statsmodels MixedLM (ML)")

#   Posterior draws: mean = posterior mean, variance = posterior variance
rng = RandomNumberGenerator()
r = y - X @ beta
draws = np.array(
    [_draw_v(groups, r, w / fit.sigma2_e, fit.sigma2, rng)[1] for _ in range(2000)]
)
assert np.max(np.abs(draws.mean(0) - fit.mean_v[1]) / np.sqrt(fit.var_v[1])) < 0.15
ratio = np.median(draws.var(0) / fit.var_v[1])
assert abs(ratio - 1) < 0.05, ratio

#   A fixed group_shrinkage_k holds every level's variance at sigma2_e / k
fit_k = fit_random_intercepts(groups, r, w, variance_ratio_k=4.0)
assert np.allclose(fit_k.sigma2, fit_k.sigma2_e / 4.0), (fit_k.sigma2, fit_k.sigma2_e)


#   SRMI helpers - record each fit's intercepts by group
recorded = []
recorded_sigma2 = []
_original_fit = Impute._fit_group_intercepts


def _recording_fit(self, *args, **kwargs):
    out = _original_fit(self, *args, **kwargs)
    recorded.append(out["df_group_intercepts"])
    recorded_sigma2.append(out["sigma2"])
    return out


Impute._fit_group_intercepts = _recording_fit


def _run(df_in, variable, name, n_iterations=4, bootstrap=False, weight=""):
    recorded.clear()
    recorded_sigma2.clear()
    srmi = SRMI(
        df=df_in,
        variables=[variable],
        defaults=SRMI.Defaults(weight=weight),
        replication=SRMI.Replication(n_implicates=1, n_iterations=n_iterations, seed=3),
        parallel=SRMI.Parallel(enabled=False),
        storage=SRMI.Storage(
            path_model=f"{path_scratch}/py_group_levels_{name}", force_start=True
        ),
        bootstrap=SRMI.Bootstrap(enabled=bootstrap),
    )
    srmi.run()
    return srmi.df_implicates[0].lazy().collect()


def _slope(a, b):
    return float(np.polyfit(np.asarray(b, float), np.asarray(a, float), 1)[0])


#   1b) A county level with no true effect: EM converges to 0, and the
#       drawn variances (bootstrap off) from that estimate still mix: a county
#       level with no true effect, whose ML sd creeps toward 0. The short
#       chain from there must match a long chain started well away from 0
#       (without interweaving it stayed near its start: median ~0.03 vs ~0.07)
logger.info("=== 1b) variance draws from a near-zero estimate ===")
set_seed(19)
rng_b = RandomNumberGenerator()
state_b = np.repeat(np.arange(30), 20)
county_b = np.tile(np.repeat(np.arange(5), 4), 30)
y_b = rng_b.normal(size=30)[state_b] + rng_b.normal(size=len(state_b))
df_b = pl.DataFrame({"state": state_b, "county": county_b})
groups_b = encode_nested_groups(df_b, df_b.head(0), ["state", "county"])
resid_b = y_b - y_b.mean()
w_b = np.ones(len(y_b))
fit_b = fit_random_intercepts(groups_b, resid_b, w_b)
#   At the zero boundary EM creeps toward 0 like 1/iteration; a near-zero,
#       stable level is taken as converged at 0 rather than running out
#       the iteration cap with converged=False
assert fit_b.converged and fit_b.sigma2[1] < 1e-8, (fit_b.converged, fit_b.sigma2)
_, fit_b_lin = fit_linear_mixed(groups_b, np.ones((len(y_b), 1)), y_b, w_b)
assert fit_b_lin.converged and fit_b_lin.sigma2[1] < 1e-8, fit_b_lin.sigma2
short = np.array(
    [
        np.sqrt(
            draw_random_intercepts(groups_b, resid_b, w_b, fit_b, rng_b, True, False)[
                1
            ][1]
        )
        for _ in range(200)
    ]
)
start_b = RandomInterceptFit(sigma2=np.array([1.0, 0.25]), sigma2_e=fit_b.sigma2_e)
long = np.array(
    [
        np.sqrt(
            draw_random_intercepts(
                groups_b, resid_b, w_b, start_b, rng_b, True, False, n_sweeps=400
            )[1][1]
        )
        for _ in range(60)
    ]
)
q_short, q_long = np.quantile(short, [0.5, 0.9]), np.quantile(long, [0.5, 0.9])
logger.info(f"county sd draws median/q90: short chain {q_short}, long chain {q_long}")
assert np.all(np.abs(q_short / q_long - 1) < 0.35), (q_short, q_long)


#   2) SRMI, OLS - one level, large group effects
logger.info("=== 2) SRMI OLS ===")
df_one = _nested_data(2400, 50, 1, sd_state=2.0, sd_county=0.0, seed=21)
df_one = df_one.with_columns(
    y_true=pl.col("x") + pl.col("u_state") + pl.col("e"),
    miss=pl.col("u_miss") < 0.3,
).with_columns(y=pl.when(pl.col("miss")).then(None).otherwise(pl.col("y_true")))
df_truth = df_one.select("state", "u_state").unique()

for errordraw in (Parameters.ErrorDraw.Random, Parameters.ErrorDraw.pmm):
    for bootstrap in (False, True):
        out = _run(
            df_one.select("state", "x", "y", "miss", "u_state"),
            Variable(
                impute_var="y",
                model=["x"],
                modeltype=Variable.ModelType.Regression,
                parameters=Parameters.Regression(
                    error=errordraw, group_levels=["state"]
                ),
            ),
            f"ols_{errordraw.name}_{bootstrap}",
            bootstrap=bootstrap,
        )
        assert len(recorded) == 4
        for it, t in enumerate(recorded, 1):
            t = t.join(df_truth, on="state")
            s = _slope(t["___group_intercept_y___"], t["u_state"])
            assert 0.9 < s < 1.1, (errordraw, bootstrap, it, s)
        imp = out.filter(pl.col("miss"))
        s_imp = _slope(imp["y"] - imp["x"], imp["u_state"])
        logger.info(
            f"{errordraw.name}, bootstrap={bootstrap}: imputed slope on group effect {s_imp:.3f}"
        )
        assert 0.9 < s_imp < 1.1, (errordraw, bootstrap, s_imp)
        assert out["y"].null_count() == 0

#   3) SRMI, Logit - used to crash in iteration 2
logger.info("=== 3) SRMI Logit ===")
df_bin = df_one.with_columns(
    b_true=(
        pl.col("x")
        + pl.col("u_state")
        + (pl.col("u_logistic") / (1 - pl.col("u_logistic"))).log()
    )
    > 0
).with_columns(b=pl.when(pl.col("miss")).then(None).otherwise(pl.col("b_true")))
for bootstrap in (False, True):
    out = _run(
        df_bin.select("state", "x", "b", "miss", "u_state", "b_true"),
        Variable(
            impute_var="b",
            model=["x"],
            modeltype=Variable.ModelType.Regression,
            parameters=Parameters.Regression(
                model=Parameters.RegressionModel.Logit,
                error=Parameters.ErrorDraw.Random,
                group_levels=["state"],
            ),
        ),
        f"logit_{bootstrap}",
        bootstrap=bootstrap,
    )
    assert out["b"].null_count() == 0
    assert len(recorded) == 4
    for it, t in enumerate(recorded, 1):
        t = t.join(df_truth, on="state")
        assert np.corrcoef(t["___group_intercept_b___"], t["u_state"])[0, 1] > 0.85, it
    imp = out.filter(pl.col("miss"))
    corr_imp = np.corrcoef(imp["b"].cast(float), imp["u_state"])[0, 1]
    corr_true = np.corrcoef(imp["b_true"].cast(float), imp["u_state"])[0, 1]
    logger.info(
        f"Logit, bootstrap={bootstrap}: corr(imputed, group effect) {corr_imp:.3f} vs true {corr_true:.3f}"
    )
    assert abs(corr_imp - corr_true) < 0.1
    assert abs(imp["b"].cast(float).mean() - imp["b_true"].cast(float).mean()) < 0.05

#   3b) The Logit estimator on households of 2-4 with a household sd of 2
#       and slope 1 - PQL gave about 1.2 and 0.74 here
logger.info("=== 3b) Logit estimator, small clusters ===")
rng_hh = RandomNumberGenerator()
n_hh = 1500
sizes = rng_hh.integers(2, 5, size=n_hh)
hh = np.repeat(np.arange(n_hh), sizes)
x_hh = rng_hh.normal(size=len(hh))
eta_hh = -0.5 + x_hh + rng_hh.normal(scale=2.0, size=n_hh)[hh]
y_hh = (rng_hh.uniform(size=len(hh)) < 1 / (1 + np.exp(-eta_hh))).astype(float)
df_hh = pl.DataFrame({"hh": hh})
groups_hh = encode_nested_groups(df_hh, df_hh.head(0), ["hh"])
X_hh = np.column_stack([np.ones(len(hh)), x_hh])
draws = logit_mixed_gibbs(groups_hh, X_hh, y_hh, np.ones(len(hh)), rng_hh)
sd_hh = float(np.sqrt(draws.fit.sigma2[0]))
logger.info(f"household sd {sd_hh:.3f} (true 2), slope {draws.beta[1]:.3f} (true 1)")
assert 1.6 < sd_hh < 2.4, sd_hh
assert 0.85 < draws.beta[1] < 1.15, draws.beta
#   ...and from a start stuck near 0 (the interweaving step's job)
draws = logit_mixed_gibbs(
    groups_hh, X_hh, y_hh, np.ones(len(hh)), rng_hh, init_sigma2=np.array([0.05**2])
)
assert 1.6 < float(np.sqrt(draws.fit.sigma2[0])) < 2.4, draws.fit.sigma2

#   4) Two nested levels (county ids repeat across states), and recipients
#       in counties with no donors
logger.info("=== 4) nested levels, donor-less groups ===")
df_two = _nested_data(4000, 40, 6, sd_state=1.5, sd_county=1.0, seed=31)
#   Every row of counties 0 and 1 in states 0-9 is missing: no donors there
no_donor = (pl.col("state") < 10) & (pl.col("county") < 2)
df_two = df_two.with_columns(
    y_true=pl.col("x") + pl.col("u_state") + pl.col("u_county") + pl.col("e"),
    miss=(pl.col("u_miss") < 0.25) | no_donor,
    no_donor=no_donor,
).with_columns(y=pl.when(pl.col("miss")).then(None).otherwise(pl.col("y_true")))
out = _run(
    df_two.select(
        "state", "county", "x", "y", "miss", "no_donor", "u_state", "u_county"
    ),
    Variable(
        impute_var="y",
        model=["x"],
        modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(
            error=Parameters.ErrorDraw.Random, group_levels=["state", "county"]
        ),
    ),
    "nested",
    #   One iteration: the donor-less counties' posterior is the thing
    #       checked, and from iteration 2 on (with
    #       Where_predict_only_when_not_imputed=False) a "donor-less" county
    #       would be fit to its own earlier imputations
    n_iterations=1,
)
last = recorded[-1].join(
    df_two.select("state", "county", "u_state", "u_county").unique(),
    on=["state", "county"],
)
#   One intercept per (state, county), not per county id
assert last.height == 40 * 6, last.height
seen = last.filter(~((pl.col("state") < 10) & (pl.col("county") < 2)))
s = _slope(seen["___group_intercept_y___"], seen["u_state"] + seen["u_county"])
assert 0.8 < s < 1.1, s
#   Donor-less counties: no data on the county, so its posterior mean is
#       exactly its state's - both donor-less counties in a state share it,
#       and it follows the state effect
unseen = last.filter((pl.col("state") < 10) & (pl.col("county") < 2))
per_state = unseen.group_by("state").agg(
    pl.col("___group_intercept_y___").n_unique().alias("n_values"),
    pl.col("___group_intercept_y___").first(),
    pl.col("u_state").first(),
)
assert (per_state["n_values"] == 1).all(), per_state
corr_unseen = np.corrcoef(per_state["___group_intercept_y___"], per_state["u_state"])[
    0, 1
]
assert corr_unseen > 0.8, corr_unseen
#   ...and their imputed values get the county effect only through the
#       prior draw. Net of the true state effect, the spread is about
#       sqrt(1 (county draw) + 1 (noise) + ~0.25 (the state's estimate comes
#       from its other 4 counties, so it carries their average county
#       effect)) = ~1.5, and with 20 such counties it varies by ~0.11 from
#       run to run (measured over 8 seeds: 1.38-1.72, mean 1.53). No draw
#       (the old 0 for unseen groups) would give ~1.1.
imp_unseen = out.filter(pl.col("no_donor"))
assert imp_unseen.height > 0
resid_unseen = (imp_unseen["y"] - imp_unseen["x"] - imp_unseen["u_state"]).to_numpy()
sd_unseen = float(np.std(resid_unseen))
logger.info(f"donor-less counties: residual sd {sd_unseen:.3f} (~1.5 expected)")
assert 1.2 < sd_unseen < 1.95, sd_unseen

#   5) Leaf matching with group_levels: matching uses a second forest grown
#       on x plus the group intercept, so donations carry the recipient's
#       group effect (the model's own forest is fit net of the intercepts,
#       and its leaves can't see the groups). Donations are still observed
#       values. Leaf co-occurrence is a coarse kernel, so donations are
#       noisier and a little attenuated next to pmm: over 10 seeds, residual
#       sd 1.29-1.44 (pmm ~1.0), x slope 0.78-0.96, group effect 0.87-0.96.
logger.info("=== 5) leaf + group_levels ===")
df_leaf = df_one.select("state", "x", "y", "miss", "u_state")


def _leaf_variable(group_levels):
    return Variable(
        impute_var="y",
        model=["x"],
        modeltype=Variable.ModelType.RandomForest,
        parameters=Parameters.RandomForest(
            parameters={"n_estimators": 50, "min_samples_leaf": 10},
            error=Parameters.ErrorDraw.leaf,
            group_levels=group_levels,
        ),
    )


observed_y = set(df_leaf.drop_nulls("y")["y"].to_list())
out = _run(df_leaf, _leaf_variable(["state"]), "leaf")
imp = out.filter(pl.col("miss"))
assert imp["y"].null_count() == 0
assert set(imp["y"].to_list()) <= observed_y
s_leaf = _slope(imp["y"] - imp["x"], imp["u_state"])
s_leaf_x = _slope(imp["y"] - imp["u_state"], imp["x"])
sd_leaf = float((imp["y"] - imp["x"] - imp["u_state"]).std())
logger.info(
    f"leaf + group_levels: group effect carried {s_leaf:.3f}, x slope "
    f"{s_leaf_x:.3f}, residual sd {sd_leaf:.3f} (noise sd 1)"
)
assert 0.8 < s_leaf < 1.1, s_leaf
assert 0.7 < s_leaf_x < 1.15, s_leaf_x
assert sd_leaf < 1.6, sd_leaf

#   Plain leaf matching (no group_levels) can't see the groups at all
out = _run(df_leaf, _leaf_variable(None), "leaf_no_groups")
imp = out.filter(pl.col("miss"))
s_plain = _slope(imp["y"] - imp["x"], imp["u_state"])
logger.info(f"leaf without group_levels: group effect carried {s_plain:.3f}")
assert abs(s_plain) < 0.2, s_plain

#   6) A missing group is a group of its own: the state with the largest
#       effect, without its name
logger.info("=== 6) a missing group, and input errors ===")
largest = df_one.sort("u_state")["state"][-1]
out = _run(
    df_one.with_columns(pl.when(pl.col("state") != largest).then("state").alias("state")),
    Variable(
        impute_var="y",
        model=["x"],
        modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(group_levels=["state"]),
    ),
    "null_group",
)
imp = out.filter(pl.col("state").is_null() & pl.col("miss"))
effect, true_effect = float((imp["y"] - imp["x"]).mean()), float(imp["u_state"][0])
others = float((df_one.drop_nulls("y")["y"] - df_one.drop_nulls("y")["x"]).mean())
logger.info(f"missing group: {imp.height} imputed, effect {effect:.2f} (true {true_effect:.2f}, everyone {others:.2f})")
assert abs(effect - true_effect) < 0.35 * abs(true_effect - others), (effect, true_effect, others)

#   Logit with group_levels needs polyagamma - an error when the variable
#       is added, not when it comes up
import sys  # noqa: E402

_polyagamma = sys.modules.get("polyagamma")
sys.modules["polyagamma"] = None
try:
    _run(
        df_bin.select("state", "x", "b"),
        Variable(
            impute_var="b",
            model=["x"],
            modeltype=Variable.ModelType.Regression,
            parameters=Parameters.Regression(
                model=Parameters.RegressionModel.Logit, group_levels=["state"]
            ),
        ),
        "no_polyagamma",
        n_iterations=1,
    )
    raise AssertionError("Logit + group_levels without polyagamma should raise")
except ImportError as e:
    assert "survey-kit[polyagamma]" in str(e), e
finally:
    if _polyagamma is None:
        del sys.modules["polyagamma"]
    else:
        sys.modules["polyagamma"] = _polyagamma

Impute._fit_group_intercepts = _original_fit

#   7) LightGBM with group_levels, against LightGBM without
logger.info("=== 7) LightGBM with and without group_levels ===")
_original_lgbm_groups = Impute._lightgbm_group_effects


def _recording_lgbm_groups(self, *args, **kwargs):
    out = _original_lgbm_groups(self, *args, **kwargs)
    recorded.append(out["df_group_intercepts"])
    recorded_sigma2.append(out["sigma2"])
    return out


Impute._lightgbm_group_effects = _recording_lgbm_groups
lgbm_small = {"num_leaves": 8, "min_data_in_leaf": 20}


def _lgbm_variable(impute_var, group_levels, binary=False):
    parameters = dict(lgbm_small)
    if binary:
        parameters["objective"] = "binary"
    return Variable(
        impute_var=impute_var,
        model=["x"],
        modeltype=Variable.ModelType.LightGBM,
        parameters=Parameters.LightGBM(
            parameters=parameters, group_levels=group_levels
        ),
    )


#   7a) Continuous
for bootstrap in (False, True):
    slopes = {}
    for with_groups in (False, True):
        out = _run(
            df_one.select("state", "x", "y", "miss", "u_state"),
            _lgbm_variable("y", ["state"] if with_groups else None),
            f"lgbm_cont_{with_groups}_{bootstrap}",
            n_iterations=3,
            bootstrap=bootstrap,
        )
        assert out["y"].null_count() == 0
        if with_groups:
            assert len(recorded) == 3
            for it, t in enumerate(recorded, 1):
                t = t.join(df_truth, on="state")
                s_it = _slope(t["___group_intercept_y___"], t["u_state"])
                assert 0.85 < s_it < 1.15, (bootstrap, it, s_it)
        else:
            assert len(recorded) == 0
        imp = out.filter(pl.col("miss"))
        slopes[with_groups] = _slope(imp["y"] - imp["x"], imp["u_state"])
    logger.info(
        f"LightGBM continuous, bootstrap={bootstrap}: imputed slope on group "
        f"effect without {slopes[False]:.3f}, with {slopes[True]:.3f}"
    )
    assert slopes[False] < 0.3, slopes
    assert 0.85 < slopes[True] < 1.15, slopes

#   7b) Binary objective (logit-scale group effects, Polya-Gamma Gibbs)
for bootstrap in (False, True):
    corrs = {}
    for with_groups in (False, True):
        out = _run(
            df_bin.select("state", "x", "b", "miss", "u_state", "b_true"),
            _lgbm_variable("b", ["state"] if with_groups else None, binary=True),
            f"lgbm_bin_{with_groups}_{bootstrap}",
            n_iterations=3,
            bootstrap=bootstrap,
        )
        assert out["b"].null_count() == 0
        if with_groups:
            for it, t in enumerate(recorded, 1):
                t = t.join(df_truth, on="state")
                c_it = np.corrcoef(t["___group_intercept_b___"], t["u_state"])[0, 1]
                assert c_it > 0.85, (bootstrap, it, c_it)
        imp = out.filter(pl.col("miss"))
        corrs[with_groups] = np.corrcoef(imp["b"].cast(float), imp["u_state"])[0, 1]
        corr_true = np.corrcoef(imp["b_true"].cast(float), imp["u_state"])[0, 1]
        if with_groups:
            #   One implicate's share of 1s among ~700 recipients varies by
            #       sd ~0.05 around the truth (no bias over seeds - mean
            #       difference 0.004 in 20 runs), so allow ~2.5 sd
            assert (
                abs(imp["b"].cast(float).mean() - imp["b_true"].cast(float).mean())
                < 0.12
            )
    logger.info(
        f"LightGBM binary, bootstrap={bootstrap}: corr(imputed, group effect) "
        f"without {corrs[False]:.3f}, with {corrs[True]:.3f}, true {corr_true:.3f}"
    )
    #   corr(imputed, group effect) - true, over 10 seeds (cv_folds=5 pmm):
    #       mean -0.04, sd 0.04 (bootstrap: -0.05, sd 0.06, min -0.14). A
    #       Bernoulli draw from the model's own probabilities is ~0.03 low
    #       too (cv or not), so that part is the 8-leaf model's, not pmm's
    assert abs(corrs[True] - corr_true) < 0.2, (corrs, corr_true)
    assert corrs[False] < corr_true - 0.3, (corrs, corr_true)

#   7c) Errors and simple_model()
try:
    Parameters.LightGBM(quantiles=[0.25, 0.5, 0.75], group_levels=["state"])
    raise AssertionError("quantiles + group_levels should raise")
except ValueError as e:
    assert "quantiles" in str(e), e

sys.modules["polyagamma"] = None
try:
    _run(
        df_bin.select("state", "x", "b"),
        _lgbm_variable("b", ["state"], binary=True),
        "lgbm_no_polyagamma",
        n_iterations=1,
    )
    raise AssertionError(
        "LightGBM binary + group_levels without polyagamma should raise"
    )
except ImportError as e:
    assert "survey-kit[polyagamma]" in str(e), e
finally:
    if _polyagamma is None:
        del sys.modules["polyagamma"]
    else:
        sys.modules["polyagamma"] = _polyagamma

srmi_simple = SRMI.simple_model(
    df=df_one.select("state", "x", "y").with_row_index("idx"),
    index="idx",
    group_levels="state",
    storage=SRMI.Storage(
        path_model=f"{path_scratch}/py_group_levels_simple", force_start=True
    ),
)
v_simple = srmi_simple.variables[0]
assert v_simple.modeltype == Variable.ModelType.LightGBM
assert v_simple.parameters["group_levels"] == ["state"]
assert "state" not in v_simple.model

#   8) Small groups, a survey weight, the bootstrap on
logger.info("=== 8) households with a survey weight and the bootstrap ===")
Impute._fit_group_intercepts = _recording_fit
set_seed(20261207)
rng_h = RandomNumberGenerator()
n_hh, n_st = 3000, 30
hh_state = rng_h.integers(0, n_st, n_hh)
hh_size = rng_h.integers(1, 4, n_hh)
state_h = np.repeat(hh_state, hh_size)
hhid_h = np.repeat(np.arange(n_hh), hh_size)
n_h = len(hhid_h)
x_h = rng_h.normal(size=n_h)
u_h = (
    rng_h.normal(scale=0.5, size=n_st)[state_h]
    + rng_h.normal(scale=0.7, size=n_hh)[hhid_h]
)
miss_h = rng_h.uniform(size=n_h) < 0.25
y_lin_h = x_h + u_h + rng_h.normal(size=n_h)
y_bin_h = rng_h.uniform(size=n_h) < 1 / (1 + np.exp(-(x_h + u_h)))
df_h = pl.DataFrame(
    {
        "state": state_h,
        "hhid": hhid_h,
        "x": x_h,
        "w": rng_h.uniform(0.5, 4.0, size=n_h),
        "y": pl.Series(y_lin_h).set(pl.Series(miss_h), None),
        "b": pl.Series(y_bin_h).set(pl.Series(miss_h), None),
    }
)
cases_h = [
    (
        "OLS",
        "y",
        Variable.ModelType.Regression,
        Parameters.Regression(group_levels=["state", "hhid"]),
    ),
    (
        "Logit",
        "b",
        Variable.ModelType.Regression,
        Parameters.Regression(
            model=Parameters.RegressionModel.Logit, group_levels=["state", "hhid"]
        ),
    ),
    (
        "LightGBM",
        "y",
        Variable.ModelType.LightGBM,
        Parameters.LightGBM(parameters=lgbm_small, group_levels=["state", "hhid"]),
    ),
]
for label, var_h, mt_h, params_h in cases_h:
    v_h = Variable(impute_var=var_h, model=["x"], modeltype=mt_h, parameters=params_h)
    _run(df_h, v_h, f"households_{label}", n_iterations=3, bootstrap=True, weight="w")
    sd_h = np.sqrt(recorded_sigma2[-1])
    logger.info(
        f"{label}: state sd {sd_h[0]:.3f} (true 0.5), household sd {sd_h[1]:.3f} (true 0.7)"
    )
    assert 0.5 < sd_h[1] < 0.9, (label, sd_h)
    assert 0.3 < sd_h[0] < 0.75, (label, sd_h)

#   The survey weight is a predictor of a group_levels variable
srmi_w = SRMI(
    df=df_h,
    variables=[
        Variable(
            impute_var="y",
            model=["x"],
            modeltype=Variable.ModelType.Regression,
            parameters=Parameters.Regression(group_levels=["state"]),
        )
    ],
    defaults=SRMI.Defaults(weight="w"),
    storage=SRMI.Storage(
        path_model=f"{path_scratch}/py_group_levels_weight_predictor", force_start=True
    ),
)
assert srmi_w.variables[0].model == ["x", "w"], srmi_w.variables[0].model

Impute._fit_group_intercepts = _original_fit
Impute._lightgbm_group_effects = _original_lgbm_groups
logger.info("group_levels_mixed tests passed")
