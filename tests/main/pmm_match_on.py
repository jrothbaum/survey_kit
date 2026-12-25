"""
pmm's match_on: matching on the predicted means of several transformations of y.

    - match_nearest_k picks uniformly among the k nearest, against brute
      force: with groups, ties, and groups with fewer donors than k
    - in SRMI, y and log(y) together keep a multiplicative relationship that
      y alone weakens (few very large values)
    - [None] is today's pmm exactly; quantiles, other models and bad
      transformations are errors
"""

import narwhals as nw
import numpy as np
import polars as pl
from scipy.spatial.distance import cdist

from survey_kit import config, logger
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities.pmm_matching import match_nearest_k
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

set_seed(20261224)
rng = RandomNumberGenerator()


def raises(error, text, f):
    try:
        f()
    except error as e:
        assert text in str(e), str(e)
        return
    raise AssertionError(f"no {error.__name__}: {text}")


logger.info("=== the k nearest, against brute force ===")
K = 5
for dims in (2, 3):
    donors = rng.normal(size=(300, dims)) * np.array([1_000, 1, 0.01])[:dims]
    recipients = rng.normal(size=(40, dims)) * np.array([1_000, 1, 0.01])[:dims]
    #   Group 2 has 3 donors, fewer than K
    g_donors = np.r_[np.full(3, 2), rng.integers(0, 2, size=297)]
    g_recipients = rng.integers(0, 3, size=40)
    distance = cdist(recipients / donors.std(axis=0), donors / donors.std(axis=0))
    for groups in (False, True):
        d = np.where(g_recipients[:, None] == g_donors[None, :], distance, np.inf) if groups else distance
        k = np.minimum(K, np.isfinite(d).sum(axis=1))
        nearest = [set(np.argsort(d[i])[: k[i]]) for i in range(40)]
        how = dict(donor_groups=g_donors, recipient_groups=g_recipients) if groups else {}
        picked = np.array([match_nearest_k(donors, recipients, K, rng, **how) for _ in range(400)])
        for i in range(40):
            assert set(picked[:, i]) == nearest[i], (dims, groups, i)
            share = np.bincount(picked[:, i])[sorted(nearest[i])] / 400
            assert np.abs(share - 1 / k[i]).max() < 0.13, share

logger.info("=== ties: 3 donors closer, then 100 tied for the last 2 places ===")
donors = np.r_[[[0.0, 0.0]] * 3, [[1.0, 1.0]] * 100, [[9.0, 9.0]] * 50]
picked = match_nearest_k(donors, np.zeros((20_000, 2)), K, rng)
counts = np.bincount(picked, minlength=153)
assert abs(counts[:3].sum() / 20_000 - 3 / 5) < 0.02 and counts[103:].sum() == 0
assert counts[3:103].min() > 40 and counts[3:103].max() < 130  # 80 each
#   A prediction that's the same for everyone doesn't matter
assert match_nearest_k(np.c_[np.arange(9.0), np.ones(9)], np.array([[4.0, 1.0]]), 1, rng)[0] == 4
raises(ValueError, "no donors", lambda: match_nearest_k(
    donors, donors[:2], K, rng, donor_groups=np.zeros(153, dtype=int), recipient_groups=np.ones(2, dtype=int)))


logger.info("=== in SRMI ===")
N = 6_000
weeks = rng.integers(1, 53, size=N).astype(float)
skill = rng.normal(size=N)
earn = np.exp(6 + np.log(weeks) + 0.5 * skill + rng.normal(size=N) * 0.9) + 1
group = rng.integers(0, 2, size=N)
hide = rng.uniform(size=N) < 0.4
df = pl.DataFrame({"idx": np.arange(N), "weeks": weeks, "skill": skill, "group": group, "earn": earn})
df_missing = df.with_columns(pl.when(pl.Series(~hide)).then("earn").alias("earn"))


def run(name, parallel=False, df=df_missing, var="earn", lgbm=None, srmi_options=None, **pmm):
    set_seed(7)
    srmi = SRMI(
        df=df,
        variables=[
            Variable(
                impute_var=var,
                model=["weeks", "skill", "group"],
                modeltype=Variable.ModelType.LightGBM,
                parameters=Parameters.LightGBM(parameters_pmm=Parameters.pmm(**pmm), **(lgbm or {})),
            )
        ],
        index=["idx"],
        replication=SRMI.Replication(n_implicates=2, n_iterations=1, seed=7),
        parallel=SRMI.Parallel(enabled=parallel),
        **(srmi_options or {"bootstrap": SRMI.Bootstrap(enabled=False)}),
        storage=SRMI.Storage(path_model=f"{config.path_temp_files}/py_match_on_{name}", force_start=True),
    )
    srmi.run()
    return [nw.from_native(d).lazy().collect().to_polars().sort("idx") for d in srmi.df_implicates]


def slope(implicates):
    """log earnings on log weeks, among the imputed."""
    return np.mean([
        np.polyfit(np.log(weeks[hide]), np.log(d["earn"].to_numpy()[hide]), 1)[0] for d in implicates
    ])


log1p = "log1p(y)"
default = run("default")
both = run("both", match_on=[None, log1p])
truth = np.polyfit(np.log(weeks[hide]), np.log(earn[hide]), 1)[0]
logger.info(f"slope: truth {truth:.3f}, y {slope(default):.3f}, y and log {slope(both):.3f}")
assert abs(slope(both) - truth) < 0.06
assert abs(slope(both) - truth) < abs(slope(default) - truth) / 2

#   Donated values are observed ones, and observed values don't change
for d in both:
    assert set(d["earn"].to_numpy()[hide]) <= set(earn[~hide])
    assert np.array_equal(d["earn"].to_numpy()[~hide], earn[~hide])

#   [None] is the same as leaving it out
for a, b in zip(default, run("none", match_on=[None])):
    assert a["earn"].equals(b["earn"])

#   The same transformation, however it's written and whatever the data is in
for name, entry, data in [
    ("nw", (nw.col("earn") + 1).log(), df_missing),
    ("pl", pl.col("y").log1p(), df_missing),
    ("name", "log1p(earn)", df_missing),
    ("arrow", pl.col("earn").log1p(), df_missing.to_arrow()),
]:
    for a, b in zip(both, run(name, df=data, match_on=[None, entry])):
        assert np.allclose(a["earn"], b["earn"]), name

#   Three entries (one True/False), within groups, in parallel processes
by = run("by", parallel=True, match_on=[None, log1p, nw.col("earn") > 50_000], donate_by=["group"])
observed = [set(earn[~hide & (group == g)]) for g in (0, 1)]
for d in by:
    for g in (0, 1):
        assert set(d["earn"].to_numpy()[hide & (group == g)]) <= observed[g]
assert abs(slope(by) - truth) < 0.06

#   True/False variables ignore it
df_yn = df_missing.with_columns((pl.col("earn") > 5_000).alias("high")).drop("earn")
assert run("yn", df=df_yn, var="high", match_on=[None, log1p])[0]["high"].null_count() == 0

logger.info("=== each kind of entry, and with other settings ===")
Y = pl.col("y")
cutoffs = [f"I(y < {cut})" for cut in (1_000, 5_000, 15_000, 50_000)]
weighted = df_missing.with_columns((pl.col("group") + 1.0).alias("wgt"))
#   Whole numbers, some negative
net = df_missing.with_columns((pl.col("earn") - 5_000).round(0).cast(pl.Int64).alias("earn"))
for name, entries, options in [
    ("cube_root", [None, "I(y**(1/3))"], {}),
    ("sqrt", [None, "sqrt(y)"], {}),
    ("log_only", ["log(y)"], {}),
    ("single", "log1p(y)", {}),
    ("cutoffs", cutoffs, {}),
    ("cutoffs_pl", [Y < 1_000, Y < 5_000, Y.is_between(5_000, 15_000), Y > 50_000], {}),
    ("six", [None, log1p, *cutoffs], {}),
    ("same_twice", [None, None], {}),
    #   Same answer for every donor: no information, but no harm
    ("constant", [None, "I(y > 0)"], {}),
    ("in_sample", [None, log1p], dict(lgbm=dict(cv_folds=0))),
    ("own_settings", [None, *cutoffs], dict(lgbm=dict(parameters={"num_leaves": 5}))),
    ("weighted", [None, *cutoffs], dict(
        df=weighted, srmi_options=dict(defaults=SRMI.Defaults(weight="wgt"), bootstrap=SRMI.Bootstrap(enabled=True)))),
    ("negative", [None, (nw.col("y") > 0)], dict(df=net)),
    #   Self-employment: the amount, whether it's a loss, and log income if positive
    ("losses", [None, "I(y < 0)", pl.when(Y > 0).then(Y.log1p()).otherwise(0)], dict(df=net)),
]:
    data = options.get("df", df_missing)
    truth_y = earn if options.get("df") is not net else (earn - 5_000).round(0)
    allowed = set(data["earn"].drop_nulls().to_list())
    for d in run(f"kind_{name}", match_on=entries, **options):
        done = d["earn"].to_numpy()
        assert set(done[hide]) <= allowed and np.allclose(done[~hide], truth_y[~hide]), name
        #   Close to the all-true data: the middle, and by weeks worked
        for rows in (weeks > 0, weeks < 20, weeks >= 35):
            off = np.median(done[rows]) - np.median(truth_y[rows])
            assert abs(off) < 0.12 * np.median(earn[rows]), (name, off, np.median(earn[rows]))
            if name == "losses":
                share, share_true = (done[rows] < 0).mean(), (truth_y[rows] < 0).mean()
                logger.info(f"share with a loss: truth {share_true:.3f}, completed {share:.3f}")
                assert abs(share - share_true) < 0.03

#   Amounts with zeros: only the yes answers get an amount, so log(y) is fine
srmi = SRMI(
    df=df_missing.with_columns(pl.when(pl.Series(skill < -0.5)).then(0.0 * pl.col("earn")).otherwise("earn").alias("earn")),
    index=["idx"],
    n_implicates=1,
    n_iterations=1,
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(path_model=f"{config.path_temp_files}/py_match_on_two_part", force_start=True),
)
srmi.add_two_part("earn", "any_earn", model=["weeks", "skill"], modeltype=Variable.ModelType.LightGBM,
                  parameters=Parameters.LightGBM(parameters_pmm=Parameters.pmm(match_on=[None, "log(y)"])))
srmi.run()
done = nw.from_native(srmi.df_implicates[0]).lazy().collect().to_polars().sort("idx")["earn"].to_numpy()
assert np.isfinite(done).all() and (done[skill < -0.6] == 0).mean() > 0.95 and (done[skill > -0.4] > 0).mean() > 0.95

#   One setting for every variable, in SRMI()
srmi = SRMI(
    df=df_missing.with_columns(pl.when(pl.Series(hide)).then(None).otherwise("weeks").alias("weeks")),
    modeltype=Variable.ModelType.LightGBM,
    parameters=Parameters.LightGBM(parameters_pmm=Parameters.pmm(match_on=[None, log1p])),
    index=["idx"],
    n_implicates=1,
    n_iterations=1,
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(path_model=f"{config.path_temp_files}/py_match_on_shared", force_start=True),
)
srmi.add("weeks", model=["skill"])
srmi.add("earn", model=["weeks", "skill"])
srmi.run()
done = nw.from_native(srmi.df_implicates[0]).lazy().collect().to_polars()
assert done["weeks"].null_count() == 0 and done["earn"].null_count() == 0

logger.info("=== errors ===")
two = Parameters.pmm(match_on=[None, log1p])
raises(ValueError, "quantiles", lambda: Parameters.LightGBM(quantiles=[0.5], parameters_pmm=two))
raises(ValueError, "error=", lambda: Parameters.LightGBM(error=Parameters.ErrorDraw.Random, parameters_pmm=two))
raises(NotImplementedError, "LightGBM", lambda: Parameters.Regression(parameters_pmm=two))
raises(NotImplementedError, "LightGBM", lambda: Parameters.RandomForest(parameters_pmm=two))
raises(ValueError, "formula strings", lambda: Parameters.pmm(match_on=[lambda y: y]))
raises(Exception, "match_on[1] is missing or infinite", lambda: run("bad", match_on=[None, (nw.col("earn") - 1e4).log()]))
raises(Exception, "isn't one column", lambda: run("poly", match_on=[None, "poly(earn,degree=2)"]))

for other in ("log1p(weeks)", nw.col("weeks").log(), pl.col("weeks").log()):
    raises(Exception, "from earn alone", lambda: run("other", match_on=[None, other]))

logger.info("=== errors when the variable is added, before run() ===")


def add(entry, two_part=False, **options):
    srmi = SRMI(df=net, index=["idx"], storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/py_match_on_add", force_start=True))
    settings = dict(model=["weeks"], modeltype=Variable.ModelType.LightGBM,
                    parameters=Parameters.LightGBM(parameters_pmm=Parameters.pmm(match_on=[None, entry])), **options)
    if two_part:
        srmi.add_two_part("earn", "any_earn", **settings)
    else:
        srmi.add("earn", **settings)


#   net has losses
to_positive = Variable.Transforms(pre=Variable.PrePost.NarwhalsExpression(nw.col("earn").abs() + 1))
for two_part in (False, True):
    raises(ValueError, "match_on[1] is missing or infinite", lambda: add("log1p(y)", two_part))
    raises(ValueError, "from earn alone", lambda: add("log1p(weeks)", two_part))
    raises(ValueError, "from earn alone", lambda: add("lgo(y)", two_part))
    add("I(y < 0)", two_part)
    #   Fine if a log is only taken of the donors in the universe
    add("log1p(y)", two_part, universe=pl.col("earn").fill_null(1) > 0)
    #   A step before the model can still make it positive, but not fix a typo
    add("log1p(y)", two_part, transforms=to_positive)
    raises(ValueError, "from earn alone", lambda: add("lgo(y)", two_part, transforms=to_positive))

logger.info("Passed")
