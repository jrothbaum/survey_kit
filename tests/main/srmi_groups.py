"""
SRMI(groups=...): features from other members' values, unit-level variables,
and within-unit rounds, on synthetic households (1-5 people, couples).

  1. group features: {g}_oth_{v}, {g}_tot_{v}, {g}_n_oth equal a direct
     computation from the imputed values, for every group and source,
     including a pairs() group (spouses) and a members= group (parents)
  2. first iteration: features of variables not yet imputed are left out
     of the models (logged), the variable's own included
  3. a unit-level variable: one value per household, the householder's,
     fit and drawn on householders only
  4. observed values untouched, nothing left null
  5. within-unit rounds: spouses with identical amounts, both missing in
     some couples. With rounds the second spouse conditions on the first's
     draw this iteration, so imputed spouses end up close; without, each
     conditions on the other's previous draw and the pair keeps swapping.
     For OLS pmm, LightGBM (also with match_on), and quantile LightGBM - one fit per variable
     per iteration either way
  6. Variable.shared_value: couples who often hold the same amount (joint
     accounts). Split into first member / same as partner? / the rest,
     imputed couples share amounts at the true rate (vs ~0 without), the
     amounts' level is right, and the helper's columns are gone at the end
  7. detect_shared_values: flags the shared amount, not an independent
     continuous variable or an independent heaped one (chance baseline)
  8. rounds over nested groups that share the unit id (couples in households)
"""

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.groups import detect_shared_values
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import config, logger

path_scratch = config.path_temp_files
set_seed(20261219)
rng = RandomNumberGenerator()


def households(n_hh: int) -> pl.DataFrame:
    """Householder (line 1), a spouse (line 2) in 60%, then 0-3 children."""
    size_extra = rng.integers(0, 4, size=n_hh)
    married = rng.random(n_hh) < 0.6
    rows = []
    for h in range(n_hh):
        n = 1 + int(married[h]) + int(size_extra[h])
        for line in range(1, n + 1):
            spouse = (2 if line == 1 else 1) if married[h] and line <= 2 else 0
            parent = line <= (2 if married[h] else 1)
            rows.append((h, line, spouse, parent))
    df = pl.DataFrame(rows, schema=["hh", "line", "spouse", "parent"], orient="row")
    n = df.height
    hh = df["hh"].to_numpy()
    x = rng.normal(size=n)
    #   Earnings: own x plus a shared household effect
    earn = np.exp(10 + 0.5 * x + 0.4 * rng.normal(size=n_hh)[hh] + 0.3 * rng.normal(size=n))
    df = df.with_columns(
        pl.Series("x", x), pl.Series("earn", earn), (pl.col("line") == 1).alias("householder")
    )
    other_earn = (pl.col("earn").sum().over("hh") - pl.col("earn")) / 10_000
    df = df.with_columns(
        ((-0.5 + 0.8 * pl.col("x") - 0.3 * other_earn + pl.Series(rng.normal(size=n))) > 0).alias("ss")
    )
    df = df.with_columns(pl.col("earn").sum().over("hh").alias("hh_earn"))
    df = df.with_columns(
        ((pl.col("hh_earn") < pl.col("hh_earn").quantile(0.2)) | pl.Series(rng.random(n) < 0.05))
        .alias("snap")
    ).with_columns(pl.col("snap").any().over("hh")).drop("hh_earn")
    #   Missing: earn 25%, ss 25%, snap 30% of households (all members)
    snap_missing = (rng.random(n_hh) < 0.3)[hh]
    return df.with_columns(
        pl.when(pl.Series(rng.random(n) < 0.25)).then(None).otherwise(pl.col("earn")).alias("earn"),
        pl.when(pl.Series(rng.random(n) < 0.25)).then(None).otherwise(pl.col("ss")).alias("ss"),
        pl.when(pl.Series(snap_missing)).then(None).otherwise(pl.col("snap")).alias("snap"),
    )


df = households(1500)
logger.info(f"{df.height} persons in {df['hh'].n_unique()} households")

groups = {
    "hh": SRMI.Group(
        index="hh", sources=["earn", "ss"], representative=nw.col("householder"), total=True
    ),
    "couple": SRMI.Group.pairs(unit="hh", line="line", pointer="spouse", sources=["earn", "ss"]),
    "parents": SRMI.Group(index="hh", sources=["earn"], members=nw.col("parent")),
}
reg = Parameters.Regression(model=Parameters.RegressionModel.OLS)
logit = Parameters.Regression(model=Parameters.RegressionModel.Logit)
variables = [
    Variable(impute_var="earn", model=["x", "hh_n_oth", "couple_n_oth", "hh_oth_ss"],
             modeltype=Variable.ModelType.Regression, parameters=reg, within_unit=False),
    Variable(impute_var="ss", model=["x", "hh_oth_earn", "couple_oth_earn", "parents_oth_earn"],
             modeltype=Variable.ModelType.Regression, parameters=logit, within_unit=False),
    Variable(impute_var="snap", model=["x", "hh_tot_earn", "hh_n_oth", "hh_tot_ss"],
             modeltype=Variable.ModelType.Regression, parameters=logit, unit="hh"),
]
srmi = SRMI(
    df=df,
    variables=variables,
    index=["hh", "line"],
    groups=groups,
    replication=SRMI.Replication(n_implicates=2, n_iterations=3, seed=20261219),
    parallel=SRMI.Parallel(enabled=False),
    bootstrap=SRMI.Bootstrap(enabled=False),
    storage=SRMI.Storage(path_model=f"{path_scratch}/py_srmi_groups", force_start=True),
)
srmi.run()

failures = []


def check(cond, message):
    if not cond:
        failures.append(message)
        logger.error(f"FAIL: {message}")


#   2) First iteration exclusions: earn (first) can't use hh_oth_ss yet, and
#       ss can't use its own couple features (ss is pending); snap sees both
log_earn = open(f"{srmi.implicates[0].path_logs}/000.parent.log").read()
check("hh_oth_ss" in log_earn.split("Name:     ss")[0], "hh_oth_ss not excluded on earn's first pass")

c = pl.col
for i, df_imp in enumerate(srmi.df_implicates, start=1):
    out = nw.from_native(df_imp).lazy().collect().to_native().sort("hh", "line")
    tag = f"imp{i}"
    #   4) complete, observed untouched
    for v in ("earn", "ss", "snap"):
        check(out[v].null_count() == 0, f"{tag}: {v} has nulls")
    j = out.join(df.select("hh", "line", c("earn").alias("earn_obs"), c("ss").alias("ss_obs")), on=["hh", "line"])
    check(j.filter(c("earn_obs").is_not_null() & (c("earn") != c("earn_obs"))).height == 0, f"{tag}: observed earn changed")
    check(j.filter(c("ss_obs").is_not_null() & (c("ss") != c("ss_obs"))).height == 0, f"{tag}: observed ss changed")

    #   1) features vs a direct computation
    couple_key = pl.when(c("spouse") > 0).then(pl.min_horizontal("line", "spouse")).otherwise(-c("line") - 1)
    expect = out.with_columns(
        (c("earn").sum().over("hh") - c("earn")).alias("e_hh_oth_earn"),
        c("earn").sum().over("hh").alias("e_hh_tot_earn"),
        (c("ss").cast(pl.Int64).sum().over("hh") - c("ss").cast(pl.Int64)).alias("e_hh_oth_ss"),
        (pl.len().over("hh") - 1).alias("e_hh_n_oth"),
        (c("earn").sum().over("hh", couple_key) - c("earn")).alias("e_couple_oth_earn"),
        (pl.len().over("hh", couple_key) - 1).alias("e_couple_n_oth"),
        (pl.when(c("parent")).then(c("earn")).otherwise(0).sum().over("hh")
         - pl.when(c("parent")).then(c("earn")).otherwise(0)).alias("e_parents_oth_earn"),
    )
    for f in ["hh_oth_earn", "hh_tot_earn", "hh_oth_ss", "hh_n_oth", "couple_oth_earn", "couple_n_oth", "parents_oth_earn"]:
        diff = expect.select((c(f).cast(pl.Float64) - c(f"e_{f}").cast(pl.Float64)).abs().max()).item()
        check(diff is not None and diff < 1e-6, f"{tag}: {f} differs from a direct computation by {diff}")
    #   spouse value = the spouse's earn
    sp = out.join(out.select("hh", c("line").alias("spouse"), c("earn").alias("spouse_earn")), on=["hh", "spouse"], how="left")
    bad = sp.filter((c("spouse") > 0) & ((c("couple_oth_earn") - c("spouse_earn")).abs() > 1e-6)).height
    check(bad == 0, f"{tag}: couple_oth_earn != spouse's earn for {bad} rows")

    #   3) unit-level: snap constant within household, the householder's
    #       (min/max: group_by n_unique() miscounts this in-memory Boolean)
    n_differ = (
        out.group_by("hh")
        .agg(c("snap").min().alias("lo"), c("snap").max().alias("hi"))
        .filter(c("lo") != c("hi"))
        .height
    )
    check(n_differ == 0, f"{tag}: snap varies within {n_differ} households")


#   5) Within-unit rounds
logger.info("=== 5) within-unit rounds ===")


def couples(n_hh: int) -> pl.DataFrame:
    married = rng.random(n_hh) < 0.7
    rows = [(h, line, (3 - line) if married[h] else 0)
            for h in range(n_hh) for line in range(1, 3 if married[h] else 2)]
    d = pl.DataFrame(rows, schema=["hh", "line", "spouse"], orient="row")
    n = d.height
    hh = d["hh"].to_numpy()
    level = 10 + 0.6 * rng.normal(size=n_hh)
    d = d.with_columns(pl.Series("x", rng.normal(size=n)))
    #   A couple's amount: the same for both spouses
    d = d.with_columns(pl.Series("amount", np.exp(level[hh] + 0.3 * rng.normal(size=n_hh)[hh])))
    return d.with_columns(
        pl.when(pl.Series(rng.random(n) < 0.35)).then(None).otherwise(c("amount")).alias("amount")
    )


d5 = couples(1500)
both_missing = (
    d5.filter(c("spouse") > 0)
    .group_by("hh").agg(c("amount").null_count().alias("n_miss"))
    .filter(c("n_miss") == 2).select("hh")
)
logger.info(f"{both_missing.height} couples with both amounts missing")
lgbm = {"num_iterations": 60, "num_leaves": 7, "min_data_in_leaf": 20, "verbose": -1}
cases = {
    "ols": (Variable.ModelType.Regression, Parameters.Regression(model=Parameters.RegressionModel.OLS)),
    "lgbm": (Variable.ModelType.LightGBM, Parameters.LightGBM(parameters=dict(lgbm, objective="regression"))),
    "lgbm_match_on": (Variable.ModelType.LightGBM, Parameters.LightGBM(
        parameters=dict(lgbm, objective="regression"),
        parameters_pmm=Parameters.pmm(match_on=[None, "log1p(y)"]))),
    "lgbm_q": (Variable.ModelType.LightGBM,
               Parameters.LightGBM(parameters=dict(lgbm, objective="quantile"), quantiles=[0.25, 0.5, 0.75])),
}
for case, (modeltype, parameters) in cases.items():
    corr = {}
    for rounds in (True, False):
        srmi5 = SRMI(
            df=d5,
            variables=[Variable(
                impute_var="amount", model=["x", "couple_oth_amount", "couple_n_oth"],
                modeltype=modeltype, parameters=parameters,
                within_unit=None if rounds else False,
            )],
            index=["hh", "line"],
            groups={"couple": SRMI.Group.pairs(unit="hh", line="line", pointer="spouse", sources=["amount"])},
            replication=SRMI.Replication(n_implicates=1, n_iterations=3, seed=20261220),
            parallel=SRMI.Parallel(enabled=False),
            bootstrap=SRMI.Bootstrap(enabled=False),
            storage=SRMI.Storage(path_model=f"{path_scratch}/py_srmi_groups_{case}_{rounds}", force_start=True),
        )
        srmi5.run()
        out = nw.from_native(srmi5.df_implicates[0]).lazy().collect().to_native()
        tag = f"{case} rounds={rounds}"
        check(out["amount"].null_count() == 0, f"{tag}: amount has nulls")
        j = out.join(d5.select("hh", "line", c("amount").alias("obs")), on=["hh", "line"])
        check(j.filter(c("obs").is_not_null() & (c("amount") != c("obs"))).height == 0, f"{tag}: observed changed")
        pairs = (
            out.join(both_missing, on="hh")
            .with_columns(c("amount").log())
            .pivot(on="line", index="hh", values="amount")
        )
        corr[rounds] = pairs.select(pl.corr("1", "2")).item()
        log3 = open(f"{srmi5.implicates[0].path_logs}/003.0001.amount.log").read()
        check(("Within-unit rounds over 'couple'" in log3) == rounds, f"{tag}: rounds log line")
        if case == "ols":
            check(log3.count("R2 =") == 1, f"{tag}: fit {log3.count('R2 =')} times in one iteration")
    logger.info(f"{case}: corr(log amount) of imputed spouses, rounds {corr[True]:.3f}, no rounds {corr[False]:.3f}")
    #   pmm on the nearest 10 donors adds noise around the spouse's value
    check(corr[True] > 0.6, f"{case}: rounds don't carry the spouse's draw ({corr[True]:.3f})")
    check(corr[True] > corr[False] + 0.4, f"{case}: rounds no better than none ({corr[True]:.3f} vs {corr[False]:.3f})")


#   6) shared_value
logger.info("=== 6) shared_value ===")


def joint_couples(n_hh: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Has an amount: own x plus a couple effect; when both have one, 55% hold the same."""
    d = couples(n_hh).drop("amount")
    n = d.height
    hh = d["hh"].to_numpy()
    shared = rng.normal(size=n_hh)[hh]
    d = d.with_columns(
        (pl.Series(rng.normal(size=n)) + 0.8 * c("x") + 0.7 * pl.Series(shared) > 0).alias("has"),
        pl.Series("own", np.exp(8 + 0.5 * d["x"].to_numpy() + 0.8 * rng.normal(size=n))),
        pl.Series("joint", (rng.random(n_hh) < 0.55)[hh]),
    )
    both = (c("has").cast(pl.Int8).sum().over("hh") == 2) & (c("spouse") > 0)
    first_own = c("own").filter(c("line") == 1).first().over("hh")
    truth = d.with_columns(
        pl.when(~c("has")).then(0.0).when(both & c("joint")).then(first_own).otherwise(c("own")).alias("amount")
    ).select("hh", "line", "spouse", "x", "amount")
    masked = truth.with_columns(
        pl.when(pl.Series(rng.random(n) < 0.3)).then(None).otherwise(c("amount")).alias("amount")
    )
    return truth, masked


def same_share(d: pl.DataFrame) -> pl.DataFrame:
    """Per couple: both positive, identical."""
    return (
        d.filter(c("spouse") > 0)
        .group_by("hh")
        .agg((c("amount") > 0).all().alias("both"), (c("amount").max() == c("amount").min()).alias("same"))
    )


truth6, d6 = joint_couples(5000)
touched = d6.filter(c("spouse") > 0).group_by("hh").agg(c("amount").null_count().alias("n")).filter(c("n") > 0).select("hh")
t6 = same_share(truth6).join(touched, on="hh").filter(c("both"))
share_true = t6["same"].mean()
logger.info(f"true share identical, both positive with a missing member: {share_true:.3f} ({t6.height} couples)")
group6 = {"couple": SRMI.Group.pairs(unit="hh", line="line", pointer="spouse", sources=["amount"])}
cases6 = {
    "ols": (Variable.ModelType.Regression, Parameters.Regression(model=Parameters.RegressionModel.OLS)),
    "lgbm": (Variable.ModelType.LightGBM, Parameters.LightGBM(parameters=dict(lgbm, objective="regression"))),
}
for case, (modeltype, parameters) in cases6.items():
    share = {}
    for use_shared in (True, False):
        tag = f"{case} shared={use_shared}"
        df6, (yn, value) = Variable.two_part(
            d6, "amount", model=["x", "couple_n_oth"], modeltype=modeltype, parameters=parameters
        )
        value.within_unit = False
        if use_shared:
            df6, value = Variable.shared_value(df6, value, group6, "couple")
        else:
            value = [value]
        srmi6 = SRMI(
            df=df6,
            variables=[yn, *value],
            index=["hh", "line"],
            groups=group6,
            replication=SRMI.Replication(n_implicates=1, n_iterations=3, seed=20261221),
            parallel=SRMI.Parallel(enabled=False),
            bootstrap=SRMI.Bootstrap(enabled=False),
            storage=SRMI.Storage(path_model=f"{path_scratch}/py_srmi_groups_shared_{case}_{use_shared}", force_start=True),
        )
        srmi6.run()
        out = nw.from_native(srmi6.df_implicates[0]).lazy().collect().to_native()
        check(out["amount"].null_count() == 0, f"{tag}: amount has nulls")
        leftover = [col for col in out.columns if col.startswith("___couple_amount")]
        check(not leftover, f"{tag}: helper columns left: {leftover}")
        j = out.join(d6.select("hh", "line", c("amount").alias("obs")), on=["hh", "line"]).join(
            truth6.select("hh", "line", c("amount").alias("true")), on=["hh", "line"]
        )
        check(j.filter(c("obs").is_not_null() & (c("amount") != c("obs"))).height == 0, f"{tag}: observed changed")
        s6 = same_share(out).join(touched, on="hh").filter(c("both"))
        share[use_shared] = s6["same"].mean()
        imp = j.filter(c("obs").is_null())
        rate = (imp["amount"] > 0).mean(), (imp["true"] > 0).mean()
        level = (
            imp.filter(c("amount") > 0)["amount"].log().mean(),
            imp.filter(c("true") > 0)["true"].log().mean(),
        )
        logger.info(
            f"{tag}: share identical {share[use_shared]:.3f} ({s6.height} couples), "
            f"rate {rate[0]:.3f} vs true {rate[1]:.3f}, mean log {level[0]:.3f} vs true {level[1]:.3f}"
        )
        check(abs(rate[0] - rate[1]) < 0.05, f"{tag}: rate {rate[0]:.3f} vs {rate[1]:.3f}")
        check(abs(level[0] - level[1]) < 0.15, f"{tag}: mean log {level[0]:.3f} vs {level[1]:.3f}")
    #   ~550 couples: sd of the difference ~0.035 (sampling + the draws)
    check(abs(share[True] - share_true) < 0.12, f"{case}: shared {share[True]:.3f} vs true {share_true:.3f}")
    check(share[False] < 0.1, f"{case}: identical without shared_value {share[False]:.3f}")

#   7) detect_shared_values (on the true values: both reported in every pair)
logger.info("=== 7) detect_shared_values ===")
heaped = truth6.with_columns(
    pl.Series("heaped", rng.choice([1000.0, 2000.0, 5000.0], size=truth6.height)),
    (c("x") + 5).alias("x5"),
)
found = {r["variable"]: r for r in detect_shared_values(heaped, group6, "couple", ["amount", "x5", "heaped"]).iter_rows(named=True)}
check(found["amount"]["shared"], f"amount not flagged: {found['amount']}")
check(not found["x5"]["shared"] and found["x5"]["share_same"] == 0, f"x5 flagged: {found['x5']}")
check(not found["heaped"]["shared"] and abs(found["heaped"]["chance"] - 1 / 3) < 0.02, f"heaped: {found['heaped']}")
check(abs(found["heaped"]["excess"]) < 0.08, f"heaped excess {found['heaped']['excess']:.3f}")

#   8) Rounds over nested groups that share the unit id: a model with both
#       household and couple features runs its rounds over households
from survey_kit.imputation.groups import rounds_group, with_features

check(
    rounds_group(groups, with_features(df, groups), ["hh", "couple"]) == "hh",
    "rounds for hh + couple features aren't over hh",
)

if failures:
    raise AssertionError("\n".join(failures))
logger.info("srmi_groups: all checks passed")
