import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.groups import detect_shared_values
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import logger, config


# %%
# Households: a householder (line 1), a spouse in 60% of them, then 0-2
#   others. Spouses' earnings are related, half of couples with interest
#   hold one joint account (the same amount), and SNAP is asked once per
#   household
set_seed(20261221)
rng = RandomNumberGenerator()
n_hh = 5_000

married = rng.random(n_hh) < 0.6
size = 1 + married + rng.integers(0, 3, size=n_hh)
hh_id = np.repeat(np.arange(n_hh), size)
line = np.concatenate([np.arange(1, s + 1) for s in size])
spouse = np.where(married[hh_id] & (line <= 2), 3 - line, 0)
n = len(hh_id)

x = rng.normal(size=n)
hh_effect = rng.normal(size=n_hh)[hh_id]
earnings = np.exp(10.3 + 0.5 * x + 0.5 * hh_effect + 0.4 * rng.normal(size=n)).round()
has_interest = x + hh_effect + rng.normal(size=n) > 0.5
own_interest = np.exp(6 + 0.8 * rng.normal(size=n)).round()

df = pl.DataFrame(
    {"hh_id": hh_id, "line": line, "spouse": spouse, "x": x, "earnings": earnings,
     "has_interest": has_interest, "own_interest": own_interest,
     "joint": rng.random(n_hh)[hh_id] < 0.5}
)
c = pl.col
couple = (c("spouse") > 0) & (c("has_interest").cast(pl.Int8).sum().over("hh_id") >= 2)
df = df.with_columns(
    interest=pl.when(~c("has_interest")).then(0.0)
    .when(couple & c("joint")).then(c("own_interest").filter(c("line") == 1).first().over("hh_id"))
    .otherwise(c("own_interest"))
).with_columns(
    snap=(c("earnings").sum().over("hh_id") < 40_000) | pl.Series(rng.random(n_hh)[hh_id] < 0.03)
).drop("has_interest", "own_interest", "joint")

missing_hh = pl.Series(rng.random(n_hh) < 0.25)[hh_id]
df = df.with_columns(
    pl.when(pl.Series(rng.random(n) < 0.25)).then(None).otherwise(c("earnings")).alias("earnings"),
    pl.when(pl.Series(rng.random(n) < 0.25)).then(None).otherwise(c("interest")).alias("interest"),
    #   A household item is missing for the whole household
    pl.when(missing_hh).then(None).otherwise(c("snap")).alias("snap"),
)
logger.info(f"{n:,} people in {n_hh:,} households")

# %%
logger.info("Groups: rows that belong together. Each source variable v gets features from")
logger.info("the OTHER members, kept up to date as v is imputed:")
logger.info("  {group}_oth_{v}: their sum,  {group}_n_oth: how many there are")
groups = {
    "hh": SRMI.Group(
        index="hh_id",
        sources=["earnings"],
        #   The row that holds household-level variables
        representative=nw.col("line") == 1,
        total=True,  # also hh_tot_earnings, the sum over everyone
    ),
    #   Spouses, from each row's pointer to its spouse's line number
    "couple": SRMI.Group.pairs(unit="hh_id", line="line", pointer="spouse", sources=["earnings", "interest"]),
}

# %%
logger.info("Which amounts do couples often hold at exactly the same value?")
logger.info(detect_shared_values(df, groups, "couple", ["earnings", "interest"]))

# %%
ols = Parameters.Regression()
logit = Parameters.Regression(model=Parameters.RegressionModel.Logit)

logger.info("earnings: its own spouse feature (couple_oth_earnings) is in the model, so a couple")
logger.info("with both spouses missing is drawn one spouse at a time - the second sees the first's draw")
v_earnings = Variable(
    impute_var="earnings",
    model=["x", "couple_oth_earnings", "couple_n_oth", "hh_n_oth"],
    modeltype=Variable.ModelType.Regression,
    parameters=ols,
)

logger.info("interest: a two-part variable (any? how much?), and shared_value splits the amount into")
logger.info("the first spouse's, whether the second's is the same (joint account), and the second's if not")
df, (v_interest_yn, v_interest) = Variable.two_part(
    df, "interest", model=["x", "earnings", "hh_oth_earnings", "couple_n_oth"],
    modeltype=Variable.ModelType.Regression, parameters=ols,
)
df, interest_draws = Variable.shared_value(df, v_interest, groups, "couple")

logger.info("snap: a household variable - fit and drawn on householders, copied to every member")
v_snap = Variable(
    impute_var="snap",
    model=["hh_tot_earnings", "hh_n_oth"],
    unit="hh",
    modeltype=Variable.ModelType.Regression,
    parameters=logit,
)

srmi = SRMI(
    df=df,
    variables=[v_earnings, v_interest_yn, *interest_draws, v_snap],
    index=["hh_id", "line"],
    groups=groups,
    replication=SRMI.Replication(n_implicates=2, n_iterations=3),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(path_model=f"{config.path_temp_files}/tutorial_households", force_start=True),
)
srmi.run()

# %%
completed = srmi.df_implicates[0].collect()
both_missing = df.filter(c("spouse") > 0).group_by("hh_id").agg(
    c("earnings").is_null().all().alias("both_missing"),
    c("interest").is_null().any().alias("any_interest_missing"),
)
pairs = (
    completed.filter(c("spouse") > 0)
    .sort("line")
    .group_by("hh_id")
    .agg(
        c("earnings").log().first().alias("log_earn_1"),
        c("earnings").log().last().alias("log_earn_2"),
        ((c("interest") > 0).all() & (c("interest").min() == c("interest").max())).alias("same_interest"),
        (c("interest") > 0).all().alias("both_interest"),
    )
    .join(both_missing, on="hh_id")
)


def spouse_correlation(d: pl.DataFrame) -> float:
    return d.select(pl.corr("log_earn_1", "log_earn_2")).item()


logger.info("Spouses' log earnings correlation")
logger.info(f"  both reported:          {spouse_correlation(pairs.filter(~c('both_missing'))):.2f}")
logger.info(f"  both imputed:           {spouse_correlation(pairs.filter(c('both_missing'))):.2f}")
both_interest = pairs.filter(c("both_interest"))
logger.info("Couples who both have interest, holding the same amount")
logger.info(f"  no interest imputed:    {both_interest.filter(~c('any_interest_missing'))['same_interest'].mean():.2f}")
logger.info(f"  some interest imputed:  {both_interest.filter(c('any_interest_missing'))['same_interest'].mean():.2f}")
logger.info(
    "Households whose members disagree on snap: "
    f"{completed.group_by('hh_id').agg(c('snap').n_unique()).filter(c('snap') > 1).height}"
)
