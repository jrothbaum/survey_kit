import narwhals as nw
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.groups import detect_shared_values
from survey_kit.utilities.random import RandomData
from survey_kit import logger, config


# %%
# Households: a householder (line 1), a spouse in 60% of them, then 0-2
#   others. Spouses' earnings are related, half of couples with interest
#   hold one joint account (the same amount), and SNAP is asked once per
#   household
c = pl.col
couple_with_interest = (c("spouse") > 0) & (c("has_interest").cast(pl.Int8).sum().over("hh_id") >= 2)
df = (
    RandomData.households(n_households=5_000, seed=20261221, spouse_share=0.6, others=(0, 2))
    .normal("x")
    .normal("hh_effect", by="hh_id")
    .normal("earnings", mean=10.3 + 0.5 * c("x") + 0.5 * c("hh_effect"), sd=0.4)
    .normal("has_interest", mean=c("x") + c("hh_effect"))
    .np_distribution("interest", "lognormal", mean=6, sigma=0.8)
    .bernoulli("joint", 0.5, by="hh_id")
    .bernoulli("snap_anyway", 0.03, by="hh_id")
    .with_columns(
        earnings=c("earnings").exp().round(),
        has_interest=c("has_interest") > 0.5,
        interest=c("interest").round(),
    )
    .with_columns(
        interest=pl.when(~c("has_interest")).then(0.0)
        .when(couple_with_interest & c("joint"))
        .then(c("interest").filter(c("line") == 1).first().over("hh_id"))
        .otherwise(c("interest")),
        snap=(c("earnings").sum().over("hh_id") < 40_000) | c("snap_anyway"),
    )
    .drop("hh_effect", "has_interest", "joint", "snap_anyway")
    .missing(["earnings", "interest"], 0.25)
    #   A household item is missing for the whole household
    .missing("snap", 0.25, by="hh_id")
    .to_df(compress=False)
)
logger.info(f"{df.height:,} people in {df['hh_id'].n_unique():,} households")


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
