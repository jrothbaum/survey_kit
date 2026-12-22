import narwhals as nw
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.groups import detect_shared_values
from survey_kit.tutorials.data import synthetic_survey
from survey_kit import logger, config

c = pl.col

# %%
# Households: spouses' earnings are related, many couples with interest
#   hold one joint account (the same amount), and SNAP is asked once per
#   household
df = synthetic_survey().to_df(compress=False).select(
    "h_seq", "a_lineno", "a_spouse", "a_age", "a_sex", "a_hga", "gereg",
    "ern_yn", "ern_val", "int_yn", "int_val", "hfoodsp",
)

# %%
logger.info("Groups: rows that belong together. Each source variable v gets features from")
logger.info("the OTHER members, kept up to date as v is imputed:")
logger.info("  {group}_oth_{v}: their sum,  {group}_n_oth: how many there are")
groups = {
    "hh": SRMI.Group(
        index="h_seq",
        sources=["ern_val"],
        #   The row that holds household-level variables
        representative=nw.col("a_lineno") == 1,
        total=True,  # also hh_tot_ern_val, the sum over everyone
    ),
    #   Spouses, from each row's pointer to its spouse's line number
    "couple": SRMI.Group.pairs(unit="h_seq", line="a_lineno", pointer="a_spouse", sources=["ern_val", "int_val"]),
}

# %%
logger.info("Which amounts do couples often hold at exactly the same value?")
logger.info(detect_shared_values(df, groups, "couple", ["ern_val", "int_val"]))

# %%
demographics = ["a_age", "a_sex", "a_hga", "gereg", "couple_n_oth", "hh_n_oth"]
ols = Parameters.Regression()
logit = Parameters.Regression(model=Parameters.RegressionModel.Logit)

v_worked = Variable(impute_var="ern_yn", model=demographics, modeltype=Variable.ModelType.Regression, parameters=logit)

logger.info("ern_val: its own spouse feature (couple_oth_ern_val) is in the model, so a couple")
logger.info("with both spouses missing is drawn one spouse at a time - the second sees the first's draw")
v_earnings = Variable(
    impute_var="ern_val",
    model=demographics + ["couple_oth_ern_val"],
    parent="ern_yn",
    modeltype=Variable.ModelType.Regression,
    parameters=ols,
)

logger.info("interest: a two-part variable (any? how much?), and shared_value splits the amount into")
logger.info("the first spouse's, whether the second's is the same (joint account), and the second's if not")
df, (v_int_yn, v_int_val) = Variable.two_part(
    df, "int_val", yn_var="int_yn", model=demographics + ["ern_val", "hh_oth_ern_val"],
    modeltype=Variable.ModelType.Regression, parameters=ols,
)
df, interest_draws = Variable.shared_value(df, v_int_val, groups, "couple")

logger.info("hfoodsp (SNAP): a household variable - fit and drawn on householders, copied to every member")
v_snap = Variable(
    impute_var="hfoodsp",
    model=["hh_tot_ern_val", "hh_n_oth", "gereg"],
    unit="hh",
    modeltype=Variable.ModelType.Regression,
    parameters=logit,
)

srmi = SRMI(
    df=df,
    variables=[v_worked, v_earnings, v_int_yn, *interest_draws, v_snap],
    index=["h_seq", "a_lineno"],
    groups=groups,
    replication=SRMI.Replication(n_implicates=2, n_iterations=3),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(path_model=f"{config.path_temp_files}/tutorial_households", force_start=True),
)
srmi.run()

# %%
completed = srmi.df_implicates[0].collect()
couples = df.filter(c("a_spouse") > 0).group_by("h_seq").agg(
    c("ern_val").is_null().all().alias("both_missing"),
    c("ern_val").is_null().any().alias("any_missing"),
    c("int_val").is_null().any().alias("any_interest_missing"),
)
pairs = (
    completed.filter(c("a_spouse") > 0)
    .sort("a_lineno")
    .group_by("h_seq")
    .agg(
        c("ern_val").log().first().alias("log_earn_1"),
        c("ern_val").log().last().alias("log_earn_2"),
        (c("ern_val") > 0).all().alias("both_work"),
        ((c("int_val") > 0).all() & (c("int_val").min() == c("int_val").max())).alias("same_interest"),
        (c("int_val") > 0).all().alias("both_interest"),
    )
    .join(couples, on="h_seq")
)


def spouse_correlation(d: pl.DataFrame) -> float:
    return d.filter("both_work").select(pl.corr("log_earn_1", "log_earn_2")).item()


logger.info("Spouses' log earnings correlation, couples who both work")
logger.info(f"  both reported:          {spouse_correlation(pairs.filter(~c('any_missing'))):.2f}")
logger.info(f"  both imputed:           {spouse_correlation(pairs.filter(c('both_missing'))):.2f}")
logger.info("Imputed couples are less alike than reported ones. The setup, not the within-unit")
logger.info("draws, is why:")
logger.info("  - ern_val's model is OLS (Parameters.Regression()'s default) on dollars, but spouses'")
logger.info("    earnings are related in logs, and a spouse who doesn't work enters as 0. A line in")
logger.info("    dollars captures only part of the relationship")
logger.info("  - the default draw, pmm, gives each recipient the value of one of the 10 donors with the")
logger.info("    closest predictions, so imputed values carry only what the model captures")
logger.info("  - few couples have both spouses missing, and this is one implicate, so it's noisy")
logger.info("Better: a model that fits the relationship - LightGBM, whose defaults scale to the")
logger.info("sample (tune=True does somewhat better; see the LightGBM page) - or more predictors")
both_interest = pairs.filter(c("both_interest"))
logger.info("Couples who both have interest, holding the same amount")
logger.info(f"  no interest imputed:    {both_interest.filter(~c('any_interest_missing'))['same_interest'].mean():.2f}")
logger.info(f"  some interest imputed:  {both_interest.filter(c('any_interest_missing'))['same_interest'].mean():.2f}")
logger.info(
    "Households whose members disagree on SNAP: "
    f"{completed.group_by('h_seq').agg(c('hfoodsp').n_unique()).filter(c('hfoodsp') > 1).height}"
)
