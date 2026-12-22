import narwhals as nw
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.tutorials.data import synthetic_survey
from survey_kit import logger, config


# %%
# Questions that depend on earlier answers: only people who worked are
#   asked about self-employment, hours and earnings, and only people 62+
#   about retirement income. A skipped "worked?" leaves all of it unknown
df = synthetic_survey().to_df(compress=False).select(
    "h_seq", "a_lineno", "a_age", "a_sex", "a_hga", "gereg",
    "ern_yn", "ern_se", "hrswk", "ern_val", "ret_yn", "ret_val",
)

# %%
logger.info("parent=: a variable exists only where its parent is True")
logger.info("  - donors and recipients are restricted to the parent's 'yes'")
logger.info("  - wherever the parent is 'no' (including newly imputed 'no's), it's set to")
logger.info("    False/0 (or no_value=...) before each imputation")

predictors = ["a_age", "a_sex", "a_hga", "gereg", "ern_yn", "ern_se", "hrswk", "ern_val", "ret_yn", "ret_val"]
logit = Parameters.Regression(model=Parameters.RegressionModel.Logit)
lightgbm = Parameters.LightGBM()

variables = [
    Variable(impute_var="ern_yn", model=predictors, modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(impute_var="ern_se", model=predictors, parent="ern_yn",
             modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(impute_var="hrswk", model=predictors, parent="ern_yn",
             modeltype=Variable.ModelType.LightGBM, parameters=lightgbm),
    Variable(impute_var="ern_val", model=predictors, parent="ern_yn",
             modeltype=Variable.ModelType.LightGBM, parameters=lightgbm),
]

# %%
logger.info("A fixed universe (no imputed parent) is just Sample(Where=...), and a parent")
logger.info("can sit inside one: ret_val needs ret_yn, which is only asked at 62+")
variables += [
    Variable(impute_var="ret_yn", model=predictors, sample=Variable.Sample(Where=nw.col("a_age") >= 62),
             modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(impute_var="ret_val", model=predictors, parent="ret_yn",
             modeltype=Variable.ModelType.LightGBM, parameters=lightgbm),
]

srmi = SRMI(
    df=df,
    variables=variables,
    index=["h_seq", "a_lineno"],
    replication=SRMI.Replication(n_implicates=2, n_iterations=3),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(path_model=f"{config.path_temp_files}/tutorial_universes", force_start=True),
)
srmi.run()

# %%
logger.info("Predictors: each variable drops its ancestors (constant in its universe) and")
logger.info("descendants (defined only inside its universe) - so ern_yn isn't predicted from")
logger.info("hours or earnings, which would give the answer away")
for variable in srmi.variables:
    logger.info(f"  {variable.impute_var:>8}: {variable.model}")

# %%
logger.info("Every implicate is consistent with its own imputed parents")
completed = srmi.df_implicates[0].collect()
c = pl.col
logger.info(
    completed.select(
        self_employed_not_working=(~c("ern_yn") & c("ern_se")).sum(),
        hours_not_working=(~c("ern_yn") & (c("hrswk") != 0)).sum(),
        earnings_not_working=(~c("ern_yn") & (c("ern_val") != 0)).sum(),
        retirement_under_62=(c("ret_yn") & (c("a_age") < 62)).sum(),
        missing_values=pl.sum_horizontal(pl.all().is_null().sum()),
    )
)
logger.info("Means among the people each question applies to")
logger.info(
    completed.select(
        ern_yn=c("ern_yn").mean(),
        ern_se=c("ern_se").filter("ern_yn").mean(),
        ern_val=c("ern_val").filter("ern_yn").mean(),
        ret_yn=c("ret_yn").filter(c("a_age") >= 62).mean(),
        ret_val=c("ret_val").filter("ret_yn").mean(),
    )
)
