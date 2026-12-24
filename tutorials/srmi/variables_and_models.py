import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.tutorials.data import synthetic_survey
from survey_kit.utilities.dataframe import summary
from survey_kit import logger, config


# %%
# The tutorials' survey: adults in households, with the questions and
#   nonresponse of a CPS ASEC-like file. This page imputes the earnings
#   block (worked? hours, earnings) and health insurance
df = synthetic_survey().to_df(compress=False).select(
    "h_seq", "a_lineno", "a_age", "a_sex", "a_hga", "gereg", "ern_yn", "hrswk", "ern_val", "hi_yn"
)
_ = summary(df)

# %%
logger.info("One Variable per column to impute: its model, and how to draw values")
logger.info("Each variable can use a different method - all in one SRMI run")

demographics = ["a_age", "a_sex", "a_hga", "gereg"]

v_worked = Variable(
    impute_var="ern_yn",
    model=demographics,
    modeltype=Variable.ModelType.Regression,
    #   Logit, then a predicted-mean-matching draw from similar donors
    parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
)

v_hours = Variable(
    impute_var="hrswk",
    model=demographics,
    #   Only workers: imputed where ern_yn is True, 0 where not (see the
    #       Who Was Asked tutorial)
    parent="ern_yn",
    #   Predictive mean matching (Regression's default draw): OLS, then
    #       a donor among the 10 nearest predictions
    modeltype=Variable.ModelType.Regression,
    parameters=Parameters.Regression(parameters_pmm=Parameters.pmm(knearest=10)),
)

v_earnings = Variable(
    impute_var="ern_val",
    #   An R-style formula works too
    model="~a_age + a_sex + a_hga + C(gereg) + hrswk",
    parent="ern_yn",
    modeltype=Variable.ModelType.LightGBM,
    parameters=Parameters.LightGBM(error=Parameters.ErrorDraw.pmm),
)

v_insured = Variable(
    impute_var="hi_yn",
    modeltype=Variable.ModelType.HotDeck,
    #   Donors match on these cells; with sequential_drop (the default) a
    #       recipient with no donor in its cell tries coarser cells
    parameters=Parameters.HotDeck(model_list=["gereg", "ern_yn", "a_hga"]),
)

# %%
logger.info("SRMI runs them in order, iterating so each sees the others' imputes")
srmi = SRMI(
    df=df,
    variables=[v_worked, v_hours, v_earnings, v_insured],
    index=["h_seq", "a_lineno"],
    replication=SRMI.Replication(n_implicates=2, n_iterations=3),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/tutorial_variables_and_models",
        force_start=True,
    ),
)
srmi.run()

# %%
logger.info("srmi.df_implicates: one completed dataframe per implicate")
completed = srmi.df_implicates[0].collect()
_ = summary(completed)

logger.info("Anything that needed attention during the run")
logger.info(srmi.warnings())

# %%
logger.info("Other model families plug in the same way:")
logger.info("  Variable.ModelType.RandomForest / XGBoost / CatBoost with Parameters.RandomForest() etc.")
logger.info("  Variable.ModelType.SklearnModel with any scikit-learn-style estimator")
logger.info("  Variable.ModelType.Multinomial / OrderedCategorical for categories")
