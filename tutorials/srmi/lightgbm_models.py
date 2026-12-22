import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.utilities.tuning import Tuner, HyperparameterSpace, IntRange, FloatRange
from survey_kit.tutorials.data import synthetic_survey
from survey_kit import logger, config


# %%
# Earnings among workers: skewed, with a spread that grows with age and
#   self-employment - the case where quantile models help. We make our own
#   missing values here and keep the true ones to compare
rd = synthetic_survey(missing=False).missing("ern_val", 0.3, where=pl.col("ern_yn"))
df = rd.to_df(compress=False).filter("ern_yn")
truth = rd.to_df(compress=False, missing=False).filter("ern_yn")
missing = df["ern_val"].is_null()
n_donors = df.height - missing.sum()
predictors = ["a_age", "a_sex", "a_hga", "gereg", "ern_se", "hrswk"]


def impute(name: str, parameters: dict) -> pl.DataFrame:
    srmi = SRMI(
        df=df,
        variables=[
            Variable(
                impute_var="ern_val",
                model=predictors,
                modeltype=Variable.ModelType.LightGBM,
                parameters=parameters,
            )
        ],
        index=["h_seq", "a_lineno"],
        replication=SRMI.Replication(n_implicates=1, n_iterations=1),
        parallel=SRMI.Parallel(enabled=False),
        storage=SRMI.Storage(path_model=f"{config.path_temp_files}/tutorial_lightgbm_{name}", force_start=True),
    )
    srmi.run()
    return srmi.df_implicates[0].collect()


def compare(name: str, completed: pl.DataFrame) -> pl.DataFrame:
    """The imputed values against the true ones, on the rows that were missing."""
    both = completed.filter(missing).select("ern_val").with_columns(
        true=truth.filter(missing)["ern_val"]
    )
    return both.select(
        pl.lit(name).alias("model"),
        pl.corr("ern_val", "true", method="spearman").alias("rank_corr_with_truth"),
        *[
            (pl.col("ern_val").quantile(q) / pl.col("true").quantile(q)).alias(f"p{int(q * 100)}_ratio")
            for q in (0.1, 0.5, 0.9)
        ],
    )


# %%
logger.info("Default: a regression model, then predicted mean matching - each recipient gets the")
logger.info("value of one of the 10 donors with the closest predictions")
logger.info("Untuned, LightGBM's settings (tree size, rounds, leaf size) scale with the number of")
logger.info("informative donors - smaller models for small samples - so the default is fast and")
logger.info("doesn't fit noise on a sample this size")
logger.info("Predictions for the donors are out-of-fold (cross-fitting): the donors are split into")
logger.info("folds, and each donor's prediction comes from a model that didn't see it, so donors")
logger.info("aren't matched on overfit predictions. cv_folds='auto' (the default) uses 3 folds")
logger.info(f"with 5,000+ informative donors and 5 below that ({n_donors:,} donors here, so {3 if n_donors >= 5_000 else 5})")
results = [compare("regression + pmm", impute("regression", Parameters.LightGBM()))]

# %%
logger.info("Quantile models: predict several quantiles of earnings, and match donors on all of")
logger.info("them - donors are similar in where they'd fall in the distribution, not just the mean")
quantiles = Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9])
results.append(compare("quantiles + pmm", impute("quantiles", quantiles)))

# %%
logger.info("Tuning: search the hyperparameters once per variable, before the run (optuna).")
logger.info("Each trial holds out one fold's share of the donors, so it trains on as many as a")
logger.info("cross-fit model will. Results are saved by variable and reused on later runs")
tuner = Tuner(
    space=HyperparameterSpace(
        num_leaves=IntRange(4, 64, log=True),
        min_data_in_leaf=IntRange(10, 200, log=True),
        learning_rate=FloatRange(0.02, 0.2, log=True),
        num_iterations=IntRange(50, 400, log=True),
    ),
    n_trials=15,
    path_save_dir=f"{config.path_temp_files}/tutorial_lightgbm_tuning",
    overwrite=True,  # retune each time this tutorial runs; leave False to reuse
)
tuned = Parameters.LightGBM(quantiles=[0.1, 0.25, 0.5, 0.75, 0.9], tune=True, tuner=tuner)
results.append(compare("tuned quantiles + pmm", impute("tuned", tuned)))

# %%
logger.info("How close the imputed values are to the truth (ratios of 1 are best)")
logger.info(pl.concat(results))
logger.info("Tuning isn't guaranteed to win: it's scored on prediction error, not on how well the")
logger.info("imputed values match, the scaled defaults are already reasonable, and one draw is noisy.")
logger.info("It's worth its time for large, important variables, or to check the defaults")
