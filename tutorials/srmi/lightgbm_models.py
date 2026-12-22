import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.utilities.tuning import Tuner, HyperparameterSpace, IntRange, FloatRange
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import logger, config


# %%
# Skewed earnings whose spread depends on the predictors - the case where
#   LightGBM's quantile models help. We keep the true values to compare.
set_seed(20261221)
rng = RandomNumberGenerator()
n = 6_000

age = rng.integers(18, 65, size=n)
x = rng.normal(size=n)
z = rng.normal(size=n)
spread = 0.3 + 0.3 * (x > 0) + 0.004 * (age - 18)
earnings = (30_000 * (1 + 0.3 * x.clip(-2)) * rng.lognormal(sigma=spread, size=n)).round()

truth = pl.DataFrame({"id": range(n), "age": age, "x": x, "z": z, "earnings": earnings})
missing = pl.Series(rng.random(n) < 0.3)
df = truth.with_columns(pl.when(missing).then(None).otherwise(pl.col("earnings")).alias("earnings"))


def impute(name: str, parameters: dict) -> pl.DataFrame:
    srmi = SRMI(
        df=df,
        variables=[
            Variable(
                impute_var="earnings",
                model=["age", "x", "z"],
                modeltype=Variable.ModelType.LightGBM,
                parameters=parameters,
            )
        ],
        index="id",
        replication=SRMI.Replication(n_implicates=1, n_iterations=1),
        parallel=SRMI.Parallel(enabled=False),
        storage=SRMI.Storage(path_model=f"{config.path_temp_files}/tutorial_lightgbm_{name}", force_start=True),
    )
    srmi.run()
    return srmi.df_implicates[0].collect()


def compare(name: str, completed: pl.DataFrame) -> pl.DataFrame:
    """The imputed values against the true ones, on the rows that were missing."""
    both = completed.filter(missing).select("earnings").with_columns(
        true=truth.filter(missing)["earnings"]
    )
    return both.select(
        pl.lit(name).alias("model"),
        pl.corr("earnings", "true", method="spearman").alias("rank_corr_with_truth"),
        *[
            (pl.col("earnings").quantile(q) / pl.col("true").quantile(q)).alias(f"p{int(q * 100)}_ratio")
            for q in (0.1, 0.5, 0.9)
        ],
    )


# %%
logger.info("Default: a regression model, then predicted mean matching - each recipient gets the")
logger.info("value of one of the 10 donors with the closest predictions")
logger.info("Predictions for the donors are out-of-fold (cross-fitting): the donors are split into")
logger.info("folds, and each donor's prediction comes from a model that didn't see it, so donors")
logger.info("aren't matched on overfit predictions. cv_folds='auto' (the default) uses 3 folds")
logger.info("with 5,000+ informative donors and 5 below that (4,200 donors here, so 5)")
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
