import narwhals as nw
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import logger, config


# %%
# Survey questions often depend on earlier answers: only people who worked
#   are asked whether they were self-employed, only the self-employed how
#   much they made, and only people 62+ about retirement income
set_seed(20261221)
rng = RandomNumberGenerator()
n = 3_000

age = rng.integers(18, 85, size=n)
x = rng.normal(size=n)
worked = x - 0.03 * (age - 50) + rng.normal(size=n) > -0.5
self_employed = worked & (rng.random(n) < 0.15)
se_income = (30_000 * rng.lognormal(sigma=0.8, size=n)).round()
any_wages = worked & ~self_employed | (self_employed & (rng.random(n) < 0.3))
wages = (45_000 * (1 + 0.2 * x).clip(0.2) * rng.lognormal(sigma=0.5, size=n)).round()
retirement = ((age >= 62) & (rng.random(n) < 0.5)) * (20_000 * rng.lognormal(sigma=0.6, size=n)).round()

df = pl.DataFrame(
    {
        "id": range(n),
        "age": age,
        "x": x,
        "worked": worked,
        "self_employed": self_employed,
        "se_income": se_income * self_employed,
        "wages": wages * any_wages,
        "retirement": retirement,
    }
)

#   Missing answers: a missing "worked" leaves everything about work
#       unknown; the rest are also missing on some rows
missing = {c: rng.random(n) < 0.2 for c in df.columns[3:]}
missing["self_employed"] |= missing["worked"]
missing["se_income"] |= missing["self_employed"]
missing["wages"] |= missing["worked"]
missing["retirement"] &= age >= 62  # under 62 isn't asked
df = df.with_columns(
    pl.when(pl.Series(m)).then(None).otherwise(pl.col(c)).alias(c) for c, m in missing.items()
)

# %%
logger.info("parent=: a variable exists only where its parent is True")
logger.info("  - donors and recipients are restricted to the parent's 'yes'")
logger.info("  - wherever the parent is 'no' (including newly imputed 'no's), it's set to")
logger.info("    False/0 (or no_value=...) before each imputation")
logger.info("  - chains need nothing more: self_employed needs worked, se_income needs self_employed")

predictors = ["age", "x", "worked", "self_employed", "se_income", "wages", "retirement"]
logit = Parameters.Regression(model=Parameters.RegressionModel.Logit)
lightgbm = Parameters.LightGBM()

variables = [
    Variable(impute_var="worked", model=predictors, modeltype=Variable.ModelType.Regression, parameters=logit),
    Variable(
        impute_var="self_employed",
        model=predictors,
        parent="worked",
        modeltype=Variable.ModelType.Regression,
        parameters=logit,
    ),
    Variable(
        impute_var="se_income",
        model=predictors,
        parent="self_employed",
        modeltype=Variable.ModelType.LightGBM,
        parameters=lightgbm,
    ),
]

# %%
logger.info("two_part(): a y/n ('any wages?') and the amount among the yeses")
logger.info("  parent='worked' makes the y/n a child of worked; the amount is the y/n's child")
df, wage_variables = Variable.two_part(
    df,
    "wages",
    model=predictors,
    modeltype=Variable.ModelType.LightGBM,
    parameters=lightgbm,
    parent="worked",
)
variables += wage_variables

# %%
logger.info("A fixed universe (no imputed parent) is just Sample(Where=...)")
variables.append(
    Variable(
        impute_var="retirement",
        model=predictors,
        sample=Variable.Sample(Where=nw.col("age") >= 62),
        modeltype=Variable.ModelType.LightGBM,
        parameters=lightgbm,
    )
)

srmi = SRMI(
    df=df,
    variables=variables,
    index="id",
    replication=SRMI.Replication(n_implicates=2, n_iterations=3),
    parallel=SRMI.Parallel(enabled=False),
    storage=SRMI.Storage(path_model=f"{config.path_temp_files}/tutorial_universes", force_start=True),
)
srmi.run()

# %%
logger.info("Predictors: each variable drops its ancestors (constant in its universe) and")
logger.info("descendants (defined only inside its universe) - so 'worked' isn't predicted from")
logger.info("self_employed or wages, which would give the answer away")
for variable in srmi.variables:
    logger.info(f"  {variable.impute_var:>16}: {variable.model}")

# %%
logger.info("Every implicate is consistent with its own imputed parents")
completed = srmi.df_implicates[0].collect()
logger.info(
    completed.select(
        self_employed_not_working=(~pl.col("worked") & pl.col("self_employed")).sum(),
        se_income_not_self_employed=(~pl.col("self_employed") & (pl.col("se_income") != 0)).sum(),
        wages_not_working=(~pl.col("worked") & (pl.col("wages") != 0)).sum(),
        missing_values=pl.sum_horizontal(pl.all().is_null().sum()),
    )
)
logger.info("Means among the people each question applies to")
logger.info(
    completed.select(
        worked=pl.col("worked").mean(),
        self_employed=pl.col("self_employed").filter("worked").mean(),
        se_income=pl.col("se_income").filter("self_employed").mean(),
        wages=pl.col("wages").filter("worked").mean(),
        retirement=pl.col("retirement").filter(pl.col("age") >= 62).mean(),
    )
)
