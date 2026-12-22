import polars as pl

from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit import logger, config
from survey_kit.utilities.random import RandomData


# %%
# One variable of each kind: continuous (income), binary (employed), and
#   the two kinds of categories, which have to be declared: nothing in the
#   data says what order education's levels go in, or that region's text
#   is a fixed set of categories
education_levels = ["less_than_hs", "hs_grad", "some_college", "bachelors_plus"]
df = (
    RandomData(n_rows=4_000, seed=20260913)
    .index("person_id")
    .normal("x1")
    .normal("x2")
    .normal("income", mean=40_000 + 8_000 * pl.col("x1"), sd=5_000)
    .normal("u", mean=0.5 * pl.col("x1"))
    .normal("education_score", mean=0.7 * pl.col("x1"))
    .choice("region", ["northeast", "midwest", "south", "west"])
    .with_columns(
        employed=(pl.col("u") > 0.5).cast(pl.Int64),
        education=pl.col("education_score").qcut(4, labels=education_levels).cast(pl.String),
    )
    .drop("u", "education_score")
    .missing("income", 0.2)
    .missing("employed", 0.15)
    .missing(["education", "region"], 0.2)
    .to_df(compress=False)
)


# %%
logger.info("Declare the two categorical variables explicitly")
logger.info(
    "'education' is ORDERED - category order has to be given, there's no way to "
    "infer it from the data"
)
logger.info("'region' is UNORDERED - just needs to be flagged as categorical")

srmi = SRMI.simple_model(
    df=df,
    index="person_id",
    classes={
        "education": Variable.Class.ordered_categorical,
        "region": Variable.Class.unordered_categorical,
    },
    ordered_categories={"education": education_levels},
    replication=SRMI.Replication(n_implicates=1, n_iterations=1),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/tutorial_simple_model_variable_types",
        force_start=True,
    ),
)

for v in srmi.variables:
    logger.info(f"  {v.impute_var}: modeltype={v.modeltype.name}")

# %%
logger.info("income and employed weren't declared - auto-detected as continuous/binary")
logger.info(
    "Both default to LightGBM. Override the model for just one class with model= - "
    "here, use RandomForest for every continuous variable instead"
)

srmi_override = SRMI.simple_model(
    df=df,
    index="person_id",
    classes={
        "education": Variable.Class.ordered_categorical,
        "region": Variable.Class.unordered_categorical,
    },
    ordered_categories={"education": education_levels},
    model={Variable.Class.continuous: Variable.ModelType.RandomForest},
    replication=SRMI.Replication(n_implicates=1, n_iterations=1),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/tutorial_simple_model_variable_types_override",
        force_start=True,
    ),
)
for v in srmi_override.variables:
    logger.info(f"  {v.impute_var}: modeltype={v.modeltype.name}")

# %%
logger.info(
    "For full control over a model's own settings, pass (ModelType, parameters) "
    "instead of a bare ModelType - here, XGBoost with a smaller cv_folds setting"
)
custom_parameters = Parameters.XGBoost(cv_folds=3, error=Parameters.ErrorDraw.pmm)

srmi_custom = SRMI.simple_model(
    df=df,
    index="person_id",
    variables_to_impute=["income"],
    model={Variable.Class.continuous: (Variable.ModelType.XGBoost, custom_parameters)},
    replication=SRMI.Replication(n_implicates=1, n_iterations=1),
    storage=SRMI.Storage(
        path_model=f"{config.path_temp_files}/tutorial_simple_model_variable_types_custom",
        force_start=True,
    ),
)
v_income = srmi_custom.variables[0]
logger.info(f"  income: modeltype={v_income.modeltype.name}, cv_folds={v_income.parameters['cv_folds']}")

# %%
logger.info("Run the first (fully auto + declared categoricals) version end to end")
srmi.run()
