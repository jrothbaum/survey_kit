"""
simple_model(): impute every column with missing values, without listing them.
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.tutorials.data import synthetic_survey

c = pl.col
pl.Config.set_tbl_cols(-1)

# %%
# The synthetic survey, one row per adult, with education and region as text
levels = ["less than high school", "high school", "some college", "college"]
regions = ["Northeast", "Midwest", "South", "West"]
df = synthetic_survey(n_households=2_000).to_df(compress=False)
df = df.with_row_index("person_id").select(
    "person_id",
    age="a_age",
    sex="a_sex",
    #   Missing for one person in ten
    education=pl.when(c("person_id") % 10 > 0).then(
        c("a_hga").replace_strict(dict(enumerate(levels, start=1)), return_dtype=pl.String)
    ),
    region=c("gereg").replace_strict(dict(enumerate(regions, start=1)), return_dtype=pl.String),
    insured="hi_yn",
    has_interest="int_yn",
    interest="int_val",
)
logger.info(df.head(5))
logger.info(df.null_count())

# %%
logger.info("Tell it what it can't work out from the data, and it does the rest")
srmi = SRMI.simple_model(
    df=df,
    index="person_id",
    #   education is a category, with an order
    classes={"education": Variable.Class.ordered_categorical},
    ordered_categories={"education": levels},
    #   interest is "any? how much?"
    yn_pairs={"interest": "has_interest"},
    #   region is text, and only used as a predictor
    categorical_predictors=["region"],
    #   Keep a column out of one variable's model
    exclude={"insured": ["interest"]},
    replication=SRMI.Replication(n_implicates=2, n_iterations=2, seed=1234),
)

# %%
logger.info("Check what it chose before running it")
logger.info(srmi.simple_model_summary().select("variable", "class", "class_from", "modeltype", "predictors"))

logger.info("Does any predictor give a variable away? (none, if this is empty)")
logger.info(srmi.pre_check())

# %%
srmi.run()
first = srmi.df_implicates[0].lazy().collect()
logger.info("Nothing is missing:")
logger.info(first.select(c(df.columns).null_count()))
logger.info("Interest is 0 for everyone without any:")
logger.info(first.group_by("has_interest").agg(smallest=c("interest").min(), largest=c("interest").max()))
