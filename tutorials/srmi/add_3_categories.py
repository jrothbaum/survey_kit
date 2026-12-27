"""
Imputing categories: education, which has an order, and occupation, which
doesn't. Each is imputed with one model, and then in steps.
"""

import polars as pl

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI
from survey_kit.tutorials.data import EDUCATION, OCCUPATIONS, synthetic_survey

c = pl.col
pl.Config.set_tbl_cols(-1)
pl.Config.set_tbl_rows(-1)
pl.Config.set_fmt_str_lengths(50)

#   The major group: professional, service, sales and office, or construction and production
major_group = c("occupation").cut([3600, 4700, 6000])

# %%
survey = synthetic_survey(n_households=4_000, categories=True)
names = dict(
    household_id="h_seq", person_number="a_lineno", age="a_age", sex="a_sex", region="gereg",
    education="education", worked="ern_yn", occupation="occupation", earnings="ern_val",
)  # fmt: skip
df = survey.to_df(compress=False).select(**names)
#   What everyone would have answered, to check the results against
truth = survey.to_df(compress=False, missing=False).select(**names)
logger.info(df.head(10))
logger.info(df.null_count())


# %%
def new_srmi() -> SRMI:
    return SRMI(
        df,
        index=["household_id", "person_number"],
        predictors=["age", "sex", "region"],
        categorical=["occupation", "region"],
        ordered={"education": EDUCATION},
        #   Small, for a test: start with 5 and 10 for real results
        n_implicates=2,
        n_iterations=3,
        seed=1234,
    )


logger.info("One model for each")
one_model = new_srmi()
one_model.add("education")
one_model.add_two_part("earnings", yn_var="worked")
one_model.add("occupation", universe="worked", no_value=0)
for variable in one_model.variables:
    logger.info(f"{variable.impute_var}: {variable.modeltype.name}")
one_model.run()

# %%
logger.info("In steps")
in_steps = new_srmi()
in_steps.add_category(
    "education",
    #   Finished high school? Then, for those who did: went to college? Then: finished?
    steps=[
        c("education") != "no diploma",
        c("education").is_in(["some college", "college"]),
        c("education") == "college",
    ],
)
in_steps.add_two_part("earnings", yn_var="worked")
#   The major group, and then the occupation of the person they were matched to
in_steps.add_category("occupation", universe="worked", no_value=0, steps=[major_group])
in_steps.run()

# %%
#   (an Enum, so the tables are from lowest to highest)
in_order = c("education").cast(pl.Enum(EDUCATION))
truth = truth.with_columns(in_order)
files = {}
for label, srmi in {"one model": one_model, "in steps": in_steps}.items():
    files[label] = [completed.lazy().with_columns(in_order).collect() for completed in srmi.df_implicates]


def compare(statistic) -> pl.DataFrame:
    """A statistic of each group, if everyone had answered and averaged over the completed files."""
    out = statistic(truth).rename({"value": "truth"})
    for label in ["one model", "in steps"]:
        average = pl.concat([statistic(file) for file in files[label]])
        average = average.group_by(out.columns[0]).agg(c("value").mean().alias(label))
        out = out.join(average, on=out.columns[0], how="left")
    return out.sort(out.columns[0]).with_columns(pl.selectors.float().round(3))


logger.info("Nothing is missing, and only workers have an occupation (all should be 0):")
for label in ["one model", "in steps"]:
    logger.info(
        files[label][0].select(
            missing=pl.sum_horizontal(pl.all().null_count()),
            occupation_but_no_work=(~c("worked") & (c("occupation") != 0)).sum(),
            work_but_no_occupation=(c("worked") & (c("occupation") == 0)).sum(),
        )
    )

logger.info("Share of people with each level of education")
logger.info(compare(lambda file: file.group_by("education").agg(value=pl.len() / file.height)))

logger.info("Share of people in each occupation")
shares = compare(lambda file: file.group_by("occupation").agg(value=pl.len() / file.height))
logger.info(shares.with_columns(name=c("occupation").replace_strict(OCCUPATIONS, default="(didn't work)")))

logger.info("Share of workers at each level of education who are in a professional occupation")
professional = c("occupation").is_between(1, 3600)
logger.info(compare(lambda file: file.filter("worked").group_by("education").agg(value=professional.mean())))
