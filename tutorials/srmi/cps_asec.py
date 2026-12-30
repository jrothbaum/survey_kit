"""Impute part of the 2025 CPS ASEC, using the file's own column names."""

import polars as pl
from survey_kit_data.census.cps_asec import cps_asec

from survey_kit import logger
from survey_kit.imputation.srmi import SRMI

c = pl.col
pl.Config.set_tbl_cols(-1)
pl.Config.set_float_precision(2)

# Each answer, and the flag that's above 0 if Census filled it in
FLAGS = {
    "ERN_YN": "I_ERNYN", "ERN_VAL": "I_ERNVAL",  # earnings
    "HRSWK": "I_HRSWK", "WKSWORK": "I_WKSWK",  # hours and weeks worked
    "DIV_YN": "I_DIVYN", "DIV_VAL": "I_DIVVAL",  # dividends
    "CAP_YN": "I_CAPYN", "CAP_VAL": "I_CAPVAL",  # capital gains
    "HFOODSP": "I_HFOODS",  # SNAP
}  # fmt: skip

# %% People 15 and over in 5% of households, with the filled-in answers set back to missing
asec = cps_asec(2025)
census = (
    asec["person"]
    .join(asec["hhld"], left_on="PH_SEQ", right_on="H_SEQ")
    .filter(c("A_AGE") >= 15, c("PH_SEQ").hash(seed=1) % 100 < 5)
    .with_columns(c("ERN_YN", "DIV_YN", "CAP_YN", "HFOODSP") == 1)
    .collect()
)
df = census.with_columns(pl.when(c(flag) == 0).then(name).alias(name) for name, flag in FLAGS.items())

# %% Settings for every variable
srmi = SRMI(
    df,
    index=["PH_SEQ", "A_LINENO"],
    weight="MARSUPWT",
    # Age, sex, education, race, marital status, work status, state, children
    predictors=["A_AGE", "A_SEX", "A_HGA", "PRDTRACE", "A_MARITL", "PEMLR", "GESTFIPS", "HUNDER18"],
    categorical=["PRDTRACE", "A_MARITL", "PEMLR", "GESTFIPS"],
    # Census filled in the whole questionnaire for these people
    missing=c("FL_665") != 1,
    household=SRMI.Household(
        unit="PH_SEQ", line="A_LINENO", partner="A_SPOUSE", head=c("A_EXPRRP").is_in([1, 2]),
        partner_in_every_model=["A_AGE", "A_HGA", "ERN_VAL"],
        household_in_every_model=["ERN_VAL"],
    ),
    # Couples can report the same amount, from a joint account
    shared="couple",
    bootstrap=SRMI.Bootstrap(index=["PH_SEQ"]),
    n_implicates=5,
    n_iterations=10,
    seed=1234,
)  # fmt: skip

# %% What to impute, in order
# Each occupation has its own effect, and small ones borrow from their major group
srmi.add_two_part("ERN_VAL", yn_var="ERN_YN", group_levels=["A_MJOCC", "PEIOOCC"])
srmi.add("HRSWK", universe="ERN_YN")
# Most people work all 52 weeks, so that's decided first, then the number for everyone else
srmi.add_category(
    "WKSWORK", universe="ERN_YN", no_value=0,
    ordered=True, steps=[c("WKSWORK") == 52, c("WKSWORK") >= 26], split_within=True,
)  # fmt: skip
srmi.add_two_part("DIV_VAL", yn_var="DIV_YN")
srmi.add_two_part("CAP_VAL", yn_var="CAP_YN", universe="DIV_YN")
# One answer for the household
srmi.add("HFOODSP", unit="hh")

# %% Look for problems, then impute
srmi.pre_check()
srmi.run()


# %% The people whose whole questionnaire was filled in: Census's values, and ours
def summarize(data, who):
    spouses = data.select("PH_SEQ", A_SPOUSE="A_LINENO", spouse="DIV_YN")
    return data.join(spouses, on=["PH_SEQ", "A_SPOUSE"], how="left").select(
        who=pl.lit(who),
        worked=c("ERN_YN").mean(),
        hours=c("HRSWK").filter("ERN_YN").mean(),
        all_year=(c("WKSWORK") == 52).filter("ERN_YN").mean(),
        dividends=c("DIV_YN").mean(),
        snap=c("HFOODSP").mean(),
        # How alike spouses are: do they both have dividends, or neither?
        spouses_dividends=pl.corr(c("DIV_YN").cast(pl.Int8), c("spouse").cast(pl.Int8)),
    )


filled_in = c("FL_665") != 1
ours = [summarize(data.lazy().filter(filled_in).collect(), "ours") for data in srmi.df_implicates]
logger.info(
    pl.concat([
        summarize(census.filter(~filled_in), "people who answered"),
        summarize(census.filter(filled_in), "Census"),
        pl.concat(ours).group_by("who").mean(),
    ])
)  # fmt: skip
