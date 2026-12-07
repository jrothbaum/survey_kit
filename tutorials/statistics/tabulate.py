from functools import partial

import numpy as np
import polars as pl

from survey_kit.utilities.random import RandomData, set_seed, generate_seed
from survey_kit.utilities.dataframe import summary
from survey_kit.statistics.tabulate import tabulate
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.bootstrap import bayes_bootstrap
from survey_kit import logger

#   Print whole tables (polars truncates to 10 rows by default)
pl.Config.set_tbl_rows(50)

# %%
logger.info("Draw some random data: a region, an employment status, and income")
logger.info("   Region is missing for some rows, and status is missing (to be")
logger.info("   imputed later) for others")
set_seed(20261207)
n_rows = 2_000
n_replicates = 20

regions = ["Northeast", "Midwest", "South", "West"]
statuses = ["Employed", "Unemployed", "Not in labor force", "Armed forces"]

df = (
    RandomData(n_rows=n_rows, seed=generate_seed())
    .index("index")
    .integer("region_code", 0, 4)
    .float("u_status", 0, 1)
    .float("u_missing", 0, 1)
    .np_distribution("income", "lognormal", mean=10.5, sigma=0.8)
    .to_df()
)

c_u = pl.col("u_status")
df = df.with_columns(
    #   region_code 4 -> missing region
    region=pl.col("region_code").replace_strict(
        dict(enumerate(regions)), default=None, return_dtype=pl.String
    ),
    #   Armed forces is rare (0.4%)
    status=pl.when(pl.col("u_missing") < 0.15)
    .then(None)
    .when(c_u < 0.60)
    .then(pl.lit("Employed"))
    .when(c_u < 0.64)
    .then(pl.lit("Unemployed"))
    .when(c_u < 0.996)
    .then(pl.lit("Not in labor force"))
    .otherwise(pl.lit("Armed forces")),
).drop(["region_code", "u_status", "u_missing"])

df_weights = bayes_bootstrap(
    n_rows=n_rows,
    n_draws=n_replicates + 1,
    seed=generate_seed(),
    prefix="weight_",
    initial_weight_index=0,
).with_row_index("index")

df = df.join(df_weights, on="index")
_ = summary(df.select(["index", "region", "status", "income", "weight_0"]))


# %%
logger.info("\n\ntabulate(): one row per observed combination of the columns,")
logger.info("   with the row count (n), the (weighted) count, and each cell's share")
logger.info("   Missing values are their own cell (include_missing=True by default)")
logger.info(tabulate(df, "status"))

# %%
logger.info("\n\nWeighted: 'count (weighted)' is the sum of weights in each cell")
logger.info(tabulate(df, "status", weight="weight_0"))

# %%
logger.info("\n\nby=: shares sum to 1 within each region (a column-percent table)")
logger.info(tabulate(df, "status", by="region", weight="weight_0"))

# %%
logger.info("\n\nsum=: each cell's (weighted) total of a column instead of a count,")
logger.info("   so share is each status's share of total income")
logger.info(tabulate(df, "status", sum="income", weight="weight_0"))

# %%
logger.info("\n\ninclude_missing=False drops rows with a missing value in any of the")
logger.info("   tabulated columns before tabulating - and from every share's")
logger.info("   denominator")
logger.info(
    tabulate(df, "status", by="region", weight="weight_0", include_missing=False)
)


# %%
logger.info("\n\nStandard errors: tabulate is a function of (df, weight) that returns")
logger.info("   a table, so StatCalculator.from_function gets bootstrap/replicate")
logger.info("   SEs for it by re-running it once per replicate weight")
logger.info("   estimate_ids are the columns that identify a cell: by + columns")
replicates = Replicates(weight_stub="weight_", n_replicates=n_replicates, bootstrap=True)

sc = StatCalculator.from_function(
    tabulate,
    df=df,
    arguments={"columns": "status", "by": "region"},
    estimate_ids=["region", "status"],
    weight="weight_0",
    replicates=replicates,
    round_output=False,
)

# %%
logger.info("\n\nNote the missing region and missing status cells: with from_function")
logger.info("   they're labeled '(missing)' (tabulate's missing_label), so each has")
logger.info("   a real key to line up across replicates (and implicates, below).")
logger.info("   Calling tabulate directly, they stay null.")
logger.info("   n is the unweighted row count, so its SE is 0")


# %%
logger.info("\n\nMultiple imputation: impute the missing status 5 times")
logger.info("   (here, a simple draw from the observed distribution - in practice,")
logger.info("   the implicates from an SRMI run)")
n_implicates = 5
df_observed = df.filter(pl.col("status").is_not_null())
probabilities = (
    tabulate(df_observed, "status", weight="weight_0")
    .select(["status", "share"])
    .to_dict(as_series=False)
)

rng = np.random.default_rng(generate_seed())
df_implicates = []
for _ in range(n_implicates):
    draws = rng.choice(
        probabilities["status"],
        size=n_rows,
        p=np.array(probabilities["share"]) / sum(probabilities["share"]),
    )
    df_implicates.append(
        df.select(["index", "status"])
        .with_columns(draw=pl.Series(draws))
        .with_columns(status=pl.coalesce("status", "draw"))
        .drop("draw")
    )
df_noimputes = df.drop("status")

# %%
logger.info("\n\nArmed forces is rare, so not every implicate imputes anyone into it:")
for i, dfi in enumerate(df_implicates):
    n_imputed_af = dfi.join(df.select(["index", "status"]), on="index").filter(
        pl.col("status_right").is_null() & (pl.col("status") == "Armed forces")
    )
    logger.info(f"   Implicate {i + 1}: {n_imputed_af.height} imputed as Armed forces")


# %%
logger.info("\n\nmi_ses_from_function runs StatCalculator.from_function on each")
logger.info("   implicate (with the replicate weights) and combines the results with")
logger.info("   Rubin's rules")
logger.info("\n   A cell that an implicate doesn't produce is a weighted count of 0 in")
logger.info("   that implicate (and its replicates), not unknown, so for tabulate it's")
logger.info("   filled with 0 before combining. Otherwise a rare category would be")
logger.info("   averaged over only the implicates that drew it (too high) and its")
logger.info("   between-implicate variance would ignore the ones that didn't (too low)")
mi_status = mi_ses_from_function(
    delegate=StatCalculator.from_function,
    df_implicates=df_implicates,
    df_noimputes=df_noimputes,
    index=["index"],
    join_on=["region", "status"],
    arguments={
        "delegate": tabulate,
        "arguments": {"columns": "status", "by": "region"},
        "estimate_ids": ["region", "status"],
        "weight": "weight_0",
        "replicates": replicates,
        "display": False,
    },
)
mi_status.print()


# %%
logger.info("\n\nThe same thing with functools.partial instead of nested arguments -")
logger.info("   from_function recognizes tabulate through a partial, too")
logger.info("   (If you wrap tabulate in your own function instead, pass")
logger.info("   missing_cells_are_zero=True to from_function and missing_label to")
logger.info("   tabulate yourself)")
mi_status_by_nothing = mi_ses_from_function(
    delegate=StatCalculator.from_function,
    df_implicates=df_implicates,
    df_noimputes=df_noimputes,
    index=["index"],
    join_on=["status"],
    arguments={
        "delegate": partial(tabulate, columns="status"),
        "estimate_ids": ["status"],
        "weight": "weight_0",
        "replicates": replicates,
        "display": False,
    },
)
mi_status_by_nothing.print()
