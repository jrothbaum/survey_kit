"""
SRMI on each backend in SURVEY_KIT_TEST_BACKEND (see _backends.py; all
four by default): the implicates come back in the input's library, and so
do the MI estimates combined from them with mi_ses_from_function.
"""

import polars as pl

from survey_kit import config
from survey_kit.imputation.srmi import SRMI
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.random import RandomData

from _backends import backend_of, backends, to_backend

df = (
    RandomData(n_rows=400, seed=5521)
    .index("person_id")
    .integer("region", 1, 4)
    .normal("x1")
    .normal("income", mean=40_000 + 8_000 * pl.col("x1"), sd=5_000)
    .missing("income", 0.2)
    .to_df(compress=False)
)
#   Replicate weights, for the MI standard errors
df = df.with_columns(
    [pl.lit(1.0).alias("weight_0")]
    + [
        (1 + (pl.col("person_id").hash(seed=i) % 1000) / 1000).alias(f"weight_{i}")
        for i in range(1, 5)
    ]
)

for backend in backends(default="all"):
    print(backend)
    srmi = SRMI.simple_model(
        df=to_backend(df, backend),
        index="person_id",
        exclude_global=[f"weight_{i}" for i in range(5)],
        replication=SRMI.Replication(n_implicates=2, n_iterations=1),
        parallel=SRMI.Parallel(enabled=False),
        storage=SRMI.Storage(
            path_model=f"{config.path_temp_files}/test_srmi_backends_{backend}",
            force_start=True,
        ),
    )
    srmi.run()

    df_implicates = srmi.df_implicates
    for i, dfi in enumerate(df_implicates):
        assert backend_of(dfi) == backend, f"{backend} implicate {i}: got {backend_of(dfi)}"

    mi = mi_ses_from_function(
        delegate=StatCalculator,
        df_implicates=df_implicates,
        arguments=dict(
            statistics=Statistics(stats=["mean"], columns=["income"]),
            weight="weight_0",
            replicates=Replicates(weight_stub="weight_", n_replicates=4, bootstrap=True),
            by=dict(region=["region"]),
            display=False,
        ),
        join_on=["Variable", "region"],
        parallel=False,
    )
    for name in ["df_estimates", "df_ses", "df_df", "df_t", "df_p"]:
        found = backend_of(getattr(mi, name))
        assert found == backend, f"{backend} MI {name}: got {found}"

print("SRMI implicates and their MI estimates stay in the input's library on every backend run.")
