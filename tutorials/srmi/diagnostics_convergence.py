import os
import polars as pl

from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit import logger, config
from survey_kit.utilities.random import RandomNumberGenerator, set_seed


# %%
# Two related variables, often missing together - the case where SRMI's
#   iterations matter: each one's model uses the other's latest imputes
n = 3_000
set_seed(20260913)
rng = RandomNumberGenerator()

x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
y1 = 2.0 * x1 - 1.0 * x2 + rng.normal(size=n)
y2 = -1.5 * x1 + 0.8 * y1 + rng.normal(size=n)

both = rng.random(n) < 0.2
df = pl.DataFrame(dict(row_id=range(n), x1=x1, x2=x2, y1=y1, y2=y2)).with_columns(
    pl.when(pl.Series(both | (rng.random(n) < 0.1))).then(None).otherwise(pl.col(c)).alias(c)
    for c in ["y1", "y2"]
)

variables = [
    Variable(impute_var=y, model=["x1", "x2", "y1", "y2"], modeltype=Variable.ModelType.Regression,
             parameters=Parameters.Regression())
    for y in ["y1", "y2"]
]


def srmi_with(n_iterations, name: str) -> SRMI:
    return SRMI(
        df=df,
        variables=variables,
        index="row_id",
        #   Each implicate is one chain; diagnostics compare them
        replication=SRMI.Replication(n_implicates=4, n_iterations=n_iterations),
        parallel=SRMI.Parallel(enabled=False),
        storage=SRMI.Storage(path_model=f"{config.path_temp_files}/tutorial_convergence_{name}", force_start=True),
    )


def last_iteration(table: pl.DataFrame) -> pl.DataFrame:
    return table.filter(pl.col(".it") == pl.col(".it").max())


srmi = srmi_with(6, "fixed")
srmi.run()

# %%
logger.info("convergence(): one row per iteration and variable, for the mean of the imputed values")
logger.info("  psrf  - R-hat (rank-normalized split R-hat, as mice reports): near 1 means the")
logger.info("          implicates' chains agree with each other")
logger.info("  drift - the chains' shared trend over the second half of the iterations, in")
logger.info("          between-implicate sds. R-hat can't see chains moving together; a drift")
logger.info("          beyond about +/-2 says keep iterating")
logger.info("  ac    - lag-1 autocorrelation")
logger.info(last_iteration(srmi.convergence()))
logger.info("Same for the sd of the imputed values")
logger.info(last_iteration(srmi.convergence(parameter="sd")))

# %%
logger.info("plot_convergence(): one trace per implicate, by variable. Intermingled lines")
logger.info("with no trend are what you want")
path_docs_diagnostics = os.path.join(config.code_root, "..", "..", "docs", "tutorials", "srmi", "diagnostics")
os.makedirs(path_docs_diagnostics, exist_ok=True)
fig_convergence = srmi.plot_convergence(path=os.path.join(path_docs_diagnostics, "convergence_trace.html"))

# %%
logger.info("Not settled? extend() adds iterations to the finished run - in memory, or after")
logger.info("SRMI.load(path) - continuing each implicate from where it stopped")
srmi.extend(10)
logger.info(last_iteration(srmi.convergence()))

# %%
logger.info("Or let it decide: n_iterations=SRMI.Convergence() (or 'auto') runs at least")
logger.info("min_iterations, then checks R-hat every check_every iterations and stops when")
logger.info("every variable passes (or at max_iterations, with a warning)")
srmi_auto = srmi_with(SRMI.Convergence(min_iterations=8, max_iterations=20, check_every=4), "auto")
srmi_auto.run()
logger.info(f"Stopped after {srmi_auto.replication.n_iterations} iterations")
logger.info(srmi_auto.warnings())
