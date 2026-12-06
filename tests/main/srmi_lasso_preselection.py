"""
LASSO preselection followed by LASSO selection - the lambda hand-off
(Selection.Parameters.lasso's optimal_lambda_from_pre):
  1. by default the selection reuses the preselection's cross-validated
     lambda, so cross-validation runs once (in the preselection), not at
     every imputation
  2. a lambda given to the preselection is used as given, kept, and handed on
  3. a lambda given to the selection itself wins over the preselection's
  4. optimal_lambda_from_pre=False: the selection cross-validates on its own
"""

import polars as pl

from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.selection import Selection
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.utilities.lasso import Lasso
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import logger, config

path_scratch = config.path_temp_files

#   Count cross-validations (everything runs in this process - parallel off)
n_cv = 0
_find_optimal_lambda = Lasso.find_optimal_lambda


def _counting_find_optimal_lambda(self):
    global n_cv
    n_cv += 1
    return _find_optimal_lambda(self)


Lasso.find_optimal_lambda = _counting_find_optimal_lambda

set_seed(20261205)
rng = RandomNumberGenerator()
n = 1000
df = pl.DataFrame({f"x{i}": rng.normal(size=n) for i in range(1, 9)}).with_columns(
    idx=pl.int_range(n), u=pl.Series(rng.uniform(size=n))
)
df = df.with_columns(
    y=pl.col("x1") + 0.5 * pl.col("x2") + pl.Series(rng.normal(size=n))
).with_columns(pl.when(pl.col("u") < 0.3).then(None).otherwise(pl.col("y")).alias("y"))
df = df.drop("u")
predictors = [f"x{i}" for i in range(1, 9)]


def _run(name, pre_parameters=None, sel_parameters=None, n_iterations=3):
    global n_cv
    n_cv = 0
    variable = Variable(
        impute_var="y",
        model=predictors,
        modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(),
        preselection=Selection(
            method=Selection.Method.LASSO, parameters=pre_parameters
        ),
        selection=Selection(method=Selection.Method.LASSO, parameters=sel_parameters),
    )
    srmi = SRMI(
        df=df,
        variables=[variable],
        index=["idx"],
        replication=SRMI.Replication(n_implicates=2, n_iterations=n_iterations),
        parallel=SRMI.Parallel(enabled=False),
        bootstrap=SRMI.Bootstrap(enabled=False),
        storage=SRMI.Storage(
            path_model=f"{path_scratch}/py_lasso_preselection_{name}", force_start=True
        ),
    )
    srmi.run()
    return srmi.variables[0], n_cv


#   1) Default: one cross-validation, in the preselection
logger.info("=== 1) selection reuses the preselection's CV lambda ===")
v, cv = _run("default")
assert v.preselection.optimal_lambda_used is not None
assert v.selection.parameters["optimal_lambda"] == v.preselection.optimal_lambda_used
assert v.preselection.parameters["optimal_lambda"] is None, "preselection's own setting kept"
assert cv == 1, f"expected 1 cross-validation (preselection only), got {cv}"

#   2) A given preselection lambda: no cross-validation, kept, handed on
logger.info("=== 2) given preselection lambda ===")
v, cv = _run("pre_fixed", pre_parameters=Selection.Parameters.lasso(optimal_lambda=0.02))
assert v.preselection.parameters["optimal_lambda"] == 0.02
assert v.preselection.optimal_lambda_used == 0.02
assert v.selection.parameters["optimal_lambda"] == 0.02
assert cv == 0, cv

#   3) The selection's own lambda wins
logger.info("=== 3) given selection lambda wins ===")
v, cv = _run("sel_fixed", sel_parameters=Selection.Parameters.lasso(optimal_lambda=0.05))
assert v.selection.parameters["optimal_lambda"] == 0.05
assert cv == 1, cv

#   4) optimal_lambda_from_pre=False: the selection cross-validates each
#       imputation (2 implicates x 3 iterations), plus the preselection's
logger.info("=== 4) optimal_lambda_from_pre=False ===")
v, cv = _run(
    "no_from_pre",
    sel_parameters=Selection.Parameters.lasso(optimal_lambda_from_pre=False),
)
assert v.selection.parameters["optimal_lambda"] is None
assert cv == 1 + 2 * 3, cv

logger.info("srmi_lasso_preselection tests passed")
