"""
Variable.Transforms(post_between_draws=True): with within-unit rounds
(spouses drawn one at a time), post also runs between the rounds and sees
the members drawn so far; by default it runs once, after the variable.
"""

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomNumberGenerator, set_seed
from survey_kit import config, logger

path_scratch = config.path_temp_files
set_seed(20261221)
rng = RandomNumberGenerator()

#   300 couples sharing most of an amount; both spouses missing in a third
n = 300
shared = rng.normal(size=n)
df = pl.DataFrame(
    {
        "hh": np.repeat(np.arange(n), 2),
        "line": np.tile([1, 2], n),
        "spouse": np.tile([2, 1], n),
        "x": rng.normal(size=2 * n),
    }
).with_columns(amount=pl.Series(np.repeat(shared, 2) + 0.3 * rng.normal(size=2 * n)))
missing = pl.col("hh") % 3 == 0
df = df.with_columns(amount=pl.when(missing).then(None).otherwise(pl.col("amount")))

#   post records the amounts (by hh, line) each time it runs
calls = []


def record(df):
    calls.append(nw.from_native(df).lazy().select("hh", "line", "amount").sort("hh", "line").collect().to_native())
    return df


def run(between: bool) -> list[pl.DataFrame]:
    calls.clear()
    srmi = SRMI(
        df=df,
        variables=[
            Variable(
                impute_var="amount",
                model=["x", "couple_oth_amount", "couple_n_oth"],
                modeltype=Variable.ModelType.Regression,
                parameters=Parameters.Regression(),
                transforms=Variable.Transforms(
                    post=Variable.PrePost.Function(record), post_between_draws=between
                ),
            )
        ],
        index=["hh", "line"],
        groups={"couple": SRMI.Group.pairs(unit="hh", line="line", pointer="spouse", sources=["amount"])},
        replication=SRMI.Replication(n_implicates=1, n_iterations=2, seed=3),
        parallel=SRMI.Parallel(enabled=False),
        bootstrap=SRMI.Bootstrap(enabled=False),
        storage=SRMI.Storage(path_model=f"{path_scratch}/py_post_between_draws_{between}", force_start=True),
    )
    srmi.run()
    return list(calls)


def imputed(frame, line):
    return frame.filter(missing, pl.col("line") == line)["amount"]


#   Default: once per iteration. (Iteration 1 has no rounds: the spouse
#       feature is pending, so it isn't in the model.)
assert len(run(between=False)) == 2

#   Iteration 2's two rounds get one call between them: the first spouses
#       (line 1) already have this iteration's draw, the second spouses
#       still have iteration 1's
end_1, between_rounds, end_2 = run(between=True)
assert not imputed(between_rounds, 1).equals(imputed(end_1, 1))
assert imputed(between_rounds, 1).equals(imputed(end_2, 1))
assert imputed(between_rounds, 2).equals(imputed(end_1, 2))
assert not imputed(between_rounds, 2).equals(imputed(end_2, 2))

logger.info("post_between_draws: all checks passed")
