"""
Calibration's weights don't depend on the data's row order: the same data,
shuffled, gets the same final weight on every row (by index), for combined
and sequential aggregation, with and without by groups and bounds. The
solver works in index order, so the weights have to be merged back on the
index rather than pasted alongside the data by position.
"""

import narwhals as nw

from survey_kit.calibration.calibration import Calibration
from survey_kit.calibration.moment import Moment
from survey_kit.utilities.formula_builder import FormulaBuilder
from survey_kit.utilities.random import RandomData

n = 5_000


def make(seed: int, loc: float):
    return (
        RandomData(n_rows=n, seed=seed)
        .index("index")
        .integer("g", 1, 4)
        .np_distribution("x0", "normal", loc=loc, scale=2)
        .np_distribution("x1", "normal", loc=loc, scale=2)
        .np_distribution("w", "normal", loc=10, scale=1)
        .to_df()
    )


df_target = make(1, 10)
df_sample = make(2, 11)
df_shuffled = df_sample.sample(fraction=1.0, shuffle=True, seed=5)

f = FormulaBuilder(df=df_target, constant=False)
f.continuous(columns=["x0", "x1"])

for by in (None, ["g"]):
    for aggregation in ("Combined", "Sequential"):
        for bounds in (None, (0.2, 5)):
            weights = []
            for df in (df_sample, df_shuffled):
                m = Moment(
                    df=df_target,
                    formula=f.formula,
                    weight="w",
                    index="index",
                    rescale=True,
                    **({"by": by} if by else {}),
                )
                c = Calibration(
                    df=df, moments=m, weight="w", index="index", aggregation=aggregation
                )
                c.run(print_diagnostics=False, **({"bounds": bounds} if bounds else {}))
                weights.append(
                    nw.from_native(c.df)
                    .lazy()
                    .collect()
                    .to_polars()
                    .sort("index")[c.final_weight]
                )

            diff = (weights[0] - weights[1]).abs().max() / weights[0].abs().max()
            assert diff < 1e-9, (
                f"by={by}, aggregation={aggregation}, bounds={bounds}: shuffling "
                f"the rows changed the final weights (max relative diff {diff:.2e})"
            )

print("Calibration weights don't depend on row order.")
