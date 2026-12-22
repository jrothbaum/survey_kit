"""
Every term in a Moment's formula has to become a constraint.

Targets are matched to the sample's columns by name. The targets' names were
once restored with a "{column}_*" pattern, which missed "C(sex)f" (its
parentheses are special in a pattern) and "age" when there was an "age_sq":
those constraints were dropped without a word and the run "converged".
Checks the weighted totals themselves, not the diagnostics (which list only
the constraints that were kept).

A target with no match in the sample (a category it doesn't have) is still
dropped, with a warning that names it.

Also: bounds return the closest weights when the targets can't be met.
"""

import numpy as np
import polars as pl

import survey_kit.calibration.calibration as calibration
from survey_kit.calibration.calibration import Calibration
from survey_kit.calibration.moment import Moment
from survey_kit.statistics.basic_calculations import calculate_by


def make_df(seed: int, p_f: float, age: float) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 3_000
    return pl.DataFrame(
        {
            "index": np.arange(n),
            "sex": rng.choice(["f", "m"], n, p=[p_f, 1 - p_f]),
            "region": rng.choice(["n", "s", "e"], n),
            "age": rng.normal(age, 1, n),
            "base": rng.uniform(0.5, 1.5, n),
        }
    ).with_columns((pl.col("age") ** 2).alias("age_sq"))


warnings = []
calibration.logger.warning = lambda message, *args: warnings.append(message)

df_sample = make_df(seed=1, p_f=0.5, age=4.0)
df_target = make_df(seed=2, p_f=0.7, age=4.3)


def shares(df: pl.DataFrame, weight: str, by: list[str]) -> dict:
    """Each group's female share, mean age and mean squared age."""
    w = pl.col(weight)
    out = {}
    for key, d in df.partition_by(by, as_dict=True).items() if by else [((), df)]:
        out[key] = d.select(
            (w * (pl.col("sex") == "f")).sum() / w.sum(),
            ((w * pl.col("age")).sum() / w.sum()).alias("age"),
            ((w * pl.col("age_sq")).sum() / w.sum()).alias("age_sq"),
        ).row(0)
    return out


def calibrate(formula: str, by=None, df_t=df_target, **run):
    c = Calibration(
        df=df_sample,
        moments=[Moment(df=df_t, formula=formula, weight="base", index="index", by=by)],
        weight="base",
        index=["index"],
        final_weight="final",
    )
    diagnostics = c.run(print_diagnostics=False, **run)
    return diagnostics, c.get_final_weights(df_sample).lazy().collect()


for formula, by, checked in [
    ("~C(sex)", None, [0]),
    ("~age+C(sex)", None, [0, 1]),
    ("~age+age_sq", None, [1, 2]),
    ("~age_sq+age+C(sex)", None, [0, 1, 2]),
    ("~age+age_sq+C(sex)", ["region"], [0, 1, 2]),
]:
    diagnostics, df = calibrate(formula, by=by)
    assert diagnostics["converged"], formula
    want, got = shares(df_target, "base", by), shares(df, "final", by)
    for key in want:
        for i in checked:
            assert abs(got[key][i] / want[key][i] - 1) < 1e-4, (formula, key, got, want)

assert warnings == [], warnings

#   A region the sample doesn't have, overall and within one group
new_region = pl.when(pl.col("index") < 100).then(pl.lit("w")).otherwise("region").alias("region")
for by, group in [(None, ""), (["sex"], "sex")]:
    warnings.clear()
    calibrate("~age+C(region)", by=by, df_t=df_target.with_columns(new_region))
    assert len(warnings) == (2 if by else 1), warnings
    for message in warnings:
        assert "1 target(s) dropped" in message and "['C(region)w']" in message, message
        assert group in message, message
print(warnings)

#   The names themselves, including a column called "{column}_mean"
df = pl.DataFrame({"C(sex)f": [1.0, 3.0], "age": [2.0, 4.0], "age_sq": [4.0, 16.0], "age_mean": [7.0, 9.0]})
out = calculate_by(df=df, column_stats={c: ["mean"] for c in df.columns}, no_suffix=True)
assert out.row(0, named=True) == {"C(sex)f": 2, "age": 3, "age_sq": 10, "age_mean": 8}
#   Two statistics keep their suffixes
out = calculate_by(df=df, column_stats={"age": ["mean", "sum"]}, no_suffix=True)
assert out.columns == ["age_mean", "age_sum"]

#   Targets no weights can meet (a mean age above anyone's): as close as the
#       bounds allow, instead of failing
df_far = make_df(seed=3, p_f=0.7, age=20.0)
bounds = (0.2, 3.0)
diagnostics, df = calibrate("~age", df_t=df_far, bounds=bounds)
ratio = df.select(pl.col("final") / pl.col("base")).to_series()
assert diagnostics["max_diff"] > 0.1
#       (then scaled to the base weights' total, which moves every ratio alike)
assert ratio.max() / ratio.min() < bounds[1] / bounds[0] + 1e-3
assert shares(df, "final", [])[()][1] > shares(df_sample, "base", [])[()][1] + 0.5

print("PASSED")
