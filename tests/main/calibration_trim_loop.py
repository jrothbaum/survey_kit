"""
Trim works with every aggregation, without bounds, and recalibrates.

Calibrates once untrimmed to see how extreme the weights get, then sets a
max_val below that and, for Combined, Sequential and Both (no bounds passed):
    - trim_in_loop ran more than once (calibrate, trim, recalibrate, ...)
    - the returned weights meet the targets (the last loop never trims)
    - their max / mean is within the trim limits and below the untrimmed max
Then forces a min_obs retry with two moments no weights can satisfy together:
in the sample, a 10-row group has identical columns s_1 and s_2, but in the
target data s_2 covers 20 rows. min_obs=[0, 50] fails on the first try, and
the retry (which censors s_1 and s_2) must still trim. Finally, a min_obs that
censors every column must raise a clear error.
Strict trimming: limits too tight to meet with the targets come back as hard
limits on the weights (targets missed, converged=False), reachable limits
give the same weights as non-strict, and limits that exclude the mean
(max_val < 1) are rejected.
"""

from __future__ import annotations

import polars as pl

from survey_kit.utilities.random import RandomData
from survey_kit.utilities.formula_builder import FormulaBuilder
from survey_kit.calibration.moment import Moment
from survey_kit.calibration.calibration import Calibration
from survey_kit.calibration.trim import Trim


def make_df(seed: int, v_1_low: int, s_2_rows: int):
    return (
        RandomData(n_rows=3_000, seed=seed)
        .index("index")
        .integer("v_1", v_1_low, 10)
        .np_distribution("v_2", "normal", loc=0, scale=1)
        .np_distribution("w", "uniform", low=50, high=150)
        .to_df()
        .with_columns(
            (pl.col("index") < 10).cast(pl.Float64).alias("s_1"),
            (pl.col("index") < s_2_rows).cast(pl.Float64).alias("s_2"),
        )
    )


df = make_df(seed=7310, v_1_low=1, s_2_rows=10)
df_target = make_df(seed=8821, v_1_low=3, s_2_rows=20)
assert df["s_1"].sum() == df["s_2"].sum() == 10 and df_target["s_2"].sum() == 20


def calibrate(
    aggregation: str,
    trim: Trim | None,
    columns=(["v_1"], ["v_2"]),
    min_obs=0,
):
    moments = []
    for cols in columns:
        f = FormulaBuilder(df=df, constant=False)
        f.continuous(columns=cols)
        moments.append(
            Moment(df=df_target, formula=f.formula, weight="w", index="index")
        )
    c = Calibration(
        df=df,
        moments=moments,
        weight="w",
        index=["index"],
        aggregation=aggregation,
        iterations_loop=30,
    )
    diagnostics = c.run(min_obs=min_obs, print_diagnostics=False, trim=trim)
    w = c.get_final_weights(df).lazy().collect()["___final_weight"].to_numpy()
    return diagnostics, w, c


#   Spy on trim_in_loop to count the trim checks
calls = []
real_trim_in_loop = Trim.trim_in_loop


def spy(self, c, iLoop, nLoops):
    calls.append(iLoop)
    return real_trim_in_loop(self, c, iLoop, nLoops)


Trim.trim_in_loop = spy

_, w_untrimmed, _ = calibrate("Combined", None)
untrimmed_max = w_untrimmed.max() / w_untrimmed.mean()
max_val = round(0.8 * untrimmed_max, 2)
print(f"untrimmed max/mean {untrimmed_max:.3f}, trimming at max_val {max_val}")

for aggregation in ("Combined", "Sequential", "Both"):
    calls.clear()
    trim = Trim(trim=True, min_val=0.05, max_val=max_val)
    diagnostics, w, c = calibrate(aggregation, trim)
    ratio_max = w.max() / w.mean()
    limit_max = trim.trigger_limits(max(calls))[1]
    max_diff = c.diagnostics()["max_diff"]
    print(
        f"{aggregation:10s} trim checks {len(calls)}, max/mean {ratio_max:.3f} "
        f"(limit {limit_max:.3f}), max_diff {max_diff:.2e}"
    )
    assert len(calls) > 1, f"{aggregation}: trimming didn't loop ({calls})"
    assert max_diff <= c.tolerance, f"{aggregation}: targets missed by {max_diff}"
    assert ratio_max <= limit_max, f"{aggregation}: max/mean {ratio_max} > {limit_max}"
    assert ratio_max < untrimmed_max, f"{aggregation}: trimming changed nothing"
    assert abs(w.sum() - df["w"].sum()) / df["w"].sum() < 1e-10, "total not kept"

#   Forced min_obs retry: record each run() call's min_obs and trim
runs = []
real_run = Calibration.run


def run_spy(self, min_obs=0, **kwargs):
    runs.append((min_obs, kwargs.get("trim")))
    return real_run(self, min_obs=min_obs, **kwargs)


Calibration.run = run_spy
calls.clear()
trim = Trim(trim=True, min_val=0.05, max_val=max_val)
diagnostics, w, c = calibrate(
    "Combined", trim, columns=(["v_1", "v_2", "s_1", "s_2"],), min_obs=[0, 50]
)
Calibration.run = real_run
ratio_max = w.max() / w.mean()
print(
    f"min_obs retry: runs {[m for m, _ in runs]}, trim checks {len(calls)}, "
    f"max/mean {ratio_max:.3f}, converged {diagnostics['converged']}"
)
assert [m for m, _ in runs] == [[0, 50], [50]], f"expected one retry, got {runs}"
assert runs[1][1] is trim, "trim was dropped on the min_obs retry"
assert diagnostics["converged"], "the min_obs retry did not converge"
assert ratio_max < untrimmed_max, "trim had no effect on the min_obs retry"

#   Nothing left to calibrate: a clear error, not a crash in the solver
try:
    calibrate("Combined", None, min_obs=10**6)
except ValueError as e:
    assert "Nothing to calibrate" in str(e), e
else:
    raise AssertionError("censoring every column should raise ValueError")

#   Strict, limits too tight to meet together with the targets
strict = Trim(trim=True, min_val=0.5, max_val=1.2, strict=True)
diagnostics, w, c = calibrate("Combined", strict)
ratio_min, ratio_max = w.min() / w.mean(), w.max() / w.mean()
max_diff = c.diagnostics()["max_diff"]
print(
    f"strict (0.5, 1.2): min/mean {ratio_min:.6f}, max/mean {ratio_max:.6f}, "
    f"max_diff {max_diff:.2e}, converged {diagnostics['converged']}"
)
assert 0.5 - 1e-9 <= ratio_min and ratio_max <= 1.2 + 1e-9, "strict limits not held"
assert max_diff > c.tolerance, "expected these limits to cost the targets"
assert not diagnostics["converged"], "missed targets reported as converged"
assert abs(w.sum() - df["w"].sum()) / df["w"].sum() < 1e-10, "total not kept"

#   Strict, reachable limits: the clamp has nothing to do
_, w_loose, _ = calibrate("Combined", Trim(trim=True, min_val=0.05, max_val=max_val))
diagnostics, w_strict, _ = calibrate(
    "Combined", Trim(trim=True, min_val=0.05, max_val=max_val, strict=True)
)
assert diagnostics["converged"], "strict with reachable limits did not converge"
assert abs(w_strict - w_loose).max() / w_loose.max() < 1e-12, (
    "strict changed weights that were already within the limits"
)

try:
    Trim(trim=True, min_val=0.05, max_val=0.9)
except ValueError:
    pass
else:
    raise AssertionError("max_val < 1 (below the mean) should be rejected")

Trim.trim_in_loop = real_trim_in_loop
print("All trim loop checks passed.")
