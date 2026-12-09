"""
Calibration(distance=...) picks the distance being minimized.

With r = calibrated / original base weight and X the calibration columns
plus an intercept, checks each distance against the first-order condition
that defines its solution:
    "entropy"   (raking):  log(r) is exactly linear in X
    "quadratic" (GREG):    r - 1  is exactly linear in X
Quadratic distance is always measured in the metric of the original base
weights, so:
    - targets that need negative weights get them (no silent bounding),
      and the first-order condition still holds
    - sequential passes are projections in one metric, and converge to the
      combined GREG solution even after a pass leaves negative weights
Calibrated weights sum to the base weights' total by default, or to
weight_total when passed. Also checks that bad arguments are rejected.
"""

import numpy as np
import polars as pl

from survey_kit.utilities.random import RandomData
from survey_kit.utilities.formula_builder import FormulaBuilder
from survey_kit.calibration.moment import Moment
from survey_kit.calibration.calibration import Calibration


def make_df(n_rows: int, seed: int, v_1_low: int) -> pl.DataFrame:
    return (
        RandomData(n_rows=n_rows, seed=seed)
        .index("index")
        .integer("v_1", v_1_low, 10)
        .np_distribution("v_2", "normal", loc=0, scale=1)
        .np_distribution("weight_0", "uniform", low=0.5, high=1.5)
        .to_df()
    )


def calibrate(
    df_sample,
    df_target,
    distance: str,
    columns,
    aggregation="Combined",
    weight_total=None,
):
    moments = []
    for cols in columns:
        f = FormulaBuilder(df=df_sample, constant=False)
        f.continuous(columns=cols)
        moments.append(
            Moment(df=df_target, formula=f.formula, weight="weight_0", index="index")
        )
    c = Calibration(
        df=df_sample,
        moments=moments,
        weight="weight_0",
        index=["index"],
        distance=distance,
        aggregation=aggregation,
        tolerance=1e-8,
        iterations_loop=200,
        weight_total=weight_total,
    )
    diagnostics = c.run(min_obs=0, print_diagnostics=False)
    out = c.get_final_weights(df_sample).lazy().collect().sort("index")
    return diagnostics, out["___final_weight"].to_numpy()


def linear_fit_residual(y: np.ndarray, df: pl.DataFrame) -> float:
    """Largest residual of y regressed on [1, v_1, v_2], relative to y's spread."""
    x = np.column_stack(
        [np.ones(df.height), df["v_1"].to_numpy(), df["v_2"].to_numpy()]
    )
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    return float(np.max(np.abs(y - x @ beta)) / np.std(y))


def target_gap(df_sample, w, df_target) -> float:
    def means(df, weights):
        return np.array(
            [np.average(df[c].to_numpy(), weights=weights) for c in ("v_1", "v_2")]
        )

    return float(
        np.abs(
            means(df_sample, w) - means(df_target, df_target["weight_0"].to_numpy())
        ).max()
    )


df_sample = make_df(2_000, seed=4411, v_1_low=1)
w0 = df_sample["weight_0"].to_numpy()
both = [["v_1", "v_2"]]

#   Targets near the sample: both distances have interior solutions
df_target = make_df(2_000, seed=9183, v_1_low=2)
ratios = {}
for distance, transform in (("entropy", np.log), ("quadratic", lambda r: r - 1)):
    diagnostics, w = calibrate(df_sample, df_target, distance, both)
    assert diagnostics["converged"], f"{distance} calibration did not converge"
    r = w / w0
    ratios[distance] = r
    resid = linear_fit_residual(transform(r), df_sample)
    gap = target_gap(df_sample, w, df_target)
    print(f"{distance:9s} FOC residual {resid:.2e}, target gap {gap:.2e}")
    assert resid < 1e-6, f"{distance}: first-order condition off by {resid}"
    assert gap < 1e-6, f"{distance}: targets missed by {gap}"

assert np.abs(ratios["entropy"] - ratios["quadratic"]).max() > 1e-3, (
    "entropy and quadratic gave the same weights; distance isn't reaching the solver"
)

#   Targets far from the sample (v_1 only 8-10 in the population): the GREG
#   solution has negative weights at low v_1, and is returned as is
df_far = make_df(2_000, seed=5120, v_1_low=8)
diagnostics, w_combined = calibrate(df_sample, df_far, "quadratic", both)
resid = linear_fit_residual(w_combined / w0 - 1, df_sample)
gap = target_gap(df_sample, w_combined, df_far)
print(
    f"quadratic, far targets: min weight {w_combined.min():.3f}, "
    f"FOC residual {resid:.2e}, target gap {gap:.2e}"
)
assert diagnostics["converged"], "quadratic calibration did not converge"
assert w_combined.min() < 0, "expected negative GREG weights for far targets"
assert resid < 1e-6, f"quadratic, far targets: first-order condition off by {resid}"
assert gap < 1e-6, f"quadratic, far targets: targets missed by {gap}"

#   Sequential passes (one moment per variable) converge to the combined
#   solution, though the first pass leaves negative weights for the second
diagnostics, w_sequential = calibrate(
    df_sample, df_far, "quadratic", [["v_1"], ["v_2"]], aggregation="Sequential"
)
total_gap = abs(w_sequential.sum() - w_combined.sum()) / w_combined.sum()
assert total_gap < 1e-10, (
    f"sequential and combined weights sum to {w_sequential.sum()} vs {w_combined.sum()}"
)
diff = np.abs(w_sequential - w_combined).max() / np.abs(w_combined).max()
print(f"quadratic, sequential vs combined: max relative difference {diff:.2e}")
assert diagnostics["converged"], "sequential quadratic calibration did not converge"
assert diff < 1e-5, f"sequential quadratic differs from combined by {diff}"

#   Totals: base weights' total by default, weight_total when passed
base_total = w0.sum()
for name, w in (("combined", w_combined), ("sequential", w_sequential)):
    assert abs(w.sum() - base_total) / base_total < 1e-10, (
        f"{name} weights sum to {w.sum()}, base weights to {base_total}"
    )
_, w_scaled = calibrate(df_sample, df_far, "quadratic", both, weight_total=1e6)
assert abs(w_scaled.sum() - 1e6) < 1e-4, f"weight_total=1e6 gave {w_scaled.sum()}"
assert np.allclose(w_scaled / 1e6, w_combined / base_total, rtol=0, atol=1e-14), (
    "weight_total changed the relative weights, not just the total"
)
print(
    f"totals: base {base_total:.6f}, default {w_combined.sum():.6f}, scaled {w_scaled.sum():.4f}"
)

try:
    Calibration(df=df_sample, weight="weight_0", weight_total=0)
except ValueError:
    pass
else:
    raise AssertionError("weight_total=0 should be rejected")

try:
    Calibration(df=df_sample, weight="weight_0", distance="chi2")
except ValueError:
    pass
else:
    raise AssertionError("distance='chi2' should be rejected")

print("All calibration distance checks passed.")
