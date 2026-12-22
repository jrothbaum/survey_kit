"""
Calibration(weight=..., initial_guess=...): the base weight sets the answer,
the initial guess only where the solver starts.

Records each solver call to check that:
    - the guess reaches the solver (any scale), saves steps, and leaves the
      weights unchanged
    - a guess outside the bounds is pulled inside them
    - only the first pass uses it (sequential moments, loops and "Both"'s
      combined run start from the current weights)
    - a missing, zero, negative, NaN or infinite guess is an error
"""

import numpy as np
import polars as pl

import survey_kit.calibration.calibration as calibration
from survey_kit.calibration.calibration import Calibration
from survey_kit.calibration.moment import Moment
from survey_kit.calibration.trim import Trim
from survey_kit.utilities.formula_builder import FormulaBuilder
from survey_kit.utilities.random import RandomData

calls = []
solver = calibration.aebw_weight


def recording_solver(**kwargs):
    results = solver(**kwargs)
    guess = kwargs["options"].get("initial_ratio_guess")
    calls.append(
        dict(guess=guess, steps=results.n_iterations, bounds=kwargs["options"].get("bounds"))
    )
    return results


calibration.aebw_weight = recording_solver


def make_df(seed: int, low: int) -> pl.DataFrame:
    return (
        RandomData(n_rows=3_000, seed=seed)
        .index("index")
        .integer("v_1", low, 10)
        .np_distribution("v_2", "normal", loc=0.1 * low, scale=1)
        .np_distribution("base", "uniform", low=0.5, high=1.5)
        .np_distribution("factor", "uniform", low=0.2, high=1.8)
        .to_df()
    )


df_sample = make_df(seed=1, low=0)
df_target = make_df(seed=2, low=4)


def calibrate(df=df_sample, weight="base", guess="", columns=None, run=None, **kwargs):
    calls.clear()
    moments = []
    for cols in columns or [["v_1", "v_2"]]:
        f = FormulaBuilder(df=df, constant=False)
        f.continuous(columns=cols)
        moments.append(
            Moment(df=df_target, formula=f.formula, weight="base", index="index")
        )
    c = Calibration(
        df=df, moments=moments, weight=weight, initial_guess=guess, index=["index"], **kwargs
    )
    diagnostics = c.run(print_diagnostics=False, **(run or {}))
    assert diagnostics["converged"]
    w = c.get_final_weights(df).lazy().collect().sort("index")["___final_weight"]
    return w.to_numpy(), list(calls)


def with_column(name: str, values) -> pl.DataFrame:
    return df_sample.with_columns(pl.Series(name, values))


def same(a, b, tolerance=1e-7):
    difference = np.max(np.abs(a / b - 1))
    assert difference < tolerance, difference


#   Starting at the solution (on another scale): same weights, fewer steps
w, plain = calibrate()
assert plain[0]["guess"] is None
df = with_column("guess", w * 1000)
w_guess, guessed = calibrate(df=df, guess="guess")
same(w_guess, w)
np.testing.assert_allclose(guessed[0]["guess"], w / df["base"].to_numpy(), rtol=1e-10)
print("steps, no guess vs guess:", plain[0]["steps"], guessed[0]["steps"])
assert guessed[0]["steps"] < plain[0]["steps"]

#   A poor guess doesn't move the solution
w_poor, _ = calibrate(df=df_sample, guess="factor")
same(w_poor, w)

#   A replicate weight, started from the full sample's adjustment
df = df_sample.with_columns(
    (pl.col("base") * pl.col("factor")).alias("replicate"),
    (pl.col("factor") * pl.Series(w)).alias("guess"),
)
w_replicate, plain = calibrate(df=df, weight="replicate")
w_guess, guessed = calibrate(df=df, weight="replicate", guess="guess")
same(w_guess, w_replicate)
print("replicate steps:", plain[0]["steps"], guessed[0]["steps"])
assert guessed[0]["steps"] < plain[0]["steps"]

#   Quadratic distance
w_quadratic, _ = calibrate(distance="quadratic")
w_guess, _ = calibrate(distance="quadratic", guess="factor")
same(w_guess, w_quadratic)

#   Bounds: the guess goes outside them, and is pulled inside when run()
#       reruns with the bounds the unbounded solution violated
bounds = (0.05, 3.0)
run = dict(bounds=bounds)
df = with_column("guess", w * df_sample["factor"].to_numpy() ** 3)
w_bounds, _ = calibrate(run=run)
w_guess, guessed = calibrate(df=df, guess="guess", run=run)
same(w_guess, w_bounds, tolerance=1e-3)
ratio = w * df["factor"].to_numpy() ** 3 / df["base"].to_numpy()
assert ratio.min() < bounds[0] and ratio.max() > bounds[1]
assert [c["bounds"] for c in guessed] == [None, bounds]
assert bounds[0] < guessed[1]["guess"].min() and guessed[1]["guess"].max() < bounds[1]

#   Only the first moment of the first loop starts at the guess
df = with_column("guess", w)
columns = [["v_1"], ["v_2"]]
for aggregation in ["Sequential", "Both"]:
    kwargs = dict(columns=columns, aggregation=aggregation, iterations_loop=100)
    w_plain, _ = calibrate(**kwargs)
    w_guess, guessed = calibrate(df=df, guess="guess", **kwargs)
    same(w_guess, w_plain, tolerance=1e-4)
    assert len(guessed) > 2
    assert [c["guess"] is not None for c in guessed] == [True] + [False] * (len(guessed) - 1)

#   Same with trimming's loops
trim = dict(trim=Trim(trim=True, min_val=0.2, max_val=2.5))
w_plain, _ = calibrate(run=trim)
w_guess, guessed = calibrate(df=df, guess="guess", run=trim)
same(w_guess, w_plain, tolerance=1e-4)
assert len(guessed) > 1
assert [c["guess"] is not None for c in guessed] == [True] + [False] * (len(guessed) - 1)

#   Guesses the solver can't start from
for bad in [None, 0.0, -1.0, float("nan"), float("inf")]:
    df = with_column("guess", [bad] + [1.0] * (df_sample.height - 1))
    for missing_to_zero in [True, False]:
        try:
            calibrate(df=df, guess="guess", missing_to_zero=missing_to_zero)
        except ValueError as e:
            assert "initial_guess (guess) must be positive - 1 value" in str(e), e
        else:
            raise AssertionError(f"initial_guess of {bad} was accepted")

print("PASSED")
