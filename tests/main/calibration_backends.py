"""
Calibration on each backend in SURVEY_KIT_TEST_BACKEND (see _backends.py;
all four by default): the calibrated data come back in the input's library,
and the final weights and diagnostics match polars'. For combined and
sequential aggregation, with and without bounds, and moments with no by,
a numeric by, a string by, an interacted by (numeric x string), a by that
keeps the full group, and two moments at once.
"""

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.calibration.calibration import Calibration
from survey_kit.calibration.moment import Moment
from survey_kit.utilities.formula_builder import FormulaBuilder
from survey_kit.utilities.random import RandomData

from _backends import backend_of, backends, to_backend

n = 3_000


def make(seed: int, loc: float) -> pl.DataFrame:
    df = (
        RandomData(n_rows=n, seed=seed)
        .index("index")
        .integer("g", 1, 3)
        .np_distribution("x0", "normal", loc=loc, scale=2)
        .np_distribution("x1", "normal", loc=loc, scale=2)
        .np_distribution("w", "normal", loc=10, scale=1)
        .to_df(compress=False)
    )
    regions = np.array(["north", "south", "west"])
    return df.with_columns(
        region=pl.Series(regions[np.random.default_rng(seed).integers(0, 3, n)])
    )


df_target = make(1, 10)
df_sample = make(2, 10.5)

f = FormulaBuilder(df=df_target, constant=False)
f.continuous(columns=["x0", "x1"])

moment_cases = {
    "no by": [dict()],
    "by g": [dict(by=["g"])],
    "by region": [dict(by=["region"])],
    "by g x region": [dict(by=["g", "region"])],
    "by g, keeping the full group": [dict(by=["g"], keep_full_group=True)],
    "two moments": [dict(), dict(by=["region"])],
}


def as_polars(df) -> pl.DataFrame:
    return nw.from_native(df).lazy().collect().to_polars()


def run(backend: str, moments_kwargs: list[dict], aggregation: str, bounds) -> dict:
    moments = [
        Moment(
            df=to_backend(df_target, backend),
            formula=f.formula,
            weight="w",
            index="index",
            rescale=True,
            **kwargs,
        )
        for kwargs in moments_kwargs
    ]
    c = Calibration(
        df=to_backend(df_sample, backend),
        moments=moments if len(moments) > 1 else moments[0],
        weight="w",
        index="index",
        aggregation=aggregation,
    )
    c.run(print_diagnostics=False, **({"bounds": bounds} if bounds else {}))
    assert backend_of(c.df) == backend, f"calibrated data: got {backend_of(c.df)}"
    weights = as_polars(c.df).select(["index", c.final_weight]).sort("index")
    out = {"weights": weights}
    diagnostics = (c.diagnostics_out or {}).get("diagnostics")
    if diagnostics is not None:
        out["diagnostics"] = as_polars(diagnostics)
    return out


def assert_close(expected: pl.DataFrame, found: pl.DataFrame, what: str) -> None:
    assert expected.columns == found.columns, (what, expected.columns, found.columns)
    assert expected.height == found.height, (what, expected.height, found.height)
    keys = [c for c, t in expected.schema.items() if not t.is_float()]
    if keys:
        expected = expected.sort(keys, nulls_last=True)
        found = found.sort(keys, nulls_last=True)
        assert expected.select(keys).equals(found.select(keys)), what
    for c in expected.columns:
        if c in keys:
            continue
        a, b = expected[c].to_numpy(), found[c].to_numpy()
        ok = np.isclose(a, b, rtol=1e-7, atol=1e-9, equal_nan=True)
        assert ok.all(), (what, c, a[~ok][:3], b[~ok][:3])


baseline = {}
for backend in backends(default="all"):
    print(backend)
    n_cases = 0
    for name, moments_kwargs in moment_cases.items():
        for aggregation in ["Combined", "Sequential"]:
            for bounds in [None, (0.2, 5)]:
                label = f"{name}, {aggregation}, bounds {bounds}"
                print("  case:", label)
                found = run(backend, moments_kwargs, aggregation, bounds)
                w = found["weights"].get_column(found["weights"].columns[1]).to_numpy()
                assert np.isfinite(w).all() and (w > 0).all(), f"{backend} {label}: bad weights"
                diagnostics = found.get("diagnostics")
                if (
                    not bounds
                    and diagnostics is not None
                    and {"Estimates", "Targets"} <= set(diagnostics.columns)
                ):
                    #   Unbounded, the weighted estimates hit the targets
                    gap = (
                        diagnostics.select(
                            ((pl.col("Estimates") - pl.col("Targets")).abs()
                             / pl.col("Targets").abs().clip(lower_bound=1e-12)).max()
                        ).item()
                    )
                    assert gap < 1e-4, f"{backend} {label}: estimates miss the targets by {gap}"
                if not bounds and name == "no by":
                    #   Entropy balancing: log(final / base weight) is linear
                    #       in the moment's columns, row by row. Weights put on
                    #       the wrong rows can still hit the targets, but not this.
                    j = df_sample.join(found["weights"], on="index")
                    y = np.log(j[found["weights"].columns[1]].to_numpy() / j["w"].to_numpy())
                    X = np.column_stack([np.ones(j.height), j["x0"].to_numpy(), j["x1"].to_numpy()])
                    beta = np.linalg.lstsq(X, y, rcond=None)[0]
                    assert np.abs(y - X @ beta).max() < 1e-6, f"{backend} {label}: weights on the wrong rows"
                if bounds:
                    #   Bounds on the ratio of final to base weight
                    ratio = w / df_sample.sort("index")["w"].to_numpy()
                    assert ratio.min() >= 0.2 - 1e-6 and ratio.max() <= 5 + 1e-6, (
                        f"{backend} {label}: weights outside the bounds"
                    )
                if label not in baseline:
                    baseline[label] = (backend, found)
                else:
                    first, expected = baseline[label]
                    assert expected.keys() == found.keys(), label
                    for part in expected:
                        assert_close(expected[part], found[part], f"{backend} vs {first}, {label}: {part}")
                n_cases += 1
    print(f"  {n_cases} calibrations" + ("" if backend == next(iter(baseline.values()))[0] else ", all match the first backend"))

print("Calibration gives the same weights and diagnostics on every backend run.")
