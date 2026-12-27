"""
StatCalculator and multiple-imputation statistics run on every backend in
SURVEY_KIT_TEST_BACKEND (see _backends.py; all four by default), return
results in that backend, and give the same numbers as polars:
- many statistic types (means, totals, quantiles, spread, counts, gini and
  the not0/missing/share modifiers), weighted and unweighted
- no by groups, one numeric by variable, a string by variable, and two
  groupings at once
- with and without replicate weights (estimates, SEs and replicates)
- table_of_estimates (estimates, SEs, t, p and CIs) and compare()
- MI, with bootstrap and replicate-factor SEs and every grouping above:
  estimates, SEs, degrees of freedom, t, p, missing information, CIs and
  table_of_estimates, for the MI results and for their difference and ratio
  with another MI
"""

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.statistics import Statistics

from _backends import backend_of, backends, to_backend

n = 600
n_replicates = 6
rng = np.random.default_rng(20261223)


def make_data(seed: int) -> pl.DataFrame:
    r = np.random.default_rng(seed)
    x = r.normal(50, 20, n)
    x[r.random(n) < 0.1] = 0.0
    return pl.DataFrame(
        {
            "g": r.integers(0, 3, n),
            "region": r.choice(["north", "south", "west"], n),
            "x": x,
            "y": r.lognormal(10, 1, n),
            "z": r.integers(0, 5, n).astype(float),
        }
        | {f"w_{i}": r.uniform(0.5, 2, n) for i in range(n_replicates + 1)}
    ).with_columns(
        #   Missing values, for the missing/notmissing modifiers
        z=pl.when(pl.col("g") == 1).then(None).otherwise(pl.col("z"))
    )


df = make_data(1)
df_other = make_data(2)
implicates = [make_data(10 + i) for i in range(3)]
replicates = Replicates(weight_stub="w_", n_replicates=n_replicates, bootstrap=True)
#   Replicate factors (SEs centered on the full-sample estimate, not bootstrap)
replicate_factors = Replicates(weight_stub="w_", n_replicates=n_replicates, bootstrap=False)

statistics = [
    Statistics(
        stats=["mean", "sum", "median", "q10", "q97.5", "std", "var", "max", "min"],
        columns=["x", "y"],
    ),
    Statistics(stats=["mean|not0", "sum|not0", "gini"], columns=["x"]),
    Statistics(stats=["n", "weight", "n|missing", "n|notmissing", "n|share"], columns=["z"]),
]
mi_statistics = [
    Statistics(stats=["mean", "median", "q10", "sum", "std"], columns=["x", "y"]),
    Statistics(stats=["mean|not0", "n|share"], columns=["x", "z"]),
]
groupings = {
    "no by": (None, ["Variable"]),
    "by g": (dict(g=["g"]), ["Variable", "g"]),
    "by region": (dict(region=["region"]), ["Variable", "region"]),
}
#   Two groupings at once (the total and by g), without MI
two_groupings = dict(All=[], g=["g"])


def as_polars(df) -> pl.DataFrame:
    return nw.from_native(df).lazy().collect().to_polars()


def normalized(df) -> pl.DataFrame:
    """Floats rounded to 9 significant digits, rows sorted (DuckDB keeps no order)."""
    df = as_polars(df)
    floats = [c for c, t in df.schema.items() if t.is_float()]
    df = df.with_columns(
        [
            pl.when(pl.col(c).is_finite() & (pl.col(c) != 0))
            .then(
                pl.col(c).round_sig_figs(9)
            )
            .otherwise(pl.col(c))
            .alias(c)
            for c in floats
        ]
    )
    return df.sort(df.columns, nulls_last=True)


def assert_same(expected, found, what: str) -> None:
    expected, found = as_polars(expected), as_polars(found)
    assert expected.columns == found.columns, (what, expected.columns, found.columns)
    assert expected.height == found.height, (what, expected.height, found.height)
    keys = [c for c, t in expected.schema.items() if not t.is_float()]
    floats = [c for c in expected.columns if c not in keys]
    if keys:
        expected = expected.sort(keys, nulls_last=True)
        found = found.sort(keys, nulls_last=True)
        assert expected.select(keys).equals(found.select(keys)), what
    for c in floats:
        a, b = expected[c].to_numpy(), found[c].to_numpy()
        #   A t for an SE of 0, which can also be 0 to rounding
        a, b = [np.where(np.abs(v) > 1e12, np.inf, v) if a.dtype.kind == "f" else v for v in (a, b)]
        ok = np.isclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True)
        assert ok.all(), (what, c, a[~ok][:3], b[~ok][:3])


def without_zero_ses(values, ses):
    """
    values (t, df, p or the rate of missing information), blank where the
    SE is 0, such as for a share that's always 1: they're then 0 / 0, or
    anything at all if the SE is 0 only to rounding.
    """
    values, ses = as_polars(values), as_polars(ses)
    #   (not by type: SEs that are all 0 are stored as integers)
    by_columns = {k for _, keys in groupings.values() for k in keys} | {"Variable", "g"}
    keys = [c for c in ses.columns if c in by_columns]
    stats = [c for c in ses.columns if c not in keys]
    zero = ses.select(*keys, *[(pl.col(c).abs() < 1e-12).alias(f"{c}___zero") for c in stats])
    out = values.join(zero, on=keys, how="left", nulls_equal=True, maintain_order="left")
    assert out.height == values.height
    blank = {c + end: f"{c}___zero" for c in stats for end in ("", "_df", "_t") if c + end in values.columns}
    return out.with_columns(
        pl.when(pl.col(z).fill_null(False)).then(None).otherwise(pl.col(c)).alias(c) for c, z in blank.items()
    ).select(values.columns)


def assert_same_table(expected, found, what: str) -> None:
    """A table_of_estimates (keys blanked on all but each estimand's first row)."""
    e, f = normalized(expected), normalized(found)
    #   pandas has no missing integers, so a by variable with a total row
    #       (null) is a float there and shows as "1.0" rather than "1"
    strings = [c for c, t in e.schema.items() if t == pl.String]
    e, f = [
        x.with_columns([pl.col(c).str.replace(r"^(-?\d+)\.0$", "$1") for c in strings])
        for x in (e, f)
    ]
    e, f = e.sort(e.columns, nulls_last=True), f.sort(f.columns, nulls_last=True)
    assert e.columns == f.columns, (what, e.columns, f.columns)
    assert e.height == f.height, (what, e.height, f.height)
    assert_same(e, f, what)


def check_backend(found: dict, backend: str) -> None:
    for what, value in found.items():
        assert backend_of(value) == backend, f"{backend} {what}: got {backend_of(value)}"


def results(backend: str) -> dict:
    out = {}
    data = to_backend(df, backend)
    data_other = to_backend(df_other, backend)

    for weighted in [True, False]:
        weight = "w_0" if weighted else ""
        for name, (by, _) in list(groupings.items()) + [("two groupings", (two_groupings, None))]:
            for with_replicates in [False, True]:
                label = f"{name}, {'weighted' if weighted else 'unweighted'}, {'replicates' if with_replicates else 'no replicates'}"
                if with_replicates and not weighted:
                    continue
                sc = StatCalculator(
                    data,
                    statistics=statistics,
                    weight=weight,
                    replicates=replicates if with_replicates else None,
                    by=by,
                    display=False,
                )
                out[f"{label}: estimates"] = sc.df_estimates
                if with_replicates:
                    out[f"{label}: SEs"] = sc.df_ses
                    out[f"{label}: replicates"] = sc.df_replicates
                    out[f"{label}: table"] = sc.table_of_estimates(
                        estimates_to_show=["estimate", "se", "t", "p", "ci"]
                    )
                    sc_other = StatCalculator(
                        data_other,
                        statistics=statistics,
                        weight=weight,
                        replicates=replicates,
                        by=by,
                        display=False,
                    )
                    d = sc.compare(sc_other)
                    out[f"{label}: difference"] = d["difference"].df_estimates
                    out[f"{label}: difference SEs"] = d["difference"].df_ses
                    out[f"{label}: ratio"] = d["ratio"].df_estimates

    #   Multiple imputation: bootstrap and replicate-factor SEs; no, numeric,
    #       string and two groupings; each with its comparison to another MI
    mi_attrs = ["df_estimates", "df_ses", "df_df", "df_t", "df_p", "df_rate_of_missing_information"]
    mi_cases = [(name, by, keys) for name, (by, keys) in groupings.items()] + [
        ("two groupings", two_groupings, ["Variable", "g"])
    ]
    for reps_name, reps in [("bootstrap", replicates), ("replicate factors", replicate_factors)]:
        for name, by, keys in mi_cases:
            if reps_name != "bootstrap" and name not in ("no by", "two groupings"):
                continue
            arguments = dict(
                statistics=mi_statistics,
                weight="w_0",
                replicates=reps,
                by=by,
                display=False,
            )
            mi = mi_ses_from_function(
                delegate=StatCalculator,
                df_implicates=[to_backend(dfi, backend) for dfi in implicates],
                arguments=arguments,
                join_on=keys,
                parallel=False,
            )
            mi_other = mi_ses_from_function(
                delegate=StatCalculator,
                df_implicates=[to_backend(df_other, backend)]
                + [to_backend(dfi, backend) for dfi in implicates[1:]],
                arguments=arguments,
                join_on=keys,
                parallel=False,
            )
            d = mi.compare(mi_other)
            for result_name, result in [("", mi), (" difference", d["difference"]), (" ratio", d["ratio"])]:
                label = f"MI {name}, {reps_name}{result_name}"
                for attr in mi_attrs:
                    out[f"{label}: {attr}"] = getattr(result, attr)
                out[f"{label}: ci"] = result._df_ci()
                out[f"{label}: table"] = result.table_of_estimates(
                    estimates_to_show=["estimate", "se", "t", "p", "ci", "df"]
                )
    return out


baseline = None
for backend in backends(default="all"):
    print(backend)
    found = results(backend)
    check_backend(found, backend)
    if baseline is None:
        #   Real numbers to match, not empty or all-missing tables
        for what, value in found.items():
            values = as_polars(value).select(pl.selectors.float()).to_numpy()
            assert values.size and np.isfinite(values).any(), f"{what}: no finite values"
            if what.endswith("df_p"):
                #   MI's df_p also carries each statistic's _df and _t columns
                #       (g is a by variable: pandas makes it a float when
                #       the total's row leaves it blank)
                df_pi = as_polars(value)
                p_cols = [
                    c
                    for c, t in df_pi.schema.items()
                    if t.is_float() and c != "g" and not c.endswith(("_df", "_t"))
                ]
                p = df_pi.select(p_cols).to_numpy()
                p = p[np.isfinite(p)]
                assert p.size, f"{what}: no p-values"
                assert ((p >= 0) & (p <= 1)).all(), f"{what}: p outside [0, 1]"
            if what.endswith("df_rate_of_missing_information"):
                #   A share, also where the replicates don't vary (then it's 1)
                ses = found[what.replace("df_rate_of_missing_information", "df_ses")]
                rates = without_zero_ses(value, ses).select(pl.selectors.float().exclude("g"))
                rates = rates.unpivot()["value"].drop_nulls()
                assert rates.is_between(0, 1).all(), f"{what}: {rates.to_list()}"
        baseline = (backend, found)
    else:
        name, expected = baseline
        assert expected.keys() == found.keys()
        for what in expected:
            if what.endswith("table"):
                assert_same_table(expected[what], found[what], f"{backend} vs {name}, {what}")
            else:
                e, f = expected[what], found[what]
                label, _, attr = what.rpartition(": ")
                if attr in ("df_df", "df_t", "df_p", "df_rate_of_missing_information"):
                    e, f = [without_zero_ses(v, r[f"{label}: df_ses"]) for v, r in ((e, expected), (f, found))]
                assert_same(e, f, f"{backend} vs {name}, {what}")
    print(f"  {len(found)} tables in {backend}" + ("" if baseline[0] == backend else f", all match {baseline[0]}"))

print("StatCalculator and MI run on every backend run and give the same estimates.")
