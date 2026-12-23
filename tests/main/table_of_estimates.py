"""
table_of_estimates for StatCalculator and MultipleImputation, with every
statistic it offers, with and without a by variable; the t, p and CI values
it shows; and integer rounding (significant digits).
"""

import narwhals as nw
import numpy as np
import polars as pl
import scipy.stats as st

from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.multiple_imputation import mi_ses_from_function
from survey_kit.statistics.replicates import Replicates
from survey_kit.statistics.rounding import Rounding
from survey_kit.statistics.statistics import Statistics

rng = np.random.default_rng(3)
n = 400
df = pl.DataFrame(
    {"g": rng.integers(0, 3, n), "x": rng.normal(size=n) * 1000 + 50, "y": rng.normal(size=n) + 2}
    | {f"w_{i}": rng.uniform(1, 2, n) for i in range(6)}
)
replicates = Replicates(weight_stub="w_", n_replicates=5, bootstrap=True)
stats = ["mean", "median"]


def as_polars(df) -> pl.DataFrame:
    return nw.from_native(df).lazy().collect().to_polars()


def by_key(df: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    return df.sort(keys)


#   Rounding: an integer is the number of significant digits
r = Rounding(round_output=True)
r.set_round_digits(3)
assert r.round_digits == 3, r.round_digits
r.set_round_digits(True)
assert r.round_digits == 4
r.set_round_digits(False)
assert r.round_digits is None
assert Rounding(round_output=2).round_digits == 2

for label, by, keys in [("no by", None, ["Variable"]), ("by", dict(g=["g"]), ["Variable", "g"])]:
    args = dict(
        statistics=Statistics(stats=stats, columns=["x", "y"]),
        weight="w_0",
        replicates=replicates,
        by=by,
        display=False,
    )
    sc = StatCalculator(df, **args)
    mi = mi_ses_from_function(
        delegate=StatCalculator,
        df_implicates=[df, df.with_columns(x=pl.col("x") * 1.01, y=pl.col("y") + 0.1)],
        arguments=args,
        join_on=keys,
        parallel=False,
    )

    #   Every statistic each offers, unrounded and rounded
    for obj, options in [
        (sc, ["estimate", "se", "t", "p", "ci"]),
        (mi, ["estimate", "se", "t", "p", "ci", "df"]),
    ]:
        for round_output in [None, True, 2]:
            table = as_polars(
                obj.table_of_estimates(estimates_to_show=options, round_output=round_output)
            )
            assert set(table["Statistic"]) == set(options), (label, type(obj).__name__)
            assert table.height == len(options) * as_polars(obj.df_estimates).height

    #   StatCalculator's t and p: |estimate / se| and its two-sided p-value
    est, se = as_polars(sc.df_estimates), as_polars(sc.df_ses)
    t = by_key(as_polars(sc._df_t()), keys)
    p = by_key(as_polars(sc._df_p()), keys)
    expected_t = by_key(
        est.join(se, on=keys, suffix="_se").select(
            keys + [(pl.col(c) / pl.col(f"{c}_se")).abs().alias(c) for c in stats]
        ),
        keys,
    )
    for c in stats:
        assert np.allclose(t[c], expected_t[c]), (label, "t", c)
        assert np.allclose(p[c], 2 * st.t.sf(expected_t[c].to_numpy(), 1_000_000)), (label, "p", c)

    #   MultipleImputation's CI: SE times the t multiple at each estimate's
    #       degrees of freedom, matched by key
    dof, mi_se = as_polars(mi.df_df), as_polars(mi.df_ses)
    ci = by_key(as_polars(mi._df_ci()), keys)
    expected_ci = by_key(
        dof.join(mi_se, on=keys, suffix="_se").select(
            keys
            + [
                (
                    pl.col(f"{c}_se")
                    * pl.col(c).map_elements(lambda v: st.t.ppf(0.975, v), return_dtype=pl.Float64)
                ).alias(c)
                for c in stats
            ]
        ),
        keys,
    )
    assert ci.columns == expected_ci.columns, (label, ci.columns)
    for c in stats:
        assert np.allclose(ci[c], expected_ci[c]), (label, "ci", c)

    #   Rounding to 2 significant digits differs from the default 4
    two = as_polars(sc.table_of_estimates(round_output=2))
    four = as_polars(sc.table_of_estimates(round_output=True))
    assert not two.equals(four), label
    print(f"{label}: table_of_estimates checks passed")

print("table_of_estimates gives every statistic, with correct t, p and CI values.")
