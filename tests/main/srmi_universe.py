"""
universe= with any condition on imputed variables:
    - a question only asked after a "no", an "or", an amount, and a chain of them
    - nobody outside the universe has an answer, and everyone in it does
    - the shares are close to the truth
    - what's asked depends on it isn't a predictor of it, and what's the same for everyone isn't either
    - the same in parallel, after saving and loading, and with narwhals
    - mistakes are errors, and leave the SRMI as it was
"""

import narwhals as nw
import polars as pl

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.orchestration.utilities import CallInputs
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

c = pl.col
N = 4_000
OUT = "___asked"

set_seed(12)
rng = RandomNumberGenerator()


def u():
    return pl.Series(rng.uniform(size=N))


truth = (
    pl.DataFrame({"id": range(N), "x": rng.normal(size=N)})
    .with_columns(renter=u() < 0.7)
    .with_columns(public=c("renter") & (u() + 0.15 * c("x") < 0.3))
    #   Only asked after a "no", and then only after a "yes"
    .with_columns(reduced=c("renter") & ~c("public") & (u() - 0.15 * c("x") < 0.4))
    .with_columns(months=pl.when("reduced").then((u() * 12).ceil()).otherwise(0.0))
    .with_columns(aid=pl.when(u() < 0.4).then((6 + 0.5 * c("x") + u()).exp().round()).otherwise(0.0))
    #   After either of two, and after an amount
    .with_columns(caseworker=(c("public") | c("reduced")) & (u() < 0.6))
    .with_columns(aid_type=pl.when(c("aid") > 400).then((u() * 3).ceil().cast(pl.Int64)).otherwise(0))
)
missing = {name: u() < 0.25 for name in ["public", "reduced", "months", "aid", "caseworker", "aid_type"]}
UNIVERSES = {
    "public": c("renter"),
    "reduced": c("renter") & ~c("public"),
    "months": "reduced",
    "caseworker": c("public") | c("reduced"),
    "aid_type": c("aid") > 400,
}
#   What's reported. If the answer before is missing, nobody knows whether they'd be asked
df = truth
for name in ["aid", *UNIVERSES]:
    universe = UNIVERSES.get(name, pl.lit(True))
    universe = c(universe) if isinstance(universe, str) else universe
    df = df.with_columns(pl.when(universe.is_not_null() & ~(missing[name] & universe)).then(name).alias(name))


def build(universes=UNIVERSES, **settings):
    given = dict(index="id", predictors=["x", "renter"], n_implicates=2, n_iterations=3, seed=4, parallel=False)
    srmi = SRMI(df, **{**given, **settings})
    srmi.add_two_part("aid", yn_var="any_aid")
    for name, universe in universes.items():
        srmi.add(name, universe=universe)
    return srmi


def completed(srmi):
    srmi.run()
    return [d.lazy().collect() for d in srmi.df_implicates]


def check(files):
    for d in files:
        for name, universe in UNIVERSES.items():
            universe = c(universe) if isinstance(universe, str) else universe
            assert d[name].null_count() == 0, name
            outside = d.filter(~universe)[name].cast(pl.Float64)
            assert (outside == 0).all(), f"{name}: an answer for someone who wasn't asked"
            known = df[name].is_not_null() & df.select(universe.fill_null(False)).to_series()
            assert (d.filter(known)[name] == df.filter(known)[name]).all(), f"{name}: a reported answer changed"
            shares = [f.filter(universe)[name].cast(pl.Float64).mean() for f in (d, truth)]
            print(name, [round(s, 3) for s in shares])
            assert abs(shares[0] - shares[1]) < 0.12 * max(shares[1], 0.5), (name, shares)
        assert not [col for col in d.columns if col.startswith("___")], d.columns


#   One at a time
srmi = build()
serial = completed(srmi)
check(serial)

models = {v.impute_var: v.model for v in srmi.variables}
assert not {"reduced", "months", "caseworker"} & set(models["public"]), models["public"]
assert not {"public", "caseworker", "months"} & set(models["reduced"]), models["reduced"]
assert {"public", "reduced"} <= set(models["caseworker"]), "either can be the reason they were asked"
assert "aid" in models["aid_type"] and "aid_type" not in models["aid"] + models["any_aid"]

#   The same as a y/n for the "no", which is how it had to be done by hand
by_hand = SRMI(
    df.with_columns(private=c("renter") & ~c("public")), index="id", predictors=["x", "renter"],
    n_implicates=8, n_iterations=3, seed=4, parallel=False,
)  # fmt: skip
by_hand.add("private", universe=c("renter")).add("reduced", universe="private")
direct = SRMI(df, index="id", predictors=["x", "renter"], n_implicates=8, n_iterations=3, seed=4, parallel=False)
direct.add("public", universe=c("renter")).add("reduced", universe=c("renter") & ~c("public"))
shares = [
    sum(d.filter(c("renter") & df["reduced"].is_null())["reduced"].mean() for d in completed(one)) / 8
    for one in (by_hand, direct)
]
print("Reduced rent, by hand and with an expression:", shares)
assert abs(shares[0] - shares[1]) < 0.03, shares

#   In parallel (each from its own saved copy), and as narwhals
parallel = completed(build(parallel=CallInputs.budget(max_cpus=2)))
as_nw = {
    **UNIVERSES,
    "reduced": nw.col("renter") & ~nw.col("public"),
    "caseworker": nw.col("public") | nw.col("reduced"),
    "aid_type": nw.col("aid") > 400,
}
for other in [parallel, completed(build(as_nw))]:
    for a, b in zip(serial, other):
        assert a.select(b.columns).equals(b), "not the same values"

#   More iterations continue from the saved run
srmi.extend(4)
check([d.lazy().collect() for d in srmi.df_implicates])

#   A two-part amount, a category and a model without a donor
srmi = build({"public": c("renter")})
srmi.add("reduced", universe=c("renter") & ~c("public"), modeltype=Variable.ModelType.LightGBM,
         parameters=Parameters.LightGBM(error=Parameters.ErrorDraw.Random))  # fmt: skip
srmi.add_two_part("months", yn_var="any_months", universe=~c("public") & c("renter"))
srmi.add_category("aid_type", universe=c("aid") > 400, no_value=0)
for d in completed(srmi):
    assert (d.filter(c("public") | ~c("renter")).select(c("reduced").sum() + c("months").sum()).item()) == 0
    assert d.filter(c("aid") <= 400)["aid_type"].sum() == 0 and d.filter(c("aid") > 400)["aid_type"].min() > 0
    assert (d["any_months"] == (d["months"] > 0)).all()


#   Mistakes
def fails(expected, **settings):
    srmi = build({"public": c("renter")})
    before = (srmi.df.columns, list(srmi.added), dict(srmi.universe_uses))
    try:
        srmi.add("reduced", **settings)
    except ValueError as e:
        assert expected in str(e), e
    else:
        raise AssertionError(f"no error: {expected}")
    assert before == (srmi.df.columns, srmi.added, srmi.universe_uses)


fails("has to be True/False", universe=c("aid") + 1)
fails("ahead of 'public', which its universe uses", universe=~c("public"), before="public")
print("tests/main/srmi_universe.py: all checks passed")
