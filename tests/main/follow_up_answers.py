"""
Follow-ups to a y/n (hours and earnings, for people who worked) when the y/n is
imputed too.

Someone drawn as a "no" gets 0 hours. If the next iteration draws them as a
"yes", the earnings model mustn't read those leftover 0 hours as an answer: it
gave them about 20% too little. The y/n's donor gives the follow-ups instead,
until each one's own model draws it.

    - imputed earnings, hours, and how they move together match the truth,
      with add() and with Variables built by hand, in parallel or not
    - reported answers, and people outside a follow-up's universe, don't change
    - a y/n drawn without a donor warns
"""

import tempfile

import narwhals as nw
import polars as pl

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.tutorials.data import synthetic_survey

c = pl.col
ids = ["h_seq", "a_lineno"]
demographics = ["a_age", "a_sex", "a_hga"]

survey = synthetic_survey(n_households=5_000, n_replicates=1)
keep = [*ids, *demographics, "ern_yn", "ern_val", "hrswk"]
df = survey.to_df(compress=False).select(keep)
truth = survey.to_df(compress=False, missing=False).select(keep)
#   Asked only of workers 40 and over
df = df.with_columns(
    senior=pl.when(c("a_age") < 40).then(0.0).when(c("hrswk").is_not_null()).then((100 + c("a_age")) * (c("hrswk") > 0))
)


def srmi_with(**settings) -> SRMI:
    settings = {"parallel": False, "n_implicates": 2, "n_iterations": 4, **settings}
    return SRMI(df=df, index=ids, seed=7, path_model=f"{tempfile.mkdtemp()}/run", **settings)


def with_add(**settings) -> SRMI:
    srmi = srmi_with(predictors=demographics, **settings)
    srmi.add_two_part("ern_val", yn_var="ern_yn")
    srmi.add("hrswk", universe="ern_yn")
    srmi.add("senior", universe=c("ern_yn") & (c("a_age") >= 40))
    return srmi


def by_hand(error=Parameters.ErrorDraw.pmm) -> SRMI:
    logit = Parameters.Regression(model=Parameters.RegressionModel.Logit, error=error)
    ols = Parameters.Regression()
    regression = Variable.ModelType.Regression
    return srmi_with(
        variables=[
            Variable("ern_yn", model=demographics, modeltype=regression, parameters=logit),
            Variable("ern_val", model=[*demographics, "hrswk"], parent="ern_yn", modeltype=regression, parameters=ols),
            Variable("hrswk", model=[*demographics, "ern_val"], parent="ern_yn", modeltype=regression, parameters=ols),
        ]
    )


def workers(completed, which) -> dict:
    """Means, and the correlation, for workers where `which`."""
    return (
        completed.filter(c("ern_yn"))
        .join(df.filter(which).select(ids), on=ids, how="semi")
        .select(
            earnings=c("ern_val").cast(pl.Float64).mean(),
            hours=c("hrswk").cast(pl.Float64).mean(),
            together=pl.corr(c("ern_val").rank(), c("hrswk").rank()),
        )
        .row(0, named=True)
    )


wanted = workers(truth, c("ern_yn").is_null())
for name, srmi in {
    "add()": with_add(),
    "add(), in parallel": with_add(parallel=True),
    "by hand": by_hand(),
}.items():
    srmi.run()
    completed = [f.lazy().collect() for f in srmi.df_implicates]
    got = [workers(f, c("ern_yn").is_null()) for f in completed]
    got = {k: sum(g[k] for g in got) / len(got) for k in wanted}
    print(name, got, "truth", wanted)
    #   (0.77 of the truth before)
    assert abs(got["earnings"] / wanted["earnings"] - 1) < 0.1, (name, got, wanted)
    assert abs(got["hours"] / wanted["hours"] - 1) < 0.05, (name, got, wanted)
    assert abs(got["together"] - wanted["together"]) < 0.12, (name, got, wanted)
    for f in completed:
        both = df.join(f, on=ids, suffix="_out")
        for v in ["ern_yn", "ern_val", "hrswk"]:
            changed = both.filter(c(v).is_not_null() & (c(v) != c(f"{v}_out")))
            assert changed.height == 0, (name, v, changed)
            assert f[v].null_count() == 0
        assert f.filter(~c("ern_yn")).select(c("ern_val", "hrswk").max()).row(0) == (0, 0)
        if name != "by hand":
            assert f.filter(c("a_age") < 40)["senior"].max() == 0
            assert f.filter(c("ern_yn") & (c("a_age") >= 40))["senior"].min() > 100

#   No donor to take them from
srmi = by_hand(error=Parameters.ErrorDraw.Random)
srmi.run()
assert "without a donor" in str(srmi.warnings()["message"].to_list()), srmi.warnings()

print("PASSED")
