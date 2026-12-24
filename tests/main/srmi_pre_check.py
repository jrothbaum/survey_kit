"""
SRMI.pre_check(): predictors that give a variable away, before the run.

    - set up properly: nothing to say
    - a forgotten universe, and a column calculated from the variable: a
      row that names them, and suggests universe= for the first
    - the threshold can be changed
    - it leaves the SRMI as it was: fix what it finds and check again, and the
      imputed values are the same with it or without
"""

import polars as pl

from survey_kit.imputation import pre_check
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.orchestration.utilities import CallInputs
from survey_kit.tutorials.data import synthetic_survey

c = pl.col

df = (
    synthetic_survey(n_households=1_500, n_replicates=1)
    .to_df(compress=False)
    .select(
        id=pl.int_range(pl.len()), age="a_age", sex="a_sex", education="a_hga", region=c("gereg").cast(pl.String),
        worked="ern_yn", earnings="ern_val", hours="hrswk", has_retirement="ret_yn", retirement="ret_val",
        insured="hi_yn",
    )
    .with_columns(full_time=c("hours") >= 35, log_earnings=(c("earnings") + 1).log())
)


def build(universe=True, extra=(), parallel=False) -> SRMI:
    srmi = SRMI(
        df, index="id", predictors=["age", "sex", "education", "region", *extra],
        n_implicates=1, n_iterations=1, seed=1, parallel=parallel,
    )  # fmt: skip
    srmi.add_two_part("earnings", yn_var="worked")
    srmi.add("hours", universe="worked" if universe else None)
    srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62 if universe else None)
    srmi.add("insured")
    return srmi


def found(srmi: SRMI, **kwargs) -> dict[str, tuple[list[str], str]]:
    checked = srmi.pre_check(**kwargs)
    assert checked.columns == ["variable", "predictors", "message"]
    #   It has its own table
    assert srmi.warnings().height == 0
    return {row["variable"]: (row["predictors"], row["message"]) for row in checked.iter_rows(named=True)}


if __name__ == "__main__":
    checked = build()
    models = [(v.impute_var, list(v.model)) for v in checked.variables]
    assert found(checked) == {}
    assert [(v.impute_var, list(v.model)) for v in checked.variables] == models

    forgot = found(build(universe=False))
    print(forgot)
    assert "hours" in forgot["worked"][0] and 'universe="worked"' in forgot["worked"][1]
    #   Only asked at 62 and over
    assert "age" in forgot["has_retirement"][0] and "set its universe=" in forgot["has_retirement"][1]
    assert "insured" not in forgot

    extra = ["full_time", "log_earnings"]
    calculated = found(build(extra=extra))
    print(calculated)
    assert set(extra) <= set(calculated["worked"][0])
    assert calculated["earnings"][0] == ["log_earnings"]

    #   With limits on the CPUs
    limits = CallInputs.budget(max_cpus=1, max_mem_in_mb=8_000, mem_per_job_mb=2_000)
    assert found(build(extra=extra, parallel=limits)) == calculated

    #   A stricter threshold
    assert "age" not in found(build(universe=False), threshold=0.99).get("has_retirement", ([],))[0]

    #   Spouses' and households' answers are predictors too
    households = SRMI(
        df.with_columns(couple=c("id") // 2), index="id", predictors=["age"], parallel=False,
        groups={"couple": SRMI.Group(index="couple", sources=["earnings"])},
    )  # fmt: skip
    households.add_two_part("earnings", yn_var="worked").add("hours", universe="worked")
    assert found(households) == {}
    assert found(households.add("full_time"))["worked"][0] == ["full_time"]

    #   A hot deck's cells are left as they were
    hotdeck = SRMI(df, index="id", predictors=["age"], parallel=False)
    hotdeck.add("worked", modeltype=Variable.ModelType.HotDeck, parameters=Parameters.HotDeck(model_list=["sex", "hours"]))
    hotdeck.add("hours", universe="worked")
    cells = str(hotdeck.variables[0].parameters["model_list"])
    hotdeck.pre_check()
    assert str(hotdeck.variables[0].parameters["model_list"]) == cells

    #   One that fails doesn't stop the others
    check, pre_check.check = pre_check.check, lambda *_: 1 / 0
    assert "didn't finish" in found(build())["worked"][1]
    pre_check.check = check

    #   simple_model() doesn't know who was asked: quiet once it's told
    for exclude, expected in ((None, ["worked"]), ({"worked": ["hours"]}, [])):
        srmi = SRMI.simple_model(
            df.drop("full_time", "log_earnings", "has_retirement", "retirement"),
            index="id", yn_pairs={"earnings": "worked"}, exclude=exclude, parallel=False,
            replication=SRMI.Replication(n_implicates=1, n_iterations=1, seed=1),
        )  # fmt: skip
        simple = found(srmi)
        print(simple)
        assert list(simple) == expected
        assert all("exclude=" in message for _, message in simple.values())

    unchecked = build()
    unchecked.run()
    checked.run()
    assert unchecked.df_implicates[0].collect().equals(checked.df_implicates[0].collect())
    #   And after the run
    assert checked.pre_check().height == 0
    print("PASSED")
