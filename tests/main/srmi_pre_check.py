"""
SRMI.pre_check(): predictors that could cause problems, before the run.

    - set up properly: nothing to say
    - a forgotten universe, and a column calculated from the variable: a
      row that names them, and suggests universe= for the first
    - the threshold can be changed
    - categories with few people in many of them: named for each variable that
      uses them, until they're in its group_levels=, or in_every_model=False
    - a household's summary of the variable, or of what's only asked after it, isn't one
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
from survey_kit.utilities.random import RandomData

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

    #   Occupations: 300, most of them small. Not 40 large ones, or 15 small ones, and not if it's the amount of something
    rng = RandomData(20_000, seed=4).index("id").integer("occupation", 1, 300).integer("large", 1, 40)
    rng.integer("few_small", 1, 5_000).float("x", 0, 1).float("y", 0, 1).integer("yn", 0, 1)
    data = rng.to_df(compress=False).with_columns(
        major=pl.when(c("id") % 2 == 0).then(c("occupation") // 30).otherwise(0), few_small=pl.when(c("few_small") <= 15).then("few_small").otherwise(0),
        yn=c("yn") == 1, asked=c("id") % 2 == 0,
    )  # fmt: skip
    codes = ["occupation", "large", "few_small"]

    #   A partner's answer to the same question isn't made from it, even when they're always the same.
    #       A total with their own answer in it is
    pairs = pl.DataFrame({"id": range(2_000)}).with_columns(
        house=c("id") // 2, line=c("id") % 2 + 1, partner=2 - c("id") % 2, x=c("id") * 7 % 11, plan=c("id") // 2 % 3 == 0
    )
    couples = SRMI.Household(unit="house", line="line", partner="partner")
    assert found(SRMI(pairs, index="id", predictors=["x"], household=couples, parallel=False).add("plan")) == {}
    total = {"house": SRMI.Group(index="house", sources=["plan"], total=True)}
    total = found(SRMI(pairs, index="id", predictors=["x"], groups=total, parallel=False).add("plan"))
    assert total["plan"][0] == ["house_tot_plan"], total

    def jobs(categorical=codes, in_every_model=True, auto=False, **y) -> SRMI:
        srmi = SRMI(
            data, index="id", predictors=["x", "large", "few_small"], categorical=categorical, parallel=False,
            auto_group_categoricals=auto,
        )  # fmt: skip
        srmi.add("y", **y).add("yn")
        return srmi.add("occupation", universe="asked", no_value=0, in_every_model=in_every_model)

    GROUPS = ["major", "occupation"]
    small = found(jobs())
    print(small)
    assert {name: predictors for name, (predictors, _) in small.items()} == {"y": ["occupation"], "yn": ["occupation"]}
    assert "300 of 300 have fewer than 100 people" in small["y"][1] and "group_levels=" in small["y"][1]
    assert list(found(jobs(group_levels=GROUPS))) == ["yn"]
    assert found(jobs(in_every_model=False, group_levels=GROUPS)) == {}
    #   By default they're made groups
    assert found(jobs(auto=True)) == {}
    #   As an amount it isn't a category. Text is one without saying so
    off = dict(index="id", parallel=False, auto_group_categoricals=False)
    amount = SRMI(data, predictors=["x", "occupation"], **off)
    assert found(amount.add("y")) == {}
    text = SRMI(data.with_columns(occupation=pl.format("job {}", "occupation")), predictors=["occupation"], **off)
    assert found(text.add("y"))["y"][0] == ["occupation"]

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

    #   A household's summary leaves the person out in the models of what it uses, so it isn't a problem, even
    #       if everyone lives alone. If the link isn't known, what's missing is the universe
    alone = df.select("id", "age", "worked", "hours").with_columns(line=1)
    for universe, expected in (("worked", []), (None, ["worked"])):
        full_time = SRMI.Household.Summary(c("hours") >= 35, "count", uses=["hours"], in_every_model=True)
        srmi = SRMI(
            alone, index="id", predictors=["age"], parallel=False,
            household=SRMI.Household(unit="id", line="line", summaries={"full_time": full_time}),
        )  # fmt: skip
        srmi.add("worked").add("hours", universe=universe)
        household = found(srmi)
        assert list(household) == expected, household
        assert not expected or ("hours" in household["worked"][0] and 'universe="worked"' in household["worked"][1])

    unchecked = build()
    unchecked.run()
    checked.run()
    assert unchecked.df_implicates[0].collect().equals(checked.df_implicates[0].collect())
    #   And after the run
    assert checked.pre_check().height == 0
    print("PASSED")
