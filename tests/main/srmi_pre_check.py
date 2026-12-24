"""
SRMI(pre_check=...): warnings about predictors that give a variable away.

    - set up properly: nothing to say
    - a forgotten universe, and a column calculated from the variable: a
      warning that names them, and suggests universe= for the first
    - the threshold can be changed, and the check is on by default
    - it only warns: the imputed values are the same with it or without
"""

import polars as pl

from survey_kit.imputation import pre_check
from survey_kit.imputation.srmi import SRMI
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


def run(setting, universe=True, extra=(), parallel=False) -> SRMI:
    srmi = SRMI(
        df, index="id", predictors=["age", "sex", "education", "region", *extra],
        n_implicates=1, n_iterations=1, seed=1, parallel=parallel, pre_check=setting,
    )
    srmi.add_two_part("earnings", yn_var="worked")
    srmi.add("hours", universe="worked" if universe else None)
    srmi.add_two_part("retirement", yn_var="has_retirement", universe=c("age") >= 62 if universe else None)
    srmi.add("insured")
    srmi.run()
    return srmi


def warned(srmi: SRMI) -> dict[str, str]:
    found = srmi.warnings().filter(c("message").str.starts_with("pre_check"))
    return dict(zip(found["variable"], found["message"]))


if __name__ == "__main__":
    assert SRMI(df, index="id").pre_check is True
    checked = run(True)
    assert warned(checked) == {}, warned(checked)

    messages = warned(run(True, universe=False))
    print(messages)
    assert "hours" in messages["worked"] and 'universe="worked"' in messages["worked"]
    #   Only asked at 62 and over
    assert "mostly by age" in messages["has_retirement"] and "set its universe=" in messages["has_retirement"]
    assert "insured" not in messages

    messages = warned(run(True, extra=["full_time", "log_earnings"]))
    print(messages)
    assert "full_time" in messages["worked"] and "log_earnings" in messages["worked"]
    assert "mostly by log_earnings" in messages["earnings"]

    #   The same in a parallel run
    limits = CallInputs.budget(max_cpus=4, max_mem_in_mb=8_000, mem_per_job_mb=2_000)
    assert warned(run(True, extra=["full_time", "log_earnings"], parallel=limits)) == messages

    #   A stricter threshold
    assert "has_retirement" not in warned(run(0.99, universe=False)) or "by age" not in warned(
        run(0.99, universe=False)
    )["has_retirement"]

    #   A check that fails doesn't stop the run
    check, pre_check.check = pre_check.check, lambda *_: 1 / 0
    assert "didn't finish" in warned(run(True))["worked"]
    pre_check.check = check

    #   simple_model() doesn't know who was asked: quiet once it's told
    for exclude, expected in ((None, ["worked"]), ({"worked": ["hours"]}, [])):
        srmi = SRMI.simple_model(
            df.drop("full_time", "log_earnings", "has_retirement", "retirement"),
            index="id", yn_pairs={"earnings": "worked"}, exclude=exclude, parallel=False,
            replication=SRMI.Replication(n_implicates=1, n_iterations=1, seed=1),
        )  # fmt: skip
        srmi.run()
        found = warned(srmi)
        print(found)
        assert list(found) == expected
        assert all("exclude=" in message for message in found.values())

    unchecked = run(False)
    assert warned(unchecked) == {}
    assert unchecked.df_implicates[0].collect().equals(checked.df_implicates[0].collect())
    print("PASSED")
