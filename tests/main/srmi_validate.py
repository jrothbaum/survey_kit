"""
SRMI.validate(): hides answers that were reported, imputes them, and compares.

1. With the right model, about 95% of the intervals cover the reported estimate, and the bias is small
2. With a wrong one, they don't, and it's in the summary
3. Nothing about a hidden answer is left: pure noise is imputed no better than by chance, through a
   household, a joint amount, same_as=, an imputed universe and an imputed group's larger group
4. The people who weren't asked aren't scored, and hidden rows are whole households
5. hide_where= hides exactly those rows; both or neither, and other mistakes
6. The SRMI is as it was: run() gives the same imputations with and without validate()
7. compare(), save and load
8. Partners' answers are compared with each other, even if the model doesn't use them
9. differences() finds what the models don't have: a code, a partner's code, partners' own answers and
   an old total, and not much else
"""

import os
import sys

import polars as pl
from polars.testing import assert_frame_equal

from survey_kit import config, logger
from survey_kit.imputation.evaluation.validation import Validation
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.statistics.calculator import StatCalculator
from survey_kit.statistics.statistics import Statistics
from survey_kit.utilities.random import RandomNumberGenerator, set_seed

c = pl.col
folder = f"{config.path_temp_files}/py_srmi_validate"
MT = Variable.ModelType


def fails(message: str, **settings) -> None:
    try:
        linear(500).validate(**settings)
    except ValueError as error:
        assert message in str(error), error
    else:
        raise AssertionError(f"no error for {settings}")


def linear(n: int, squared: float = 0, seed: int = 11, name: str = "linear") -> SRMI:
    """y and z depend on x, and z on y. squared: something the model doesn't know about."""
    set_seed(seed)
    rng = RandomNumberGenerator()
    x = rng.normal(size=n)
    y = 1 + x + squared * x**2 + rng.normal(size=n)
    z = 0.5 * y - x + rng.normal(size=n)
    df = pl.DataFrame({"id": range(n), "x": x, "y": y, "z": z, "w": rng.random(n) + 0.5, "region": rng.integers(0, 5, n)})
    #   Some are really missing
    df = df.with_columns(pl.when(pl.Series(rng.random(n) > 0.1)).then(c(v)).alias(v) for v in "yz")
    srmi = SRMI(
        df, index="id", weight="w", predictors=["x"], modeltype=MT.Regression,
        parameters=Parameters.Regression(model=Parameters.RegressionModel.OLS, error=Parameters.ErrorDraw.Random),
        n_implicates=5, n_iterations=3, seed=seed, parallel=False,
        storage=SRMI.Storage(path_model=f"{folder}/{name}", force_start=True),
    )  # fmt: skip
    return srmi.add("y").add("z")


def households(n_households: int = 3000) -> SRMI:
    """Everything's noise, except that couples' amounts are often the same."""
    set_seed(5)
    rng = RandomNumberGenerator()
    n = 2 * n_households
    df = pl.DataFrame({"hh": [i // 2 for i in range(n)], "line": [1 + i % 2 for i in range(n)]}).with_columns(
        partner=3 - c("line"), age=pl.Series(rng.integers(16, 80, n)),
        works=pl.Series(rng.random(n) < 0.7), renter=pl.Series(rng.random(n_households) < 0.5).repeat_by(2).explode(),
        job_before=pl.Series(rng.integers(0, 40, n)), new_job=pl.Series(rng.integers(0, 40, n)),
        moved=pl.Series(rng.random(n) < 0.3), has=pl.Series(rng.random(n) < 0.6),
        amount=pl.Series(rng.lognormal(5, 1, n)), joint=pl.Series(rng.random(n_households) < 0.5).repeat_by(2).explode(),
        pays=pl.Series(rng.random(n_households) < 0.5).repeat_by(2).explode(),
    )  # fmt: skip
    df = df.with_columns(
        job=pl.when("moved").then("new_job").otherwise("job_before"),
        interest=pl.when("has").then(pl.when("joint").then(c("amount").first().over("hh")).otherwise("amount")).otherwise(0),
        pays=c("pays") & c("renter"),
    ).with_columns(major=c("job") // 5).cast({"job": pl.Float64, "job_before": pl.Float64, "major": pl.Float64})
    #   Whole households, and single answers, that are really missing
    df = df.with_columns(never=pl.Series(rng.random(n_households) < 0.1).repeat_by(2).explode(), skip=pl.Series(rng.random(n) < 0.05))
    srmi = SRMI(
        df, index=["hh", "line"], predictors=["age", "renter", "job_before"], missing=c("never"),
        categorical=["job", "job_before"], shared="couple",
        household=SRMI.Household("hh", line="line", partner="partner", head=c("line") == 1, partner_answers=["works", "interest"]),
        parameters=Parameters.LightGBM(parameters={"num_iterations": 10, "num_leaves": 8, "num_threads": 2}),
        n_implicates=2, n_iterations=2, seed=3, parallel=False,
        storage=SRMI.Storage(path_model=f"{folder}/households", force_start=True),
    )  # fmt: skip
    srmi.add("works", missing=c("skip"))
    srmi.add_two_part("interest", yn_var="has_interest", yn=c("has"))
    srmi.add("job", same_as="job_before")
    srmi.add("pays", universe=c("renter"), unit="hh")
    #   In a universe that depends on an imputed answer, and with an imputed group
    srmi.add("tips", value=c("amount") + 1, universe=c("works") & (c("age") < 60), group_levels=["major", "job"])
    return srmi


def couples(answers: list[str]) -> Validation:
    """Partners nearly always have the same coverage. partner_answers= says whether the model knows that."""
    set_seed(11)
    rng = RandomNumberGenerator()
    n = 3000
    df = pl.DataFrame({"hh": [i // 2 for i in range(2 * n)], "line": [1 + i % 2 for i in range(2 * n)]}).with_columns(
        partner=3 - c("line"), age=pl.Series(rng.integers(16, 80, 2 * n)),
        covered=pl.Series(rng.random(n) < 0.3).repeat_by(2).explode() ^ pl.Series(rng.random(2 * n) < 0.05),
        rent=pl.Series(rng.lognormal(5, 1, n)).repeat_by(2).explode(),
    )  # fmt: skip
    people = SRMI.Household("hh", line="line", partner="partner", head=c("line") == 1, partner_answers=answers, others_answers=[])
    srmi = SRMI(
        df, index=["hh", "line"], predictors=["age", *people.columns()], household=people,
        parameters=Parameters.LightGBM(parameters={"num_iterations": 20, "num_leaves": 4, "num_threads": 2}),
        n_implicates=3, n_iterations=4, seed=3, parallel=False,
        storage=SRMI.Storage(path_model=f"{folder}/couples_{len(answers)}", force_start=True),
    )  # fmt: skip
    return srmi.add("covered").add("rent", unit="hh").validate(hide_share=0.3)


def partners_answers() -> None:
    """8) A relationship between partners that's left out of the model is still checked, and found."""
    pair = (c("variable") == "covered") & (c("by") == "covered (couple)")
    without, with_it = couples([]), couples(["covered"])
    print(without.issues, with_it.issues)
    missing, found = (check.estimates.filter(pair).row(0, named=True) for check in (without, with_it))
    assert missing["reported"] > 0.6 and missing["imputed"] < 0.2, missing
    assert without.issues.filter(pair).height == 1, without.issues
    assert found["imputed"] > missing["imputed"] + 0.3, found
    #   (the household's own answer is the same for both)
    assert not without.estimates.filter(c("by").str.starts_with("rent (")).height


def differences() -> None:
    """9) pay depends on a code (without an order) and the partner's, and the models have neither."""
    set_seed(11)
    rng = RandomNumberGenerator()
    n = 8000
    df = pl.DataFrame({"hh": [i // 2 for i in range(n)], "line": [1 + i % 2 for i in range(n)]}).with_columns(
        partner=3 - c("line"), age=pl.Series(rng.integers(16, 80, n)), code=pl.Series(rng.integers(0, 40, n)),
        covered=pl.Series(rng.random(n // 2) < 0.3).repeat_by(2).explode() ^ pl.Series(rng.random(n) < 0.05),
        **{f"noise{i}": pl.Series(rng.normal(size=n)) for i in range(20)},
    ).with_columns(theirs=c("code").sum().over("hh") - c("code")).with_columns(
        pay=(8 + c("age") / 40 + (c("code") % 4 == 1) - 0.8 * (c("theirs") % 4 == 2) + 0.5 * pl.Series(rng.normal(size=n))).exp()
    )  # fmt: skip
    #   (in another order, and with the people who aren't in the SRMI too)
    original = df.with_columns(total=c("pay") * 1.1 + 50, kind=pl.format("k{}", c("code") % 4)).drop("theirs")
    original = pl.concat([original, original.head(10).with_columns(c("hh") + n)]).reverse()
    srmi = SRMI(
        df.drop("code", "theirs", pl.selectors.starts_with("noise")), index=["hh", "line"], predictors=["age"],
        household=SRMI.Household("hh", line="line", partner="partner", head=c("line") == 1, partner_answers=[], others_answers=[]),
        parameters=Parameters.LightGBM(parameters={"num_iterations": 40, "num_leaves": 8, "num_threads": 2}),
        n_implicates=3, n_iterations=2, seed=3, parallel=False,
        storage=SRMI.Storage(path_model=f"{folder}/differences", force_start=True),
    )  # fmt: skip
    check = srmi.add("covered").add("pay").validate(hide_share=0.3)
    found = check.differences(original.lazy())
    print(found)
    assert found["error"].is_not_null().all() and found["error"].abs().is_sorted(descending=True)
    listed = {(r["variable"], r["whose"], r["by"]): r for r in found.iter_rows(named=True)}
    assert listed["pay", "", "kind"]["group"] == "k1" and listed["pay", "couple", "kind"]["group"] == "k2", found
    assert listed["covered", "couple", "covered"]["reported"] > 0.7 > 0.5 > listed["covered", "couple", "covered"]["imputed"]
    assert listed["pay", "", "total"]["explains"] > 0.9 and not listed["pay", "", "total"]["in_model"]
    #   What the model has isn't there, and hardly any of the 80 that are noise are
    assert ("pay", "", "age") not in listed and sum("noise" in by for _, _, by in listed) <= 5, found
    #   Only some of it, with the same results
    alone = check.differences(original, columns=["kind"], variables=["pay"], whose=[""])
    same = found.filter(variable="pay", whose="").filter(c("by").is_in(["kind", "covered", "pay"]))
    assert_frame_equal(alone, same)
    assert check.differences().filter(c("by").str.starts_with("noise")).is_empty()
    for bad, message in [(dict(df=original, columns=["nothing"]), "nothing"), (dict(df=pl.concat([original] * 2)), "more than one row"),
                         (dict(variables=["x"]), "variables="), (dict(whose=["spouse"]), "whose=")]:  # fmt: skip
        try:
            check.differences(**bad)
        except ValueError as error:
            assert message in str(error), error
        else:
            raise AssertionError(message)
    #   Nobody whose answer was hidden had one
    check.df_known = check.df_known.with_columns(pay=pl.lit(False))
    assert set(check.differences(original)["variable"]) == {"covered"}


def other_kinds() -> None:
    """Variables made by hand, hot decks, first_alone=, an ordered text category, pandas and parallel jobs."""
    import narwhals as nw

    set_seed(9)
    rng = RandomNumberGenerator()
    n = 3000
    x, noise = rng.integers(0, 6, n), rng.normal(size=n)
    df = pl.DataFrame({"hh": [i // 3 for i in range(n)], "id": range(n), "x": x, "w": rng.random(n) + 0.5}).with_columns(
        works=pl.Series(x + noise > 1.5), pay=pl.Series(1000 + 100.0 * x + 50 * rng.normal(size=n)).round(0),
        health=pl.Series(["poor", "fair", "good"])[pl.Series(x // 2 + (noise > 1)).clip(0, 2).to_list()],
        score=pl.Series(x + rng.normal(size=n)),
    )  # fmt: skip
    df = df.with_columns(pay=pl.when("works").then("pay").otherwise(0))
    df = df.with_columns(pl.when(pl.Series(rng.random(n) > 0.1)).then(c(v)).alias(v) for v in ["works", "health", "score"])
    df = df.with_columns(pl.when(c("works").is_not_null()).then("pay").alias("pay"))
    settings = dict(n_implicates=2, n_iterations=2, seed=4, weight="w", index="id")

    def storage(name):
        return SRMI.Storage(path_model=f"{folder}/{name}", force_start=True)

    #   A hot deck: the amount is from the same donor as the yes/no
    deck = SRMI(df, predictors=["x"], modeltype=MT.HotDeck, parameters=Parameters.HotDeck(model_list=[["x"]]),
                parallel=False, storage=storage("deck"), **settings)  # fmt: skip
    deck.add_two_part("pay", yn_var="works")
    deck = deck.validate()

    #   By hand, with a universe as Where=. health is text, with an order. The input is pandas'
    trees = Parameters.LightGBM(parameters={"num_iterations": 20, "num_leaves": 6, "num_threads": 2})
    groups = {"hh": SRMI.Group(index="hh", sources=["score"])}
    by_hand = SRMI(
        nw.from_native(df).to_pandas(), groups=groups, parallel=True, storage=storage("by_hand"), **settings,
        variables=[
            Variable("works", model=["x"], modeltype=MT.LightGBM, parameters=trees),
            Variable("pay", model=["x", "score"], modeltype=MT.LightGBM, parameters=trees,
                     sample=Variable.Sample(Where=nw.col("works"))),
            Variable("score", model=["x", "hh_oth_score"], modeltype=MT.LightGBM, parameters=trees),
        ],
    ).validate(hide_share=0.3)  # fmt: skip

    added = SRMI(df, predictors=["x"], ordered={"health": ["poor", "fair", "good"]}, groups=groups, parameters=trees,
                 parallel=False, storage=storage("added"), **settings)  # fmt: skip
    added.add("health").add("score", first_alone=True)
    added = added.validate(sample_share=0.8)
    assert added.srmi.df.group_by("hh").len()["len"].unique().to_list() == [3]
    blank = added.srmi.df.filter(c("health").is_null() & c("score").is_null()).group_by("hh").agg(c("___alone_score___").sum())
    assert (blank["___alone_score___"] == 1).mean() > 0.9, blank
    assert set(added.estimates.filter(c("statistic").str.starts_with("share"))["statistic"]) == {
        "share poor", "share fair", "share good"
    }  # fmt: skip

    for check in (deck, by_hand, added):
        print(check)
        assert check.estimates["imputed"].null_count() == 0
        assert check.estimates["error"].abs().mean() < 2.5, check
        #   x predicts everything, and it still does
        related = check.estimates.filter((c("by") == "x") & (c("statistic") == "correlation"))
        assert related.height and (related["imputed"] - related["reported"]).abs().max() < 0.12, related
    #   (a pandas function, as the data were)
    frame = by_hand._as_given(by_hand._reported())
    assert type(frame).__module__.startswith("pandas"), type(frame)


def main() -> None:
    partners_answers()
    differences()
    other_kinds()

    #   1) The right model
    srmi = linear(4000)
    before = srmi.df.clone()
    check = srmi.validate(hide_share=0.3)
    print(check)
    assert_frame_equal(srmi.df, before)
    assert not srmi.setup_complete and not srmi.implicates
    covered = check.estimates["covered"].mean()
    assert covered > 0.8, covered
    assert check.estimates["error"].abs().mean() < 1.5
    row = check.summary.row(0, named=True)
    y = before.join(check.df_known.filter("y").select("___rownumber"), on="___rownumber", how="semi")
    assert row["n"] == y.height and abs(row["reported"] - (y["y"] * y["w"]).sum() / y["w"].sum()) < 1e-9
    print(check.estimates)
    assert set(check.estimates.filter(statistic="correlation")["by"]) == {"x", "z"}
    #   (what it is for two draws of y, given x)
    assert 0.4 < row["rank_correlation"] < 0.55, row
    #   Hidden, and not just missing: about 30% of the 90% who reported
    assert abs(row["n"] / 4000 - 0.27) < 0.02

    #   6) run() isn't affected
    srmi.run()
    alone = linear(4000, name="alone")
    alone.run()
    for a, b in zip(srmi.df_implicates, alone.df_implicates):
        assert_frame_equal(a.lazy().collect(), b.lazy().collect())
    try:
        srmi.validate()
    except ValueError as error:
        assert "before run()" in str(error)
    else:
        raise AssertionError("validate() after run()")

    #   Two rare answers that nobody gave both of, imputed at random, aren't an issue
    set_seed(5)
    rng = RandomNumberGenerator()
    u = rng.random(6000)
    rare = pl.DataFrame({"id": range(6000), "x": rng.normal(size=6000), "a": u < 0.03, "b": u > 0.97})
    srmi = SRMI(
        rare, index="id", predictors=["x"], modeltype=MT.Regression, parameters=Parameters.Regression(),
        n_implicates=3, n_iterations=1, seed=5, parallel=False,
        storage=SRMI.Storage(path_model=f"{folder}/rare", force_start=True),
    )  # fmt: skip
    both = srmi.add("a").add("b").validate(hide_share=0.5).estimates.filter(variable="a", by="b")
    assert both["reported"].item() < 0 and both["se"].item() > 0.015 and abs(both["error"].item()) < 3, both

    #   2) A wrong model: only for the people with a large x, who are the ones who are hidden
    wrong = linear(4000, squared=0.7, name="wrong").validate(hide_where=c("x") > 1)
    print(wrong.summary)
    row = wrong.summary.row(0, named=True)
    assert row["bias"] / row["se"] < -4 and row["coverage"] < 0.5, row
    #   ... and at the top of what's printed. The right one has few
    assert "mean" in wrong.issues["statistic"] and wrong.issues["error"].abs().is_sorted(descending=True), wrong.issues
    assert "POTENTIAL ISSUES" in repr(wrong).split("Each variable")[0] and "clearly off" in wrong._headline()
    assert check.issues.height <= 2, check.issues

    #   5) Exactly those rows (the ones who reported)
    hidden = before.filter((c("region") == 2) & c("y").is_not_null())["id"]
    where = linear(4000, name="where").validate(hide_where=c("region") == 2, n_implicates=2, n_iterations=1)
    assert where.srmi.df.filter(c("id").is_in(hidden.implode()))["y"].null_count() == len(hidden)
    assert where.srmi.df["y"].null_count() == before["y"].null_count() + len(hidden)
    assert len(where.srmi.implicates) == 2 and where.srmi.replication.n_iterations == 1
    small = linear(4000, name="small").validate(sample_share=0.25, n_implicates=1, n_iterations=1)
    assert small.srmi.df.height == 1000 and small.estimates["covered"].null_count() == small.estimates.height
    fails("not both", hide_share=0.2, hide_where=c("x") > 0)
    fails("hide_share=1.5", hide_share=1.5)
    fails("sample_share=0", sample_share=0)
    fails("for nobody", hide_where=c("x") > 1000)
    fails("for everyone", hide_where=c("x") < 1000)
    fails("another folder", path_model=f"{folder}/linear")

    #   7) A statistic of one's own, and again after loading it
    def by_region(df):
        stats = Statistics(stats=["mean"], columns=["y", "z"])
        return StatCalculator(df, statistics=stats, weight="w", by={"region": ["region"]}, display=False)

    table = check.compare(by_region)
    assert table.height == 10 and table["covered"].mean() >= 0.7, table
    loaded = Validation.load(f"{folder}/linear")
    assert_frame_equal(loaded.summary, check.summary)
    assert_frame_equal(loaded.compare(by_region), table)

    #   3) and 4) A household
    srmi = households()
    before = srmi.df
    check = srmi.validate(hide_share=0.3)
    print(check.summary)
    known, df = check.df_known, check.srmi.df
    blank = before.join(known.select("___rownumber"), on="___rownumber", how="semi")
    assert blank.group_by("hh").len()["len"].min() >= 1
    hidden_households = set(blank["hh"])
    here = df.filter(c("hh").is_in(list(hidden_households)))
    #   Whoever wasn't asked still isn't, and everything else is blank
    assert here.filter(c("renter"))["pays"].null_count() == here.filter(c("renter")).height
    assert not here.filter(~c("renter"))["pays"].is_null().any()
    for name in ("works", "has_interest", "interest", "job", "major"):
        assert here[name].null_count() == here.height, name
    assert here["___couple_interest_same___"].null_count() == here.height
    assert not here["___couple_interest_role___"].is_null().any()
    assert here.filter(c("age") >= 60)["tips"].to_list() == [0] * here.filter(c("age") >= 60).height
    assert here.filter(c("age") < 60)["tips"].null_count() == here.filter(c("age") < 60).height
    renters = before.join(known.filter("pays").select("___rownumber"), on="___rownumber", how="semi")
    assert renters["renter"].all()
    everyone = df["hh"].is_in(list(hidden_households))
    assert df.filter(~everyone)["works"].null_count() == before.filter(~everyone)["works"].null_count()
    #   Noise isn't predicted
    scores = {row["variable"]: row for row in check.summary.iter_rows(named=True)}
    for name in ("works", "has_interest", "pays"):
        assert abs(scores[name]["same"] - scores[name]["by_chance"]) < 0.06, scores[name]
    for name in ("interest", "tips"):
        assert abs(scores[name]["rank_correlation"]) < 0.1, scores[name]
    #   (70% are the same as before, and it says so for the person, not who)
    assert abs(scores["job"]["same"] - 0.7**2) < 0.09, scores["job"]
    by = set(check.estimates.filter((c("variable") == "tips") & (c("by") != "") & (c("statistic") != "correlation"))["by"])
    assert "major=1.0" in by, by
    table = check.compare(
        lambda df: StatCalculator(df, statistics=Statistics(stats=["mean"], columns=["tips"]), by={"major": ["major"]}, display=False)
    )
    assert table.height == 8 and table["imputed"].null_count() == 0, table
    #   A couple's answers, and how alike they are
    couples = check.estimates.filter(c("by") == "interest (couple)")
    assert couples["reported"].item() > 0.3 and abs(couples["bias"].item()) < 0.15, couples
    logger.info("srmi_validate: all checks passed")


if __name__ == "__main__":
    main()
