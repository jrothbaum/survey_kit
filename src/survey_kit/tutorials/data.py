"""
A synthetic household survey for the tutorials, shaped like the CPS ASEC.

Every "build it yourself" imputation tutorial starts from the same file and
adds one piece, ending with the full imputation in putting_it_together.py.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ..utilities.random import RandomData

c = pl.col


EDUCATION = ["no diploma", "high school", "some college", "college"]

OCCUPATIONS = {
    440: "Managers",
    800: "Accountants",
    1021: "Software developers",
    2310: "Teachers",
    3255: "Nurses",
    4020: "Cooks",
    4110: "Waiters",
    4220: "Janitors",
    4720: "Cashiers",
    4760: "Retail salespeople",
    5240: "Customer service",
    5740: "Secretaries",
    6230: "Carpenters",
    6260: "Construction laborers",
    7200: "Mechanics",
    9130: "Drivers",
    9620: "Freight laborers",
}


def synthetic_survey(
    n_households: int = 4_000,
    seed: int = 20261221,
    missing: bool = True,
    n_replicates: int = 40,
    categories: bool = False,
) -> RandomData:
    """
    A synthetic CPS ASEC-like survey: one row per adult, in households.

    Columns (ASEC-style names):

    | Column | Meaning |
    |---|---|
    | h_seq, a_lineno, a_spouse | household, line number (1 = householder), spouse's line (0 = none) |
    | a_age, a_sex, a_hga, gereg | age, sex (1/2), education (1-4), region (1-4, per household) |
    | ern_yn, ern_se | worked? self-employed? (only workers) |
    | hrswk, ern_val | usual weekly hours and earnings (0 for non-workers) |
    | int_yn, int_val | any interest income? how much (couples often share one account) |
    | ret_yn, ret_val | any retirement income? how much (only asked at 62+) |
    | hi_yn | health insurance |
    | hfoodsp | SNAP receipt (one answer per household) |
    | repwt_0 ... repwt_{n} | base weight and household-level bootstrap replicates |

    Parameters
    ----------
    n_households : int, optional
        Number of households (about 1.8 adults each). Default is 4,000.
    seed : int, optional
        Default is 20261221.
    missing : bool, optional
        Add the default nonresponse. Default is True. With False, add your
        own with RandomData.missing().

        - the earnings block (ern_yn, ern_se, hrswk, ern_val) skipped by a
          quarter of people, and hours and earnings by a tenth of workers
        - the interest block by a fifth
        - the retirement block by a fifth of people 62+
        - hi_yn by a tenth
        - hfoodsp by a fifth of households
    n_replicates : int, optional
        Replicate weights. Default is 40.
    categories : bool, optional
        Add two categories. Default is False.

        - education: a_hga as text (EDUCATION, from lowest to highest),
          skipped by 15% of people
        - occupation: a code (OCCUPATIONS has their names), 0 for
          non-workers. Skipped with the earnings block, and by another
          tenth of workers. It depends on education, earnings and sex

    Returns
    -------
    RandomData
        Call .to_df(compress=False) for the survey and
        .to_df(compress=False, missing=False) for the true values.

    Examples
    --------
    >>> from survey_kit.tutorials.data import synthetic_survey
    >>> rd = synthetic_survey()
    >>> df, truth = rd.to_df(compress=False), rd.to_df(compress=False, missing=False)
    """
    couple_both_interest = (c("a_spouse") > 0) & (
        c("int_yn").cast(pl.Int8).sum().over("h_seq") >= 2
    )
    rd = (
        RandomData.households(
            n_households=n_households,
            seed=seed,
            spouse_share=0.55,
            others=(1, 2),
            others_share=0.3,
            hh_id="h_seq",
            line="a_lineno",
            spouse="a_spouse",
        )
        #   Demographics
        .integer("a_age", 25, 84)
        .integer("age_young", 18, 29)
        .integer("a_sex", 1, 2)
        .integer("a_hga", 1, 4)
        .integer("gereg", 1, 4, by="h_seq")
        .normal("hh_skill", sd=1.0, by="h_seq")
        .with_columns(
            a_age=pl.when(c("a_lineno") <= 2).then("a_age").otherwise("age_young"),
            a_sex=pl.when((c("a_lineno") == 2) & (c("a_spouse") > 0))
            .then(3 - c("a_sex").first().over("h_seq"))
            .otherwise("a_sex"),
        )
        .normal("skill", mean=0.4 * c("a_hga") + c("hh_skill"), sd=0.5)
        #   Draws for each question...
        .normal("ern_yn", mean=c("skill") - 0.05 * (c("a_age") - 60).clip(0))
        .bernoulli("ern_se", p=0.1 + 0.05 * (c("a_age") > 50).cast(pl.Float64))
        .normal("hrswk", mean=38 + 3 * c("skill"), sd=8)
        .normal(
            "ern_val",
            mean=9.6
            + 0.5 * c("skill")
            + 0.04 * (c("a_age") - 25)
            - 0.0006 * (c("a_age") - 25) ** 2
            + (c("hrswk").clip(5, 80) / 40).log(),
            sd=0.35 + 0.15 * c("ern_se").cast(pl.Float64) + 0.004 * (c("a_age") - 25),
        )
        .normal("int_yn", mean=0.5 * c("skill") + 0.02 * (c("a_age") - 50))
        .np_distribution("int_val", "lognormal", mean=5.5 + 0.5 * c("skill"), sigma=1.0)
        .bernoulli("ret_yn", p=0.6)
        .np_distribution("ret_val", "lognormal", mean=np.log(18_000), sigma=0.6)
        .normal("hi_yn", mean=0.5 * c("skill"))
        .bernoulli("joint", 0.6, by="h_seq")
        .float("snap_draw", 0, 1, by="h_seq")
        #   ...then the questionnaire's rules
        .with_columns(
            ern_yn=c("ern_yn") > 0.3,
            ern_se=(c("ern_yn") > 0.3) & c("ern_se"),
            hrswk=pl.when(c("ern_yn") > 0.3).then(c("hrswk").clip(5, 80).round()).otherwise(0.0),
            ern_val=pl.when(c("ern_yn") > 0.3).then(c("ern_val").exp().round()).otherwise(0.0),
            int_yn=c("int_yn") > 0.4,
            ret_yn=(c("a_age") >= 62) & c("ret_yn"),
        )
        .with_columns(
            int_val=pl.when(~c("int_yn"))
            .then(0.0)
            .when(couple_both_interest & c("joint"))
            .then(c("int_val").round().filter(c("a_lineno") == 1).first().over("h_seq"))
            .otherwise(c("int_val").round()),
            ret_val=pl.when("ret_yn").then(c("ret_val").round()).otherwise(0.0),
            hi_yn=c("hi_yn") + 0.6 * (c("ern_val") > 30_000).cast(pl.Float64) > 0,
            #   More likely with low earnings per adult
            hfoodsp=c("snap_draw")
            < 0.03
            + 0.35
            * (c("ern_val").sum().over("h_seq") / c("h_seq").count().over("h_seq") < 10_000).cast(
                pl.Float64
            ),
        )
        .drop("age_young", "hh_skill", "skill", "joint", "snap_draw")
    )

    #   Weights: a base weight and household-level bootstrap replicates
    rd.float("repwt_0", 800, 3_000, by="h_seq")
    for r in range(1, n_replicates + 1):
        rd.np_distribution(f"repwt_{r}", "exponential", by="h_seq")
    rd.with_columns(*[c(f"repwt_{r}") * c("repwt_0") for r in range(1, n_replicates + 1)])

    if missing:
        rd.missing(["ern_yn", "ern_se", "hrswk", "ern_val"], 0.25, together=True)
        rd.missing(["hrswk", "ern_val"], 0.1, where=c("ern_yn"))
        rd.missing(["int_yn", "int_val"], 0.2, together=True)
        rd.missing(["ret_yn", "ret_val"], 0.2, where=c("a_age") >= 62, together=True)
        rd.missing("hi_yn", 0.1)
        rd.missing("hfoodsp", 0.2, by="h_seq")
    #   (last, so the other columns are the same with or without them)
    if categories:
        _add_categories(rd)
        if missing:
            rd.missing("education", 0.15)
            rd.missing("occupation", 0.1, where=c("ern_yn"), follow="ern_yn")
    return rd


def _add_categories(rd: RandomData) -> None:
    """Education as text, and an occupation for each worker."""
    #   Major groups, from the most to the least education and earnings: the share of workers
    #   down to the bottom of each, and its occupations from the most women to the most men
    groups = [
        (0.35, [2310, 3255, 800, 440, 1021]),
        (0.60, [5740, 4720, 5240, 4760]),
        (0.80, [6260, 9620, 9130, 6230, 7200]),
        (1.00, [4110, 4220, 4020]),
    ]
    rd.normal(
        "major", mean=-2.2 * c("a_hga") - 2.0 * (c("ern_val") / 30_000).clip(0.2, 4).log(), sd=1.5
    ).normal("detailed", mean=0.8 * (c("a_sex") == 1).cast(pl.Float64), sd=1.0)

    def place(column: str) -> pl.Expr:
        """0 to 1, among workers (or non-workers)"""
        return c(column).rank("ordinal").over("ern_yn") / pl.len().over("ern_yn")

    occupation = pl.lit(None, dtype=pl.Int64)
    for share, codes in reversed(groups):
        i = (place("detailed") * len(codes)).ceil().cast(pl.Int64)
        code = i.replace_strict(dict(enumerate(codes, 1)), return_dtype=pl.Int64)
        occupation = pl.when(place("major") <= share).then(code).otherwise(occupation)
    rd.with_columns(
        education=c("a_hga").replace_strict(dict(enumerate(EDUCATION, 1))),
        occupation=pl.when("ern_yn").then(occupation).otherwise(0),
    ).drop("major", "detailed")
