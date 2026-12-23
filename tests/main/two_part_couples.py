"""
A two_part y/n drawn spouse by spouse: the second spouse's y/n is predicted
from the first's new y/n and an amount that goes with it. Only the y/n's
column used to be updated between the two, so the second saw a new "no" next
to the last iteration's amount, and couples came out too different.

Checks that the couple's columns agree with each other whenever a spouse is
predicted, and that imputed couples are as alike as observed ones.
"""

import tempfile

import narwhals as nw
import numpy as np
import polars as pl

from survey_kit.imputation import impute
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable

c = pl.col
rng = np.random.default_rng(11)
n = 8_000
shared = np.repeat(rng.normal(size=n // 2), 2)
x = rng.normal(size=n)
amount = np.where(1.5 * shared + 0.5 * x + 0.5 * rng.normal(size=n) > 0.5, np.exp(5 + shared + 0.3 * rng.normal(size=n)), 0.0)
missing = np.repeat(rng.uniform(size=n // 2) < 0.35, 2)
data = pl.DataFrame({"id": np.arange(n), "couple": np.arange(n) // 2, "x": x, "amount": amount}).with_columns(
    pl.when(~pl.Series(missing)).then("amount").alias("amount")
)

#   What each round's rows are predicted from
rounds = []
draw_rounds = impute.Impute._draw_rounds


def recording(self, df, df_impute, draw, predict, **kwargs):
    def watched(rows):
        rounds.append((self.variable.impute_var, nw.from_native(rows).lazy().collect().to_polars()))
        return predict(rows)

    return draw_rounds(self, df, df_impute, draw, watched, **kwargs)


impute.Impute._draw_rounds = recording

for modeltype in [Variable.ModelType.LightGBM, Variable.ModelType.Regression]:
    rounds.clear()
    with tempfile.TemporaryDirectory() as path:
        srmi = SRMI(
            data, index="id", predictors=["x"], modeltype=modeltype, n_implicates=1, n_iterations=4, seed=2,
            groups={"couple": SRMI.Group(index="couple", sources=["amount", "any"])}, path_model=f"{path}/m",
            parallel=False,
        )
        srmi.add_two_part("amount", yn_var="any")
        srmi.run()
        out = nw.from_native(srmi.df_implicates[0]).lazy().collect().to_native()

    seen = [rows for name, rows in rounds if name == "any" and "couple_oth_amount" in rows.columns]
    assert len(seen) >= 3 and all(rows.height for rows in seen)
    for rows in seen:
        assert (rows["couple_oth_any"].cast(pl.Boolean) == (rows["couple_oth_amount"] > 0)).all(), (
            "a partner's y/n and amount disagree"
        )

    couples = out.with_columns(m=pl.Series(missing)).group_by("couple").agg(
        c("any").cast(pl.Float64).first().alias("a"), c("any").cast(pl.Float64).last().alias("b"), c("m").first()
    )
    alike = {k: couples.filter(c("m") == k).select(pl.corr("a", "b")).item() for k in (False, True)}
    print(modeltype.name, {k: round(v, 2) for k, v in alike.items()})
    assert alike[True] > alike[False] - 0.1, alike

print("PASSED")
