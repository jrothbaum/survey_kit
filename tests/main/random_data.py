import polars as pl

from survey_kit.utilities.random import RandomData

c = pl.col

rd = (
    RandomData.households(n_households=2_000, seed=20261221)
    .normal("x")
    .normal("hh_effect", by="hh_id")
    .normal("y", mean=1 + 2 * c("x"), sd=0.5)
    .bernoulli("worked", p=0.3 + 0.4 * (c("x") > 0).cast(pl.Float64))
    .choice("region", ["ne", "mw", "s", "w"], by="hh_id")
    .integer("age", 18, 80)
    .with_columns(
        hours=pl.when("worked").then(40.0).otherwise(0.0),
        log_y=lambda df, rng: df["y"] + rng.normal(scale=0.1, size=len(df)),
    )
    .missing("worked", 0.2)
    .missing("hours", 0.1, follow="worked")
    .missing("y", 0.3, where=c("age") >= 62)
    .missing("region", 0.25, by="hh_id")
    .missing(["x", "log_y"], 0.1, together=True)
)
df = rd.to_df(compress=False)
truth = rd.to_df(compress=False, missing=False)

#   Households: lines start at 1, spouses point at each other
assert df.group_by("hh_id").agg(c("line").min())["line"].max() == 1
spouses = df.filter(c("spouse") > 0)
assert (spouses["spouse"] == 3 - spouses["line"]).all()

#   by=: one value per household
assert df.group_by("hh_id").agg(c("hh_effect").n_unique())["hh_effect"].max() == 1
assert truth.group_by("hh_id").agg(c("region").n_unique())["region"].max() == 1

#   Types
assert df.schema["worked"] == pl.Boolean
assert df.schema["age"] == pl.Int64
assert df["age"].min() >= 18 and df["age"].max() <= 80

#   Missing values
assert truth.null_count().sum_horizontal().item() == 0
assert df.filter(c("worked").is_null() & c("hours").is_not_null()).height == 0
assert df.filter((c("age") < 62) & c("y").is_null()).height == 0
regions = df.group_by("hh_id").agg(c("region").is_null().n_unique())
assert regions["region"].max() == 1
assert (df["x"].is_null() == df["log_y"].is_null()).all()
print(df.null_count())
print("random_data: ok")
