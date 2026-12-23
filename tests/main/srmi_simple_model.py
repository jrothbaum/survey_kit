"""
SRMI.simple_model() decisions, checked through simple_model_summary():
which columns it imputes, binary vs continuous detection, a class given
in classes=, a model override, per-variable and global exclusions, and
variables_to_impute. Then a short run fills every missing value.
"""

import narwhals as nw
import polars as pl

from survey_kit import config
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.utilities.random import RandomData

df = (
    RandomData(n_rows=2_000, seed=20261223)
    .index("person_id")
    .integer("age", 18, 89)
    .integer("region", 1, 4)
    .normal("x1")
    .normal("income", mean=40_000 + 8_000 * pl.col("x1"), sd=5_000)
    .with_columns(employed=(pl.col("x1") > 0).cast(pl.Int64))
    .with_columns(score=pl.col("x1") * 2)
    .missing("income", 0.2)
    .missing("employed", 0.15)
    .missing("score", 0.1)
    .to_df(compress=False)
)


def build(**kwargs) -> SRMI:
    return SRMI.simple_model(
        df=df,
        index="person_id",
        replication=SRMI.Replication(n_implicates=1, n_iterations=2),
        parallel=SRMI.Parallel(enabled=False),
        storage=SRMI.Storage(
            path_model=f"{config.path_temp_files}/test_srmi_simple_model", force_start=True
        ),
        **kwargs,
    )


def summary_by_variable(srmi: SRMI) -> dict:
    return {row["variable"]: row for row in srmi.simple_model_summary().to_dicts()}


#   Every column with missing values, classified from the data
s = summary_by_variable(build())
assert set(s) == {"income", "employed", "score"}, set(s)
assert s["employed"]["class"] == "binary" and s["employed"]["class_from"] == "detected", s["employed"]
assert s["income"]["class"] == "continuous", s["income"]
assert all(row["model_from"] == "default" for row in s.values())
#   The index is never a predictor
assert all("person_id" not in row["predictors"] for row in s.values())
print("ok - columns to impute and detected classes")

#   A given class, a model override, exclusions, variables_to_impute
s = summary_by_variable(
    build(
        variables_to_impute=["income", "employed"],
        classes={"employed": Variable.Class.continuous},
        model={Variable.Class.continuous: Variable.ModelType.Regression},
        exclude={"income": ["age"]},
        exclude_global=["region"],
    )
)
assert set(s) == {"income", "employed"}, set(s)
assert s["employed"]["class"] == "continuous" and s["employed"]["class_from"] == "given"
assert all(row["model_from"] == "override" for row in s.values())
assert all("Regression" in str(row["modeltype"]) for row in s.values()), s
assert "age" not in s["income"]["predictors"] and "age" in s["employed"]["predictors"]
assert all("region" not in row["predictors"] for row in s.values())
print("ok - classes, model override, exclusions and variables_to_impute")

#   auto_binary=False: unclassified variables default to continuous
s = summary_by_variable(build(auto_binary=False))
assert s["employed"]["class"] == "continuous" and s["employed"]["class_from"] == "default"
print("ok - auto_binary=False")

#   A short run fills every missing value
srmi = build()
srmi.run()
df_out = nw.from_native(srmi.implicates[0].df_full()).lazy().collect().to_polars()
nulls = df_out.select(pl.col("income", "employed", "score").null_count()).row(0)
assert nulls == (0, 0, 0), nulls
print("ok - run imputes every missing value")

print("All SRMI.simple_model checks passed.")
