"""
CatBoost/XGBoost: text categorical predictors reach the estimator as
categoricals, in fit and predict.

SRMI.simple_model(categorical_predictors=...) used to declare them only after
the estimator was built, so CatBoost read text as numbers and killed Python.

    - simple_model: pmm and cv_folds; the y/n has its own exclude
    - numeric codes and nulls in a categorical predictor
    - a parallel run gives the same values
    - categoricals declared in the user's own Parameters are kept
    - text that nobody declared: an error, not a crash
"""

import catboost
import polars as pl
import xgboost

from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.orchestration.utilities import CallInputs
from survey_kit.tutorials.data import synthetic_survey

c = pl.col
MT = Variable.ModelType

df = (
    synthetic_survey(n_households=600, n_replicates=1)
    .to_df(compress=False)
    .select(
        id=pl.int_range(pl.len()), age="a_age", sex="a_sex",
        region=pl.lit("region ") + c("gereg").cast(pl.String),
        state=pl.lit("state ") + (c("h_seq") % 20).cast(pl.String),
        worked="ern_yn", earnings="ern_val", hours="hrswk",
    )
)  # fmt: skip

#   What each fit and predict was given: (method, its categorical columns, declared)
seen = []


def categoricals(model, X) -> set:
    if isinstance(X, pl.DataFrame):
        return {k for k, v in X.schema.items() if v == pl.Enum}
    #   xgboost before 3 gets codes, without names (the column numbers, then)
    return {i for i, kind in enumerate(model.feature_types) if kind == "c"}


def record(cls, method, declared):
    original = getattr(cls, method)

    def wrapped(self, X, *args, **kwargs):
        seen.append((method, categoricals(self, X), declared(self)))
        return original(self, X, *args, **kwargs)

    setattr(cls, method, wrapped)


for method in ["fit", "predict"]:
    record(catboost.CatBoostRegressor, method, lambda m: set(m.get_params().get("cat_features", ())))
    record(xgboost.XGBRegressor, method, lambda m: m.enable_categorical)


def run(model, data=df, categorical=("region", "state"), parallel=False, **kwargs) -> SRMI:
    seen.clear()
    srmi = SRMI.simple_model(
        data, index="id", yn_pairs={"earnings": "worked"}, model={Variable.Class.continuous: model},
        categorical_predictors=list(categorical), exclude={"worked": ["hours", "state", "region"]},
        parallel=parallel, replication=SRMI.Replication(n_implicates=1, n_iterations=1, seed=1),
        #   (20 small states: they'd be groups, not categories)
        **{"auto_group_categoricals": False, **kwargs},
    )  # fmt: skip
    srmi.run()
    out = pl.DataFrame(srmi.df_implicates[0].lazy().collect())
    assert out.select("worked", "earnings", "hours").null_count().sum_horizontal().item() == 0
    if not parallel:
        assert {m for m, _, _ in seen} == {"fit", "predict"}
    return srmi


def check_declared(catboost_model=True):
    #   worked excludes them; the last variable, hours, has both
    last = seen[-1][1]
    assert seen[0][1] == set() and len(last) == 2, seen
    assert last == {"region", "state"} or all(isinstance(c, int) for c in last), seen
    for _, cols, declared in seen:
        assert declared == (cols if catboost_model else bool(cols)), seen


if __name__ == "__main__":
    small = {"iterations": 20, "thread_count": 2}

    run((MT.CatBoost, Parameters.CatBoost(parameters=small)))
    check_declared()
    run((MT.CatBoost, Parameters.CatBoost(parameters=small, cv_folds=3)))
    check_declared()
    small_xgb = (MT.XGBoost, Parameters.XGBoost(parameters={"n_estimators": 20, "n_jobs": 2}))
    run(small_xgb)
    check_declared(catboost_model=False)

    #   Numeric codes, and nulls. If state is imputed too, it isn't a
    #       predictor until it has been
    coded = df.with_columns(
        region=c("region").str.slice(-1).cast(pl.Int64),
        state=pl.when(c("id") % 9 > 0).then("state"),
    )
    impute_state = dict(classes={"state": Variable.Class.unordered_categorical})
    leave_state = dict(variables_to_impute=["hours"])
    for options in [impute_state, leave_state]:
        run((MT.CatBoost, Parameters.CatBoost(parameters=small)), data=coded, **options)
        check_declared()
        run(small_xgb, data=coded, **options)
        check_declared(catboost_model=False)

    #   In parallel, the same values
    boost = (MT.CatBoost, Parameters.CatBoost(parameters=small))
    limits = CallInputs.budget(max_cpus=2, max_mem_in_mb=4_000, mem_per_job_mb=2_000)
    here, there = [pl.DataFrame(run(boost, parallel=p).df_implicates[0].lazy().collect()) for p in [False, limits]]
    assert here.sort("id").equals(there.select(here.columns).sort("id"))

    #   Declared in the parameters, not in categorical_predictors
    own = Parameters.CatBoost(parameters=small, categorical_feature=["region", "state"])
    run((MT.CatBoost, own), categorical=())
    check_declared()

    #   simple_model declares text itself
    run((MT.CatBoost, Parameters.CatBoost(parameters=small)), categorical=())
    check_declared()

    #   A model by hand that only names one of them: SRMI finds the other
    srmi = SRMI(
        df.select("id", "age", "region", "state", "hours"), index="id", parallel=False,
        replication=SRMI.Replication(n_implicates=1, n_iterations=1, seed=1),
        predictors=["age", "region", "state"], auto_group_categoricals=False,
    )  # fmt: skip
    srmi.add(
        "hours", modeltype=MT.CatBoost,
        parameters=Parameters.CatBoost(parameters=small, categorical_feature=["region"]),
    )  # fmt: skip
    srmi.run()
    assert srmi.variables[0].declared_categories() == ["region", "state"]

    #   As groups, they aren't declared any more
    for given in [("region", "state"), ()]:
        srmi = run((MT.CatBoost, own), categorical=given, auto_group_categoricals=True)
        hours = [v for v in srmi.variables if v.impute_var == "hours"][0]
        assert hours.parameters["group_levels"] == ["state"] and "state" not in hours.model
        assert hours.declared_categories() == ["region"], hours.declared_categories()

    #   The model itself won't take one that isn't named
    try:
        Parameters.CatBoost(categorical_feature=["region"])["estimator_prepare_data"](*[df.select("region", "state")] * 2)
    except ValueError as e:
        assert "text predictor(s) ['state']" in str(e), e
    else:
        raise AssertionError("no error for an undeclared text predictor")

    print("PASSED")
