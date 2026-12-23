"""
Short runs of each SRMI model type on each backend in SURVEY_KIT_TEST_BACKEND
(see _backends.py; all four by default): small data, one implicate, one
iteration and a fixed seed. Each run must fill every missing value, hand
the implicate back in the input's library, and impute the same values as
the polars run.
"""

import shutil
import tempfile

import narwhals as nw
import numpy as np
import polars as pl
from sklearn.linear_model import Ridge

from survey_kit import config
from survey_kit.imputation.parameters import Parameters
from survey_kit.imputation.selection import Selection
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable

from _backends import backend_of, backends, to_backend

n = 400
rng = np.random.default_rng(20261223)
x1 = rng.normal(size=n)
x2 = rng.normal(size=n)
group = rng.choice(["a", "b"], n)
y = 2 + x1 - 0.5 * x2 + rng.normal(scale=0.5, size=n)
y_bin = (x1 + rng.normal(scale=0.7, size=n) > 0).astype(np.int64)
y_cat = np.digitize(x1 + rng.normal(scale=0.5, size=n), [-0.7, 0.7]).astype(np.int64)
y_amount = np.where(rng.random(n) < 1 / (1 + np.exp(-x1)), np.clip(50 + 10 * x2, 1, None), 0.0)


def with_missing(values, share=0.25, seed=0):
    mask = np.random.default_rng(seed).random(n) < share
    return pl.Series([None if m else v for m, v in zip(mask, values.tolist())])


df = pl.DataFrame(
    {
        "idx": np.arange(n),
        "x1": x1,
        "x2": x2,
        "group": group,
        "y": with_missing(y, seed=1),
        "y_bin": with_missing(y_bin, seed=2),
        "y_cat": with_missing(y_cat, seed=3),
        "y_amount": with_missing(y_amount, seed=4),
    }
)

folder = tempfile.mkdtemp()
lgbm = {"num_iterations": 20, "num_leaves": 8, "min_data_in_leaf": 10, "verbose": -1}

cases = {
    "regression, PMM": dict(
        impute_var="y", model=["x1", "x2"], modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(),
    ),
    "regression, random error": dict(
        impute_var="y", model=["x1", "x2"], modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(error=Parameters.ErrorDraw.Random),
    ),
    "logit": dict(
        impute_var="y_bin", model=["x1", "x2"], modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
    ),
    "regression with a formula": dict(
        impute_var="y", model="~1+x1+x2+x1:x2+C(group)", modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(),
    ),
    "regression after LASSO selection": dict(
        impute_var="y", model=["x1", "x2"], modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(),
        selection=Selection(method=Selection.Method.LASSO),
    ),
    "hot deck": dict(
        impute_var="y", modeltype=Variable.ModelType.HotDeck,
        parameters=Parameters.HotDeck(model_list=["group"], donate_list=["y"]),
    ),
    "stat match": dict(
        impute_var="y", modeltype=Variable.ModelType.StatMatch,
        parameters=Parameters.StatMatch(model_list=["group"], donate_list=["y"]),
    ),
    "LightGBM, PMM": dict(
        impute_var="y", model=["x1", "x2"], modeltype=Variable.ModelType.LightGBM,
        parameters=Parameters.LightGBM(parameters=dict(lgbm), cv_folds=0),
    ),
    "LightGBM, quantiles": dict(
        impute_var="y", model=["x1", "x2"], modeltype=Variable.ModelType.LightGBM,
        parameters=Parameters.LightGBM(parameters=dict(lgbm), quantiles=[0.1, 0.5, 0.9], cv_folds=0),
    ),
    "random forest": dict(
        impute_var="y", model=["x1", "x2"], modeltype=Variable.ModelType.RandomForest,
        parameters=Parameters.RandomForest(parameters={"n_estimators": 20, "max_depth": 4}),
    ),
    "XGBoost": dict(
        impute_var="y", model=["x1", "x2"], modeltype=Variable.ModelType.XGBoost,
        parameters=Parameters.XGBoost(parameters={"n_estimators": 20, "max_depth": 3}),
    ),
    "CatBoost": dict(
        impute_var="y", model=["x1", "x2"], modeltype=Variable.ModelType.CatBoost,
        parameters=Parameters.CatBoost(parameters={"iterations": 20, "depth": 3, "thread_count": 1}),
    ),
    "sklearn model": dict(
        impute_var="y", model=["x1", "x2"], modeltype=Variable.ModelType.SklearnModel,
        parameters=Parameters.SklearnModel(factory=lambda: Ridge(alpha=0.5)),
    ),
    "multinomial": dict(
        impute_var="y_cat", model=["x1", "x2"], modeltype=Variable.ModelType.Multinomial,
        parameters=Parameters.Multinomial(parameters={"n_estimators": 20, "max_depth": 4}),
    ),
    "ordered categorical": dict(
        impute_var="y_cat", model=["x1", "x2"], modeltype=Variable.ModelType.OrderedCategorical,
        parameters=Parameters.OrderedCategorical(categories=[0, 1, 2]),
    ),
    "two-sample regression": dict(
        impute_var="y", model=["x1", "x2"], modeltype=Variable.ModelType.TwoSampleRegression,
        parameters=Parameters.TwoSampleRegression(bins=5),
    ),
    "two-part": "two_part",
}


def run(backend: str, name: str, case) -> pl.DataFrame:
    data = to_backend(df, backend)
    if case == "two_part":
        data, variables = Variable.two_part(
            df=data, impute_var="y_amount", model=["x1", "x2"],
            modeltype=Variable.ModelType.Regression, parameters=Parameters.Regression(),
        )
        impute_vars = ["y_amount"]
    else:
        variables = [Variable(**case)]
        impute_vars = [case["impute_var"]]
    srmi = SRMI(
        df=data,
        variables=variables,
        index=["idx"],
        replication=SRMI.Replication(n_implicates=1, n_iterations=1, seed=17),
        parallel=SRMI.Parallel(enabled=False),
        storage=SRMI.Storage(
            path_model=f"{folder}/{backend}_{name.replace(' ', '_').replace(',', '')}",
            force_start=True,
        ),
    )
    srmi.run()
    (implicate,) = srmi.df_implicates
    assert backend_of(implicate) == backend, f"{backend} {name}: got {backend_of(implicate)}"
    out = nw.from_native(implicate).lazy().collect().to_polars().sort("idx")
    for v in impute_vars:
        assert out[v].null_count() == 0, f"{backend} {name}: {v} still has missing values"
    #   Observed values are kept
    for v in impute_vars:
        observed = df.filter(pl.col(v).is_not_null()).select("idx", v)
        kept = observed.join(out.select("idx", pl.col(v).alias("imputed")), on="idx")
        assert (kept[v].cast(pl.Float64) == kept["imputed"].cast(pl.Float64)).all(), f"{backend} {name}: observed {v} changed"
    return out.select(["idx"] + impute_vars)


try:
    baseline = {}
    mismatches = []
    for backend in backends(default="all"):
        print(backend)
        for name, case in cases.items():
            found = run(backend, name, case)
            if name not in baseline:
                baseline[name] = (backend, found)
                continue
            first, expected = baseline[name]
            same = all(
                np.allclose(
                    expected[c].cast(pl.Float64).to_numpy(),
                    found[c].cast(pl.Float64).to_numpy(),
                    rtol=1e-9, atol=1e-9,
                )
                for c in expected.columns
            )
            if not same:
                mismatches.append(f"{backend} vs {first}: {name}")
        print(f"  {len(cases)} models ran")
    assert not mismatches, "imputations differ: " + "; ".join(mismatches)
finally:
    shutil.rmtree(folder, ignore_errors=True)

print("Every SRMI model runs and imputes the same values on every backend run.")
