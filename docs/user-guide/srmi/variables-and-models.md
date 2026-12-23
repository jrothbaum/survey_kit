# Variables and Models

Each [`srmi.add()`](first-imputation.md) makes one or more `Variable`s: which column to impute,
what predicts it, and how. You can make them yourself instead, and hand the list to `SRMI` (or
add one to the rest with `srmi.AddVariable(...)`):

```python
from survey_kit.imputation.srmi import SRMI
from survey_kit.imputation.variable import Variable
from survey_kit.imputation.parameters import Parameters

variables = [
    Variable(
        impute_var="employed",
        model=["age", "x", "region"],
        modeltype=Variable.ModelType.Regression,
        parameters=Parameters.Regression(model=Parameters.RegressionModel.Logit),
    ),
    Variable(
        impute_var="earnings",
        model="~age + x + C(region) + hours",   # an R-style formula works too
        parent="employed",                      # only for the employed - see Parents and Universes
        modeltype=Variable.ModelType.LightGBM,
        parameters=Parameters.LightGBM(),
    ),
]

srmi = SRMI(
    df=df,
    variables=variables,
    index="id",
    replication=SRMI.Replication(n_implicates=5, n_iterations=10),
    storage=SRMI.Storage(path_model="/data/imputation/my_run"),
)
srmi.run()
completed = srmi.df_implicates       # one completed dataframe per implicate
```

Variables are imputed in the order given, and each iteration repeats the whole list, so every
model uses the other variables' latest imputed values.

## Model types

Every variable needs a `modeltype` and matching `parameters`:

| `Variable.ModelType` | `Parameters` | What it does |
|---|---|---|
| `Regression` | `Regression(model=OLS or Logit)` | Fit a regression, then draw (by default predicted mean matching: `parameters_pmm=Parameters.pmm(knearest=10)` sets the donor pool) |
| `LightGBM` | `LightGBM()` | Gradient boosting, with quantile models and tuning - see [LightGBM](lightgbm.md) |
| `HotDeck`, `StatMatch` | `HotDeck(model_list=[...])` | Donors from matching cells, coarsened when a cell has no donor |
| `RandomForest`, `XGBoost`, `CatBoost` | `RandomForest()`, ... | Other tree ensembles |
| `SklearnModel` | `SklearnModel(factory=...)` | Any scikit-learn-style estimator (`factory` returns a new one) |
| `Multinomial`, `OrderedCategorical` | `Multinomial()`, `OrderedCategorical(categories=[...])` | Unordered and ordered categories |

How values are drawn is set with `error=` on most of them: `Parameters.ErrorDraw.pmm` (the
default: a real value from one of the donors with the closest predictions), `Random` (the
prediction plus a drawn residual), or `leaf` (a donor from the same tree leaves).

## Where a variable applies

- `parent="employed"`: only where another imputed variable is True - see
  [Parents and Universes](universes.md).
- `sample=Variable.Sample(Where=nw.col("age") >= 62)`: a fixed condition.
- `By=["state"]`: separate models within each group.

## Walkthrough

=== "Code"
    ```python
    --8<-- "tutorials/srmi/variables_and_models.py"
    ```

=== "Log"
    [View in separate window](../../tutorials/srmi/variables_and_models.html){:target="_blank"}
    <iframe src="../../../tutorials/srmi/variables_and_models.html"
        style="width: 100%; height: 800px; border: none;">
    </iframe>
